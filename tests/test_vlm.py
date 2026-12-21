"""Tests for Jev-Vision-0.8B encoder, safetensors cache lookup, and HyperGAN snapshot safety."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from unjev.vlm import (
    JEV_GRID_H,
    JEV_GRID_W,
    JEV_HIDDEN_SIZE,
    JEV_IMAGE_SIZE,
    JEV_MAX_TXT_LEN,
    JEV_MODEL_ID,
    JEV_NUM_VIS_TOKENS,
    JevFeatureEncoder,
    JevFeatureLookup,
    cache_metadata_path,
    cache_safetensors_path,
    clear_cache_stores,
    decode_row_id,
    diff_patchify_qwen35,
    encode_row_id,
    sha256_file,
)


def _make_ui_screenshot(
    btn_xy: tuple[int, int] = (32, 32),
    label: str = "Submit",
    bg: tuple[int, int, int] = (225, 228, 235),
) -> Image.Image:
    im = Image.new("RGB", (JEV_IMAGE_SIZE, JEV_IMAGE_SIZE), bg)
    d = ImageDraw.Draw(im)
    x0, y0 = btn_xy
    d.rectangle([x0, y0, x0 + 96, y0 + 36], fill=(35, 105, 220), outline=(10, 10, 10), width=2)
    d.text((x0 + 14, y0 + 12), label, fill=(255, 255, 255))
    return im


def _write_fake_cache(
    root: Path,
    split: str,
    n_rows: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], Path]:
    cache_dir = root / "cache"
    steps_dir = root / "steps"
    cache_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)

    steps_path = steps_dir / f"{split}.jsonl"
    steps_path.write_text(
        "\n".join(json.dumps({"split": split, "idx": i}) for i in range(n_rows)) + "\n",
        encoding="utf-8",
    )

    gen = torch.Generator().manual_seed(seed)
    tensors = {
        "h_ans": torch.randn((n_rows, JEV_HIDDEN_SIZE), generator=gen, dtype=torch.float16),
        "h_vis_grid": torch.randn(
            (n_rows, JEV_NUM_VIS_TOKENS, JEV_HIDDEN_SIZE), generator=gen, dtype=torch.float16
        ),
        "h_txt": torch.randn(
            (n_rows, JEV_MAX_TXT_LEN, JEV_HIDDEN_SIZE), generator=gen, dtype=torch.float16
        ),
        "txt_mask": (
            torch.arange(JEV_MAX_TXT_LEN).unsqueeze(0)
            < torch.randint(3, 18, (n_rows, 1), generator=gen)
        ),
    }
    st_path = cache_safetensors_path(cache_dir, split)
    save_file(tensors, str(st_path))

    meta_path = cache_metadata_path(cache_dir, split)
    meta_path.write_text(
        json.dumps(
            {
                "split": split,
                "num_rows": n_rows,
                "steps_sha256": sha256_file(steps_path),
            }
        ),
        encoding="utf-8",
    )
    return tensors, steps_path


def test_row_id_roundtrip() -> None:
    assert encode_row_id("train", 0) == 0
    assert encode_row_id("train", 42) == 42
    assert decode_row_id(encode_row_id("train", 42)) == ("train", 42)
    assert decode_row_id(encode_row_id("val", 17)) == ("val", 17)
    assert decode_row_id(encode_row_id("test_holdout", 999)) == ("test_holdout", 999)
    with pytest.raises(ValueError):
        encode_row_id("invalid", 0)
    with pytest.raises(ValueError):
        decode_row_id(-1)


def test_diff_patchify_matches_hf_processor_and_row_major_grid() -> None:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(JEV_MODEL_ID, local_files_only=True)
    rng = np.random.default_rng(1234)
    arr = rng.integers(0, 256, size=(JEV_IMAGE_SIZE, JEV_IMAGE_SIZE, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    hf_out = processor.image_processor(images=img, return_tensors="pt")
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div(127.5).sub(1.0)
    pv, thw = diff_patchify_qwen35(t)

    assert torch.equal(thw, hf_out["image_grid_thw"])
    max_err = float((pv - hf_out["pixel_values"]).abs().max().item())
    assert max_err < 1e-5, f"diff_patchify_qwen35 max abs error too large: {max_err}"

    # Verify exact row-major 12x12 spatial alignment: cell (r, c) -> index r * 12 + c
    base = torch.zeros((1, 3, JEV_IMAGE_SIZE, JEV_IMAGE_SIZE), dtype=torch.float32)
    pv_base, _ = diff_patchify_qwen35(base)
    for r, c in ((0, 0), (0, 11), (5, 7), (11, 0), (11, 11)):
        x = base.clone()
        x[:, :, r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = 1.0
        pv_x, _ = diff_patchify_qwen35(x)
        # Each merged token owns 4 contiguous 16x16 patches (2x2 spatial merge).
        diff_grid = (pv_x - pv_base).abs().reshape(JEV_NUM_VIS_TOKENS, 4, -1).mean(dim=(1, 2))
        peak_idx = int(diff_grid.argmax().item())
        assert peak_idx == r * JEV_GRID_W + c
        assert float(diff_grid[peak_idx].item()) == pytest.approx(1.0, abs=1e-5)
        # All other 143 cells must be exact zero.
        diff_grid[peak_idx] = 0.0
        assert float(diff_grid.abs().max().item()) == 0.0


@pytest.fixture(scope="module")
def jev_encoder() -> JevFeatureEncoder:
    device = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    return JevFeatureEncoder(device=device, dtype=dtype, local_files_only=True)


def test_jev_feature_encoder_shapes_batch_consistency_and_semantics(
    jev_encoder: JevFeatureEncoder,
) -> None:
    imgs = [
        _make_ui_screenshot((32, 32), "Submit"),
        _make_ui_screenshot((224, 288), "Cancel"),
        _make_ui_screenshot((32, 32), "Submit"),
    ]
    instrs = [
        "Click the Submit button.",
        "Type 'alpha' into Code and click Defuse.",
        "Type 'alpha' into Code and click Defuse.",
    ]

    batched = jev_encoder.encode(imgs, instrs)
    assert batched["h_ans"].shape == (3, JEV_HIDDEN_SIZE)
    assert batched["h_vis_grid"].shape == (3, JEV_NUM_VIS_TOKENS, JEV_HIDDEN_SIZE)
    assert batched["h_txt"].shape == (3, JEV_MAX_TXT_LEN, JEV_HIDDEN_SIZE)
    assert batched["txt_mask"].shape == (3, JEV_MAX_TXT_LEN)

    assert batched["h_ans"].dtype == torch.float32
    assert batched["h_vis_grid"].dtype == torch.float32
    assert batched["h_txt"].dtype == torch.float32
    assert batched["txt_mask"].dtype == torch.bool

    for key in ("h_ans", "h_vis_grid", "h_txt"):
        assert torch.isfinite(batched[key]).all()

    # Unit-RMS normalization check on valid tokens; exact zeros on padded h_txt positions.
    rms_ans = batched["h_ans"].pow(2).mean(dim=-1).sqrt()
    rms_vis = batched["h_vis_grid"].pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_ans, torch.ones_like(rms_ans), atol=1e-2)
    assert torch.allclose(rms_vis, torch.ones_like(rms_vis), atol=1e-2)

    valid_txt = batched["h_txt"][batched["txt_mask"]]
    pad_txt = batched["h_txt"][~batched["txt_mask"]]
    assert valid_txt.shape[0] > 0 and pad_txt.shape[0] > 0
    rms_txt = valid_txt.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_txt, torch.ones_like(rms_txt), atol=1e-2)
    assert float(pad_txt.abs().max().item()) == 0.0

    # Same image (row 0 and row 2) -> identical bidirectional h_vis_grid,
    # different instructions -> distinct h_ans and h_txt!
    vis_diff_same_img = float((batched["h_vis_grid"][0] - batched["h_vis_grid"][2]).abs().max().item())
    assert vis_diff_same_img < 1e-4
    cos_ans = float(
        torch.nn.functional.cosine_similarity(batched["h_ans"][0], batched["h_ans"][2], dim=0).item()
    )
    assert cos_ans < 0.95, f"Expected instruction change to move h_ans, got cos={cos_ans:.4f}"

    # Batching with left-padding must match single-item encoding closely.
    single0 = jev_encoder.encode(imgs[0], instrs[0])
    single1 = jev_encoder.encode(imgs[1], instrs[1])
    assert torch.equal(batched["txt_mask"][0], single0["txt_mask"][0])
    assert torch.equal(batched["txt_mask"][1], single1["txt_mask"][0])
    cos_b0 = float(
        torch.nn.functional.cosine_similarity(batched["h_ans"][0], single0["h_ans"][0], dim=0).item()
    )
    cos_b1 = float(
        torch.nn.functional.cosine_similarity(batched["h_ans"][1], single1["h_ans"][0], dim=0).item()
    )
    assert cos_b0 > 0.995 and cos_b1 > 0.995


def test_jev_feature_encoder_spatial_localization_12x12(
    jev_encoder: JevFeatureEncoder,
) -> None:
    """Bidirectional h_vis_grid must localize localized edits around their exact 12x12 cell."""
    rng = np.random.default_rng(7)
    base_arr = rng.integers(110, 150, size=(JEV_IMAGE_SIZE, JEV_IMAGE_SIZE, 3), dtype=np.uint8)
    base_img = Image.fromarray(base_arr, mode="RGB")
    base_vis = jev_encoder.encode(base_img, "Click the red square.")["h_vis_grid"][0].cpu()

    for target_r, target_c in ((1, 1), (1, 10), (5, 6), (10, 1), (10, 10)):
        im = base_img.copy()
        x0, y0 = target_c * 32, target_r * 32
        ImageDraw.Draw(im).rectangle([x0, y0, x0 + 31, y0 + 31], fill=(255, 10, 10))
        vis = jev_encoder.encode(im, "Click the red square.")["h_vis_grid"][0].cpu()
        diff_map = (vis - base_vis).norm(dim=-1).view(JEV_GRID_H, JEV_GRID_W)
        # Local 3x3 neighborhood around (target_r, target_c) must have strictly higher response
        # than the global grid mean, confirming row-major 2D spatial fidelity.
        r0, r1 = max(0, target_r - 1), min(JEV_GRID_H, target_r + 2)
        c0, c1 = max(0, target_c - 1), min(JEV_GRID_W, target_c + 2)
        local_max = float(diff_map[r0:r1, c0:c1].max().item())
        global_med = float(diff_map.median().item())
        assert local_max > global_med * 1.15, (
            f"Weak local spatial signal at ({target_r},{target_c}): "
            f"local_max={local_max:.3f}, global_med={global_med:.3f}"
        )


def test_jev_feature_lookup_cpu_gpu_deepcopy_and_sha256(tmp_path: Path) -> None:
    clear_cache_stores()
    train_gt, train_steps = _write_fake_cache(tmp_path, "train", n_rows=12, seed=11)
    val_gt, _ = _write_fake_cache(tmp_path, "val", n_rows=8, seed=22)

    lookup = JevFeatureLookup(cache_dir=str(tmp_path / "cache"), split="auto")

    # Zero parameters/buffers -> HyperGAN checkpoints & preview snapshots stay tiny.
    assert len(list(lookup.parameters())) == 0
    assert len(list(lookup.buffers())) == 0
    assert len(lookup.state_dict()) == 0

    # CPU zero-copy safe_open lookup (simulates HyperGAN preview_worker).
    cpu_ids = torch.tensor(
        [encode_row_id("train", 3), encode_row_id("train", 9), encode_row_id("train", 0)],
        dtype=torch.long,
    )
    out_cpu = lookup(cpu_ids)
    assert out_cpu["h_ans"].device.type == "cpu"
    assert out_cpu["h_ans"].dtype == torch.float32
    assert out_cpu["txt_mask"].dtype == torch.bool
    assert torch.equal(out_cpu["h_ans"], train_gt["h_ans"][[3, 9, 0]].float())
    assert torch.equal(out_cpu["h_vis_grid"], train_gt["h_vis_grid"][[3, 9, 0]].float())
    assert torch.equal(out_cpu["h_txt"], train_gt["h_txt"][[3, 9, 0]].float())
    assert torch.equal(out_cpu["txt_mask"], train_gt["txt_mask"][[3, 9, 0]].bool())

    # Mixed-split batch (train + val) resolves cleanly in one call.
    mixed_ids = torch.tensor(
        [encode_row_id("train", 5), encode_row_id("val", 4), encode_row_id("val", 1)],
        dtype=torch.long,
    )
    out_mixed = lookup(mixed_ids)
    assert torch.equal(out_mixed["h_ans"][0], train_gt["h_ans"][5].float())
    assert torch.equal(out_mixed["h_ans"][1], val_gt["h_ans"][4].float())
    assert torch.equal(out_mixed["h_ans"][2], val_gt["h_ans"][1].float())
    assert torch.equal(out_mixed["txt_mask"][1], val_gt["txt_mask"][4].bool())

    # GPU resident cache lookup matches CPU zero-copy lookup bit-for-bit.
    if torch.cuda.is_available():
        dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
        gpu_ids = cpu_ids.to(dev)
        out_gpu = lookup(gpu_ids)
        assert out_gpu["h_ans"].device == dev
        assert torch.equal(out_gpu["h_ans"].cpu(), out_cpu["h_ans"])
        assert torch.equal(out_gpu["h_vis_grid"].cpu(), out_cpu["h_vis_grid"])
        assert torch.equal(out_gpu["h_txt"].cpu(), out_cpu["h_txt"])
        assert torch.equal(out_gpu["txt_mask"].cpu(), out_cpu["txt_mask"])

    # Deepcopy + torch.save snapshot safety: must be << 1 MB even after loading GPU/CPU caches!
    cloned = copy.deepcopy(lookup)
    buf = io.BytesIO()
    torch.save(cloned, buf)
    pickled_bytes = buf.tell()
    assert pickled_bytes < 1024 * 1024, f"Pickled JevFeatureLookup too large: {pickled_bytes} bytes"
    assert pickled_bytes < 16384, f"Expected tiny <16 KB pickled lookup, got {pickled_bytes} bytes"
    out_cloned = cloned(cpu_ids)
    assert torch.equal(out_cloned["h_ans"], out_cpu["h_ans"])

    # SHA-256 staleness detection when steps/train.jsonl changes.
    clear_cache_stores()
    train_steps.write_text('{"corrupted": true}\n', encoding="utf-8")
    stale_lookup = JevFeatureLookup(cache_dir=str(tmp_path / "cache"), split="auto")
    with pytest.raises(ValueError, match="stale"):
        stale_lookup(torch.tensor([encode_row_id("train", 0)], dtype=torch.long))
    clear_cache_stores()
