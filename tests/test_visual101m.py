"""Tests for unjev/sm Jev-Visual-101M encoder, span helpers, and deduplicated lookup."""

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

from unjev.vlm.encoder import diff_patchify_qwen35
from unjev.vlm.visual101m import (
    SM_GRID_H,
    SM_GRID_W,
    SM_HIDDEN_SIZE,
    SM_IMAGE_HEIGHT,
    SM_IMAGE_WIDTH,
    SM_MAX_TXT_LEN,
    SM_MODEL_ID,
    SM_NUM_VIS_TOKENS,
    SM_SPLIT_ORDER,
    JevVisual101MEncoder,
    JevVisual101MLookup,
    clear_sm_cache_stores,
    compute_instruction_span,
    decode_instruction_span,
    decode_sm_row_id,
    encode_sm_row_id,
    sha256_file,
    sm_cache_metadata_path,
    sm_cache_safetensors_path,
)


def _make_widescreen_ui(
    btn_xy: tuple[int, int] = (48, 48),
    label: str = "Submit",
    bg: tuple[int, int, int] = (232, 236, 242),
) -> Image.Image:
    im = Image.new("RGB", (SM_IMAGE_WIDTH, SM_IMAGE_HEIGHT), bg)
    d = ImageDraw.Draw(im)
    x0, y0 = btn_xy
    d.rectangle([x0, y0, x0 + 112, y0 + 38], fill=(32, 108, 224), outline=(15, 15, 15), width=2)
    d.text((x0 + 16, y0 + 12), label, fill=(255, 255, 255))
    return im


def _write_fake_dedup_sm_cache(
    root: Path,
    split: str,
    n_rows: int,
    n_uimg: int,
    n_utxt: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], Path]:
    cache_dir = root / "cache"
    steps_dir = root / "steps"
    cache_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)

    steps_path = steps_dir / f"{split}.jsonl"
    steps_path.write_text(
        "\n".join(json.dumps({"split": split, "row_id": i}) for i in range(n_rows)) + "\n",
        encoding="utf-8",
    )

    gen = torch.Generator().manual_seed(seed)
    tensors = {
        "h_vis_grid": torch.randn(
            (n_uimg, SM_NUM_VIS_TOKENS, SM_HIDDEN_SIZE), generator=gen, dtype=torch.float16
        ),
        "row_to_img": torch.randint(0, n_uimg, (n_rows,), generator=gen, dtype=torch.int32),
        "h_txt": torch.randn(
            (n_utxt, SM_MAX_TXT_LEN, SM_HIDDEN_SIZE), generator=gen, dtype=torch.float16
        ),
        "txt_mask": (
            torch.arange(SM_MAX_TXT_LEN).unsqueeze(0)
            < torch.randint(4, 30, (n_utxt, 1), generator=gen)
        ),
        "row_to_txt": torch.randint(0, n_utxt, (n_rows,), generator=gen, dtype=torch.int32),
    }
    st_path = sm_cache_safetensors_path(cache_dir, split)
    save_file(tensors, str(st_path))

    meta_path = sm_cache_metadata_path(cache_dir, split)
    meta_path.write_text(
        json.dumps(
            {
                "split": split,
                "num_rows": n_rows,
                "num_unique_imgs": n_uimg,
                "num_unique_txts": n_utxt,
                "steps_sha256": sha256_file(steps_path),
            }
        ),
        encoding="utf-8",
    )
    return tensors, steps_path


def test_sm_row_id_roundtrip_all_7_splits() -> None:
    assert encode_sm_row_id("train", 0) == 0
    assert encode_sm_row_id("train", 12345) == 12345
    seen: set[int] = set()
    for split in SM_SPLIT_ORDER:
        rid = encode_sm_row_id(split, 42)
        assert rid not in seen
        seen.add(rid)
        assert decode_sm_row_id(rid) == (split, 42)
    with pytest.raises(ValueError):
        encode_sm_row_id("nonexistent_split", 0)
    with pytest.raises(ValueError):
        decode_sm_row_id(-1)


@pytest.mark.parametrize(
    "instruction,target",
    [
        ("Type 'alpha' into the Code box.", "alpha"),
        ('Search for "New York flights" on Google.', "New York flights"),
        ("Enter john.doe@example.com in Email and press Enter.", "john.doe@example.com"),
        ("Click Tag and enter '5120'.", "5120"),
        ("Type https://example.org/docs?q=1 into the URL bar.", "https://example.org/docs?q=1"),
        ("Fill Username with 'neo_99' and click Login.", "neo_99"),
        ("Type 'zebra-quartz' into Search, then press Enter.", "zebra-quartz"),
        ("Search for 'San Francisco, CA' in Location.", "San Francisco, CA"),
        ("Type 'hello, world!' into the box.", "hello, world!"),
        ('Enter "$49.99" in Price.', "$49.99"),
        ("Type '100%' in Discount.", "100%"),
        ("Type 'don't!' in Notes.", "don't!"),
        ("Type 10' in Length.", "10'"),
        ('Search "bar!"', "bar!"),
    ],
)
def test_instruction_span_roundtrip_exact(instruction: str, target: str) -> None:
    s, e = compute_instruction_span(instruction, target)
    assert 1 <= s <= e <= 63, f"Invalid span {(s, e)} for {target!r} in {instruction!r}"
    decoded = decode_instruction_span(instruction, s, e)
    assert decoded == target, f"Roundtrip mismatch: {decoded!r} != {target!r} (span={(s, e)})"


def test_instruction_span_edge_cases() -> None:
    assert compute_instruction_span("Click the Submit button.", "") == (0, 0)
    assert compute_instruction_span("Click the Submit button.", "nonexistent") == (0, 0)
    assert decode_instruction_span("Click the Submit button.", 0, 0) == ""
    assert decode_instruction_span("Click the Submit button.", 5, 3) == ""
    assert decode_instruction_span("Click the Submit button.", 60, 62) == ""
    # Truncated past 63 tokens -> cleanly returns (0, 0)
    long_prefix = " ".join(["word"] * 80)
    assert compute_instruction_span(f"{long_prefix} type 'lateword'", "lateword") == (0, 0)


def test_widescreen_640x384_patchify_matches_hf_and_row_major_12x20() -> None:
    from transformers import AutoProcessor

    # Qwen3.5 image processor is identical across OneJev1.6-0.8B and Jev-Vision-0.8B
    processor = AutoProcessor.from_pretrained("IntelligenceLab/Jev-Vision-0.8B", local_files_only=True)
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(SM_IMAGE_HEIGHT, SM_IMAGE_WIDTH, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    hf_out = processor.image_processor(images=img, return_tensors="pt")
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().div(127.5).sub(1.0)
    pv, thw = diff_patchify_qwen35(t)

    assert thw.tolist() == [[1, 24, 40]]
    assert torch.equal(thw, hf_out["image_grid_thw"])
    max_err = float((pv - hf_out["pixel_values"]).abs().max().item())
    assert max_err < 1e-5, f"640x384 diff_patchify_qwen35 max err={max_err}"

    # Verify strict row-major 12x20 spatial grid: idx = r * 20 + c
    base = torch.zeros((1, 3, SM_IMAGE_HEIGHT, SM_IMAGE_WIDTH), dtype=torch.float32)
    pv_base, _ = diff_patchify_qwen35(base)
    for r, c in ((0, 0), (0, 19), (5, 13), (11, 0), (11, 19)):
        x = base.clone()
        x[:, :, r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = 1.0
        pv_x, _ = diff_patchify_qwen35(x)
        diff_grid = (pv_x - pv_base).abs().reshape(SM_NUM_VIS_TOKENS, 4, -1).mean(dim=(1, 2))
        peak_idx = int(diff_grid.argmax().item())
        assert peak_idx == r * SM_GRID_W + c
        diff_grid[peak_idx] = 0.0
        assert float(diff_grid.abs().max().item()) == 0.0


@pytest.fixture(scope="module")
def sm_encoder() -> JevVisual101MEncoder:
    device = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    return JevVisual101MEncoder(
        model_id=SM_MODEL_ID,
        device=device,
        dtype=dtype,
        compile_visual=False,
        local_files_only=True,
    )


def test_visual101m_encoder_shapes_lru_cache_and_alignment(
    sm_encoder: JevVisual101MEncoder,
) -> None:
    sm_encoder.clear_text_cache()
    imgs = [
        _make_widescreen_ui((40, 40), "Submit"),
        _make_widescreen_ui((480, 300), "Cancel"),
    ]
    instrs = [
        "Type 'alpha' into the Code box.",
        "Type 'alpha' into the Code box.",
    ]

    out = sm_encoder.encode(imgs, instrs)
    assert set(out.keys()) == {"h_vis_grid", "h_txt", "txt_mask"}
    assert out["h_vis_grid"].shape == (2, SM_NUM_VIS_TOKENS, SM_HIDDEN_SIZE)
    assert out["h_txt"].shape == (2, SM_MAX_TXT_LEN, SM_HIDDEN_SIZE)
    assert out["txt_mask"].shape == (2, SM_MAX_TXT_LEN)
    assert out["h_vis_grid"].dtype == torch.float32
    assert out["h_txt"].dtype == torch.float32
    assert out["txt_mask"].dtype == torch.bool

    # Index 0 (<NONE>/BOS) is always True, valid tokens have unit RMS, padded tokens are exact 0.0.
    assert bool(out["txt_mask"][:, 0].all().item())
    valid_n = int(out["txt_mask"][0].sum().item())
    assert 2 <= valid_n <= SM_MAX_TXT_LEN
    rms_vis = out["h_vis_grid"].pow(2).mean(dim=-1).sqrt()
    rms_txt = out["h_txt"][out["txt_mask"]].pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_vis, torch.ones_like(rms_vis), atol=2e-2)
    assert torch.allclose(rms_txt, torch.ones_like(rms_txt), atol=2e-2)
    assert float(out["h_txt"][~out["txt_mask"]].abs().max().item()) == 0.0

    # Identical instruction produces bit-identical h_txt across rows and hits LRU cache on 2nd call!
    assert torch.equal(out["h_txt"][0], out["h_txt"][1])
    stats_after_first = sm_encoder.text_cache_stats
    assert stats_after_first["size"] == 1 and stats_after_first["misses"] == 1

    out2 = sm_encoder.encode(imgs[0], instrs[0])
    stats_after_second = sm_encoder.text_cache_stats
    assert stats_after_second["hits"] >= stats_after_first["hits"] + 1
    assert stats_after_second["misses"] == 1
    assert torch.equal(out2["h_txt"][0], out["h_txt"][0])

    # Span token index must land cleanly inside txt_mask!
    s, e = compute_instruction_span(instrs[0], "alpha")
    assert bool(out["txt_mask"][0, s : e + 1].all().item())

    # Returned tensors must be regular (non-inference-mode) tensors safe for downstream autograd.
    proj = torch.nn.Linear(SM_HIDDEN_SIZE, 8, device=out["h_vis_grid"].device)
    loss = proj(out["h_vis_grid"]).pow(2).mean() + proj(out["h_txt"]).pow(2).mean()
    loss.backward()
    assert proj.weight.grad is not None and torch.isfinite(proj.weight.grad).all()


def test_extract_sm_cache_end_to_end_live_vs_cache_parity(
    sm_encoder: JevVisual101MEncoder, tmp_path: Path
) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "extract_sm_cache.py"
    spec = importlib.util.spec_from_file_location("extract_sm_cache", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img_dir = tmp_path / "images" / "val"
    steps_dir = tmp_path / "steps"
    img_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)

    im0 = _make_widescreen_ui((60, 50), "Submit")
    im1 = _make_widescreen_ui((440, 280), "Next")
    im0.save(img_dir / "img0.png")
    im1.save(img_dir / "img1.png")

    # 3 rows sharing 2 unique images and 2 unique instructions -> verifies dedup!
    records = [
        {"row_id": encode_sm_row_id("val", 0), "image_path": "images/val/img0.png", "instruction": "Click Submit."},
        {"row_id": encode_sm_row_id("val", 1), "image_path": "images/val/img0.png", "instruction": "Type 'alpha' into Box."},
        {"row_id": encode_sm_row_id("val", 2), "image_path": "images/val/img1.png", "instruction": "Click Submit."},
    ]
    (steps_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    meta = mod.extract_sm_split_cache(
        data_root=tmp_path,
        split="val",
        encoder=sm_encoder,
        image_batch_size=2,
        text_batch_size=2,
        num_workers=2,
        force=True,
    )
    assert meta["num_rows"] == 3
    assert meta["num_unique_imgs"] == 2
    assert meta["num_unique_txts"] == 2

    clear_sm_cache_stores()
    lookup = JevVisual101MLookup(cache_dir=str(tmp_path / "cache"), split="auto")
    ids = torch.tensor([encode_sm_row_id("val", i) for i in range(3)], dtype=torch.long)
    cached = lookup(ids)

    live = sm_encoder.encode(
        [im0, im0, im1],
        [r["instruction"] for r in records],
        output_device="cpu",
        use_text_cache=False,
    )
    assert torch.equal(cached["txt_mask"], live["txt_mask"])
    cos_vis = torch.nn.functional.cosine_similarity(
        cached["h_vis_grid"].flatten(1), live["h_vis_grid"].flatten(1), dim=-1
    )
    cos_txt = torch.nn.functional.cosine_similarity(
        cached["h_txt"][cached["txt_mask"]], live["h_txt"][live["txt_mask"]], dim=-1
    )
    assert float(cos_vis.min().item()) > 0.999, f"Low vis live-vs-cache cos: {cos_vis}"
    assert float(cos_txt.min().item()) > 0.999, f"Low txt live-vs-cache cos: {cos_txt}"
    clear_sm_cache_stores()


def test_visual101m_spatial_localization_12x20(sm_encoder: JevVisual101MEncoder) -> None:
    rng = np.random.default_rng(19)
    base_arr = rng.integers(110, 150, size=(SM_IMAGE_HEIGHT, SM_IMAGE_WIDTH, 3), dtype=np.uint8)
    base_img = Image.fromarray(base_arr, mode="RGB")
    base_vis = sm_encoder.encode_image(base_img, output_device="cpu")[0]

    for tr, tc in ((1, 1), (1, 18), (6, 10), (10, 1), (10, 18)):
        im = base_img.copy()
        x0, y0 = tc * 32, tr * 32
        ImageDraw.Draw(im).rectangle([x0, y0, x0 + 31, y0 + 31], fill=(255, 15, 15))
        vis = sm_encoder.encode_image(im, output_device="cpu")[0]
        diff = (vis - base_vis).norm(dim=-1).view(SM_GRID_H, SM_GRID_W)
        r0, r1 = max(0, tr - 1), min(SM_GRID_H, tr + 2)
        c0, c1 = max(0, tc - 1), min(SM_GRID_W, tc + 2)
        local_max = float(diff[r0:r1, c0:c1].max().item())
        global_med = float(diff.median().item())
        assert local_max > global_med * 1.15, (
            f"Weak 12x20 localization at ({tr},{tc}): local_max={local_max:.3f}, med={global_med:.3f}"
        )


def test_visual101m_lookup_dedup_cpu_gpu_deepcopy_and_sha256(tmp_path: Path) -> None:
    clear_sm_cache_stores()
    tr_gt, tr_steps = _write_fake_dedup_sm_cache(tmp_path, "train", n_rows=20, n_uimg=7, n_utxt=5, seed=1)
    ss_gt, _ = _write_fake_dedup_sm_cache(tmp_path, "screenspot_v2", n_rows=10, n_uimg=6, n_utxt=8, seed=2)
    br_gt, _ = _write_fake_dedup_sm_cache(tmp_path, "browser_holdout", n_rows=8, n_uimg=4, n_utxt=3, seed=3)

    lookup = JevVisual101MLookup(cache_dir=str(tmp_path / "cache"), split="auto")
    assert len(list(lookup.parameters())) == 0
    assert len(list(lookup.buffers())) == 0
    assert len(lookup.state_dict()) == 0

    # CPU zero-copy safe_open lookup across multiple splits
    mixed_ids = torch.tensor(
        [
            encode_sm_row_id("train", 4),
            encode_sm_row_id("screenspot_v2", 7),
            encode_sm_row_id("browser_holdout", 2),
        ],
        dtype=torch.long,
    )
    out_cpu = lookup(mixed_ids)
    assert set(out_cpu.keys()) == {"h_vis_grid", "h_txt", "txt_mask"}
    assert out_cpu["h_vis_grid"].shape == (3, SM_NUM_VIS_TOKENS, SM_HIDDEN_SIZE)
    assert out_cpu["h_txt"].shape == (3, SM_MAX_TXT_LEN, SM_HIDDEN_SIZE)
    assert out_cpu["txt_mask"].shape == (3, SM_MAX_TXT_LEN)
    assert out_cpu["h_vis_grid"].dtype == torch.float32
    assert out_cpu["txt_mask"].dtype == torch.bool

    assert torch.equal(out_cpu["h_vis_grid"][0], tr_gt["h_vis_grid"][int(tr_gt["row_to_img"][4])].float())
    assert torch.equal(out_cpu["h_txt"][0], tr_gt["h_txt"][int(tr_gt["row_to_txt"][4])].float())
    assert torch.equal(out_cpu["h_vis_grid"][1], ss_gt["h_vis_grid"][int(ss_gt["row_to_img"][7])].float())
    assert torch.equal(out_cpu["h_txt"][2], br_gt["h_txt"][int(br_gt["row_to_txt"][2])].float())
    assert torch.equal(out_cpu["txt_mask"][2], br_gt["txt_mask"][int(br_gt["row_to_txt"][2])].bool())

    # GPU resident lookup matches CPU zero-copy lookup bit-for-bit
    if torch.cuda.is_available():
        dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
        out_gpu = lookup(mixed_ids.to(dev))
        assert out_gpu["h_vis_grid"].device == dev
        assert torch.equal(out_gpu["h_vis_grid"].cpu(), out_cpu["h_vis_grid"])
        assert torch.equal(out_gpu["h_txt"].cpu(), out_cpu["h_txt"])
        assert torch.equal(out_gpu["txt_mask"].cpu(), out_cpu["txt_mask"])

    # HyperGAN snapshot/deepcopy safety: <16 KB pickled even after GPU/CPU lookups!
    cloned = copy.deepcopy(lookup)
    buf = io.BytesIO()
    torch.save(cloned, buf)
    assert buf.tell() < 16384, f"Pickled JevVisual101MLookup too large: {buf.tell()} bytes"
    out_cloned = cloned(mixed_ids)
    assert torch.equal(out_cloned["h_vis_grid"], out_cpu["h_vis_grid"])

    # SHA-256 staleness check
    clear_sm_cache_stores()
    tr_steps.write_text('{"corrupted": true}\n', encoding="utf-8")
    stale = JevVisual101MLookup(cache_dir=str(tmp_path / "cache"), split="auto")
    with pytest.raises(ValueError, match="stale"):
        stale(torch.tensor([encode_sm_row_id("train", 0)], dtype=torch.long))
    clear_sm_cache_stores()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >=2 CUDA GPUs")
def test_visual101m_lookup_multi_gpu_concurrent_federated(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    clear_sm_cache_stores()
    tr_gt, _ = _write_fake_dedup_sm_cache(tmp_path, "train", n_rows=32, n_uimg=10, n_utxt=8, seed=99)
    lookup = JevVisual101MLookup(cache_dir=str(tmp_path / "cache"), split="auto")
    ids_cpu = torch.tensor([encode_sm_row_id("train", i) for i in range(8)], dtype=torch.long)
    exp_vis = tr_gt["h_vis_grid"][tr_gt["row_to_img"][:8].long()].float()

    def _run(dev_str: str) -> None:
        dev = torch.device(dev_str)
        ids = ids_cpu.to(dev)
        for _ in range(10):
            out = lookup(ids)
            assert out["h_vis_grid"].device == dev
            assert out["h_txt"].device == dev
            assert out["txt_mask"].device == dev
            assert torch.equal(out["h_vis_grid"].cpu(), exp_vis)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run, d) for d in ("cuda:0", "cuda:1", "cpu", "cuda:1")]
        for f in futs:
            f.result()

    # Verify same-thread cross-device isolation without set_device
    o0 = lookup(ids_cpu.to("cuda:0"))
    o1 = lookup(ids_cpu.to("cuda:1"))
    assert o0["h_vis_grid"].device == torch.device("cuda:0")
    assert o1["h_vis_grid"].device == torch.device("cuda:1")
    assert torch.equal(o0["h_vis_grid"].cpu(), o1["h_vis_grid"].cpu())
    clear_sm_cache_stores()


def test_visual101m_nonresident_dedup_and_pinned_cuda_parity(tmp_path: Path) -> None:
    clear_sm_cache_stores()
    tr_gt, _ = _write_fake_dedup_sm_cache(tmp_path, "train", n_rows=20, n_uimg=6, n_utxt=5, seed=31)
    lk = JevVisual101MLookup(
        cache_dir=str(tmp_path / "cache"),
        split="auto",
        resident_on_cuda=False,
        resident_on_cpu=False,
    )
    batches = [
        torch.tensor([encode_sm_row_id("train", i) for i in [2, 2, 5, 9, 2, 17, 5]], dtype=torch.long),
        torch.tensor([encode_sm_row_id("train", i) for i in [0, 0]], dtype=torch.long),
        torch.tensor([encode_sm_row_id("train", i) for i in list(range(20))], dtype=torch.long),
    ]
    refs = []
    for b in batches:
        out_cpu = lk(b)
        local = b.tolist()
        img_ids = [int(tr_gt["row_to_img"][i]) for i in local]
        txt_ids = [int(tr_gt["row_to_txt"][i]) for i in local]
        assert torch.equal(out_cpu["h_vis_grid"], tr_gt["h_vis_grid"][img_ids].float())
        assert torch.equal(out_cpu["h_txt"], tr_gt["h_txt"][txt_ids].float())
        assert torch.equal(out_cpu["txt_mask"], tr_gt["txt_mask"][txt_ids].bool())
        refs.append(out_cpu)

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        outs_gpu = [lk(b.to(dev)) for b in batches]
        for ref, og in zip(refs, outs_gpu):
            for k in ref:
                assert og[k].device == dev and og[k].dtype == ref[k].dtype
                assert torch.equal(og[k].cpu(), ref[k])
    clear_sm_cache_stores()

