"""Tests for unjev/sm QKV-960 single-pass Q_ans @ K_vis^T encoder, extractor, and lookup."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from unjev.vlm.qkv_encoder import (
    QKV_ATTN_GRID_H,
    QKV_ATTN_GRID_W,
    QKV_DEFAULT_MODEL_ID,
    QKV_IMAGE_HEIGHT,
    QKV_IMAGE_WIDTH,
    QKV_MAX_TXT_LEN,
    QKV_NUM_ATTN_TOKENS,
    QKV_NUM_VIS_TOKENS,
    QKV_VIS_GRID_H,
    QKV_VIS_GRID_W,
    JevQKVEncoder,
    JevQKVLookup,
    clear_qkv_cache_stores,
    compute_instruction_span,
    encode_sm_row_id,
    qkv_cache_metadata_path,
    qkv_cache_safetensors_path,
)
from unjev.vlm.visual101m import sha256_file


def _make_960_ui(btn_xy: tuple[int, int] = (72, 72), label: str = "Submit", seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Realistic textured webpage background (avoids degenerate uniform-patch ViT BF16 variance)
    arr = rng.integers(220, 244, size=(QKV_IMAGE_HEIGHT, QKV_IMAGE_WIDTH, 3), dtype=np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, QKV_IMAGE_WIDTH, 56], fill=(38, 46, 62))
    d.text((24, 18), "Dashboard  |  Settings  |  Search", fill=(235, 240, 248))
    x0, y0 = btn_xy
    d.rectangle([x0, y0, x0 + 140, y0 + 48], fill=(32, 108, 224), outline=(15, 15, 15), width=2)
    d.text((x0 + 24, y0 + 16), label, fill=(255, 255, 255))
    return im


def _write_fake_qkv_cache(
    root: Path,
    tag: str,
    split: str,
    n_rows: int,
    n_uimg: int,
    attn_c: int,
    dim: int,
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
        "attn_grid": torch.randn((n_rows, QKV_NUM_ATTN_TOKENS, attn_c), generator=gen, dtype=torch.float16),
        "h_vis_grid": torch.randn((n_uimg, QKV_NUM_VIS_TOKENS, dim), generator=gen, dtype=torch.float16),
        "row_to_img": torch.randint(0, n_uimg, (n_rows,), generator=gen, dtype=torch.int32),
        "h_txt": torch.randn((n_rows, QKV_MAX_TXT_LEN, dim), generator=gen, dtype=torch.float16),
        "txt_mask": (
            torch.arange(QKV_MAX_TXT_LEN).unsqueeze(0)
            < torch.randint(4, 30, (n_rows, 1), generator=gen)
        ),
        "h_ans": torch.randn((n_rows, dim), generator=gen, dtype=torch.float16),
    }
    save_file(tensors, str(qkv_cache_safetensors_path(cache_dir, tag, split)))
    qkv_cache_metadata_path(cache_dir, tag, split).write_text(
        json.dumps({"split": split, "tag": tag, "steps_sha256": sha256_file(steps_path)}),
        encoding="utf-8",
    )
    return tensors, steps_path


@pytest.fixture(scope="module")
def qkv_encoder_08b() -> JevQKVEncoder:
    device = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    enc = JevQKVEncoder(
        model_id=QKV_DEFAULT_MODEL_ID,
        device=device,
        dtype=dtype,
        local_files_only=True,
    )
    yield enc
    enc.close()


def test_qkv_encoder_shapes_invariants_and_autograd_safety(qkv_encoder_08b: JevQKVEncoder) -> None:
    assert qkv_encoder_08b.attn_channels == 48
    assert qkv_encoder_08b.vis_dim == 1024
    assert (qkv_encoder_08b.attn_grid_h, qkv_encoder_08b.attn_grid_w) == (QKV_ATTN_GRID_H, QKV_ATTN_GRID_W)
    assert (qkv_encoder_08b.vis_grid_h, qkv_encoder_08b.vis_grid_w) == (QKV_VIS_GRID_H, QKV_VIS_GRID_W)

    imgs = [_make_960_ui((80, 60), "Submit"), _make_960_ui((700, 420), "Cancel")]
    instrs = ["Click the Submit button.", "Type 'alpha' into the Code box."]
    out = qkv_encoder_08b.encode(imgs, instrs)

    assert set(out.keys()) == {"attn_grid", "h_vis_grid", "h_txt", "txt_mask", "h_ans"}
    assert out["attn_grid"].shape == (2, QKV_NUM_ATTN_TOKENS, 48)
    assert out["h_vis_grid"].shape == (2, QKV_NUM_VIS_TOKENS, 1024)
    assert out["h_txt"].shape == (2, QKV_MAX_TXT_LEN, 1024)
    assert out["txt_mask"].shape == (2, QKV_MAX_TXT_LEN)
    assert out["h_ans"].shape == (2, 1024)
    assert out["attn_grid"].dtype == torch.float32
    assert out["txt_mask"].dtype == torch.bool

    for k in ("attn_grid", "h_vis_grid", "h_txt", "h_ans"):
        assert torch.isfinite(out[k]).all(), f"Non-finite in {k}"

    # attn_grid is zero-centered per head across spatial tokens (preserves exact softmax!)
    mean_per_head = out["attn_grid"].mean(dim=1).abs().max().item()
    assert mean_per_head < 1e-4, f"attn_grid not zero-centered: max mean={mean_per_head}"

    # Unit-RMS on h_vis_grid, h_ans, and valid h_txt; exact 0.0 on pad
    assert bool(out["txt_mask"][:, 0].all().item())
    assert float(out["h_txt"][~out["txt_mask"]].abs().max().item()) == 0.0
    for tensor in (out["h_vis_grid"], out["h_ans"], out["h_txt"][out["txt_mask"]]):
        rms = tensor.pow(2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=2e-2)

    # Exact 1-to-1 span alignment inside txt_mask
    s, e = compute_instruction_span(instrs[1], "alpha")
    assert bool(out["txt_mask"][1, s : e + 1].all().item())

    # Batch-vs-B=1 parity check on attn_grid, h_vis_grid, h_txt, h_ans
    # (On synthetic PIL canvases BF16 cuBLAS tiling gives ~0.985 on attn_grid; on real PNGs >0.9999.)
    out1 = qkv_encoder_08b.encode(imgs[0], instrs[0])
    assert torch.equal(out1["txt_mask"][0], out["txt_mask"][0])
    assert float(F.cosine_similarity(out1["attn_grid"][0].flatten(), out["attn_grid"][0].flatten(), dim=0)) > 0.98
    assert float(F.cosine_similarity(out1["h_vis_grid"][0].flatten(), out["h_vis_grid"][0].flatten(), dim=0)) > 0.995
    assert float(F.cosine_similarity(out1["h_ans"][0], out["h_ans"][0], dim=0)) > 0.998

    # Returned tensors are regular non-inference-mode tensors safe for autograd
    proj = torch.nn.Linear(48, 4, device=out["attn_grid"].device)
    loss = proj(out["attn_grid"]).pow(2).mean()
    loss.backward()
    assert proj.weight.grad is not None and torch.isfinite(proj.weight.grad).all()


def test_extract_sm_qkv_cache_end_to_end_live_vs_cache_parity(
    qkv_encoder_08b: JevQKVEncoder, tmp_path: Path
) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "extract_sm_qkv_cache.py"
    spec = importlib.util.spec_from_file_location("extract_sm_qkv_cache", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img_dir = tmp_path / "images_960x576" / "val"
    steps_dir = tmp_path / "steps"
    img_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)

    im0 = _make_960_ui((90, 80), "Submit")
    im1 = _make_960_ui((680, 410), "Next")
    im0.save(img_dir / "img0.png")
    im1.save(img_dir / "img1.png")

    records = [
        {"row_id": encode_sm_row_id("val", 0), "image_path": "images/val/img0.png", "instruction": "Click Submit."},
        {"row_id": encode_sm_row_id("val", 1), "image_path": "images/val/img0.png", "instruction": "Type 'alpha' into Box."},
        {"row_id": encode_sm_row_id("val", 2), "image_path": "images/val/img1.png", "instruction": "Click Next."},
    ]
    (steps_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    meta = mod.extract_qkv_split_cache(
        data_root=tmp_path,
        images_root=tmp_path / "images_960x576",
        split="val",
        tag="test08b_qkv960",
        encoder=qkv_encoder_08b,
        batch_size=2,
        num_workers=2,
        force=True,
    )
    assert meta["num_rows"] == 3
    assert meta["num_unique_imgs"] == 2
    assert meta["attn_channels"] == 48

    clear_qkv_cache_stores()
    lookup = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="test08b_qkv960", split="auto")
    ids = torch.tensor([encode_sm_row_id("val", i) for i in range(3)], dtype=torch.long)
    cached = lookup(ids)
    live = qkv_encoder_08b.encode([im0, im0, im1], [r["instruction"] for r in records], output_device="cpu")

    assert torch.equal(cached["txt_mask"], live["txt_mask"])
    for k, thresh in (("attn_grid", 0.98), ("h_vis_grid", 0.995), ("h_ans", 0.998)):
        cos = F.cosine_similarity(cached[k].flatten(1), live[k].flatten(1), dim=-1)
        assert float(cos.min().item()) > thresh, f"Low live-vs-cache cos on {k}: {cos}"
    cos_txt = F.cosine_similarity(
        cached["h_txt"][cached["txt_mask"]], live["h_txt"][live["txt_mask"]], dim=-1
    )
    assert float(cos_txt.min().item()) > 0.998
    clear_qkv_cache_stores()


def test_qkv_lookup_08b_and_4b_dims_deepcopy_sha256_and_multigpu(tmp_path: Path) -> None:
    clear_qkv_cache_stores()
    gt_tr, tr_steps = _write_fake_qkv_cache(
        tmp_path, tag="onejev4b_qkv960", split="train", n_rows=16, n_uimg=6, attn_c=128, dim=2560, seed=1
    )
    gt_va, _ = _write_fake_qkv_cache(
        tmp_path, tag="onejev4b_qkv960", split="val", n_rows=8, n_uimg=4, attn_c=128, dim=2560, seed=2
    )

    lookup = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="onejev4b_qkv960", split="auto")
    assert len(list(lookup.parameters())) == 0
    assert len(lookup.state_dict()) == 0

    mixed_ids = torch.tensor(
        [encode_sm_row_id("train", 3), encode_sm_row_id("val", 5)], dtype=torch.long
    )
    out_cpu = lookup(mixed_ids)
    assert out_cpu["attn_grid"].shape == (2, QKV_NUM_ATTN_TOKENS, 128)
    assert out_cpu["h_vis_grid"].shape == (2, QKV_NUM_VIS_TOKENS, 2560)
    assert out_cpu["h_txt"].shape == (2, QKV_MAX_TXT_LEN, 2560)
    assert out_cpu["txt_mask"].shape == (2, QKV_MAX_TXT_LEN)
    assert out_cpu["h_ans"].shape == (2, 2560)
    assert torch.equal(out_cpu["attn_grid"][0], gt_tr["attn_grid"][3].float())
    assert torch.equal(out_cpu["h_vis_grid"][0], gt_tr["h_vis_grid"][int(gt_tr["row_to_img"][3])].float())
    assert torch.equal(out_cpu["h_ans"][1], gt_va["h_ans"][5].float())

    # Deepcopy & pickle <16 KB
    cloned = copy.deepcopy(lookup)
    buf = io.BytesIO()
    torch.save(cloned, buf)
    assert buf.tell() < 16384

    # Concurrent GPU + CPU isolation (only touch cuda:1 if >=2 GPUs so cuda:0 stays free for training!)
    if torch.cuda.is_available():
        dev_str = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        def _run(d: str) -> None:
            o = lookup(mixed_ids.to(d))
            assert o["attn_grid"].device == torch.device(d)
            assert torch.equal(o["attn_grid"].cpu(), out_cpu["attn_grid"])
            assert torch.equal(o["h_vis_grid"].cpu(), out_cpu["h_vis_grid"])
            assert torch.equal(o["h_ans"].cpu(), out_cpu["h_ans"])

        with ThreadPoolExecutor(max_workers=3) as pool:
            for f in [pool.submit(_run, dev_str), pool.submit(_run, "cpu"), pool.submit(_run, dev_str)]:
                f.result()

    # SHA-256 staleness detection
    clear_qkv_cache_stores()
    tr_steps.write_text('{"corrupted": true}\n', encoding="utf-8")
    stale = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="onejev4b_qkv960", split="auto")
    with pytest.raises(ValueError, match="stale"):
        stale(torch.tensor([encode_sm_row_id("train", 0)], dtype=torch.long))
    clear_qkv_cache_stores()


def test_qkv_sharded_streaming_extraction_and_txt_dedup_parity(tmp_path: Path) -> None:
    """CPU-only verification of streaming sharded extraction, instruction_hash dedup, multi-worker merge, and lookup parity."""
    from unjev.vlm.qkv_encoder import (
        QKV_HOLO4_35B_A3B_MODEL_ID,
        QKV_HOLO_9B_MODEL_ID,
        QKV_ONEJEV_9B_MODEL_ID,
        QKV_SHARDED_LAYOUT,
        QKV_TAG_TO_MODEL_ID,
        compute_instruction_hash,
    )

    assert QKV_TAG_TO_MODEL_ID["holo31_9b_qkv960"] == QKV_HOLO_9B_MODEL_ID
    assert QKV_TAG_TO_MODEL_ID["onejev9b_qkv960"] == QKV_ONEJEV_9B_MODEL_ID
    assert QKV_TAG_TO_MODEL_ID["holo4_35b_a3b_qkv960"] == QKV_HOLO4_35B_A3B_MODEL_ID
    assert compute_instruction_hash(" Click Submit ") == compute_instruction_hash("Click Submit")

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "extract_sm_qkv_cache.py"
    spec = importlib.util.spec_from_file_location("extract_sm_qkv_cache_v2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Deterministic stub encoder (`attn_C=160, D=64`) mimicking Holo4-35B-A3B / 9B shapes on CPU
    class _StubEncoder:
        model_id = QKV_HOLO_9B_MODEL_ID
        device = torch.device("cpu")
        device_map = None
        width = QKV_IMAGE_WIDTH
        height = QKV_IMAGE_HEIGHT
        vis_pool_factor = 2
        num_attn_tokens = QKV_NUM_ATTN_TOKENS
        attn_channels = 160
        num_vis_tokens = QKV_NUM_VIS_TOKENS
        vis_dim = 64
        txt_dim = 64
        ans_dim = 64
        max_txt_len = QKV_MAX_TXT_LEN

        def encode(
            self,
            imgs: list[Image.Image],
            instrs: list[str],
            *,
            return_dtype: torch.dtype = torch.float16,
            output_device: str = "cpu",
        ) -> dict[str, torch.Tensor]:
            b = len(imgs)
            att = torch.empty((b, self.num_attn_tokens, self.attn_channels), dtype=return_dtype)
            vis = torch.empty((b, self.num_vis_tokens, self.vis_dim), dtype=return_dtype)
            txt = torch.zeros((b, self.max_txt_len, self.txt_dim), dtype=return_dtype)
            msk = torch.zeros((b, self.max_txt_len), dtype=torch.bool)
            ans = torch.empty((b, self.ans_dim), dtype=return_dtype)
            for i, (im, s) in enumerate(zip(imgs, instrs)):
                img_seed = int(np.asarray(im)[0, 0, 0]) + 1
                txt_seed = int(compute_instruction_hash(s)[:8], 16) % 100000
                g_img = torch.Generator().manual_seed(img_seed)
                g_txt = torch.Generator().manual_seed(txt_seed)
                g_pair = torch.Generator().manual_seed(img_seed * 131 + txt_seed)
                att[i] = torch.randn((self.num_attn_tokens, self.attn_channels), generator=g_pair).to(return_dtype)
                vis[i] = torch.randn((self.num_vis_tokens, self.vis_dim), generator=g_img).to(return_dtype)
                tl = 4 + (txt_seed % 12)
                txt[i, :tl] = torch.randn((tl, self.txt_dim), generator=g_txt).to(return_dtype)
                msk[i, :tl] = True
                ans[i] = torch.randn((self.ans_dim,), generator=g_pair).to(return_dtype)
            return {"attn_grid": att, "h_vis_grid": vis, "h_txt": txt, "txt_mask": msk, "h_ans": ans}

    # Build synthetic 25-row dataset with 7 unique images and 5 unique multi-step instructions
    img_dir = tmp_path / "images" / "train"
    steps_dir = tmp_path / "steps"
    img_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)
    for k in range(7):
        arr = np.full((32, 32, 3), k * 30 + 10, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_dir / f"im_{k}.png")

    instr_pool = [f"Complete multi-step workflow #{j} and submit." for j in range(5)]
    rows = [
        {
            "row_id": encode_sm_row_id("train", i),
            "image_path": f"images/train/im_{i % 7}.png",
            "instruction": instr_pool[i // 5],
        }
        for i in range(25)
    ]
    steps_path = steps_dir / "train.jsonl"
    steps_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stub = _StubEncoder()

    # 1. Single-file with instruction_hash dedup (`dedup_txt=True`)
    meta_single = mod.extract_qkv_split_cache(
        data_root=tmp_path,
        images_root=None,
        split="train",
        tag="holo9b_single",
        encoder=stub,
        batch_size=6,
        num_workers=2,
        force=True,
        shard_size=0,
        dedup_txt=True,
    )
    assert meta_single["num_rows"] == 25
    assert meta_single["num_unique_imgs"] == 7
    assert meta_single["num_unique_txt"] == 5
    assert meta_single["txt_dedup"] is True

    # 2. Streaming sharded extraction (`shard_size=8, vis_shard_size=3, txt_shard_size=2, dedup_txt=True`)
    meta_sharded = mod.extract_qkv_split_cache(
        data_root=tmp_path,
        images_root=None,
        split="train",
        tag="holo9b_sharded",
        encoder=stub,
        batch_size=5,
        num_workers=2,
        force=True,
        shard_size=8,
        vis_shard_size=3,
        txt_shard_size=2,
        dedup_txt=True,
    )
    assert meta_sharded["layout"] == QKV_SHARDED_LAYOUT
    assert meta_sharded["num_rows"] == 25
    assert meta_sharded["num_unique_imgs"] == 7
    assert meta_sharded["num_unique_txt"] == 5
    assert len(meta_sharded["shards"]) == 4  # 8 + 8 + 8 + 1
    assert len(meta_sharded["vis_shards"]) == 3  # 3 + 3 + 1
    assert len(meta_sharded["txt_shards"]) == 3  # 2 + 2 + 1

    # 3. Simulated 2-worker parallel streaming merge (tests non-zero vis_idx_offset & txt_idx_offset!)
    sdir_2w = tmp_path / "cache" / "holo9b_2w_train_shards"
    wr0 = mod._stream_extract_range_to_shards(
        rows=rows,
        start_row=0,
        end_row=12,
        data_root=tmp_path,
        images_root=None,
        encoder=stub,
        shards_dir=sdir_2w,
        worker_prefix="w0_",
        shard_size=7,
        vis_shard_size=4,
        txt_shard_size=2,
        dedup_txt=True,
        batch_size=4,
        num_workers=2,
        label="w0",
    )
    wr1 = mod._stream_extract_range_to_shards(
        rows=rows,
        start_row=12,
        end_row=25,
        data_root=tmp_path,
        images_root=None,
        encoder=stub,
        shards_dir=sdir_2w,
        worker_prefix="w1_",
        shard_size=7,
        vis_shard_size=4,
        txt_shard_size=2,
        dedup_txt=True,
        batch_size=4,
        num_workers=2,
        label="w1",
    )
    meta_2w = mod._finalize_sharded_manifest(
        data_root=tmp_path,
        images_root=None,
        split="train",
        tag="holo9b_2w",
        model_id=stub.model_id,
        width=stub.width,
        height=stub.height,
        vis_pool_factor=stub.vis_pool_factor,
        shard_size=7,
        dedup_txt=True,
        steps_sha=sha256_file(steps_path),
        manifest_sha=None,
        worker_results=[wr0, wr1],
        elapsed_sec=0.1,
    )
    assert meta_2w["num_rows"] == 25
    assert any(e["vis_idx_offset"] > 0 for e in meta_2w["shards"])
    assert any(e["txt_idx_offset"] > 0 for e in meta_2w["shards"])

    # Verify bit-exact parity across all 3 layouts (mmap AND resident modes!) on shuffled batch
    clear_qkv_cache_stores()
    order = [24, 0, 12, 7, 15, 3, 19, 11, 8, 22]
    ids = torch.tensor([encode_sm_row_id("train", i) for i in order], dtype=torch.long)

    l_single_mmap = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="holo9b_single", resident_on_cpu=False)
    l_single_res = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="holo9b_single", resident_on_cpu=True)
    l_sh_mmap = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="holo9b_sharded", resident_on_cpu=False)
    l_sh_res = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="holo9b_sharded", resident_on_cpu=True)
    l_2w_mmap = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="holo9b_2w", resident_on_cpu=False)
    l_2w_res = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="holo9b_2w", resident_on_cpu=True)

    ref = l_single_mmap(ids)
    for other_name, other_out in [
        ("single_res", l_single_res(ids)),
        ("sharded_mmap", l_sh_mmap(ids)),
        ("sharded_res", l_sh_res(ids)),
        ("2w_mmap", l_2w_mmap(ids)),
        ("2w_res", l_2w_res(ids)),
    ]:
        for k in ("attn_grid", "h_vis_grid", "h_txt", "txt_mask", "h_ans"):
            assert torch.equal(ref[k], other_out[k]), f"Mismatch on {other_name}/{k}"

    # Verify deepcopy & pickle <16KB on sharded lookup + SHA-256 staleness rejection
    buf = io.BytesIO()
    torch.save(copy.deepcopy(l_sh_mmap), buf)
    assert buf.tell() < 16384

    clear_qkv_cache_stores()
    steps_path.write_text('{"corrupted": true}\n', encoding="utf-8")
    stale = JevQKVLookup(cache_dir=str(tmp_path / "cache"), tag="holo9b_sharded", verify_sha256=True)
    with pytest.raises(ValueError, match="stale"):
        stale(torch.tensor([encode_sm_row_id("train", 0)], dtype=torch.long))
    clear_qkv_cache_stores()


def test_qkv_qwen35_moe_rope_resolver_and_hook_contract() -> None:
    """CPU-only verification that Qwen3_5Moe (Holo4-35B-A3B) resolves matching RoPE & attention hooks."""
    import inspect
    import transformers.models.qwen3_5.modeling_qwen3_5 as m35
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as m35moe
    from unjev.vlm.qkv_encoder import _resolve_qwen35_rope_helpers

    rope_fn, rep_fn = _resolve_qwen35_rope_helpers(m35moe.__name__)
    assert rope_fn is m35moe.apply_rotary_pos_emb
    assert rep_fn is m35moe.repeat_kv

    s_dense = inspect.getsource(m35.Qwen3_5Attention.forward).replace("Qwen3_5", "X")
    s_moe = inspect.getsource(m35moe.Qwen3_5MoeAttention.forward).replace("Qwen3_5Moe", "X")
    assert s_dense == s_moe


def test_qkv_nonresident_dedup_and_pinned_cuda_parity(tmp_path: Path) -> None:
    """Verify non-resident single-file & sharded QKV lookup with duplicate rows/imgs/txts and varying batch sizes."""
    from unjev.vlm.qkv_encoder import QKV_SHARDED_LAYOUT, qkv_cache_shards_dir

    clear_qkv_cache_stores()
    # 1. Single-file cache with repeated img/row indices
    gt, _ = _write_fake_qkv_cache(
        tmp_path, tag="onejev4b_qkv960", split="train", n_rows=20, n_uimg=5, attn_c=16, dim=64, seed=77
    )
    lk = JevQKVLookup(
        cache_dir=str(tmp_path / "cache"),
        tag="onejev4b_qkv960",
        split="auto",
        resident_on_cuda=False,
        resident_on_cpu=False,
    )
    # Include heavy duplicates across rows & images + varying batch sizes
    batches = [
        torch.tensor([encode_sm_row_id("train", i) for i in [3, 3, 7, 1, 7, 3, 12, 1, 0, 19, 12, 3]], dtype=torch.long),
        torch.tensor([encode_sm_row_id("train", i) for i in [5, 5, 5]], dtype=torch.long),
        torch.tensor([encode_sm_row_id("train", i) for i in list(range(20)) + [0, 2, 4, 6]], dtype=torch.long),
    ]
    refs = []
    for b in batches:
        out_cpu = lk(b)
        local = b.tolist()
        img_ids = [int(gt["row_to_img"][i]) for i in local]
        assert out_cpu["attn_grid"].dtype == torch.float32
        assert out_cpu["txt_mask"].dtype == torch.bool
        assert torch.equal(out_cpu["attn_grid"], gt["attn_grid"][local].float())
        assert torch.equal(out_cpu["h_vis_grid"], gt["h_vis_grid"][img_ids].float())
        assert torch.equal(out_cpu["h_txt"], gt["h_txt"][local].float())
        assert torch.equal(out_cpu["txt_mask"], gt["txt_mask"][local].bool())
        assert torch.equal(out_cpu["h_ans"], gt["h_ans"][local].float())
        refs.append(out_cpu)

    # 2. Sharded v2 cache with txt_dedup=True
    sdir = qkv_cache_shards_dir(tmp_path / "cache", "sharded_test", "train")
    sdir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(123)
    vis0 = torch.randn((3, QKV_NUM_VIS_TOKENS, 64), generator=gen, dtype=torch.float16)
    vis1 = torch.randn((2, QKV_NUM_VIS_TOKENS, 64), generator=gen, dtype=torch.float16)
    txt0 = torch.randn((2, QKV_MAX_TXT_LEN, 64), generator=gen, dtype=torch.float16)
    msk0 = torch.ones((2, QKV_MAX_TXT_LEN), dtype=torch.bool)
    msk0[:, 10:] = False
    txt1 = torch.randn((2, QKV_MAX_TXT_LEN, 64), generator=gen, dtype=torch.float16)
    msk1 = torch.ones((2, QKV_MAX_TXT_LEN), dtype=torch.bool)
    msk1[:, 15:] = False
    save_file({"h_vis_grid": vis0}, str(sdir / "vis_0.safetensors"))
    save_file({"h_vis_grid": vis1}, str(sdir / "vis_1.safetensors"))
    save_file({"h_txt": txt0, "txt_mask": msk0}, str(sdir / "txt_0.safetensors"))
    save_file({"h_txt": txt1, "txt_mask": msk1}, str(sdir / "txt_1.safetensors"))
    att0 = torch.randn((6, QKV_NUM_ATTN_TOKENS, 16), generator=gen, dtype=torch.float16)
    ans0 = torch.randn((6, 64), generator=gen, dtype=torch.float16)
    r2i0 = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
    r2t0 = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.int32)
    save_file({"attn_grid": att0, "h_ans": ans0, "row_to_img": r2i0, "row_to_txt": r2t0}, str(sdir / "row_0.safetensors"))
    att1 = torch.randn((4, QKV_NUM_ATTN_TOKENS, 16), generator=gen, dtype=torch.float16)
    ans1 = torch.randn((4, 64), generator=gen, dtype=torch.float16)
    r2i1 = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    r2t1 = torch.tensor([0, 1, 1, 0], dtype=torch.int32)
    save_file({"attn_grid": att1, "h_ans": ans1, "row_to_img": r2i1, "row_to_txt": r2t1}, str(sdir / "row_1.safetensors"))
    meta = {
        "layout": QKV_SHARDED_LAYOUT,
        "num_rows": 10,
        "txt_dedup": True,
        "shards": [
            {"file": "row_0.safetensors", "row_start": 0, "num_rows": 6, "vis_idx_offset": 0, "txt_idx_offset": 0},
            {"file": "row_1.safetensors", "row_start": 6, "num_rows": 4, "vis_idx_offset": 3, "txt_idx_offset": 2},
        ],
        "vis_shards": [
            {"file": "vis_0.safetensors", "idx_start": 0, "count": 3},
            {"file": "vis_1.safetensors", "idx_start": 3, "count": 2},
        ],
        "txt_shards": [
            {"file": "txt_0.safetensors", "idx_start": 0, "count": 2},
            {"file": "txt_1.safetensors", "idx_start": 2, "count": 2},
        ],
    }
    qkv_cache_metadata_path(tmp_path / "cache", "sharded_test", "train").write_text(json.dumps(meta), encoding="utf-8")
    lk_sh = JevQKVLookup(
        cache_dir=str(tmp_path / "cache"),
        tag="sharded_test",
        split="auto",
        resident_on_cuda=False,
        resident_on_cpu=False,
        verify_sha256=False,
    )
    sh_batches = [
        torch.tensor([encode_sm_row_id("train", i) for i in [0, 9, 0, 6, 3, 9, 7, 2]], dtype=torch.long),
        torch.tensor([encode_sm_row_id("train", i) for i in [8, 8]], dtype=torch.long),
        torch.tensor([encode_sm_row_id("train", i) for i in list(range(10)) + [9, 0]], dtype=torch.long),
    ]
    sh_refs = [lk_sh(b) for b in sh_batches]

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        # Back-to-back calls with growing/shrinking sizes verify event-guarded pinned buffer reuse
        gpu_outs = [lk(b.to(dev)) for b in batches]
        for ref, out_g in zip(refs, gpu_outs):
            for k in ref:
                assert out_g[k].device == dev and out_g[k].dtype == ref[k].dtype
                assert torch.equal(out_g[k].cpu(), ref[k]), f"Single-file CUDA mismatch on {k}"

        sh_gpu_outs = [lk_sh(b.to(dev)) for b in sh_batches]
        for ref, out_g in zip(sh_refs, sh_gpu_outs):
            for k in ref:
                assert out_g[k].device == dev and out_g[k].dtype == ref[k].dtype
                assert torch.equal(out_g[k].cpu(), ref[k]), f"Sharded CUDA mismatch on {k}"

        # Concurrent multi-thread non-resident CUDA + CPU stress check
        def _stress(lookup_mod: JevQKVLookup, b_t: torch.Tensor, ref_d: dict[str, torch.Tensor], d_str: str) -> None:
            for _ in range(5):
                o = lookup_mod(b_t.to(d_str))
                for k in ref_d:
                    assert torch.equal(o[k].cpu(), ref_d[k])

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(_stress, lk, batches[0], refs[0], "cuda:0"),
                pool.submit(_stress, lk, batches[2], refs[2], "cuda:0"),
                pool.submit(_stress, lk_sh, sh_batches[0], sh_refs[0], "cuda:0"),
                pool.submit(_stress, lk_sh, sh_batches[2], sh_refs[2], "cpu"),
            ]
            for f in futs:
                f.result()

    clear_qkv_cache_stores()


