#!/usr/bin/env python3
"""Extract single-pass Q_ans @ K_vis^T (960x576) safetensors caches for unjev/sm & unjev/md.

Supports any Apache-2.0 Qwen3.5 / Qwen3.5-MoE backbone:
  - Dense 0.8B / 4B / 9B (`OmniJev/OneJev1.6-{0.8B,4B,9B}`, `Hcompany/Holo-3.1-{0.8B,4B,9B}`)
  - Sparse MoE (`Hcompany/Holo4-35B-A3B`, `Hcompany/Holo-3.1-35B-A3B`, `Qwen/Qwen3.5-35B-A3B`)
    via `--device-map auto` across multi-GPU hosts.

Supports TWO storage layouts transparently read by `JevQKVLookup`:
  1. Single-file (`--shard-size 0`, ideal for small splits like `val`/holdouts):
     `{data_root}/cache/{tag}_{split}.safetensors` + `{tag}_{split}.json`
     with `image_path` dedup (`row_to_img`) and optional `instruction_hash` dedup (`--dedup-txt`).
  2. Sharded streaming (`--shard-size 10000`, ideal for 80k–100k `md` `train`, `<4 GiB` peak host RAM!):
     `{data_root}/cache/{tag}_{split}.json` (`layout="sharded_v2"`) + `{tag}_{split}_shards/`:
       - `rows_*.safetensors`: `[M, 540, C_heads]` `attn_grid`, `[M, D]` `h_ans`, `row_to_img`, `row_to_txt`
       - `vis_*.safetensors`:  deduplicated `[V, 135, D]` `h_vis_grid` flushed incrementally
       - `txt_*.safetensors`:  deduplicated `[T, 64, D]` `h_txt` + `[T, 64]` `txt_mask` flushed incrementally
     Multi-GPU `--devices 0,1` parallel workers stream directly into `{tag}_{split}_shards/` and the
     parent merges JSON manifests with ZERO float tensors loaded into host RAM!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from unjev.vlm.qkv_encoder import (
    QKV_CACHE_VERSION,
    QKV_DEFAULT_MODEL_ID,
    QKV_DEFAULT_TAG,
    QKV_IMAGE_HEIGHT,
    QKV_IMAGE_WIDTH,
    QKV_MAX_TXT_LEN,
    QKV_SHARDED_LAYOUT,
    QKV_VIS_POOL_FACTOR,
    JevQKVEncoder,
    compute_instruction_hash,
    qkv_cache_metadata_path,
    qkv_cache_safetensors_path,
    qkv_cache_shards_dir,
    resolve_qkv_shard_path,
)
from unjev.vlm.visual101m import (
    SM_SPLIT_ORDER,
    SM_SPLIT_ROW_STRIDE,
    SM_SPLIT_TO_ID,
    sha256_file,
)


def _load_steps(steps_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with steps_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_image_path(data_root: Path, images_root: Path | None, row: dict[str, Any]) -> Path:
    raw = str(row.get("image_path") or row.get("image") or row.get("screenshot_path") or "")
    if not raw:
        raise KeyError(f"Step record missing image_path: keys={sorted(row.keys())}")
    if images_root is not None:
        rel = raw
        if rel.startswith("images/"):
            cand = images_root / rel[len("images/") :]
            if cand.is_file():
                return cand
        cand2 = images_root / rel
        if cand2.is_file():
            return cand2
        raise FileNotFoundError(
            f"Image not found under --images-root {images_root}: tried {raw!r}"
        )
    p = Path(raw)
    return p if p.is_absolute() else (data_root / p)


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_safetensors(
    path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None
) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.tmp")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp), metadata=metadata)
    os.replace(tmp, path)
    return sha256_file(path), int(path.stat().st_size)


def _check_finite_dict(tensors: dict[str, torch.Tensor], ctx: str) -> None:
    for name, tensor in tensors.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite values detected in {ctx}/{name}")


def _validate_row_order(rows: list[dict[str, Any]], split: str, steps_path: Path) -> None:
    if not rows:
        raise ValueError(f"Split {split!r} has 0 rows in {steps_path}")
    for idx, row in enumerate(rows):
        if "row_id" in row:
            rid = int(row["row_id"])
            expected_global = SM_SPLIT_TO_ID[split] * SM_SPLIT_ROW_STRIDE + idx
            if rid != idx and rid != expected_global:
                raise ValueError(f"Row order mismatch in {steps_path} line {idx}: row_id={rid}")


# ---------------------------------------------------------------------------
# Streaming Sharded Extraction (<4 GiB Peak Host RAM for 100k+ md rows)
# ---------------------------------------------------------------------------

def _stream_extract_range_to_shards(
    *,
    rows: list[dict[str, Any]],
    start_row: int,
    end_row: int,
    data_root: Path,
    images_root: Path | None,
    encoder: JevQKVEncoder,
    shards_dir: Path,
    worker_prefix: str,
    shard_size: int,
    vis_shard_size: int,
    txt_shard_size: int,
    dedup_txt: bool,
    batch_size: int,
    num_workers: int,
    label: str,
) -> dict[str, Any]:
    """Stream rows `[start_row, end_row)` into bounded safetensors shards with `<4 GiB` peak RAM."""
    shards_dir.mkdir(parents=True, exist_ok=True)
    sub = rows[start_row:end_row]
    n_total = len(sub)
    n_attn = int(encoder.num_attn_tokens)
    c_attn = int(encoder.attn_channels)
    n_vis = int(encoder.num_vis_tokens)
    d_vis = int(encoder.vis_dim)
    max_txt = int(encoder.max_txt_len)
    d_txt = int(encoder.txt_dim)
    d_ans = int(encoder.ans_dim)

    row_entries: list[dict[str, Any]] = []
    vis_entries: list[dict[str, Any]] = []
    txt_entries: list[dict[str, Any]] = []

    img_to_uid: dict[str, int] = {}
    txt_to_uid: dict[str, int] = {}

    vis_buf: list[torch.Tensor] = []
    vis_next_global = 0
    vis_shard_idx = 0

    txt_buf_h: list[torch.Tensor] = []
    txt_buf_m: list[torch.Tensor] = []
    txt_next_global = 0
    txt_shard_idx = 0

    txt_tok_sum = 0.0
    txt_tok_max = 0
    t0 = time.perf_counter()
    processed = 0

    def _flush_vis() -> None:
        nonlocal vis_shard_idx, vis_buf
        if not vis_buf:
            return
        cat = torch.stack(vis_buf, dim=0).contiguous()
        idx_start = vis_next_global - int(cat.shape[0])
        fname = f"vis_{worker_prefix}{vis_shard_idx:03d}.safetensors"
        _check_finite_dict({"h_vis_grid": cat}, f"{label}/{fname}")
        sha, sz = _atomic_save_safetensors(shards_dir / fname, {"h_vis_grid": cat})
        vis_entries.append(
            {
                "file": fname,
                "idx_start": idx_start,
                "idx_end": vis_next_global,
                "num_items": int(cat.shape[0]),
                "sha256": sha,
                "size_bytes": sz,
            }
        )
        vis_shard_idx += 1
        vis_buf = []
        del cat
        gc.collect()

    def _flush_txt() -> None:
        nonlocal txt_shard_idx, txt_buf_h, txt_buf_m
        if not txt_buf_h:
            return
        cat_h = torch.stack(txt_buf_h, dim=0).contiguous()
        cat_m = torch.stack(txt_buf_m, dim=0).contiguous()
        idx_start = txt_next_global - int(cat_h.shape[0])
        fname = f"txt_{worker_prefix}{txt_shard_idx:03d}.safetensors"
        _check_finite_dict({"h_txt": cat_h}, f"{label}/{fname}")
        sha, sz = _atomic_save_safetensors(shards_dir / fname, {"h_txt": cat_h, "txt_mask": cat_m})
        txt_entries.append(
            {
                "file": fname,
                "idx_start": idx_start,
                "idx_end": txt_next_global,
                "num_items": int(cat_h.shape[0]),
                "sha256": sha,
                "size_bytes": sz,
            }
        )
        txt_shard_idx += 1
        txt_buf_h = []
        txt_buf_m = []
        del cat_h, cat_m
        gc.collect()

    row_shard_idx = 0
    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
        for chunk_off in range(0, n_total, shard_size):
            chunk_end = min(chunk_off + shard_size, n_total)
            m = chunk_end - chunk_off
            chunk_rows = sub[chunk_off:chunk_end]
            chunk_paths = [_resolve_image_path(data_root, images_root, r) for r in chunk_rows]
            chunk_instrs = [str(r["instruction"]).strip() for r in chunk_rows]

            att_chunk = torch.empty((m, n_attn, c_attn), dtype=torch.float16)
            ans_chunk = torch.empty((m, d_ans), dtype=torch.float16)
            r2i_chunk = torch.empty((m,), dtype=torch.int32)
            r2t_chunk = torch.empty((m,), dtype=torch.int32) if dedup_txt else None
            txt_chunk = None if dedup_txt else torch.empty((m, max_txt, d_txt), dtype=torch.float16)
            msk_chunk = None if dedup_txt else torch.empty((m, max_txt), dtype=torch.bool)

            for st in range(0, m, batch_size):
                ed = min(st + batch_size, m)
                imgs = list(pool.map(_load_rgb, chunk_paths[st:ed]))
                out = encoder.encode(
                    imgs,
                    chunk_instrs[st:ed],
                    return_dtype=torch.float16,
                    output_device="cpu",
                )
                att_chunk[st:ed] = out["attn_grid"]
                ans_chunk[st:ed] = out["h_ans"]

                vis_out = out["h_vis_grid"]
                txt_out = out["h_txt"]
                msk_out = out["txt_mask"]

                for bi in range(ed - st):
                    li = st + bi
                    tl = int(msk_out[bi].sum().item())
                    txt_tok_sum += float(tl)
                    if tl > txt_tok_max:
                        txt_tok_max = tl

                    img_key = str(chunk_paths[li])
                    vuid = img_to_uid.get(img_key)
                    if vuid is None:
                        vuid = vis_next_global
                        img_to_uid[img_key] = vuid
                        vis_next_global += 1
                        vis_buf.append(vis_out[bi].clone())
                        if len(vis_buf) >= vis_shard_size:
                            _flush_vis()
                    r2i_chunk[li] = vuid

                    if dedup_txt:
                        assert r2t_chunk is not None
                        t_key = compute_instruction_hash(chunk_instrs[li])
                        tuid = txt_to_uid.get(t_key)
                        if tuid is None:
                            tuid = txt_next_global
                            txt_to_uid[t_key] = tuid
                            txt_next_global += 1
                            txt_buf_h.append(txt_out[bi].clone())
                            txt_buf_m.append(msk_out[bi].clone())
                            if len(txt_buf_h) >= txt_shard_size:
                                _flush_txt()
                        r2t_chunk[li] = tuid
                    else:
                        assert txt_chunk is not None and msk_chunk is not None
                        txt_chunk[li] = txt_out[bi]
                        msk_chunk[li] = msk_out[bi]

                processed += ed - st
                if processed == n_total or ((processed // max(1, batch_size)) % 40 == 0):
                    el = time.perf_counter() - t0
                    rate = processed / max(el, 1e-6)
                    eta = (n_total - processed) / max(rate, 1e-6)
                    print(
                        f"  {label}: {processed}/{n_total} ({rate:.1f} rows/s, "
                        f"uimg={vis_next_global}, utxt={txt_next_global if dedup_txt else processed}, "
                        f"elapsed {el:.1f}s, eta {eta:.1f}s)",
                        flush=True,
                    )

            row_payload: dict[str, torch.Tensor] = {
                "attn_grid": att_chunk,
                "h_ans": ans_chunk,
                "row_to_img": r2i_chunk,
            }
            if dedup_txt:
                assert r2t_chunk is not None
                row_payload["row_to_txt"] = r2t_chunk
            else:
                assert txt_chunk is not None and msk_chunk is not None
                row_payload["h_txt"] = txt_chunk
                row_payload["txt_mask"] = msk_chunk

            fname = f"rows_{worker_prefix}{row_shard_idx:03d}.safetensors"
            _check_finite_dict(row_payload, f"{label}/{fname}")
            sha, sz = _atomic_save_safetensors(shards_dir / fname, row_payload)
            row_entries.append(
                {
                    "file": fname,
                    "row_start": start_row + chunk_off,
                    "row_end": start_row + chunk_end,
                    "num_rows": m,
                    "vis_idx_offset": 0,
                    "txt_idx_offset": 0,
                    "sha256": sha,
                    "size_bytes": sz,
                }
            )
            row_shard_idx += 1
            del row_payload, att_chunk, ans_chunk, r2i_chunk, r2t_chunk, txt_chunk, msk_chunk
            gc.collect()

    _flush_vis()
    if dedup_txt:
        _flush_txt()

    return {
        "row_entries": row_entries,
        "vis_entries": vis_entries,
        "txt_entries": txt_entries,
        "num_rows": n_total,
        "num_unique_imgs": vis_next_global,
        "num_unique_txt": txt_next_global if dedup_txt else n_total,
        "attn_channels": c_attn,
        "hidden_size": d_vis,
        "txt_tok_sum": txt_tok_sum,
        "txt_tok_max": txt_tok_max,
    }


def _load_prev_state_for_append(
    *,
    cache_dir: Path,
    prev_meta_path: Path,
    data_root: Path,
    target_split: str,
    target_rows: list[dict[str, Any]],
    tag: str,
    model_id: str,
    width: int,
    height: int,
    vis_pool_factor: int,
) -> dict[str, Any]:
    """Validate `--append-from` manifest + exact prefix parity and build cross-dir shard entries (0 bytes copied!)."""
    meta_p = prev_meta_path.expanduser().resolve()
    if not meta_p.is_file():
        raise FileNotFoundError(f"--append-from manifest not found: {meta_p}")
    prev_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    prev_split = str(prev_meta["split"])
    if prev_split == target_split:
        raise ValueError(
            f"--append-from prev split ({prev_split!r}) must differ from target split ({target_split!r}) "
            f"to avoid touching existing shards!"
        )
    for field, expected in (
        ("tag", tag),
        ("model_id", model_id),
        ("cache_version", QKV_CACHE_VERSION),
        ("width", width),
        ("height", height),
        ("vis_pool_factor", vis_pool_factor),
    ):
        if prev_meta.get(field) != expected:
            raise ValueError(
                f"--append-from mismatch on {field}: prev={prev_meta.get(field)!r} vs requested={expected!r}"
            )

    prev_n = int(prev_meta["num_rows"])
    if len(target_rows) < prev_n:
        raise ValueError(
            f"Target split {target_split!r} has {len(target_rows)} rows < prev {prev_split!r} num_rows={prev_n}"
        )

    prev_steps_path = data_root / "steps" / f"{prev_split}.jsonl"
    if not prev_steps_path.is_file():
        raise FileNotFoundError(f"Missing prev split steps JSONL for prefix verification: {prev_steps_path}")
    prev_rows = _load_steps(prev_steps_path)
    if len(prev_rows) != prev_n:
        raise ValueError(
            f"Prev steps {prev_steps_path} has {len(prev_rows)} rows != prev manifest num_rows={prev_n}"
        )
    for idx in range(prev_n):
        img_a = str(target_rows[idx].get("image_path") or target_rows[idx].get("image") or "")
        img_b = str(prev_rows[idx].get("image_path") or prev_rows[idx].get("image") or "")
        ins_a = str(target_rows[idx].get("instruction") or "").strip()
        ins_b = str(prev_rows[idx].get("instruction") or "").strip()
        if img_a != img_b or ins_a != ins_b:
            raise ValueError(
                f"Prefix mismatch at row {idx} between {target_split!r} and {prev_split!r}: "
                f"img=({img_a!r} vs {img_b!r}), instr=({ins_a[:60]!r} vs {ins_b[:60]!r})"
            )

    prev_txt_dedup = bool(prev_meta.get("txt_dedup", False))
    prev_uimg = int(prev_meta["num_unique_imgs"])
    prev_utxt = int(prev_meta.get("num_unique_txt", prev_n))

    if prev_meta.get("layout") == QKV_SHARDED_LAYOUT:
        prev_sdir_name = str(prev_meta.get("shards_dir") or qkv_cache_shards_dir(cache_dir, tag, prev_split).name)
        prev_sdir = cache_dir / prev_sdir_name

        def _qualify(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for e in entries:
                item = dict(e)
                p = resolve_qkv_shard_path(cache_dir, prev_sdir, item)
                if not p.is_file():
                    raise FileNotFoundError(f"Missing prev shard referenced by {meta_p}: {p}")
                if "dir" not in item and "/" not in str(item["file"]):
                    item["file"] = f"{prev_sdir_name}/{item['file']}"
                out.append(item)
            return out

        row_entries = _qualify(list(prev_meta["shards"]))
        vis_entries = _qualify(list(prev_meta["vis_shards"]))
        txt_entries = _qualify(list(prev_meta.get("txt_shards") or []))
    else:
        st_name = str(prev_meta["cache_file"])
        st_path = cache_dir / st_name
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing prev single_v1 safetensors referenced by {meta_p}: {st_path}")
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
        req = {"attn_grid", "h_ans", "h_vis_grid", "row_to_img", "h_txt", "txt_mask"}
        if prev_txt_dedup:
            req.add("row_to_txt")
        missing = sorted(req - keys)
        if missing:
            raise ValueError(f"Prev single_v1 cache {st_path} missing required keys for sharded append: {missing}")
        rel_file = f"./{st_name}"
        st_sz = int(prev_meta.get("size_bytes") or st_path.stat().st_size)
        st_sha = prev_meta.get("safetensors_sha256")
        row_entries = [
            {
                "file": rel_file,
                "row_start": 0,
                "row_end": prev_n,
                "num_rows": prev_n,
                "vis_idx_offset": 0,
                "txt_idx_offset": 0,
                "sha256": st_sha,
                "size_bytes": st_sz,
            }
        ]
        vis_entries = [
            {
                "file": rel_file,
                "idx_start": 0,
                "idx_end": prev_uimg,
                "num_items": prev_uimg,
                "sha256": st_sha,
                "size_bytes": st_sz,
            }
        ]
        txt_entries = (
            [
                {
                    "file": rel_file,
                    "idx_start": 0,
                    "idx_end": prev_utxt,
                    "num_items": prev_utxt,
                    "sha256": st_sha,
                    "size_bytes": st_sz,
                }
            ]
            if prev_txt_dedup
            else []
        )

    return {
        "prev_split": prev_split,
        "prev_meta_file": meta_p.name,
        "num_rows": prev_n,
        "num_unique_imgs": prev_uimg,
        "num_unique_txt": prev_utxt,
        "txt_dedup": prev_txt_dedup,
        "attn_channels": int(prev_meta["attn_channels"]),
        "hidden_size": int(prev_meta["vis_dim"]),
        "txt_tok_sum": float(prev_meta.get("mean_txt_tokens", 0.0)) * float(prev_n),
        "txt_tok_max": int(prev_meta.get("max_txt_tokens_seen", 0)),
        "row_entries": row_entries,
        "vis_entries": vis_entries,
        "txt_entries": txt_entries,
    }


def _finalize_sharded_manifest(
    *,
    data_root: Path,
    images_root: Path | None,
    split: str,
    tag: str,
    model_id: str,
    width: int,
    height: int,
    vis_pool_factor: int,
    shard_size: int,
    dedup_txt: bool,
    steps_sha: str,
    manifest_sha: str | None,
    worker_results: list[dict[str, Any]],
    elapsed_sec: float,
    prev_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge 1 or more streaming worker JSON manifests (plus optional `--append-from` prefix) without loading floats."""
    cache_dir = data_root / "cache"
    shards_dir = qkv_cache_shards_dir(cache_dir, tag, split)
    out_meta = qkv_cache_metadata_path(cache_dir, tag, split)

    merged_rows: list[dict[str, Any]] = list(prev_state["row_entries"]) if prev_state is not None else []
    merged_vis: list[dict[str, Any]] = list(prev_state["vis_entries"]) if prev_state is not None else []
    merged_txt: list[dict[str, Any]] = list(prev_state["txt_entries"]) if prev_state is not None else []

    vis_offset = int(prev_state["num_unique_imgs"]) if prev_state is not None else 0
    txt_offset = int(prev_state["num_unique_txt"]) if (prev_state is not None and dedup_txt) else 0
    total_rows = int(prev_state["num_rows"]) if prev_state is not None else 0
    txt_tok_sum = float(prev_state["txt_tok_sum"]) if prev_state is not None else 0.0
    txt_tok_max = int(prev_state["txt_tok_max"]) if prev_state is not None else 0

    for wr in worker_results:
        for re_item in wr["row_entries"]:
            item = dict(re_item)
            item["vis_idx_offset"] = int(vis_offset)
            item["txt_idx_offset"] = int(txt_offset) if dedup_txt else 0
            merged_rows.append(item)
        for ve_item in wr["vis_entries"]:
            item = dict(ve_item)
            item["idx_start"] = int(item["idx_start"]) + vis_offset
            item["idx_end"] = int(item["idx_end"]) + vis_offset
            merged_vis.append(item)
        for te_item in wr["txt_entries"]:
            item = dict(te_item)
            item["idx_start"] = int(item["idx_start"]) + txt_offset
            item["idx_end"] = int(item["idx_end"]) + txt_offset
            merged_txt.append(item)
        vis_offset += int(wr["num_unique_imgs"])
        if dedup_txt:
            txt_offset += int(wr["num_unique_txt"])
        total_rows += int(wr["num_rows"])
        txt_tok_sum += float(wr["txt_tok_sum"])
        txt_tok_max = max(txt_tok_max, int(wr["txt_tok_max"]))

    merged_rows.sort(key=lambda e: int(e["row_start"]))
    # Deduplicate size_bytes by resolved file path (single_v1 reused across row/vis/txt counted once!)
    seen_files: set[Path] = set()
    total_bytes = 0
    for grp in (merged_rows, merged_vis, merged_txt):
        for entry in grp:
            rp = resolve_qkv_shard_path(cache_dir, shards_dir, entry).resolve()
            if rp not in seen_files:
                seen_files.add(rp)
                total_bytes += int(entry["size_bytes"])

    if worker_results:
        attn_channels = int(worker_results[0]["attn_channels"])
        hidden_size = int(worker_results[0]["hidden_size"])
    else:
        assert prev_state is not None
        attn_channels = int(prev_state["attn_channels"])
        hidden_size = int(prev_state["hidden_size"])
    attn_gh, attn_gw = height // 32, width // 32
    vis_gh, vis_gw = attn_gh // vis_pool_factor, attn_gw // vis_pool_factor

    meta_payload: dict[str, Any] = {
        "schema_version": 2,
        "layout": QKV_SHARDED_LAYOUT,
        "cache_version": QKV_CACHE_VERSION,
        "cache_file": shards_dir.name,
        "shards_dir": shards_dir.name,
        "tag": tag,
        "split": split,
        "split_id": SM_SPLIT_TO_ID[split],
        "split_row_stride": SM_SPLIT_ROW_STRIDE,
        "num_rows": total_rows,
        "num_unique_imgs": vis_offset,
        "num_unique_txt": txt_offset if dedup_txt else total_rows,
        "txt_dedup": bool(dedup_txt),
        "shard_size": int(shard_size),
        "model_id": model_id,
        "width": width,
        "height": height,
        "attn_grid_shape": [attn_gh, attn_gw],
        "vis_grid_shape": [vis_gh, vis_gw],
        "attn_channels": attn_channels,
        "vis_dim": hidden_size,
        "txt_dim": hidden_size,
        "ans_dim": hidden_size,
        "vis_pool_factor": vis_pool_factor,
        "max_txt_len": QKV_MAX_TXT_LEN,
        "images_root": str(images_root) if images_root is not None else str(data_root / "images"),
        "steps_sha256": steps_sha,
        "manifest_sha256": manifest_sha,
        "safetensors_sha256": None,
        "size_bytes": total_bytes,
        "shards": merged_rows,
        "vis_shards": merged_vis,
        "txt_shards": merged_txt,
        "mean_txt_tokens": round(txt_tok_sum / float(max(1, total_rows)), 3),
        "max_txt_tokens_seen": txt_tok_max,
        "elapsed_sec": round(elapsed_sec, 2),
    }
    if prev_state is not None:
        meta_payload["appended_from"] = prev_state["prev_split"]
        meta_payload["appended_from_manifest"] = prev_state["prev_meta_file"]
        meta_payload["appended_rows"] = total_rows - int(prev_state["num_rows"])
    _atomic_write_json(out_meta, meta_payload)
    size_mib = total_bytes / (1024 * 1024)
    print(
        f"[done-sharded] {tag}/{split}: {total_rows} rows "
        f"({vis_offset} uimg, {meta_payload['num_unique_txt']} utxt, "
        f"{len(merged_rows)} row/{len(merged_vis)} vis/{len(merged_txt)} txt shards) -> "
        f"{shards_dir.name} ({size_mib:.1f} MiB, {elapsed_sec:.1f}s, attn_C={attn_channels}, D={hidden_size})",
        flush=True,
    )
    return meta_payload


# ---------------------------------------------------------------------------
# Single-File Extraction (Legacy sm + Small Splits, Optional `dedup_txt`)
# ---------------------------------------------------------------------------

def _extract_range_single_gpu(
    *,
    rows: list[dict[str, Any]],
    start_row: int,
    end_row: int,
    data_root: Path,
    images_root: Path | None,
    encoder: JevQKVEncoder,
    batch_size: int,
    num_workers: int,
    label: str,
) -> dict[str, torch.Tensor]:
    sub = rows[start_row:end_row]
    n = len(sub)
    paths = [_resolve_image_path(data_root, images_root, r) for r in sub]
    instrs = [str(r["instruction"]).strip() for r in sub]

    attn_grid = torch.empty((n, encoder.num_attn_tokens, encoder.attn_channels), dtype=torch.float16)
    h_vis_raw = torch.empty((n, encoder.num_vis_tokens, encoder.vis_dim), dtype=torch.float16)
    h_txt = torch.empty((n, encoder.max_txt_len, encoder.txt_dim), dtype=torch.float16)
    txt_mask = torch.empty((n, encoder.max_txt_len), dtype=torch.bool)
    h_ans = torch.empty((n, encoder.ans_dim), dtype=torch.float16)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
        for st in range(0, n, batch_size):
            ed = min(st + batch_size, n)
            imgs = list(pool.map(_load_rgb, paths[st:ed]))
            out = encoder.encode(
                imgs,
                instrs[st:ed],
                return_dtype=torch.float16,
                output_device="cpu",
            )
            attn_grid[st:ed] = out["attn_grid"]
            h_vis_raw[st:ed] = out["h_vis_grid"]
            h_txt[st:ed] = out["h_txt"]
            txt_mask[st:ed] = out["txt_mask"]
            h_ans[st:ed] = out["h_ans"]

            if ed == n or ((st // batch_size) + 1) % 40 == 0:
                el = time.perf_counter() - t0
                rate = ed / max(el, 1e-6)
                eta = (n - ed) / max(rate, 1e-6)
                print(
                    f"  {label}: {ed}/{n} ({rate:.1f} rows/s, elapsed {el:.1f}s, eta {eta:.1f}s)",
                    flush=True,
                )

    return {
        "attn_grid": attn_grid,
        "h_vis_raw": h_vis_raw,
        "h_txt": h_txt,
        "txt_mask": txt_mask,
        "h_ans": h_ans,
    }


def _dedup_and_save_split(
    *,
    data_root: Path,
    images_root: Path | None,
    split: str,
    tag: str,
    model_id: str,
    width: int,
    height: int,
    vis_pool_factor: int,
    rows: list[dict[str, Any]],
    steps_sha: str,
    manifest_sha: str | None,
    attn_grid: torch.Tensor,
    h_vis_raw: torch.Tensor,
    h_txt: torch.Tensor,
    txt_mask: torch.Tensor,
    h_ans: torch.Tensor,
    elapsed_sec: float,
    dedup_txt: bool = False,
) -> dict[str, Any]:
    n_rows = len(rows)
    img_to_uid: dict[str, int] = {}
    row_to_img = torch.empty((n_rows,), dtype=torch.int32)
    first_row_for_uid: list[int] = []
    for idx, row in enumerate(rows):
        p = _resolve_image_path(data_root, images_root, row)
        k = str(p)
        uid = img_to_uid.get(k)
        if uid is None:
            uid = len(first_row_for_uid)
            img_to_uid[k] = uid
            first_row_for_uid.append(idx)
        row_to_img[idx] = uid

    uid_idx = torch.tensor(first_row_for_uid, dtype=torch.long)
    h_vis_grid = h_vis_raw.index_select(0, uid_idx).contiguous()
    del h_vis_raw
    n_uimg = int(h_vis_grid.shape[0])

    mean_txt_toks = float(txt_mask.float().sum(dim=-1).mean().item())
    max_txt_toks = int(txt_mask.sum(dim=-1).max().item())

    row_to_txt: torch.Tensor | None = None
    if dedup_txt:
        txt_to_uid: dict[str, int] = {}
        row_to_txt = torch.empty((n_rows,), dtype=torch.int32)
        first_row_for_tuid: list[int] = []
        for idx, row in enumerate(rows):
            tk = compute_instruction_hash(str(row["instruction"]))
            tuid = txt_to_uid.get(tk)
            if tuid is None:
                tuid = len(first_row_for_tuid)
                txt_to_uid[tk] = tuid
                first_row_for_tuid.append(idx)
            row_to_txt[idx] = tuid
        tuid_idx = torch.tensor(first_row_for_tuid, dtype=torch.long)
        h_txt = h_txt.index_select(0, tuid_idx).contiguous()
        txt_mask = txt_mask.index_select(0, tuid_idx).contiguous()
    n_utxt = int(h_txt.shape[0])

    payload: dict[str, torch.Tensor] = {
        "attn_grid": attn_grid.contiguous(),
        "h_vis_grid": h_vis_grid.contiguous(),
        "row_to_img": row_to_img.contiguous(),
        "h_txt": h_txt.contiguous(),
        "txt_mask": txt_mask.contiguous(),
        "h_ans": h_ans.contiguous(),
    }
    if row_to_txt is not None:
        payload["row_to_txt"] = row_to_txt.contiguous()
    _check_finite_dict(payload, f"{tag}/{split}")

    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_st = qkv_cache_safetensors_path(cache_dir, tag, split)
    out_meta = qkv_cache_metadata_path(cache_dir, tag, split)

    attn_channels = int(attn_grid.shape[-1])
    hidden_size = int(h_vis_grid.shape[-1])
    attn_gh, attn_gw = height // 32, width // 32
    vis_gh, vis_gw = attn_gh // vis_pool_factor, attn_gw // vis_pool_factor

    header_meta = {
        "split": split,
        "split_id": str(SM_SPLIT_TO_ID[split]),
        "split_row_stride": str(SM_SPLIT_ROW_STRIDE),
        "tag": tag,
        "model_id": model_id,
        "cache_version": QKV_CACHE_VERSION,
        "num_rows": str(n_rows),
        "num_unique_imgs": str(n_uimg),
        "num_unique_txt": str(n_utxt),
        "txt_dedup": str(bool(dedup_txt)).lower(),
        "width": str(width),
        "height": str(height),
        "attn_channels": str(attn_channels),
        "hidden_size": str(hidden_size),
        "vis_pool_factor": str(vis_pool_factor),
        "max_txt_len": str(QKV_MAX_TXT_LEN),
        "steps_sha256": steps_sha,
    }

    st_sha, size_bytes = _atomic_save_safetensors(out_st, payload, metadata=header_meta)
    size_mib = size_bytes / (1024 * 1024)
    meta_payload: dict[str, Any] = {
        "schema_version": 1,
        "layout": "single_v1",
        "cache_version": QKV_CACHE_VERSION,
        "cache_file": out_st.name,
        "tag": tag,
        "split": split,
        "split_id": SM_SPLIT_TO_ID[split],
        "split_row_stride": SM_SPLIT_ROW_STRIDE,
        "num_rows": n_rows,
        "num_unique_imgs": n_uimg,
        "num_unique_txt": n_utxt,
        "txt_dedup": bool(dedup_txt),
        "model_id": model_id,
        "width": width,
        "height": height,
        "attn_grid_shape": [attn_gh, attn_gw],
        "vis_grid_shape": [vis_gh, vis_gw],
        "attn_channels": attn_channels,
        "vis_dim": hidden_size,
        "txt_dim": hidden_size,
        "ans_dim": hidden_size,
        "vis_pool_factor": vis_pool_factor,
        "max_txt_len": QKV_MAX_TXT_LEN,
        "images_root": str(images_root) if images_root is not None else str(data_root / "images"),
        "steps_sha256": steps_sha,
        "manifest_sha256": manifest_sha,
        "safetensors_sha256": st_sha,
        "size_bytes": size_bytes,
        "shapes": {k: list(v.shape) for k, v in payload.items()},
        "mean_txt_tokens": mean_txt_toks,
        "max_txt_tokens_seen": max_txt_toks,
        "elapsed_sec": round(elapsed_sec, 2),
    }
    _atomic_write_json(out_meta, meta_payload)
    print(
        f"[done] {tag}/{split}: {n_rows} rows ({n_uimg} uimg, {n_utxt} utxt) -> {out_st.name} "
        f"({size_mib:.1f} MiB, {elapsed_sec:.1f}s, attn_C={attn_channels}, D={hidden_size})",
        flush=True,
    )
    return meta_payload


def _is_cache_up_to_date(
    *,
    cache_dir: Path,
    tag: str,
    split: str,
    steps_sha: str,
    model_id: str,
    width: int,
    height: int,
    vis_pool_factor: int,
    want_sharded: bool,
    dedup_txt: bool,
) -> dict[str, Any] | None:
    out_meta = qkv_cache_metadata_path(cache_dir, tag, split)
    if not out_meta.is_file():
        return None
    try:
        existing = json.loads(out_meta.read_text(encoding="utf-8"))
        if not (
            existing.get("steps_sha256") == steps_sha
            and existing.get("model_id") == model_id
            and existing.get("tag") == tag
            and existing.get("cache_version") == QKV_CACHE_VERSION
            and existing.get("width") == width
            and existing.get("height") == height
            and existing.get("vis_pool_factor") == vis_pool_factor
            and bool(existing.get("txt_dedup", False)) == bool(dedup_txt)
        ):
            return None
        if want_sharded:
            if existing.get("layout") != QKV_SHARDED_LAYOUT:
                return None
            raw_sdir = existing.get("shards_dir")
            sdir = (cache_dir / str(raw_sdir)) if raw_sdir else qkv_cache_shards_dir(cache_dir, tag, split)
            for grp in ("shards", "vis_shards", "txt_shards"):
                for e in existing.get(grp) or []:
                    if not resolve_qkv_shard_path(cache_dir, sdir, e).is_file():
                        return None
            return existing
        out_st = qkv_cache_safetensors_path(cache_dir, tag, split)
        return existing if out_st.is_file() else None
    except Exception:
        return None


def extract_qkv_split_cache(
    *,
    data_root: Path,
    images_root: Path | None,
    split: str,
    tag: str,
    encoder: JevQKVEncoder,
    batch_size: int = 16,
    num_workers: int = 6,
    force: bool = False,
    shard_size: int = 0,
    vis_shard_size: int = 2048,
    txt_shard_size: int = 4096,
    dedup_txt: bool = False,
    append_from: Path | None = None,
) -> dict[str, Any]:
    steps_path = data_root / "steps" / f"{split}.jsonl"
    if not steps_path.is_file():
        raise FileNotFoundError(f"Missing step file: {steps_path}")

    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    steps_sha = sha256_file(steps_path)
    manifest_path = data_root / "manifest.json"
    manifest_sha = sha256_file(manifest_path) if manifest_path.is_file() else None

    rows = _load_steps(steps_path)
    _validate_row_order(rows, split, steps_path)
    n_rows = len(rows)

    prev_state: dict[str, Any] | None = None
    if append_from is not None:
        prev_state = _load_prev_state_for_append(
            cache_dir=cache_dir,
            prev_meta_path=append_from,
            data_root=data_root,
            target_split=split,
            target_rows=rows,
            tag=tag,
            model_id=encoder.model_id,
            width=encoder.width,
            height=encoder.height,
            vis_pool_factor=encoder.vis_pool_factor,
        )
        dedup_txt = bool(prev_state["txt_dedup"])
        use_sharded = True
    else:
        use_sharded = int(shard_size) > 0 and n_rows > int(shard_size)

    if not force:
        existing = _is_cache_up_to_date(
            cache_dir=cache_dir,
            tag=tag,
            split=split,
            steps_sha=steps_sha,
            model_id=encoder.model_id,
            width=encoder.width,
            height=encoder.height,
            vis_pool_factor=encoder.vis_pool_factor,
            want_sharded=use_sharded,
            dedup_txt=dedup_txt,
        )
        if existing is not None:
            print(f"[skip] {tag}/{split}: up-to-date ({existing['num_rows']} rows)", flush=True)
            return existing

    t0 = time.perf_counter()
    if use_sharded:
        shards_dir = qkv_cache_shards_dir(cache_dir, tag, split)
        if shards_dir.exists():
            shutil.rmtree(shards_dir)
        shards_dir.mkdir(parents=True, exist_ok=True)
        start_row = int(prev_state["num_rows"]) if prev_state is not None else 0
        eff_shard_size = int(shard_size) if int(shard_size) > 0 else max(1, n_rows - start_row)
        prefix = "add0_" if prev_state is not None else "w0_"
        print(
            f"[extract-qkv-{'append' if prev_state is not None else 'sharded'}] {tag}/{split}: "
            f"rows [{start_row}..{n_rows}) ({n_rows - start_row} new / {n_rows} total, shard={eff_shard_size}, "
            f"dedup_txt={dedup_txt}, bs={batch_size}, device={encoder.device}, device_map={encoder.device_map})",
            flush=True,
        )
        worker_results: list[dict[str, Any]] = []
        if start_row < n_rows:
            wr = _stream_extract_range_to_shards(
                rows=rows,
                start_row=start_row,
                end_row=n_rows,
                data_root=data_root,
                images_root=images_root,
                encoder=encoder,
                shards_dir=shards_dir,
                worker_prefix=prefix,
                shard_size=eff_shard_size,
                vis_shard_size=int(vis_shard_size),
                txt_shard_size=int(txt_shard_size),
                dedup_txt=bool(dedup_txt),
                batch_size=batch_size,
                num_workers=num_workers,
                label=f"{tag}/{split}[{encoder.device}]",
            )
            worker_results.append(wr)
        return _finalize_sharded_manifest(
            data_root=data_root,
            images_root=images_root,
            split=split,
            tag=tag,
            model_id=encoder.model_id,
            width=encoder.width,
            height=encoder.height,
            vis_pool_factor=encoder.vis_pool_factor,
            shard_size=eff_shard_size,
            dedup_txt=bool(dedup_txt),
            steps_sha=steps_sha,
            manifest_sha=manifest_sha,
            worker_results=worker_results,
            elapsed_sec=time.perf_counter() - t0,
            prev_state=prev_state,
        )

    print(
        f"[extract-qkv] {tag}/{split}: {n_rows} rows (dedup_txt={dedup_txt}, bs={batch_size}, "
        f"{encoder.width}x{encoder.height}, device={encoder.device})",
        flush=True,
    )
    chunk = _extract_range_single_gpu(
        rows=rows,
        start_row=0,
        end_row=n_rows,
        data_root=data_root,
        images_root=images_root,
        encoder=encoder,
        batch_size=batch_size,
        num_workers=num_workers,
        label=f"{tag}/{split}[{encoder.device}]",
    )
    return _dedup_and_save_split(
        data_root=data_root,
        images_root=images_root,
        split=split,
        tag=tag,
        model_id=encoder.model_id,
        width=encoder.width,
        height=encoder.height,
        vis_pool_factor=encoder.vis_pool_factor,
        rows=rows,
        steps_sha=steps_sha,
        manifest_sha=manifest_sha,
        attn_grid=chunk["attn_grid"],
        h_vis_raw=chunk["h_vis_raw"],
        h_txt=chunk["h_txt"],
        txt_mask=chunk["txt_mask"],
        h_ans=chunk["h_ans"],
        elapsed_sec=time.perf_counter() - t0,
        dedup_txt=bool(dedup_txt),
    )


def _extract_split_multi_gpu(
    *,
    data_root: Path,
    images_root: Path | None,
    split: str,
    tag: str,
    model_id: str,
    devices: list[str],
    width: int,
    height: int,
    vis_pool_factor: int,
    batch_size: int,
    num_workers: int,
    force: bool,
    shard_size: int = 0,
    vis_shard_size: int = 2048,
    txt_shard_size: int = 4096,
    dedup_txt: bool = False,
    local_files_only: bool = True,
    append_from: Path | None = None,
) -> dict[str, Any]:
    steps_path = data_root / "steps" / f"{split}.jsonl"
    if not steps_path.is_file():
        raise FileNotFoundError(f"Missing step file: {steps_path}")
    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    steps_sha = sha256_file(steps_path)
    manifest_path = data_root / "manifest.json"
    manifest_sha = sha256_file(manifest_path) if manifest_path.is_file() else None

    rows = _load_steps(steps_path)
    _validate_row_order(rows, split, steps_path)
    n_rows = len(rows)

    prev_state: dict[str, Any] | None = None
    if append_from is not None:
        prev_state = _load_prev_state_for_append(
            cache_dir=cache_dir,
            prev_meta_path=append_from,
            data_root=data_root,
            target_split=split,
            target_rows=rows,
            tag=tag,
            model_id=model_id,
            width=width,
            height=height,
            vis_pool_factor=vis_pool_factor,
        )
        dedup_txt = bool(prev_state["txt_dedup"])
        use_sharded = True
    else:
        use_sharded = int(shard_size) > 0 and n_rows > int(shard_size)

    if not force:
        existing = _is_cache_up_to_date(
            cache_dir=cache_dir,
            tag=tag,
            split=split,
            steps_sha=steps_sha,
            model_id=model_id,
            width=width,
            height=height,
            vis_pool_factor=vis_pool_factor,
            want_sharded=use_sharded,
            dedup_txt=dedup_txt,
        )
        if existing is not None:
            print(f"[skip] {tag}/{split}: up-to-date ({existing['num_rows']} rows)", flush=True)
            return existing

    t0 = time.perf_counter()
    start_row = int(prev_state["num_rows"]) if prev_state is not None else 0
    n_new = n_rows - start_row
    n_shards = len(devices)
    bounds: list[tuple[int, int]] = [
        (start_row + (n_new * k) // n_shards, start_row + (n_new * (k + 1)) // n_shards)
        for k in range(n_shards)
    ]
    script_self = Path(__file__).resolve()

    if use_sharded:
        shards_dir = qkv_cache_shards_dir(cache_dir, tag, split)
        if shards_dir.exists():
            shutil.rmtree(shards_dir)
        shards_dir.mkdir(parents=True, exist_ok=True)
        eff_shard_size = int(shard_size) if int(shard_size) > 0 else max(1, n_new)
        active = [(k, dev, s0, s1) for k, (dev, (s0, s1)) in enumerate(zip(devices, bounds)) if s1 > s0]
        worker_meta_paths: list[Path] = []
        procs: list[subprocess.Popen[Any]] = []
        print(
            f"[extract-qkv-multi-{'append' if prev_state is not None else 'sharded'}] {tag}/{split}: "
            f"{n_new} new / {n_rows} total across {devices} ({[(s0, s1) for _, _, s0, s1 in active]}, "
            f"shard={eff_shard_size}, dedup_txt={dedup_txt})",
            flush=True,
        )
        pfx_base = "add" if prev_state is not None else "w"
        for k, dev, s0, s1 in active:
            wm_path = shards_dir / f".worker_{k}_manifest.json"
            worker_meta_paths.append(wm_path)
            cmd = [
                sys.executable,
                str(script_self),
                "--data-root", str(data_root),
                "--model-id", model_id,
                "--tag", tag,
                "--width", str(width),
                "--height", str(height),
                "--vis-pool-factor", str(vis_pool_factor),
                "--batch-size", str(batch_size),
                "--num-workers", str(num_workers),
                "--devices", dev,
                "--splits", split,
                "--shard-size", str(eff_shard_size),
                "--vis-shard-size", str(vis_shard_size),
                "--txt-shard-size", str(txt_shard_size),
                "--_worker-sharded", f"{pfx_base}{k}_:{s0}:{s1}:{wm_path}",
            ]
            if dedup_txt:
                cmd.append("--dedup-txt")
            else:
                cmd.append("--no-dedup-txt")
            if not local_files_only:
                cmd.append("--allow-remote-hf")
            if images_root is not None:
                cmd.extend(["--images-root", str(images_root)])
            procs.append(subprocess.Popen(cmd))

        failed = []
        for idx_p, p in enumerate(procs):
            rc = p.wait()
            if rc != 0:
                failed.append((active[idx_p][1], rc))
        if failed:
            raise RuntimeError(f"Multi-GPU sharded workers failed for {tag}/{split}: {failed}")

        worker_results = [json.loads(p.read_text(encoding="utf-8")) for p in worker_meta_paths]
        for p in worker_meta_paths:
            p.unlink(missing_ok=True)
        return _finalize_sharded_manifest(
            data_root=data_root,
            images_root=images_root,
            split=split,
            tag=tag,
            model_id=model_id,
            width=width,
            height=height,
            vis_pool_factor=vis_pool_factor,
            shard_size=eff_shard_size,
            dedup_txt=bool(dedup_txt),
            steps_sha=steps_sha,
            manifest_sha=manifest_sha,
            worker_results=worker_results,
            elapsed_sec=time.perf_counter() - t0,
            prev_state=prev_state,
        )

    # Legacy single-file multi-GPU worker merge
    shard_paths: list[Path] = []
    procs = []
    print(
        f"[extract-qkv-multi] {tag}/{split}: {n_rows} rows across {devices} ({bounds})",
        flush=True,
    )
    for k, (dev, (s0, s1)) in enumerate(zip(devices, bounds)):
        sp = cache_dir / f".{tag}_{split}.shard{k}.safetensors"
        shard_paths.append(sp)
        cmd = [
            sys.executable,
            str(script_self),
            "--data-root", str(data_root),
            "--model-id", model_id,
            "--tag", tag,
            "--width", str(width),
            "--height", str(height),
            "--vis-pool-factor", str(vis_pool_factor),
            "--batch-size", str(batch_size),
            "--num-workers", str(num_workers),
            "--devices", dev,
            "--splits", split,
            "--_worker-shard", f"{s0}:{s1}:{sp}",
        ]
        if not local_files_only:
            cmd.append("--allow-remote-hf")
        if images_root is not None:
            cmd.extend(["--images-root", str(images_root)])
        procs.append(subprocess.Popen(cmd))

    failed = []
    for k, p in enumerate(procs):
        rc = p.wait()
        if rc != 0:
            failed.append((devices[k], rc))
    if failed:
        for sp in shard_paths:
            if sp.is_file():
                sp.unlink(missing_ok=True)
        raise RuntimeError(f"Multi-GPU shard workers failed for {tag}/{split}: {failed}")

    att_parts, vis_parts, txt_parts, msk_parts, ans_parts = [], [], [], [], []
    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            att_parts.append(f.get_tensor("attn_grid"))
            vis_parts.append(f.get_tensor("h_vis_raw"))
            txt_parts.append(f.get_tensor("h_txt"))
            msk_parts.append(f.get_tensor("txt_mask"))
            ans_parts.append(f.get_tensor("h_ans"))
        sp.unlink(missing_ok=True)

    attn_cat = torch.cat(att_parts, dim=0); del att_parts
    vis_cat = torch.cat(vis_parts, dim=0); del vis_parts
    txt_cat = torch.cat(txt_parts, dim=0); del txt_parts
    msk_cat = torch.cat(msk_parts, dim=0); del msk_parts
    ans_cat = torch.cat(ans_parts, dim=0); del ans_parts

    return _dedup_and_save_split(
        data_root=data_root,
        images_root=images_root,
        split=split,
        tag=tag,
        model_id=model_id,
        width=width,
        height=height,
        vis_pool_factor=vis_pool_factor,
        rows=rows,
        steps_sha=steps_sha,
        manifest_sha=manifest_sha,
        attn_grid=attn_cat,
        h_vis_raw=vis_cat,
        h_txt=txt_cat,
        txt_mask=msk_cat,
        h_ans=ans_cat,
        elapsed_sec=time.perf_counter() - t0,
        dedup_txt=bool(dedup_txt),
    )


def _parse_devices(raw: str) -> list[str]:
    out: list[str] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.isdigit():
            out.append(f"cuda:{tok}")
        else:
            out.append(tok)
    if not out:
        raise ValueError(f"Empty --devices argument: {raw!r}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract single-pass Q_ans @ K_vis^T (960x576) safetensors caches for unjev/sm & unjev/md."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/unjev/sm"))
    parser.add_argument(
        "--images-root",
        type=Path,
        default=None,
        help="Root directory of crisp 960x576 PNGs (omit or pass '' to resolve relative to data_root).",
    )
    parser.add_argument("--model-id", type=str, default=QKV_DEFAULT_MODEL_ID)
    parser.add_argument("--tag", type=str, default=QKV_DEFAULT_TAG)
    parser.add_argument("--splits", nargs="+", default=None, choices=list(SM_SPLIT_ORDER))
    parser.add_argument("--devices", type=str, default="1", help="Comma-separated GPU IDs, e.g. '1' or '0,1'")
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional HF accelerate device_map (e.g. 'auto' for 35B-A3B across 2x48GB A6000).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--width", type=int, default=QKV_IMAGE_WIDTH)
    parser.add_argument("--height", type=int, default=QKV_IMAGE_HEIGHT)
    parser.add_argument("--vis-pool-factor", type=int, default=QKV_VIS_POOL_FACTOR)
    parser.add_argument(
        "--shard-size",
        type=int,
        default=0,
        help="Rows per streaming shard (e.g. 10000 for md 100k train; 0 = legacy single-file).",
    )
    parser.add_argument("--vis-shard-size", type=int, default=2048, help="Unique images per vis shard flush.")
    parser.add_argument("--txt-shard-size", type=int, default=4096, help="Unique instructions per txt shard flush.")
    dedup_grp = parser.add_mutually_exclusive_group()
    dedup_grp.add_argument("--dedup-txt", action="store_true", help="Deduplicate h_txt/txt_mask by instruction_hash.")
    dedup_grp.add_argument("--no-dedup-txt", action="store_true", help="Store per-row h_txt/txt_mask (legacy sm).")
    parser.add_argument("--allow-remote-hf", action="store_true", help="Allow HF Hub downloads if weights not cached.")
    parser.add_argument(
        "--append-from",
        type=Path,
        default=None,
        help="Path to an existing {tag}_{prev_split}.json manifest for zero-copy additive sharded_v2 extraction (single split only).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--_worker-shard", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-sharded", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    data_root = args.data_root.expanduser().resolve()
    if args.images_root is not None and str(args.images_root).strip():
        images_root: Path | None = args.images_root.expanduser().resolve()
    elif (data_root / "images_960x576").is_dir():
        images_root = (data_root / "images_960x576").resolve()
    else:
        images_root = None

    devices = _parse_devices(args.devices)
    dedup_txt = True if args.dedup_txt else (False if args.no_dedup_txt else (int(args.shard_size) > 0))
    local_only = not bool(args.allow_remote_hf)

    # Internal streaming sharded worker path
    if args._worker_sharded is not None:
        wk_s, s0_s, s1_s, wm_s = args._worker_sharded.split(":", 3)
        worker_prefix = f"w{wk_s}_" if wk_s.isdigit() else wk_s
        s0, s1, wm_path = int(s0_s), int(s1_s), Path(wm_s)
        split = args.splits[0]
        rows = _load_steps(data_root / "steps" / f"{split}.jsonl")
        encoder = JevQKVEncoder(
            model_id=args.model_id,
            device=devices[0],
            dtype=torch.bfloat16,
            width=args.width,
            height=args.height,
            vis_pool_factor=args.vis_pool_factor,
            local_files_only=local_only,
            device_map=args.device_map,
        )
        wr = _stream_extract_range_to_shards(
            rows=rows,
            start_row=s0,
            end_row=s1,
            data_root=data_root,
            images_root=images_root,
            encoder=encoder,
            shards_dir=qkv_cache_shards_dir(data_root / "cache", args.tag, split),
            worker_prefix=worker_prefix,
            shard_size=max(1, int(args.shard_size)),
            vis_shard_size=int(args.vis_shard_size),
            txt_shard_size=int(args.txt_shard_size),
            dedup_txt=dedup_txt,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            label=f"{args.tag}/{split}[{devices[0]}]",
        )
        _atomic_write_json(wm_path, wr)
        encoder.close()
        return 0

    # Internal legacy single-file shard worker path
    if args._worker_shard is not None:
        s0_s, s1_s, out_sp_s = args._worker_shard.split(":", 2)
        s0, s1, out_sp = int(s0_s), int(s1_s), Path(out_sp_s)
        split = args.splits[0]
        rows = _load_steps(data_root / "steps" / f"{split}.jsonl")
        encoder = JevQKVEncoder(
            model_id=args.model_id,
            device=devices[0],
            dtype=torch.bfloat16,
            width=args.width,
            height=args.height,
            vis_pool_factor=args.vis_pool_factor,
            local_files_only=local_only,
            device_map=args.device_map,
        )
        chunk = _extract_range_single_gpu(
            rows=rows,
            start_row=s0,
            end_row=s1,
            data_root=data_root,
            images_root=images_root,
            encoder=encoder,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            label=f"{args.tag}/{split}[{devices[0]}]",
        )
        _atomic_save_safetensors(out_sp, chunk)
        encoder.close()
        return 0

    if args.splits is None:
        splits = [sp for sp in SM_SPLIT_ORDER if (data_root / "steps" / f"{sp}.jsonl").is_file()]
        if not splits:
            raise FileNotFoundError(f"No steps/*.jsonl found under {data_root / 'steps'}")
    else:
        splits = list(args.splits)
    if args.append_from is not None and len(splits) != 1:
        raise ValueError(f"--append-from requires exactly 1 target split via --splits, got {splits}")

    meta_index_path = data_root / "cache" / f"{args.tag}_meta.json"
    summary: dict[str, Any] = {
        "schema_version": 2 if (int(args.shard_size) > 0 or args.append_from is not None) else 1,
        "cache_version": QKV_CACHE_VERSION,
        "tag": args.tag,
        "model_id": args.model_id,
        "width": args.width,
        "height": args.height,
        "vis_pool_factor": args.vis_pool_factor,
        "split_row_stride": SM_SPLIT_ROW_STRIDE,
        "txt_dedup": dedup_txt,
        "splits": {},
    }
    if meta_index_path.is_file():
        try:
            prev = json.loads(meta_index_path.read_text(encoding="utf-8"))
            if prev.get("model_id") == args.model_id and isinstance(prev.get("splits"), dict):
                summary["splits"].update(prev["splits"])
        except Exception:
            pass

    if len(devices) == 1 or args.device_map is not None:
        t_load = time.perf_counter()
        encoder = JevQKVEncoder(
            model_id=args.model_id,
            device=devices[0],
            dtype=torch.bfloat16,
            width=args.width,
            height=args.height,
            vis_pool_factor=args.vis_pool_factor,
            local_files_only=local_only,
            device_map=args.device_map,
        )
        print(
            f"Loaded {args.model_id} (QKV {args.width}x{args.height}, attn_C={encoder.attn_channels}, "
            f"D={encoder.hidden_size}) on {args.device_map or devices[0]} in {time.perf_counter() - t_load:.2f}s",
            flush=True,
        )
        for split in splits:
            meta = extract_qkv_split_cache(
                data_root=data_root,
                images_root=images_root,
                split=split,
                tag=args.tag,
                encoder=encoder,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                force=args.force,
                shard_size=int(args.shard_size),
                vis_shard_size=int(args.vis_shard_size),
                txt_shard_size=int(args.txt_shard_size),
                dedup_txt=dedup_txt,
                append_from=args.append_from,
            )
            summary["splits"][split] = {
                "layout": meta.get("layout", "single_v1"),
                "cache_file": meta["cache_file"],
                "num_rows": meta["num_rows"],
                "num_unique_imgs": meta["num_unique_imgs"],
                "num_unique_txt": meta.get("num_unique_txt", meta["num_rows"]),
                "txt_dedup": bool(meta.get("txt_dedup", False)),
                "attn_channels": meta["attn_channels"],
                "vis_dim": meta["vis_dim"],
                "size_bytes": meta["size_bytes"],
                "steps_sha256": meta["steps_sha256"],
                "safetensors_sha256": meta.get("safetensors_sha256"),
            }
            _atomic_write_json(meta_index_path, summary)
        encoder.close()
    else:
        for split in splits:
            meta = _extract_split_multi_gpu(
                data_root=data_root,
                images_root=images_root,
                split=split,
                tag=args.tag,
                model_id=args.model_id,
                devices=devices,
                width=args.width,
                height=args.height,
                vis_pool_factor=args.vis_pool_factor,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                force=args.force,
                shard_size=int(args.shard_size),
                vis_shard_size=int(args.vis_shard_size),
                txt_shard_size=int(args.txt_shard_size),
                dedup_txt=dedup_txt,
                local_files_only=local_only,
                append_from=args.append_from,
            )
            summary["splits"][split] = {
                "layout": meta.get("layout", "single_v1"),
                "cache_file": meta["cache_file"],
                "num_rows": meta["num_rows"],
                "num_unique_imgs": meta["num_unique_imgs"],
                "num_unique_txt": meta.get("num_unique_txt", meta["num_rows"]),
                "txt_dedup": bool(meta.get("txt_dedup", False)),
                "attn_channels": meta["attn_channels"],
                "vis_dim": meta["vis_dim"],
                "size_bytes": meta["size_bytes"],
                "steps_sha256": meta["steps_sha256"],
                "safetensors_sha256": meta.get("safetensors_sha256"),
            }
            _atomic_write_json(meta_index_path, summary)

    print(f"Wrote QKV cache summary -> {meta_index_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
