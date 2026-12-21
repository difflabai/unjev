#!/usr/bin/env python3
"""Extract SHA-256-verified fp16 safetensors Jev-Vision-0.8B caches for MineOS splits.

Reads `{data_root}/steps/{split}.jsonl` and referenced 384x384 RGB PNGs, encodes each
unique `(image_path, instruction)` once via frozen BF16 `IntelligenceLab/Jev-Vision-0.8B`
(`JevFeatureEncoder`), and writes strictly row-aligned safetensors caches:
  - `{data_root}/cache/jev_vision_08b_384_{split}.safetensors`
  - `{data_root}/cache/jev_vision_08b_384_{split}.json`
  - `{data_root}/cache/jev_vision_08b_384_meta.json`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from safetensors.torch import save_file

from unjev.vlm.cache_lookup import (
    CACHE_FILE_PREFIX,
    SPLIT_ORDER,
    SPLIT_ROW_STRIDE,
    SPLIT_TO_ID,
    cache_metadata_path,
    cache_safetensors_path,
    sha256_file,
)
from unjev.vlm.encoder import (
    JEV_HIDDEN_SIZE,
    JEV_IMAGE_SIZE,
    JEV_MAX_TXT_LEN,
    JEV_MODEL_ID,
    JEV_NUM_VIS_TOKENS,
    JEV_PROMPT_VERSION,
    JevFeatureEncoder,
)


def _load_steps(steps_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with steps_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_image_path(data_root: Path, row: dict[str, Any]) -> Path:
    raw = row.get("image_path") or row.get("image") or row.get("screenshot_path")
    if not raw:
        raise KeyError(f"Step record missing image_path field: keys={sorted(row.keys())}")
    p = Path(str(raw))
    return p if p.is_absolute() else (data_root / p)


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def extract_split_cache(
    *,
    data_root: Path,
    split: str,
    encoder: JevFeatureEncoder,
    batch_size: int = 16,
    num_workers: int = 4,
    force: bool = False,
) -> dict[str, Any]:
    steps_path = data_root / "steps" / f"{split}.jsonl"
    if not steps_path.is_file():
        raise FileNotFoundError(f"Missing step file: {steps_path}")

    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_st = cache_safetensors_path(cache_dir, split)
    out_meta = cache_metadata_path(cache_dir, split)

    steps_sha = sha256_file(steps_path)
    manifest_path = data_root / "manifest.json"
    manifest_sha = sha256_file(manifest_path) if manifest_path.is_file() else None

    if not force and out_st.is_file() and out_meta.is_file():
        try:
            existing = json.loads(out_meta.read_text(encoding="utf-8"))
            if (
                existing.get("steps_sha256") == steps_sha
                and existing.get("model_id") == encoder.model_id
                and existing.get("prompt_version") == JEV_PROMPT_VERSION
                and existing.get("image_size") == encoder.image_size
                and existing.get("max_txt_len") == encoder.max_txt_len
                and existing.get("normalize_features") == encoder.normalize_features
            ):
                print(
                    f"[skip] {split}: up-to-date cache ({existing['num_rows']} rows, "
                    f"sha256={steps_sha[:12]}) -> {out_st}"
                )
                return existing
        except Exception:
            pass

    t0 = time.perf_counter()
    rows = _load_steps(steps_path)
    n_rows = len(rows)
    if n_rows == 0:
        raise ValueError(f"Split {split!r} has 0 step rows in {steps_path}")
    if n_rows >= SPLIT_ROW_STRIDE:
        raise ValueError(
            f"Split {split!r} has {n_rows} rows >= SPLIT_ROW_STRIDE ({SPLIT_ROW_STRIDE})"
        )

    # Deduplicate identical (image_path, instruction) pairs (e.g. multi-target duplicates)
    # while keeping the output cache strictly 1-to-1 aligned with row indices 0..n_rows-1.
    unique_keys: list[tuple[Path, str]] = []
    key_to_uid: dict[tuple[str, str], int] = {}
    row_to_uid: list[int] = [0] * n_rows

    for idx, row in enumerate(rows):
        img_path = _resolve_image_path(data_root, row)
        instr = str(row["instruction"]).strip()
        k = (str(img_path), instr)
        uid = key_to_uid.get(k)
        if uid is None:
            uid = len(unique_keys)
            key_to_uid[k] = uid
            unique_keys.append((img_path, instr))
        row_to_uid[idx] = uid

    n_unique = len(unique_keys)
    print(
        f"[extract] {split}: {n_rows} step rows ({n_unique} unique image+instruction pairs) "
        f"batch_size={batch_size} device={encoder.device}"
    )

    u_h_ans = torch.empty((n_unique, JEV_HIDDEN_SIZE), dtype=torch.float16)
    u_h_vis = torch.empty((n_unique, JEV_NUM_VIS_TOKENS, JEV_HIDDEN_SIZE), dtype=torch.float16)
    u_h_txt = torch.empty((n_unique, JEV_MAX_TXT_LEN, JEV_HIDDEN_SIZE), dtype=torch.float16)
    u_txt_mask = torch.empty((n_unique, JEV_MAX_TXT_LEN), dtype=torch.bool)

    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
        for start in range(0, n_unique, batch_size):
            end = min(start + batch_size, n_unique)
            batch_pairs = unique_keys[start:end]
            paths = [p for p, _ in batch_pairs]
            instrs = [s for _, s in batch_pairs]
            imgs = list(pool.map(_load_rgb, paths))

            feats = encoder.encode(
                imgs,
                instrs,
                return_dtype=torch.float16,
                output_device="cpu",
            )
            u_h_ans[start:end] = feats["h_ans"]
            u_h_vis[start:end] = feats["h_vis_grid"]
            u_h_txt[start:end] = feats["h_txt"]
            u_txt_mask[start:end] = feats["txt_mask"]

            if end == n_unique or ((start // batch_size) + 1) % 25 == 0:
                elapsed = time.perf_counter() - t0
                rate = end / max(elapsed, 1e-6)
                eta = (n_unique - end) / max(rate, 1e-6)
                print(
                    f"  {split}: {end}/{n_unique} unique ({rate:.1f} img/s, elapsed {elapsed:.1f}s, eta {eta:.1f}s)",
                    flush=True,
                )

    if n_unique == n_rows:
        h_ans, h_vis, h_txt, txt_mask = u_h_ans, u_h_vis, u_h_txt, u_txt_mask
    else:
        uid_t = torch.tensor(row_to_uid, dtype=torch.long)
        h_ans = u_h_ans.index_select(0, uid_t).contiguous()
        h_vis = u_h_vis.index_select(0, uid_t).contiguous()
        h_txt = u_h_txt.index_select(0, uid_t).contiguous()
        txt_mask = u_txt_mask.index_select(0, uid_t).contiguous()

    # Sanity check finiteness before writing to disk.
    for name, tensor in (("h_ans", h_ans), ("h_vis_grid", h_vis), ("h_txt", h_txt)):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite values detected in {split}/{name}")

    header_meta = {
        "split": split,
        "split_id": str(SPLIT_TO_ID[split]),
        "split_row_stride": str(SPLIT_ROW_STRIDE),
        "num_rows": str(n_rows),
        "num_unique": str(n_unique),
        "model_id": encoder.model_id,
        "prompt_version": JEV_PROMPT_VERSION,
        "image_size": str(encoder.image_size),
        "max_txt_len": str(encoder.max_txt_len),
        "normalize_features": str(encoder.normalize_features),
        "steps_sha256": steps_sha,
    }
    tmp_st = out_st.with_suffix(".safetensors.tmp")
    save_file(
        {
            "h_ans": h_ans,
            "h_vis_grid": h_vis,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
        },
        str(tmp_st),
        metadata=header_meta,
    )
    os.replace(tmp_st, out_st)

    st_sha = sha256_file(out_st)
    elapsed_total = time.perf_counter() - t0
    size_mb = out_st.stat().st_size / (1024 * 1024)
    meta_payload: dict[str, Any] = {
        "schema_version": 1,
        "cache_file": out_st.name,
        "split": split,
        "split_id": SPLIT_TO_ID[split],
        "split_row_stride": SPLIT_ROW_STRIDE,
        "num_rows": n_rows,
        "num_unique": n_unique,
        "model_id": encoder.model_id,
        "prompt_version": JEV_PROMPT_VERSION,
        "image_size": encoder.image_size,
        "grid_shape": [encoder.grid_h, encoder.grid_w],
        "hidden_size": encoder.hidden_size,
        "max_txt_len": encoder.max_txt_len,
        "normalize_features": encoder.normalize_features,
        "steps_sha256": steps_sha,
        "manifest_sha256": manifest_sha,
        "safetensors_sha256": st_sha,
        "size_bytes": int(out_st.stat().st_size),
        "shapes": {
            "h_ans": list(h_ans.shape),
            "h_vis_grid": list(h_vis.shape),
            "h_txt": list(h_txt.shape),
            "txt_mask": list(txt_mask.shape),
        },
        "dtypes": {
            "h_ans": "float16",
            "h_vis_grid": "float16",
            "h_txt": "float16",
            "txt_mask": "bool",
        },
        "mean_txt_tokens": float(txt_mask.float().sum(dim=-1).mean().item()),
        "max_txt_tokens_seen": int(txt_mask.sum(dim=-1).max().item()),
        "elapsed_sec": round(elapsed_total, 2),
    }
    _atomic_write_json(out_meta, meta_payload)
    print(
        f"[done] {split}: {n_rows} rows ({n_unique} unique) -> {out_st.name} "
        f"({size_mb:.1f} MiB, {elapsed_total:.1f}s, mean_txt={meta_payload['mean_txt_tokens']:.1f}, "
        f"max_txt={meta_payload['max_txt_tokens_seen']})"
    )
    return meta_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract Jev-Vision-0.8B fp16 safetensors feature caches for unjev MineOS."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/unjev/xs"),
        help="Dataset root directory containing steps/{split}.jsonl and images/",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(SPLIT_ORDER),
        choices=list(SPLIT_ORDER),
        help="Dataset splits to extract",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--model-id", type=str, default=JEV_MODEL_ID)
    parser.add_argument("--force", action="store_true", help="Rebuild even if SHA-256 matches")
    args = parser.parse_args(argv)

    data_root = args.data_root.expanduser().resolve()
    t_load = time.perf_counter()
    encoder = JevFeatureEncoder(
        model_id=args.model_id,
        device=args.device,
        dtype=torch.bfloat16,
        image_size=JEV_IMAGE_SIZE,
        max_txt_len=JEV_MAX_TXT_LEN,
        normalize_features=True,
        local_files_only=True,
    )
    print(f"Loaded {args.model_id} on {args.device} in {time.perf_counter() - t_load:.2f}s")

    summary: dict[str, Any] = {
        "schema_version": 1,
        "model_id": encoder.model_id,
        "prompt_version": JEV_PROMPT_VERSION,
        "image_size": encoder.image_size,
        "split_row_stride": SPLIT_ROW_STRIDE,
        "splits": {},
    }
    for split in args.splits:
        meta = extract_split_cache(
            data_root=data_root,
            split=split,
            encoder=encoder,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            force=args.force,
        )
        summary["splits"][split] = {
            "cache_file": meta["cache_file"],
            "num_rows": meta["num_rows"],
            "num_unique": meta["num_unique"],
            "size_bytes": meta["size_bytes"],
            "steps_sha256": meta["steps_sha256"],
            "safetensors_sha256": meta["safetensors_sha256"],
        }

    meta_index = data_root / "cache" / f"{CACHE_FILE_PREFIX}_meta.json"
    _atomic_write_json(meta_index, summary)
    print(f"Wrote cache summary -> {meta_index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
