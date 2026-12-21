#!/usr/bin/env python3
"""Extract deduplicated SHA-256-verified fp16 safetensors caches for unjev/sm.

Reads `{data_root}/steps/{split}.jsonl` and 640x384 RGB PNGs, encodes:
  1. Unique images once via `model.model.visual` (100.6M params, zero LM layers!)
     -> `h_vis_grid [N_unique_img, 240, 1024]` fp16 + `row_to_img [N_rows]` int32
  2. Unique instructions once via text-only `language_model` (no image!)
     -> `h_txt [N_unique_txt, 64, 1024]` fp16 + `txt_mask [N_unique_txt, 64]` bool
        + `row_to_txt [N_rows]` int32

Storing deduplicated visual + text tables keeps 26k–32k `train` rows comfortably
under 15 GB GPU VRAM (well below the 20 GB target on RTX A6000) while preserving
exact O(1) GPU lookup and zero-copy CPU `safe_open` slicing in `JevVisual101MLookup`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from safetensors.torch import save_file

from unjev.vlm.visual101m import (
    SM_CACHE_FILE_PREFIX,
    SM_CACHE_VERSION,
    SM_HIDDEN_SIZE,
    SM_IMAGE_HEIGHT,
    SM_IMAGE_WIDTH,
    SM_MAX_TXT_LEN,
    SM_MODEL_ID,
    SM_NUM_VIS_TOKENS,
    SM_SPLIT_ORDER,
    SM_SPLIT_ROW_STRIDE,
    SM_SPLIT_TO_ID,
    JevVisual101MEncoder,
    sha256_file,
    sm_cache_metadata_path,
    sm_cache_safetensors_path,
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


def extract_sm_split_cache(
    *,
    data_root: Path,
    split: str,
    encoder: JevVisual101MEncoder,
    image_batch_size: int = 32,
    text_batch_size: int = 64,
    num_workers: int = 6,
    force: bool = False,
) -> dict[str, Any]:
    steps_path = data_root / "steps" / f"{split}.jsonl"
    if not steps_path.is_file():
        raise FileNotFoundError(f"Missing sm step file: {steps_path}")

    cache_dir = data_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_st = sm_cache_safetensors_path(cache_dir, split)
    out_meta = sm_cache_metadata_path(cache_dir, split)

    steps_sha = sha256_file(steps_path)
    manifest_path = data_root / "manifest.json"
    manifest_sha = sha256_file(manifest_path) if manifest_path.is_file() else None

    if not force and out_st.is_file() and out_meta.is_file():
        try:
            existing = json.loads(out_meta.read_text(encoding="utf-8"))
            if (
                existing.get("steps_sha256") == steps_sha
                and existing.get("model_id") == encoder.model_id
                and existing.get("cache_version") == SM_CACHE_VERSION
                and existing.get("width") == encoder.width
                and existing.get("height") == encoder.height
                and existing.get("max_txt_len") == encoder.max_txt_len
                and existing.get("normalize_features") == encoder.normalize_features
            ):
                print(
                    f"[skip] {split}: up-to-date sm cache ({existing['num_rows']} rows, "
                    f"sha256={steps_sha[:12]}) -> {out_st}"
                )
                return existing
        except Exception:
            pass

    t0 = time.perf_counter()
    rows = _load_steps(steps_path)
    n_rows = len(rows)
    if n_rows == 0:
        raise ValueError(f"Split {split!r} has 0 rows in {steps_path}")
    if n_rows >= SM_SPLIT_ROW_STRIDE:
        raise ValueError(
            f"Split {split!r} has {n_rows} rows >= SM_SPLIT_ROW_STRIDE ({SM_SPLIT_ROW_STRIDE})"
        )

    # Deduplicate images and instructions independently for minimal VRAM/disk footprint.
    unique_imgs: list[Path] = []
    img_to_uid: dict[str, int] = {}
    row_to_img = torch.empty((n_rows,), dtype=torch.int32)

    unique_txts: list[str] = []
    txt_to_uid: dict[str, int] = {}
    row_to_txt = torch.empty((n_rows,), dtype=torch.int32)

    for idx, row in enumerate(rows):
        if "row_id" in row:
            rid = int(row["row_id"])
            expected_global = SM_SPLIT_TO_ID[split] * SM_SPLIT_ROW_STRIDE + idx
            if rid != idx and rid != expected_global:
                raise ValueError(
                    f"Row order mismatch in {steps_path} at line {idx}: "
                    f"row_id={rid} (expected {idx} or {expected_global})"
                )
        img_p = _resolve_image_path(data_root, row)
        img_k = str(img_p)
        uid_i = img_to_uid.get(img_k)
        if uid_i is None:
            uid_i = len(unique_imgs)
            img_to_uid[img_k] = uid_i
            unique_imgs.append(img_p)
        row_to_img[idx] = uid_i

        instr = str(row["instruction"]).strip()
        uid_t = txt_to_uid.get(instr)
        if uid_t is None:
            uid_t = len(unique_txts)
            txt_to_uid[instr] = uid_t
            unique_txts.append(instr)
        row_to_txt[idx] = uid_t

    n_uimg = len(unique_imgs)
    n_utxt = len(unique_txts)
    print(
        f"[extract-sm] {split}: {n_rows} rows -> {n_uimg} unique imgs + {n_utxt} unique instrs "
        f"(img_bs={image_batch_size}, txt_bs={text_batch_size}, device={encoder.device})",
        flush=True,
    )

    # 1. Encode unique images via model.model.visual ONLY (zero LM layers!).
    h_vis_grid = torch.empty((n_uimg, SM_NUM_VIS_TOKENS, SM_HIDDEN_SIZE), dtype=torch.float16)
    t_vis0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
        for start in range(0, n_uimg, image_batch_size):
            end = min(start + image_batch_size, n_uimg)
            imgs = list(pool.map(_load_rgb, unique_imgs[start:end]))
            h_vis_grid[start:end] = encoder.encode_image(
                imgs, return_dtype=torch.float16, output_device="cpu"
            )
            if end == n_uimg or ((start // image_batch_size) + 1) % 40 == 0:
                el = time.perf_counter() - t_vis0
                rate = end / max(el, 1e-6)
                eta = (n_uimg - end) / max(rate, 1e-6)
                print(
                    f"  {split} [visual]: {end}/{n_uimg} ({rate:.1f} img/s, elapsed {el:.1f}s, eta {eta:.1f}s)",
                    flush=True,
                )
    vis_sec = time.perf_counter() - t_vis0

    # 2. Encode unique instructions via text-only language_model (no image!).
    h_txt = torch.empty((n_utxt, SM_MAX_TXT_LEN, SM_HIDDEN_SIZE), dtype=torch.float16)
    txt_mask = torch.empty((n_utxt, SM_MAX_TXT_LEN), dtype=torch.bool)
    t_txt0 = time.perf_counter()
    for start in range(0, n_utxt, text_batch_size):
        end = min(start + text_batch_size, n_utxt)
        ht, tm = encoder.encode_text(
            unique_txts[start:end],
            return_dtype=torch.float16,
            output_device="cpu",
            use_cache=False,
        )
        h_txt[start:end] = ht
        txt_mask[start:end] = tm
        if end == n_utxt or ((start // text_batch_size) + 1) % 40 == 0:
            el = time.perf_counter() - t_txt0
            rate = end / max(el, 1e-6)
            print(
                f"  {split} [text]:   {end}/{n_utxt} ({rate:.1f} txt/s, elapsed {el:.1f}s)",
                flush=True,
            )
    txt_sec = time.perf_counter() - t_txt0

    for name, tensor in (("h_vis_grid", h_vis_grid), ("h_txt", h_txt)):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite values detected in {split}/{name}")

    header_meta = {
        "split": split,
        "split_id": str(SM_SPLIT_TO_ID[split]),
        "split_row_stride": str(SM_SPLIT_ROW_STRIDE),
        "num_rows": str(n_rows),
        "num_unique_imgs": str(n_uimg),
        "num_unique_txts": str(n_utxt),
        "model_id": encoder.model_id,
        "cache_version": SM_CACHE_VERSION,
        "width": str(encoder.width),
        "height": str(encoder.height),
        "max_txt_len": str(encoder.max_txt_len),
        "normalize_features": str(encoder.normalize_features),
        "steps_sha256": steps_sha,
    }
    tmp_st = out_st.with_suffix(".safetensors.tmp")
    save_file(
        {
            "h_vis_grid": h_vis_grid,
            "row_to_img": row_to_img,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
            "row_to_txt": row_to_txt,
        },
        str(tmp_st),
        metadata=header_meta,
    )
    os.replace(tmp_st, out_st)

    st_sha = sha256_file(out_st)
    elapsed_total = time.perf_counter() - t0
    size_mib = out_st.stat().st_size / (1024 * 1024)
    meta_payload: dict[str, Any] = {
        "schema_version": 1,
        "cache_version": SM_CACHE_VERSION,
        "cache_file": out_st.name,
        "split": split,
        "split_id": SM_SPLIT_TO_ID[split],
        "split_row_stride": SM_SPLIT_ROW_STRIDE,
        "num_rows": n_rows,
        "num_unique_imgs": n_uimg,
        "num_unique_txts": n_utxt,
        "model_id": encoder.model_id,
        "width": encoder.width,
        "height": encoder.height,
        "grid_shape": [encoder.grid_h, encoder.grid_w],
        "hidden_size": encoder.hidden_size,
        "max_txt_len": encoder.max_txt_len,
        "normalize_features": encoder.normalize_features,
        "steps_sha256": steps_sha,
        "manifest_sha256": manifest_sha,
        "safetensors_sha256": st_sha,
        "size_bytes": int(out_st.stat().st_size),
        "shapes": {
            "h_vis_grid": list(h_vis_grid.shape),
            "row_to_img": list(row_to_img.shape),
            "h_txt": list(h_txt.shape),
            "txt_mask": list(txt_mask.shape),
            "row_to_txt": list(row_to_txt.shape),
        },
        "mean_txt_tokens": float(txt_mask.float().sum(dim=-1).mean().item()),
        "max_txt_tokens_seen": int(txt_mask.sum(dim=-1).max().item()),
        "visual_sec": round(vis_sec, 2),
        "text_sec": round(txt_sec, 2),
        "elapsed_sec": round(elapsed_total, 2),
    }
    _atomic_write_json(out_meta, meta_payload)
    print(
        f"[done] {split}: {n_rows} rows ({n_uimg} imgs, {n_utxt} txts) -> {out_st.name} "
        f"({size_mib:.1f} MiB, {elapsed_total:.1f}s [vis {vis_sec:.1f}s + txt {txt_sec:.1f}s], "
        f"mean_txt={meta_payload['mean_txt_tokens']:.1f}, max_txt={meta_payload['max_txt_tokens_seen']})",
        flush=True,
    )
    return meta_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract Jev-Visual-101M deduplicated fp16 safetensors caches for unjev/sm."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/unjev/sm"),
        help="Dataset root containing steps/{split}.jsonl and images/",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        choices=list(SM_SPLIT_ORDER),
        help="Splits to extract (defaults to all existing splits in steps/)",
    )
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--model-id", type=str, default=SM_MODEL_ID)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    data_root = args.data_root.expanduser().resolve()
    if args.splits is None:
        splits = [sp for sp in SM_SPLIT_ORDER if (data_root / "steps" / f"{sp}.jsonl").is_file()]
        if not splits:
            raise FileNotFoundError(f"No steps/*.jsonl splits found under {data_root / 'steps'}")
    else:
        splits = list(args.splits)

    t_load = time.perf_counter()
    encoder = JevVisual101MEncoder(
        model_id=args.model_id,
        device=args.device,
        dtype=torch.bfloat16,
        width=SM_IMAGE_WIDTH,
        height=SM_IMAGE_HEIGHT,
        max_txt_len=SM_MAX_TXT_LEN,
        normalize_features=True,
        compile_visual=False,
        local_files_only=True,
    )
    print(f"Loaded {args.model_id} (Jev-Visual-101M) on {args.device} in {time.perf_counter() - t_load:.2f}s")

    meta_index_path = data_root / "cache" / f"{SM_CACHE_FILE_PREFIX}_meta.json"
    summary: dict[str, Any] = {
        "schema_version": 1,
        "cache_version": SM_CACHE_VERSION,
        "model_id": encoder.model_id,
        "width": encoder.width,
        "height": encoder.height,
        "split_row_stride": SM_SPLIT_ROW_STRIDE,
        "splits": {},
    }
    if meta_index_path.is_file():
        try:
            prev = json.loads(meta_index_path.read_text(encoding="utf-8"))
            if prev.get("model_id") == encoder.model_id and isinstance(prev.get("splits"), dict):
                summary["splits"].update(prev["splits"])
        except Exception:
            pass

    for split in splits:
        meta = extract_sm_split_cache(
            data_root=data_root,
            split=split,
            encoder=encoder,
            image_batch_size=args.image_batch_size,
            text_batch_size=args.text_batch_size,
            num_workers=args.num_workers,
            force=args.force,
        )
        summary["splits"][split] = {
            "cache_file": meta["cache_file"],
            "num_rows": meta["num_rows"],
            "num_unique_imgs": meta["num_unique_imgs"],
            "num_unique_txts": meta["num_unique_txts"],
            "size_bytes": meta["size_bytes"],
            "steps_sha256": meta["steps_sha256"],
            "safetensors_sha256": meta["safetensors_sha256"],
        }

    _atomic_write_json(meta_index_path, summary)
    print(f"Wrote sm cache summary -> {meta_index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
