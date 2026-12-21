#!/usr/bin/env python3
"""Materialize crisp 960x576 RGB PNGs for all 22,714 unique images in data/unjev/sm.

Preserves the exact 5:3 aspect ratio and centered letterbox geometry of the
locked 640x384 dataset (so every normalized [0, 1] click/bbox label in
steps/*.jsonl remains invariant) while rendering high-res HF sources
(GUIAct, OmniAct, ScreenSpot-v2, UI-Vision) directly from `_raw/` and
cleanly Lanczos-upscaling native 640x384 Playwright browser PNGs 1.5x.

Does NOT modify existing `images/` or `steps/*.jsonl`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from unjev.sm_env.schema import (
    SM_HEIGHT,
    SM_SPLITS,
    SM_WIDTH,
    compute_letterbox_transform,
    letterbox_image,
)

TARGET_W = 960
TARGET_H = 576
assert TARGET_W * SM_HEIGHT == TARGET_H * SM_WIDTH, "960x576 must preserve exact 5:3 ratio of 640x384"


def _max_norm_delta(orig_w: int, orig_h: int) -> float:
    tf640 = compute_letterbox_transform(orig_w, orig_h, target_w=SM_WIDTH, target_h=SM_HEIGHT)
    tf960 = compute_letterbox_transform(orig_w, orig_h, target_w=TARGET_W, target_h=TARGET_H)
    # Check corners of original content mapped to [0, 1]^2
    pts = ((0.0, 0.0), (1.0, 1.0), (0.5, 0.5))
    return max(
        max(abs(a[0] - b[0]), abs(a[1] - b[1]))
        for u, v in pts
        for a, b in [(tf640.map_point_norm(u, v), tf960.map_point_norm(u, v))]
    )


def _render_from_bytes(
    raw_bytes: bytes,
    out_path_str: str,
    expected_orig: tuple[int, int] | None,
    compress_level: int = 3,
) -> tuple[str, int, int, float]:
    out_path = Path(out_path_str)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        ow, oh = im.size
        if expected_orig is not None and (ow, oh) != expected_orig:
            raise ValueError(
                f"Raw size mismatch for {out_path}: got {(ow, oh)}, expected {expected_orig}"
            )
        lb, _ = letterbox_image(im, target_w=TARGET_W, target_h=TARGET_H)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lb.save(out_path, format="PNG", compress_level=compress_level)
    return (out_path_str, ow, oh, _max_norm_delta(ow, oh))


def _render_from_b64(
    b64_str: str,
    out_path_str: str,
    expected_orig: tuple[int, int] | None,
    compress_level: int = 3,
) -> tuple[str, int, int, float]:
    return _render_from_bytes(
        base64.b64decode(b64_str),
        out_path_str,
        expected_orig,
        compress_level=compress_level,
    )


def _render_from_file(
    src_path_str: str,
    out_path_str: str,
    expected_orig: tuple[int, int] | None,
    is_upscale_640: bool = False,
    compress_level: int = 3,
) -> tuple[str, int, int, float]:
    out_path = Path(out_path_str)
    with Image.open(src_path_str) as im:
        ow, oh = im.size
        if is_upscale_640:
            if (ow, oh) != (SM_WIDTH, SM_HEIGHT):
                raise ValueError(f"Expected 640x384 browser PNG at {src_path_str}, got {(ow, oh)}")
            up = im.convert("RGB").resize((TARGET_W, TARGET_H), resample=Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            up.save(out_path, format="PNG", compress_level=compress_level)
            return (out_path_str, ow, oh, 0.0)
        if expected_orig is not None and (ow, oh) != expected_orig:
            raise ValueError(
                f"Raw size mismatch for {out_path} ({src_path_str}): got {(ow, oh)}, expected {expected_orig}"
            )
        lb, _ = letterbox_image(im, target_w=TARGET_W, target_h=TARGET_H)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lb.save(out_path, format="PNG", compress_level=compress_level)
        return (out_path_str, ow, oh, _max_norm_delta(ow, oh))


def _verify_png_batch(paths: list[str]) -> tuple[int, list[str]]:
    bad: list[str] = []
    ok = 0
    for p_str in paths:
        p = Path(p_str)
        if not p.is_file():
            bad.append(f"MISSING:{p_str}")
            continue
        try:
            with Image.open(p) as im:
                if im.size != (TARGET_W, TARGET_H) or im.mode != "RGB":
                    bad.append(f"BAD_FMT:{p_str}:{im.size}:{im.mode}")
                else:
                    ok += 1
        except Exception as exc:
            bad.append(f"CORRUPT:{p_str}:{exc}")
    return ok, bad


def _collect_manifest(data_root: Path) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for split in SM_SPLITS:
        step_file = data_root / "steps" / f"{split}.jsonl"
        with step_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ip = str(rec["image_path"])
                if ip in manifest:
                    continue
                meta = rec.get("meta") or {}
                lb = meta.get("letterbox") or {}
                exp_orig = (
                    (int(lb["orig_w"]), int(lb["orig_h"]))
                    if ("orig_w" in lb and "orig_h" in lb)
                    else None
                )
                manifest[ip] = {
                    "split": split,
                    "source": str(rec["source"]),
                    "image_path": ip,
                    "image_id": str(meta.get("image_id") or ""),
                    "expected_orig": exp_orig,
                }
    return manifest


def _out_path_for(out_root: Path, image_path: str) -> Path:
    assert image_path.startswith("images/"), f"Unexpected image_path: {image_path}"
    return out_root / image_path[len("images/") :]


def _drain_futures(futures: set, max_pending: int, stats: dict[str, Any]) -> set:
    if len(futures) <= max_pending:
        return futures
    done_list = []
    for fut in as_completed(futures):
        _, _, _, delta = fut.result()
        stats["written"] += 1
        if delta > stats["max_norm_delta"]:
            stats["max_norm_delta"] = delta
        done_list.append(fut)
        if len(futures) - len(done_list) <= max_pending // 2:
            break
    for fut in done_list:
        futures.remove(fut)
    return futures


def materialize(
    data_root: Path,
    out_root: Path,
    *,
    workers: int = 20,
    compress_level: int = 3,
    skip_existing: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_root = data_root / "_raw"
    manifest = _collect_manifest(data_root)
    print(f"[manifest] {len(manifest):,} unique images across {len(SM_SPLITS)} splits")

    # Pre-create split output directories
    for split in SM_SPLITS:
        (out_root / split).mkdir(parents=True, exist_ok=True)

    # Group items by source handler
    browser_items: list[dict[str, Any]] = []
    uiv_items: list[dict[str, Any]] = []
    ss2_items: list[dict[str, Any]] = []
    oa_items: list[dict[str, Any]] = []
    ga_by_pq: dict[Path, dict[str, list[dict[str, Any]]]] = {}

    for item in manifest.values():
        out_p = _out_path_for(out_root, item["image_path"])
        if skip_existing and out_p.is_file():
            continue
        src = item["source"]
        sp = item["split"]
        if src == "playwright_browser":
            browser_items.append(item)
        elif src == "ui_vision":
            uiv_items.append(item)
        elif src == "screenspot_v2":
            ss2_items.append(item)
        elif src == "omniact":
            oa_items.append(item)
        elif src == "guiact_web_single":
            pq_name = "web-single_test_images.parquet" if sp == "guiact_test" else "web-single_train_images.parquet"
            ga_by_pq.setdefault(raw_root / "guiact" / pq_name, {}).setdefault(item["image_id"], []).append(item)
        elif src == "guiact_web_multi":
            pq_name = "web-multi_test_images.parquet" if sp == "guiact_test" else "web-multi_train_images.parquet"
            ga_by_pq.setdefault(raw_root / "guiact" / pq_name, {}).setdefault(item["image_id"], []).append(item)
        else:
            raise ValueError(f"Unsupported source {src!r} for {item['image_path']}")

    stats: dict[str, Any] = {"written": 0, "max_norm_delta": 0.0, "by_group": {}}
    max_pending = max(64, workers * 8)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures: set = set()

        # 1. Playwright browser PNGs: clean 1.5x Lanczos upscale from native 640x384
        t_g = time.perf_counter()
        before = stats["written"]
        for item in browser_items:
            src_p = data_root / item["image_path"]
            out_p = _out_path_for(out_root, item["image_path"])
            futures.add(
                pool.submit(_render_from_file, str(src_p), str(out_p), None, True, compress_level)
            )
            futures = _drain_futures(futures, max_pending, stats)
        for fut in as_completed(futures):
            _, _, _, delta = fut.result()
            stats["written"] += 1
            stats["max_norm_delta"] = max(stats["max_norm_delta"], delta)
        futures.clear()
        stats["by_group"]["playwright_browser"] = stats["written"] - before
        print(f"[browser] wrote {stats['written'] - before:,} in {time.perf_counter() - t_g:.1f}s")

        # 2. UI-Vision raw files
        t_g = time.perf_counter()
        before = stats["written"]
        if uiv_items:
            uiv_dir = raw_root / "ui_vision" / "images" / "element_grounding"
            uiv_by_stem: dict[str, list[Path]] = {}
            for p in uiv_dir.iterdir():
                if p.is_file():
                    uiv_by_stem.setdefault(p.stem, []).append(p)
            for item in uiv_items:
                stem = Path(item["image_path"]).stem
                cands = uiv_by_stem.get(stem, [])
                if not cands:
                    raise FileNotFoundError(f"Missing UI-Vision raw file for stem={stem}")
                chosen = cands[0]
                if len(cands) > 1 and item["expected_orig"] is not None:
                    for c in cands:
                        with Image.open(c) as im:
                            if im.size == item["expected_orig"]:
                                chosen = c
                                break
                out_p = _out_path_for(out_root, item["image_path"])
                futures.add(
                    pool.submit(
                        _render_from_file,
                        str(chosen),
                        str(out_p),
                        item["expected_orig"],
                        False,
                        compress_level,
                    )
                )
                futures = _drain_futures(futures, max_pending, stats)
        for fut in as_completed(futures):
            _, _, _, delta = fut.result()
            stats["written"] += 1
            stats["max_norm_delta"] = max(stats["max_norm_delta"], delta)
        futures.clear()
        stats["by_group"]["ui_vision"] = stats["written"] - before
        print(f"[ui_vision] wrote {stats['written'] - before:,} in {time.perf_counter() - t_g:.1f}s")

        # 3. ScreenSpot-v2 zip
        t_g = time.perf_counter()
        before = stats["written"]
        if ss2_items:
            ss2_zip = raw_root / "screenspot_v2" / "screenspotv2_image.zip"
            with zipfile.ZipFile(ss2_zip) as zf:
                stem_to_zkeys: dict[str, list[str]] = {}
                for zn in zf.namelist():
                    if zn.startswith("screenspotv2_image/") and not zn.endswith("/"):
                        stem_to_zkeys.setdefault(Path(zn).stem, []).append(zn)
                for item in ss2_items:
                    stem = Path(item["image_path"]).stem
                    cands = stem_to_zkeys.get(stem, [])
                    if not cands:
                        raise FileNotFoundError(f"Missing ScreenSpot-v2 entry for stem={stem}")
                    raw_bytes = None
                    if len(cands) == 1 or item["expected_orig"] is None:
                        raw_bytes = zf.read(cands[0])
                    else:
                        for c in cands:
                            b = zf.read(c)
                            with Image.open(io.BytesIO(b)) as im:
                                if im.size == item["expected_orig"]:
                                    raw_bytes = b
                                    break
                        if raw_bytes is None:
                            raw_bytes = zf.read(cands[0])
                    out_p = _out_path_for(out_root, item["image_path"])
                    futures.add(
                        pool.submit(
                            _render_from_bytes,
                            raw_bytes,
                            str(out_p),
                            item["expected_orig"],
                            compress_level,
                        )
                    )
                    futures = _drain_futures(futures, max_pending, stats)
        for fut in as_completed(futures):
            _, _, _, delta = fut.result()
            stats["written"] += 1
            stats["max_norm_delta"] = max(stats["max_norm_delta"], delta)
        futures.clear()
        stats["by_group"]["screenspot_v2"] = stats["written"] - before
        print(f"[screenspot_v2] wrote {stats['written'] - before:,} in {time.perf_counter() - t_g:.1f}s")

        # 4. OmniAct zip (md5(ifn)[:12] -> oa_{slug}.png)
        t_g = time.perf_counter()
        before = stats["written"]
        if oa_items:
            oa_zip = raw_root / "omniact" / "data.zip"
            with zipfile.ZipFile(oa_zip) as zf:
                slug_to_zkey: dict[str, str] = {}
                for zn in zf.namelist():
                    if zn.endswith("/"):
                        continue
                    slug = hashlib.md5(zn.encode("utf-8")).hexdigest()[:12]
                    slug_to_zkey[f"oa_{slug}"] = zn
                for item in oa_items:
                    stem = Path(item["image_path"]).stem
                    zkey = slug_to_zkey.get(stem)
                    if zkey is None:
                        raise FileNotFoundError(f"Missing OmniAct zip entry for stem={stem}")
                    raw_bytes = zf.read(zkey)
                    out_p = _out_path_for(out_root, item["image_path"])
                    futures.add(
                        pool.submit(
                            _render_from_bytes,
                            raw_bytes,
                            str(out_p),
                            item["expected_orig"],
                            compress_level,
                        )
                    )
                    futures = _drain_futures(futures, max_pending, stats)
        for fut in as_completed(futures):
            _, _, _, delta = fut.result()
            stats["written"] += 1
            stats["max_norm_delta"] = max(stats["max_norm_delta"], delta)
        futures.clear()
        stats["by_group"]["omniact"] = stats["written"] - before
        print(f"[omniact] wrote {stats['written'] - before:,} in {time.perf_counter() - t_g:.1f}s")

        # 5. GUIAct parquets (streamed once per parquet with bounded in-flight workers)
        for pq_path, needed_map in sorted(ga_by_pq.items()):
            t_g = time.perf_counter()
            before = stats["written"]
            seen_ids: set[str] = set()
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(columns=["__index_level_0__", "base64"], batch_size=64):
                d = batch.to_pydict()
                for img_id, b64_str in zip(d["__index_level_0__"], d["base64"]):
                    iid = str(img_id)
                    if iid not in needed_map or iid in seen_ids:
                        continue
                    seen_ids.add(iid)
                    for item in needed_map[iid]:
                        out_p = _out_path_for(out_root, item["image_path"])
                        futures.add(
                            pool.submit(
                                _render_from_b64,
                                b64_str,
                                str(out_p),
                                item["expected_orig"],
                                compress_level,
                            )
                        )
                        futures = _drain_futures(futures, max_pending, stats)
                if len(seen_ids) >= len(needed_map):
                    break
            for fut in as_completed(futures):
                _, _, _, delta = fut.result()
                stats["written"] += 1
                stats["max_norm_delta"] = max(stats["max_norm_delta"], delta)
            futures.clear()
            missing_ids = set(needed_map.keys()) - seen_ids
            if missing_ids:
                raise RuntimeError(
                    f"Missing {len(missing_ids)} GUIAct image_ids in {pq_path.name}: {sorted(missing_ids)[:5]}"
                )
            stats["by_group"][pq_path.name] = stats["written"] - before
            print(f"[{pq_path.name}] wrote {stats['written'] - before:,} in {time.perf_counter() - t_g:.1f}s")

        # 6. Exhaustive verification of ALL 22,714 PNGs (size=960x576, mode=RGB)
        t_v = time.perf_counter()
        all_out_paths = [str(_out_path_for(out_root, ip)) for ip in sorted(manifest.keys())]
        chunk = max(1, (len(all_out_paths) + workers - 1) // workers)
        ver_futs = [
            pool.submit(_verify_png_batch, all_out_paths[i : i + chunk])
            for i in range(0, len(all_out_paths), chunk)
        ]
        ok_total = 0
        bad_all: list[str] = []
        for fut in as_completed(ver_futs):
            ok_c, bad_c = fut.result()
            ok_total += ok_c
            bad_all.extend(bad_c)
        if bad_all or ok_total != len(manifest):
            raise RuntimeError(
                f"Verification failed: ok={ok_total}/{len(manifest)}, errors={bad_all[:10]}"
            )
        print(
            f"[verify] {ok_total:,}/{len(manifest):,} PNGs verified 960x576 RGB "
            f"in {time.perf_counter() - t_v:.1f}s"
        )

    # 7. Spot-check pixel alignment against original 640x384 PNGs across every source
    spot_mae: dict[str, float] = {}
    by_src_sample: dict[str, list[str]] = {}
    for ip, item in manifest.items():
        lst = by_src_sample.setdefault(item["source"], [])
        if len(lst) < 20:
            lst.append(ip)
    for src, ips in sorted(by_src_sample.items()):
        maes = []
        for ip in ips:
            p640 = data_root / ip
            p960 = _out_path_for(out_root, ip)
            with Image.open(p640) as im640, Image.open(p960) as im960:
                down = im960.resize((SM_WIDTH, SM_HEIGHT), resample=Image.Resampling.LANCZOS)
                a = np.asarray(im640.convert("RGB"), dtype=np.float32)
                b = np.asarray(down, dtype=np.float32)
                maes.append(float(np.mean(np.abs(a - b))))
        spot_mae[src] = round(float(np.mean(maes)), 3)
        if spot_mae[src] > 15.0:
            raise RuntimeError(f"Pixel alignment spot-check failed for {src}: MAE={spot_mae[src]}")

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "total_unique": len(manifest),
        "written": stats["written"],
        "verified_ok": ok_total,
        "target_size": [TARGET_W, TARGET_H],
        "max_norm_bbox_delta_vs_640x384": round(stats["max_norm_delta"], 6),
        "spot_check_640_mae_by_source": spot_mae,
        "by_group": stats["by_group"],
        "elapsed_s": elapsed,
    }
    print("[summary]", json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Materialize crisp 960x576 PNGs for data/unjev/sm.")
    parser.add_argument("--data-root", type=Path, default=Path("data/unjev/sm"))
    parser.add_argument("--out-root", type=Path, default=None, help="Defaults to <data-root>/images_960x576")
    parser.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 8))
    parser.add_argument("--compress-level", type=int, default=3)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_root = args.out_root or (args.data_root / "images_960x576")
    materialize(
        args.data_root,
        out_root,
        workers=int(args.workers),
        compress_level=int(args.compress_level),
        skip_existing=bool(args.skip_existing),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
