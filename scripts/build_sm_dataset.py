#!/usr/bin/env python3
"""Build data/unjev/sm (Apache-2.0/MIT HF stack + Playwright Chromium suite)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from unjev.sm_data.builder import SmBuildConfig, build_sm_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build data/unjev/sm dataset.")
    p.add_argument("--raw-dir", type=Path, default=Path("data/unjev/sm/_raw"))
    p.add_argument("--out-root", type=Path, default=Path("data/unjev/sm"))
    p.add_argument("--preset", choices=("sm", "smoke"), default="sm")
    p.add_argument("--workers", type=int, default=8, help="Parallel Playwright Chromium worker count.")
    p.add_argument("--no-hf", action="store_true", help="Build Playwright browser suite only (for smoke tests).")
    p.add_argument("--no-previews", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.preset == "smoke":
        cfg = SmBuildConfig(
            raw_dir=args.raw_dir,
            out_root=args.out_root,
            guiact_single_train_quotas={"click": 16, "type": 6, "scroll": 4, "done": 4},
            guiact_multi_train_quotas={"click": 4, "type": 2, "scroll": 2, "done": 2},
            guiact_val_target=16,
            omniact_train_max=20,
            omniact_val_max=8,
            omniact_test_max=10,
            screenspot_max=12,
            ui_vision_max=12,
            browser_train_episodes=18,
            browser_val_episodes=6,
            browser_holdout_in_dist=6,
            browser_holdout_ood_visual=6,
            browser_holdout_ood_both=4,
            browser_workers=min(args.workers, 4),
            include_hf=not args.no_hf,
            generate_previews=not args.no_previews,
        )
    else:
        cfg = SmBuildConfig(
            raw_dir=args.raw_dir,
            out_root=args.out_root,
            browser_workers=args.workers,
            include_hf=not args.no_hf,
            generate_previews=not args.no_previews,
        )

    t0 = time.perf_counter()
    manifest = build_sm_dataset(cfg)
    dt = time.perf_counter() - t0
    print(f"Built unjev/{args.preset} at {cfg.out_root} in {dt:.1f}s")
    print(json.dumps({"splits": manifest["splits"], "previews": manifest["previews"], "integrity_audit": manifest["integrity_audit"]}, indent=2))


if __name__ == "__main__":
    main()
