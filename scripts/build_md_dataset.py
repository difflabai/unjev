#!/usr/bin/env python3
"""CLI entrypoint to build data/unjev/md (100% CPU-only, zero local GPU usage)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from unjev.md_data.builder import MdBuildConfig, build_md_dataset


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="Build data/unjev/md (960x576, 100% Apache-2.0/MIT).")
    ap.add_argument("--sm-root", type=Path, default=Path("data/unjev/sm"))
    ap.add_argument("--md-raw-dir", type=Path, default=Path("data/unjev/md/_raw"))
    ap.add_argument("--out-root", type=Path, default=Path("data/unjev/md"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mad-threshold", type=float, default=3.0)
    ap.add_argument("--no-hf", action="store_true")
    ap.add_argument("--no-previews", action="store_true")
    ap.add_argument("--skip-integrity", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="Optional downscale factor for fast smoke builds.")
    args = ap.parse_args()

    s = float(args.scale)
    cfg = MdBuildConfig(
        sm_root=args.sm_root,
        md_raw_dir=args.md_raw_dir,
        out_root=args.out_root,
        guiact_multi_train=max(1, int(round(12000 * s))),
        guiact_multi_val=max(1, int(round(500 * s))),
        aguvis_mind2web_train=max(1, int(round(7000 * s))),
        aguvis_mind2web_val=max(1, int(round(350 * s))),
        aguvis_guide_train=max(1, int(round(8000 * s))),
        aguvis_guide_val=max(1, int(round(350 * s))),
        aguvis_miniwob_train=max(1, int(round(5000 * s))),
        aguvis_miniwob_val=max(1, int(round(200 * s))),
        guiact_single_train=max(1, int(round(14000 * s))),
        guiact_single_val=max(1, int(round(450 * s))),
        os_atlas_train=max(1, int(round(12000 * s))),
        os_atlas_val=max(1, int(round(450 * s))),
        aria_ui_train=max(1, int(round(6000 * s))),
        aria_ui_val=max(1, int(round(300 * s))),
        web_train_episodes=max(1, int(round(2250 * s))),
        web_val_episodes=max(1, int(round(90 * s))),
        game_train_episodes=max(1, int(round(1150 * s))),
        game_val_episodes=max(1, int(round(60 * s))),
        browser_workers=int(args.workers),
        mad_threshold=float(args.mad_threshold),
        include_hf=not args.no_hf,
        generate_previews=not args.no_previews,
        run_integrity=not args.skip_integrity,
    )
    manifest = build_md_dataset(cfg)
    print(json.dumps({"splits": manifest["splits"], "elapsed_sec": manifest["build_elapsed_sec"]}, indent=2))


if __name__ == "__main__":
    main()
