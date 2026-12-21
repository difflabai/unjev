#!/usr/bin/env python3
"""Build the MineOS data/unjev/xs computer-use dataset (or a tiny smoke preset)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from unjev.data.generator import DatasetBuildConfig, build_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the MineOS click-and-type computer-use dataset.")
    p.add_argument("--root", type=Path, default=Path("data/unjev/xs"), help="Output dataset root directory.")
    p.add_argument("--preset", choices=("xs", "smoke"), default="xs", help="Dataset size preset.")
    p.add_argument("--image-size", type=int, default=384, help="Square screenshot resolution (default 384).")
    p.add_argument("--workers", type=int, default=16, help="Number of parallel rendering worker processes.")
    p.add_argument("--no-previews", action="store_true", help="Skip generating preview contact sheets.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.preset == "smoke":
        cfg = DatasetBuildConfig(
            root_dir=args.root,
            image_size=args.image_size,
            train_episodes=80,
            val_episodes=20,
            test_in_dist_episodes=10,
            test_ood_visual_episodes=6,
            test_ood_text_episodes=4,
            workers=min(args.workers, 8),
            generate_previews=not args.no_previews,
        )
    else:
        cfg = DatasetBuildConfig(
            root_dir=args.root,
            image_size=args.image_size,
            train_episodes=2400,
            val_episodes=300,
            test_in_dist_episodes=250,
            test_ood_visual_episodes=150,
            test_ood_text_episodes=100,
            workers=args.workers,
            generate_previews=not args.no_previews,
        )

    t0 = time.perf_counter()
    manifest = build_dataset(cfg)
    dt = time.perf_counter() - t0
    print(f"Built MineOS ({args.preset}) at {cfg.root_dir} in {dt:.2f}s")
    print(json.dumps({"splits": manifest["splits"], "previews": manifest["previews"], "integrity_audit": manifest["integrity_audit"]}, indent=2))


if __name__ == "__main__":
    main()
