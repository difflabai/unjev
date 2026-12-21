#!/usr/bin/env python3
"""Run the unjev Generalization Arena & Video Harness on any trained HyperGAN checkpoint (or CPU dry-run).

Usage examples:
  # Full 5-suite benchmark + MP4 videos on iter-4c champion (lightweight B=1 on cuda:0 or cuda:1;
  # K-particle argmax D critic reranking is enabled by default, pass --no-rerank-critic to disable):
  python scripts/run_arena.py \
      --run runs/unjev-sm-4b-hndl-fullres606-hybrid --checkpoint best \
      --suites minesweeper,solitaire,dino,chess,unseen_web \
      --device cuda:0 --particles 16

  # Fast CPU-only dry-run (dummy or visual chess oracle, zero GPU usage):
  CUDA_VISIBLE_DEVICES="" python scripts/run_arena.py \
      --dummy --suites chess --episodes 2 --no-video --out /tmp/arena_dryrun
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from unjev.arena.agent import ArenaAgent, DummyArenaAgent, resolve_checkpoint_path
from unjev.arena.chess_elo import BUILTIN_CHESS_TIERS, make_visual_oracle_chess_policy
from unjev.arena.runner import ArenaRunConfig, run_arena
from unjev.arena.types import ARENA_SUITES, VideoRenderConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run unjev Generalization Arena & Video Harness.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=str, help="Path to HyperGAN run directory (e.g. runs/unjev-sm-4b-hndl-fullres606-hybrid)")
    src.add_argument("--dummy", action="store_true", help="Run with CPU dummy random click policy (dry-run)")
    src.add_argument("--oracle-chess", action="store_true", help="Run with CPU AlphaBeta-D2 2-click visual chess policy (calibration dry-run)")

    p.add_argument("--checkpoint", type=str, default="best", help="Checkpoint selector: best, latest, step number, or explicit path")
    p.add_argument("--model-id", type=str, default=None, help="Optional override HuggingFace VLM model ID")
    p.add_argument("--suites", type=str, default=",".join(ARENA_SUITES), help=f"Comma-separated subset of {','.join(ARENA_SUITES)}")
    p.add_argument("--episodes", type=int, default=None, help="Override episode count (or games/tier for chess) across all selected suites")
    p.add_argument(
        "--episodes-map",
        type=str,
        default=None,
        help="Optional per-suite counts e.g. 'minesweeper=10,solitaire=3,dino=3,chess=2,unseen_web=5'",
    )
    p.add_argument("--chess-games-per-tier", type=int, default=4, help="Games per opponent tier in Visual Chess Elo")
    p.add_argument("--chess-all-tiers", action="store_true", help="Disable adaptive early stop and play all Chess tiers")
    p.add_argument("--chess-max-plies", type=int, default=100, help="Max total plies per chess game before draw adjudication")
    p.add_argument("--chess-max-illegal", type=int, default=6, help="Consecutive illegal actions before graceful chess forfeit")
    p.add_argument("--max-steps", type=int, default=None, help="Optional override max steps per episode")
    p.add_argument("--device", type=str, default="cuda:1", help="Inference device (default cuda:1; cuda:0 allowed for lightweight B=1 Arena)")
    p.add_argument("--particles", type=int, default=16, help="Number of ParticleGAN particles K (1 or 16)")
    p.add_argument("--no-rerank-critic", action="store_true", help="Disable K-particle argmax D critic reranking")
    p.add_argument("--seed", type=int, default=0, help="Base deterministic seed")
    p.add_argument("--out", type=str, default=None, help="Output directory (defaults to runs/<name>/arena/step<step>)")
    p.add_argument("--no-video", action="store_true", help="Skip MP4 video rendering")
    p.add_argument("--video-per-episode", action="store_true", help="Also render individual per-episode MP4s in addition to suite reels")
    p.add_argument("--max-video-episodes", type=int, default=2, help="Max episodes included per suite video reel")
    p.add_argument("--include-steps-json", action="store_true", help="Include full step traces in arena_summary.json")
    p.add_argument("--allow-remote-hf", action="store_true", help="Allow HuggingFace network fetch if model weights are not cached locally")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    suites = tuple(s.strip() for s in args.suites.split(",") if s.strip())
    invalid = [s for s in suites if s not in ARENA_SUITES]
    if invalid:
        print(f"ERROR: Unknown suites {invalid}; valid choices: {ARENA_SUITES}", file=sys.stderr)
        return 2

    if args.dummy:
        agent = DummyArenaAgent(name="dummy-random", seed=args.seed)
        device_label = "cpu"
        default_out = Path("runs/arena_dummy_dryrun")
    elif args.oracle_chess:
        agent = DummyArenaAgent(
            name="oracle-alphabeta-d2",
            seed=args.seed,
            policy_fn=make_visual_oracle_chess_policy(BUILTIN_CHESS_TIERS[2], seed=args.seed),
        )
        device_label = "cpu"
        default_out = Path("runs/arena_oracle_chess_dryrun")
    else:
        run_dir = Path(args.run).expanduser().resolve()
        ckpt_path = resolve_checkpoint_path(run_dir, args.checkpoint)
        agent = ArenaAgent.from_run(
            run_dir,
            checkpoint=str(ckpt_path),
            device=args.device,
            n_particles=args.particles,
            rerank_critic=not args.no_rerank_critic,
            seed=args.seed,
            model_id=args.model_id,
            local_files_only=not args.allow_remote_hf,
        )
        device_label = str(args.device)
        step = agent.meta.get("step", "unknown")
        default_out = run_dir / "arena" / f"step{step}"

    out_dir = Path(args.out).expanduser().resolve() if args.out else default_out.resolve()

    ep_counts = {
        "minesweeper": 6,
        "solitaire": 4,
        "dino": 4,
        "chess": int(args.chess_games_per_tier),
        "unseen_web": 4,
    }
    if args.episodes is not None:
        for k in ep_counts:
            ep_counts[k] = max(1, int(args.episodes))
    if args.episodes_map:
        for item in args.episodes_map.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                print(f"ERROR: Invalid --episodes-map entry {item!r} (expected suite=N)", file=sys.stderr)
                return 2
            sk, sv = item.split("=", 1)
            sk = sk.strip()
            if sk not in ep_counts:
                print(f"ERROR: Unknown suite {sk!r} in --episodes-map", file=sys.stderr)
                return 2
            ep_counts[sk] = max(1, int(sv.strip()))

    cfg = ArenaRunConfig(
        suites=suites,
        episodes_per_suite=ep_counts,
        max_steps_override=args.max_steps,
        seed=int(args.seed),
        chess_adaptive=not args.chess_all_tiers,
        chess_max_consec_illegal=int(args.chess_max_illegal),
        chess_max_plies=int(args.chess_max_plies),
        render_videos=not args.no_video,
        video_per_episode=bool(args.video_per_episode),
        max_video_episodes_per_suite=int(args.max_video_episodes),
        video_config=VideoRenderConfig(
            show_particles=int(args.particles) > 1 and not (args.dummy or args.oracle_chess),
            model_label=agent.name,
        ),
    )

    summary = run_arena(
        agent,
        out_dir,
        cfg,
        device_label=device_label,
        include_steps_in_json=bool(args.include_steps_json),
    )

    print(f"\n=== Arena Complete: {agent.name} ({summary['elapsed_sec']:.1f}s) ===")
    print(f"Summary JSON : {out_dir / 'arena_summary.json'}")
    print(f"Markdown Rpt : {out_dir / 'arena_report.md'}")
    for sname, sdata in summary["suites"].items():
        m = sdata["metrics"]
        if sname == "chess":
            print(f"  [{sname:11s}] {m['elo_label']} | board={100*m['board_click_rate']:.1f}% own={100*m['own_piece_select_rate']:.1f}% legal={100*m['legal_move_rate']:.1f}% forfeit={100*m['forfeit_rate']:.1f}%")
        else:
            print(f"  [{sname:11s}] n={sdata['num_episodes']} success={100*m.get('success_rate', 0.0):.1f}% steps={m.get('avg_steps', 0.0):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
