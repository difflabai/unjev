#!/usr/bin/env python3
"""Run a trained unjev agent (or health-check) against a standalone NVIDIA NOCA VM.

Usage examples:
  # 1. Verify VM connectivity, capabilities, and screenshot geometry (no GPU/VLM loaded):
  python scripts/run_noca_vm.py \
      --url https://127.0.0.1:8000 --ca-cert /tmp/noca-vm-state/ca.crt \
      --token-file /tmp/noca-vm-state/token --health-check

  # 2. Run the released Hugging Face POC checkpoint directly on a live NOCA VM task:
  python scripts/run_noca_vm.py \
      --url https://127.0.0.1:8000 --ca-cert /tmp/noca-vm-state/ca.crt \
      --token-file /tmp/noca-vm-state/token \
      --hf-repo difflabai/unjev-poc \
      --instruction "Type 'hello world' into the search box and click Submit" \
      --clear-before-type --save-video noca_demo.mp4 --save-json noca_demo.json

  # 3. Run a local HyperGAN run directory on a live NOCA VM task:
  python scripts/run_noca_vm.py \
      --url https://127.0.0.1:8000 --ca-cert /tmp/noca-vm-state/ca.crt \
      --token-file /tmp/noca-vm-state/token \
      --run runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6 \
      --instruction "Click the Web Browser icon on the bottom dock to open the browser" \
      --save-video noca_demo.mp4 --save-json noca_demo.json
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from unjev.vm_env.noca_client import (
    DEFAULT_NOCA_VM_URL,
    ENV_NOCA_TERMINAL_URL,
    ENV_NOCA_VM_CA_CERT,
    ENV_NOCA_VM_TOKEN,
    ENV_NOCA_VM_TOKEN_FILE,
    ENV_NOCA_VM_URL,
    NocaAPIError,
    NocaComputerClient,
    NocaTerminalClient,
)
from unjev.vm_env.noca_env import NocaTaskSpec, NocaVMEnv, load_noca_tasks


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run a trained unjev agent or health check against a standalone NVIDIA NOCA VM."
    )

    # Connection & authentication (env-backed shared contract)
    p.add_argument(
        "--url",
        type=str,
        default=os.environ.get(ENV_NOCA_VM_URL, DEFAULT_NOCA_VM_URL),
        help=f"NOCA computer_controller URL (env: {ENV_NOCA_VM_URL}, default: {DEFAULT_NOCA_VM_URL})",
    )
    p.add_argument(
        "--terminal-url",
        type=str,
        default=os.environ.get(ENV_NOCA_TERMINAL_URL) or None,
        help=f"Optional NOCA terminal_controller URL for reset/check hooks (env: {ENV_NOCA_TERMINAL_URL})",
    )
    p.add_argument(
        "--token",
        type=str,
        default=None,
        help=f"Bearer token string (overrides --token-file; env fallback: {ENV_NOCA_VM_TOKEN})",
    )
    p.add_argument(
        "--token-file",
        type=str,
        default=None,
        help=f"Path to bearer token file (overrides {ENV_NOCA_VM_TOKEN}; env fallback: {ENV_NOCA_VM_TOKEN_FILE})",
    )
    p.add_argument(
        "--ca-cert",
        type=str,
        default=os.environ.get(ENV_NOCA_VM_CA_CERT) or None,
        help=f"Path to TLS CA certificate PEM (env: {ENV_NOCA_VM_CA_CERT})",
    )
    p.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS certificate verification (for local self-signed testing only)",
    )
    p.add_argument(
        "--health-check",
        action="store_true",
        help="Verify capabilities, screenshot, and resolution then exit 0 without loading any VLM",
    )

    # Model / agent options
    p.add_argument(
        "--run",
        type=str,
        default=None,
        help="Path to local trained HyperGAN run dir (e.g. runs/unjev-md-9b-holo-fullres610-moonshot-wait-v6)",
    )
    p.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Hugging Face model repo ID to download and run (e.g. difflabai/unjev-poc)",
    )
    p.add_argument(
        "--hf-revision",
        type=str,
        default=None,
        help="Optional Git revision (branch, tag, or commit SHA) for --hf-repo",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default="best",
        help="Checkpoint selector: best, latest, step number, or explicit path (default: best)",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Inference device for ArenaAgent (default: cuda:0)",
    )
    p.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional override HuggingFace VLM model ID",
    )
    p.add_argument(
        "--allow-remote-hf",
        action="store_true",
        help="Allow HuggingFace network fetch if VLM weights are not cached locally",
    )
    p.add_argument(
        "--dummy",
        action="store_true",
        help="Use lightweight CPU DummyArenaAgent instead of loading a checkpoint (smoke testing)",
    )

    # Task & stepping options
    p.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Single natural-language task instruction to execute on the VM",
    )
    p.add_argument(
        "--task-file",
        type=str,
        default=None,
        help="Path to JSON or JSONL file of NocaTaskSpec task definitions",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Max steps per episode (default: 20 for --instruction, or task.max_steps for --task-file)",
    )
    p.add_argument(
        "--k",
        type=int,
        default=16,
        help="Number of ParticleGAN particles K (default: 16)",
    )
    p.add_argument(
        "--rerank",
        choices=("critic", "none"),
        default="critic",
        help="Particle selection mode: 'critic' (argmax D) or 'none' (default: critic)",
    )
    p.add_argument(
        "--wait-seconds",
        type=float,
        default=0.75,
        help="Sleep duration in seconds when the agent emits WAIT (default: 0.75)",
    )
    p.add_argument(
        "--post-action-delay",
        type=float,
        default=0.25,
        help=(
            "Seconds to wait after a dispatched click/type/scroll/key before capturing a settled "
            "screenshot (default: 0.25; avoids X11/GTK/WebKit repaint lag in immediate NOCA "
            "final_successor frames; set 0 for pure 1-RTT final_successor reuse)"
        ),
    )
    p.add_argument(
        "--scroll-amount",
        type=int,
        default=5,
        help="Base scroll detent count scaled by |scroll_dy| (default: 5)",
    )
    p.add_argument(
        "--clear-before-type",
        action="store_true",
        help="Send Ctrl+A + Backspace before TYPE text so real desktop inputs are replaced cleanly",
    )
    p.add_argument(
        "--media-type",
        choices=("image/png", "image/jpeg"),
        default="image/png",
        help="Screenshot image media type requested from NOCA (default: image/png)",
    )
    p.add_argument("--root-id", type=str, default=None, help="Optional NOCA capture root_id")
    p.add_argument("--display-id", type=str, default=None, help="Optional NOCA capture display_id")
    p.add_argument("--seed", type=int, default=0, help="Base deterministic seed (default: 0)")

    # Outputs
    p.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Optional MP4 output path rendered via unjev.arena.video",
    )
    p.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional JSON output path for health-check summary or episode metrics/trajectories",
    )
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _run_health_check(
    client: NocaComputerClient,
    terminal_client: NocaTerminalClient | None,
    *,
    media_type: str = "image/png",
    root_id: str | None = None,
    display_id: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    caps = client.capabilities()
    screen: dict[str, Any] | None = None
    try:
        screen = client.screen_info()
    except NocaAPIError:
        screen = None
    shot = client.screenshot(
        media_type=media_type,
        root_id=root_id,
        display_id=display_id,
    )
    terminal_health: dict[str, Any] | None = None
    if terminal_client is not None:
        terminal_health = terminal_client.health()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    native_5_3 = (shot.width == 960 and shot.height == 576)
    summary: dict[str, Any] = {
        "ok": True,
        "url": client.base_url,
        "elapsed_ms": elapsed_ms,
        "state_id": shot.state_id,
        "resolution": {"width": shot.width, "height": shot.height},
        "native_unjev_960x576": native_5_3,
        "letterbox_required": not native_5_3,
        "media_type": shot.media_type,
        "image_bytes": len(shot.image_bytes),
        "capture_backend": shot.capture_backend,
        "capabilities": caps,
        "screen_info": screen,
        "terminal_health": terminal_health,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        client = NocaComputerClient(
            args.url,
            token=args.token,
            token_file=args.token_file,
            ca_cert=args.ca_cert,
            insecure=bool(args.insecure),
        )
        terminal_client: NocaTerminalClient | None = None
        if args.terminal_url:
            terminal_client = NocaTerminalClient(
                args.terminal_url,
                token=args.token,
                token_file=args.token_file,
                ca_cert=args.ca_cert,
                insecure=bool(args.insecure),
            )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.health_check:
        try:
            summary = _run_health_check(
                client,
                terminal_client,
                media_type=args.media_type,
                root_id=args.root_id,
                display_id=args.display_id,
            )
        except NocaAPIError as exc:
            print(f"HEALTH CHECK FAILED: {exc}", file=sys.stderr)
            return 1
        finally:
            client.close()
            if terminal_client is not None:
                terminal_client.close()

        res = summary["resolution"]
        mode = "native 960x576 (zero downscale)" if summary["native_unjev_960x576"] else "letterboxed to 960x576"
        print(f"NOCA VM HEALTH CHECK: OK ({summary['elapsed_ms']:.1f} ms)")
        print(f"  URL        : {summary['url']}")
        print(f"  Resolution : {res['width']}x{res['height']} [{mode}]")
        print(f"  State ID   : {summary['state_id']} ({summary['image_bytes']} bytes, {summary['media_type']})")
        caps = summary.get("capabilities") or {}
        print(
            f"  Backends   : capture={caps.get('capture_backends')} "
            f"pointer={caps.get('input_pointer_backends')} "
            f"keyboard={caps.get('input_keyboard_backends')}"
        )
        if summary.get("terminal_health") is not None:
            print(f"  Terminal   : {summary['terminal_health'].get('status', 'ok')}")
        if args.save_json:
            out_json = Path(args.save_json).expanduser().resolve()
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"  Saved JSON : {out_json}")
        return 0

    # Normal execution mode: validate required task and agent arguments
    if args.run and args.hf_repo:
        print("ERROR: Specify either --run or --hf-repo, not both.", file=sys.stderr)
        return 2
    if not args.run and not args.hf_repo and not args.dummy:
        print(
            "ERROR: Specify --run <run_dir>, --hf-repo <repo_id>, or --dummy unless using --health-check.",
            file=sys.stderr,
        )
        return 2
    if not args.instruction and not args.task_file:
        print("ERROR: Specify --instruction <text> or --task-file <path>.", file=sys.stderr)
        return 2

    tasks: list[NocaTaskSpec] = []
    if args.task_file:
        try:
            tasks.extend(load_noca_tasks(args.task_file))
        except Exception as exc:
            print(f"ERROR: Failed to load task file {args.task_file!r}: {exc}", file=sys.stderr)
            return 2
    if args.instruction:
        tasks.append(
            NocaTaskSpec(
                instruction=args.instruction,
                task_id="noca_cli_task",
                max_steps=int(args.max_steps) if args.max_steps is not None else 20,
            )
        )

    # Lazy-import torch / ArenaAgent / Arena runner only when executing episodes
    from unjev.arena.agent import ArenaAgent, DummyArenaAgent, resolve_checkpoint_path, resolve_run_dir
    from unjev.arena.runner import run_episode
    from unjev.arena.types import VideoRenderConfig

    if args.dummy:
        agent: Any = DummyArenaAgent(name="dummy-random", seed=int(args.seed))
        device_label = "cpu"
    else:
        allow_remote = bool(args.allow_remote_hf) or bool(args.hf_repo)
        run_dir = resolve_run_dir(
            args.run,
            hf_repo=args.hf_repo,
            hf_revision=args.hf_revision,
            local_files_only=not allow_remote,
        )
        ckpt_path = resolve_checkpoint_path(run_dir, args.checkpoint)
        agent = ArenaAgent.from_run(
            run_dir,
            checkpoint=str(ckpt_path),
            device=args.device,
            n_particles=max(1, int(args.k)),
            rerank_critic=(args.rerank == "critic"),
            seed=int(args.seed),
            model_id=args.model_id,
            local_files_only=not allow_remote,
        )
        if args.hf_repo:
            agent.meta["hf_repo"] = str(args.hf_repo)
            if args.hf_revision:
                agent.meta["hf_revision"] = str(args.hf_revision)
        device_label = str(args.device)

    t_start = time.perf_counter()
    episodes = []
    try:
        for idx, task in enumerate(tasks):
            step_cap = int(args.max_steps) if args.max_steps is not None else int(task.max_steps)
            effective_task = replace(task, max_steps=step_cap) if args.max_steps is not None else task
            env = NocaVMEnv(
                client=client,
                task=effective_task,
                terminal_client=terminal_client,
                wait_seconds=float(args.wait_seconds),
                post_action_delay=float(args.post_action_delay),
                scroll_amount=int(args.scroll_amount),
                clear_before_type=bool(args.clear_before_type),
                media_type=args.media_type,
                root_id=args.root_id,
                display_id=args.display_id,
                owns_clients=False,
            )
            try:
                ep = run_episode(
                    env,
                    agent,
                    episode_id=effective_task.task_id,
                    seed=int(args.seed) + idx,
                    max_steps=step_cap,
                    record_frames=bool(args.save_video),
                )
            finally:
                env.close()
            episodes.append(ep)
            print(
                f"[{ep.episode_id}] success={ep.success} steps={ep.num_steps}/{step_cap} "
                f"reason={ep.termination_reason} rejected={ep.metrics.get('rejected_actions', 0)} "
                f"retries={ep.metrics.get('stale_retries', 0)}"
            )
    except NocaAPIError as exc:
        print(f"ERROR during NOCA VM episode: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
        if terminal_client is not None:
            terminal_client.close()

    video_saved: str | None = None
    if args.save_video and episodes:
        from unjev.arena.video import render_episode_video, render_suite_reel

        vid_path = Path(args.save_video).expanduser().resolve()
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        vid_cfg = VideoRenderConfig(
            show_particles=(int(args.k) > 1 and not args.dummy),
            model_label=str(getattr(agent, "name", "unjev")),
            subtitle=f"NOCA VM ({client.base_url})",
        )
        if len(episodes) == 1:
            rendered = render_episode_video(episodes[0], vid_path, config=vid_cfg)
            episodes[0].video_path = str(rendered)
        else:
            rendered = render_suite_reel(
                episodes,
                vid_path,
                title="UNJEV NOCA VM",
                config=vid_cfg,
            )
            for ep in episodes:
                ep.video_path = str(rendered)
        video_saved = str(rendered)
        print(f"Saved video  : {video_saved}")

    agent_meta = dict(getattr(agent, "meta", {}) or {})
    agent_meta["name"] = str(getattr(agent, "name", "unknown"))
    n_ok = sum(1 for ep in episodes if ep.success)
    report: dict[str, Any] = {
        "schema_version": "unjev-noca-vm/1",
        "vm_url": client.base_url,
        "terminal_url": terminal_client.base_url if terminal_client is not None else None,
        "device": device_label,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "agent": agent_meta,
        "num_episodes": len(episodes),
        "success_rate": round(n_ok / float(max(1, len(episodes))), 4),
        "video_path": video_saved,
        "episodes": [ep.to_dict(include_steps=True) for ep in episodes],
    }

    if args.save_json:
        out_json = Path(args.save_json).expanduser().resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON   : {out_json}")

    print(
        f"=== NOCA VM Run Complete: {n_ok}/{len(episodes)} succeeded "
        f"({report['elapsed_sec']:.1f}s) ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
