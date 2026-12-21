"""Generalization Arena runner: executes any checkpoint across all 5 suites, renders MP4s, and writes reports."""

from __future__ import annotations

import importlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from unjev.arena.chess_elo import (
    BUILTIN_CHESS_TIERS,
    ChessOpponentTier,
    VisualChessEnv,
    available_chess_tiers,
    estimate_bradley_terry_elo,
)
from unjev.arena.types import (
    ARENA_SUITES,
    ArenaAgentProtocol,
    ArenaEnv,
    ArenaEpisodeResult,
    ArenaStepRecord,
    ArenaSuiteResult,
    VideoRenderConfig,
)


@dataclass
class ArenaRunConfig:
    """Configuration controlling suites, episode budgets, Chess gauntlet, and MP4 video rendering."""

    suites: tuple[str, ...] = ARENA_SUITES
    episodes_per_suite: dict[str, int] = field(
        default_factory=lambda: {
            "minesweeper": 6,
            "solitaire": 4,
            "dino": 4,
            "chess": 4,  # games per tier
            "unseen_web": 4,
        }
    )
    max_steps_override: int | None = None
    seed: int = 0
    chess_adaptive: bool = True
    chess_include_stockfish: bool = True
    chess_max_consec_illegal: int = 6
    chess_max_plies: int = 100
    render_videos: bool = True
    video_per_episode: bool = False
    max_video_episodes_per_suite: int = 2
    video_config: VideoRenderConfig = field(default_factory=VideoRenderConfig)


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def _resolve_env_factory(suite: str, overrides: dict[str, Callable[[], ArenaEnv]] | None = None) -> Callable[[], ArenaEnv]:
    if overrides and suite in overrides:
        return overrides[suite]
    mapping = {
        "minesweeper": ("unjev.arena.envs.minesweeper_full", "MinesweeperFullEnv"),
        "solitaire": ("unjev.arena.envs.solitaire", "SolitaireEnv"),
        "dino": ("unjev.arena.envs.dino_runner", "DinoRunnerEnv"),
        "unseen_web": ("unjev.arena.envs.unseen_web", "UnseenWebEnv"),
    }
    if suite not in mapping:
        raise ValueError(f"Unknown arena suite {suite!r}; expected one of {ARENA_SUITES}")
    mod_name, cls_name = mapping[suite]
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    return lambda: cls()


def _resolve_video_module() -> Any | None:
    try:
        return importlib.import_module("unjev.arena.video")
    except Exception:
        return None


def _reset_agent(agent: ArenaAgentProtocol, seed: int) -> None:
    try:
        agent.reset_episode(seed=seed)  # type: ignore[call-arg]
    except TypeError:
        agent.reset_episode()


def run_episode(
    env: ArenaEnv,
    agent: ArenaAgentProtocol,
    *,
    episode_id: str,
    seed: int = 0,
    max_steps: int | None = None,
    record_frames: bool = True,
) -> ArenaEpisodeResult:
    """Execute one closed-loop episode of `agent` inside `env`."""
    t0 = time.perf_counter()
    _reset_agent(agent, seed=seed)
    obs = env.reset(seed=seed)
    step_limit = int(max_steps) if max_steps is not None else int(getattr(env, "max_steps", 64))

    records: list[ArenaStepRecord] = []
    latencies: list[float] = []
    type_counts: Counter[str] = Counter()
    legal_steps = 0
    hit_steps = 0
    term_reason = "max_steps"

    for step_idx in range(step_limit):
        action = agent.act(obs)
        next_obs, done, info = env.step(action)
        info_dict = dict(info or {})
        legal = bool(info_dict.get("legal", True))
        hit = bool(info_dict.get("hit", False))
        badge = str(info_dict.get("badge", ""))
        hud_stats = dict(info_dict.get("hud_stats") or next_obs.meta.get("hud_stats") or {})

        if legal:
            legal_steps += 1
        if hit:
            hit_steps += 1
        type_counts[action.type] += 1
        if action.latency_ms > 0.0:
            latencies.append(float(action.latency_ms))

        records.append(
            ArenaStepRecord(
                step_idx=step_idx,
                frame_rgb=obs.image_rgb if record_frames else np.empty((0, 0, 3), dtype=np.uint8),
                action=action,
                instruction=obs.instruction,
                legal=legal,
                hit=hit,
                badge=badge,
                hud_stats=hud_stats,
                done=bool(done),
                info=info_dict,
                after_frame_rgb=next_obs.image_rgb if (record_frames and done) else None,
            )
        )
        obs = next_obs
        if done:
            term_reason = str(info_dict.get("termination_reason") or "terminated")
            break

    metrics = dict(env.episode_metrics())
    n_steps = len(records)
    metrics.setdefault("steps", n_steps)
    metrics.setdefault("legal_step_rate", round(legal_steps / float(max(1, n_steps)), 4))
    metrics.setdefault("hit_step_rate", round(hit_steps / float(max(1, n_steps)), 4))
    metrics["action_type_counts"] = dict(sorted(type_counts.items()))
    if latencies:
        metrics["mean_latency_ms"] = round(_mean(latencies), 2)
    if metrics.get("termination_reason"):
        term_reason = str(metrics["termination_reason"])

    success = bool(
        metrics.get(
            "won",
            metrics.get(
                "goal_complete",
                metrics.get("strict_complete", metrics.get("success", False)),
            ),
        )
    )
    return ArenaEpisodeResult(
        suite=str(getattr(env, "suite_name", "unknown")),
        episode_id=episode_id,
        seed=int(seed),
        success=success,
        num_steps=n_steps,
        duration_sec=time.perf_counter() - t0,
        metrics=metrics,
        termination_reason=term_reason,
        steps=records,
        final_frame_rgb=obs.image_rgb if record_frames else None,
    )


def _aggregate_generic_suite(suite: str, episodes: list[ArenaEpisodeResult]) -> dict[str, Any]:
    if not episodes:
        return {}
    out: dict[str, Any] = {
        "num_episodes": len(episodes),
        "success_rate": round(_mean([1.0 if ep.success else 0.0 for ep in episodes]), 4),
        "avg_steps": round(_mean([float(ep.num_steps) for ep in episodes]), 2),
        "avg_legal_step_rate": round(
            _mean([float(ep.metrics.get("legal_step_rate", 0.0)) for ep in episodes]), 4
        ),
        "avg_hit_step_rate": round(
            _mean([float(ep.metrics.get("hit_step_rate", 0.0)) for ep in episodes]), 4
        ),
    }

    # Action distribution across all steps in suite
    tot_types: Counter[str] = Counter()
    latencies: list[float] = []
    for ep in episodes:
        for k, v in (ep.metrics.get("action_type_counts") or {}).items():
            tot_types[str(k)] += int(v)
        if "mean_latency_ms" in ep.metrics:
            latencies.append(float(ep.metrics["mean_latency_ms"]))
    tot_actions = sum(tot_types.values())
    if tot_actions > 0:
        out["action_distribution"] = {
            k: round(v / float(tot_actions), 4) for k, v in sorted(tot_types.items())
        }
    if latencies:
        out["mean_latency_ms"] = round(_mean(latencies), 2)

    # Automatically aggregate all scalar numeric/bool suite metrics consistently
    skip_keys = {
        "steps",
        "legal_step_rate",
        "hit_step_rate",
        "mean_latency_ms",
        "action_type_counts",
        "termination_reason",
        "final_fen",
        "tier",
        "game_result",
        "milestones",
    }
    numeric_keys: set[str] = set()
    for ep in episodes:
        for k, v in ep.metrics.items():
            if k in skip_keys:
                continue
            if isinstance(v, (bool, int, float)):
                numeric_keys.add(k)
    for k in sorted(numeric_keys):
        vals = [float(ep.metrics[k]) for ep in episodes if k in ep.metrics and isinstance(ep.metrics[k], (bool, int, float))]
        if vals:
            out[f"avg_{k}"] = round(_mean(vals), 4)

    # Aggregate milestone dicts (e.g. unseen_web: search/item/cart/checkout/order/done)
    milestone_keys: set[str] = set()
    for ep in episodes:
        ms = ep.metrics.get("milestones")
        if isinstance(ms, dict):
            milestone_keys.update(str(k) for k in ms.keys())
    if milestone_keys:
        out["milestones"] = {
            mk: round(
                _mean(
                    [
                        1.0 if bool((ep.metrics.get("milestones") or {}).get(mk, False)) else 0.0
                        for ep in episodes
                    ]
                ),
                4,
            )
            for mk in sorted(milestone_keys)
        }

    # Suite-specific friendly aliases
    if suite == "minesweeper":
        out["win_rate"] = round(
            _mean([1.0 if ep.metrics.get("won", ep.success) else 0.0 for ep in episodes]), 4
        )
        out["mine_hit_rate"] = round(
            _mean([1.0 if ep.metrics.get("mine_hit", False) else 0.0 for ep in episodes]), 4
        )
    elif suite == "dino":
        obs_cleared = [float(ep.metrics.get("obstacles_cleared", 0.0)) for ep in episodes]
        out["max_obstacles_cleared"] = int(max(obs_cleared)) if obs_cleared else 0
    elif suite == "unseen_web":
        out["goal_complete_rate"] = round(
            _mean([1.0 if ep.metrics.get("goal_complete", ep.success) else 0.0 for ep in episodes]), 4
        )
        out["strict_complete_rate"] = round(
            _mean([1.0 if ep.metrics.get("strict_complete", False) else 0.0 for ep in episodes]), 4
        )

    return out


def _select_video_episodes(episodes: list[ArenaEpisodeResult], max_count: int) -> list[ArenaEpisodeResult]:
    if len(episodes) <= max_count:
        return list(episodes)
    # Pick highest-progress/winning episode + lowest/representative failure episode for balanced reel
    def _rank_key(ep: ArenaEpisodeResult) -> tuple[int, float, int]:
        m = ep.metrics
        prog = float(
            m.get(
                "cells_cleared_pct",
                m.get(
                    "obstacles_cleared",
                    m.get(
                        "plies_survived",
                        m.get("cards_moved", m.get("milestones_completed", m.get("milestones_reached", ep.num_steps))),
                    ),
                ),
            )
        )
        return (1 if ep.success else 0, prog, ep.num_steps)

    ordered = sorted(episodes, key=_rank_key, reverse=True)
    selected = [ordered[0]]
    if max_count >= 2 and len(ordered) >= 2:
        selected.append(ordered[-1])
    for ep in ordered[1:-1]:
        if len(selected) >= max_count:
            break
        selected.append(ep)
    return selected


def _maybe_render_suite_videos(
    suite_res: ArenaSuiteResult,
    videos_dir: Path,
    cfg: ArenaRunConfig,
    summary_lines: Sequence[str],
) -> None:
    if not cfg.render_videos or not suite_res.episodes:
        return
    vid_mod = _resolve_video_module()
    if vid_mod is None:
        suite_res.notes.append("video renderer module (unjev.arena.video) not found; skipped MP4 rendering")
        return
    videos_dir.mkdir(parents=True, exist_ok=True)
    selected = _select_video_episodes(suite_res.episodes, max(1, int(cfg.max_video_episodes_per_suite)))

    if cfg.video_per_episode and hasattr(vid_mod, "render_episode_video"):
        for ep in selected:
            ep_path = videos_dir / f"{ep.episode_id}.mp4"
            rendered = Path(vid_mod.render_episode_video(ep, ep_path, config=cfg.video_config))
            ep.video_path = str(rendered)
            suite_res.video_paths.append(str(rendered))

    reel_path = videos_dir / f"{suite_res.suite}.mp4"
    if hasattr(vid_mod, "render_suite_reel"):
        rendered = Path(
            vid_mod.render_suite_reel(
                selected,
                reel_path,
                title=f"UNJEV ARENA — {suite_res.suite.upper()}",
                summary_lines=list(summary_lines),
                config=cfg.video_config,
            )
        )
        suite_res.video_paths.append(str(rendered))
        for ep in selected:
            if ep.video_path is None:
                ep.video_path = str(rendered)
    elif hasattr(vid_mod, "render_episode_video"):
        rendered = Path(vid_mod.render_episode_video(selected[0], reel_path, config=cfg.video_config))
        selected[0].video_path = str(rendered)
        suite_res.video_paths.append(str(rendered))


def run_chess_suite(
    agent: ArenaAgentProtocol,
    cfg: ArenaRunConfig,
    *,
    tiers: Sequence[ChessOpponentTier] | None = None,
) -> ArenaSuiteResult:
    """Run the Visual Chess Elo gauntlet across calibrated opponent tiers."""
    tier_list = list(
        tiers if tiers is not None else available_chess_tiers(include_stockfish=cfg.chess_include_stockfish)
    )
    games_per_tier = max(1, int(cfg.episodes_per_suite.get("chess", 4)))
    all_episodes: list[ArenaEpisodeResult] = []
    per_tier_summary: list[dict[str, Any]] = []
    notes: list[str] = []

    for tier_idx, tier in enumerate(tier_list):
        tier_games = games_per_tier
        # Adaptive early-stop: if the agent forfeited 100% of games with <5% legal moves on Random (~400),
        # run 1 diagnostic probe against GreedyCapture (~750) and skip deeper tiers cleanly.
        if cfg.chess_adaptive and tier_idx >= 1 and per_tier_summary:
            t0 = per_tier_summary[0]
            if t0["score"] == 0.0 and t0["forfeit_rate"] >= 0.99 and t0["legal_move_rate"] < 0.05:
                if tier_idx == 1:
                    tier_games = 1
                    notes.append(
                        "Adaptive Elo ladder: 0/N score & <5% legal moves vs Random (~400); running 1 probe vs GreedyCapture and skipping deeper tiers."
                    )
                else:
                    continue

        t_eps: list[ArenaEpisodeResult] = []
        for g in range(tier_games):
            env = VisualChessEnv(
                tier=tier,
                max_steps=cfg.max_steps_override or 160,
                max_plies=cfg.chess_max_plies,
                max_consec_illegal=cfg.chess_max_consec_illegal,
            )
            try:
                ep = run_episode(
                    env,
                    agent,
                    episode_id=f"chess_{tier.tier_id}_g{g}",
                    seed=cfg.seed + tier_idx * 100 + g,
                    max_steps=cfg.max_steps_override,
                    record_frames=cfg.render_videos,
                )
            finally:
                env.close()
            t_eps.append(ep)
            all_episodes.append(ep)

        w = sum(1 for e in t_eps if e.metrics.get("won"))
        d = sum(1 for e in t_eps if e.metrics.get("draw"))
        l = sum(1 for e in t_eps if e.metrics.get("loss"))
        per_tier_summary.append(
            {
                "tier": tier.tier_id,
                "display_name": tier.display_name,
                "elo": tier.elo,
                "games": len(t_eps),
                "wins": w,
                "draws": d,
                "losses": l,
                "score": round(w + 0.5 * d, 2),
                "avg_plies_survived": round(_mean([float(e.metrics.get("plies_survived", 0)) for e in t_eps]), 2),
                "legal_move_rate": round(_mean([float(e.metrics.get("legal_move_rate", 0.0)) for e in t_eps]), 4),
                "forfeit_rate": round(_mean([1.0 if e.metrics.get("forfeit") else 0.0 for e in t_eps]), 4),
            }
        )

    board_click_rate = round(_mean([float(e.metrics.get("board_click_rate", 0.0)) for e in all_episodes]), 4)
    own_sel_rate = round(_mean([float(e.metrics.get("own_piece_select_rate", 0.0)) for e in all_episodes]), 4)
    legal_move_rate = round(_mean([float(e.metrics.get("legal_move_rate", 0.0)) for e in all_episodes]), 4)
    avg_plies = round(_mean([float(e.metrics.get("plies_survived", 0.0)) for e in all_episodes]), 2)
    avg_white_moves = round(_mean([float(e.metrics.get("white_moves_played", 0.0)) for e in all_episodes]), 2)
    forfeit_rate = round(_mean([1.0 if e.metrics.get("forfeit") else 0.0 for e in all_episodes]), 4)

    elo_est = estimate_bradley_terry_elo(per_tier_summary, legal_move_rate=legal_move_rate)

    tot_types: Counter[str] = Counter()
    latencies: list[float] = []
    for e in all_episodes:
        for k, v in (e.metrics.get("action_type_counts") or {}).items():
            tot_types[str(k)] += int(v)
        if "mean_latency_ms" in e.metrics:
            latencies.append(float(e.metrics["mean_latency_ms"]))
    tot_actions = sum(tot_types.values())
    action_dist = (
        {k: round(v / float(tot_actions), 4) for k, v in sorted(tot_types.items())}
        if tot_actions > 0
        else {}
    )

    metrics: dict[str, Any] = {
        "elo_estimate": elo_est,
        "elo_label": elo_est["label"],
        "board_click_rate": board_click_rate,
        "own_piece_select_rate": own_sel_rate,
        "legal_move_rate": legal_move_rate,
        "avg_plies_survived": avg_plies,
        "avg_white_moves": avg_white_moves,
        "forfeit_rate": forfeit_rate,
        "action_distribution": action_dist,
        "per_tier": per_tier_summary,
    }
    if latencies:
        metrics["mean_latency_ms"] = round(_mean(latencies), 2)
    return ArenaSuiteResult(
        suite="chess",
        num_episodes=len(all_episodes),
        metrics=metrics,
        episodes=all_episodes,
        notes=notes,
    )


def _suite_summary_lines(sr: ArenaSuiteResult) -> list[str]:
    m = sr.metrics
    if sr.suite == "chess":
        return [
            f"Chess Elo: {m.get('elo_label', 'unrated')}",
            f"Board click: {100.0 * m.get('board_click_rate', 0.0):.1f}% | Own piece: {100.0 * m.get('own_piece_select_rate', 0.0):.1f}% | Legal move: {100.0 * m.get('legal_move_rate', 0.0):.1f}%",
            f"Avg plies: {m.get('avg_plies_survived', 0.0):.1f} | Forfeit: {100.0 * m.get('forfeit_rate', 0.0):.1f}%",
        ]
    if sr.suite == "minesweeper":
        return [
            f"Win rate: {100.0 * m.get('win_rate', 0.0):.1f}% | Cleared: {m.get('avg_cells_cleared_pct', 0.0):.1f}%",
            f"Mine hit: {100.0 * m.get('mine_hit_rate', 0.0):.1f}% | Avg steps: {m.get('avg_steps', 0.0):.1f}",
        ]
    if sr.suite == "solitaire":
        return [
            f"Legal click: {100.0 * m.get('avg_legal_click_rate', 0.0):.1f}% | Valid move: {100.0 * m.get('avg_valid_move_rate', 0.0):.1f}%",
            f"Cards moved: {m.get('avg_cards_moved', 0.0):.1f} | Foundation: {m.get('avg_foundation_cards', 0.0):.1f} | Loop: {100.0 * m.get('avg_stuck_loop_rate', 0.0):.1f}%",
        ]
    if sr.suite == "dino":
        return [
            f"Obstacles cleared: avg {m.get('avg_obstacles_cleared', 0.0):.1f} (max {m.get('max_obstacles_cleared', 0)})",
            f"Jump key rate: {100.0 * m.get('avg_jump_key_rate', 0.0):.1f}% | Alive steps: {m.get('avg_alive_steps', 0.0):.1f}",
        ]
    if sr.suite == "unseen_web":
        return [
            f"Goal complete: {100.0 * m.get('goal_complete_rate', 0.0):.1f}% | Strict (w/ DONE): {100.0 * m.get('strict_complete_rate', 0.0):.1f}%",
            f"Avg steps: {m.get('avg_steps', 0.0):.1f}",
        ]
    return [f"Success: {100.0 * m.get('success_rate', 0.0):.1f}% | Avg steps: {m.get('avg_steps', 0.0):.1f}"]


def format_arena_markdown_report(summary: dict[str, Any]) -> str:
    """Render a clean human-readable Markdown Arena report with failure-mode diagnostics."""
    lines: list[str] = []
    agent_info = summary.get("agent", {})
    lines.append(f"# unjev Generalization Arena Report — `{agent_info.get('name', 'unknown')}`")
    lines.append("")
    lines.append(f"- **Checkpoint:** `{agent_info.get('checkpoint', 'n/a')}` (step `{agent_info.get('step', 'n/a')}`)")
    if agent_info.get("arch_label"):
        lines.append(f"- **Architecture:** `{agent_info['arch_label']}` | VLM: `{agent_info.get('resolved_model_id', 'n/a')}`")
    lines.append(f"- **Device:** `{summary.get('device', 'cpu')}` | **Elapsed:** `{summary.get('elapsed_sec', 0.0):.1f}s`")
    lines.append("")

    lines.append("## Executive Summary")
    lines.append("")
    lines.append("| Suite | Episodes | Headline Result | Key Diagnostics | Video |")
    lines.append("|---|---:|---|---|---|")

    suites_data: dict[str, Any] = summary.get("suites", {})
    for suite_name, sdata in suites_data.items():
        m = sdata.get("metrics", {})
        n_ep = sdata.get("num_episodes", 0)
        vpaths = sdata.get("video_paths") or []
        vid_cell = f"`{Path(vpaths[-1]).name}`" if vpaths else "—"
        if suite_name == "minesweeper":
            head = f"Win `{100*m.get('win_rate',0):.1f}%`"
            diag = f"Cleared `{m.get('avg_cells_cleared_pct',0):.1f}%`, mine hit `{100*m.get('mine_hit_rate',0):.1f}%`, steps `{m.get('avg_steps',0):.1f}`"
        elif suite_name == "solitaire":
            head = f"Valid moves `{100*m.get('avg_valid_move_rate',0):.1f}%`"
            diag = f"Legal click `{100*m.get('avg_legal_click_rate',0):.1f}%`, moved `{m.get('avg_cards_moved',0):.1f}`, found. `{m.get('avg_foundation_cards',0):.1f}`, loops `{100*m.get('avg_stuck_loop_rate',0):.1f}%`"
        elif suite_name == "dino":
            head = f"Cleared `{m.get('avg_obstacles_cleared',0):.1f}` (max `{m.get('max_obstacles_cleared',0)}`)"
            diag = f"Jump key `{100*m.get('avg_jump_key_rate',0):.1f}%`, alive `{m.get('avg_alive_steps',0):.1f}` steps, score `{m.get('avg_score',0):.1f}`"
        elif suite_name == "chess":
            head = f"**{m.get('elo_label', 'unrated')}**"
            diag = f"Board `{100*m.get('board_click_rate',0):.1f}%`, own piece `{100*m.get('own_piece_select_rate',0):.1f}%`, legal move `{100*m.get('legal_move_rate',0):.1f}%`, plies `{m.get('avg_plies_survived',0):.1f}`, forfeit `{100*m.get('forfeit_rate',0):.1f}%`"
        elif suite_name == "unseen_web":
            head = f"Goal `{100*m.get('goal_complete_rate',0):.1f}%` / Strict `{100*m.get('strict_complete_rate',0):.1f}%`"
            ms = m.get("milestones") or {}
            funnel_order = [k for k in ("search", "item", "cart", "checkout", "order", "done") if k in ms]
            funnel_order.extend(k for k in sorted(ms.keys()) if k not in funnel_order)
            ms_str = ", ".join(f"{k}:{100*ms[k]:.0f}%" for k in funnel_order) if ms else f"steps `{m.get('avg_steps',0):.1f}`"
            diag = ms_str
        else:
            head = f"Success `{100*m.get('success_rate',0):.1f}%`"
            diag = f"Steps `{m.get('avg_steps',0):.1f}`"
        lines.append(f"| `{suite_name}` | {n_ep} | {head} | {diag} | {vid_cell} |")

    # Chess Elo Breakdown
    if "chess" in suites_data:
        cm = suites_data["chess"].get("metrics", {})
        per_tier = cm.get("per_tier") or []
        if per_tier:
            lines.append("")
            lines.append("## Visual Chess Elo Breakdown")
            lines.append("")
            lines.append(f"- **MLE Bradley-Terry Rating:** **{cm.get('elo_label', 'unrated')}**")
            lines.append(
                f"- **Zero-Shot Grounding Funnel:** Board click `{100*cm.get('board_click_rate',0):.1f}%` -> "
                f"Own White piece `{100*cm.get('own_piece_select_rate',0):.1f}%` -> "
                f"Legal 2-click move `{100*cm.get('legal_move_rate',0):.1f}%` | "
                f"Avg plies survived: `{cm.get('avg_plies_survived',0):.1f}` | Forfeit rate: `{100*cm.get('forfeit_rate',0):.1f}%`"
            )
            lines.append("")
            lines.append("| Opponent Tier | Ref Elo | W-D-L | Score | Avg Plies | Legal Move % | Forfeit % |")
            lines.append("|---|---:|---|---:|---:|---:|---:|")
            for row in per_tier:
                wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
                lines.append(
                    f"| `{row['tier']}` ({row['display_name']}) | {int(row['elo'])} | {wdl} | "
                    f"{row['score']:.1f}/{row['games']} | {row['avg_plies_survived']:.1f} | "
                    f"{100*row['legal_move_rate']:.1f}% | {100*row['forfeit_rate']:.1f}% |"
                )

    lines.append("")
    lines.append("## Per-Suite Failure Modes & Notes")
    lines.append("")
    for suite_name, sdata in suites_data.items():
        notes = sdata.get("notes") or []
        m = sdata.get("metrics", {})
        act_dist = m.get("action_distribution")
        dist_str = (
            ", ".join(f"{k}={100*v:.0f}%" for k, v in act_dist.items())
            if isinstance(act_dist, dict) and act_dist
            else "n/a"
        )
        lines.append(f"- **`{suite_name}`:** action mix `[{dist_str}]`" + (f" — {' '.join(notes)}" if notes else ""))

    lines.append("")
    return "\n".join(lines)


def run_arena(
    agent: ArenaAgentProtocol,
    out_dir: str | Path,
    cfg: ArenaRunConfig | None = None,
    *,
    device_label: str = "cpu",
    env_factory_overrides: dict[str, Callable[[], ArenaEnv]] | None = None,
    chess_tiers: Sequence[ChessOpponentTier] | None = None,
    include_steps_in_json: bool = False,
) -> dict[str, Any]:
    """Run all configured Arena suites, render MP4 videos, and save `arena_summary.json` + `arena_report.md`."""
    t_start = time.perf_counter()
    cfg = cfg or ArenaRunConfig()
    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    videos_dir = out_path / "videos"

    if not cfg.video_config.model_label:
        cfg.video_config.model_label = str(getattr(agent, "name", "unjev"))

    suite_results: dict[str, ArenaSuiteResult] = {}

    for suite in cfg.suites:
        if suite == "chess":
            sr = run_chess_suite(agent, cfg, tiers=chess_tiers)
        else:
            n_eps = max(1, int(cfg.episodes_per_suite.get(suite, 4)))
            factory = _resolve_env_factory(suite, overrides=env_factory_overrides)
            env = factory()
            episodes: list[ArenaEpisodeResult] = []
            try:
                for i in range(n_eps):
                    ep = run_episode(
                        env,
                        agent,
                        episode_id=f"{suite}_seed{cfg.seed + i}",
                        seed=cfg.seed + i,
                        max_steps=cfg.max_steps_override,
                        record_frames=cfg.render_videos,
                    )
                    episodes.append(ep)
            finally:
                env.close()
            sr = ArenaSuiteResult(
                suite=suite,
                num_episodes=len(episodes),
                metrics=_aggregate_generic_suite(suite, episodes),
                episodes=episodes,
            )

        _maybe_render_suite_videos(sr, videos_dir, cfg, _suite_summary_lines(sr))
        suite_results[suite] = sr

    agent_meta = dict(getattr(agent, "meta", {}) or {})
    agent_meta["name"] = str(getattr(agent, "name", "unknown"))

    summary: dict[str, Any] = {
        "schema_version": "unjev-arena/1",
        "device": device_label,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "agent": agent_meta,
        "suites": {
            k: sr.to_dict(include_steps=include_steps_in_json) for k, sr in suite_results.items()
        },
    }

    summary_path = out_path / "arena_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report_md = format_arena_markdown_report(summary)
    report_path = out_path / "arena_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    return summary
