"""Closed-loop interactive rollout evaluator and visual filmstrip renderer for MineOS holdout episodes."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from unjev.env.renderer import make_contact_sheet, render_action_overlay, render_state
from unjev.env.schema import Action, DEFAULT_IMAGE_SIZE, EpisodeSpec, sanitize_text
from unjev.env.simulator import get_valid_actions, is_goal_satisfied, is_terminal_failure, step_state
from unjev.eval.offline import PolicyFn, _unpack_policy_output


def _classify_failure(
    ep: EpisodeSpec,
    events: list[str],
    goal_reached_ever: bool,
    final_goal_satisfied: bool,
    done_called: bool,
    typed_wrong_text: bool,
    wrong_widget_clicks: int,
) -> str:
    if final_goal_satisfied and done_called:
        return "success"
    if "mine_hit" in events:
        return "mine_hit"
    if done_called and not final_goal_satisfied:
        return "premature_done"
    if goal_reached_ever and not done_called:
        return "timeout_no_done"
    if "unfocused_type" in events:
        return "unfocused_type"
    if typed_wrong_text:
        return "wrong_text"
    if wrong_widget_clicks > 0:
        return "wrong_widget"
    if "missed_bbox" in events:
        return "missed_bbox"
    return "timeout_incomplete"


def _aggregate_rollouts(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"episodes": 0}

    strict = [r["strict_success"] for r in results]
    reached = [r["goal_reached"] for r in results]
    effs = [r["step_efficiency"] for r in results if r["strict_success"]]
    failures = Counter(r["outcome"] for r in results if not r["strict_success"])

    ms = [r for r in results if r["task_family"] == "minesweeper_clear"]
    ct = [r for r in results if r["task_family"] in ("direct_type", "click_then_type", "dialog_workflow")]

    out: dict[str, Any] = {
        "episodes": n,
        "strict_completion_rate": round(float(np.mean(strict)), 5),
        "goal_reach_rate": round(float(np.mean(reached)), 5),
        "mean_steps": round(float(np.mean([r["steps_taken"] for r in results])), 3),
        "mean_step_efficiency": round(float(np.mean(effs)), 4) if effs else None,
        "failure_taxonomy": dict(sorted(failures.items())),
    }
    if ms:
        out["minesweeper_win_rate"] = round(float(np.mean([r["strict_success"] for r in ms])), 5)
        out["minesweeper_mine_hit_rate"] = round(float(np.mean([r["outcome"] == "mine_hit" for r in ms])), 5)
    if ct:
        out["click_type_completion_rate"] = round(float(np.mean([r["strict_success"] for r in ct])), 5)
    return {k: v for k, v in out.items() if v is not None}


def evaluate_closed_loop(
    episodes: Sequence[EpisodeSpec],
    policy: PolicyFn,
    image_size: int = DEFAULT_IMAGE_SIZE,
    n_particles: int = 1,
    critic_rerank: bool = False,
    extra_step_slack: int = 2,
    save_filmstrips_dir: str | Path | None = None,
    max_filmstrips: int = 12,
) -> dict[str, Any]:
    """Run live interactive closed-loop rollouts on holdout episodes (re-rendering every step)."""
    film_dir = Path(film_dir_raw) if (film_dir_raw := save_filmstrips_dir) is not None else None
    if film_dir is not None:
        film_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    saved_filmstrips: list[str] = []
    saved_success = 0
    saved_failure = 0
    half_cap = max(1, max_filmstrips // 2)

    for ep in episodes:
        state = copy.deepcopy(ep.initial_state)
        max_steps = ep.optimal_steps + extra_step_slack
        events: list[str] = []
        goal_reached_ever = is_goal_satisfied(state, ep.goal)
        typed_wrong_text = False
        wrong_widget_clicks = 0
        steps_taken = 0
        frames: list[Image.Image] = []
        want_frames = film_dir is not None and len(saved_filmstrips) < max_filmstrips

        for t in range(max_steps):
            img = render_state(state, size=image_size, supersample=2)
            valids = get_valid_actions(state, ep.goal)
            out = policy(img, ep.instruction, n_particles=n_particles)
            particles, scores = _unpack_policy_output(out)
            assert particles, f"Policy returned empty actions on {ep.episode_id} step {t}"

            if critic_rerank and scores is not None:
                best_idx = max(range(len(scores)), key=lambda i: scores[i])
                action = particles[best_idx]
            else:
                action = particles[0]

            if want_frames:
                frames.append(
                    render_action_overlay(
                        img,
                        instruction=ep.instruction,
                        pred_action=action,
                        valid_actions=valids,
                        extra_particles=particles if len(particles) > 1 else None,
                        title=f"{ep.episode_id} [{ep.holdout_bucket}] step {t}: {ep.instruction}",
                    )
                )

            # Step simulator first so background misses vs actual wrong-widget clicks are cleanly distinguished
            if action.type == "type" and ep.goal.target_text:
                if sanitize_text(action.text) != sanitize_text(ep.goal.target_text):
                    typed_wrong_text = True

            state, info = step_state(state, ep.goal, action)
            if action.type == "click" and valids and info.event != "missed_bbox" and info.hit_widget_id:
                if not any(v.matches(action) for v in valids):
                    wrong_widget_clicks += 1

            events.append(info.event)
            steps_taken += 1
            if info.goal_satisfied:
                goal_reached_ever = True
            if info.terminated or is_terminal_failure(state):
                break

        final_sat = is_goal_satisfied(state, ep.goal)
        strict_success = bool(final_sat and state.done_called)
        outcome = _classify_failure(
            ep=ep,
            events=events,
            goal_reached_ever=goal_reached_ever,
            final_goal_satisfied=final_sat,
            done_called=state.done_called,
            typed_wrong_text=typed_wrong_text,
            wrong_widget_clicks=wrong_widget_clicks,
        )

        # Save balanced mix of success & failure rollout filmstrips
        if want_frames and film_dir is not None and frames:
            should_save = (strict_success and saved_success < half_cap) or ((not strict_success) and saved_failure < half_cap)
            if should_save:
                # Append final post-step screen so viewer sees final Victory/Boom state
                final_img = render_state(state, size=image_size, supersample=2)
                frames.append(
                    render_action_overlay(
                        final_img,
                        instruction=f"FINAL ({outcome.upper()})",
                        pred_action=Action(type="done"),
                        title=f"{ep.episode_id} FINAL: {outcome.upper()} ({steps_taken}/{ep.optimal_steps} steps)",
                    )
                )
                strip = make_contact_sheet(frames, cols=len(frames))
                fname = f"{ep.episode_id}_{ep.holdout_bucket}_{outcome}.png"
                strip.save(film_dir / fname, format="PNG")
                saved_filmstrips.append(str(film_dir / fname))
                if strict_success:
                    saved_success += 1
                else:
                    saved_failure += 1

        results.append(
            {
                "episode_id": ep.episode_id,
                "holdout_bucket": ep.holdout_bucket,
                "task_family": ep.task_family,
                "optimal_steps": ep.optimal_steps,
                "steps_taken": steps_taken,
                "step_efficiency": steps_taken / float(max(1, ep.optimal_steps)),
                "strict_success": strict_success,
                "goal_reached": goal_reached_ever,
                "outcome": outcome,
                "events": events,
            }
        )

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_bucket[r["holdout_bucket"]].append(r)
        by_family[r["task_family"]].append(r)

    return {
        "eval_config": {
            "num_episodes": len(episodes),
            "n_particles": n_particles,
            "critic_rerank": critic_rerank,
            "extra_step_slack": extra_step_slack,
        },
        "overall": _aggregate_rollouts(results),
        "by_bucket": {k: _aggregate_rollouts(v) for k, v in sorted(by_bucket.items())},
        "by_family": {k: _aggregate_rollouts(v) for k, v in sorted(by_family.items())},
        "filmstrips": saved_filmstrips,
    }
