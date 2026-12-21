"""Live closed-loop Playwright Chromium rollout evaluator for unjev/sm browser_holdout."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from unjev.env.renderer import make_contact_sheet
from unjev.sm_env.browser_env import PlaywrightBrowserEnv, SpanComputer
from unjev.sm_env.overlay import render_sm_action_overlay
from unjev.sm_env.schema import SM_HEIGHT, SM_WIDTH, SmAction, SmEpisodeSpec
from unjev.sm_eval.offline import SmPolicyFn, _unpack_sm_policy_out


def _classify_browser_failure(
    events: list[str],
    goal_ever: bool,
    final_sat: bool,
    done_called: bool,
    wrong_widget_clicks: int,
    typed_wrong_text: bool,
) -> str:
    if final_sat and done_called:
        return "success"
    if "mine_hit" in events:
        return "mine_hit"
    if done_called and not final_sat:
        return "premature_done"
    if goal_ever and not done_called:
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


def _agg_browser_rollouts(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"episodes": 0}
    strict = [r["strict_success"] for r in results]
    reached = [r["goal_reached"] for r in results]
    effs = [r["step_efficiency"] for r in results if r["strict_success"]]
    failures = Counter(r["outcome"] for r in results if not r["strict_success"])
    ms = [r for r in results if r["task_family"] == "web_minesweeper"]

    out: dict[str, Any] = {
        "episodes": n,
        "strict_completion_rate": round(float(np.mean(strict)), 5),
        "goal_reach_rate": round(float(np.mean(reached)), 5),
        "mean_steps": round(float(np.mean([r["steps_taken"] for r in results])), 3),
        "mean_step_efficiency": round(float(np.mean(effs)), 4) if effs else None,
        "failure_taxonomy": dict(sorted(failures.items())),
    }
    if ms:
        out["web_minesweeper_win_rate"] = round(float(np.mean([r["strict_success"] for r in ms])), 5)
        out["web_minesweeper_mine_hit_rate"] = round(float(np.mean([r["outcome"] == "mine_hit" for r in ms])), 5)
    return {k: v for k, v in out.items() if v is not None}


def evaluate_sm_closed_loop(
    episodes: Sequence[SmEpisodeSpec],
    policy: SmPolicyFn,
    n_particles: int = 1,
    critic_rerank: bool = False,
    extra_step_slack: int = 3,
    save_filmstrips_dir: str | Path | None = None,
    max_filmstrips: int = 12,
    span_computer: SpanComputer | None = None,
) -> dict[str, Any]:
    """Run live interactive closed-loop rollouts in real headless Chromium across holdout episodes."""
    film_dir = Path(save_filmstrips_dir) if save_filmstrips_dir is not None else None
    if film_dir is not None:
        film_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    saved_filmstrips: list[str] = []
    saved_ok = 0
    saved_fail = 0
    half_cap = max(1, max_filmstrips // 2)

    with PlaywrightBrowserEnv(width=SM_WIDTH, height=SM_HEIGHT) as env:
        for ep in episodes:
            img, dom_st = env.reset(ep)
            max_steps = ep.optimal_steps + extra_step_slack
            events: list[str] = []
            goal_ever = bool(dom_st.get("goal_met", False))
            done_called = False
            wrong_widget_clicks = 0
            typed_wrong_text = False
            steps_taken = 0
            frames: list[Image.Image] = []
            want_frames = film_dir is not None and len(saved_filmstrips) < max_filmstrips
            target_text = str(ep.app_config.get("target_text") or "").strip().lower()

            for t in range(max_steps):
                valids = env.get_valid_actions(ep, span_computer=span_computer)
                particles, scores = _unpack_sm_policy_out(policy(img, ep.instruction, n_particles=n_particles))
                assert particles, f"Policy returned empty actions on {ep.episode_id} step {t}"
                if critic_rerank and scores is not None:
                    action = particles[max(range(len(scores)), key=lambda i: scores[i])]
                else:
                    action = particles[0]

                if want_frames:
                    frames.append(
                        render_sm_action_overlay(
                            img,
                            instruction=ep.instruction,
                            pred_action=action,
                            valid_actions=valids,
                            extra_particles=particles if len(particles) > 1 else None,
                            output_size=(480, 288),
                            title=f"{ep.episode_id} [{ep.holdout_bucket}] t={t}: {ep.instruction}",
                        )
                    )

                if action.type == "type" and target_text:
                    if action.text.strip().lower() != target_text:
                        typed_wrong_text = True
                if action.type == "done":
                    done_called = True

                img, dom_st, info = env.step(action)
                ev = str(info["event"])
                events.append(ev)
                if action.type == "click" and valids and ev != "missed_bbox" and ev.startswith("click:"):
                    if not any(v.matches(action) for v in valids):
                        wrong_widget_clicks += 1

                steps_taken += 1
                if info["goal_satisfied"]:
                    goal_ever = True
                if info["terminated"]:
                    break

            final_sat = bool(dom_st.get("goal_met", False))
            strict_success = bool(final_sat and done_called)
            outcome = _classify_browser_failure(
                events=events,
                goal_ever=goal_ever,
                final_sat=final_sat,
                done_called=done_called,
                wrong_widget_clicks=wrong_widget_clicks,
                typed_wrong_text=typed_wrong_text,
            )

            if want_frames and film_dir is not None and frames:
                should_save = (strict_success and saved_ok < half_cap) or ((not strict_success) and saved_fail < half_cap)
                if should_save:
                    frames.append(
                        render_sm_action_overlay(
                            img,
                            instruction=f"FINAL ({outcome.upper()})",
                            pred_action=SmAction(type="done"),
                            output_size=(480, 288),
                            title=f"{ep.episode_id} FINAL: {outcome.upper()} ({steps_taken}/{ep.optimal_steps} steps)",
                        )
                    )
                    strip = make_contact_sheet(frames, cols=len(frames))
                    out_f = film_dir / f"{ep.episode_id}_{ep.holdout_bucket}_{outcome}.png"
                    strip.save(out_f, format="PNG")
                    saved_filmstrips.append(str(out_f))
                    if strict_success:
                        saved_ok += 1
                    else:
                        saved_fail += 1

            results.append(
                {
                    "episode_id": ep.episode_id,
                    "holdout_bucket": ep.holdout_bucket,
                    "task_family": ep.task_family,
                    "optimal_steps": ep.optimal_steps,
                    "steps_taken": steps_taken,
                    "step_efficiency": steps_taken / float(max(1, ep.optimal_steps)),
                    "strict_success": strict_success,
                    "goal_reached": goal_ever,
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
        "overall": _agg_browser_rollouts(results),
        "by_bucket": {k: _agg_browser_rollouts(v) for k, v in sorted(by_bucket.items())},
        "by_family": {k: _agg_browser_rollouts(v) for k, v in sorted(by_family.items())},
        "filmstrips": saved_filmstrips,
    }
