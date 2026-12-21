"""Built-in reference policies (Oracle, Random, Unimodal Centroid Collapse) for benchmarking & tests."""

from __future__ import annotations

import random
from typing import Sequence

from PIL import Image

from unjev.env.schema import (
    ACTION_TYPES,
    CORE_WORDS,
    Action,
    EpisodeSpec,
    ValidAction,
    bbox_center,
)
from unjev.env.simulator import get_valid_actions, sample_action_from_valid


class RandomPolicy:
    """Uniform random baseline policy over action types, click coordinates, and core words."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def __call__(self, image: Image.Image, instruction: str, n_particles: int = 1) -> list[Action]:
        out: list[Action] = []
        for _ in range(max(1, n_particles)):
            t = self.rng.choice(ACTION_TYPES)
            if t == "click":
                out.append(Action(type="click", x=self.rng.random(), y=self.rng.random()))
            elif t == "type":
                out.append(Action(type="type", text=self.rng.choice(CORE_WORDS)))
            else:
                out.append(Action(type="done"))
        return out


class StatefulOraclePolicy:
    """Closed-loop oracle policy wrapped around an EpisodeSpec's simulator state (for ceiling verification)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def act_on_valids(self, valid_actions: Sequence[ValidAction], n_particles: int = 1) -> list[Action]:
        out: list[Action] = []
        for k in range(max(1, n_particles)):
            v = valid_actions[k % len(valid_actions)]
            out.append(sample_action_from_valid(self.rng, v))
        return out


def make_unimodal_centroid_predictions(valid_actions_list: Sequence[Sequence[ValidAction]]) -> list[Action]:
    """Simulate a deterministic MSE mean-predictor: exact on unimodal states, averages bboxes on multimodal clicks.

    Demonstrates why unimodal regression collapses into dead background or mines on multimodal holdout states!
    """
    preds: list[Action] = []
    for valids in valid_actions_list:
        gt_type = valids[0].type
        if gt_type == "click":
            centers = [bbox_center(v.bbox) for v in valids]
            mx = sum(c[0] for c in centers) / len(centers)
            my = sum(c[1] for c in centers) / len(centers)
            preds.append(Action(type="click", x=mx, y=my))
        elif gt_type == "type":
            preds.append(Action(type="type", text=valids[0].text))
        else:
            preds.append(Action(type="done"))
    return preds


def run_oracle_closed_loop(episodes: Sequence[EpisodeSpec], seed: int = 0, extra_step_slack: int = 2) -> dict:
    """Run exact Markov oracle closed-loop across episodes (ceiling sanity test without pixel lookup)."""
    import copy
    from unjev.env.simulator import is_goal_satisfied, is_terminal_failure, step_state
    from unjev.eval.rollout import _aggregate_rollouts, _classify_failure

    rng = random.Random(seed)
    results = []
    for ep in episodes:
        state = copy.deepcopy(ep.initial_state)
        max_steps = ep.optimal_steps + extra_step_slack
        events = []
        goal_ever = is_goal_satisfied(state, ep.goal)
        steps_taken = 0
        for _ in range(max_steps):
            valids = get_valid_actions(state, ep.goal)
            act = sample_action_from_valid(rng, rng.choice(valids))
            state, info = step_state(state, ep.goal, act)
            events.append(info.event)
            steps_taken += 1
            if info.goal_satisfied:
                goal_ever = True
            if info.terminated or is_terminal_failure(state):
                break
        final_sat = is_goal_satisfied(state, ep.goal)
        strict = bool(final_sat and state.done_called)
        results.append(
            {
                "episode_id": ep.episode_id,
                "holdout_bucket": ep.holdout_bucket,
                "task_family": ep.task_family,
                "optimal_steps": ep.optimal_steps,
                "steps_taken": steps_taken,
                "step_efficiency": steps_taken / float(max(1, ep.optimal_steps)),
                "strict_success": strict,
                "goal_reached": goal_ever,
                "outcome": _classify_failure(ep, events, goal_ever, final_sat, state.done_called, False, 0),
            }
        )
    return {"overall": _aggregate_rollouts(results)}
