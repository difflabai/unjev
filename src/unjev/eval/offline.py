"""Model-agnostic offline holdout evaluator for MineOS steps."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from PIL import Image

from unjev.data.loader import MineOSStepDataset
from unjev.env.schema import Action, ValidAction
from unjev.eval.metrics import aggregate_step_metrics, score_step

# Policy interface: policy(image, instruction, n_particles=1) -> list[Action] (or (list[Action], scores))
PolicyFn = Callable[..., Any]


def _unpack_policy_output(out: Any) -> tuple[list[Action], list[float] | None]:
    if isinstance(out, tuple) and len(out) == 2:
        acts, scores = out
        return [_to_action(a) for a in acts], [float(s) for s in scores]
    if isinstance(out, Action) or isinstance(out, dict):
        return [_to_action(out)], None
    return [_to_action(a) for a in out], None


def _to_action(a: Action | dict[str, Any]) -> Action:
    return a if isinstance(a, Action) else Action.from_dict(a)


def evaluate_offline_predictions(
    dataset: MineOSStepDataset,
    preds: Sequence[Action | dict[str, Any]],
    particles_list: Sequence[Sequence[Action | dict[str, Any]]] | None = None,
    row_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Score precomputed predicted actions against dataset valid_actions (zero image I/O).

    Ideal for HyperGAN `[evaluations.*]` interval hooks where `G` already produced actions in batches.
    """
    records: list[dict[str, Any]] = []
    if row_ids is None:
        assert len(preds) == len(dataset.rows), f"Length mismatch: {len(preds)} vs {len(dataset.rows)}"
        step_recs = dataset.rows
    else:
        assert len(preds) == len(row_ids)
        step_recs = [dataset.get_step_record(int(rid)) for rid in row_ids]

    for idx, rec in enumerate(step_recs):
        valids = [ValidAction.from_dict(v) for v in rec["valid_actions"]]
        mine_bboxes = [tuple(float(c) for c in mb) for mb in rec.get("mine_bboxes", [])]
        pred = _to_action(preds[idx])
        parts = [_to_action(p) for p in particles_list[idx]] if particles_list is not None else None
        records.append(
            score_step(
                pred=pred,
                valid_actions=valids,
                particles=parts,
                holdout_bucket=rec["holdout_bucket"],
                task_family=rec["task_family"],
                mine_bboxes=mine_bboxes or None,
            )
        )
    return aggregate_step_metrics(records)


def evaluate_offline(
    dataset: MineOSStepDataset,
    policy: PolicyFn,
    n_particles: int = 16,
    critic_rerank: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run a model-agnostic policy over unique steps in dataset and compute offline + K-particle metrics."""
    rows = [r for r in dataset.rows if not r.get("is_alt_mode", False)]
    if max_steps is not None:
        rows = rows[:max_steps]

    records: list[dict[str, Any]] = []
    for rec in rows:
        img = Image.open(dataset.root_dir / rec["image_path"]).convert("RGB")
        out = policy(img, rec["instruction"], n_particles=n_particles)
        particles, scores = _unpack_policy_output(out)
        assert particles, f"Policy returned empty actions on {rec['step_id']}"

        if critic_rerank and scores is not None:
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            pred = particles[best_idx]
        else:
            pred = particles[0]

        valids = [ValidAction.from_dict(v) for v in rec["valid_actions"]]
        mine_bboxes = [tuple(float(c) for c in mb) for mb in rec.get("mine_bboxes", [])]
        records.append(
            score_step(
                pred=pred,
                valid_actions=valids,
                particles=particles if n_particles > 1 else None,
                holdout_bucket=rec["holdout_bucket"],
                task_family=rec["task_family"],
                mine_bboxes=mine_bboxes or None,
            )
        )

    summary = aggregate_step_metrics(records)
    summary["eval_config"] = {
        "split": dataset.split,
        "num_steps": len(rows),
        "n_particles": n_particles,
        "critic_rerank": critic_rerank,
    }
    return summary
