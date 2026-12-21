"""Model-agnostic offline holdout evaluator for unjev/sm."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from PIL import Image

from unjev.sm_data.loader import SmStepDataset
from unjev.sm_env.schema import SmAction, SmValidAction
from unjev.sm_eval.metrics import aggregate_sm_metrics, score_sm_step

SmPolicyFn = Callable[..., Any]


def _to_action(a: SmAction | dict[str, Any]) -> SmAction:
    return a if isinstance(a, SmAction) else SmAction.from_dict(a)


def _unpack_sm_policy_out(out: Any) -> tuple[list[SmAction], list[float] | None]:
    if isinstance(out, tuple) and len(out) == 2:
        acts, scores = out
        return [_to_action(a) for a in acts], [float(s) for s in scores]
    if isinstance(out, (SmAction, dict)):
        return [_to_action(out)], None
    return [_to_action(a) for a in out], None


def evaluate_sm_offline_predictions(
    dataset: SmStepDataset,
    preds: Sequence[SmAction | dict[str, Any]],
    particles_list: Sequence[Sequence[SmAction | dict[str, Any]]] | None = None,
    row_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Score precomputed predicted SmActions against dataset valid_actions (zero image I/O)."""
    if row_ids is None:
        assert len(preds) == len(dataset.rows)
        step_recs = dataset.rows
    else:
        assert len(preds) == len(row_ids)
        step_recs = [dataset.get_step_record(int(rid)) for rid in row_ids]

    records: list[dict[str, Any]] = []
    for idx, rec in enumerate(step_recs):
        valids = [SmValidAction.from_dict(v) for v in rec["valid_actions"]]
        mine_bboxes = [tuple(float(c) for c in mb) for mb in rec.get("mine_bboxes", [])]
        pred = _to_action(preds[idx])
        parts = [_to_action(p) for p in particles_list[idx]] if particles_list is not None else None
        records.append(
            score_sm_step(
                pred=pred,
                valid_actions=valids,
                particles=parts,
                source=str(rec.get("source", "")),
                holdout_bucket=str(rec.get("holdout_bucket", "")),
                task_family=str(rec.get("task_family", "")),
                mine_bboxes=mine_bboxes or None,
            )
        )
    return aggregate_sm_metrics(records)


def evaluate_sm_offline(
    dataset: SmStepDataset,
    policy: SmPolicyFn,
    n_particles: int = 16,
    critic_rerank: bool = False,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run a model-agnostic policy over unique steps in SmStepDataset."""
    rows = [r for r in dataset.rows if not r.get("is_alt_mode", False)]
    if max_steps is not None:
        rows = rows[:max_steps]

    records: list[dict[str, Any]] = []
    for rec in rows:
        img = Image.open(dataset.root_dir / rec["image_path"]).convert("RGB")
        particles, scores = _unpack_sm_policy_out(policy(img, rec["instruction"], n_particles=n_particles))
        assert particles, f"Policy returned empty actions on {rec['step_id']}"
        if critic_rerank and scores is not None:
            pred = particles[max(range(len(scores)), key=lambda i: scores[i])]
        else:
            pred = particles[0]
        valids = [SmValidAction.from_dict(v) for v in rec["valid_actions"]]
        mine_bboxes = [tuple(float(c) for c in mb) for mb in rec.get("mine_bboxes", [])]
        records.append(
            score_sm_step(
                pred=pred,
                valid_actions=valids,
                particles=particles if n_particles > 1 else None,
                source=str(rec.get("source", "")),
                holdout_bucket=str(rec.get("holdout_bucket", "")),
                task_family=str(rec.get("task_family", "")),
                mine_bboxes=mine_bboxes or None,
            )
        )
    summary = aggregate_sm_metrics(records)
    summary["eval_config"] = {
        "split": dataset.split,
        "num_steps": len(rows),
        "n_particles": n_particles,
        "critic_rerank": critic_rerank,
    }
    return summary
