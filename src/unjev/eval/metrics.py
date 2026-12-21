"""Offline & ParticleGAN multimodality metrics for MineOS holdout evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from unjev.env.schema import (
    ACTION_TYPES,
    BBox,
    MAX_TEXT_LEN,
    Action,
    ValidAction,
    bbox_boundary_distance,
    bbox_l2_center_distance,
    encode_text_chars,
    point_in_bbox,
    sanitize_text,
)


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def normalized_edit_similarity(a: str, b: str) -> float:
    a_c = sanitize_text(a)
    b_c = sanitize_text(b)
    denom = max(len(a_c), len(b_c), 1)
    return 1.0 - levenshtein_distance(a_c, b_c) / float(denom)


def char_slot_accuracy(pred_text: str, target_text: str) -> float:
    p = encode_text_chars(pred_text, MAX_TEXT_LEN)
    t = encode_text_chars(target_text, MAX_TEXT_LEN)
    return sum(1 for a, b in zip(p, t) if a == b) / float(MAX_TEXT_LEN)


def score_step(
    pred: Action,
    valid_actions: Sequence[ValidAction],
    particles: Sequence[Action] | None = None,
    holdout_bucket: str = "in_dist",
    task_family: str = "",
    mine_bboxes: Sequence[BBox] | None = None,
) -> dict[str, Any]:
    """Evaluate a single step prediction (+ optional K ParticleGAN samples) against valid_actions."""
    assert valid_actions, "valid_actions must be non-empty"
    gt_type = valid_actions[0].type
    type_correct = pred.type == gt_type
    exact_match = any(v.matches(pred) for v in valid_actions)
    is_multimodal = len(valid_actions) >= 2

    rec: dict[str, Any] = {
        "holdout_bucket": holdout_bucket,
        "task_family": task_family,
        "gt_type": gt_type,
        "pred_type": pred.type,
        "type_correct": float(type_correct),
        "exact_match": float(exact_match),
        "is_multimodal": is_multimodal,
    }

    if gt_type == "click":
        rec["click_in_bbox"] = float(pred.type == "click" and exact_match)
        if pred.type == "click":
            rec["click_in_bbox_cond"] = float(exact_match)
            rec["click_l2_center"] = min(bbox_l2_center_distance(pred.x, pred.y, v.bbox) for v in valid_actions)
            rec["click_boundary_dist"] = min(bbox_boundary_distance(pred.x, pred.y, v.bbox) for v in valid_actions)
            if mine_bboxes:
                rec["offline_mine_hit"] = float(any(point_in_bbox(pred.x, pred.y, mb) for mb in mine_bboxes))
        elif mine_bboxes:
            rec["offline_mine_hit"] = 0.0

    if gt_type == "type":
        gt_text = valid_actions[0].text
        rec["text_exact"] = float(pred.type == "type" and sanitize_text(pred.text) == sanitize_text(gt_text))
        if pred.type == "type":
            rec["text_exact_cond"] = float(sanitize_text(pred.text) == sanitize_text(gt_text))
            rec["text_char_acc"] = char_slot_accuracy(pred.text, gt_text)
            rec["text_edit_sim"] = normalized_edit_similarity(pred.text, gt_text)

    if particles:
        valid_flags = [any(v.matches(p) for v in valid_actions) for p in particles]
        rec["precision_at_k"] = float(np.mean(valid_flags))
        rec["pass_at_k"] = float(any(valid_flags))

        if mine_bboxes and gt_type == "click":
            rec["particle_mine_hit_rate"] = float(
                np.mean([p.type == "click" and any(point_in_bbox(p.x, p.y, mb) for mb in mine_bboxes) for p in particles])
            )

        if is_multimodal:
            hit_modes: set[str] = set()
            for p in particles:
                for v in valid_actions:
                    if v.matches(p):
                        hit_modes.add(v.mode_id)
                        break
            rec["discrete_mode_coverage"] = len(hit_modes) / float(len(valid_actions))
            rec["multimodal_precision"] = rec["precision_at_k"]

        # Within-bbox spatial spread across valid click particles hitting the same mode
        if gt_type == "click":
            pts_by_mode: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for p in particles:
                if p.type != "click":
                    continue
                for v in valid_actions:
                    if v.matches(p):
                        pts_by_mode[v.mode_id].append((p.x, p.y))
                        break
            stds: list[float] = []
            for pts in pts_by_mode.values():
                if len(pts) >= 2:
                    arr = np.asarray(pts, dtype=np.float64)
                    stds.append(float(np.sqrt(np.mean(np.var(arr, axis=0)))))
            if stds:
                rec["within_bbox_spatial_std"] = float(np.mean(stds))

    return rec


def _aggregate_subset(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"count": 0}

    def _mean(key: str) -> float | None:
        vals = [r[key] for r in records if key in r]
        return round(float(np.mean(vals)), 5) if vals else None

    # 3x3 confusion matrix: rows = gt_type, cols = pred_type
    cm: dict[str, dict[str, int]] = {g: {p: 0 for p in ACTION_TYPES} for g in ACTION_TYPES}
    for r in records:
        cm[r["gt_type"]][r["pred_type"]] += 1

    out: dict[str, Any] = {
        "count": n,
        "action_type_acc": _mean("type_correct"),
        "exact_step_match": _mean("exact_match"),
        "click_in_bbox": _mean("click_in_bbox"),
        "click_in_bbox_cond": _mean("click_in_bbox_cond"),
        "click_l2_center": _mean("click_l2_center"),
        "click_boundary_dist": _mean("click_boundary_dist"),
        "offline_mine_hit_rate": _mean("offline_mine_hit"),
        "text_exact": _mean("text_exact"),
        "text_exact_cond": _mean("text_exact_cond"),
        "text_char_acc": _mean("text_char_acc"),
        "text_edit_sim": _mean("text_edit_sim"),
        "precision_at_k": _mean("precision_at_k"),
        "pass_at_k": _mean("pass_at_k"),
        "particle_mine_hit_rate": _mean("particle_mine_hit_rate"),
        "discrete_mode_coverage": _mean("discrete_mode_coverage"),
        "multimodal_precision": _mean("multimodal_precision"),
        "within_bbox_spatial_std": _mean("within_bbox_spatial_std"),
        "confusion_matrix": cm,
    }
    return {k: v for k, v in out.items() if v is not None}


def aggregate_step_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate offline step metrics overall, per holdout_bucket, and per task_family."""
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_bucket[r["holdout_bucket"]].append(r)
        if r["task_family"]:
            by_family[r["task_family"]].append(r)

    return {
        "overall": _aggregate_subset(records),
        "by_bucket": {k: _aggregate_subset(v) for k, v in sorted(by_bucket.items())},
        "by_family": {k: _aggregate_subset(v) for k, v in sorted(by_family.items())},
    }
