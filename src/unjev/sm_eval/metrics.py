"""Offline & K-particle multimodality metrics for unjev/sm across all 5 action primitives."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from unjev.eval.metrics import levenshtein_distance
from unjev.sm_env.schema import (
    SM_ALL_ACTION_TYPES,
    BBox,
    SmAction,
    SmValidAction,
    bbox_boundary_dist,
    bbox_center,
    bbox_l2_center,
    point_in_bbox,
)


def _span_token_f1(p0: int, p1: int, g0: int, g1: int) -> float:
    if g0 <= 0 or g1 < g0 or p0 <= 0 or p1 < p0:
        return 0.0
    inter = max(0, min(p1, g1) - max(p0, g0) + 1)
    if inter == 0:
        return 0.0
    plen = p1 - p0 + 1
    glen = g1 - g0 + 1
    return 2.0 * inter / float(plen + glen)


def _text_edit_sim(a: str, b: str) -> float:
    ac = a.strip().lower()
    bc = b.strip().lower()
    denom = max(len(ac), len(bc), 1)
    return 1.0 - levenshtein_distance(ac, bc) / float(denom)


def score_sm_step(
    pred: SmAction,
    valid_actions: Sequence[SmValidAction],
    particles: Sequence[SmAction] | None = None,
    source: str = "",
    holdout_bucket: str = "",
    task_family: str = "",
    mine_bboxes: Sequence[BBox] | None = None,
    point_radius: float = 0.06,
) -> dict[str, Any]:
    """Score a single sm prediction (+ optional K ParticleGAN samples) against valid_actions."""
    assert valid_actions, "valid_actions must be non-empty"
    gt_type = valid_actions[0].type
    type_correct = pred.type == gt_type
    exact_match = any(v.matches(pred, point_radius=point_radius) for v in valid_actions)
    is_multimodal = len(valid_actions) >= 2

    rec: dict[str, Any] = {
        "source": source,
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
            centers = [v.point if v.point is not None else bbox_center(v.bbox) for v in valid_actions]
            l2 = min(math.hypot(pred.x - cx, pred.y - cy) for (cx, cy) in centers)
            rec["click_l2_center"] = l2
            rec["click_point_acc"] = float(l2 <= point_radius)
            bbox_vs = [v for v in valid_actions if v.has_bbox()]
            if bbox_vs:
                rec["click_boundary_dist"] = min(bbox_boundary_dist(pred.x, pred.y, v.bbox) for v in bbox_vs)
            if mine_bboxes:
                rec["offline_mine_hit"] = float(any(point_in_bbox(pred.x, pred.y, mb) for mb in mine_bboxes))
        else:
            rec["click_point_acc"] = 0.0
            if mine_bboxes:
                rec["offline_mine_hit"] = 0.0

    elif gt_type == "type":
        gv = valid_actions[0]
        sp_ok = pred.type == "type" and gv.span_start > 0 and pred.span_start == gv.span_start and pred.span_end == gv.span_end
        txt_ok = pred.type == "type" and bool(gv.text) and (pred.text.strip().lower() == gv.text.strip().lower())
        rec["span_exact"] = float(sp_ok)
        rec["text_exact"] = float(txt_ok or sp_ok)
        if pred.type == "type":
            rec["span_token_f1"] = _span_token_f1(pred.span_start, pred.span_end, gv.span_start, gv.span_end)
            if gv.text:
                rec["text_edit_sim"] = _text_edit_sim(pred.text, gv.text)
        else:
            rec["span_token_f1"] = 0.0

    elif gt_type == "scroll":
        rec["scroll_dir_acc"] = float(pred.type == "scroll" and exact_match)

    elif gt_type == "key":
        rec["key_acc"] = float(pred.type == "key" and exact_match)

    elif gt_type == "wait":
        rec["wait_acc"] = float(pred.type == "wait" and exact_match)

    if particles:
        vflags = [any(v.matches(p, point_radius=point_radius) for v in valid_actions) for p in particles]
        rec["precision_at_k"] = float(np.mean(vflags))
        rec["pass_at_k"] = float(any(vflags))

        if mine_bboxes and gt_type == "click":
            rec["particle_mine_hit_rate"] = float(
                np.mean([p.type == "click" and any(point_in_bbox(p.x, p.y, mb) for mb in mine_bboxes) for p in particles])
            )

        if is_multimodal:
            hit_modes: set[str] = set()
            for p in particles:
                for v in valid_actions:
                    if v.matches(p, point_radius=point_radius):
                        hit_modes.add(v.mode_id)
                        break
            rec["discrete_mode_coverage"] = len(hit_modes) / float(len(valid_actions))
            rec["multimodal_precision"] = rec["precision_at_k"]

        if gt_type == "click":
            pts_by_mode: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for p in particles:
                if p.type != "click":
                    continue
                for v in valid_actions:
                    if v.matches(p, point_radius=point_radius):
                        pts_by_mode[v.mode_id].append((p.x, p.y))
                        break
            stds = [
                float(np.sqrt(np.mean(np.var(np.asarray(pts, dtype=np.float64), axis=0))))
                for pts in pts_by_mode.values()
                if len(pts) >= 2
            ]
            if stds:
                rec["within_bbox_spatial_std"] = float(np.mean(stds))

    return rec


def _agg_subset(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"count": 0}

    def _m(k: str) -> float | None:
        vals = [r[k] for r in records if k in r]
        return round(float(np.mean(vals)), 5) if vals else None

    cm: dict[str, dict[str, int]] = {g: {p: 0 for p in SM_ALL_ACTION_TYPES} for g in SM_ALL_ACTION_TYPES}
    for r in records:
        cm[r["gt_type"]][r["pred_type"]] += 1

    keys = (
        ("action_type_acc", "type_correct"),
        ("exact_step_match", "exact_match"),
        ("click_in_bbox", "click_in_bbox"),
        ("click_in_bbox_cond", "click_in_bbox_cond"),
        ("click_point_acc", "click_point_acc"),
        ("click_l2_center", "click_l2_center"),
        ("click_boundary_dist", "click_boundary_dist"),
        ("offline_mine_hit_rate", "offline_mine_hit"),
        ("span_exact", "span_exact"),
        ("span_token_f1", "span_token_f1"),
        ("text_exact", "text_exact"),
        ("text_edit_sim", "text_edit_sim"),
        ("scroll_dir_acc", "scroll_dir_acc"),
        ("key_acc", "key_acc"),
        ("wait_acc", "wait_acc"),
        ("precision_at_k", "precision_at_k"),
        ("pass_at_k", "pass_at_k"),
        ("particle_mine_hit_rate", "particle_mine_hit_rate"),
        ("discrete_mode_coverage", "discrete_mode_coverage"),
        ("multimodal_precision", "multimodal_precision"),
        ("within_bbox_spatial_std", "within_bbox_spatial_std"),
    )
    out: dict[str, Any] = {"count": n}
    for out_k, src_k in keys:
        v = _m(src_k)
        if v is not None:
            out[out_k] = v
    out["confusion_matrix"] = cm
    return out


def aggregate_sm_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("source"):
            by_source[r["source"]].append(r)
        if r.get("holdout_bucket"):
            by_bucket[r["holdout_bucket"]].append(r)
        if r.get("task_family"):
            by_family[r["task_family"]].append(r)
    return {
        "overall": _agg_subset(records),
        "by_source": {k: _agg_subset(v) for k, v in sorted(by_source.items())},
        "by_bucket": {k: _agg_subset(v) for k, v in sorted(by_bucket.items())},
        "by_family": {k: _agg_subset(v) for k, v in sorted(by_family.items())},
    }
