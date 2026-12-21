"""HyperGAN [evaluations.*] interval evaluator for MineOS val/holdout metrics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from unjev.env.schema import ValidAction
from unjev.eval.metrics import aggregate_step_metrics, score_step
from unjev.hypergan_bridge.data import get_step_metadata_store
from unjev.models.action_codec import decode_action_objects, split_action_tensor


class MineOSValEvaluator:
    """HyperGAN snapshot evaluation suite (`[evaluations.mineos_val]`).

    Expects `output = "generator"` in TOML so `batch["generated"]` is `[B, D_action]`
    and `inputs = { generated = "generated", reference = "reference" }` where
    `reference` is `batch["real"]` carrying `[B, 1]` global `row_id`s from
    `MineOSHyperGANData(include_real_image=False)`.
    Zero image I/O — scores decoded actions directly against `steps/{split}.jsonl`.
    """

    def __init__(
        self,
        root: str | Path = "data/unjev/xs",
        text_head: str = "char",
        unscale_gated_xy: bool = True,
    ) -> None:
        self.root = str(Path(root).expanduser().resolve())
        self.text_head = str(text_head)
        self.unscale_gated_xy = bool(unscale_gated_xy)

    def describe(self) -> dict[str, Any]:
        return {
            "kind": "scalars",
            "outputs": {
                "exact_step_match": {
                    "label": "Exact Action Match",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Fraction of steps where predicted action matches any valid target action.",
                },
                "action_type_acc": {
                    "label": "Action Type Acc",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "3-class accuracy over {CLICK, TYPE, DONE}.",
                },
                "click_in_bbox": {
                    "label": "Click In-BBox Hit",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Click-in-bbox hit rate over all ground-truth CLICK steps.",
                },
                "click_in_bbox_cond": {
                    "label": "Click In-BBox (Cond)",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Click-in-bbox hit rate conditioned on predicting CLICK.",
                },
                "click_l2_center": {
                    "label": "Click L2 Error",
                    "unit": "dist",
                    "direction": "minimize",
                    "description": "Mean L2 distance to nearest valid click bbox center (normalized [0, 1]).",
                },
                "text_exact": {
                    "label": "Typed Text Exact",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact string match rate over all ground-truth TYPE steps.",
                },
                "text_char_acc": {
                    "label": "Typed Char Acc",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Per-slot character accuracy over predicted TYPE steps.",
                },
                "offline_mine_hit": {
                    "label": "Offline Mine Hit",
                    "unit": "ratio",
                    "direction": "minimize",
                    "description": "Fraction of Minesweeper click predictions landing inside a mine tile.",
                },
                "minesweeper_exact_match": {
                    "label": "Minesweeper Match",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact step match rate on F1 Minesweeper Clear tasks.",
                },
                "click_type_exact_match": {
                    "label": "Click+Type Match",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact step match rate on F2/F3/F4 Click+Type dialog tasks.",
                },
                "type_confidence": {
                    "label": "Type Simplex Conf",
                    "unit": "prob",
                    "direction": "maximize",
                    "description": "Mean max(p_type) simplex sharpness across generated action vectors.",
                },
            },
        }

    def evaluate(self, *, batches, context: dict[str, Any]) -> dict[str, float]:
        del context
        store = get_step_metadata_store(self.root)
        records: list[dict[str, Any]] = []
        conf_sum = 0.0
        conf_n = 0

        for batch in batches:
            gen = batch["generated"]
            rid_tensor = batch.get("row_id", batch.get("reference"))
            if rid_tensor is None:
                raise KeyError("MineOSValEvaluator requires 'reference' (or 'row_id') in evaluation batch")
            row_ids = rid_tensor.detach().reshape(-1).to(torch.int64).cpu().tolist()
            p_type, _, _ = split_action_tensor(gen.detach().float(), text_head=self.text_head)
            conf_sum += float(p_type.amax(dim=-1).sum().item())
            conf_n += int(p_type.shape[0])

            preds = decode_action_objects(
                gen, text_head=self.text_head, unscale_gated_xy=self.unscale_gated_xy
            )
            for pred, rid in zip(preds, row_ids):
                rec = store.get_record_by_global_id(int(rid))
                valids = [ValidAction.from_dict(v) for v in rec["valid_actions"]]
                mine_bboxes = [tuple(float(c) for c in mb) for mb in rec.get("mine_bboxes", [])]
                records.append(
                    score_step(
                        pred=pred,
                        valid_actions=valids,
                        particles=None,
                        holdout_bucket=str(rec.get("holdout_bucket", "in_dist")),
                        task_family=str(rec.get("task_family", "")),
                        mine_bboxes=mine_bboxes or None,
                    )
                )

        if not records:
            raise ValueError("MineOSValEvaluator received zero batches")

        agg = aggregate_step_metrics(records)
        overall = agg.get("overall", {})
        by_fam = agg.get("by_family", {})

        ms_match = by_fam.get("minesweeper_clear", {}).get("exact_step_match")
        ct_recs = [r for r in records if r["task_family"] in ("direct_type", "click_then_type", "dialog_workflow")]
        ct_match = (
            sum(r["exact_match"] for r in ct_recs) / float(len(ct_recs))
            if ct_recs
            else 0.0
        )

        def _f(val: Any, default: float = 0.0) -> float:
            if val is None:
                return float(default)
            fval = float(val)
            return fval if math.isfinite(fval) else float(default)

        metrics = {
            "exact_step_match": _f(overall.get("exact_step_match")),
            "action_type_acc": _f(overall.get("action_type_acc")),
            "click_in_bbox": _f(overall.get("click_in_bbox")),
            "click_in_bbox_cond": _f(overall.get("click_in_bbox_cond")),
            "click_l2_center": _f(overall.get("click_l2_center"), default=1.0),
            "text_exact": _f(overall.get("text_exact")),
            "text_char_acc": _f(overall.get("text_char_acc")),
            "offline_mine_hit": _f(overall.get("offline_mine_hit_rate")),
            "minesweeper_exact_match": _f(ms_match),
            "click_type_exact_match": _f(ct_match),
            "type_confidence": float(conf_sum / max(1, conf_n)),
        }
        return metrics
