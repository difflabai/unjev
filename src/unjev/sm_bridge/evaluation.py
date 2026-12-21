"""HyperGAN custom evaluation plugin (`[evaluations.sm_val]`) for unjev/sm."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from unjev.sm_bridge.data import get_sm_metadata_store
from unjev.sm_models.action_codec import (
    SmAction,
    decode_sm_action_objects,
    infer_num_action_types,
)


def _has_valid_bbox(bbox: Any) -> bool:
    if not bbox or len(bbox) != 4:
        return False
    x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return (x1 > x0 + 1e-6) and (y1 > y0 + 1e-6)


def _point_in_bbox(x: float, y: float, bbox: Sequence[float]) -> bool:
    x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return x0 <= x <= x1 and y0 <= y <= y1


def _span_token_f1(p0: int, p1: int, g0: int, g1: int) -> float:
    if p0 <= 0 or g0 <= 0 or p1 < p0 or g1 < g0:
        return 1.0 if (p0 == g0 and p1 == g1) else 0.0
    ov = max(0, min(p1, g1) - max(p0, g0) + 1)
    if ov == 0:
        return 0.0
    plen = p1 - p0 + 1
    glen = g1 - g0 + 1
    return 2.0 * ov / float(plen + glen)


def _extract_valid_span(v: Mapping[str, Any]) -> tuple[int, int] | None:
    ts = v.get("type_span")
    if ts is not None and len(ts) == 2:
        s0, s1 = int(ts[0]), int(ts[1])
        if s0 > 0 and s1 >= s0:
            return (s0, s1)
    s0 = int(v.get("span_start", 0) or 0)
    s1 = int(v.get("span_end", 0) or 0)
    if s0 > 0 and s1 >= s0:
        return (s0, s1)
    return None


def _matches_valid_entry(pred: SmAction, v: Mapping[str, Any], *, point_radius: float) -> bool:
    vtype = str(v.get("type", "")).lower().strip()
    if pred.type != vtype:
        return False
    if vtype == "click":
        bbox = v.get("bbox")
        if _has_valid_bbox(bbox):
            return _point_in_bbox(pred.x, pred.y, bbox)
        pt = v.get("point")
        if pt is not None and len(pt) == 2:
            return math.hypot(pred.x - float(pt[0]), pred.y - float(pt[1])) <= point_radius
        return False
    if vtype == "type":
        sp = _extract_valid_span(v)
        if sp is not None and pred.span_start > 0 and (pred.span_start, pred.span_end) == sp:
            return True
        vtxt = str(v.get("text", "") or "").strip().lower()
        if vtxt and pred.text.strip().lower() == vtxt:
            return True
        return False
    if vtype == "scroll":
        sdir = int(v.get("scroll_dir", 0) or 0)
        if sdir == 0:
            return abs(pred.scroll_dy) >= 0.05
        return (pred.scroll_dy * sdir) > 0.0
    if vtype == "key":
        vkey = str(v.get("key", "") or "").lower().strip()
        return bool(vkey and vkey != "<none>" and pred.key.lower() == vkey)
    return True  # done or wait (pred.type == vtype already verified)


def score_sm_action(
    pred: SmAction,
    record: Mapping[str, Any],
    *,
    point_radius: float = 0.06,
) -> dict[str, Any]:
    """Score a single predicted `SmAction` against a step record (honoring multi-mode `valid_actions`)."""
    gt = SmAction.from_dict(record["action"])
    valids = list(record.get("valid_actions") or [])
    valid_types = {str(v.get("type", "")).lower().strip() for v in valids if v.get("type")}
    valid_types.add(gt.type)
    type_correct = pred.type in valid_types

    # Multi-mode valid action check
    click_hit = False
    click_l2 = None
    span_exact = False
    span_f1 = 0.0
    scroll_dir_ok = False
    key_ok = False
    wait_ok = False
    exact_match = False

    if gt.type == "click":
        bboxes = [v["bbox"] for v in valids if v.get("type", "click") == "click" and _has_valid_bbox(v.get("bbox"))]
        points = [
            (float(v["point"][0]), float(v["point"][1]))
            for v in valids
            if v.get("type", "click") == "click"
            and not _has_valid_bbox(v.get("bbox"))
            and v.get("point") is not None
            and len(v["point"]) == 2
        ]
        if pred.type == "click":
            dists: list[float] = []
            if bboxes:
                click_hit = any(_point_in_bbox(pred.x, pred.y, b) for b in bboxes)
                dists.extend(
                    math.hypot(pred.x - 0.5 * (float(b[0]) + float(b[2])), pred.y - 0.5 * (float(b[1]) + float(b[3])))
                    for b in bboxes
                )
            if points:
                if any(math.hypot(pred.x - px, pred.y - py) <= point_radius for px, py in points):
                    click_hit = True
                dists.extend(math.hypot(pred.x - px, pred.y - py) for px, py in points)
            if not bboxes and not points:
                d = math.hypot(pred.x - gt.x, pred.y - gt.y)
                dists.append(d)
                click_hit = d <= point_radius
            click_l2 = min(dists) if dists else None
        exact_match = bool((pred.type == "click" and click_hit) or any(_matches_valid_entry(pred, v, point_radius=point_radius) for v in valids))

    elif gt.type == "type":
        if pred.type == "type":
            valid_spans = [
                sp for v in valids if v.get("type") == "type" for sp in (_extract_valid_span(v),) if sp is not None
            ]
            if not valid_spans and gt.span_start > 0:
                valid_spans = [(gt.span_start, gt.span_end)]
            valid_texts = {
                str(v.get("text", "")).strip().lower()
                for v in valids
                if v.get("type") == "type" and str(v.get("text", "")).strip()
            }
            if gt.text.strip():
                valid_texts.add(gt.text.strip().lower())

            if valid_spans:
                span_f1 = max(_span_token_f1(pred.span_start, pred.span_end, s0, s1) for s0, s1 in valid_spans)
            span_id_match = any(pred.span_start == s0 and pred.span_end == s1 for s0, s1 in valid_spans)
            text_match = bool(pred.text.strip() and pred.text.strip().lower() in valid_texts)
            span_exact = bool(span_id_match or text_match)
        exact_match = bool((pred.type == "type" and span_exact) or any(_matches_valid_entry(pred, v, point_radius=point_radius) for v in valids))

    elif gt.type == "scroll":
        if pred.type == "scroll":
            sdirs = [int(v.get("scroll_dir", 0) or 0) for v in valids if v.get("type") == "scroll"]
            if sdirs:
                scroll_dir_ok = any((abs(pred.scroll_dy) >= 0.05 if d == 0 else (pred.scroll_dy * d) > 0.0) for d in sdirs)
            else:
                scroll_dir_ok = (pred.scroll_dy >= 0.0) == (gt.scroll_dy >= 0.0)
        exact_match = bool((pred.type == "scroll" and scroll_dir_ok) or any(_matches_valid_entry(pred, v, point_radius=point_radius) for v in valids))

    elif gt.type == "key":
        if pred.type == "key":
            valid_keys = {
                str(v.get("key", "")).lower().strip()
                for v in valids
                if v.get("type") == "key" and str(v.get("key", "")).strip() and str(v.get("key", "")).lower() != "<none>"
            }
            if gt.key and gt.key.lower() != "<none>":
                valid_keys.add(gt.key.lower())
            key_ok = pred.key.lower() in valid_keys
        exact_match = bool((pred.type == "key" and key_ok) or any(_matches_valid_entry(pred, v, point_radius=point_radius) for v in valids))

    elif gt.type == "wait":
        wait_ok = pred.type == "wait"
        exact_match = bool(wait_ok or any(_matches_valid_entry(pred, v, point_radius=point_radius) for v in valids))

    else:  # done
        exact_match = bool(pred.type == "done" or any(_matches_valid_entry(pred, v, point_radius=point_radius) for v in valids))

    return {
        "gt_type": gt.type,
        "source": str(record.get("source", "default")),
        "horizon_bucket": str(record.get("horizon_bucket", "") or ""),
        "type_correct": type_correct,
        "exact_match": exact_match,
        "click_hit": click_hit,
        "click_l2": click_l2,
        "span_exact": span_exact,
        "span_f1": span_f1,
        "scroll_dir_ok": scroll_dir_ok,
        "key_ok": key_ok,
        "wait_ok": wait_ok,
    }


def aggregate_sm_scores(scores: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    n = len(scores)
    if n == 0:
        return {"exact_step_match": 0.0, "action_type_acc": 0.0}

    def _mean(vals: list[float]) -> float:
        return float(sum(vals) / len(vals)) if vals else 0.0

    clicks = [s for s in scores if s["gt_type"] == "click"]
    types = [s for s in scores if s["gt_type"] == "type"]
    scrolls = [s for s in scores if s["gt_type"] == "scroll"]
    keys = [s for s in scores if s["gt_type"] == "key"]
    waits = [s for s in scores if s["gt_type"] == "wait"]

    click_l2s = [float(s["click_l2"]) for s in clicks if s["click_l2"] is not None]
    out: dict[str, float] = {
        "exact_step_match": _mean([1.0 if s["exact_match"] else 0.0 for s in scores]),
        "action_type_acc": _mean([1.0 if s["type_correct"] else 0.0 for s in scores]),
        "click_in_bbox": _mean([1.0 if s["click_hit"] else 0.0 for s in clicks]),
        "click_l2_center": _mean(click_l2s),
        "span_exact": _mean([1.0 if s["span_exact"] else 0.0 for s in types]),
        "span_token_f1": _mean([float(s["span_f1"]) for s in types]),
        "scroll_dir_acc": _mean([1.0 if s["scroll_dir_ok"] else 0.0 for s in scrolls]),
        "key_acc": _mean([1.0 if s["key_ok"] else 0.0 for s in keys]),
        "wait_acc": _mean([1.0 if s.get("wait_ok") else 0.0 for s in waits]),
    }

    # Per-source exact_step_match summary keys (stable float outputs for HyperGAN Observatory plots)
    by_src: dict[str, list[float]] = {}
    for s in scores:
        by_src.setdefault(str(s["source"]), []).append(1.0 if s["exact_match"] else 0.0)
    for src, vals in sorted(by_src.items()):
        safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in src.lower())
        out[f"src_{safe}_exact"] = _mean(vals)
    return out


class SmValEvaluator:
    """HyperGAN custom evaluation plugin (`[evaluations.sm_val]`) for unjev/sm."""

    def __init__(
        self,
        root: str | Path = "data/unjev/sm",
        unscale_gated_xy: bool = True,
        report_horizon_buckets: bool = False,
        report_md_sources: bool | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.unscale_gated_xy = bool(unscale_gated_xy)
        self.report_horizon_buckets = bool(report_horizon_buckets)
        self.report_md_sources = (
            self.report_horizon_buckets if report_md_sources is None else bool(report_md_sources)
        )

    def describe(self) -> dict[str, Any]:
        outputs: dict[str, Any] = {
                "exact_step_match": {
                    "label": "Exact Action Match",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Fraction of val steps where predicted action matches any valid target action.",
                },
                "action_type_acc": {
                    "label": "Action Type Acc",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Action type accuracy over {CLICK, TYPE, SCROLL, KEY, DONE, WAIT}.",
                },
                "click_in_bbox": {
                    "label": "Click Hit Rate",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Click-in-bbox (or point-radius) hit rate over all ground-truth CLICK steps.",
                },
                "click_l2_center": {
                    "label": "Click L2 Error",
                    "unit": "dist",
                    "direction": "minimize",
                    "description": "Mean L2 distance to nearest valid click bbox center / point (normalized [0, 1]).",
                },
                "span_exact": {
                    "label": "Span-Copy Exact",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact instruction span / text match rate over all ground-truth TYPE steps.",
                },
                "span_token_f1": {
                    "label": "Span Token F1",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Token-level F1 overlap of predicted vs target instruction span on TYPE steps.",
                },
                "scroll_dir_acc": {
                    "label": "Scroll Dir Acc",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Scroll direction sign accuracy on ground-truth SCROLL steps.",
                },
                "key_acc": {
                    "label": "Key Acc",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Discrete key accuracy over {enter, tab, escape, backspace, back} on KEY steps.",
                },
                "done_acc": {
                    "label": "Done Acc",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact DONE accuracy on ground-truth DONE steps.",
                },
                "wait_acc": {
                    "label": "Wait Acc",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact WAIT accuracy on ground-truth WAIT steps.",
                },
                "guiact_exact": {
                    "label": "GUIAct Exact",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact step match rate on GUIAct val steps.",
                },
                "omniact_exact": {
                    "label": "OmniAct Exact",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact step match rate on OmniAct val steps.",
                },
                "browser_exact": {
                    "label": "Browser Exact",
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": "Exact step match rate on Playwright interactive val steps (browser_env / pillar2_web / pillar3_game).",
                },
                "type_confidence": {
                    "label": "Type Simplex Conf",
                    "unit": "prob",
                    "direction": "maximize",
                    "description": "Mean max(p_type) simplex sharpness across generated action vectors.",
                },
            }
        if self.report_horizon_buckets:
            for bname, blabel in (
                ("short", "Short Horizon (1-2)"),
                ("med", "Med Horizon (3-6)"),
                ("long", "Long Horizon (7+)"),
            ):
                outputs[f"horizon_{bname}_exact"] = {
                    "label": blabel,
                    "unit": "ratio",
                    "direction": "maximize",
                    "description": f"Exact step match rate on {bname} horizon episodes.",
                }
        if self.report_md_sources:
            outputs["pillar2_web_exact"] = {
                "label": "Pillar2 Web Exact",
                "unit": "ratio",
                "direction": "maximize",
                "description": "Exact step match rate on md Pillar 2 long-horizon Playwright web val steps.",
            }
            outputs["pillar3_game_exact"] = {
                "label": "Pillar3 Game Exact",
                "unit": "ratio",
                "direction": "maximize",
                "description": "Exact step match rate on md Pillar 3 disjoint visual game val steps.",
            }
            outputs["desktop_exact"] = {
                "label": "Desktop Grounding Exact",
                "unit": "ratio",
                "direction": "maximize",
                "description": "Exact step match rate on real desktop grounding val steps (OS-Atlas Linux/macOS, Aria-UI Ubuntu).",
            }
            outputs["aguvis_exact"] = {
                "label": "Aguvis Web Exact",
                "unit": "ratio",
                "direction": "maximize",
                "description": "Exact step match rate on Aguvis real multi-step web val steps (Guide, Mind2Web, MiniWoB).",
            }
        return {"kind": "scalars", "outputs": outputs}

    def evaluate(
        self,
        *,
        batches: Sequence[Mapping[str, Any]],
        context: Mapping[str, Any],
    ) -> dict[str, float]:
        del context
        store = get_sm_metadata_store(self.root)
        scores: list[dict[str, Any]] = []
        confs: list[float] = []

        for batch in batches:
            gen = batch["generated"]
            ref = batch.get("row_id", batch.get("reference"))
            if not isinstance(gen, torch.Tensor) or not isinstance(ref, torch.Tensor):
                raise ValueError("SmValEvaluator expects tensor 'generated' and 'reference'")

            gids = ref.detach().reshape(-1).to(torch.int64).cpu().tolist()
            recs = [store.get_record_by_global_id(int(gid)) for gid in gids]
            instrs = [str(r.get("instruction", "")) for r in recs]
            txt_mask = batch.get("txt_mask")
            preds = decode_sm_action_objects(
                gen,
                instructions=instrs,
                txt_mask=txt_mask,
                unscale_gated_xy=self.unscale_gated_xy,
            )
            n_types = infer_num_action_types(int(gen.shape[-1]))
            p_type = gen.detach().float().cpu().numpy()[:, :n_types]
            confs.extend(float(x) for x in np.max(p_type, axis=-1))

            for pred, rec in zip(preds, recs):
                scores.append(score_sm_action(pred, rec))

        if not scores:
            raise ValueError("SmValEvaluator received zero batches")

        agg = aggregate_sm_scores(scores)

        def _f(val: Any, default: float = 0.0) -> float:
            if val is None:
                return float(default)
            fval = float(val)
            return fval if math.isfinite(fval) else float(default)

        def _prefix_exact(*prefixes: str) -> float:
            vals = [
                1.0 if s["exact_match"] else 0.0
                for s in scores
                if any(str(s["source"]).lower().startswith(p) for p in prefixes)
            ]
            return float(sum(vals) / len(vals)) if vals else 0.0

        dones = [1.0 if s["exact_match"] else 0.0 for s in scores if s["gt_type"] == "done"]

        res = {
            "exact_step_match": _f(agg.get("exact_step_match")),
            "action_type_acc": _f(agg.get("action_type_acc")),
            "click_in_bbox": _f(agg.get("click_in_bbox")),
            "click_l2_center": _f(agg.get("click_l2_center"), default=1.0),
            "span_exact": _f(agg.get("span_exact")),
            "span_token_f1": _f(agg.get("span_token_f1")),
            "scroll_dir_acc": _f(agg.get("scroll_dir_acc")),
            "key_acc": _f(agg.get("key_acc")),
            "done_acc": float(sum(dones) / len(dones)) if dones else 0.0,
            "wait_acc": _f(agg.get("wait_acc")),
            "guiact_exact": _prefix_exact("guiact"),
            "omniact_exact": _prefix_exact("omniact"),
            "browser_exact": _prefix_exact("browser", "playwright", "md_", "pillar2_web", "pillar3_game"),
            "type_confidence": float(sum(confs) / len(confs)) if confs else 0.0,
        }
        if self.report_horizon_buckets:
            for bname in ("short", "med", "long"):
                bvals = [
                    1.0 if s["exact_match"] else 0.0
                    for s in scores
                    if str(s.get("horizon_bucket", "")).lower().startswith(bname)
                ]
                res[f"horizon_{bname}_exact"] = float(sum(bvals) / len(bvals)) if bvals else 0.0
        if self.report_md_sources:
            res["pillar2_web_exact"] = _prefix_exact("pillar2_web")
            res["pillar3_game_exact"] = _prefix_exact("pillar3_game")
            res["desktop_exact"] = _prefix_exact("os_atlas", "aria_ui", "desktop")
            res["aguvis_exact"] = _prefix_exact("aguvis")
        return res

    @torch.inference_mode()
    def evaluate_episodes(
        self,
        generator: torch.nn.Module,
        prior: torch.nn.Module,
        lookup: torch.nn.Module,
        *,
        split: str = "val_v4",
        memory: torch.nn.Module | None = None,
        batch_size: int = 32,
        seed: int = 34002,
        device: torch.device | str = "cpu",
        is_qkv: bool = True,
        include_alt_modes: bool = False,
    ) -> dict[str, float]:
        """Evaluate a `(generator, prior, lookup[, memory])` chronologically across episodes in `split`.

        When `memory` is provided, initializes `mem_state` at the start of every episode
        (`episode_reset=True`) and threads detached `next_mem_state` step-by-step across
        all multi-step episodes in parallel slots while returning the exact `SmValEvaluator`
        scalar metric dictionary.
        """
        from unjev.hndl_models.history import encode_prev_actions_from_rows
        from unjev.hndl_models.stream_memory import slice_episode_mem_state, step_episode_memory
        from unjev.sm_bridge.data import encode_sm_row_id

        dev = torch.device(device)
        store = get_sm_metadata_store(self.root)
        all_rows, _, _ = store.get_split(split)
        rows = [r for r in all_rows if include_alt_modes or not r.get("is_alt_mode", False)]
        if not rows:
            raise ValueError(f"SmValEvaluator.evaluate_episodes found zero rows for split={split!r}")

        history_len = int(getattr(generator, "history_len", 0))
        num_action_types = int(getattr(generator, "num_action_types", 5))
        has_sc = getattr(generator, "stream_context_dim", 0) > 0
        rng = torch.Generator(device=dev).manual_seed(int(seed))

        def _call_gen(z: torch.Tensor, feats: dict[str, torch.Tensor]) -> torch.Tensor:
            if is_qkv:
                if history_len > 0:
                    if has_sc:
                        return generator(
                            z,
                            feats["attn_grid"],
                            feats["h_vis_grid"],
                            feats["h_txt"],
                            feats["txt_mask"],
                            feats.get("h_ans"),
                            feats.get("prev_actions"),
                            feats.get("prev_mask"),
                            stream_context=feats.get("stream_context"),
                        )
                    return generator(
                        z,
                        feats["attn_grid"],
                        feats["h_vis_grid"],
                        feats["h_txt"],
                        feats["txt_mask"],
                        feats.get("h_ans"),
                        feats.get("prev_actions"),
                        feats.get("prev_mask"),
                    )
                if has_sc:
                    return generator(
                        z,
                        feats["attn_grid"],
                        feats["h_vis_grid"],
                        feats["h_txt"],
                        feats["txt_mask"],
                        feats.get("h_ans"),
                        stream_context=feats.get("stream_context"),
                    )
                return generator(
                    z,
                    feats["attn_grid"],
                    feats["h_vis_grid"],
                    feats["h_txt"],
                    feats["txt_mask"],
                    feats.get("h_ans"),
                )
            if getattr(generator, "use_h_ans", False):
                return generator(z, feats["h_vis_grid"], feats["h_txt"], feats["txt_mask"], feats.get("h_ans"))
            return generator(z, feats["h_vis_grid"], feats["h_txt"], feats["txt_mask"])

        global_ids = torch.tensor(
            [encode_sm_row_id(split, int(r["row_id"])) for r in rows],
            dtype=torch.long,
            device=dev,
        )
        eval_batches: list[dict[str, torch.Tensor]] = []

        if memory is None:
            for start in range(0, len(rows), max(1, int(batch_size))):
                gids = global_ids[start : start + int(batch_size)]
                sub_rows = rows[start : start + int(batch_size)]
                bsz = int(gids.shape[0])
                feats = lookup(gids)
                if history_len > 0:
                    pa, pm = encode_prev_actions_from_rows(
                        sub_rows,
                        history_len=history_len,
                        num_action_types=num_action_types,
                        device=dev,
                        dtype=torch.float32,
                    )
                    feats = {**feats, "prev_actions": pa, "prev_mask": pm}
                z, _ = prior.sample(bsz, generator=rng)
                gen = _call_gen(z, feats)
                eval_batches.append(
                    {"generated": gen, "reference": gids, "txt_mask": feats["txt_mask"]}
                )
            return self.evaluate(batches=eval_batches, context={})

        # Chronological episode-threaded pass across parallel slots.
        ep_groups: dict[str, list[tuple[int, int, int]]] = {}
        for orig_idx, rec in enumerate(rows):
            raw_eid = rec.get("episode_id")
            ekey = str(raw_eid) if raw_eid is not None else f"__row_{int(rec['row_id'])}_{orig_idx}"
            st = int(rec.get("step_idx", 0) or 0)
            ep_groups.setdefault(ekey, []).append((st, int(rec["row_id"]), orig_idx))
        episodes: list[list[int]] = [
            [orig_idx for _, _, orig_idx in sorted(entries)]
            for entries in ep_groups.values()
        ]
        episodes.sort(key=len, reverse=True)

        ep_cursor = 0
        n_slots = min(max(1, int(batch_size)), len(episodes))
        slots: list[tuple[int, int]] = []
        for _ in range(n_slots):
            slots.append((ep_cursor, 0))
            ep_cursor += 1

        mem_state: Any = None
        while slots:
            active_orig_idx = [episodes[ep_i][step_off] for ep_i, step_off in slots]
            ep_reset_flags = [step_off == 0 for _, step_off in slots]
            bsz = len(active_orig_idx)
            idx_t = torch.tensor(active_orig_idx, dtype=torch.long, device=dev)
            gids = global_ids.index_select(0, idx_t)
            sub_rows = [rows[idx] for idx in active_orig_idx]
            feats = lookup(gids)
            if history_len > 0:
                pa, pm = encode_prev_actions_from_rows(
                    sub_rows,
                    history_len=history_len,
                    num_action_types=num_action_types,
                    device=dev,
                    dtype=torch.float32,
                )
                feats = {**feats, "prev_actions": pa, "prev_mask": pm}

            ep_reset_t = torch.tensor(ep_reset_flags, dtype=torch.bool, device=dev)
            stream_ctx, mem_state = step_episode_memory(memory, feats, mem_state, ep_reset_t)
            feats = {**feats, "stream_context": stream_ctx}

            z, _ = prior.sample(bsz, generator=rng)
            gen = _call_gen(z, feats)
            eval_batches.append(
                {"generated": gen, "reference": gids, "txt_mask": feats["txt_mask"]}
            )

            next_slots: list[tuple[int, int]] = []
            keep_indices: list[int] = []
            for slot_pos, (ep_i, step_off) in enumerate(slots):
                if step_off + 1 < len(episodes[ep_i]):
                    next_slots.append((ep_i, step_off + 1))
                    keep_indices.append(slot_pos)
                elif ep_cursor < len(episodes):
                    next_slots.append((ep_cursor, 0))
                    ep_cursor += 1
                    keep_indices.append(slot_pos)
            if len(keep_indices) != len(slots) and keep_indices:
                mem_state = slice_episode_mem_state(mem_state, keep_indices)
            slots = next_slots

        return self.evaluate(batches=eval_batches, context={})
