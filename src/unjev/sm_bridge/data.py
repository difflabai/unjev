"""HyperGAN dataset adapter for unjev/sm (640x384 widescreen, D_action=142).

Implements all HyperGAN data & evaluation contracts:
- Strictly batched `torch.Tensor` outputs (`real`, `action`, `wrong_action`, `row_id`).
- Aspect-preserving `320x192` (`16:10`) Observatory GT overlays in `batch["real"]`.
- Global `row_id` split offsets aligned with `unjev.vlm.visual101m:JevVisual101MLookup`:
  train=0, val=1e6, guiact_test=2e6, omniact_test=3e6, screenspot_v2=4e6,
  ui_vision=5e6, browser_holdout=6e6.
- Balanced action-type & source sampling + multi-mode state grouping (K_c = 1.0)
  + strictly label-only hard same-type `wrong_action` negatives (zero oracle).
"""

from __future__ import annotations

import json
import random
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from unjev.data.integrity import sha256_file
from unjev.hndl_models.history import encode_prev_actions_list
from unjev.sm_models.action_codec import (
    SM_NUM_ACTION_TYPES,
    SM_NUM_KEYS,
    SM_SPAN_LEN,
    SmAction,
    encode_sm_action_vector,
    sm_action_dim,
    sm_action_slices,
)

SM_SPLIT_OFFSETS: dict[str, int] = {
    "train": 0,
    "val": 1_000_000,
    "guiact_test": 2_000_000,
    "omniact_test": 3_000_000,
    "screenspot_v2": 4_000_000,
    "ui_vision": 5_000_000,
    "browser_holdout": 6_000_000,
    "train_v2": 7_000_000,
    "val_v2": 8_000_000,
    "train_v3": 9_000_000,
    "val_v3": 10_000_000,
    "train_v4": 11_000_000,
    "val_v4": 12_000_000,
}
SM_OFFSET_TO_SPLIT: dict[int, str] = {v: k for k, v in SM_SPLIT_OFFSETS.items()}


def encode_sm_row_id(split: str, local_idx: int) -> int:
    try:
        from unjev.vlm.visual101m import encode_sm_row_id as _vlm_encode

        return int(_vlm_encode(split, local_idx))
    except Exception:
        if split not in SM_SPLIT_OFFSETS:
            raise ValueError(f"Unknown sm split {split!r}; expected one of {sorted(SM_SPLIT_OFFSETS)}")
        return SM_SPLIT_OFFSETS[split] + int(local_idx)


def decode_sm_row_id(global_row_id: int) -> tuple[str, int]:
    try:
        from unjev.vlm.visual101m import decode_sm_row_id as _vlm_decode

        return _vlm_decode(int(global_row_id))
    except Exception:
        gid = int(global_row_id)
        bucket = (gid // 1_000_000) * 1_000_000
        if bucket not in SM_OFFSET_TO_SPLIT:
            raise ValueError(f"Invalid sm global_row_id={gid}")
        return SM_OFFSET_TO_SPLIT[bucket], gid - bucket


def render_sm_overlay_image(
    base_image: Image.Image,
    *,
    instruction: str,
    pred_action: SmAction | dict[str, Any],
    valid_actions: list[dict[str, Any]] | None = None,
    cloud_actions: list[SmAction] | None = None,
    output_width: int = 320,
    output_height: int = 192,
    is_hit: bool | None = None,
    title: str | None = None,
) -> Image.Image:
    """Render crisp 16:10 sm action overlay (uses sm_env.overlay if present, else clean Pillow)."""
    act = pred_action if isinstance(pred_action, SmAction) else SmAction.from_dict(pred_action)
    try:
        from unjev.sm_env.overlay import render_sm_action_overlay

        return render_sm_action_overlay(
            image=base_image,
            instruction=instruction,
            pred_action=act.to_dict(),
            valid_actions=valid_actions or None,
            extra_particles=[c.to_dict() for c in cloud_actions] if cloud_actions else None,
            output_size=(int(output_width), int(output_height)),
            title=title,
        )
    except Exception:
        pass

    w, h = int(output_width), int(output_height)
    bar_h = 18
    canvas_h = max(32, h - 2 * bar_h)
    img = base_image.convert("RGB").resize((w, canvas_h), Image.Resampling.BILINEAR)
    out = Image.new("RGB", (w, h), (18, 22, 30))
    out.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(out, "RGBA")

    # Top instruction header
    top_txt = title if title else instruction
    instr_short = (top_txt or "").replace("\n", " ").strip()[:54]
    draw.rectangle([0, 0, w, bar_h], fill=(24, 30, 42, 255))
    draw.text((4, 3), instr_short, fill=(230, 238, 248, 255))

    # Draw emerald valid bboxes (skip degenerate zero bboxes)
    for va in valid_actions or []:
        bbox = va.get("bbox")
        if bbox and len(bbox) == 4:
            x0, y0, x1, y1 = [float(v) for v in bbox]
            if x1 > x0 + 1e-6 and y1 > y0 + 1e-6:
                px0, py0 = int(x0 * w), bar_h + int(y0 * canvas_h)
                px1, py1 = int(x1 * w), bar_h + int(y1 * canvas_h)
                draw.rectangle(
                    [px0, py0, px1, py1],
                    fill=(16, 185, 129, 45),
                    outline=(16, 185, 129, 220),
                    width=2,
                )

    # Draw K-particle cloud dots (cyan)
    if cloud_actions:
        for pa in cloud_actions:
            if pa.type == "click":
                cx = int(pa.x * w)
                cy = bar_h + int(pa.y * canvas_h)
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(56, 189, 248, 185), outline=(14, 116, 144, 230))

    # Draw primary predicted action
    accent = (34, 197, 94, 255) if (is_hit is None or is_hit) else (239, 68, 68, 255)
    if act.type == "click":
        cx = int(act.x * w)
        cy = bar_h + int(act.y * canvas_h)
        r = 7
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=accent, width=2)
        draw.line([cx - r - 4, cy, cx + r + 4, cy], fill=accent, width=2)
        draw.line([cx, cy - r - 4, cx, cy + r + 4], fill=accent, width=2)
        draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 255, 255, 255))
    elif act.type == "scroll":
        cx = w // 2
        cy = bar_h + canvas_h // 2
        dy_px = int(np.clip(act.scroll_dy, -1.0, 1.0) * 32)
        if abs(dy_px) < 12:
            dy_px = 16 if act.scroll_dy >= 0 else -16
        draw.line([cx, cy - dy_px, cx, cy + dy_px], fill=accent, width=4)
        tip_y = cy + dy_px
        sgn = 1 if dy_px >= 0 else -1
        draw.polygon([(cx, tip_y + 7 * sgn), (cx - 7, tip_y - 3 * sgn), (cx + 7, tip_y - 3 * sgn)], fill=accent)
    else:
        badge_txt = act.canonical_str()[:36]
        bw = min(w - 16, max(84, 7 * len(badge_txt) + 16))
        bx0 = (w - bw) // 2
        by0 = bar_h + canvas_h - 24
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + 18], radius=4, fill=accent)
        draw.text((bx0 + 6, by0 + 3), badge_txt, fill=(10, 15, 22, 255))

    # Bottom footer with canonical action + HIT/MISS badge
    draw.rectangle([0, h - bar_h, w, h], fill=(24, 30, 42, 255))
    draw.text((4, h - bar_h + 3), act.canonical_str()[:44], fill=(225, 232, 240, 255))
    if is_hit is not None:
        tag = "HIT" if is_hit else "MISS"
        draw.rectangle([w - 38, h - bar_h + 2, w - 3, h - 2], fill=accent)
        draw.text((w - 33, h - bar_h + 3), tag, fill=(10, 15, 22, 255))

    return out


class _SmMetadataStore:
    """Process-level singleton holding sm step JSONL records + bounded GT overlay cache."""

    def __init__(self, root_dir: Path, max_overlay_cache: int = 16000) -> None:
        self.root_dir = root_dir.resolve()
        self.max_overlay_cache = int(max_overlay_cache)
        self._lock = threading.Lock()
        self._splits: dict[str, tuple[list[dict[str, Any]], dict[int, dict[str, Any]], str]] = {}
        self._overlay_cache: OrderedDict[tuple[str, int, int, int], np.ndarray] = OrderedDict()

    def get_split(self, split: str) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], str]:
        cached = self._splits.get(split)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._splits.get(split)
            if cached is not None:
                return cached
            step_path = self.root_dir / "steps" / f"{split}.jsonl"
            if not step_path.is_file():
                raise FileNotFoundError(f"Missing unjev/sm steps file: {step_path}")
            digest = sha256_file(step_path)
            rows: list[dict[str, Any]] = []
            with step_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            by_id = {int(r["row_id"]): r for r in rows}
            result = (rows, by_id, digest)
            self._splits[split] = result
            return result

    def get_record_by_global_id(self, global_row_id: int) -> dict[str, Any]:
        split, local_idx = decode_sm_row_id(int(global_row_id))
        _, by_id, _ = self.get_split(split)
        return by_id[local_idx]

    def get_pil_image(self, global_row_id: int) -> Image.Image:
        rec = self.get_record_by_global_id(global_row_id)
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = self.root_dir / img_path
        with Image.open(img_path) as im:
            return im.convert("RGB")

    def get_gt_overlay_u8(
        self, split: str, local_idx: int, preview_width: int, preview_height: int
    ) -> np.ndarray:
        key = (split, int(local_idx), int(preview_width), int(preview_height))
        with self._lock:
            hit = self._overlay_cache.get(key)
            if hit is not None:
                self._overlay_cache.move_to_end(key)
                return hit

        _, by_id, _ = self.get_split(split)
        rec = by_id[int(local_idx)]
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = self.root_dir / img_path
        with Image.open(img_path) as im:
            base = im.convert("RGB")
        gt_action = SmAction.from_dict(rec["action"])
        overlay = render_sm_overlay_image(
            base,
            instruction=str(rec.get("instruction", "")),
            pred_action=gt_action,
            valid_actions=rec.get("valid_actions"),
            output_width=preview_width,
            output_height=preview_height,
            is_hit=True,
        )
        chw_u8 = np.transpose(np.asarray(overlay, dtype=np.uint8), (2, 0, 1)).copy()
        with self._lock:
            self._overlay_cache[key] = chw_u8
            self._overlay_cache.move_to_end(key)
            while len(self._overlay_cache) > self.max_overlay_cache:
                self._overlay_cache.popitem(last=False)
        return chw_u8


_SM_STORES: dict[str, _SmMetadataStore] = {}
_SM_STORE_LOCK = threading.Lock()


def get_sm_metadata_store(root_dir: str | Path) -> _SmMetadataStore:
    resolved = str(Path(root_dir).expanduser().resolve())
    with _SM_STORE_LOCK:
        store = _SM_STORES.get(resolved)
        if store is None:
            store = _SmMetadataStore(Path(resolved))
            _SM_STORES[resolved] = store
        return store


def clear_sm_metadata_stores() -> None:
    with _SM_STORE_LOCK:
        _SM_STORES.clear()


def _import_hypergan_data_helpers():
    try:
        from hypergan.data import EvaluationDataExhausted, shard_slice

        return EvaluationDataExhausted, shard_slice
    except Exception:

        class EvaluationDataExhausted(StopIteration):
            pass

        def shard_slice(batch_size: int, rank: int = 0, world_size: int = 1):
            if world_size <= 1:
                return None
            base, rem = divmod(batch_size, world_size)
            start = rank * base + min(rank, rem)
            end = start + base + (1 if rank < rem else 0)
            return slice(start, end)

        return EvaluationDataExhausted, shard_slice


class SmHyperGANData:
    """HyperGAN data loader emitting strictly batched `torch.Tensor` fields for unjev/sm."""

    def __init__(
        self,
        root: str | Path = "data/unjev/sm",
        split: str = "train",
        sampling: str = "random",
        preview_width: int = 320,
        preview_height: int = 192,
        include_real_image: bool = True,
        include_wrong_action: bool = True,
        include_alt_modes: bool = True,
        render_real_limit: int | None = 8,
        source_filter: str | None = None,
        hard_negatives: bool = True,
        balanced_sampling: bool = True,
        group_multimode_states: bool = True,
        deterministic_shuffle: bool = True,
        click_local_neg_prob: float = 0.40,
        click_local_r_min: float = 0.16,
        click_local_r_max: float = 0.48,
        balanced_cross_neg: bool = False,
        history_len: int = 0,
        anti_loop_neg_prob: float = 0.0,
        num_action_types: int = SM_NUM_ACTION_TYPES,
        min_episode_len: int = 1,
        multi_step_prob: float | None = None,
        stream_seed_offset: int = 0,
    ) -> None:
        if split not in SM_SPLIT_OFFSETS:
            raise ValueError(f"Unsupported sm split={split!r}; expected one of {sorted(SM_SPLIT_OFFSETS)}")
        if sampling not in {"random", "sequential", "episode_stream"}:
            raise ValueError(
                f"sampling must be 'random', 'sequential', or 'episode_stream', got {sampling!r}"
            )
        if int(min_episode_len) < 1:
            raise ValueError(f"min_episode_len must be >= 1, got {min_episode_len!r}")
        if multi_step_prob is not None and not (0.0 <= float(multi_step_prob) <= 1.0):
            raise ValueError(f"multi_step_prob must be in [0.0, 1.0], got {multi_step_prob!r}")

        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        self.sampling = str(sampling)
        self.min_episode_len = int(min_episode_len)
        self.multi_step_prob = None if multi_step_prob is None else float(multi_step_prob)
        self.stream_seed_offset = int(stream_seed_offset)
        self.preview_width = int(preview_width)
        self.preview_height = int(preview_height)
        self.include_real_image = bool(include_real_image)
        self.include_wrong_action = bool(include_wrong_action)
        self.include_alt_modes = bool(include_alt_modes)
        self.render_real_limit = None if render_real_limit is None else int(render_real_limit)
        self.source_filter = source_filter
        self.hard_negatives = bool(hard_negatives)
        self.balanced_sampling = bool(balanced_sampling) and self.sampling == "random"
        self.group_multimode_states = (
            bool(group_multimode_states) and self.sampling == "random" and self.include_alt_modes
        )
        self.deterministic_shuffle = bool(deterministic_shuffle) and self.sampling == "sequential"
        self.click_local_neg_prob = float(click_local_neg_prob)
        self.click_local_r_min = float(click_local_r_min)
        self.click_local_r_max = float(click_local_r_max)
        self.balanced_cross_neg = bool(balanced_cross_neg)
        self.history_len = max(0, int(history_len))
        self.num_action_types = int(num_action_types)
        self.action_dim = sm_action_dim(self.num_action_types)
        self._placeholder_real_cache: dict[tuple[int, bool], torch.Tensor] = {}
        self.anti_loop_neg_prob = max(0.0, min(0.5, float(anti_loop_neg_prob)))

        store = get_sm_metadata_store(self.root)
        all_rows, _, step_sha = store.get_split(self.split)
        self.steps_sha256 = step_sha

        rows = list(all_rows)
        if not self.include_alt_modes:
            rows = [r for r in rows if not r.get("is_alt_mode", False)]
        if self.source_filter is not None:
            rows = [r for r in rows if str(r.get("source", "")) == self.source_filter]
        if not rows:
            raise ValueError(
                f"No rows found for split={self.split!r}, source_filter={self.source_filter!r} in {self.root}"
            )
        if self.deterministic_shuffle:
            # Interleave concatenated multi-source splits (OmniAct -> GUIAct -> Playwright) deterministically
            # so any sequential evaluation prefix covers every source proportionally while preserving row_id!
            random.Random(20261213).shuffle(rows)

        self.local_row_ids = torch.tensor([int(r["row_id"]) for r in rows], dtype=torch.int64)
        self.global_row_ids = torch.tensor(
            [encode_sm_row_id(self.split, int(r["row_id"])) for r in rows], dtype=torch.int64
        )
        act_objs = [SmAction.from_dict(r["action"]) for r in rows]
        act_vecs = np.stack(
            [encode_sm_action_vector(a, num_action_types=self.num_action_types) for a in act_objs],
            axis=0,
        )
        self.actions = torch.from_numpy(act_vecs).contiguous()

        if self.history_len > 0:
            pa_vecs = np.zeros((len(rows), self.history_len, self.action_dim), dtype=np.float32)
            pa_masks = np.zeros((len(rows), self.history_len), dtype=np.bool_)
            for i, r in enumerate(rows):
                pv, pm = encode_prev_actions_list(
                    r.get("prev_actions"),
                    history_len=self.history_len,
                    num_action_types=self.num_action_types,
                )
                pa_vecs[i] = pv
                pa_masks[i] = pm
            self.prev_actions: torch.Tensor | None = torch.from_numpy(pa_vecs).contiguous()
            self.prev_masks: torch.Tensor | None = torch.from_numpy(pa_masks).contiguous()
        else:
            self.prev_actions = None
            self.prev_masks = None

        # Precompute strictly label-only metadata for fast hard-negative synthesis (zero oracle)
        self.action_types = np.array([int(a.type_id) for a in act_objs], dtype=np.int64)
        self.span_starts = np.array([int(a.span_start) for a in act_objs], dtype=np.int64)
        self.span_ends = np.array([int(a.span_end) for a in act_objs], dtype=np.int64)
        self.key_ids = np.array([int(a.key_id) for a in act_objs], dtype=np.int64)
        # Exact valid token count per TYPE row so hard-negative spans stay strictly inside real tokens
        tok_lens = np.empty(len(rows), dtype=np.int64)
        missing_tok_instrs: set[str] = set()
        for r, a in zip(rows, act_objs):
            if a.type_id == 1 and not (r.get("txt_len") or r.get("instruction_token_count")):
                missing_tok_instrs.add(str(r.get("instruction", "")).strip())
        exact_tok_lens: dict[str, int] = {}
        if missing_tok_instrs:
            try:
                from unjev.vlm.visual101m import get_sm_tokenizer

                tok = get_sm_tokenizer(local_files_only=True)
                uniq_list = sorted(missing_tok_instrs)
                enc = tok(
                    uniq_list,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=SM_SPAN_LEN - 1,
                )
                for s, ids in zip(uniq_list, enc["input_ids"]):
                    exact_tok_lens[s] = max(1, min(SM_SPAN_LEN - 1, len(ids)))
            except Exception:
                exact_tok_lens = {}

        for i, (r, a) in enumerate(zip(rows, act_objs)):
            tlen = r.get("txt_len") or r.get("instruction_token_count")
            if tlen is not None and int(tlen) >= 1:
                est = int(tlen)
            else:
                instr_clean = str(r.get("instruction", "")).strip()
                if instr_clean in exact_tok_lens:
                    est = exact_tok_lens[instr_clean]
                else:
                    words = max(1, len(instr_clean.split()))
                    est = max(a.span_end, min(SM_SPAN_LEN - 1, int(words * 1.4) + 2))
            tok_lens[i] = int(np.clip(est, max(1, a.span_end), SM_SPAN_LEN - 1))
        self.instr_tok_lens = tok_lens

        self.click_pos = np.flatnonzero(self.action_types == 0)
        self.type_pos = np.flatnonzero(self.action_types == 1)
        self.scroll_pos = np.flatnonzero(self.action_types == 2)
        self.key_pos = np.flatnonzero(self.action_types == 3)
        self.done_pos = np.flatnonzero(self.action_types == 4)
        self.wait_pos = np.flatnonzero(self.action_types == 5)
        self.type_pools = {t: np.flatnonzero(self.action_types == t) for t in range(self.num_action_types)}
        self.non_type_pools = {
            t: np.flatnonzero(self.action_types != t) for t in range(self.num_action_types)
        }

        # Group rows by unique screenshot/state identity so multi-mode valid actions pack together (K_c = 1.0)
        state_to_idx: dict[tuple[Any, Any], int] = {}
        state_groups: list[list[int]] = []
        state_buckets: list[tuple[str, str]] = []
        row_to_state = np.empty(len(rows), dtype=np.int64)
        for idx, r in enumerate(rows):
            ep_id = r.get("episode_id")
            st_idx = r.get("step_idx")
            skey = (ep_id, st_idx) if ep_id is not None and st_idx is not None else ("row", int(r["row_id"]))
            sid = state_to_idx.get(skey)
            if sid is None:
                sid = len(state_groups)
                state_to_idx[skey] = sid
                state_groups.append([])
                state_buckets.append((str(act_objs[idx].type), str(r.get("source", "default"))))
            state_groups[sid].append(idx)
            row_to_state[idx] = sid

        self.state_groups = state_groups
        self.row_to_state = row_to_state
        self.state_probs = self._compute_state_sampling_probs(state_groups, state_buckets)
        self.cursor = 0

        # Chronological episode index & parallel-slot streaming state (`sampling == "episode_stream"`)
        self._episodes: list[list[list[int]]] = []
        self._episode_names: list[str] = []
        self._episode_raw_steps: list[list[int]] = []
        self._multi_episode_ids: list[int] = []
        self._single_episode_ids: list[int] = []
        self._slot_ep: list[int] = []
        self._slot_step: list[int] = []
        self._slot_instance: list[int] = []
        self._next_instance_id: int = 1
        self._ep_queue: list[int] = []
        self._ep_queue_pos: int = 0
        self._multi_queue: list[int] = []
        self._multi_queue_pos: int = 0
        self._single_queue: list[int] = []
        self._single_queue_pos: int = 0
        self._stream_epoch: int = 0
        if self.sampling == "episode_stream":
            self._build_episode_stream_index(rows)

    def _build_episode_stream_index(self, rows: list[dict[str, Any]]) -> None:
        """Group rows by `episode_id` ordered strictly by `step_idx` for parallel-episode streaming."""
        ep_buckets: dict[str, dict[int, list[tuple[int, int]]]] = {}
        ep_min_rid: dict[str, int] = {}
        for pos_idx, r in enumerate(rows):
            raw_eid = r.get("episode_id")
            local_rid = int(r["row_id"])
            ep_key = str(raw_eid) if raw_eid is not None else f"__row_{local_rid}"
            raw_step = int(r["step_idx"]) if r.get("step_idx") is not None else 0
            ep_buckets.setdefault(ep_key, {}).setdefault(raw_step, []).append((local_rid, pos_idx))
            prev_min = ep_min_rid.get(ep_key)
            if prev_min is None or local_rid < prev_min:
                ep_min_rid[ep_key] = local_rid

        ordered_keys = sorted(ep_buckets.keys(), key=lambda k: (ep_min_rid[k], k))
        episodes: list[list[list[int]]] = []
        episode_names: list[str] = []
        episode_raw_steps: list[list[int]] = []
        for ep_key in ordered_keys:
            step_map = ep_buckets[ep_key]
            sorted_steps = sorted(step_map.keys())
            if len(sorted_steps) < self.min_episode_len:
                continue
            ep_steps: list[list[int]] = []
            for st in sorted_steps:
                # Deterministic tie-breaking by local row_id when multiple alt-mode rows share (episode_id, step_idx)
                entries = sorted(step_map[st], key=lambda pair: pair[0])
                ep_steps.append([pos_idx for _, pos_idx in entries])
            episodes.append(ep_steps)
            episode_names.append(ep_key)
            episode_raw_steps.append(sorted_steps)

        if not episodes:
            raise ValueError(
                f"No episodes with length >= {self.min_episode_len} found for split={self.split!r} in {self.root}"
            )
        self._episodes = episodes
        self._episode_names = episode_names
        self._episode_raw_steps = episode_raw_steps
        self._multi_episode_ids = [i for i, ep in enumerate(episodes) if len(ep) >= 2]
        self._single_episode_ids = [i for i, ep in enumerate(episodes) if len(ep) == 1]

    def reset_sampler(self) -> None:
        """Reset episode-stream slot state and queues (hook invoked by HyperGAN `seed_trainer_streams`)."""
        self.cursor = 0
        self._slot_ep = []
        self._slot_step = []
        self._slot_instance = []
        self._next_instance_id = 1
        self._ep_queue = []
        self._ep_queue_pos = 0
        self._multi_queue = []
        self._multi_queue_pos = 0
        self._single_queue = []
        self._single_queue_pos = 0
        self._stream_epoch = 0

    def _pop_from_pool(
        self,
        pool: list[int],
        queue: list[int],
        pos: int,
        rng: np.random.Generator,
    ) -> tuple[int, list[int], int]:
        if pos >= len(queue):
            order = rng.permutation(len(pool))
            queue = [pool[int(k)] for k in order]
            pos = 0
            self._stream_epoch += 1
        ep_idx = queue[pos]
        return ep_idx, queue, pos + 1

    def _draw_next_episode(self, rng: np.random.Generator) -> int:
        if self.multi_step_prob is None:
            all_ids = list(range(len(self._episodes)))
            ep_idx, self._ep_queue, self._ep_queue_pos = self._pop_from_pool(
                all_ids, self._ep_queue, self._ep_queue_pos, rng
            )
            return ep_idx

        has_multi = len(self._multi_episode_ids) > 0
        has_single = len(self._single_episode_ids) > 0
        use_multi = has_multi and (not has_single or float(rng.random()) < self.multi_step_prob)
        if use_multi:
            ep_idx, self._multi_queue, self._multi_queue_pos = self._pop_from_pool(
                self._multi_episode_ids, self._multi_queue, self._multi_queue_pos, rng
            )
            return ep_idx
        ep_idx, self._single_queue, self._single_queue_pos = self._pop_from_pool(
            self._single_episode_ids, self._single_queue, self._single_queue_pos, rng
        )
        return ep_idx

    def _sample_episode_stream_step(
        self, batch_size: int, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance `batch_size` parallel episode slots by 1 chronological step."""
        raw_seed = int(torch.randint(0, 2**31 - 1, (1,), device=generator.device, generator=generator).item())
        mix_seed = (raw_seed + self.stream_seed_offset * 1_000_003) & 0x7FFFFFFF
        rng = np.random.default_rng(mix_seed)

        # Adapt active slot count cleanly (lazy init on step 0, or cross-topology batch_size resize)
        if len(self._slot_ep) < batch_size:
            extra = batch_size - len(self._slot_ep)
            self._slot_ep.extend([-1] * extra)
            self._slot_step.extend([0] * extra)
            self._slot_instance.extend([0] * extra)
        elif len(self._slot_ep) > batch_size:
            self._slot_ep = self._slot_ep[:batch_size]
            self._slot_step = self._slot_step[:batch_size]
            self._slot_instance = self._slot_instance[:batch_size]

        pos_out = np.empty(batch_size, dtype=np.int64)
        reset_out = np.empty(batch_size, dtype=np.bool_)
        step_out = np.empty(batch_size, dtype=np.int64)
        ep_id_out = np.empty(batch_size, dtype=np.int64)

        for b in range(batch_size):
            if self._slot_ep[b] < 0:
                self._slot_ep[b] = self._draw_next_episode(rng)
                self._slot_step[b] = 0
                self._slot_instance[b] = self._next_instance_id
                self._next_instance_id += 1

            ep_idx = self._slot_ep[b]
            step_off = self._slot_step[b]
            ep_steps = self._episodes[ep_idx]
            cand_rows = ep_steps[step_off]
            row_pos = cand_rows[0] if len(cand_rows) == 1 else cand_rows[int(rng.integers(0, len(cand_rows)))]

            pos_out[b] = row_pos
            reset_out[b] = step_off == 0
            step_out[b] = step_off
            ep_id_out[b] = self._slot_instance[b]

            if step_off + 1 < len(ep_steps):
                self._slot_step[b] = step_off + 1
            else:
                self._slot_ep[b] = -1
                self._slot_step[b] = 0

        return (
            torch.from_numpy(pos_out),
            torch.from_numpy(reset_out),
            torch.from_numpy(step_out),
            torch.from_numpy(ep_id_out),
        )

    def _compute_state_sampling_probs(
        self,
        state_groups: list[list[int]],
        state_buckets: list[tuple[str, str]],
    ) -> torch.Tensor:
        """Compute per-unique-state sampling weights balancing action types & dataset sources."""
        n_states = len(state_groups)
        if not self.balanced_sampling or n_states == 0:
            return torch.full((n_states,), 1.0 / max(1, n_states), dtype=torch.float64)

        # Target action-type shares (renormalized over action types present in this split)
        type_targets = {
            "click": 0.44,
            "type": 0.24,
            "scroll": 0.09,
            "key": 0.07,
            "done": 0.08,
            "wait": 0.08,
        }
        # Within each action type, balance sources gently (square-root dampening avoids blowing up tiny sources)
        bucket_row_mass: dict[tuple[str, str], float] = {}
        type_sources: dict[str, set[str]] = {}
        for grp, (at, src) in zip(state_groups, state_buckets):
            mass = float(len(grp) if self.group_multimode_states else 1)
            bucket_row_mass[(at, src)] = bucket_row_mass.get((at, src), 0.0) + mass
            type_sources.setdefault(at, set()).add(src)

        # Assign each (action_type, source) bucket its target row share
        bucket_target: dict[tuple[str, str], float] = {}
        for at, srcs in type_sources.items():
            t_share = type_targets.get(at, 0.10)
            src_masses = {s: bucket_row_mass[(at, s)] for s in srcs}
            sqrt_tot = sum(m**0.5 for m in src_masses.values())
            for s, m in src_masses.items():
                bucket_target[(at, s)] = t_share * (m**0.5) / max(1e-9, sqrt_tot)

        weights = np.empty(n_states, dtype=np.float64)
        for sid, key in enumerate(state_buckets):
            weights[sid] = bucket_target[key] / max(1.0, bucket_row_mass[key])
        total = float(weights.sum())
        if total <= 0.0 or not np.isfinite(total):
            weights.fill(1.0 / n_states)
        else:
            weights /= total
        return torch.from_numpy(weights)

    def __len__(self) -> int:
        return int(self.global_row_ids.shape[0])

    def _sample_random_batch_positions(
        self, batch_size: int, generator: torch.Generator
    ) -> torch.Tensor:
        n_rows = len(self)
        if not self.balanced_sampling and not self.group_multimode_states:
            if self.include_wrong_action and batch_size <= n_rows:
                return torch.randperm(n_rows, device=generator.device, generator=generator)[:batch_size].cpu()
            return torch.randint(n_rows, (batch_size,), device=generator.device, generator=generator).cpu()

        cpu_seed = int(torch.randint(0, 2**31 - 1, (1,), device=generator.device, generator=generator).item())
        rng = np.random.default_rng(cpu_seed)
        gen_cpu = torch.Generator(device="cpu").manual_seed(cpu_seed ^ 0x5A5A5A5A)

        cand_states = torch.multinomial(
            self.state_probs, num_samples=max(batch_size * 2, 16), replacement=True, generator=gen_cpu
        ).tolist()

        chosen: list[int] = []
        chosen_sids: list[int] = []
        for sid in cand_states:
            if len(chosen) >= batch_size:
                break
            grp = self.state_groups[sid]
            m = len(grp)
            if self.group_multimode_states and m >= 2 and len(chosen) + m <= batch_size:
                order = rng.permutation(m)
                for k in order:
                    chosen.append(grp[int(k)])
                    chosen_sids.append(sid)
            else:
                pick = grp[int(rng.integers(0, m))] if m > 1 else grp[0]
                chosen.append(pick)
                chosen_sids.append(sid)

        # Keep first lead slots strictly distinct states so Observatory preview strips never repeat a frame
        lead_cap = min(batch_size, max(8, self.render_real_limit or 8))
        first_idx: list[int] = []
        rest_idx: list[int] = []
        seen_lead: set[int] = set()
        for pos_i, sid in enumerate(chosen_sids):
            if len(first_idx) < lead_cap and sid not in seen_lead:
                seen_lead.add(sid)
                first_idx.append(pos_i)
            else:
                rest_idx.append(pos_i)
        if len(first_idx) < lead_cap and rest_idx:
            need = lead_cap - len(first_idx)
            first_idx.extend(rest_idx[:need])
            rest_idx = rest_idx[need:]

        if len(first_idx) > 1:
            first_idx = [first_idx[int(k)] for k in rng.permutation(len(first_idx))]
        if len(rest_idx) > 1:
            rest_idx = [rest_idx[int(k)] for k in rng.permutation(len(rest_idx))]

        reordered = [chosen[i] for i in first_idx] + [chosen[i] for i in rest_idx]
        return torch.tensor(reordered, dtype=torch.int64)

    def _build_hard_wrong_actions(
        self, pos_local: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        """Synthesize strictly label-only hard same-type & cross-type `wrong_action` negatives."""
        bsz = int(pos_local.shape[0])
        seed = int(torch.randint(0, 2**31 - 1, (1,), device=generator.device, generator=generator).item())
        rng = np.random.default_rng(seed)

        pos_np = pos_local.cpu().numpy()
        act_np = self.actions.numpy()
        pa_np = self.prev_actions.numpy() if self.prev_actions is not None else None
        pm_np = self.prev_masks.numpy() if self.prev_masks is not None else None
        sl_type, sl_xy, sl_scr, sl_key, sl_s, sl_e = sm_action_slices(self.num_action_types)
        xy0 = sl_xy.start
        sc0 = sl_scr.start
        k0 = sl_key.start
        s0_off = sl_s.start
        e0_off = sl_e.start
        wrong = np.zeros((bsz, self.action_dim), dtype=np.float32)

        def _can_anti_loop_neg(idx: int) -> bool:
            """Return True iff `prev_actions[idx, 0]` is valid and distinct from current `a_t` (excluding same-dir scroll)."""
            if pa_np is None or pm_np is None or not bool(pm_np[idx, 0]):
                return False
            prev_v = pa_np[idx, 0]
            cur_v = act_np[idx]
            prev_t = int(np.argmax(prev_v[sl_type]))
            cur_t = int(self.action_types[idx])
            if prev_t != cur_t:
                return True
            if cur_t == 0:  # CLICK: distinct screen region (>0.10 in [-1,1]^2 => >5% screen)
                return float(np.hypot(prev_v[xy0] - cur_v[xy0], prev_v[xy0 + 1] - cur_v[xy0 + 1])) > 0.10
            if cur_t == 1:  # TYPE: distinct span
                ps, pe = int(np.argmax(prev_v[sl_s])), int(np.argmax(prev_v[sl_e]))
                return ps != int(self.span_starts[idx]) or pe != int(self.span_ends[idx])
            if cur_t == 2:  # SCROLL: never penalize repeating same-direction consecutive scroll!
                return (float(prev_v[sc0]) * float(cur_v[sc0])) < 0.0
            if cur_t == 3:  # KEY: distinct key
                return int(np.argmax(prev_v[sl_key])) != int(self.key_ids[idx])
            return False

        def _pick_cross(atype_id: int, fallback_idx: int) -> np.ndarray:
            if self.balanced_cross_neg:
                other_types = [
                    t for t in range(self.num_action_types) if t != atype_id and len(self.type_pools[t]) > 0
                ]
                if other_types:
                    chosen_t = other_types[int(rng.integers(0, len(other_types)))]
                    pool = self.type_pools[chosen_t]
                    return act_np[int(pool[int(rng.integers(0, len(pool)))])]
            pool = self.non_type_pools[atype_id]
            if len(pool) > 0:
                return act_np[int(pool[int(rng.integers(0, len(pool)))])]
            return act_np[(fallback_idx + 1) % len(act_np)]

        r_lo = max(0.04, self.click_local_r_min)
        r_hi = max(r_lo + 0.02, self.click_local_r_max)
        log_r_lo, log_r_hi = float(np.log(r_lo)), float(np.log(r_hi))
        other_click_cutoff = min(0.90, self.click_local_neg_prob + 0.20)

        for b in range(bsz):
            idx = int(pos_np[b])
            atype = int(self.action_types[idx])
            if (
                self.anti_loop_neg_prob > 0.0
                and float(rng.random()) < self.anti_loop_neg_prob
                and _can_anti_loop_neg(idx)
            ):
                assert pa_np is not None
                wrong[b] = pa_np[idx, 0]
                continue
            u = float(rng.random())

            if atype == 0:  # CLICK: multi-scale local spatial hard neg + other-row click + cross-type
                if u < self.click_local_neg_prob:
                    vec = act_np[idx].copy()
                    x0, y0 = float(vec[xy0]), float(vec[xy0 + 1])
                    theta = float(rng.uniform(0.0, 2.0 * np.pi))
                    r = float(np.exp(rng.uniform(log_r_lo, log_r_hi)))
                    dx, dy = r * float(np.cos(theta)), r * float(np.sin(theta))
                    x1, y1 = x0 + dx, y0 + dy
                    if abs(x1) > 0.98 or abs(y1) > 0.98:
                        x1, y1 = x0 - dx, y0 - dy
                    x1 = float(np.clip(x1, -0.98, 0.98))
                    y1 = float(np.clip(y1, -0.98, 0.98))
                    min_sep = max(0.06, 0.75 * r_lo)
                    if (x1 - x0) ** 2 + (y1 - y0) ** 2 < min_sep**2:
                        step_s = max(0.14, r_lo)
                        x1 = x0 - step_s if x0 > 0.0 else x0 + step_s
                        y1 = y0 - step_s if y0 > 0.0 else y0 + step_s
                    vec[xy0] = float(np.clip(x1, -0.98, 0.98))
                    vec[xy0 + 1] = float(np.clip(y1, -0.98, 0.98))
                    wrong[b] = vec
                elif u < other_click_cutoff and len(self.click_pos) > 1:
                    x0, y0 = float(act_np[idx, xy0]), float(act_np[idx, xy0 + 1])
                    other_idx = int(self.click_pos[int(rng.integers(0, len(self.click_pos)))])
                    for _ in range(6):
                        ox, oy = float(act_np[other_idx, xy0]), float(act_np[other_idx, xy0 + 1])
                        if (ox - x0) ** 2 + (oy - y0) ** 2 >= 0.14**2:
                            break
                        other_idx = int(self.click_pos[int(rng.integers(0, len(self.click_pos)))])
                    wrong[b] = act_np[other_idx]
                else:
                    wrong[b] = _pick_cross(0, idx)

            elif atype == 1:  # TYPE: 40% shifted/boundary-mutated span, 40% random other span, 20% cross-type
                max_t = int(self.instr_tok_lens[idx])
                s0, e0 = int(self.span_starts[idx]), int(self.span_ends[idx])
                if u < 0.80 and max_t >= 2:
                    if u < 0.40 and s0 >= 1:
                        # Hard ±1..3 token boundary shift so D learns exact span start & end boundaries
                        mode = int(rng.integers(0, 3))
                        ds = int(rng.choice([-3, -2, -1, 1, 2, 3]))
                        de = int(rng.choice([-3, -2, -1, 1, 2, 3]))
                        if mode == 0:
                            ns = int(np.clip(s0 + ds, 1, max_t))
                            ne = max(ns, e0)
                        elif mode == 1:
                            ne = int(np.clip(e0 + de, 1, max_t))
                            ns = min(s0, ne)
                        else:
                            ns = int(np.clip(s0 + ds, 1, max_t))
                            ne = int(np.clip(e0 + ds, ns, max_t))
                        if ns == s0 and ne == e0:
                            ns = 1 if s0 > 1 else min(max_t, s0 + 1)
                            ne = max(ns, e0 if ns <= e0 else ns)
                    else:
                        # Random different valid span inside 1..max_t
                        ns, ne = s0, e0
                        for _ in range(8):
                            a = int(rng.integers(1, max_t + 1))
                            span_w = int(rng.integers(0, min(5, max_t - a + 1)))
                            ns, ne = a, a + span_w
                            if ns != s0 or ne != e0:
                                break
                        if ns == s0 and ne == e0:
                            ns = 1 if s0 > 1 else min(max_t, 2)
                            ne = ns
                    vec = wrong[b]
                    vec[1] = 1.0
                    vec[k0] = 1.0  # key = <NONE>
                    vec[s0_off + ns] = 1.0
                    vec[e0_off + ne] = 1.0
                else:
                    wrong[b] = _pick_cross(1, idx)

            elif atype == 2:  # SCROLL: 70% sign-flipped delta, 30% cross-type
                if u < 0.70:
                    vec = act_np[idx].copy()
                    dy = float(vec[sc0])
                    mag = max(0.30, abs(dy))
                    vec[sc0] = float(np.clip(-mag if dy >= 0.0 else mag, -1.0, 1.0))
                    wrong[b] = vec
                else:
                    wrong[b] = _pick_cross(2, idx)

            elif atype == 3:  # KEY: 70% different real key (1..5), 30% cross-type
                if u < 0.70:
                    kid = int(self.key_ids[idx])
                    alts = [k for k in range(1, SM_NUM_KEYS) if k != kid]
                    new_k = int(alts[int(rng.integers(0, len(alts)))])
                    vec = wrong[b]
                    vec[3] = 1.0
                    vec[k0 + new_k] = 1.0
                    vec[s0_off] = 1.0
                    vec[e0_off] = 1.0
                else:
                    wrong[b] = _pick_cross(3, idx)

            else:  # DONE (4) or WAIT (5): 100% cross-type
                wrong[b] = _pick_cross(atype, idx)

        return torch.from_numpy(wrong).contiguous()

    def _get_placeholder_real_image(self, bsz: int) -> torch.Tensor:
        """Return a minimal cached `[B, 1, 144, 144]` float16 placeholder satisfying HyperGAN contracts.

        - Floating-point 4D NCHW (`C=1`) with `144*144 = 20,736` elements/sample so HyperGAN's
          `preview_budget` (`per_sample * count > 65,536` for `count >= 4`) enables `image_only`
          mode (`4 MiB` image preview budget) without burning per-step PIL rendering or 47 MB H2D.
        - Pinned once when CUDA is already initialized so `move_tensors` skips `cudaHostAlloc`
          and transfers in ~0.2 ms.
        """
        use_pin = bool(torch.cuda.is_initialized())
        key = (bsz, use_pin)
        cached = self._placeholder_real_cache.get(key)
        if cached is not None:
            return cached
        if use_pin:
            try:
                t = torch.zeros((bsz, 1, 144, 144), dtype=torch.float16, pin_memory=True)
            except RuntimeError:
                t = torch.zeros((bsz, 1, 144, 144), dtype=torch.float16)
        else:
            t = torch.zeros((bsz, 1, 144, 144), dtype=torch.float16)
        self._placeholder_real_cache[key] = t
        return t

    def _render_real_batch(self, local_ids: torch.Tensor, global_ids: torch.Tensor) -> torch.Tensor:
        bsz = int(local_ids.shape[0])
        is_train_stream = self.sampling in {"random", "episode_stream"}
        if not self.include_real_image:
            dtype = torch.float32 if is_train_stream else torch.int64
            return global_ids.unsqueeze(-1).to(dtype=dtype).contiguous()
        if is_train_stream and self.render_real_limit is not None and self.render_real_limit <= 0:
            return self._get_placeholder_real_image(bsz)

        store = get_sm_metadata_store(self.root)
        lid_list = local_ids.tolist()
        limit = bsz
        if is_train_stream and self.render_real_limit is not None and self.render_real_limit > 0:
            limit = min(bsz, self.render_real_limit)

        small = np.empty((limit, 3, self.preview_height, self.preview_width), dtype=np.uint8)
        for i in range(limit):
            small[i] = store.get_gt_overlay_u8(self.split, lid_list[i], self.preview_width, self.preview_height)
        small_f = torch.from_numpy(small).to(torch.float32).div_(127.5).sub_(1.0)
        if limit == bsz:
            return small_f.contiguous()
        reps = (bsz + limit - 1) // limit
        return small_f.repeat(reps, 1, 1, 1)[:bsz].contiguous()

    def __call__(
        self,
        batch_size: int,
        *,
        generator: torch.Generator,
        rank: int = 0,
        world_size: int = 1,
    ) -> dict[str, torch.Tensor]:
        EvaluationDataExhausted, shard_slice = _import_hypergan_data_helpers()
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("SmHyperGANData batch_size must be a positive integer")
        local_slice = shard_slice(batch_size, rank, world_size)
        n_rows = len(self)

        if self.include_wrong_action and not 2 <= batch_size <= n_rows:
            raise ValueError(
                f"include_wrong_action requires 2 <= batch_size <= {n_rows}, got {batch_size}"
            )

        episode_reset: torch.Tensor | None = None
        episode_step: torch.Tensor | None = None
        episode_id: torch.Tensor | None = None
        if self.sampling == "random":
            pos = self._sample_random_batch_positions(batch_size, generator)
        elif self.sampling == "episode_stream":
            pos, episode_reset, episode_step, episode_id = self._sample_episode_stream_step(
                batch_size, generator
            )
        else:
            if self.cursor + batch_size > n_rows:
                raise EvaluationDataExhausted(
                    f"SmHyperGANData({self.split}) sequential evaluation exhausted: "
                    f"{self.cursor} of {n_rows} rows used, {batch_size} requested"
                )
            pos = torch.arange(self.cursor, self.cursor + batch_size, dtype=torch.int64)
        self.cursor += batch_size

        rows_sel = local_slice if local_slice is not None else slice(None)
        pos_local = pos[rows_sel]

        action = self.actions[pos_local].contiguous()
        row_id = self.global_row_ids[pos_local].contiguous()
        real = self._render_real_batch(self.local_row_ids[pos_local], row_id)

        batch: dict[str, torch.Tensor] = {
            "real": real,
            "action": action,
            "row_id": row_id,
        }
        if episode_reset is not None and episode_step is not None and episode_id is not None:
            batch["episode_reset"] = episode_reset[rows_sel].contiguous()
            batch["episode_step"] = episode_step[rows_sel].contiguous()
            batch["episode_id"] = episode_id[rows_sel].contiguous()
        if self.prev_actions is not None and self.prev_masks is not None:
            batch["prev_actions"] = self.prev_actions[pos_local].contiguous()
            batch["prev_mask"] = self.prev_masks[pos_local].contiguous()
        if self.include_wrong_action:
            if self.hard_negatives:
                batch["wrong_action"] = self._build_hard_wrong_actions(pos_local, generator)
            else:
                wrong_pos = torch.roll(pos, shifts=1, dims=0)[rows_sel]
                batch["wrong_action"] = self.actions[wrong_pos].contiguous()
        return batch

    def state_dict(self) -> dict[str, Any]:
        if self.sampling != "episode_stream":
            return {"cursor": int(self.cursor)}
        return {
            "cursor": int(self.cursor),
            "slot_ep": list(self._slot_ep),
            "slot_step": list(self._slot_step),
            "slot_instance": list(self._slot_instance),
            "next_instance_id": int(self._next_instance_id),
            "ep_queue": list(self._ep_queue),
            "ep_queue_pos": int(self._ep_queue_pos),
            "multi_queue": list(self._multi_queue),
            "multi_queue_pos": int(self._multi_queue_pos),
            "single_queue": list(self._single_queue),
            "single_queue_pos": int(self._single_queue_pos),
            "stream_epoch": int(self._stream_epoch),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.sampling != "episode_stream":
            if (
                not isinstance(state, dict)
                or set(state) != {"cursor"}
                or type(state["cursor"]) is not int
                or state["cursor"] < 0
                or (self.sampling == "sequential" and state["cursor"] > len(self))
            ):
                raise ValueError("Invalid SmHyperGANData cursor state")
            self.cursor = state["cursor"]
            return

        expected_keys = {
            "cursor",
            "slot_ep",
            "slot_step",
            "slot_instance",
            "next_instance_id",
            "ep_queue",
            "ep_queue_pos",
            "multi_queue",
            "multi_queue_pos",
            "single_queue",
            "single_queue_pos",
            "stream_epoch",
        }
        if not isinstance(state, dict) or set(state) != expected_keys:
            raise ValueError("Invalid SmHyperGANData episode_stream state keys")

        def _is_int(v: Any) -> bool:
            return type(v) is int

        def _is_int_list(v: Any) -> bool:
            return isinstance(v, list) and all(type(x) is int for x in v)

        cursor = state["cursor"]
        slot_ep = state["slot_ep"]
        slot_step = state["slot_step"]
        slot_instance = state["slot_instance"]
        next_instance_id = state["next_instance_id"]
        ep_queue = state["ep_queue"]
        ep_queue_pos = state["ep_queue_pos"]
        multi_queue = state["multi_queue"]
        multi_queue_pos = state["multi_queue_pos"]
        single_queue = state["single_queue"]
        single_queue_pos = state["single_queue_pos"]
        stream_epoch = state["stream_epoch"]

        if (
            not _is_int(cursor)
            or cursor < 0
            or not _is_int(next_instance_id)
            or next_instance_id < 1
            or not _is_int(stream_epoch)
            or stream_epoch < 0
            or not _is_int_list(slot_ep)
            or not _is_int_list(slot_step)
            or not _is_int_list(slot_instance)
            or not (len(slot_ep) == len(slot_step) == len(slot_instance))
            or not _is_int_list(ep_queue)
            or not _is_int(ep_queue_pos)
            or not (0 <= ep_queue_pos <= len(ep_queue))
            or not _is_int_list(multi_queue)
            or not _is_int(multi_queue_pos)
            or not (0 <= multi_queue_pos <= len(multi_queue))
            or not _is_int_list(single_queue)
            or not _is_int(single_queue_pos)
            or not (0 <= single_queue_pos <= len(single_queue))
        ):
            raise ValueError("Invalid SmHyperGANData episode_stream state values")

        n_eps = len(self._episodes)
        for ep, st, inst in zip(slot_ep, slot_step, slot_instance):
            if inst < 0:
                raise ValueError("Invalid SmHyperGANData episode_stream slot_instance")
            if ep == -1:
                if st != 0:
                    raise ValueError("Invalid SmHyperGANData episode_stream completed slot step")
            elif 0 <= ep < n_eps:
                if not (0 <= st < len(self._episodes[ep])):
                    raise ValueError("Invalid SmHyperGANData episode_stream slot_step out of bounds")
            else:
                raise ValueError("Invalid SmHyperGANData episode_stream slot_ep out of bounds")

        for q in (ep_queue, multi_queue, single_queue):
            if any(not (0 <= ep < n_eps) for ep in q):
                raise ValueError("Invalid SmHyperGANData episode_stream queue episode index")

        self.cursor = cursor
        self._slot_ep = list(slot_ep)
        self._slot_step = list(slot_step)
        self._slot_instance = list(slot_instance)
        self._next_instance_id = next_instance_id
        self._ep_queue = list(ep_queue)
        self._ep_queue_pos = ep_queue_pos
        self._multi_queue = list(multi_queue)
        self._multi_queue_pos = multi_queue_pos
        self._single_queue = list(single_queue)
        self._single_queue_pos = single_queue_pos
        self._stream_epoch = stream_epoch

    def resume_identity(self) -> dict[str, Any]:
        ident: dict[str, Any] = {
            "dataset": "SmHyperGANData",
            "steps_sha256": self.steps_sha256,
            "split": self.split,
            "sampling": self.sampling,
            "preview_width": self.preview_width,
            "preview_height": self.preview_height,
            "include_real_image": self.include_real_image,
            "include_wrong_action": self.include_wrong_action,
            "include_alt_modes": self.include_alt_modes,
            "source_filter": self.source_filter,
            "hard_negatives": self.hard_negatives,
            "balanced_sampling": self.balanced_sampling,
            "group_multimode_states": self.group_multimode_states,
            "deterministic_shuffle": self.deterministic_shuffle,
            "click_local_neg_prob": self.click_local_neg_prob,
            "click_local_r_min": self.click_local_r_min,
            "click_local_r_max": self.click_local_r_max,
            "balanced_cross_neg": self.balanced_cross_neg,
            "sample_count": len(self),
        }
        if self.sampling == "episode_stream":
            ident["min_episode_len"] = self.min_episode_len
            ident["multi_step_prob"] = self.multi_step_prob
            ident["stream_seed_offset"] = self.stream_seed_offset
            ident["episode_count"] = len(self._episodes)
        if self.history_len > 0:
            ident["history_len"] = self.history_len
        if self.anti_loop_neg_prob > 0.0:
            ident["anti_loop_neg_prob"] = self.anti_loop_neg_prob
        if self.num_action_types != SM_NUM_ACTION_TYPES:
            ident["num_action_types"] = self.num_action_types
        return ident
