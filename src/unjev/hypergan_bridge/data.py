"""HyperGAN-compatible dataset adapter for MineOS (data/unjev/xs).

Implements all HyperGAN data & evaluation worker contracts (#14):
- Strictly batched `torch.Tensor` outputs (`real`, `action`, `wrong_action`, `row_id`).
- `batch["real"]` holds `[B, 3, preview_size, preview_size]` GT screenshot+action-overlay
  RGB images in `[-1, 1]` during training (enabling HyperGAN's 4.19M-element image preview
  budget for live Observatory visualization), while `[[losses]]` bind `real = "batch.action"`.
- `batch["row_id"]` uses `unjev.vlm.cache_lookup.encode_row_id(split, local_idx)` so ONE
  `[networks.jev_features]` component (`split = "auto"`) serves train, val, and holdout.
- `resume_identity()`, `state_dict()`, `load_state_dict()`, and `EvaluationDataExhausted`
  on sequential wrap match HyperGAN's checkpoint and `metric_evaluation_worker` contracts.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from unjev.data.integrity import sha256_file
from unjev.env.renderer import pil_to_hypergan_tensor, render_action_overlay
from unjev.env.schema import (
    CHAR_VOCAB_SIZE,
    MAX_TEXT_LEN,
    Action,
    ValidAction,
    encode_action_vector,
    encode_text_chars,
    encode_text_vocab,
)
from unjev.vlm.cache_lookup import decode_row_id, encode_row_id


class _StepMetadataStore:
    """Process-level singleton holding step JSONL records + bounded GT overlay cache."""

    def __init__(self, root_dir: Path, max_overlay_cache: int = 12000) -> None:
        self.root_dir = root_dir.resolve()
        self.max_overlay_cache = int(max_overlay_cache)
        self._lock = threading.Lock()
        self._splits: dict[str, tuple[list[dict[str, Any]], dict[int, dict[str, Any]], str]] = {}
        self._overlay_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()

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
                raise FileNotFoundError(f"Missing MineOS steps file: {step_path}")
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
        split, local_idx = decode_row_id(int(global_row_id))
        _, by_id, _ = self.get_split(split)
        return by_id[local_idx]

    def get_pil_image(self, global_row_id: int) -> Image.Image:
        rec = self.get_record_by_global_id(global_row_id)
        with Image.open(self.root_dir / rec["image_path"]) as im:
            return im.convert("RGB")

    def get_gt_overlay_u8(self, split: str, local_idx: int, preview_size: int) -> np.ndarray:
        """Return cached `[3, preview_size, preview_size]` uint8 GT overlay image."""
        key = (split, int(local_idx), int(preview_size))
        with self._lock:
            hit = self._overlay_cache.get(key)
            if hit is not None:
                self._overlay_cache.move_to_end(key)
                return hit

        _, by_id, _ = self.get_split(split)
        rec = by_id[int(local_idx)]
        with Image.open(self.root_dir / rec["image_path"]) as im:
            base = im.convert("RGB")
        gt_action = Action.from_dict(rec["action"])
        valids = [ValidAction.from_dict(v) for v in rec["valid_actions"]]
        overlay = render_action_overlay(
            base,
            instruction=rec["instruction"],
            pred_action=gt_action,
            valid_actions=valids,
            output_size=int(preview_size),
        )
        chw_u8 = np.transpose(np.asarray(overlay, dtype=np.uint8), (2, 0, 1)).copy()

        with self._lock:
            self._overlay_cache[key] = chw_u8
            self._overlay_cache.move_to_end(key)
            while len(self._overlay_cache) > self.max_overlay_cache:
                self._overlay_cache.popitem(last=False)
        return chw_u8


_METADATA_STORES: dict[str, _StepMetadataStore] = {}
_METADATA_LOCK = threading.Lock()


def get_step_metadata_store(root_dir: str | Path) -> _StepMetadataStore:
    """Return process-level singleton metadata store for a MineOS dataset root."""
    resolved = str(Path(root_dir).expanduser().resolve())
    with _METADATA_LOCK:
        store = _METADATA_STORES.get(resolved)
        if store is None:
            store = _StepMetadataStore(Path(resolved))
            _METADATA_STORES[resolved] = store
        return store


def clear_metadata_stores() -> None:
    """Clear singleton stores (for unit tests)."""
    with _METADATA_LOCK:
        _METADATA_STORES.clear()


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


class MineOSHyperGANData:
    """HyperGAN data loader emitting strictly batched `torch.Tensor` fields for MineOS."""

    def __init__(
        self,
        root: str | Path = "data/unjev/xs",
        split: str = "train",
        sampling: str = "random",
        text_head: str = "char",
        preview_size: int = 256,
        include_real_image: bool = True,
        include_wrong_action: bool = True,
        include_alt_modes: bool = True,
        render_real_limit: int | None = 8,
        holdout_bucket: str | None = None,
        hard_negatives: bool = True,
        balanced_sampling: bool = True,
        group_multimode_states: bool = True,
        type_target_prob: float = 0.29,
    ) -> None:
        if split not in {"train", "val", "test_holdout"}:
            raise ValueError(f"split must be 'train', 'val', or 'test_holdout', got {split!r}")
        if sampling not in {"random", "sequential"}:
            raise ValueError(f"sampling must be 'random' or 'sequential', got {sampling!r}")
        if text_head not in {"char", "vocab"}:
            raise ValueError(f"text_head must be 'char' or 'vocab', got {text_head!r}")

        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        self.sampling = str(sampling)
        self.text_head = str(text_head)
        self.preview_size = int(preview_size)
        self.include_real_image = bool(include_real_image)
        self.include_wrong_action = bool(include_wrong_action)
        self.include_alt_modes = bool(include_alt_modes)
        self.render_real_limit = None if render_real_limit is None else int(render_real_limit)
        self.holdout_bucket = holdout_bucket
        self.hard_negatives = bool(hard_negatives)
        self.balanced_sampling = bool(balanced_sampling) and self.sampling == "random"
        self.group_multimode_states = (
            bool(group_multimode_states) and self.sampling == "random" and self.include_alt_modes
        )
        self.type_target_prob = float(type_target_prob)

        store = get_step_metadata_store(self.root)
        all_rows, _, step_sha = store.get_split(self.split)
        self.steps_sha256 = step_sha

        rows = all_rows
        if not self.include_alt_modes:
            rows = [r for r in rows if not r.get("is_alt_mode", False)]
        if self.holdout_bucket is not None:
            rows = [r for r in rows if r.get("holdout_bucket") == self.holdout_bucket]
        if not rows:
            raise ValueError(f"No rows found for split={self.split!r}, bucket={self.holdout_bucket!r} in {self.root}")

        self.local_row_ids = torch.tensor([int(r["row_id"]) for r in rows], dtype=torch.int64)
        self.global_row_ids = torch.tensor(
            [encode_row_id(self.split, int(r["row_id"])) for r in rows], dtype=torch.int64
        )
        # Precompute action vectors once in RAM (~12 MB for 10.3k x 301 float32)
        act_objs = [Action.from_dict(r["action"]) for r in rows]
        act_vecs = np.stack(
            [encode_action_vector(a, text_head=self.text_head) for a in act_objs],
            axis=0,
        )
        self.actions = torch.from_numpy(act_vecs).contiguous()

        # Precompute label-only metadata for fast hard-negative construction (zero simulator oracle)
        self.action_types = np.array([int(a.type_id) for a in act_objs], dtype=np.int64)
        self.text_strings = [str(a.text or "") for a in act_objs]
        self.text_vocab_ids = np.array(
            [encode_text_vocab(a.text) if a.type == "type" else 0 for a in act_objs], dtype=np.int64
        )
        self.char_id_rows = np.zeros((len(rows), MAX_TEXT_LEN), dtype=np.int64)
        self.text_lengths = np.zeros(len(rows), dtype=np.int64)
        for idx, a in enumerate(act_objs):
            if a.type == "type":
                cids = encode_text_chars(a.text)
                self.char_id_rows[idx] = cids
                self.text_lengths[idx] = int(sum(1 for c in cids if c > 0))

        self.click_pos = np.flatnonzero(self.action_types == 0)
        self.type_pos = np.flatnonzero(self.action_types == 1)
        self.done_pos = np.flatnonzero(self.action_types == 2)
        self.non_click_pos = np.flatnonzero(self.action_types != 0)
        self.non_type_pos = np.flatnonzero(self.action_types != 1)
        self.non_done_pos = np.flatnonzero(self.action_types != 2)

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
                atype_name = str(r["action"]["type"])
                fam_name = str(r.get("task_family", ""))
                state_buckets.append((atype_name, fam_name))
            state_groups[sid].append(idx)
            row_to_state[idx] = sid

        self.state_groups = state_groups
        self.row_to_state = row_to_state
        self.state_probs = self._compute_state_sampling_probs(state_groups, state_buckets)

        # Numeric mismatch grouping key (used as fallback when hard_negatives=False)
        fam_map: dict[str, int] = {}
        keys: list[int] = []
        for r in rows:
            fam = str(r.get("task_family", ""))
            if fam not in fam_map:
                fam_map[fam] = len(fam_map)
            atype_id = int(r["action"]["type_id"])
            keys.append(atype_id * 1000 + fam_map[fam] * 10 + (int(r["row_id"]) % 10))
        self.mismatch_keys = torch.tensor(keys, dtype=torch.int64)
        self.cursor = 0

    def _compute_state_sampling_probs(
        self,
        state_groups: list[list[int]],
        state_buckets: list[tuple[str, str]],
    ) -> torch.Tensor:
        """Compute per-unique-state sampling probabilities achieving balanced action/family row shares."""
        n_states = len(state_groups)
        if not self.balanced_sampling or n_states == 0:
            return torch.full((n_states,), 1.0 / max(1, n_states), dtype=torch.float64)

        # Desired row shares (after multi-mode expansion) across action types and task families.
        # TYPE gets `type_target_prob` (~29%), split equally across typing families; CLICK gets ~56%; DONE ~15%.
        type_fams = sorted({fam for at, fam in state_buckets if at == "type"})
        per_type_fam = self.type_target_prob / max(1, len(type_fams))
        remaining = max(0.05, 1.0 - self.type_target_prob)
        done_share = min(0.15, remaining * 0.25)
        click_total = max(0.05, remaining - done_share)

        click_fam_weights = {
            "minesweeper_clear": 0.41 * click_total,
            "settings_multitarget": 0.19 * click_total,
            "click_then_type": 0.20 * click_total,
            "dialog_workflow": 0.20 * click_total,
        }

        def bucket_id(at: str, fam: str) -> str:
            if at == "type":
                return f"type:{fam}"
            if at == "done":
                return "done:all"
            if fam in click_fam_weights:
                return f"click:{fam}"
            return f"click:other:{fam}"

        def bucket_target(bid: str) -> float:
            if bid.startswith("type:"):
                return per_type_fam
            if bid == "done:all":
                return done_share
            if bid.startswith("click:"):
                fam = bid[len("click:") :]
                return click_fam_weights.get(fam, 0.10 * click_total)
            return 0.05

        # Count effective rows emitted per bucket so expected row share after group expansion equals target.
        bucket_row_mass: dict[str, float] = {}
        state_bids: list[str] = []
        state_masses: list[float] = []
        for grp, (at, fam) in zip(state_groups, state_buckets):
            bid = bucket_id(at, fam)
            mass = float(len(grp) if self.group_multimode_states else 1)
            state_bids.append(bid)
            state_masses.append(mass)
            bucket_row_mass[bid] = bucket_row_mass.get(bid, 0.0) + mass

        weights = np.empty(n_states, dtype=np.float64)
        for sid, bid in enumerate(state_bids):
            weights[sid] = bucket_target(bid) / max(1.0, bucket_row_mass[bid])
        total = float(weights.sum())
        if total <= 0.0 or not np.isfinite(total):
            weights.fill(1.0 / n_states)
        else:
            weights /= total
        return torch.from_numpy(weights)

    def _sample_random_batch_positions(
        self, batch_size: int, generator: torch.Generator
    ) -> torch.Tensor:
        """Sample batch positions with balanced family/type weights and multi-mode state grouping."""
        n_rows = len(self)
        if not self.balanced_sampling and not self.group_multimode_states:
            if self.include_wrong_action and batch_size <= n_rows:
                return torch.randperm(n_rows, device=generator.device, generator=generator)[:batch_size].cpu()
            return torch.randint(n_rows, (batch_size,), device=generator.device, generator=generator).cpu()

        # Draw on CPU for lightweight multinomial + grouping (deterministic under generator seed)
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

        # Ensure first preview slots (up to 8) are distinct states so Observatory strips never repeat a board,
        # while the full batch retains all grouped multi-mode sibling pairs/triplets (K_c = 1.0).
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
        """Construct strictly label-only hard same-type & cross-type wrong_action negatives."""
        bsz = int(pos_local.shape[0])
        seed = int(torch.randint(0, 2**31 - 1, (1,), device=generator.device, generator=generator).item())
        rng = np.random.default_rng(seed)

        pos_np = pos_local.cpu().numpy()
        act_np = self.actions.numpy()
        wrong = np.zeros((bsz, self.actions.shape[1]), dtype=np.float32)

        def _pick_cross(pool: np.ndarray, fallback_idx: int) -> np.ndarray:
            if len(pool) > 0:
                return act_np[int(pool[int(rng.integers(0, len(pool)))])]
            return act_np[(fallback_idx + 1) % len(act_np)]

        for b in range(bsz):
            idx = int(pos_np[b])
            atype = int(self.action_types[idx])
            u = float(rng.random())

            if atype == 1:  # TYPE
                if self.text_head == "char":
                    if u < 0.40 and len(self.type_pos) > 1:
                        real_txt = self.text_strings[idx]
                        other_idx = int(self.type_pos[int(rng.integers(0, len(self.type_pos)))])
                        for _ in range(8):
                            if self.text_strings[other_idx] != real_txt:
                                break
                            other_idx = int(self.type_pos[int(rng.integers(0, len(self.type_pos)))])
                        if self.text_strings[other_idx] != real_txt:
                            wrong[b] = act_np[other_idx]
                            continue
                        # Fall through to char mutation if dataset has only 1 unique word
                    if u < 0.80:
                        # 1-2 char-mutated real word (substitution and/or +/-1 length edit)
                        orig_cids = self.char_id_rows[idx]
                        cids = orig_cids.copy()
                        length = int(self.text_lengths[idx])
                        n_edits = 1 if float(rng.random()) < 0.5 else 2
                        for _ in range(n_edits):
                            edit_u = float(rng.random())
                            if edit_u < 0.70 and length >= 1:
                                slot = int(rng.integers(0, length))
                                old_c = int(cids[slot])
                                new_c = int(rng.integers(1, CHAR_VOCAB_SIZE))
                                if new_c == old_c:
                                    new_c = (old_c % (CHAR_VOCAB_SIZE - 1)) + 1
                                cids[slot] = new_c
                            elif edit_u < 0.85 and length >= 2:
                                cids[length - 1] = 0
                                length -= 1
                            elif length < MAX_TEXT_LEN:
                                cids[length] = int(rng.integers(1, CHAR_VOCAB_SIZE))
                                length += 1
                            elif length >= 1:
                                slot = int(rng.integers(0, length))
                                cids[slot] = (int(cids[slot]) % (CHAR_VOCAB_SIZE - 1)) + 1
                        if np.array_equal(cids, orig_cids):
                            old_c = int(cids[0])
                            cids[0] = (old_c % (CHAR_VOCAB_SIZE - 1)) + 1
                        vec = wrong[b]
                        vec[1] = 1.0
                        slots = vec[5:].reshape(MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
                        for s in range(MAX_TEXT_LEN):
                            slots[s, int(cids[s])] = 1.0
                    else:
                        wrong[b] = _pick_cross(self.non_type_pos, idx)
                else:  # vocab mode: 80% different real TYPE word + 20% cross-type
                    if u < 0.80 and len(self.type_pos) > 1:
                        real_vid = int(self.text_vocab_ids[idx])
                        other_idx = int(self.type_pos[int(rng.integers(0, len(self.type_pos)))])
                        for _ in range(8):
                            if int(self.text_vocab_ids[other_idx]) != real_vid:
                                break
                            other_idx = int(self.type_pos[int(rng.integers(0, len(self.type_pos)))])
                        if int(self.text_vocab_ids[other_idx]) != real_vid:
                            wrong[b] = act_np[other_idx]
                        else:
                            # Synthetic different vocab ID if only 1 unique word exists in tiny test split
                            vec = wrong[b]
                            vec[1] = 1.0
                            alt_vid = (real_vid % (self.actions.shape[1] - 6)) + 1
                            vec[5 + alt_vid] = 1.0
                    else:
                        wrong[b] = _pick_cross(self.non_type_pos, idx)

            elif atype == 0:  # CLICK
                if u < 0.40:
                    # Spatially-perturbed CLICK shifted away by r in [0.20, 0.50] inside [-1, 1]^2
                    vec = act_np[idx].copy()
                    x0, y0 = float(vec[3]), float(vec[4])
                    theta = float(rng.uniform(0.0, 2.0 * np.pi))
                    r = float(rng.uniform(0.20, 0.50))
                    dx, dy = r * float(np.cos(theta)), r * float(np.sin(theta))
                    x1, y1 = x0 + dx, y0 + dy
                    if abs(x1) > 0.95 or abs(y1) > 0.95:
                        x1, y1 = x0 - dx, y0 - dy
                    x1 = float(np.clip(x1, -0.95, 0.95))
                    y1 = float(np.clip(y1, -0.95, 0.95))
                    if (x1 - x0) ** 2 + (y1 - y0) ** 2 < 0.15**2:
                        x1 = x0 - 0.30 if x0 > 0.0 else x0 + 0.30
                        y1 = y0 - 0.25 if y0 > 0.0 else y0 + 0.25
                    vec[3] = float(np.clip(x1, -0.95, 0.95))
                    vec[4] = float(np.clip(y1, -0.95, 0.95))
                    wrong[b] = vec
                elif u < 0.70 and len(self.click_pos) > 1:
                    # Other-row CLICK (prefer coordinates at least 0.15 away in [-1, 1]^2)
                    x0, y0 = float(act_np[idx, 3]), float(act_np[idx, 4])
                    other_idx = int(self.click_pos[int(rng.integers(0, len(self.click_pos)))])
                    for _ in range(6):
                        ox, oy = float(act_np[other_idx, 3]), float(act_np[other_idx, 4])
                        if (ox - x0) ** 2 + (oy - y0) ** 2 >= 0.15**2:
                            break
                        other_idx = int(self.click_pos[int(rng.integers(0, len(self.click_pos)))])
                    wrong[b] = act_np[other_idx]
                else:
                    wrong[b] = _pick_cross(self.non_click_pos, idx)

            else:  # DONE: 100% cross-type
                wrong[b] = _pick_cross(self.non_done_pos, idx)

        return torch.from_numpy(wrong).contiguous()

    def __len__(self) -> int:
        return int(self.global_row_ids.shape[0])

    @staticmethod
    def _derangement(keys: torch.Tensor) -> torch.Tensor:
        bsz = int(keys.shape[0])
        if bsz <= 1:
            raise ValueError("include_wrong_action requires batch_size >= 2")
        order = torch.argsort(keys, stable=True)
        shifted = torch.roll(order, shifts=bsz // 2, dims=0)
        perm = torch.empty(bsz, dtype=torch.int64)
        perm[order] = shifted
        return perm

    def _render_real_batch(self, local_ids: torch.Tensor, global_ids: torch.Tensor) -> torch.Tensor:
        bsz = int(local_ids.shape[0])
        if not self.include_real_image:
            # Evaluation worker passes batch["real"] as `reference`; carry global row_ids cleanly with 0 image I/O.
            return global_ids.unsqueeze(-1).to(dtype=torch.int64).contiguous()

        store = get_step_metadata_store(self.root)
        lid_list = local_ids.tolist()
        limit = bsz
        if self.sampling == "random" and self.render_real_limit is not None and self.render_real_limit > 0:
            limit = min(bsz, self.render_real_limit)

        small = np.empty((limit, 3, self.preview_size, self.preview_size), dtype=np.uint8)
        for i in range(limit):
            small[i] = store.get_gt_overlay_u8(self.split, lid_list[i], self.preview_size)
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
            raise ValueError("MineOSHyperGANData batch_size must be a positive integer")
        local_slice = shard_slice(batch_size, rank, world_size)
        n_rows = len(self)

        if self.include_wrong_action and not 2 <= batch_size <= n_rows:
            raise ValueError(
                f"include_wrong_action requires 2 <= batch_size <= {n_rows}, got {batch_size}"
            )

        if self.sampling == "random":
            pos = self._sample_random_batch_positions(batch_size, generator)
        else:
            if self.cursor + batch_size > n_rows:
                raise EvaluationDataExhausted(
                    f"MineOSHyperGANData({self.split}) sequential evaluation exhausted: "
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
        if self.include_wrong_action:
            if self.hard_negatives:
                batch["wrong_action"] = self._build_hard_wrong_actions(pos_local, generator)
            else:
                perm = self._derangement(self.mismatch_keys[pos])
                wrong_pos = pos[perm][rows_sel]
                batch["wrong_action"] = self.actions[wrong_pos].contiguous()
        return batch

    def state_dict(self) -> dict[str, int]:
        return {"cursor": int(self.cursor)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or set(state) != {"cursor"}
            or type(state["cursor"]) is not int
            or state["cursor"] < 0
            or (self.sampling == "sequential" and state["cursor"] > len(self))
        ):
            raise ValueError("Invalid MineOSHyperGANData cursor state")
        self.cursor = state["cursor"]

    def resume_identity(self) -> dict[str, Any]:
        return {
            "dataset": "MineOSHyperGANData",
            "steps_sha256": self.steps_sha256,
            "split": self.split,
            "sampling": self.sampling,
            "text_head": self.text_head,
            "preview_size": self.preview_size,
            "include_real_image": self.include_real_image,
            "include_wrong_action": self.include_wrong_action,
            "include_alt_modes": self.include_alt_modes,
            "holdout_bucket": self.holdout_bucket,
            "hard_negatives": self.hard_negatives,
            "balanced_sampling": self.balanced_sampling,
            "group_multimode_states": self.group_multimode_states,
            "type_target_prob": self.type_target_prob,
            "sample_count": len(self),
        }
