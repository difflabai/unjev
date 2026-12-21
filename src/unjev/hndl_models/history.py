"""Compact Spatial-Action History Encoder & Rolling Buffer for Long-Horizon `FullRes-610` (Iter 5).

Encodes up to `H=4` prior actions `[a_{t-1}, a_{t-2}, a_{t-3}, a_{t-4}]` (in the exact `SM_ACTION_DIM=142`
codec) as `H` conditioning tokens `[B, H, D]` concatenated directly into the HNDL Transformer sequence:
  - Clicks carry the EXACT same 2D Fourier positional encoding (`2 + 4*F` dims in `[-1, +1]^2`) as
    `build_2d_rect_grid_features`, so attention binds prior clicks straight to exact `30x18` cells.
  - Typed actions pool `(span_start, span_end)` over `txt_tok` so the agent remembers WHICH instruction
    span it already typed without leaking any padded instruction tokens (`0.00e+00`).
  - `prev_mask = [False, ..., False]` (on `step_idx == 0` and all single-step benchmarks like
    `ScreenSpot-v2` / `GUIAct` / `UI-Vision` / `OmniAct`) guarantees bit-exact `0.00e+00` pad
    invariance and `0.00e+00` pad gradient, and `use_norm=False` keeps Pure-NoNorm `D` 100% zero-norm.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from unjev.sm_models.action_codec import (
    SM_NUM_ACTION_TYPES,
    SM_NUM_KEYS,
    SmAction,
    encode_sm_action_vector,
    sm_action_dim,
    split_sm_action_tensor,
)


def compute_2d_fourier_xy(xy: torch.Tensor, num_freqs: int = 8) -> torch.Tensor:
    """Compute exact 2D Fourier pos enc matching `build_2d_rect_grid_features` for arbitrary `xy[..., 2]`."""
    freqs = (2.0 ** torch.arange(int(num_freqs), device=xy.device, dtype=xy.dtype)) * math.pi
    x_ang = xy[..., 0:1] * freqs
    y_ang = xy[..., 1:2] * freqs
    return torch.cat(
        (xy, torch.sin(x_ang), torch.cos(x_ang), torch.sin(y_ang), torch.cos(y_ang)),
        dim=-1,
    )


def encode_prev_actions_list(
    prev_actions: Sequence[SmAction | dict[str, Any] | np.ndarray] | None,
    *,
    history_len: int = 4,
    num_action_types: int = SM_NUM_ACTION_TYPES,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `[a_{t-1}, ..., a_{t-H}]` into `(vecs[H, D_action] float32, mask[H] bool)`."""
    h = max(0, int(history_len))
    act_dim = sm_action_dim(num_action_types)
    vecs = np.zeros((h, act_dim), dtype=np.float32)
    mask = np.zeros((h,), dtype=np.bool_)
    if h == 0 or not prev_actions:
        return vecs, mask

    for i, item in enumerate(list(prev_actions)[:h]):
        if item is None:
            continue
        if isinstance(item, np.ndarray):
            arr = np.asarray(item, dtype=np.float32).reshape(-1)
            if arr.shape[0] != act_dim:
                raise ValueError(f"Expected prev_action dim {act_dim}, got {arr.shape[0]}")
            vecs[i] = arr
            mask[i] = True
        elif isinstance(item, SmAction):
            vecs[i] = encode_sm_action_vector(item, num_action_types=num_action_types)
            mask[i] = True
        elif isinstance(item, dict):
            vecs[i] = encode_sm_action_vector(SmAction.from_dict(item), num_action_types=num_action_types)
            mask[i] = True
        else:
            raise TypeError(f"Unsupported prev_action item type: {type(item).__name__}")
    return vecs, mask


def encode_prev_actions_from_rows(
    rows: Sequence[dict[str, Any]],
    *,
    history_len: int = 4,
    num_action_types: int = SM_NUM_ACTION_TYPES,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-encode `row.get('prev_actions')` across step records -> `(prev_actions[B, H, D], prev_mask[B, H])`."""
    bsz = len(rows)
    h = max(0, int(history_len))
    act_dim = sm_action_dim(num_action_types)
    if bsz == 0 or h == 0:
        return (
            torch.zeros((bsz, h, act_dim), device=device, dtype=dtype),
            torch.zeros((bsz, h), device=device, dtype=torch.bool),
        )
    vecs_all = np.zeros((bsz, h, act_dim), dtype=np.float32)
    mask_all = np.zeros((bsz, h), dtype=np.bool_)
    for b, rec in enumerate(rows):
        v, m = encode_prev_actions_list(
            rec.get("prev_actions"), history_len=h, num_action_types=num_action_types
        )
        vecs_all[b] = v
        mask_all[b] = m
    return (
        torch.from_numpy(vecs_all).to(device=device, dtype=dtype),
        torch.from_numpy(mask_all).to(device=device, dtype=torch.bool),
    )


class RollingActionHistoryBuffer:
    """Episode-scoped rolling buffer storing most-recent-first `[a_{t-1}, ..., a_{t-H}]`."""

    def __init__(self, history_len: int = 4, *, num_action_types: int = SM_NUM_ACTION_TYPES) -> None:
        self.history_len = max(0, int(history_len))
        self.num_action_types = int(num_action_types)
        self.action_dim = sm_action_dim(self.num_action_types)
        self._items: list[np.ndarray] = []

    def reset(self) -> None:
        self._items.clear()

    def push(self, action: SmAction | dict[str, Any] | np.ndarray | torch.Tensor) -> None:
        if self.history_len <= 0:
            return
        if isinstance(action, torch.Tensor):
            arr = action.detach().float().cpu().numpy().reshape(-1).astype(np.float32)
        elif isinstance(action, np.ndarray):
            arr = np.asarray(action, dtype=np.float32).reshape(-1)
        elif isinstance(action, SmAction):
            arr = encode_sm_action_vector(action, num_action_types=self.num_action_types)
        elif isinstance(action, dict):
            arr = encode_sm_action_vector(SmAction.from_dict(action), num_action_types=self.num_action_types)
        else:
            raise TypeError(f"Unsupported action type for history push: {type(action).__name__}")
        if arr.shape[0] != self.action_dim:
            raise ValueError(f"Expected action vector of dim {self.action_dim}, got {arr.shape[0]}")
        # Most-recent first: index 0 is a_{t-1}, index 1 is a_{t-2}, ...
        self._items.insert(0, arr.copy())
        if len(self._items) > self.history_len:
            del self._items[self.history_len :]

    def as_tensors(
        self,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        batch_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(prev_actions[B, H, D_action], prev_mask[B, H])` ready for `G` and `D`."""
        h = self.history_len
        vecs = np.zeros((h, self.action_dim), dtype=np.float32)
        mask = np.zeros((h,), dtype=np.bool_)
        for i, arr in enumerate(self._items[:h]):
            vecs[i] = arr
            mask[i] = True
        pa = torch.from_numpy(vecs).to(device=device, dtype=dtype).unsqueeze(0)
        pm = torch.from_numpy(mask).to(device=device, dtype=torch.bool).unsqueeze(0)
        if batch_size > 1:
            pa = pa.expand(int(batch_size), -1, -1).contiguous()
            pm = pm.expand(int(batch_size), -1).contiguous()
        return pa, pm


class ActionHistoryEncoder(nn.Module):
    """Encodes `H` prior actions `[B, H, 142|143]` into `[B, H, D]` tokens (zero-norm option for Pure-NoNorm D)."""

    def __init__(
        self,
        d_model: int,
        history_len: int = 4,
        num_pos_freqs: int = 8,
        use_norm: bool = True,
        emb_init_std: float = 0.2,
        num_action_types: int = SM_NUM_ACTION_TYPES,
    ) -> None:
        super().__init__()
        if history_len <= 0:
            raise ValueError(f"history_len must be > 0, got {history_len}")
        self.d_model = int(d_model)
        self.history_len = int(history_len)
        self.num_pos_freqs = int(num_pos_freqs)
        self.use_norm = bool(use_norm)
        self.num_action_types = int(num_action_types)
        self.action_dim = sm_action_dim(self.num_action_types)

        pos_dim = 2 + 4 * self.num_pos_freqs
        base_dim = self.num_action_types + pos_dim + 1 + SM_NUM_KEYS
        self.base_proj = nn.Linear(base_dim, self.d_model)
        self.span_proj = nn.Linear(2 * self.d_model, self.d_model)
        self.recency_emb = nn.Embedding(self.history_len, self.d_model)
        self.hist_type_emb = nn.Parameter(torch.empty(1, 1, self.d_model))
        self.out_ln = nn.LayerNorm(self.d_model) if self.use_norm else None

        nn.init.normal_(self.recency_emb.weight, mean=0.0, std=float(emb_init_std))
        nn.init.normal_(self.hist_type_emb, mean=0.0, std=float(emb_init_std))

    def forward(
        self,
        prev_actions: torch.Tensor | None,
        prev_mask: torch.Tensor | None,
        txt_tok: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = int(txt_tok.shape[0])
        h = self.history_len
        if prev_actions is None:
            zero_tok = torch.zeros((bsz, h, self.d_model), device=device, dtype=dtype)
            empty_mask = torch.zeros((bsz, h), device=device, dtype=torch.bool)
            return zero_tok, empty_mask

        if prev_actions.ndim != 3 or prev_actions.shape[1] != h or prev_actions.shape[2] != self.action_dim:
            raise ValueError(
                f"Expected prev_actions shape [B, {h}, {self.action_dim}], got {tuple(prev_actions.shape)}"
            )

        if prev_mask is None:
            # Treat non-zero rows as valid when mask is omitted
            prev_mask_b = prev_actions.detach().abs().sum(dim=-1) > 1e-6
            prev_mask_b = prev_mask_b.to(device=device, dtype=torch.bool)
        else:
            prev_mask_b = prev_mask.to(device=device, dtype=torch.bool)
            if prev_mask_b.shape != (bsz, h):
                raise ValueError(f"Expected prev_mask shape {(bsz, h)}, got {tuple(prev_mask_b.shape)}")

        mask_f = prev_mask_b.to(dtype=dtype)
        # Zero masked slots BEFORE unpacking so poisoned pad values leak exact 0.00e+00 forward & backward
        pa_clean = prev_actions.to(device=device, dtype=dtype) * mask_f.unsqueeze(-1)
        pa_flat = pa_clean.reshape(bsz * h, self.action_dim)
        p_type, xy, scroll, key, span_start, span_end = split_sm_action_tensor(pa_flat)

        p_type = p_type.view(bsz, h, self.num_action_types)
        xy = xy.view(bsz, h, 2)
        scroll = scroll.view(bsz, h, 1)
        key = key.view(bsz, h, SM_NUM_KEYS)
        span_start = span_start.view(bsz, h, -1)
        span_end = span_end.view(bsz, h, -1)

        p_click = p_type[..., 0:1]
        p_text = p_type[..., 1:2]
        p_scroll = p_type[..., 2:3]
        p_key = p_type[..., 3:4]

        xy_pe = compute_2d_fourier_xy(xy, num_freqs=self.num_pos_freqs) * p_click
        base_feat = torch.cat((p_type, xy_pe, scroll * p_scroll, key * p_key), dim=-1)

        # Span-pooled text tokens (txt_tok is already zeroed on padded instruction positions)
        s_tok = torch.bmm(span_start, txt_tok) * p_text
        e_tok = torch.bmm(span_end, txt_tok) * p_text
        span_feat = self.span_proj(torch.cat((s_tok, e_tok), dim=-1)) * p_text

        rec_idx = torch.arange(h, device=device, dtype=torch.long)
        tok = self.base_proj(base_feat) + span_feat + self.recency_emb(rec_idx).unsqueeze(0)
        if self.out_ln is not None:
            tok = self.out_ln(tok)
        tok = (tok + self.hist_type_emb.to(device=device, dtype=dtype)) * mask_f.unsqueeze(-1)
        return tok, prev_mask_b


__all__ = [
    "ActionHistoryEncoder",
    "RollingActionHistoryBuffer",
    "compute_2d_fourier_xy",
    "encode_prev_actions_from_rows",
    "encode_prev_actions_list",
]
