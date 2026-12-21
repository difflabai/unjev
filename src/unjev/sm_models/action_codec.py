"""Differentiable and interpretable action codec for unjev/sm & unjev/md (D_action = 142 [5-class] or 143 [6-class]).

Action vector layout (`float32`, length `N + 137` where `N = 5` legacy or `N = 6` with WAIT):
  [0:N]          p_type     {0: click, 1: type, 2: scroll, 3: key, 4: done[, 5: wait]}
  [N:N+2]        xy_out     click (x, y) in [-1, 1]^2 on canvas; 0 on non-click
  [N+2:N+3]      scroll_out scroll_dy in [-1, 1] (-1=up, +1=down); 0 on non-scroll
  [N+3:N+9]      key_out    {0: <NONE>, 1: enter, 2: tab, 3: escape, 4: backspace, 5: back}
  [N+9:N+73]     span_start instruction token pointer [64] (0=<NONE>, 1..63=instruction tokens)
  [N+73:N+137]   span_end   instruction token pointer [64] (0=<NONE>, 1..63=instruction tokens)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SM_ACTION_TYPES: tuple[str, ...] = ("click", "type", "scroll", "key", "done")
SM_ALL_ACTION_TYPES: tuple[str, ...] = ("click", "type", "scroll", "key", "done", "wait")
SM_ACTION_TYPE_TO_ID: dict[str, int] = {t: i for i, t in enumerate(SM_ACTION_TYPES)}
SM_ID_TO_ACTION_TYPE: dict[int, str] = {i: t for i, t in enumerate(SM_ACTION_TYPES)}
SM_ALL_ACTION_TYPE_TO_ID: dict[str, int] = {t: i for i, t in enumerate(SM_ALL_ACTION_TYPES)}
SM_ID_TO_ALL_ACTION_TYPE: dict[int, str] = {i: t for i, t in enumerate(SM_ALL_ACTION_TYPES)}
SM_NUM_ACTION_TYPES: int = len(SM_ACTION_TYPES)
SM_MAX_ACTION_TYPES: int = len(SM_ALL_ACTION_TYPES)

SM_KEYS: tuple[str, ...] = ("<NONE>", "enter", "tab", "escape", "backspace", "back")
SM_KEY_TO_ID: dict[str, int] = {k: i for i, k in enumerate(SM_KEYS)}
SM_ID_TO_KEY: dict[int, str] = {i: k for i, k in enumerate(SM_KEYS)}
SM_NUM_KEYS: int = len(SM_KEYS)

SM_SPAN_LEN: int = 64  # index 0 = <NONE>, 1..63 = instruction token slots
SM_NON_TYPE_DIM: int = 2 + 1 + SM_NUM_KEYS + 2 * SM_SPAN_LEN  # 137

SLICE_TYPE = slice(0, 5)
SLICE_XY = slice(5, 7)
SLICE_SCROLL = slice(7, 8)
SLICE_KEY = slice(8, 14)
SLICE_SPAN_START = slice(14, 78)
SLICE_SPAN_END = slice(78, 142)

SM_ACTION_DIM: int = SM_NUM_ACTION_TYPES + SM_NON_TYPE_DIM  # 142 (legacy 5-class)
SM_ACTION_DIM_6: int = SM_MAX_ACTION_TYPES + SM_NON_TYPE_DIM  # 143 (6-class with WAIT)
assert SM_ACTION_DIM == 142 and SM_ACTION_DIM_6 == 143


def sm_action_dim(num_action_types: int = SM_NUM_ACTION_TYPES) -> int:
    """Return total action vector length (`142` for 5-class, `143` for 6-class with WAIT)."""
    n = int(num_action_types)
    if n not in (SM_NUM_ACTION_TYPES, SM_MAX_ACTION_TYPES):
        raise ValueError(f"num_action_types must be 5 or 6, got {num_action_types}")
    return n + SM_NON_TYPE_DIM


def infer_num_action_types(action_dim: int) -> int:
    """Infer `num_action_types` (`5` or `6`) directly from action vector last dimension (`142` or `143`)."""
    n = int(action_dim) - SM_NON_TYPE_DIM
    if n not in (SM_NUM_ACTION_TYPES, SM_MAX_ACTION_TYPES):
        raise ValueError(
            f"Expected sm action dim in ({SM_ACTION_DIM}, {SM_ACTION_DIM_6}), got {action_dim}"
        )
    return n


def sm_action_slices(
    num_action_types: int = SM_NUM_ACTION_TYPES,
) -> tuple[slice, slice, slice, slice, slice, slice]:
    """Return `(type, xy, scroll, key, span_start, span_end)` slices for `num_action_types` in {5, 6}."""
    n = int(num_action_types)
    if n not in (SM_NUM_ACTION_TYPES, SM_MAX_ACTION_TYPES):
        raise ValueError(f"num_action_types must be 5 or 6, got {num_action_types}")
    xy0 = n
    sc0 = xy0 + 2
    k0 = sc0 + 1
    s0 = k0 + SM_NUM_KEYS
    e0 = s0 + SM_SPAN_LEN
    return (
        slice(0, n),
        slice(xy0, sc0),
        slice(sc0, k0),
        slice(k0, s0),
        slice(s0, e0),
        slice(e0, e0 + SM_SPAN_LEN),
    )


__all__ = [
    "SLICE_KEY",
    "SLICE_SCROLL",
    "SLICE_SPAN_END",
    "SLICE_SPAN_START",
    "SLICE_TYPE",
    "SLICE_XY",
    "SM_ACTION_DIM",
    "SM_ACTION_DIM_6",
    "SM_ACTION_TYPES",
    "SM_ACTION_TYPE_TO_ID",
    "SM_ALL_ACTION_TYPES",
    "SM_ALL_ACTION_TYPE_TO_ID",
    "SM_ID_TO_ACTION_TYPE",
    "SM_ID_TO_ALL_ACTION_TYPE",
    "SM_ID_TO_KEY",
    "SM_KEYS",
    "SM_KEY_TO_ID",
    "SM_MAX_ACTION_TYPES",
    "SM_NON_TYPE_DIM",
    "SM_NUM_ACTION_TYPES",
    "SM_NUM_KEYS",
    "SM_SPAN_LEN",
    "SmAction",
    "compose_sm_action_tensor",
    "decode_sm_action_batch",
    "decode_sm_action_objects",
    "decode_sm_action_vector",
    "encode_sm_action_tensor",
    "encode_sm_action_vector",
    "encode_sm_actions_batch",
    "format_sm_action_str",
    "infer_num_action_types",
    "sm_action_dim",
    "sm_action_slices",
    "split_sm_action_tensor",
]


def _resolve_span_decoder() -> Callable[[str, int, int], str] | None:
    try:
        from unjev.vlm.visual101m import decode_instruction_span

        return decode_instruction_span
    except Exception:
        return None


@dataclass
class SmAction:
    """Interpretable action object for unjev/sm."""

    type: str
    x: float = 0.0
    y: float = 0.0
    scroll_dy: float = 0.0
    key: str = ""
    span_start: int = 0
    span_end: int = 0
    text: str = ""

    def __post_init__(self) -> None:
        self.type = str(self.type).lower().strip()
        if self.type not in SM_ALL_ACTION_TYPE_TO_ID:
            raise ValueError(f"Unsupported sm action type: {self.type!r}")
        self.x = float(np.clip(float(self.x), 0.0, 1.0)) if self.type == "click" else 0.0
        self.y = float(np.clip(float(self.y), 0.0, 1.0)) if self.type == "click" else 0.0
        self.scroll_dy = float(np.clip(float(self.scroll_dy), -1.0, 1.0)) if self.type == "scroll" else 0.0
        if self.type == "key":
            k = str(self.key).lower().strip()
            if k not in SM_KEY_TO_ID or k == "<NONE>":
                k = "enter"
            self.key = k
        else:
            self.key = ""
        if self.type == "type":
            s0 = int(np.clip(int(self.span_start), 0, SM_SPAN_LEN - 1))
            s1 = int(np.clip(int(self.span_end), 0, SM_SPAN_LEN - 1))
            if s0 > 0 and s1 < s0:
                s1 = s0
            self.span_start = s0
            self.span_end = s1
            self.text = str(self.text or "")
        else:
            self.span_start = 0
            self.span_end = 0
            self.text = ""

    @property
    def type_id(self) -> int:
        return SM_ALL_ACTION_TYPE_TO_ID[self.type]

    @property
    def key_id(self) -> int:
        if self.type != "key":
            return 0
        return SM_KEY_TO_ID.get(self.key, 0)

    def canonical_str(self) -> str:
        if self.type == "click":
            return f"CLICK(x={self.x:.3f}, y={self.y:.3f})"
        if self.type == "type":
            if self.text:
                return f'TYPE(text="{self.text}", span=[{self.span_start},{self.span_end}])'
            return f"TYPE(span=[{self.span_start},{self.span_end}])"
        if self.type == "scroll":
            direction = "DOWN" if self.scroll_dy >= 0.0 else "UP"
            return f"SCROLL(dy={self.scroll_dy:+.2f} {direction})"
        if self.type == "key":
            return f"KEY({self.key})"
        if self.type == "wait":
            return "WAIT()"
        return "DONE()"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type_id"] = self.type_id
        d["key_id"] = self.key_id
        d["type_span"] = [self.span_start, self.span_end]
        d["canonical_str"] = self.canonical_str()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SmAction":
        atype = str(d.get("type", "done")).lower().strip()
        span = d.get("type_span")
        if span is not None and len(span) == 2:
            s0, s1 = int(span[0]), int(span[1])
        else:
            s0 = int(d.get("span_start", 0))
            s1 = int(d.get("span_end", 0))
        key_val = d.get("key", "")
        if not key_val and "key_id" in d and int(d["key_id"]) > 0:
            key_val = SM_ID_TO_KEY.get(int(d["key_id"]), "")
        return cls(
            type=atype,
            x=float(d.get("x", 0.0) or 0.0),
            y=float(d.get("y", 0.0) or 0.0),
            scroll_dy=float(d.get("scroll_dy", 0.0) or 0.0),
            key=str(key_val or ""),
            span_start=s0,
            span_end=s1,
            text=str(d.get("text", "") or ""),
        )


def encode_sm_action_vector(
    action: SmAction | dict[str, Any],
    *,
    num_action_types: int = SM_NUM_ACTION_TYPES,
) -> np.ndarray:
    """Encode a real `SmAction` (or dict) into a float32 `[142]` (5-class) or `[143]` (6-class) vector."""
    act = action if isinstance(action, SmAction) else SmAction.from_dict(action)
    n_types = int(num_action_types)
    dim = sm_action_dim(n_types)
    if act.type_id >= n_types:
        raise ValueError(
            f"Action type {act.type!r} (id={act.type_id}) requires num_action_types >= {act.type_id + 1}, "
            f"got num_action_types={n_types}"
        )
    _, sl_xy, sl_scr, sl_key, sl_s, sl_e = sm_action_slices(n_types)
    vec = np.zeros(dim, dtype=np.float32)
    vec[act.type_id] = 1.0
    if act.type == "click":
        vec[sl_xy.start] = 2.0 * act.x - 1.0
        vec[sl_xy.start + 1] = 2.0 * act.y - 1.0
    if act.type == "scroll":
        vec[sl_scr.start] = float(np.clip(act.scroll_dy, -1.0, 1.0))

    # Key slot: exact <NONE> one-hot on non-key actions
    if act.type == "key":
        vec[sl_key.start + act.key_id] = 1.0
    else:
        vec[sl_key.start] = 1.0

    # Span start & end slots: exact <NONE> (index 0) one-hot on non-type actions
    if act.type == "type":
        s0 = int(np.clip(act.span_start, 0, SM_SPAN_LEN - 1))
        s1 = int(np.clip(act.span_end, 0, SM_SPAN_LEN - 1))
        vec[sl_s.start + s0] = 1.0
        vec[sl_e.start + s1] = 1.0
    else:
        vec[sl_s.start] = 1.0
        vec[sl_e.start] = 1.0
    return vec


def encode_sm_action_tensor(
    action: SmAction | dict[str, Any],
    *,
    num_action_types: int = SM_NUM_ACTION_TYPES,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.as_tensor(
        encode_sm_action_vector(action, num_action_types=num_action_types),
        device=device,
        dtype=dtype,
    )


def encode_sm_actions_batch(
    actions: Sequence[SmAction | dict[str, Any]],
    *,
    num_action_types: int = SM_NUM_ACTION_TYPES,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    dim = sm_action_dim(num_action_types)
    vecs = [encode_sm_action_vector(a, num_action_types=num_action_types) for a in actions]
    if not vecs:
        return torch.empty((0, dim), device=device, dtype=dtype)
    return torch.as_tensor(np.stack(vecs, axis=0), device=device, dtype=dtype)


def split_sm_action_tensor(
    vec: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `[..., 142|143]` into `(p_type, xy_out, scroll_out, key_out, span_start, span_end)`."""
    n_types = infer_num_action_types(int(vec.shape[-1]))
    sl_type, sl_xy, sl_scr, sl_key, sl_s, sl_e = sm_action_slices(n_types)
    return (
        vec[..., sl_type],
        vec[..., sl_xy],
        vec[..., sl_scr],
        vec[..., sl_key],
        vec[..., sl_s],
        vec[..., sl_e],
    )


def compose_sm_action_tensor(
    type_logits: torch.Tensor,
    xy_raw: torch.Tensor,
    scroll_raw: torch.Tensor,
    key_logits: torch.Tensor,
    span_start_logits: torch.Tensor,
    span_end_logits: torch.Tensor,
    *,
    txt_mask: torch.Tensor | None = None,
    gate_unused: bool = True,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Assemble differentiable `[..., 142]` sm action vector with unused-head gating."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    inv_t = 1.0 / float(temperature)
    p_type = F.softmax(type_logits * inv_t, dim=-1)
    p_click = p_type[..., 0:1]
    p_text = p_type[..., 1:2]
    p_scroll = p_type[..., 2:3]
    p_key = p_type[..., 3:4]

    # Mask <NONE> (index 0) out of active key predictions so KEY always selects a real key (1..5)
    key_masked = key_logits.clone()
    key_masked[..., 0] = -1e4
    raw_key = F.softmax(key_masked * inv_t, dim=-1)

    # Mask invalid & <NONE> (index 0) positions out of active TYPE span predictions
    if txt_mask is not None:
        valid = txt_mask.to(device=span_start_logits.device, dtype=torch.bool).clone()
        if valid.ndim < span_start_logits.ndim:
            valid = valid.unsqueeze(-2).expand_as(span_start_logits)
        valid[..., 0] = False
        has_any = valid.any(dim=-1, keepdim=True)
        valid = torch.where(has_any, valid, torch.nn.functional.one_hot(torch.zeros_like(has_any.squeeze(-1), dtype=torch.long), num_classes=SM_SPAN_LEN).to(torch.bool))
        start_masked = span_start_logits.masked_fill(~valid, -1e4)
        end_masked = span_end_logits.masked_fill(~valid, -1e4)
    else:
        start_masked = span_start_logits.clone()
        end_masked = span_end_logits.clone()
        start_masked[..., 0] = -1e4
        end_masked[..., 0] = -1e4

    raw_start = F.softmax(start_masked * inv_t, dim=-1)
    raw_end = F.softmax(end_masked * inv_t, dim=-1)

    scroll_val = torch.tanh(scroll_raw)

    if gate_unused:
        xy_out = xy_raw * p_click
        scroll_out = scroll_val * p_scroll

        none_key = torch.zeros_like(raw_key)
        none_key[..., 0] = 1.0
        key_out = p_key * raw_key + (1.0 - p_key) * none_key

        none_span = torch.zeros_like(raw_start)
        none_span[..., 0] = 1.0
        span_start = p_text * raw_start + (1.0 - p_text) * none_span
        span_end = p_text * raw_end + (1.0 - p_text) * none_span
    else:
        xy_out = xy_raw
        scroll_out = scroll_val
        key_out = raw_key
        span_start = raw_start
        span_end = raw_end

    return torch.cat((p_type, xy_out, scroll_out, key_out, span_start, span_end), dim=-1)


def decode_sm_action_vector(
    vec: torch.Tensor | np.ndarray,
    *,
    instruction: str | None = None,
    txt_mask: torch.Tensor | np.ndarray | None = None,
    unscale_gated_xy: bool = True,
    span_decoder: Callable[[str, int, int], str] | None = None,
) -> SmAction:
    """Decode a real or generated `[142]` (5-class) or `[143]` (6-class) vector into an interpretable `SmAction`."""
    if isinstance(vec, torch.Tensor):
        arr = vec.detach().float().cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    n_types = infer_num_action_types(int(arr.shape[0]))
    sl_type, sl_xy, sl_scr, sl_key, sl_s, sl_e = sm_action_slices(n_types)

    p_type = arr[sl_type]
    type_id = int(np.argmax(p_type))
    atype = SM_ID_TO_ALL_ACTION_TYPE[type_id]

    if atype == "click":
        xy = arr[sl_xy].copy()
        if unscale_gated_xy:
            p_click = float(p_type[0])
            if 0.05 < p_click < 0.999:
                xy = xy / p_click
        xy = np.clip(xy, -1.0, 1.0)
        return SmAction(type="click", x=float(0.5 * (xy[0] + 1.0)), y=float(0.5 * (xy[1] + 1.0)))

    if atype == "scroll":
        dy = float(arr[sl_scr][0])
        if unscale_gated_xy:
            p_scr = float(p_type[2])
            if 0.05 < p_scr < 0.999:
                dy = dy / p_scr
        return SmAction(type="scroll", scroll_dy=float(np.clip(dy, -1.0, 1.0)))

    if atype == "key":
        kp = arr[sl_key]
        key_id = 1 + int(np.argmax(kp[1:]))
        return SmAction(type="key", key=SM_ID_TO_KEY[key_id])

    if atype == "type":
        raw_s = arr[sl_s].astype(np.float64).copy()
        raw_e = arr[sl_e].astype(np.float64).copy()
        ps = np.clip(raw_s, 0.0, None)
        pe = np.clip(raw_e, 0.0, None)
        valid = np.ones(SM_SPAN_LEN, dtype=bool)
        if txt_mask is not None:
            m = (
                txt_mask.detach().cpu().numpy().astype(bool).reshape(-1)
                if isinstance(txt_mask, torch.Tensor)
                else np.asarray(txt_mask, dtype=bool).reshape(-1)
            )
            valid &= m
            ps[~m] = 0.0
            pe[~m] = 0.0
        valid[0] = False
        ps[0] = 0.0
        pe[0] = 0.0
        # Pick (s, e) with 1 <= s <= e <= 63 maximizing ps[s] * pe[e] when positive scores exist;
        # for unbounded linear outputs where all valid start or end scores are <= 0, fall back to
        # additive argmax (raw_s[s] + raw_e[e]) over valid upper-triangular pairs (s <= e).
        joint = np.outer(ps[1:], pe[1:])
        upper = np.triu(joint)
        if float(upper.max()) > 0.0:
            flat_best = int(np.argmax(upper))
            s_off, e_off = divmod(flat_best, SM_SPAN_LEN - 1)
            s_idx, e_idx = s_off + 1, e_off + 1
        elif bool(valid[1:].any()):
            rs = np.where(valid[1:], raw_s[1:], -np.inf)
            re = np.where(valid[1:], raw_e[1:], -np.inf)
            sum_mat = rs[:, None] + re[None, :]
            tri_ok = np.triu(np.ones((SM_SPAN_LEN - 1, SM_SPAN_LEN - 1), dtype=bool))
            sum_mat = np.where(tri_ok, sum_mat, -np.inf)
            if np.isfinite(sum_mat).any():
                flat_best = int(np.argmax(sum_mat))
                s_off, e_off = divmod(flat_best, SM_SPAN_LEN - 1)
                s_idx, e_idx = s_off + 1, e_off + 1
            else:
                s_idx, e_idx = 0, 0
        else:
            s_idx, e_idx = 0, 0
        decoded_text = ""
        if instruction is not None and s_idx > 0 and e_idx >= s_idx:
            dec_fn = span_decoder if span_decoder is not None else _resolve_span_decoder()
            if dec_fn is not None:
                try:
                    decoded_text = str(dec_fn(instruction, s_idx, e_idx))
                except Exception:
                    decoded_text = ""
        return SmAction(type="type", span_start=s_idx, span_end=e_idx, text=decoded_text)

    if atype == "wait":
        return SmAction(type="wait")

    return SmAction(type="done")


def decode_sm_action_objects(
    batch: torch.Tensor | np.ndarray,
    *,
    instructions: Sequence[str | None] | None = None,
    txt_mask: torch.Tensor | np.ndarray | None = None,
    unscale_gated_xy: bool = True,
    span_decoder: Callable[[str, int, int], str] | None = None,
) -> list[SmAction]:
    if isinstance(batch, torch.Tensor):
        arr = batch.detach().float().cpu().numpy()
    else:
        arr = np.asarray(batch, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    m_arr = None
    if txt_mask is not None:
        m_arr = (
            txt_mask.detach().cpu().numpy()
            if isinstance(txt_mask, torch.Tensor)
            else np.asarray(txt_mask)
        )
        if m_arr.ndim == 1:
            m_arr = m_arr[None, :]
    dec_fn = span_decoder if span_decoder is not None else _resolve_span_decoder()
    out: list[SmAction] = []
    for i in range(arr.shape[0]):
        ins = instructions[i] if instructions is not None else None
        mi = m_arr[i] if m_arr is not None else None
        out.append(
            decode_sm_action_vector(
                arr[i],
                instruction=ins,
                txt_mask=mi,
                unscale_gated_xy=unscale_gated_xy,
                span_decoder=dec_fn,
            )
        )
    return out


def decode_sm_action_batch(
    batch: torch.Tensor | np.ndarray,
    *,
    instructions: Sequence[str | None] | None = None,
    txt_mask: torch.Tensor | np.ndarray | None = None,
    unscale_gated_xy: bool = True,
    span_decoder: Callable[[str, int, int], str] | None = None,
) -> list[dict[str, Any]]:
    return [
        a.to_dict()
        for a in decode_sm_action_objects(
            batch,
            instructions=instructions,
            txt_mask=txt_mask,
            unscale_gated_xy=unscale_gated_xy,
            span_decoder=span_decoder,
        )
    ]


def format_sm_action_str(action: SmAction | dict[str, Any]) -> str:
    act = action if isinstance(action, SmAction) else SmAction.from_dict(action)
    return act.canonical_str()
