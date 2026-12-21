"""Differentiable and interpretable action codecs for ParticleGAN (unjev)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from unjev.env.schema import (
    ACTION_DIM_CHAR,
    ACTION_DIM_VOCAB,
    ACTION_TYPES,
    ACTION_TYPE_TO_ID,
    CHAR_TO_ID,
    CHAR_VOCAB,
    CHAR_VOCAB_SIZE,
    ID_TO_ACTION_TYPE,
    ID_TO_CHAR,
    ID_TO_WORD,
    MAX_TEXT_LEN,
    WORD_TO_ID,
    WORD_VOCAB,
    WORD_VOCAB_SIZE,
    Action,
    decode_action_vector,
    decode_text_chars,
    decode_text_vocab,
    encode_action_vector,
    encode_text_chars,
    encode_text_vocab,
)

__all__ = [
    "ACTION_DIM_CHAR",
    "ACTION_DIM_VOCAB",
    "ACTION_TYPES",
    "ACTION_TYPE_TO_ID",
    "CHAR_TO_ID",
    "CHAR_VOCAB",
    "CHAR_VOCAB_SIZE",
    "ID_TO_ACTION_TYPE",
    "ID_TO_CHAR",
    "ID_TO_WORD",
    "MAX_TEXT_LEN",
    "WORD_TO_ID",
    "WORD_VOCAB",
    "WORD_VOCAB_SIZE",
    "Action",
    "action_dim_for_head",
    "compose_action_tensor",
    "decode_action_batch",
    "decode_action_objects",
    "decode_action_tensor",
    "encode_action_tensor",
    "encode_actions_batch",
    "format_action_str",
    "split_action_tensor",
]


def action_dim_for_head(text_head: str = "char") -> int:
    """Return total flattened action vector dimension for the selected text head."""
    if text_head == "char":
        return ACTION_DIM_CHAR
    if text_head == "vocab":
        return ACTION_DIM_VOCAB
    raise ValueError(f"Unsupported text_head={text_head!r}; expected 'char' or 'vocab'")


def split_action_tensor(
    action: torch.Tensor,
    text_head: str = "char",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a differentiable action tensor `[..., D_action]` into `(p_type, xy, text_probs)`.

    - `p_type`: `[..., 3]` probabilities over `{click, type, done}`
    - `xy`: `[..., 2]` click coordinates in `[-1, 1]^2` (gated to `[0, 0]` on non-click)
    - `text_probs`: `[..., 8, 37]` (char head) or `[..., 65]` (vocab head)
    """
    expected = action_dim_for_head(text_head)
    if action.shape[-1] != expected:
        raise ValueError(f"Expected action last dim {expected} for text_head={text_head!r}, got {action.shape[-1]}")
    p_type = action[..., 0:3]
    xy = action[..., 3:5]
    if text_head == "char":
        text_probs = action[..., 5:].reshape(*action.shape[:-1], MAX_TEXT_LEN, CHAR_VOCAB_SIZE)
    else:
        text_probs = action[..., 5:]
    return p_type, xy, text_probs


def compose_action_tensor(
    type_logits: torch.Tensor,
    xy_raw: torch.Tensor,
    text_logits: torch.Tensor,
    *,
    text_head: str = "char",
    gate_unused: bool = True,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compose differentiable simplex + continuous action vector `[..., D_action]`.

    Matches `unjev.env.schema.encode_action_vector` so unused heads stay canonical
    (`xy = [0, 0]` on non-CLICK, `<PAD>` / `<NONE>` one-hot on non-TYPE) while
    preserving smooth gradients through every active branch.
    """
    inv_tau = 1.0 / float(temperature)
    p_type = F.softmax(type_logits * inv_tau, dim=-1)
    p_click = p_type[..., 0:1]
    p_text = p_type[..., 1:2]

    xy_out = p_click * xy_raw if gate_unused else xy_raw

    if text_head == "char":
        if text_logits.shape[-2:] != (MAX_TEXT_LEN, CHAR_VOCAB_SIZE):
            raise ValueError(
                f"Expected char text_logits shape [..., {MAX_TEXT_LEN}, {CHAR_VOCAB_SIZE}], "
                f"got {tuple(text_logits.shape)}"
            )
        raw_probs = F.softmax(text_logits * inv_tau, dim=-1)
        if gate_unused:
            pad_onehot = torch.zeros(CHAR_VOCAB_SIZE, device=raw_probs.device, dtype=raw_probs.dtype)
            pad_onehot[0] = 1.0
            view_shape = (1,) * (raw_probs.ndim - 1) + (CHAR_VOCAB_SIZE,)
            pad_onehot = pad_onehot.view(view_shape)
            p_text_exp = p_text.unsqueeze(-1)
            text_probs = p_text_exp * raw_probs + (1.0 - p_text_exp) * pad_onehot
        else:
            text_probs = raw_probs
        text_flat = text_probs.reshape(*p_type.shape[:-1], MAX_TEXT_LEN * CHAR_VOCAB_SIZE)
    elif text_head == "vocab":
        if text_logits.shape[-1] != WORD_VOCAB_SIZE:
            raise ValueError(
                f"Expected vocab text_logits last dim {WORD_VOCAB_SIZE}, got {text_logits.shape[-1]}"
            )
        raw_probs = F.softmax(text_logits * inv_tau, dim=-1)
        if gate_unused:
            none_onehot = torch.zeros(WORD_VOCAB_SIZE, device=raw_probs.device, dtype=raw_probs.dtype)
            none_onehot[0] = 1.0
            view_shape = (1,) * (raw_probs.ndim - 1) + (WORD_VOCAB_SIZE,)
            none_onehot = none_onehot.view(view_shape)
            text_probs = p_text * raw_probs + (1.0 - p_text) * none_onehot
        else:
            text_probs = raw_probs
        text_flat = text_probs
    else:
        raise ValueError(f"Unsupported text_head={text_head!r}")

    return torch.cat((p_type, xy_out, text_flat), dim=-1)


def encode_action_tensor(
    action: Action | dict[str, Any],
    *,
    text_head: str = "char",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode one Action (or action dict) into a 1D torch.Tensor `[D_action]`."""
    act = action if isinstance(action, Action) else Action.from_dict(action)
    vec_np = encode_action_vector(act, text_head=text_head)
    return torch.as_tensor(vec_np, dtype=dtype, device=device)


def encode_actions_batch(
    actions: Sequence[Action | dict[str, Any]],
    *,
    text_head: str = "char",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Encode a sequence of actions into a batched tensor `[B, D_action]`."""
    arr = np.stack(
        [
            encode_action_vector(a if isinstance(a, Action) else Action.from_dict(a), text_head=text_head)
            for a in actions
        ],
        axis=0,
    )
    return torch.as_tensor(arr, dtype=dtype, device=device)


def decode_action_tensor(
    vec: torch.Tensor | np.ndarray,
    *,
    text_head: str = "char",
    unscale_gated_xy: bool = True,
) -> dict[str, Any]:
    """Decode one action tensor `[D_action]` into an interpretable dict `{type, x, y, text}`."""
    arr = vec.detach().float().cpu().numpy() if isinstance(vec, torch.Tensor) else np.asarray(vec, dtype=np.float32)
    act = decode_action_vector(arr, text_head=text_head, unscale_gated_xy=unscale_gated_xy)
    return {"type": act.type, "x": act.x, "y": act.y, "text": act.text}


def decode_action_objects(
    vecs: torch.Tensor | np.ndarray,
    *,
    text_head: str = "char",
    unscale_gated_xy: bool = True,
) -> list[Action]:
    """Decode a batch `[B, D_action]` into a list of `Action` objects."""
    arr = vecs.detach().float().cpu().numpy() if isinstance(vecs, torch.Tensor) else np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        return [decode_action_vector(arr, text_head=text_head, unscale_gated_xy=unscale_gated_xy)]
    return [
        decode_action_vector(arr[i], text_head=text_head, unscale_gated_xy=unscale_gated_xy)
        for i in range(arr.shape[0])
    ]


def decode_action_batch(
    vecs: torch.Tensor | np.ndarray,
    *,
    text_head: str = "char",
    unscale_gated_xy: bool = True,
) -> list[dict[str, Any]]:
    """Decode a batch `[B, D_action]` into interpretable `{type, x, y, text}` dicts."""
    return [
        {"type": a.type, "x": a.x, "y": a.y, "text": a.text}
        for a in decode_action_objects(vecs, text_head=text_head, unscale_gated_xy=unscale_gated_xy)
    ]


def format_action_str(action: Action | dict[str, Any]) -> str:
    """Format an Action or dict into its canonical human-readable string."""
    act = action if isinstance(action, Action) else Action.from_dict(action)
    return act.canonical_str()
