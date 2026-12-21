"""Jev-Visual-101M (L=0 vision tower + episode-cached text-only h_txt) for unjev/sm.

Architecture & Contracts (640x384 widescreen, 100% Apache-2.0 default backbone):
- Default backbone: `OmniJev/OneJev1.6-0.8B` (Apache-2.0, Qwen3.5-0.8B architecture;
  verified parity/better vs `IntelligenceLab/Jev-Vision-0.8B`: 91.7% vs 90.8% vis_atype,
  0.2017 vs 0.2022 click L2, 100.0% text-only vocab; identical Qwen3.5 tokenizer).
- Per-frame vision (`model.model.visual`, 100.6M params, BF16, optional torch.compile):
  640x384 RGB -> unit-RMS normalized `h_vis_grid [B, 240, 1024]` (12x20 row-major).
  ZERO LM layers per frame -> ~94–112 FPS live end-to-end on RTX A6000!
- Episode-cached text-only `h_txt` (`L_txt = 64`, LRU-cached by instruction string):
  Tokenizes instruction with `return_offsets_mapping=True` (max 63 tokens), prepends
  `<|im_start|>` at index 0 (`<NONE>` slot), runs text-only `language_model` (no image),
  pads to 64 -> unit-RMS normalized `h_txt [B, 64, 1024]` + `txt_mask [B, 64]` bool.
- Exact deterministic span helpers (`compute_instruction_span`, `decode_instruction_span`)
  shared across `sm_data`, `sm_models`, and `sm_eval` for zero-shot open-vocab typing.
- `JevVisual101MLookup` (`role="auxiliary"`, `trainable=false`, <16 KB deepcopy/pickle):
  deduplicated safetensors store keeping train VRAM <20 GB on RTX A6000 and CPU
  `preview_worker` lookups zero-copy via `safetensors.safe_open`.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from .encoder import (
    JEV_HIDDEN_SIZE,
    JEV_PATCH_SIZE,
    JEV_SPATIAL_MERGE_SIZE,
    diff_patchify_qwen35,
)

# ---------------------------------------------------------------------------
# Locked unjev/sm constants
# ---------------------------------------------------------------------------
SM_MODEL_ID = "OmniJev/OneJev1.6-0.8B"
SM_IMAGE_WIDTH = 640
SM_IMAGE_HEIGHT = 384
SM_STRIDE = JEV_PATCH_SIZE * JEV_SPATIAL_MERGE_SIZE  # 32
SM_GRID_H = SM_IMAGE_HEIGHT // SM_STRIDE  # 12
SM_GRID_W = SM_IMAGE_WIDTH // SM_STRIDE  # 20
SM_NUM_VIS_TOKENS = SM_GRID_H * SM_GRID_W  # 240
SM_HIDDEN_SIZE = JEV_HIDDEN_SIZE  # 1024
SM_MAX_TXT_LEN = 64  # index 0 = <NONE>/BOS, indices 1..63 = up to 63 instruction tokens
SM_MAX_INSTR_TOKENS = SM_MAX_TXT_LEN - 1  # 63
SM_CACHE_VERSION = "unjev-visual101m-sm-v1"
SM_CACHE_FILE_PREFIX = "jev_visual101m_640x384"

SM_SPLIT_ORDER: tuple[str, ...] = (
    "train",
    "val",
    "guiact_test",
    "omniact_test",
    "screenspot_v2",
    "ui_vision",
    "browser_holdout",
    "train_v2",
    "val_v2",
    "train_v3",
    "val_v3",
    "train_v4",
    "val_v4",
)
SM_SPLIT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(SM_SPLIT_ORDER)}
SM_ID_TO_SPLIT: dict[int, str] = {i: name for i, name in enumerate(SM_SPLIT_ORDER)}
SM_SPLIT_ROW_STRIDE: int = 1_000_000

_DEDUP_REQUIRED_KEYS: tuple[str, ...] = (
    "h_vis_grid",
    "row_to_img",
    "h_txt",
    "txt_mask",
    "row_to_txt",
)
_FLAT_REQUIRED_KEYS: tuple[str, ...] = ("h_vis_grid", "h_txt", "txt_mask")


def encode_sm_row_id(split: str, local_idx: int) -> int:
    """Encode `(split, local_idx)` into a split-disjoint global row ID."""
    if split not in SM_SPLIT_TO_ID:
        raise ValueError(f"Unknown sm split {split!r}; expected one of {SM_SPLIT_ORDER}")
    idx = int(local_idx)
    if not 0 <= idx < SM_SPLIT_ROW_STRIDE:
        raise ValueError(f"local_idx must be in [0, {SM_SPLIT_ROW_STRIDE}), got {idx}")
    return SM_SPLIT_TO_ID[split] * SM_SPLIT_ROW_STRIDE + idx


def decode_sm_row_id(row_id: int) -> tuple[str, int]:
    """Decode a global sm row ID back into `(split, local_idx)`."""
    rid = int(row_id)
    if rid < 0:
        raise ValueError(f"row_id must be non-negative, got {rid}")
    split_id, local_idx = divmod(rid, SM_SPLIT_ROW_STRIDE)
    if split_id not in SM_ID_TO_SPLIT:
        raise ValueError(
            f"Unknown sm split_id={split_id} decoded from row_id={rid} (valid: {SM_ID_TO_SPLIT})"
        )
    return SM_ID_TO_SPLIT[split_id], local_idx


def sm_cache_safetensors_path(cache_dir: str | Path, split: str) -> Path:
    return Path(cache_dir).expanduser().resolve() / f"{SM_CACHE_FILE_PREFIX}_{split}.safetensors"


def sm_cache_metadata_path(cache_dir: str | Path, split: str) -> Path:
    return Path(cache_dir).expanduser().resolve() / f"{SM_CACHE_FILE_PREFIX}_{split}.json"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Singleton Fast Tokenizer & Exact Instruction Span Helpers
# ---------------------------------------------------------------------------
_TOKENIZERS: dict[str, Any] = {}
_TOKENIZER_LOCK = threading.Lock()


def get_sm_tokenizer(
    model_id: str = SM_MODEL_ID,
    *,
    local_files_only: bool = True,
) -> Any:
    """Return a cached fast Qwen3.5 tokenizer supporting `return_offsets_mapping=True`."""
    key = str(model_id)
    tok = _TOKENIZERS.get(key)
    if tok is not None:
        return tok
    with _TOKENIZER_LOCK:
        tok = _TOKENIZERS.get(key)
        if tok is not None:
            return tok
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(key, local_files_only=local_files_only)
        if not getattr(tok, "is_fast", False):
            raise RuntimeError(f"Expected fast tokenizer for {key} to support offset_mapping")
        _TOKENIZERS[key] = tok
        return tok


def tokenize_instruction_with_offsets(
    instruction: str,
    *,
    model_id: str = SM_MODEL_ID,
    max_instr_tokens: int = SM_MAX_INSTR_TOKENS,
    local_files_only: bool = True,
) -> tuple[str, list[int], list[tuple[int, int]]]:
    """Tokenize stripped instruction up to `max_instr_tokens` (63) with character offsets.

    Token `k` (`0 <= k < n`) occupies index `k + 1` in `h_txt` / `txt_mask`
    (index `0` is reserved for the prepended `<NONE>` / BOS token).
    """
    instr = str(instruction).strip()
    tok = get_sm_tokenizer(model_id, local_files_only=local_files_only)
    enc = tok(
        instr,
        add_special_tokens=False,
        truncation=True,
        max_length=int(max_instr_tokens),
        return_offsets_mapping=True,
    )
    input_ids: list[int] = [int(x) for x in enc["input_ids"]]
    offsets: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    return instr, input_ids, offsets


def _find_target_char_span(instr: str, target: str) -> tuple[int, int] | None:
    """Locate `target` inside `instr`, preferring quoted verbatim matches."""
    if not instr or not target:
        return None

    # 1. Exact case-sensitive quoted match: 'target' or "target"
    for quote in ("'", '"', "`"):
        quoted = f"{quote}{target}{quote}"
        pos = instr.find(quoted)
        if pos != -1:
            return pos + 1, pos + 1 + len(target)

    # 2. Exact case-sensitive verbatim match (preferring word-boundary match if multiple)
    if re.search(r"[A-Za-z0-9]", target):
        m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(target)}(?![A-Za-z0-9_])", instr)
        if m is not None:
            return m.start(), m.end()
    pos = instr.find(target)
    if pos != -1:
        return pos, pos + len(target)

    # 3. Case-insensitive quoted match
    instr_low = instr.lower()
    target_low = target.lower()
    for quote in ("'", '"', "`"):
        quoted = f"{quote}{target_low}{quote}"
        pos = instr_low.find(quoted)
        if pos != -1:
            return pos + 1, pos + 1 + len(target)

    # 4. Case-insensitive verbatim match
    if re.search(r"[a-z0-9]", target_low):
        m = re.search(rf"(?<![a-z0-9_]){re.escape(target_low)}(?![a-z0-9_])", instr_low)
        if m is not None:
            return m.start(), m.end()
    pos = instr_low.find(target_low)
    if pos != -1:
        return pos, pos + len(target)

    return None


def _clean_decoded_span(instr: str, c_start: int, c_end: int) -> str:
    """Slice and clean BPE whitespace and outer wrapping quotes merged with punctuation."""
    raw = instr[c_start:c_end]
    lead_ws = len(raw) - len(raw.lstrip())
    trail_ws = len(raw) - len(raw.rstrip())
    a0 = c_start + lead_ws
    a1 = c_end - trail_ws
    if a1 <= a0:
        return ""
    s = instr[a0:a1]
    quotes = ("'", '"', "`")
    if len(s) >= 2 and s[0] == s[-1] and s[0] in quotes:
        return s[1:-1].strip()
    if len(s) >= 2 and s[-1] in quotes and a0 > 0 and instr[a0 - 1] == s[-1]:
        return s[:-1].strip()
    if len(s) >= 2 and s[0] in quotes and a1 < len(instr) and instr[a1] == s[0]:
        return s[1:].strip()
    return s


def compute_instruction_span(
    instruction: str,
    target_text: str,
    *,
    model_id: str = SM_MODEL_ID,
    max_instr_tokens: int = SM_MAX_INSTR_TOKENS,
    local_files_only: bool = True,
) -> tuple[int, int]:
    """Map `(instruction, target_text)` to inclusive 1-based token indices `(start_idx, end_idx)`.

    Returns `(start_idx, end_idx)` with `1 <= start_idx <= end_idx <= 63` matching
    indices in `h_txt` / `txt_mask`, or `(0, 0)` if `target_text` is empty, absent,
    or truncated past `max_instr_tokens`.
    """
    target = str(target_text).strip()
    if not target:
        return (0, 0)

    instr, _, offsets = tokenize_instruction_with_offsets(
        instruction,
        model_id=model_id,
        max_instr_tokens=max_instr_tokens,
        local_files_only=local_files_only,
    )
    if not offsets:
        return (0, 0)

    char_span = _find_target_char_span(instr, target)
    if char_span is None:
        return (0, 0)
    c_start, c_end = char_span

    # Reject targets that were cut off by the 63-token truncation ceiling.
    max_covered_char = max(b for _, b in offsets)
    if c_end > max_covered_char:
        return (0, 0)

    # Identify tokens whose character offsets strictly overlap [c_start, c_end).
    overlapping: list[int] = []
    for k, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        if max(a, c_start) < min(b, c_end):
            overlapping.append(k)

    if not overlapping:
        return (0, 0)

    start_idx = overlapping[0] + 1
    end_idx = overlapping[-1] + 1
    return (start_idx, end_idx)


def decode_instruction_span(
    instruction: str,
    start_idx: int,
    end_idx: int,
    *,
    model_id: str = SM_MODEL_ID,
    max_instr_tokens: int = SM_MAX_INSTR_TOKENS,
    local_files_only: bool = True,
) -> str:
    """Decode inclusive 1-based token indices `(start_idx, end_idx)` back into text.

    Returns `""` when `start_idx <= 0`, `end_idx <= 0`, `start_idx > end_idx`,
    or `start_idx` lies beyond the tokenized instruction length.
    """
    s = int(start_idx)
    e = int(end_idx)
    if s <= 0 or e <= 0 or s > e:
        return ""

    instr, _, offsets = tokenize_instruction_with_offsets(
        instruction,
        model_id=model_id,
        max_instr_tokens=max_instr_tokens,
        local_files_only=local_files_only,
    )
    n = len(offsets)
    if n == 0 or s > n:
        return ""
    e = min(e, n)

    c_start = offsets[s - 1][0]
    c_end = offsets[e - 1][1]
    if c_end <= c_start:
        return ""
    return _clean_decoded_span(instr, c_start, c_end)


# ---------------------------------------------------------------------------
# Image Normalization & RMS Helpers
# ---------------------------------------------------------------------------
def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f = x.float()
    return x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)


def _to_rgb_tensor_hw_neg1_pos1(
    images: Image.Image | np.ndarray | torch.Tensor | Sequence[Image.Image | np.ndarray | str | Path],
    width: int = SM_IMAGE_WIDTH,
    height: int = SM_IMAGE_HEIGHT,
) -> torch.Tensor:
    """Convert single or batched RGB inputs to float32 NCHW `[B, 3, height, width]` in `[-1, 1]`."""
    if isinstance(images, torch.Tensor):
        t = images
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.ndim != 4 or t.shape[1] != 3:
            raise ValueError(f"Expected [B, 3, H, W] tensor, got {tuple(t.shape)}")
        t = t.float()
        if t.max() > 1.5:
            t = t / 127.5 - 1.0
        elif t.min() >= 0.0 and t.max() <= 1.0:
            t = t * 2.0 - 1.0
        if t.shape[-2:] != (height, width):
            t = F.interpolate(
                t, size=(height, width), mode="bicubic", align_corners=False
            ).clamp(-1.0, 1.0)
        return t.contiguous()

    if isinstance(images, (Image.Image, np.ndarray, str, Path)):
        items: Sequence[Any] = [images]
    else:
        items = images

    arrays: list[np.ndarray] = []
    for item in items:
        if isinstance(item, (str, Path)):
            with Image.open(item) as opened:
                img = opened.convert("RGB")
        elif isinstance(item, Image.Image):
            img = item.convert("RGB")
        elif isinstance(item, np.ndarray):
            arr = item
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
                arr = np.transpose(arr, (1, 2, 0))
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(item).__name__}")
        if img.size != (width, height):
            img = img.resize((width, height), Image.BICUBIC)
        arrays.append(np.asarray(img, dtype=np.uint8))

    stacked = np.stack(arrays, axis=0)  # [B, H, W, 3] uint8
    tensor = torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous().float()
    return tensor.div_(127.5).sub_(1.0)


# ---------------------------------------------------------------------------
# JevVisual101MEncoder (L=0 Vision Tower + Episode-Cached Text-Only h_txt)
# ---------------------------------------------------------------------------
class JevVisual101MEncoder:
    """High-FPS L=0 vision + episode-cached text-only encoder for unjev/sm (640x384).

    Per-frame forward runs ONLY `model.model.visual` (100.6M params, zero LM layers)
    while `h_txt` (`[B, 64, 1024]`) and `txt_mask` (`[B, 64]`) are computed ONCE per
    unique instruction through the text-only `language_model` and served from an LRU
    cache (`0 ms` on repeated frames during live closed-loop rollouts!).
    """

    def __init__(
        self,
        model_id: str = SM_MODEL_ID,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        width: int = SM_IMAGE_WIDTH,
        height: int = SM_IMAGE_HEIGHT,
        max_txt_len: int = SM_MAX_TXT_LEN,
        normalize_features: bool = True,
        compile_visual: bool = False,
        text_cache_size: int = 4096,
        local_files_only: bool = True,
    ) -> None:
        from transformers import Qwen3_5ForConditionalGeneration

        self.model_id = str(model_id)
        self.device = torch.device(device)
        self.dtype = dtype
        self.width = int(width)
        self.height = int(height)
        self.max_txt_len = int(max_txt_len)
        self.max_instr_tokens = self.max_txt_len - 1
        self.normalize_features = bool(normalize_features)
        self.compile_visual = bool(compile_visual)
        self.text_cache_size = int(text_cache_size)
        self.local_files_only = bool(local_files_only)

        if self.width % SM_STRIDE != 0 or self.height % SM_STRIDE != 0:
            raise ValueError(
                f"(width, height) must be multiples of {SM_STRIDE}, got {(self.width, self.height)}"
            )
        self.grid_h = self.height // SM_STRIDE
        self.grid_w = self.width // SM_STRIDE
        self.num_vis_tokens = self.grid_h * self.grid_w

        self.tokenizer = get_sm_tokenizer(self.model_id, local_files_only=self.local_files_only)
        bos_ids = self.tokenizer.encode("<|im_start|>", add_special_tokens=False)
        if not bos_ids:
            raise RuntimeError(f"Failed to encode '<|im_start|>' BOS token for {self.model_id}")
        self.bos_token_id = int(bos_ids[0])
        self.pad_token_id = (
            int(self.tokenizer.pad_token_id)
            if self.tokenizer.pad_token_id is not None
            else int(self.tokenizer.eos_token_id)
        )

        full_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=self.dtype,
            attn_implementation="sdpa",
            local_files_only=self.local_files_only,
        )
        self.hidden_size = int(full_model.config.text_config.hidden_size)
        inner = full_model.model.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.visual = inner.visual
        self.language_model = inner.language_model
        del full_model, inner

        self._visual_fn: Any = (
            torch.compile(self.visual, mode="default") if self.compile_visual else self.visual
        )
        # LRU cache: stripped_instruction -> (h_txt [64, 1024] fp16 on device, txt_mask [64] bool on device)
        self._text_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._text_cache_hits = 0
        self._text_cache_misses = 0

    def clear_text_cache(self) -> None:
        self._text_cache.clear()
        self._text_cache_hits = 0
        self._text_cache_misses = 0

    @property
    def text_cache_stats(self) -> dict[str, int]:
        return {
            "size": len(self._text_cache),
            "hits": self._text_cache_hits,
            "misses": self._text_cache_misses,
        }

    @torch.no_grad()
    def encode_image(
        self,
        images: Image.Image | np.ndarray | torch.Tensor | Sequence[Image.Image | np.ndarray | str | Path],
        *,
        return_dtype: torch.dtype = torch.float32,
        output_device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Encode 640x384 RGB image(s) via `model.model.visual` only -> `[B, 240, 1024]`."""
        img_tensor = _to_rgb_tensor_hw_neg1_pos1(images, width=self.width, height=self.height)
        bsz = int(img_tensor.shape[0])
        img_dev = img_tensor.to(device=self.device, dtype=self.dtype, non_blocking=True)
        pv, thw = diff_patchify_qwen35(img_dev)
        vis_out = self._visual_fn(pv, grid_thw=thw)
        vis_raw = getattr(vis_out, "pooler_output", vis_out)
        if vis_raw.shape != (bsz * self.num_vis_tokens, self.hidden_size):
            raise RuntimeError(
                f"Unexpected visual pooler shape {tuple(vis_raw.shape)}; "
                f"expected {(bsz * self.num_vis_tokens, self.hidden_size)}"
            )
        h_vis = vis_raw.view(bsz, self.num_vis_tokens, self.hidden_size)
        h_vis = _rms_norm(h_vis) if self.normalize_features else h_vis.float()
        h_vis = h_vis.to(dtype=return_dtype)
        if output_device is not None:
            h_vis = h_vis.to(torch.device(output_device))
        return h_vis.contiguous()

    @torch.no_grad()
    def encode_text(
        self,
        instructions: str | Sequence[str],
        *,
        return_dtype: torch.dtype = torch.float32,
        output_device: str | torch.device | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode instruction(s) through text-only `language_model` (no image) with LRU cache.

        Returns `(h_txt [B, 64, 1024], txt_mask [B, 64])` where index `0` is the `<NONE>`/BOS
        slot (`txt_mask[:, 0] == True` always) and indices `1..n` align 1-to-1 with
        `compute_instruction_span` / `decode_instruction_span`.
        """
        instr_list = [instructions] if isinstance(instructions, str) else list(instructions)
        cleaned = [str(s).strip() for s in instr_list]

        missing_unique: list[str] = []
        seen_missing: set[str] = set()
        for s in cleaned:
            if use_cache and s in self._text_cache:
                self._text_cache.move_to_end(s)
                self._text_cache_hits += 1
            else:
                if s not in seen_missing:
                    seen_missing.add(s)
                    missing_unique.append(s)

        computed_fresh: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if missing_unique:
            self._text_cache_misses += len(missing_unique)
            seqs: list[list[int]] = []
            for s in missing_unique:
                _, instr_ids, _ = tokenize_instruction_with_offsets(
                    s,
                    model_id=self.model_id,
                    max_instr_tokens=self.max_instr_tokens,
                    local_files_only=self.local_files_only,
                )
                seqs.append([self.bos_token_id] + instr_ids)

            max_len = max(len(q) for q in seqs)
            bsz_m = len(seqs)
            ids = torch.full((bsz_m, max_len), self.pad_token_id, dtype=torch.long, device=self.device)
            am = torch.zeros((bsz_m, max_len), dtype=torch.long, device=self.device)
            for i, q in enumerate(seqs):
                ids[i, : len(q)] = torch.tensor(q, dtype=torch.long, device=self.device)
                am[i, : len(q)] = 1

            out = self.language_model(
                input_ids=ids,
                attention_mask=am,
                use_cache=False,
            ).last_hidden_state

            for i, s in enumerate(missing_unique):
                n = len(seqs[i])
                h = torch.zeros(
                    (self.max_txt_len, self.hidden_size), dtype=torch.float32, device=self.device
                )
                mask = torch.zeros((self.max_txt_len,), dtype=torch.bool, device=self.device)
                tok_h = out[i, :n, :]
                h[:n] = _rms_norm(tok_h) if self.normalize_features else tok_h.float()
                mask[:n] = True
                entry = (h.to(dtype=torch.float16).contiguous(), mask.contiguous())
                computed_fresh[s] = entry
                if use_cache and self.text_cache_size > 0:
                    self._text_cache[s] = entry
                    self._text_cache.move_to_end(s)
                    while len(self._text_cache) > self.text_cache_size:
                        self._text_cache.popitem(last=False)

        h_rows: list[torch.Tensor] = []
        m_rows: list[torch.Tensor] = []
        for s in cleaned:
            entry = self._text_cache[s] if (use_cache and s in self._text_cache) else computed_fresh[s]
            h_rows.append(entry[0])
            m_rows.append(entry[1])

        h_txt = torch.stack(h_rows, dim=0).to(dtype=return_dtype)
        txt_mask = torch.stack(m_rows, dim=0).to(dtype=torch.bool)
        if output_device is not None:
            dst = torch.device(output_device)
            h_txt = h_txt.to(dst)
            txt_mask = txt_mask.to(dst)
        return h_txt.contiguous(), txt_mask.contiguous()

    @torch.no_grad()
    def encode(
        self,
        images: Image.Image | np.ndarray | torch.Tensor | Sequence[Image.Image | np.ndarray | str | Path],
        instructions: str | Sequence[str],
        *,
        return_dtype: torch.dtype = torch.float32,
        output_device: str | torch.device | None = None,
        use_text_cache: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Encode `(image, instruction)` batch -> `{'h_vis_grid', 'h_txt', 'txt_mask'}`."""
        h_vis = self.encode_image(images, return_dtype=return_dtype, output_device=output_device)
        h_txt, txt_mask = self.encode_text(
            instructions,
            return_dtype=return_dtype,
            output_device=output_device,
            use_cache=use_text_cache,
        )
        if h_vis.shape[0] != h_txt.shape[0]:
            raise ValueError(
                f"Batch size mismatch: got {h_vis.shape[0]} images vs {h_txt.shape[0]} instructions"
            )
        return {
            "h_vis_grid": h_vis,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
        }

    def __call__(
        self,
        images: Image.Image | np.ndarray | torch.Tensor | Sequence[Image.Image | np.ndarray | str | Path],
        instructions: str | Sequence[str],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        return self.encode(images, instructions, **kwargs)


_SHARED_SM_ENCODERS: dict[tuple[str, str, int, int, int, bool, bool], JevVisual101MEncoder] = {}
_SHARED_SM_ENCODER_LOCK = threading.Lock()


def get_shared_visual101m_encoder(
    model_id: str = SM_MODEL_ID,
    device: str | torch.device = "cuda:0",
    width: int = SM_IMAGE_WIDTH,
    height: int = SM_IMAGE_HEIGHT,
    max_txt_len: int = SM_MAX_TXT_LEN,
    normalize_features: bool = True,
    compile_visual: bool = False,
    local_files_only: bool = True,
) -> JevVisual101MEncoder:
    """Process-level singleton `JevVisual101MEncoder` avoiding repeated weight loads."""
    dev_str = str(torch.device(device))
    key = (
        str(model_id),
        dev_str,
        int(width),
        int(height),
        int(max_txt_len),
        bool(normalize_features),
        bool(compile_visual),
    )
    with _SHARED_SM_ENCODER_LOCK:
        enc = _SHARED_SM_ENCODERS.get(key)
        if enc is None:
            enc = JevVisual101MEncoder(
                model_id=model_id,
                device=dev_str,
                width=width,
                height=height,
                max_txt_len=max_txt_len,
                normalize_features=normalize_features,
                compile_visual=compile_visual,
                local_files_only=local_files_only,
            )
            _SHARED_SM_ENCODERS[key] = enc
        return enc


# ---------------------------------------------------------------------------
# JevVisual101MLookup (HyperGAN Auxiliary Module, Dedup Safetensors Singleton)
# ---------------------------------------------------------------------------
_MAX_PINNED_STAGING_BYTES: int = 128 * 1024 * 1024


def _dedup_indices(indices: Sequence[int]) -> tuple[list[int], list[int] | None]:
    """Deduplicate integer indices preserving first-seen order; `inverse` is `None` if already unique."""
    seen: dict[int, int] = {}
    uniq: list[int] = []
    inv: list[int] = []
    has_dups = False
    for idx in indices:
        pos = seen.get(idx)
        if pos is None:
            pos = len(uniq)
            seen[idx] = pos
            uniq.append(idx)
        else:
            has_dups = True
        inv.append(pos)
    return uniq, (inv if has_dups else None)


class _PinnedTransferPool:
    """Thread-local CUDA pinned staging buffers with event-guarded reuse.

    Transfers CPU slices in their native on-disk dtype (typically FP16/BOOL) to `target_device`
    before casting to FP32/BOOL on-device, avoiding single-threaded CPU FP16->FP32 conversion
    and cutting PCIe traffic in half.
    """

    def __init__(self, max_bytes_per_key: int = _MAX_PINNED_STAGING_BYTES) -> None:
        self.max_bytes_per_key = int(max_bytes_per_key)
        self._tls = threading.local()

    def _buffers(self) -> dict[str, tuple[torch.Tensor, torch.cuda.Event | None]]:
        bufs = getattr(self._tls, "bufs", None)
        if bufs is None:
            bufs = {}
            self._tls.bufs = bufs
        return bufs

    def cat_to_device(
        self,
        key: str,
        parts: list[torch.Tensor],
        target_device: torch.device,
        *,
        as_bool: bool = False,
        inverse_indices: list[int] | None = None,
    ) -> torch.Tensor:
        if target_device.type != "cuda":
            t = torch.cat(parts, dim=0).to(device=target_device)
            t = t.bool() if as_bool else t.float()
            if inverse_indices is not None:
                inv_t = torch.tensor(inverse_indices, dtype=torch.long, device=target_device)
                t = t.index_select(0, inv_t)
            return t

        u = len(parts)
        first = parts[0]
        row_shape = tuple(first.shape[1:])
        nbytes = u * first[0].numel() * first.element_size()

        t: torch.Tensor | None = None
        if nbytes <= self.max_bytes_per_key:
            bufs = self._buffers()
            entry = bufs.get(key)
            buf: torch.Tensor | None = None
            ev: torch.cuda.Event | None = None
            if entry is not None:
                old_buf, old_ev = entry
                if (
                    old_buf.shape[0] >= u
                    and tuple(old_buf.shape[1:]) == row_shape
                    and old_buf.dtype == first.dtype
                ):
                    buf, ev = old_buf, old_ev
                else:
                    if old_ev is not None:
                        old_ev.synchronize()
                    bufs.pop(key, None)

            if buf is None:
                try:
                    buf = torch.empty((u, *row_shape), dtype=first.dtype, pin_memory=True)
                except RuntimeError:
                    buf = None

            if buf is not None:
                if ev is not None:
                    ev.synchronize()
                view = buf[:u]
                torch.cat(parts, dim=0, out=view)
                with torch.cuda.device(target_device):
                    t = view.to(device=target_device, non_blocking=True)
                    new_ev = torch.cuda.Event()
                    new_ev.record()
                bufs[key] = (buf, new_ev)

        if t is None:
            t = torch.cat(parts, dim=0).to(device=target_device)

        t = t.bool() if as_bool else t.float()
        if inverse_indices is not None:
            inv_t = torch.tensor(inverse_indices, dtype=torch.long, device=target_device)
            t = t.index_select(0, inv_t)
        return t


class _SmSplitCacheStore:
    """Process-level singleton store for deduplicated (or flat) sm safetensors caches."""

    def __init__(self, cache_dir: Path, verify_sha256: bool = True) -> None:
        self.cache_dir = cache_dir.resolve()
        self.verify_sha256 = bool(verify_sha256)
        self._lock = threading.Lock()
        self._verified_splits: set[str] = set()
        self._is_dedup: dict[str, bool] = {}
        self._split_lengths: dict[str, int] = {}
        # Resident GPU tables: (split, device_str) -> {key: tensor}
        self._resident: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        # Open CPU mmap handles: split -> safe_open handle
        self._cpu_handles: dict[str, Any] = {}
        self._cpu_row_maps: dict[str, tuple[list[int] | None, list[int] | None]] = {}
        self._transfer_pool = _PinnedTransferPool()

    def _ensure_verified(self, split: str) -> Path:
        path = sm_cache_safetensors_path(self.cache_dir, split)
        if split in self._verified_splits:
            return path
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing sm Jev-Visual-101M cache for split={split!r}: {path}. "
                f"Run scripts/extract_sm_cache.py first."
            )
        if self.verify_sha256:
            meta_path = sm_cache_metadata_path(self.cache_dir, split)
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                expected_steps_sha = meta.get("steps_sha256")
                steps_path = self.cache_dir.parent / "steps" / f"{split}.jsonl"
                if expected_steps_sha and steps_path.is_file():
                    actual_steps_sha = sha256_file(steps_path)
                    if actual_steps_sha != expected_steps_sha:
                        raise ValueError(
                            f"SM cache {path.name} is stale: steps/{split}.jsonl "
                            f"sha256={actual_steps_sha[:12]} != cached {expected_steps_sha[:12]}. "
                            f"Rerun scripts/extract_sm_cache.py --force."
                        )

        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if all(k in keys for k in _DEDUP_REQUIRED_KEYS):
                self._is_dedup[split] = True
                self._split_lengths[split] = int(f.get_slice("row_to_img").get_shape()[0])
            elif all(k in keys for k in _FLAT_REQUIRED_KEYS):
                self._is_dedup[split] = False
                self._split_lengths[split] = int(f.get_slice("h_vis_grid").get_shape()[0])
            else:
                raise ValueError(
                    f"SM cache {path} missing required keys (got {sorted(keys)})"
                )
        self._verified_splits.add(split)
        return path

    def _get_resident(self, split: str, device: torch.device) -> dict[str, torch.Tensor]:
        key = (split, str(device))
        cached = self._resident.get(key)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._resident.get(key)
            if cached is not None:
                return cached
            path = self._ensure_verified(split)
            req_keys = _DEDUP_REQUIRED_KEYS if self._is_dedup[split] else _FLAT_REQUIRED_KEYS
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(path), framework="pt", device=str(device)) as f:
                for name in req_keys:
                    t = f.get_tensor(name)
                    if name in ("row_to_img", "row_to_txt"):
                        t = t.to(dtype=torch.long)
                    tensors[name] = t
            self._resident[key] = tensors
            return tensors

    def _get_cpu_handle(self, split: str) -> Any:
        handle = self._cpu_handles.get(split)
        if handle is not None:
            return handle
        with self._lock:
            handle = self._cpu_handles.get(split)
            if handle is not None:
                return handle
            path = self._ensure_verified(split)
            handle = safe_open(str(path), framework="pt", device="cpu")
            self._cpu_handles[split] = handle
            return handle

    def lookup_split(
        self,
        split: str,
        local_ids: torch.Tensor,
        *,
        target_device: torch.device,
        resident_on_cuda: bool = True,
        resident_on_cpu: bool = False,
    ) -> dict[str, torch.Tensor]:
        use_resident = (target_device.type == "cuda" and resident_on_cuda) or (
            target_device.type == "cpu" and resident_on_cpu
        )
        if use_resident:
            table = self._get_resident(split, target_device)
            idx = local_ids.to(device=target_device, dtype=torch.long)
            n_rows = self._split_lengths[split]
            if int(idx.min().item()) < 0 or int(idx.max().item()) >= n_rows:
                raise IndexError(
                    f"local_idx out of bounds for sm split={split!r} (size={n_rows}): "
                    f"min={int(idx.min().item())}, max={int(idx.max().item())}"
                )
            if self._is_dedup[split]:
                img_idx = table["row_to_img"].index_select(0, idx)
                txt_idx = table["row_to_txt"].index_select(0, idx)
            else:
                img_idx = idx
                txt_idx = idx
            return {
                "h_vis_grid": table["h_vis_grid"].index_select(0, img_idx).float(),
                "h_txt": table["h_txt"].index_select(0, txt_idx).float(),
                "txt_mask": table["txt_mask"].index_select(0, txt_idx).bool(),
            }

        # Zero-copy safetensors slicing on CPU (ideal for HyperGAN preview_worker).
        handle = self._get_cpu_handle(split)
        idx_list = local_ids.detach().cpu().to(torch.long).tolist()
        n_rows = self._split_lengths[split]
        for i in idx_list:
            if not 0 <= i < n_rows:
                raise IndexError(
                    f"local_idx={i} out of bounds for sm split={split!r} (size={n_rows})"
                )

        if self._is_dedup[split]:
            maps = self._cpu_row_maps.get(split)
            if maps is None:
                with self._lock:
                    maps = self._cpu_row_maps.get(split)
                    if maps is None:
                        maps = (
                            handle.get_tensor("row_to_img").to(torch.long).tolist(),
                            handle.get_tensor("row_to_txt").to(torch.long).tolist(),
                        )
                        self._cpu_row_maps[split] = maps
            r2i_list, r2t_list = maps
            assert r2i_list is not None and r2t_list is not None
            img_indices = [r2i_list[i] for i in idx_list]
            txt_indices = [r2t_list[i] for i in idx_list]
        else:
            img_indices = idx_list
            txt_indices = idx_list

        uniq_img, inv_img = _dedup_indices(img_indices)
        uniq_txt, inv_txt = _dedup_indices(txt_indices)

        sl_vis = handle.get_slice("h_vis_grid")
        sl_txt = handle.get_slice("h_txt")
        sl_msk = handle.get_slice("txt_mask")

        # Stream largest tensors first so CPU gathers overlap with async PCIe H2D DMA.
        h_vis = self._transfer_pool.cat_to_device(
            "h_vis_grid",
            [sl_vis[i : i + 1] for i in uniq_img],
            target_device,
            inverse_indices=inv_img,
        )
        h_txt = self._transfer_pool.cat_to_device(
            "h_txt",
            [sl_txt[i : i + 1] for i in uniq_txt],
            target_device,
            inverse_indices=inv_txt,
        )
        txt_mask = self._transfer_pool.cat_to_device(
            "txt_mask",
            [sl_msk[i : i + 1] for i in uniq_txt],
            target_device,
            as_bool=True,
            inverse_indices=inv_txt,
        )
        return {
            "h_vis_grid": h_vis,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
        }


_SM_CACHE_STORES: dict[tuple[str, bool], _SmSplitCacheStore] = {}
_SM_CACHE_STORE_LOCK = threading.Lock()


def _get_sm_cache_store(cache_dir: str | Path, verify_sha256: bool = True) -> _SmSplitCacheStore:
    resolved = str(Path(cache_dir).expanduser().resolve())
    key = (resolved, bool(verify_sha256))
    with _SM_CACHE_STORE_LOCK:
        store = _SM_CACHE_STORES.get(key)
        if store is None:
            store = _SmSplitCacheStore(Path(resolved), verify_sha256=verify_sha256)
            _SM_CACHE_STORES[key] = store
        return store


def clear_sm_cache_stores() -> None:
    """Release cached sm GPU/CPU safetensors handles (primarily for unit tests)."""
    with _SM_CACHE_STORE_LOCK:
        _SM_CACHE_STORES.clear()


class JevVisual101MLookup(nn.Module):
    """HyperGAN auxiliary (`trainable = false`) module for cached Jev-Visual-101M features.

    Takes only `row_id` (`[B]` int64) and returns:
      `{"h_vis_grid": [B, 240, 1024], "h_txt": [B, 64, 1024], "txt_mask": [B, 64]}`
    with float32 feature tensors and bool `txt_mask` on `row_id.device`.
    """

    def __init__(
        self,
        cache_dir: str = "data/unjev/sm/cache",
        split: str = "auto",
        resident_on_cuda: bool = True,
        resident_on_cpu: bool = False,
        verify_sha256: bool = True,
    ) -> None:
        super().__init__()
        if split != "auto" and split not in SM_SPLIT_TO_ID:
            raise ValueError(
                f"split must be 'auto' or one of {SM_SPLIT_ORDER}, got {split!r}"
            )
        self.cache_dir = str(Path(cache_dir).expanduser().resolve())
        self.split = str(split)
        self.resident_on_cuda = bool(resident_on_cuda)
        self.resident_on_cpu = bool(resident_on_cpu)
        self.verify_sha256 = bool(verify_sha256)
        self.hidden_size = SM_HIDDEN_SIZE
        self.num_vis_tokens = SM_NUM_VIS_TOKENS
        self.max_txt_len = SM_MAX_TXT_LEN
        self.width = SM_IMAGE_WIDTH
        self.height = SM_IMAGE_HEIGHT

    def __deepcopy__(self, memo: dict[int, Any]) -> "JevVisual101MLookup":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.cache_dir = self.cache_dir
        result.split = self.split
        result.resident_on_cuda = self.resident_on_cuda
        result.resident_on_cpu = self.resident_on_cpu
        result.verify_sha256 = self.verify_sha256
        result.hidden_size = self.hidden_size
        result.num_vis_tokens = self.num_vis_tokens
        result.max_txt_len = self.max_txt_len
        result.width = self.width
        result.height = self.height
        return result

    def forward(self, row_id: torch.Tensor) -> dict[str, torch.Tensor]:
        if not isinstance(row_id, torch.Tensor):
            raise TypeError(f"row_id must be a torch.Tensor, got {type(row_id).__name__}")
        flat_ids = row_id.reshape(-1)
        bsz = int(flat_ids.shape[0])
        if bsz == 0:
            raise ValueError("row_id batch must be non-empty")

        target_device = row_id.device
        store = _get_sm_cache_store(self.cache_dir, verify_sha256=self.verify_sha256)

        if self.split != "auto":
            return store.lookup_split(
                self.split,
                flat_ids,
                target_device=target_device,
                resident_on_cuda=self.resident_on_cuda,
                resident_on_cpu=self.resident_on_cpu,
            )

        ids_long = flat_ids.to(dtype=torch.long)
        split_ids = torch.div(ids_long, SM_SPLIT_ROW_STRIDE, rounding_mode="floor")
        local_ids = torch.remainder(ids_long, SM_SPLIT_ROW_STRIDE)

        unique_splits = torch.unique(split_ids).detach().cpu().tolist()
        if len(unique_splits) == 1:
            sid = int(unique_splits[0])
            if sid not in SM_ID_TO_SPLIT:
                raise ValueError(f"Unknown sm split_id={sid} in row_id")
            return store.lookup_split(
                SM_ID_TO_SPLIT[sid],
                local_ids,
                target_device=target_device,
                resident_on_cuda=self.resident_on_cuda,
                resident_on_cpu=self.resident_on_cpu,
            )

        h_vis = torch.empty(
            (bsz, self.num_vis_tokens, self.hidden_size), dtype=torch.float32, device=target_device
        )
        h_txt = torch.empty(
            (bsz, self.max_txt_len, self.hidden_size), dtype=torch.float32, device=target_device
        )
        txt_mask = torch.empty((bsz, self.max_txt_len), dtype=torch.bool, device=target_device)

        for sid in unique_splits:
            sid_int = int(sid)
            if sid_int not in SM_ID_TO_SPLIT:
                raise ValueError(f"Unknown sm split_id={sid_int} in row_id")
            mask = split_ids == sid_int
            sub = store.lookup_split(
                SM_ID_TO_SPLIT[sid_int],
                local_ids[mask],
                target_device=target_device,
                resident_on_cuda=self.resident_on_cuda,
                resident_on_cpu=self.resident_on_cpu,
            )
            h_vis[mask] = sub["h_vis_grid"]
            h_txt[mask] = sub["h_txt"]
            txt_mask[mask] = sub["txt_mask"]

        return {
            "h_vis_grid": h_vis,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
        }
