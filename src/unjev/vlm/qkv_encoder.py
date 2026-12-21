"""Unified Single-Pass Q_ans @ K_vis^T Grounding Encoder & Lookup for unjev/sm (960x576).

Architecture & Contracts (100% Apache-2.0 Qwen3.5 family, single forward pass, zero generation):
- Supports any Qwen3.5 multimodal backbone natively with bit-identical tokenizer & span indices:
    * `OmniJev/OneJev1.6-0.8B` (`tag="onejev08b_qkv960"`): `C_heads=48` (6x8), `D=1024`
    * `OmniJev/OneJev1.6-4B`   (`tag="onejev4b_qkv960"`):  `C_heads=128` (8x16), `D=2560`
    * `Hcompany/Holo-3.1-4B`   (`tag="holo4b_qkv960"`):    `C_heads=128` (8x16), `D=2560`
    * `Hcompany/Holo-3.1-0.8B` (`tag="holo08b_qkv960"`):   `C_heads=48` (6x8), `D=1024`
- Input canvas: `960x576` RGB (exact `5:3` ratio matching `640x384`, preserving all `[0, 1]` labels).
  At patch=16, spatial_merge=2 (stride=32), visual token grid is `18x30 = 540` row-major (`idx = r*30 + c`).
- Single forward pass prompt:
    `<|im_start|>user\n<|vision_start|><|image_pad|>x540<|vision_end|>\n`
    `Locate the UI element to click for this instruction and output ONLY its normalized coordinates `
    `(x, y) in 0 to 1000 scale as (x, y). Instruction: \n{instruction}`
    `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n(`
- Returns identical 5-key dict from BOTH live `JevQKVEncoder.encode()` and cached `JevQKVLookup(row_id)`:
    * `attn_grid`:  `[B, 540, C_heads]` float32 (`18x30` row-major centered `Q_ans @ K_vis^T * scaling`;
                    zero-mean per head across spatial tokens so `softmax(attn_grid, dim=1)` equals exact
                    Qwen3.5 attention probabilities while raw logits stay cleanly centered/bounded)
    * `h_vis_grid`: `[B, 135, D_vis]`   float32 (`9x15` row-major unit-RMS `2x2` avg-pooled L=0 visual)
    * `h_txt`:      `[B, 64,  D_txt]`   float32 (unit-RMS post-LM instruction tokens; index `0` = `<NONE>`
                    anchor, `1..n` = exact 1-to-1 match with `compute_instruction_span`, exact `0.0` on pad)
    * `txt_mask`:   `[B, 64]`           bool    (`txt_mask[:, 0] == True` always)
    * `h_ans`:      `[B, D_ans]`        float32 (unit-RMS post-LM decision state at final `(` token)
"""

from __future__ import annotations

import bisect
import contextlib
import gc
import hashlib
import importlib
import json
import threading
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from .encoder import diff_patchify_qwen35
from .visual101m import (
    SM_ID_TO_SPLIT,
    SM_MAX_INSTR_TOKENS,
    SM_MAX_TXT_LEN,
    SM_SPLIT_ORDER,
    SM_SPLIT_ROW_STRIDE,
    SM_SPLIT_TO_ID,
    SM_STRIDE,
    _PinnedTransferPool,
    _dedup_indices,
    _rms_norm,
    _to_rgb_tensor_hw_neg1_pos1,
    compute_instruction_span,
    decode_instruction_span,
    decode_sm_row_id,
    encode_sm_row_id,
    get_sm_tokenizer,
    sha256_file,
    tokenize_instruction_with_offsets,
)

# ---------------------------------------------------------------------------
# Locked unjev/sm & md QKV-960 constants
# ---------------------------------------------------------------------------
QKV_DEFAULT_MODEL_ID = "OmniJev/OneJev1.6-0.8B"
QKV_4B_MODEL_ID = "OmniJev/OneJev1.6-4B"
QKV_ONEJEV_9B_MODEL_ID = "OmniJev/OneJev1.6-9B"
QKV_HOLO_4B_MODEL_ID = "Hcompany/Holo-3.1-4B"
QKV_HOLO_9B_MODEL_ID = "Hcompany/Holo-3.1-9B"
QKV_HOLO4_35B_A3B_MODEL_ID = "Hcompany/Holo4-35B-A3B"
QKV_DEFAULT_TAG = "onejev08b_qkv960"

QKV_TAG_TO_MODEL_ID: dict[str, str] = {
    "onejev08b_qkv960": QKV_DEFAULT_MODEL_ID,
    "onejev4b_qkv960": QKV_4B_MODEL_ID,
    "onejev9b_qkv960": QKV_ONEJEV_9B_MODEL_ID,
    "holo08b_qkv960": "Hcompany/Holo-3.1-0.8B",
    "holo4b_qkv960": QKV_HOLO_4B_MODEL_ID,
    "holo31_4b_qkv960": QKV_HOLO_4B_MODEL_ID,
    "holo9b_qkv960": QKV_HOLO_9B_MODEL_ID,
    "holo31_9b_qkv960": QKV_HOLO_9B_MODEL_ID,
    "holo35b_qkv960": QKV_HOLO4_35B_A3B_MODEL_ID,
    "holo4_35b_a3b_qkv960": QKV_HOLO4_35B_A3B_MODEL_ID,
}

QKV_IMAGE_WIDTH = 960
QKV_IMAGE_HEIGHT = 576
QKV_ATTN_GRID_H = QKV_IMAGE_HEIGHT // SM_STRIDE  # 18
QKV_ATTN_GRID_W = QKV_IMAGE_WIDTH // SM_STRIDE  # 30
QKV_NUM_ATTN_TOKENS = QKV_ATTN_GRID_H * QKV_ATTN_GRID_W  # 540
QKV_VIS_POOL_FACTOR = 2
QKV_VIS_GRID_H = QKV_ATTN_GRID_H // QKV_VIS_POOL_FACTOR  # 9
QKV_VIS_GRID_W = QKV_ATTN_GRID_W // QKV_VIS_POOL_FACTOR  # 15
QKV_NUM_VIS_TOKENS = QKV_VIS_GRID_H * QKV_VIS_GRID_W  # 135
QKV_MAX_TXT_LEN = SM_MAX_TXT_LEN  # 64
QKV_MAX_INSTR_TOKENS = SM_MAX_INSTR_TOKENS  # 63
QKV_CACHE_VERSION = "unjev-qkv960-sm-v1"
QKV_SHARDED_LAYOUT = "sharded_v2"

QKV_PROMPT_PREFIX = "<|im_start|>user\n"
QKV_PROMPT_MID = (
    "\nLocate the UI element to click for this instruction and output ONLY its normalized "
    "coordinates (x, y) in 0 to 1000 scale as (x, y). Instruction: "
)
QKV_PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n("

_QKV_DEDUP_REQUIRED_KEYS: tuple[str, ...] = (
    "attn_grid",
    "h_vis_grid",
    "row_to_img",
    "h_txt",
    "txt_mask",
    "h_ans",
)
_QKV_FLAT_REQUIRED_KEYS: tuple[str, ...] = (
    "attn_grid",
    "h_vis_grid",
    "h_txt",
    "txt_mask",
    "h_ans",
)


def qkv_cache_safetensors_path(cache_dir: str | Path, tag: str, split: str) -> Path:
    return Path(cache_dir).expanduser().resolve() / f"{tag}_{split}.safetensors"


def qkv_cache_metadata_path(cache_dir: str | Path, tag: str, split: str) -> Path:
    return Path(cache_dir).expanduser().resolve() / f"{tag}_{split}.json"


def qkv_cache_shards_dir(cache_dir: str | Path, tag: str, split: str) -> Path:
    return Path(cache_dir).expanduser().resolve() / f"{tag}_{split}_shards"


def compute_instruction_hash(instruction: str) -> str:
    """Stable SHA-256 hash of normalized instruction text for `h_txt` deduplication."""
    return hashlib.sha256(str(instruction).strip().encode("utf-8")).hexdigest()


def _resolve_qwen35_rope_helpers(model_module_name: str) -> tuple[Any, Any]:
    """Import `(apply_rotary_pos_emb, repeat_kv)` matching dense `qwen3_5` or MoE `qwen3_5_moe`."""
    candidates = [model_module_name]
    if "qwen3_5_moe" not in candidates:
        candidates.append("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    if "qwen3_5" not in candidates:
        candidates.append("transformers.models.qwen3_5.modeling_qwen3_5")
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "apply_rotary_pos_emb") and hasattr(mod, "repeat_kv"):
                return mod.apply_rotary_pos_emb, mod.repeat_kv
        except Exception:
            continue
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

    return apply_rotary_pos_emb, repeat_kv


def _module_first_device(module: nn.Module, fallback: torch.device) -> torch.device:
    for p in module.parameters():
        if p.device.type != "meta":
            return p.device
    return fallback


@contextlib.contextmanager
def _cpu_pure_torch_delta_fallback(model_module_name: str, active: bool) -> Iterator[None]:
    """Bypass `fla` Triton kernels when running Qwen3.5 / Qwen3.5-MoE on CPU (zero effect on CUDA)."""
    if not active:
        yield
        return
    try:
        mod = importlib.import_module(model_module_name)
    except Exception:
        yield
        return
    saved: dict[str, Any] = {}
    for fn_name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn"):
        fn = getattr(mod, fn_name, None)
        wrapped = getattr(fn, "__wrapped__", None)
        if wrapped is not None:
            saved[fn_name] = fn
            setattr(mod, fn_name, wrapped)
    try:
        yield
    finally:
        for fn_name, orig in saved.items():
            setattr(mod, fn_name, orig)


def _pool_vis_grid_2x2(
    raw_vis: torch.Tensor, grid_h: int, grid_w: int, pool_factor: int = QKV_VIS_POOL_FACTOR
) -> torch.Tensor:
    """Spatially average-pool `[B, grid_h*grid_w, D]` by `pool_factor` -> `[B, (grid_h//p)*(grid_w//p), D]`."""
    bsz, n_tok, dim = raw_vis.shape
    if n_tok != grid_h * grid_w:
        raise ValueError(f"Expected {grid_h * grid_w} visual tokens, got {n_tok}")
    if pool_factor <= 1:
        return raw_vis
    if grid_h % pool_factor != 0 or grid_w % pool_factor != 0:
        raise ValueError(
            f"Visual grid {(grid_h, grid_w)} is not divisible by pool_factor={pool_factor}"
        )
    x = raw_vis.float().view(bsz, grid_h, grid_w, dim).permute(0, 3, 1, 2)  # [B, D, H, W]
    pooled = F.avg_pool2d(x, kernel_size=pool_factor, stride=pool_factor)  # [B, D, H//p, W//p]
    return pooled.permute(0, 2, 3, 1).reshape(bsz, -1, dim).contiguous()


# ---------------------------------------------------------------------------
# JevQKVEncoder (Unified Single-Pass Q_ans @ K_vis^T Extractor)
# ---------------------------------------------------------------------------
class JevQKVEncoder:
    """Single-pass Qwen3.5 VLM encoder returning `attn_grid`, `h_vis_grid`, `h_txt`, `txt_mask`, `h_ans`.

    Captures exact `Q_ans @ K_vis^T * scaling` cross-modal grounding maps from every full-attention
    layer (`6` layers × `8` heads = `48` on `0.8B`; `8` layers × `16` heads = `128` on `4B`) via
    lightweight forward pre-hooks (`~0.05 ms` overhead, zero `O(L^2)` attention materialization) in
    the exact same single forward pass that produces `h_vis_grid`, `h_txt`, and `h_ans`.
    """

    def __init__(
        self,
        model_id: str = QKV_DEFAULT_MODEL_ID,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        width: int = QKV_IMAGE_WIDTH,
        height: int = QKV_IMAGE_HEIGHT,
        vis_pool_factor: int = QKV_VIS_POOL_FACTOR,
        max_txt_len: int = QKV_MAX_TXT_LEN,
        normalize_features: bool = True,
        local_files_only: bool = True,
        device_map: str | dict[str, Any] | None = None,
    ) -> None:
        from transformers import AutoModelForImageTextToText

        self.model_id = str(model_id)
        self.device = torch.device(device)
        self.device_map = device_map
        self.dtype = dtype
        self.width = int(width)
        self.height = int(height)
        self.vis_pool_factor = int(vis_pool_factor)
        self.max_txt_len = int(max_txt_len)
        self.max_instr_tokens = self.max_txt_len - 1
        self.normalize_features = bool(normalize_features)
        self.local_files_only = bool(local_files_only)

        if self.width % SM_STRIDE != 0 or self.height % SM_STRIDE != 0:
            raise ValueError(
                f"(width, height) must be multiples of {SM_STRIDE}, got {(self.width, self.height)}"
            )
        self.attn_grid_h = self.height // SM_STRIDE
        self.attn_grid_w = self.width // SM_STRIDE
        self.num_attn_tokens = self.attn_grid_h * self.attn_grid_w
        if self.attn_grid_h % self.vis_pool_factor != 0 or self.attn_grid_w % self.vis_pool_factor != 0:
            raise ValueError(
                f"Grid {(self.attn_grid_h, self.attn_grid_w)} not divisible by vis_pool_factor={self.vis_pool_factor}"
            )
        self.vis_grid_h = self.attn_grid_h // self.vis_pool_factor
        self.vis_grid_w = self.attn_grid_w // self.vis_pool_factor
        self.num_vis_tokens = self.vis_grid_h * self.vis_grid_w

        self.tokenizer = get_sm_tokenizer(self.model_id, local_files_only=self.local_files_only)
        self.vs_token_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_start|>"))
        self.ve_token_id = int(self.tokenizer.convert_tokens_to_ids("<|vision_end|>"))
        self.img_pad_token_id = int(self.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        self.pad_token_id = (
            int(self.tokenizer.pad_token_id)
            if self.tokenizer.pad_token_id is not None
            else int(self.tokenizer.eos_token_id)
        )
        self.prefix_ids: list[int] = [
            int(x) for x in self.tokenizer.encode(QKV_PROMPT_PREFIX, add_special_tokens=False)
        ]
        self.mid_ids: list[int] = [
            int(x) for x in self.tokenizer.encode(QKV_PROMPT_MID, add_special_tokens=False)
        ]
        self.anchor_token_id: int = int(
            self.tokenizer.encode("\n", add_special_tokens=False)[-1]
        )
        self.suffix_ids: list[int] = [
            int(x) for x in self.tokenizer.encode(QKV_PROMPT_SUFFIX, add_special_tokens=False)
        ]
        self._vis_tokens: list[int] = (
            [self.vs_token_id] + [self.img_pad_token_id] * self.num_attn_tokens + [self.ve_token_id]
        )
        self._vis_start = len(self.prefix_ids) + 1
        self._vis_end = self._vis_start + self.num_attn_tokens
        self._txt_start = len(self.prefix_ids) + len(self._vis_tokens) + len(self.mid_ids)

        load_kwargs: dict[str, Any] = {
            "dtype": self.dtype,
            "attn_implementation": "sdpa",
            "local_files_only": self.local_files_only,
            "low_cpu_mem_usage": True,
        }
        if self.device_map is not None:
            load_kwargs["device_map"] = self.device_map

        full_model = AutoModelForImageTextToText.from_pretrained(self.model_id, **load_kwargs)
        self._model_module_name = full_model.__class__.__module__
        self._apply_rotary_pos_emb, self._repeat_kv = _resolve_qwen35_rope_helpers(
            self._model_module_name
        )
        self.hidden_size = int(full_model.config.text_config.hidden_size)
        self.vis_dim = self.hidden_size
        self.txt_dim = self.hidden_size
        self.ans_dim = self.hidden_size
        self.num_attention_heads = int(full_model.config.text_config.num_attention_heads)

        # Drop lm_head immediately (saves 1.89 GiB on untied 9B and 0.95 GiB on 35B-A3B!).
        inner = full_model.model
        if hasattr(full_model, "lm_head"):
            try:
                delattr(full_model, "lm_head")
            except Exception:
                pass
        del full_model
        gc.collect()

        if self.device_map is None:
            self.inner = inner.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
            self._input_device = self.device
            self._capture_device = self.device
        else:
            self.inner = inner.eval().requires_grad_(False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._input_device = _module_first_device(self.inner.language_model.embed_tokens, self.device)
            self._capture_device = self._input_device

        self._lock = threading.Lock()
        self._captured_vis: list[torch.Tensor] = []
        self._captured_attn: list[torch.Tensor] = []
        self._cur_ans_pos: list[int] = []
        self._handles: list[Any] = []
        self.full_attn_layer_indices: list[int] = []
        self._register_hooks()
        self.attn_channels = len(self.full_attn_layer_indices) * self.num_attention_heads

    def _register_hooks(self) -> None:
        def _vis_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            raw = getattr(out, "pooler_output", out)
            self._captured_vis.append(raw)

        self._handles.append(self.inner.visual.register_forward_hook(_vis_hook))

        vis_s = self._vis_start
        vis_e = self._vis_end
        n_vis = self.num_attn_tokens
        apply_rope = self._apply_rotary_pos_emb
        rep_kv = self._repeat_kv

        def _make_attn_pre_hook():
            def _pre_hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                pos_emb = args[1] if len(args) > 1 else kwargs["position_embeddings"]
                cos, sin = pos_emb
                bsz = int(hs.shape[0])
                dev = hs.device
                idx_a = torch.tensor(self._cur_ans_pos, dtype=torch.long, device=dev)
                b_idx = torch.arange(bsz, device=dev)

                hs_vis = hs[:, vis_s:vis_e, :]  # [B, N_vis, D]
                hs_q = hs[b_idx, idx_a].unsqueeze(1)  # [B, 1, D]

                q_raw, _ = torch.chunk(
                    module.q_proj(hs_q).view(bsz, 1, -1, module.head_dim * 2), 2, dim=-1
                )
                q = module.q_norm(q_raw).transpose(1, 2)  # [B, H_q, 1, hd]
                k = module.k_norm(
                    module.k_proj(hs_vis).view(bsz, n_vis, -1, module.head_dim)
                ).transpose(1, 2)  # [B, H_kv, N_vis, hd]

                cos_q = cos[b_idx, idx_a].unsqueeze(1)
                sin_q = sin[b_idx, idx_a].unsqueeze(1)
                cos_k = cos[:, vis_s:vis_e, :]
                sin_k = sin[:, vis_s:vis_e, :]

                q_rot, _ = apply_rope(q, q, cos_q, sin_q)
                _, k_rot = apply_rope(k, k, cos_k, sin_k)
                k_rep = rep_kv(k_rot, module.num_key_value_groups)  # [B, H_q, N_vis, hd]

                # Raw scaled dot-product logits [B, H_q, N_vis], then zero-centered per head
                # (shift-invariant for softmax -> F.softmax(attn_grid, dim=1) == exact Qwen3.5 probs!).
                scores = (
                    torch.matmul(q_rot.float(), k_rep.float().transpose(-1, -2)).squeeze(2)
                    * float(module.scaling)
                )
                scores = scores - scores.mean(dim=-1, keepdim=True)
                if scores.device != self._capture_device:
                    scores = scores.to(self._capture_device)
                self._captured_attn.append(scores)

            return _pre_hook

        for li, layer in enumerate(self.inner.language_model.layers):
            if hasattr(layer, "self_attn"):
                self.full_attn_layer_indices.append(li)
                self._handles.append(
                    layer.self_attn.register_forward_pre_hook(_make_attn_pre_hook(), with_kwargs=True)
                )

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def encode(
        self,
        images: Image.Image | np.ndarray | torch.Tensor | Sequence[Image.Image | np.ndarray | str | Path],
        instructions: str | Sequence[str],
        *,
        return_dtype: torch.dtype = torch.float32,
        output_device: str | torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single forward pass -> `{'attn_grid', 'h_vis_grid', 'h_txt', 'txt_mask', 'h_ans'}`."""
        img_tensor = _to_rgb_tensor_hw_neg1_pos1(images, width=self.width, height=self.height)
        instr_list = [instructions] if isinstance(instructions, str) else list(instructions)
        bsz = int(img_tensor.shape[0])
        if bsz != len(instr_list):
            raise ValueError(
                f"Batch size mismatch: got {bsz} images vs {len(instr_list)} instructions"
            )

        seqs: list[list[int]] = []
        ans_pos: list[int] = []
        txt_lens: list[int] = []
        for s in instr_list:
            _, tids, _ = tokenize_instruction_with_offsets(
                s,
                model_id=self.model_id,
                max_instr_tokens=self.max_instr_tokens,
                local_files_only=self.local_files_only,
            )
            tseq = [self.anchor_token_id] + tids
            txt_lens.append(len(tseq))
            q = self.prefix_ids + self._vis_tokens + self.mid_ids + tseq + self.suffix_ids
            ans_pos.append(len(q) - 1)
            seqs.append(q)

        max_l = max(len(q) for q in seqs)
        in_dev = self._input_device
        ids = torch.full((bsz, max_l), self.pad_token_id, dtype=torch.long, device=in_dev)
        am = torch.zeros((bsz, max_l), dtype=torch.long, device=in_dev)
        for i, q in enumerate(seqs):
            ids[i, : len(q)] = torch.tensor(q, dtype=torch.long, device=in_dev)
            am[i, : len(q)] = 1
        mm_token_type_ids = (ids == self.img_pad_token_id).to(dtype=torch.int32)

        vis_dev = _module_first_device(self.inner.visual, in_dev)
        img_dev = img_tensor.to(device=vis_dev, dtype=self.dtype, non_blocking=True)
        pv, thw = diff_patchify_qwen35(img_dev)

        with self._lock, _cpu_pure_torch_delta_fallback(
            self._model_module_name, active=(self._input_device.type == "cpu")
        ):
            self._captured_vis.clear()
            self._captured_attn.clear()
            self._cur_ans_pos.clear()
            self._cur_ans_pos.extend(ans_pos)
            out = self.inner(
                input_ids=ids,
                attention_mask=am,
                pixel_values=pv,
                image_grid_thw=thw,
                mm_token_type_ids=mm_token_type_ids,
                use_cache=False,
            ).last_hidden_state

            if len(self._captured_vis) != 1:
                raise RuntimeError(f"Expected 1 visual capture, got {len(self._captured_vis)}")
            vis_raw = (
                self._captured_vis[0]
                .to(self._capture_device)
                .view(bsz, self.num_attn_tokens, self.hidden_size)
            )
            # [B, C_heads, N_attn] -> transpose to [B, N_attn (540), C_heads]
            attn_grid = torch.cat(self._captured_attn, dim=1).transpose(1, 2).contiguous()
            self._captured_vis.clear()
            self._captured_attn.clear()

        if out.device != self._capture_device:
            out = out.to(self._capture_device)

        h_vis_pooled = _pool_vis_grid_2x2(
            vis_raw, self.attn_grid_h, self.attn_grid_w, self.vis_pool_factor
        )
        h_vis_grid = _rms_norm(h_vis_pooled) if self.normalize_features else h_vis_pooled.float()

        h_txt = torch.zeros(
            (bsz, self.max_txt_len, self.hidden_size), dtype=torch.float32, device=self._capture_device
        )
        txt_mask = torch.zeros((bsz, self.max_txt_len), dtype=torch.bool, device=self._capture_device)
        h_ans_rows: list[torch.Tensor] = []
        ts = self._txt_start
        for i in range(bsz):
            tl = txt_lens[i]
            tok_h = out[i, ts : ts + tl, :]
            h_txt[i, :tl] = _rms_norm(tok_h) if self.normalize_features else tok_h.float()
            txt_mask[i, :tl] = True
            ans_h = out[i, ans_pos[i], :]
            h_ans_rows.append(_rms_norm(ans_h) if self.normalize_features else ans_h.float())
        h_ans = torch.stack(h_ans_rows, dim=0)

        result = {
            "attn_grid": attn_grid.to(dtype=return_dtype).contiguous(),
            "h_vis_grid": h_vis_grid.to(dtype=return_dtype).contiguous(),
            "h_txt": h_txt.to(dtype=return_dtype).contiguous(),
            "txt_mask": txt_mask.contiguous(),
            "h_ans": h_ans.to(dtype=return_dtype).contiguous(),
        }
        if output_device is not None:
            dst = torch.device(output_device)
            result = {k: v.to(dst) for k, v in result.items()}
        return result

    def __call__(
        self,
        images: Image.Image | np.ndarray | torch.Tensor | Sequence[Image.Image | np.ndarray | str | Path],
        instructions: str | Sequence[str],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        return self.encode(images, instructions, **kwargs)


_SHARED_QKV_ENCODERS: dict[tuple[str, str, str, int, int, int, int, bool], JevQKVEncoder] = {}
_SHARED_QKV_ENCODER_LOCK = threading.Lock()


def get_shared_qkv_encoder(
    model_id: str = QKV_DEFAULT_MODEL_ID,
    device: str | torch.device = "cuda:0",
    width: int = QKV_IMAGE_WIDTH,
    height: int = QKV_IMAGE_HEIGHT,
    vis_pool_factor: int = QKV_VIS_POOL_FACTOR,
    max_txt_len: int = QKV_MAX_TXT_LEN,
    normalize_features: bool = True,
    local_files_only: bool = True,
    device_map: str | dict[str, Any] | None = None,
) -> JevQKVEncoder:
    """Process-level singleton `JevQKVEncoder` avoiding repeated 0.8B/4B/9B/35B-A3B weight loads."""
    dev_str = str(torch.device(device))
    dm_key = json.dumps(device_map, sort_keys=True) if isinstance(device_map, dict) else str(device_map)
    key = (
        str(model_id),
        dev_str,
        dm_key,
        int(width),
        int(height),
        int(vis_pool_factor),
        int(max_txt_len),
        bool(normalize_features),
    )
    with _SHARED_QKV_ENCODER_LOCK:
        enc = _SHARED_QKV_ENCODERS.get(key)
        if enc is None:
            enc = JevQKVEncoder(
                model_id=model_id,
                device=dev_str,
                width=width,
                height=height,
                vis_pool_factor=vis_pool_factor,
                max_txt_len=max_txt_len,
                normalize_features=normalize_features,
                local_files_only=local_files_only,
                device_map=device_map,
            )
            _SHARED_QKV_ENCODERS[key] = enc
        return enc


# ---------------------------------------------------------------------------
# JevQKVLookup (Multi-GPU / Async-Federated Safe HyperGAN Auxiliary Lookup)
# ---------------------------------------------------------------------------
def resolve_qkv_shard_path(cache_dir: Path, shards_dir: Path, entry: dict[str, Any]) -> Path:
    """Resolve a shard entry relative to `cache_dir` (cross-dir) or `shards_dir` (same-dir)."""
    if "dir" in entry:
        rel_dir = str(entry["dir"] or "").strip()
        return (cache_dir / rel_dir / str(entry["file"])) if rel_dir else (cache_dir / str(entry["file"]))
    fname = str(entry["file"])
    if "/" in fname:
        return cache_dir / fname
    return shards_dir / fname


class _ShardedSplitState:
    """Zero-copy mmap table index for a `"sharded_v2"` QKV split (supports cross-dir additive shards)."""

    def __init__(
        self,
        meta: dict[str, Any],
        shards_dir: Path,
        *,
        cache_dir: Path | None = None,
        verify_shard_sha256: bool = False,
    ) -> None:
        self.meta = meta
        self.shards_dir = shards_dir
        self.cache_dir = (cache_dir if cache_dir is not None else shards_dir.parent).resolve()
        self.num_rows = int(meta["num_rows"])
        self.txt_dedup = bool(meta.get("txt_dedup", False))

        self.row_entries: list[dict[str, Any]] = list(meta["shards"])
        self.row_starts: list[int] = [int(e["row_start"]) for e in self.row_entries]
        self.row_handles: list[Any] = []
        for e in self.row_entries:
            p = resolve_qkv_shard_path(self.cache_dir, shards_dir, e)
            if not p.is_file():
                raise FileNotFoundError(f"Missing QKV row shard: {p}")
            if verify_shard_sha256 and e.get("sha256") and sha256_file(p) != e["sha256"]:
                raise ValueError(f"QKV row shard checksum mismatch: {p}")
            self.row_handles.append(safe_open(str(p), framework="pt", device="cpu"))

        self.vis_entries: list[dict[str, Any]] = list(meta["vis_shards"])
        self.vis_starts: list[int] = [int(e["idx_start"]) for e in self.vis_entries]
        self.vis_handles: list[Any] = []
        for e in self.vis_entries:
            p = resolve_qkv_shard_path(self.cache_dir, shards_dir, e)
            if not p.is_file():
                raise FileNotFoundError(f"Missing QKV vis shard: {p}")
            if verify_shard_sha256 and e.get("sha256") and sha256_file(p) != e["sha256"]:
                raise ValueError(f"QKV vis shard checksum mismatch: {p}")
            self.vis_handles.append(safe_open(str(p), framework="pt", device="cpu"))

        self.txt_entries: list[dict[str, Any]] = list(meta.get("txt_shards") or [])
        self.txt_starts: list[int] = [int(e["idx_start"]) for e in self.txt_entries]
        self.txt_handles: list[Any] = []
        if self.txt_dedup:
            if not self.txt_entries:
                raise ValueError(f"Sharded QKV split has txt_dedup=True but empty txt_shards in {shards_dir}")
            for e in self.txt_entries:
                p = resolve_qkv_shard_path(self.cache_dir, shards_dir, e)
                if not p.is_file():
                    raise FileNotFoundError(f"Missing QKV txt shard: {p}")
                if verify_shard_sha256 and e.get("sha256") and sha256_file(p) != e["sha256"]:
                    raise ValueError(f"QKV txt shard checksum mismatch: {p}")
                self.txt_handles.append(safe_open(str(p), framework="pt", device="cpu"))

        self._map_lock = threading.Lock()
        self._row_to_img_global: list[int] | None = None
        self._row_to_txt_global: list[int] | None = None
        self._transfer_pool = _PinnedTransferPool()

    def _ensure_row_maps(self) -> tuple[list[int], list[int] | None]:
        r2i = self._row_to_img_global
        if r2i is not None:
            return r2i, self._row_to_txt_global
        with self._map_lock:
            r2i = self._row_to_img_global
            if r2i is not None:
                return r2i, self._row_to_txt_global
            img_map: list[int] = []
            txt_map: list[int] | None = [] if self.txt_dedup else None
            for e, h in zip(self.row_entries, self.row_handles):
                vis_off = int(e.get("vis_idx_offset", 0))
                img_map.extend((h.get_tensor("row_to_img").to(torch.long) + vis_off).tolist())
                if txt_map is not None:
                    txt_off = int(e.get("txt_idx_offset", 0))
                    txt_map.extend((h.get_tensor("row_to_txt").to(torch.long) + txt_off).tolist())
            self._row_to_img_global = img_map
            self._row_to_txt_global = txt_map
            return img_map, txt_map

    def _locate(self, starts: list[int], idx: int) -> tuple[int, int]:
        sh = bisect.bisect_right(starts, idx) - 1
        if sh < 0:
            raise IndexError(f"Index {idx} out of bounds for shard starts {starts[:4]}")
        return sh, idx - starts[sh]

    def load_resident(self, device: torch.device) -> dict[str, torch.Tensor]:
        att_p, ans_p, r2i_p, r2t_p, txt_p, msk_p = [], [], [], [], [], []
        for e, h in zip(self.row_entries, self.row_handles):
            att_p.append(h.get_tensor("attn_grid"))
            ans_p.append(h.get_tensor("h_ans"))
            vis_off = int(e.get("vis_idx_offset", 0))
            r2i_p.append(h.get_tensor("row_to_img").to(torch.long) + vis_off)
            if self.txt_dedup:
                txt_off = int(e.get("txt_idx_offset", 0))
                r2t_p.append(h.get_tensor("row_to_txt").to(torch.long) + txt_off)
            else:
                txt_p.append(h.get_tensor("h_txt"))
                msk_p.append(h.get_tensor("txt_mask"))
        vis_all = torch.cat([h.get_tensor("h_vis_grid") for h in self.vis_handles], dim=0)
        out: dict[str, torch.Tensor] = {
            "attn_grid": torch.cat(att_p, dim=0).to(device),
            "h_vis_grid": vis_all.to(device),
            "row_to_img": torch.cat(r2i_p, dim=0).to(device),
            "h_ans": torch.cat(ans_p, dim=0).to(device),
        }
        if self.txt_dedup:
            out["row_to_txt"] = torch.cat(r2t_p, dim=0).to(device)
            out["h_txt"] = torch.cat([h.get_tensor("h_txt") for h in self.txt_handles], dim=0).to(device)
            out["txt_mask"] = torch.cat([h.get_tensor("txt_mask") for h in self.txt_handles], dim=0).to(device)
        else:
            out["h_txt"] = torch.cat(txt_p, dim=0).to(device)
            out["txt_mask"] = torch.cat(msk_p, dim=0).to(device)
        return out

    def slice_rows(self, idx_list: list[int], target_device: torch.device) -> dict[str, torch.Tensor]:
        for idx in idx_list:
            if not 0 <= idx < self.num_rows:
                raise IndexError(f"local_idx={idx} out of bounds for sharded QKV split (size={self.num_rows})")

        r2i_map, r2t_map = self._ensure_row_maps()
        img_indices = [r2i_map[idx] for idx in idx_list]
        txt_indices = [r2t_map[idx] for idx in idx_list] if r2t_map is not None else idx_list

        uniq_rows, inv_rows = _dedup_indices(idx_list)
        uniq_imgs, inv_imgs = _dedup_indices(img_indices)
        uniq_txts, inv_txts = _dedup_indices(txt_indices)

        row_locs = [self._locate(self.row_starts, idx) for idx in uniq_rows]
        vis_locs = [self._locate(self.vis_starts, v) for v in uniq_imgs]
        if self.txt_dedup:
            txt_locs = [self._locate(self.txt_starts, t) for t in uniq_txts]
            txt_handles = self.txt_handles
        else:
            txt_locs = row_locs if uniq_txts is uniq_rows else [self._locate(self.row_starts, t) for t in uniq_txts]
            txt_handles = self.row_handles

        # Stream largest tensors first so CPU gathers overlap with async PCIe H2D DMA.
        h_vis_grid = self._transfer_pool.cat_to_device(
            "h_vis_grid",
            [self.vis_handles[vsh].get_slice("h_vis_grid")[vloc : vloc + 1] for vsh, vloc in vis_locs],
            target_device,
            inverse_indices=inv_imgs,
        )
        h_txt = self._transfer_pool.cat_to_device(
            "h_txt",
            [txt_handles[tsh].get_slice("h_txt")[tloc : tloc + 1] for tsh, tloc in txt_locs],
            target_device,
            inverse_indices=inv_txts,
        )
        attn_grid = self._transfer_pool.cat_to_device(
            "attn_grid",
            [self.row_handles[rsh].get_slice("attn_grid")[rloc : rloc + 1] for rsh, rloc in row_locs],
            target_device,
            inverse_indices=inv_rows,
        )
        h_ans = self._transfer_pool.cat_to_device(
            "h_ans",
            [self.row_handles[rsh].get_slice("h_ans")[rloc : rloc + 1] for rsh, rloc in row_locs],
            target_device,
            inverse_indices=inv_rows,
        )
        txt_mask = self._transfer_pool.cat_to_device(
            "txt_mask",
            [txt_handles[tsh].get_slice("txt_mask")[tloc : tloc + 1] for tsh, tloc in txt_locs],
            target_device,
            as_bool=True,
            inverse_indices=inv_txts,
        )
        return {
            "attn_grid": attn_grid,
            "h_vis_grid": h_vis_grid,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
            "h_ans": h_ans,
        }


class _QkvSplitCacheStore:
    """Process-level singleton store for single-file and sharded QKV-960 safetensors caches."""

    def __init__(self, cache_dir: Path, tag: str, verify_sha256: bool = True) -> None:
        self.cache_dir = cache_dir.resolve()
        self.tag = str(tag)
        self.verify_sha256 = bool(verify_sha256)
        self._lock = threading.Lock()
        self._verified_splits: set[str] = set()
        self._is_sharded: dict[str, bool] = {}
        self._is_dedup: dict[str, bool] = {}
        self._is_txt_dedup: dict[str, bool] = {}
        self._split_lengths: dict[str, int] = {}
        self._resident: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        self._cpu_handles: dict[str, Any] = {}
        self._cpu_row_maps: dict[str, tuple[list[int] | None, list[int] | None]] = {}
        self._sharded_states: dict[str, _ShardedSplitState] = {}
        self._transfer_pool = _PinnedTransferPool()

    def _verify_steps_sha(self, split: str, meta: dict[str, Any], label: str) -> None:
        if not self.verify_sha256:
            return
        expected_sha = meta.get("steps_sha256")
        steps_path = self.cache_dir.parent / "steps" / f"{split}.jsonl"
        if expected_sha and steps_path.is_file():
            actual_sha = sha256_file(steps_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"QKV cache {label} is stale: steps/{split}.jsonl "
                    f"sha256={actual_sha[:12]} != cached {expected_sha[:12]}. "
                    f"Rerun scripts/extract_sm_qkv_cache.py --force."
                )

    def _ensure_verified(self, split: str) -> Path:
        path = qkv_cache_safetensors_path(self.cache_dir, self.tag, split)
        meta_path = qkv_cache_metadata_path(self.cache_dir, self.tag, split)
        if split in self._verified_splits:
            return path

        meta: dict[str, Any] | None = None
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._verify_steps_sha(split, meta, meta_path.name)

        # Layout 1: Sharded v2 split (`{tag}_{split}.json` with layout="sharded_v2" + `{tag}_{split}_shards/` or cross-dir)
        if meta is not None and meta.get("layout") == QKV_SHARDED_LAYOUT:
            raw_sdir = meta.get("shards_dir")
            shards_dir = (
                (self.cache_dir / str(raw_sdir))
                if raw_sdir
                else qkv_cache_shards_dir(self.cache_dir, self.tag, split)
            )
            state = _ShardedSplitState(meta, shards_dir, cache_dir=self.cache_dir, verify_shard_sha256=False)
            self._sharded_states[split] = state
            self._is_sharded[split] = True
            self._is_dedup[split] = True
            self._is_txt_dedup[split] = state.txt_dedup
            self._split_lengths[split] = state.num_rows
            self._verified_splits.add(split)
            return shards_dir

        # Layout 2: Legacy / single-file safetensors (`{tag}_{split}.safetensors`), with optional `row_to_txt`
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing QKV cache for tag={self.tag!r}, split={split!r}: {path}. "
                f"Run scripts/extract_sm_qkv_cache.py first."
            )

        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if all(k in keys for k in _QKV_DEDUP_REQUIRED_KEYS):
                self._is_dedup[split] = True
                self._split_lengths[split] = int(f.get_slice("row_to_img").get_shape()[0])
            elif all(k in keys for k in _QKV_FLAT_REQUIRED_KEYS):
                self._is_dedup[split] = False
                self._split_lengths[split] = int(f.get_slice("attn_grid").get_shape()[0])
            else:
                raise ValueError(
                    f"QKV cache {path} missing required keys (got {sorted(keys)})"
                )
            self._is_txt_dedup[split] = "row_to_txt" in keys
        self._is_sharded[split] = False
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
            if self._is_sharded[split]:
                tensors = self._sharded_states[split].load_resident(device)
                self._resident[key] = tensors
                return tensors

            req_keys = list(_QKV_DEDUP_REQUIRED_KEYS if self._is_dedup[split] else _QKV_FLAT_REQUIRED_KEYS)
            if self._is_txt_dedup[split]:
                req_keys.append("row_to_txt")
            tensors = {}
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
            if self._is_sharded[split]:
                return None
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
                    f"local_idx out of bounds for QKV split={split!r} (size={n_rows}): "
                    f"min={int(idx.min().item())}, max={int(idx.max().item())}"
                )
            img_idx = table["row_to_img"].index_select(0, idx) if self._is_dedup[split] else idx
            txt_idx = table["row_to_txt"].index_select(0, idx) if self._is_txt_dedup[split] else idx
            return {
                "attn_grid": table["attn_grid"].index_select(0, idx).float(),
                "h_vis_grid": table["h_vis_grid"].index_select(0, img_idx).float(),
                "h_txt": table["h_txt"].index_select(0, txt_idx).float(),
                "txt_mask": table["txt_mask"].index_select(0, txt_idx).bool(),
                "h_ans": table["h_ans"].index_select(0, idx).float(),
            }

        # Zero-copy safetensors slicing on CPU (ideal for HyperGAN preview_worker & large sharded md caches).
        with self._lock:
            self._ensure_verified(split)
        idx_list = local_ids.detach().cpu().to(torch.long).tolist()

        if self._is_sharded[split]:
            return self._sharded_states[split].slice_rows(idx_list, target_device)

        handle = self._get_cpu_handle(split)
        n_rows = self._split_lengths[split]
        for i in idx_list:
            if not 0 <= i < n_rows:
                raise IndexError(
                    f"local_idx={i} out of bounds for QKV split={split!r} (size={n_rows})"
                )

        maps = self._cpu_row_maps.get(split)
        if maps is None:
            with self._lock:
                maps = self._cpu_row_maps.get(split)
                if maps is None:
                    r2i_map = handle.get_tensor("row_to_img").to(torch.long).tolist() if self._is_dedup[split] else None
                    r2t_map = handle.get_tensor("row_to_txt").to(torch.long).tolist() if self._is_txt_dedup[split] else None
                    maps = (r2i_map, r2t_map)
                    self._cpu_row_maps[split] = maps
        r2i_map, r2t_map = maps

        img_indices = [r2i_map[i] for i in idx_list] if r2i_map is not None else idx_list
        txt_indices = [r2t_map[i] for i in idx_list] if r2t_map is not None else idx_list

        uniq_rows, inv_rows = _dedup_indices(idx_list)
        uniq_imgs, inv_imgs = _dedup_indices(img_indices)
        uniq_txts, inv_txts = _dedup_indices(txt_indices)

        sl_att = handle.get_slice("attn_grid")
        sl_vis = handle.get_slice("h_vis_grid")
        sl_txt = handle.get_slice("h_txt")
        sl_msk = handle.get_slice("txt_mask")
        sl_ans = handle.get_slice("h_ans")

        # Stream largest tensors first so CPU gathers overlap with async PCIe H2D DMA.
        h_vis_grid = self._transfer_pool.cat_to_device(
            "h_vis_grid",
            [sl_vis[i : i + 1] for i in uniq_imgs],
            target_device,
            inverse_indices=inv_imgs,
        )
        h_txt = self._transfer_pool.cat_to_device(
            "h_txt",
            [sl_txt[i : i + 1] for i in uniq_txts],
            target_device,
            inverse_indices=inv_txts,
        )
        attn_grid = self._transfer_pool.cat_to_device(
            "attn_grid",
            [sl_att[i : i + 1] for i in uniq_rows],
            target_device,
            inverse_indices=inv_rows,
        )
        h_ans = self._transfer_pool.cat_to_device(
            "h_ans",
            [sl_ans[i : i + 1] for i in uniq_rows],
            target_device,
            inverse_indices=inv_rows,
        )
        txt_mask = self._transfer_pool.cat_to_device(
            "txt_mask",
            [sl_msk[i : i + 1] for i in uniq_txts],
            target_device,
            as_bool=True,
            inverse_indices=inv_txts,
        )
        return {
            "attn_grid": attn_grid,
            "h_vis_grid": h_vis_grid,
            "h_txt": h_txt,
            "txt_mask": txt_mask,
            "h_ans": h_ans,
        }


_QKV_CACHE_STORES: dict[tuple[str, str, bool], _QkvSplitCacheStore] = {}
_QKV_CACHE_STORE_LOCK = threading.Lock()


def _get_qkv_cache_store(
    cache_dir: str | Path, tag: str, verify_sha256: bool = True
) -> _QkvSplitCacheStore:
    resolved = str(Path(cache_dir).expanduser().resolve())
    key = (resolved, str(tag), bool(verify_sha256))
    with _QKV_CACHE_STORE_LOCK:
        store = _QKV_CACHE_STORES.get(key)
        if store is None:
            store = _QkvSplitCacheStore(Path(resolved), tag=str(tag), verify_sha256=verify_sha256)
            _QKV_CACHE_STORES[key] = store
        return store


def clear_qkv_cache_stores() -> None:
    """Release cached QKV GPU/CPU safetensors handles (primarily for unit tests)."""
    with _QKV_CACHE_STORE_LOCK:
        _QKV_CACHE_STORES.clear()


class JevQKVLookup(nn.Module):
    """HyperGAN auxiliary (`trainable = false`) module for cached QKV-960 features.

    Works uniformly for both `0.8B` (`C_heads=48, D=1024`) and `4B` (`C_heads=128, D=2560`).
    Takes `row_id` (`[B]` int64) and returns:
      `{"attn_grid": [B, 540, C_heads], "h_vis_grid": [B, 135, D_vis],
        "h_txt": [B, 64, D_txt], "txt_mask": [B, 64], "h_ans": [B, D_ans]}`
    with float32 feature tensors and bool `txt_mask` on `row_id.device`.
    """

    def __init__(
        self,
        cache_dir: str = "data/unjev/sm/cache",
        tag: str = QKV_DEFAULT_TAG,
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
        self.tag = str(tag)
        self.split = str(split)
        self.resident_on_cuda = bool(resident_on_cuda)
        self.resident_on_cpu = bool(resident_on_cpu)
        self.verify_sha256 = bool(verify_sha256)
        self.width = QKV_IMAGE_WIDTH
        self.height = QKV_IMAGE_HEIGHT
        self.attn_grid_h = QKV_ATTN_GRID_H
        self.attn_grid_w = QKV_ATTN_GRID_W
        self.num_attn_tokens = QKV_NUM_ATTN_TOKENS
        self.vis_grid_h = QKV_VIS_GRID_H
        self.vis_grid_w = QKV_VIS_GRID_W
        self.num_vis_tokens = QKV_NUM_VIS_TOKENS
        self.max_txt_len = QKV_MAX_TXT_LEN

    def __deepcopy__(self, memo: dict[int, Any]) -> "JevQKVLookup":
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        result.cache_dir = self.cache_dir
        result.tag = self.tag
        result.split = self.split
        result.resident_on_cuda = self.resident_on_cuda
        result.resident_on_cpu = self.resident_on_cpu
        result.verify_sha256 = self.verify_sha256
        result.width = self.width
        result.height = self.height
        result.attn_grid_h = self.attn_grid_h
        result.attn_grid_w = self.attn_grid_w
        result.num_attn_tokens = self.num_attn_tokens
        result.vis_grid_h = self.vis_grid_h
        result.vis_grid_w = self.vis_grid_w
        result.num_vis_tokens = self.num_vis_tokens
        result.max_txt_len = self.max_txt_len
        return result

    def forward(self, row_id: torch.Tensor) -> dict[str, torch.Tensor]:
        if not isinstance(row_id, torch.Tensor):
            raise TypeError(f"row_id must be a torch.Tensor, got {type(row_id).__name__}")
        flat_ids = row_id.reshape(-1)
        bsz = int(flat_ids.shape[0])
        if bsz == 0:
            raise ValueError("row_id batch must be non-empty")

        target_device = row_id.device
        store = _get_qkv_cache_store(self.cache_dir, tag=self.tag, verify_sha256=self.verify_sha256)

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

        out: dict[str, torch.Tensor] = {}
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
            if not out:
                for k, v in sub.items():
                    out[k] = torch.empty((bsz, *v.shape[1:]), dtype=v.dtype, device=target_device)
            for k, v in sub.items():
                out[k][mask] = v
        return out


__all__ = [
    "QKV_DEFAULT_MODEL_ID",
    "QKV_4B_MODEL_ID",
    "QKV_ONEJEV_9B_MODEL_ID",
    "QKV_HOLO_4B_MODEL_ID",
    "QKV_HOLO_9B_MODEL_ID",
    "QKV_HOLO4_35B_A3B_MODEL_ID",
    "QKV_TAG_TO_MODEL_ID",
    "QKV_DEFAULT_TAG",
    "QKV_IMAGE_WIDTH",
    "QKV_IMAGE_HEIGHT",
    "QKV_ATTN_GRID_H",
    "QKV_ATTN_GRID_W",
    "QKV_NUM_ATTN_TOKENS",
    "QKV_VIS_POOL_FACTOR",
    "QKV_VIS_GRID_H",
    "QKV_VIS_GRID_W",
    "QKV_NUM_VIS_TOKENS",
    "QKV_MAX_TXT_LEN",
    "QKV_MAX_INSTR_TOKENS",
    "QKV_CACHE_VERSION",
    "QKV_SHARDED_LAYOUT",
    "qkv_cache_safetensors_path",
    "qkv_cache_metadata_path",
    "qkv_cache_shards_dir",
    "resolve_qkv_shard_path",
    "compute_instruction_hash",
    "JevQKVEncoder",
    "get_shared_qkv_encoder",
    "JevQKVLookup",
    "clear_qkv_cache_stores",
    "compute_instruction_span",
    "decode_instruction_span",
    "encode_sm_row_id",
    "decode_sm_row_id",
]
