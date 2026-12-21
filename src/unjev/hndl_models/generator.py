"""HNDL MoE Transformer Generators for unjev/sm (960x576, 30x18 Q_ans@K_vis^T + 15x9 h_vis + h_ans + h_txt).

Implements 3 distinct `.hndl`-defined sparse SwiGLU Mixture-of-Experts Transformer backbones
sharing the exact `JevQKVLookup` / `JevQKVEncoder` 5-key interface and `[B, 142]` (or `[B, K, 142]`)
action codec (`compose_sm_action_tensor`):
  1. `concat201` (`UnjevSmHndlConcat201Generator`): 2x2-folded `attn_grid` + `h_vis_grid` ->
     `[z(1), h_ans(1), spatial(135), txt(64)] = 201` tokens -> 6-layer `.hndl` MaskedAttention +
     SwiGLU-MoE(8, hidden=768, top_k=2) -> 2x2 unfold back to full 30x18 (540) click pointer.
  2. `fullres606` (`UnjevSmHndlFullRes606Generator`): Zero spatial folding before attention ->
     `[z(1), h_ans(1), spatial(540), txt(64)] = 606` tokens -> 4-layer `.hndl` MaskedAttention +
     SwiGLU-MoE(8, hidden=512, top_k=2) -> direct 30x18 (540) click pointer.
  3. `adaln_moe` (`UnjevSmHndlAdaLNMoEGenerator`): DiT-style particle-modulated `.hndl` MoE ->
     201 tokens modulated at every Attention and SwiGLU-MoE layer by `adaln_zero(h, cond_z)`
     (50/50 RMS-balanced particle latent `z` + `h_ans`) -> 2x2 unfold to 30x18 (540) click pointer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from hypergan.hndl_networks import build_network

from unjev.hndl_models.history import ActionHistoryEncoder
from unjev.sm_models.action_codec import (
    SM_ACTION_DIM,
    SM_NUM_ACTION_TYPES,
    SM_NUM_KEYS,
    SM_SPAN_LEN,
    compose_sm_action_tensor,
)
from unjev.sm_models.generator import build_2d_rect_grid_features

HNDL_DIR = Path(__file__).resolve().parent / "hndl"

HndlArchName = Literal["concat201", "fullres606", "adaln_moe"]
AttnFeatureMode = Literal["zscore", "nonorm_global"]

_GEN_HNDL_FILES: dict[str, str] = {
    "concat201": "moe_concat201_g.hndl",
    "fullres606": "moe_fullres606_g.hndl",
    "adaln_moe": "moe_adaln201_g.hndl",
}


def compute_attn_features(attn_grid: torch.Tensor) -> torch.Tensor:
    """Per-head spatial standardization + softmax spikes -> `[B, 540, 2*C_heads]`."""
    attn_z = (attn_grid - attn_grid.mean(dim=1, keepdim=True)) * torch.rsqrt(
        attn_grid.var(dim=1, keepdim=True, unbiased=False) + 1e-5
    )
    attn_p = F.softmax(attn_grid, dim=1) * 20.0
    return torch.cat((attn_z, attn_p), dim=-1)


def compute_attn_features_global(attn_grid: torch.Tensor, global_rms: float = 2.65) -> torch.Tensor:
    """Fixed global-RMS `Q@K` logits + softmax spikes preserving raw peak-vs-flat confidence energy."""
    inv_rms = 1.0 / float(global_rms)
    attn_raw = (attn_grid - attn_grid.mean(dim=1, keepdim=True)) * inv_rms
    attn_p = F.softmax(attn_grid, dim=1) * 20.0
    return torch.cat((attn_raw, attn_p), dim=-1)


def fold_2x2_spatial(x: torch.Tensor, vis_h: int = 9, vis_w: int = 15) -> torch.Tensor:
    """Exact row-major 2x2 fold `[B, (2*vis_h)*(2*vis_w), C]` -> `[B, vis_h*vis_w, 4*C]`."""
    bsz, n_tok, ch = x.shape
    if n_tok != (2 * vis_h) * (2 * vis_w):
        raise ValueError(f"Expected {(2 * vis_h) * (2 * vis_w)} tokens for 2x2 fold, got {n_tok}")
    return (
        x.view(bsz, vis_h, 2, vis_w, 2, ch)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(bsz, vis_h * vis_w, 4 * ch)
    )


def unfold_2x2_spatial(x_4c: torch.Tensor, vis_h: int = 9, vis_w: int = 15) -> torch.Tensor:
    """Exact row-major 2x2 unfold `[B, vis_h*vis_w, 4*C]` -> `[B, (2*vis_h)*(2*vis_w), C]`."""
    bsz, n_tok, c4 = x_4c.shape
    if n_tok != vis_h * vis_w or c4 % 4 != 0:
        raise ValueError(f"Invalid shape {tuple(x_4c.shape)} for 2x2 unfold ({vis_h}x{vis_w})")
    ch = c4 // 4
    return (
        x_4c.view(bsz, vis_h, vis_w, 2, 2, ch)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(bsz, (2 * vis_h) * (2 * vis_w), ch)
    )


class UnjevSmHndlMoEGenerator(nn.Module):
    """ParticleGAN Generator powered by an `.hndl`-defined SwiGLU MoE Transformer."""

    def __init__(
        self,
        arch: HndlArchName = "concat201",
        z_dim: int = 32,
        attn_channels: int = 128,
        vis_dim: int = 2560,
        txt_dim: int = 2560,
        ans_dim: int = 2560,
        d_model: int = 256,
        num_heads: int = 8,
        num_experts: int = 8,
        moe_hidden: int = 768,
        moe_top_k: int = 2,
        attn_grid_h: int = 18,
        attn_grid_w: int = 30,
        vis_grid_h: int = 9,
        vis_grid_w: int = 15,
        max_txt_len: int = SM_SPAN_LEN,
        num_pos_freqs: int = 8,
        attn_feature_mode: AttnFeatureMode = "zscore",
        attn_global_rms: float = 2.65,
        history_len: int = 0,
        ptr_scale: float = 3.0,
        refine_max: float = 0.10,
        gate_unused: bool = True,
        temperature: float = 1.0,
        cloud_chunk_k: int = 4,
    ) -> None:
        super().__init__()
        if arch not in _GEN_HNDL_FILES:
            raise ValueError(f"Unknown HNDL generator arch={arch!r}; expected one of {sorted(_GEN_HNDL_FILES)}")
        if attn_feature_mode not in ("zscore", "nonorm_global"):
            raise ValueError(
                f"Unknown attn_feature_mode={attn_feature_mode!r}; expected 'zscore' or 'nonorm_global'"
            )
        if float(attn_global_rms) <= 0.0:
            raise ValueError(f"attn_global_rms must be > 0, got {attn_global_rms}")
        if d_model % 16 != 0 or moe_hidden % 16 != 0:
            raise ValueError(f"d_model ({d_model}) and moe_hidden ({moe_hidden}) must be multiples of 16 for grouped_mm")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.arch = str(arch)
        self.z_dim = int(z_dim)
        self.attn_channels = int(attn_channels)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.ans_dim = int(ans_dim)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_experts = int(num_experts)
        self.moe_hidden = int(moe_hidden)
        self.moe_top_k = int(moe_top_k)
        self.attn_grid_h = int(attn_grid_h)
        self.attn_grid_w = int(attn_grid_w)
        self.vis_grid_h = int(vis_grid_h)
        self.vis_grid_w = int(vis_grid_w)
        self.max_txt_len = int(max_txt_len)
        self.num_pos_freqs = int(num_pos_freqs)
        self.attn_feature_mode = str(attn_feature_mode)
        self.attn_global_rms = float(attn_global_rms)
        self.history_len = max(0, int(history_len))
        self.ptr_scale = float(ptr_scale)
        self.refine_max = float(refine_max)
        self.gate_unused = bool(gate_unused)
        self.temperature = float(temperature)
        self.cloud_chunk_k = max(1, int(cloud_chunk_k))
        self.action_dim = SM_ACTION_DIM

        self.n_attn_tokens = self.attn_grid_h * self.attn_grid_w  # 540
        self.n_vis_tokens = self.vis_grid_h * self.vis_grid_w  # 135
        self.n_spatial_seq = self.n_attn_tokens if self.arch == "fullres606" else self.n_vis_tokens
        self.seq_len = 2 + self.history_len + self.n_spatial_seq + self.max_txt_len  # 201, 606, or 610

        pos_dim = 2 + 4 * self.num_pos_freqs
        attn_coords, attn_pos = build_2d_rect_grid_features(
            self.attn_grid_h, self.attn_grid_w, num_freqs=self.num_pos_freqs
        )
        vis_coords, vis_pos = build_2d_rect_grid_features(
            self.vis_grid_h, self.vis_grid_w, num_freqs=self.num_pos_freqs
        )
        self.register_buffer("attn_coords", attn_coords, persistent=False)
        self.register_buffer("attn_pos_enc", attn_pos, persistent=False)
        self.register_buffer("vis_coords", vis_coords, persistent=False)
        self.register_buffer("vis_pos_enc", vis_pos, persistent=False)

        # 1. Input Tokenizers (run once per scene, shared across K particles!)
        self.ans_ln = nn.LayerNorm(self.ans_dim)
        self.ans_proj = nn.Linear(self.ans_dim, self.d_model)
        self.ans_out_ln = nn.LayerNorm(self.d_model)

        self.txt_ln = nn.LayerNorm(self.txt_dim)
        self.txt_proj = nn.Linear(self.txt_dim, self.d_model)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_model)
        self.txt_out_ln = nn.LayerNorm(self.d_model)

        self.vis_ln = nn.LayerNorm(self.vis_dim)
        self.vis_proj = nn.Linear(self.vis_dim, self.d_model)

        attn_feat_dim = 2 * self.attn_channels
        self.attn_prior_head = nn.Linear(attn_feat_dim, 1)  # direct pretrained Q@K click prior on 30x18!

        if self.arch == "fullres606":
            self.attn_full_proj = nn.Linear(attn_feat_dim, self.d_model)
            self.spatial_pos_proj = nn.Linear(pos_dim, self.d_model)
            self.spatial_in_ln = nn.LayerNorm(self.d_model)
        else:
            self.attn_fold_proj = nn.Linear(4 * attn_feat_dim, self.d_model)
            self.spatial_pos_proj = nn.Linear(pos_dim, self.d_model)
            self.spatial_in_ln = nn.LayerNorm(self.d_model)
            # 2x2 sub-cell unfold back to full 30x18 (540) precision + local fine skip!
            self.spatial_unfold = nn.Linear(self.d_model, 4 * self.d_model)
            self.fine_attn_skip = nn.Linear(attn_feat_dim, self.d_model)
            self.fine_pos_skip = nn.Linear(pos_dim, self.d_model)
            self.fine_out_ln = nn.LayerNorm(self.d_model)

        # 4 modality token-type embeddings: 0=z, 1=ans, 2=spatial, 3=txt
        self.tok_type_emb = nn.Embedding(4, self.d_model)
        self.history_encoder = (
            ActionHistoryEncoder(
                d_model=self.d_model,
                history_len=self.history_len,
                num_pos_freqs=self.num_pos_freqs,
                use_norm=True,
            )
            if self.history_len > 0
            else None
        )

        # Particle latent projection (exact 50/50 RMS balance with ans_tok)
        self.z_proj = nn.Linear(self.z_dim, self.d_model)
        self.z_out_ln = nn.LayerNorm(self.d_model)

        if self.arch == "adaln_moe":
            self.cond_fuse1 = nn.Linear(2 * self.d_model, self.d_model)
            self.cond_fuse2 = nn.Linear(self.d_model, self.d_model)

        # 2. Native `.hndl` SwiGLU MoE Transformer Backbone (via HyperGAN build_network for autocast safety!)
        self.hndl_file = HNDL_DIR / _GEN_HNDL_FILES[self.arch]
        hndl_source = self.hndl_file.read_text(encoding="utf-8")
        params = {
            "d_model": self.d_model,
            "heads": self.num_heads,
            "experts": self.num_experts,
            "hidden": self.moe_hidden,
            "top_k": self.moe_top_k,
        }
        if self.arch == "adaln_moe":
            input_shape = {
                "tokens": ["B", self.seq_len, self.d_model],
                "mask": ["B", self.seq_len],
                "cond": ["B", self.d_model],
            }
            input_dtype = {"tokens": "float32", "mask": "bool", "cond": "float32"}
        else:
            input_shape = {
                "tokens": ["B", self.seq_len, self.d_model],
                "mask": ["B", self.seq_len],
            }
            input_dtype = {"tokens": "float32", "mask": "bool"}

        self.backbone = build_network(
            hndl_source,
            input_shape=input_shape,
            output_shape=["B", self.seq_len, self.d_model],
            parameters=params,
            input_dtype=input_dtype,
        )

        # 3. Action Readout Heads (Pointer over 30x18=540 + Refine + Action-Type + Scroll + Key + Span)
        self.dec_proj = nn.Linear(4 * self.d_model, self.d_model)
        self.dec_ln = nn.LayerNorm(self.d_model)

        self.spatial_k_ln = nn.LayerNorm(self.d_model)
        self.spatial_k = nn.Linear(self.d_model, self.d_model)
        self.ptr_q_ln = nn.LayerNorm(self.d_model)
        self.ptr_q = nn.Linear(self.d_model, self.d_model)
        self.xy_refine_fc1 = nn.Linear(2 * self.d_model, self.d_model)
        self.xy_refine_fc2 = nn.Linear(self.d_model, 2)

        self.action_type_head = nn.Linear(self.d_model, SM_NUM_ACTION_TYPES)
        self.scroll_head = nn.Linear(self.d_model, 1)
        self.key_head = nn.Linear(self.d_model, SM_NUM_KEYS)

        self.span_k_ln = nn.LayerNorm(self.d_model)
        self.span_start_k = nn.Linear(self.d_model, self.d_model)
        self.span_end_k = nn.Linear(self.d_model, self.d_model)
        self.span_start_q = nn.Linear(self.d_model, self.d_model)
        self.span_end_q = nn.Linear(2 * self.d_model, self.d_model)

    def _prepare_scene_tokens(
        self,
        attn_grid: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None,
        h_ans: torch.Tensor | None,
        prev_actions: torch.Tensor | None = None,
        prev_mask: torch.Tensor | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Any, ...]:
        bsz = attn_grid.shape[0]
        attn_f = attn_grid.to(device=device, dtype=dtype)
        vis_f = h_vis_grid.to(device=device, dtype=dtype)
        txt_f = h_txt.to(device=device, dtype=dtype)
        l_txt = txt_f.shape[1]
        if l_txt != self.max_txt_len:
            raise ValueError(f"Expected txt length {self.max_txt_len}, got {l_txt}")

        if txt_mask is None:
            txt_mask_b = torch.ones((bsz, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = txt_mask.to(device=device, dtype=torch.bool)
        mask_f = txt_mask_b.to(dtype=dtype)

        if self.attn_feature_mode == "nonorm_global":
            attn_in = compute_attn_features_global(attn_f, global_rms=self.attn_global_rms)  # [B, 540, 2*C]
        else:
            attn_in = compute_attn_features(attn_f)  # [B, 540, 2*C]
        attn_prior = self.attn_prior_head(attn_in).squeeze(-1)  # [B, 540]

        if h_ans is None:
            ans_tok = torch.zeros((bsz, self.d_model), device=device, dtype=dtype)
        else:
            ans_tok = self.ans_out_ln(self.ans_proj(self.ans_ln(h_ans.to(device=device, dtype=dtype))))

        pos_idx = torch.arange(l_txt, device=device, dtype=torch.long)
        txt_raw = self.txt_proj(self.txt_ln(txt_f)) + self.txt_pos_emb(pos_idx).unsqueeze(0)
        txt_tok = (self.txt_out_ln(txt_raw) + self.tok_type_emb.weight[3].view(1, 1, -1)) * mask_f.unsqueeze(-1)

        vis_proj = self.vis_proj(self.vis_ln(vis_f))  # [B, 135, D]
        if self.arch == "fullres606":
            vis_2d = vis_proj.view(bsz, self.vis_grid_h, self.vis_grid_w, self.d_model).permute(0, 3, 1, 2).contiguous()
            vis_up = (
                F.interpolate(vis_2d, size=(self.attn_grid_h, self.attn_grid_w), mode="bilinear", align_corners=False)
                .permute(0, 2, 3, 1)
                .reshape(bsz, self.n_attn_tokens, self.d_model)
            )
            sp_pos = self.spatial_pos_proj(self.attn_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
            sp_tok = self.spatial_in_ln(vis_up + self.attn_full_proj(attn_in) + sp_pos)
        else:
            attn_fold = fold_2x2_spatial(attn_in, self.vis_grid_h, self.vis_grid_w)  # [B, 135, 8*C]
            sp_pos = self.spatial_pos_proj(self.vis_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
            sp_tok = self.spatial_in_ln(vis_proj + self.attn_fold_proj(attn_fold) + sp_pos)

        sp_tok = sp_tok + self.tok_type_emb.weight[2].view(1, 1, -1)
        ans_seq_tok = ans_tok + self.tok_type_emb.weight[1].view(1, -1)
        if self.history_encoder is not None:
            hist_tok, prev_mask_b = self.history_encoder(
                prev_actions, prev_mask, txt_tok, device=device, dtype=dtype
            )
        else:
            hist_tok = None
            prev_mask_b = None
        return attn_in, attn_prior, ans_tok, ans_seq_tok, sp_tok, txt_tok, txt_mask_b, hist_tok, prev_mask_b

    def _decode_chunk(
        self,
        z_chunk: torch.Tensor,
        attn_in: torch.Tensor,
        attn_prior: torch.Tensor,
        ans_tok: torch.Tensor,
        ans_seq_tok: torch.Tensor,
        sp_tok: torch.Tensor,
        txt_tok: torch.Tensor,
        txt_mask_b: torch.Tensor,
        hist_tok: torch.Tensor | None = None,
        prev_mask_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bk = z_chunk.shape[0]
        device = z_chunk.device
        dtype = z_chunk.dtype
        mask_f = txt_mask_b.to(dtype=dtype)

        z_emb = self.z_out_ln(self.z_proj(z_chunk))  # [BK, D]
        z_seq_tok = z_emb + self.tok_type_emb.weight[0].view(1, -1)

        if hist_tok is not None and prev_mask_b is not None:
            tokens = torch.cat((z_seq_tok.unsqueeze(1), ans_seq_tok.unsqueeze(1), hist_tok, sp_tok, txt_tok), dim=1)
            seq_mask = torch.cat(
                (
                    torch.ones((bk, 2), dtype=torch.bool, device=device),
                    prev_mask_b,
                    torch.ones((bk, self.n_spatial_seq), dtype=torch.bool, device=device),
                    txt_mask_b,
                ),
                dim=1,
            )
            sp_off = 2 + self.history_len
        else:
            tokens = torch.cat((z_seq_tok.unsqueeze(1), ans_seq_tok.unsqueeze(1), sp_tok, txt_tok), dim=1)
            prefix_mask = torch.ones((bk, 2 + self.n_spatial_seq), dtype=torch.bool, device=device)
            seq_mask = torch.cat((prefix_mask, txt_mask_b), dim=1)
            sp_off = 2

        if self.arch == "adaln_moe":
            cond_z = F.gelu(self.cond_fuse1(torch.cat((z_emb, ans_tok), dim=-1)))
            cond_z = cond_z + F.gelu(self.cond_fuse2(cond_z))
            h_out = self.backbone(tokens=tokens, mask=seq_mask, cond=cond_z)
        else:
            h_out = self.backbone(tokens=tokens, mask=seq_mask)

        h_z = h_out[:, 0, :]
        h_ans_out = h_out[:, 1, :]
        h_sp = h_out[:, sp_off : sp_off + self.n_spatial_seq, :]
        h_txt_out = h_out[:, sp_off + self.n_spatial_seq :, :] * mask_f.unsqueeze(-1)

        sp_pool = h_sp.mean(dim=1)
        mask_denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        txt_pool = h_txt_out.sum(dim=1) / mask_denom
        h_dec = self.dec_ln(F.gelu(self.dec_proj(torch.cat((h_z, h_ans_out, sp_pool, txt_pool), dim=-1))))

        # High-res 30x18 (540-cell) spatial features
        if self.arch == "fullres606":
            sp_540 = h_sp
        else:
            sp_unfold = unfold_2x2_spatial(self.spatial_unfold(h_sp), self.vis_grid_h, self.vis_grid_w)
            fine_pos = self.fine_pos_skip(self.attn_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
            sp_540 = self.fine_out_ln(sp_unfold + self.fine_attn_skip(attn_in) + fine_pos)

        # Pointer over 30x18=540 cells + direct Q@K prior residual + bounded sub-cell refinement
        q_ptr = self.ptr_q(self.ptr_q_ln(h_dec))
        k_ptr = self.spatial_k(self.spatial_k_ln(sp_540))
        scale = self.ptr_scale / math.sqrt(self.d_model)
        ptr_logits = torch.bmm(k_ptr, q_ptr.unsqueeze(-1)).squeeze(-1) * scale + attn_prior
        p_cell = F.softmax(ptr_logits / self.temperature, dim=-1)

        coords = self.attn_coords.to(device=device, dtype=dtype)
        xy_base = torch.matmul(p_cell, coords)  # [BK, 2] in [-1, 1]^2
        f_click = torch.bmm(p_cell.unsqueeze(1), sp_540).squeeze(1)
        delta_raw = self.xy_refine_fc2(F.gelu(self.xy_refine_fc1(torch.cat((h_dec, f_click), dim=-1))))
        margin = (1.0 - xy_base.abs()).clamp(min=0.0, max=self.refine_max)
        xy_out = (xy_base + margin * torch.tanh(delta_raw)).clamp(-1.0, 1.0)

        # Action Type (5), Scroll (1), Key (6) — raw logits/pre-tanh passed to compose_sm_action_tensor!
        type_logits = self.action_type_head(h_dec)
        scroll_raw = self.scroll_head(h_dec)
        key_logits = self.key_head(h_dec)

        # Pad-masked Instruction Span Pointer (start + <NONE>-excluded start-conditioned end)
        span_k_in = self.span_k_ln(h_txt_out)
        k_start = self.span_start_k(span_k_in)
        k_end = self.span_end_k(span_k_in)
        span_scale = 3.0 / math.sqrt(float(self.d_model))

        q_start = self.span_start_q(h_dec)
        start_logits = torch.bmm(k_start, q_start.unsqueeze(-1)).squeeze(-1) * span_scale

        start_valid = txt_mask_b.clone()
        start_valid[:, 0] = False
        has_tok = start_valid.any(dim=-1, keepdim=True)
        fallback0 = torch.zeros_like(start_valid)
        fallback0[:, 0] = True
        start_valid = torch.where(has_tok, start_valid, fallback0)
        span_start_p = F.softmax(start_logits.masked_fill(~start_valid, -1.0e4) / self.temperature, dim=-1)

        start_tok = torch.bmm(span_start_p.unsqueeze(1), h_txt_out).squeeze(1)
        q_end = self.span_end_q(torch.cat((h_dec, start_tok), dim=-1))
        end_logits = torch.bmm(k_end, q_end.unsqueeze(-1)).squeeze(-1) * span_scale

        return compose_sm_action_tensor(
            type_logits=type_logits,
            xy_raw=xy_out,
            scroll_raw=scroll_raw,
            key_logits=key_logits,
            span_start_logits=start_logits,
            span_end_logits=end_logits,
            txt_mask=txt_mask_b,
            gate_unused=self.gate_unused,
            temperature=self.temperature,
        )

    def forward(
        self,
        z: torch.Tensor,
        attn_grid: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
        h_ans: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        prev_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z.ndim == 2:
            k_particles = 1
            z_3d = z.unsqueeze(1)
        elif z.ndim == 3:
            k_particles = int(z.shape[1])
            z_3d = z
        else:
            raise ValueError(f"Expected z of shape [B, Z] or [B, K, Z], got {tuple(z.shape)}")

        bsz = int(z_3d.shape[0])
        device = z_3d.device
        dtype = z_3d.dtype

        (
            attn_in,
            attn_prior,
            ans_tok,
            ans_seq_tok,
            sp_tok,
            txt_tok,
            txt_mask_b,
            hist_tok,
            prev_mask_b,
        ) = self._prepare_scene_tokens(
            attn_grid,
            h_vis_grid,
            h_txt,
            txt_mask,
            h_ans,
            prev_actions,
            prev_mask,
            device=device,
            dtype=dtype,
        )

        if k_particles == 1:
            out_1 = self._decode_chunk(
                z_3d[:, 0, :],
                attn_in,
                attn_prior,
                ans_tok,
                ans_seq_tok,
                sp_tok,
                txt_tok,
                txt_mask_b,
                hist_tok,
                prev_mask_b,
            )
            return out_1.unsqueeze(1) if z.ndim == 3 else out_1

        # Multi-particle cloud [B, K, Z]: chunk across K to bound peak activation memory
        outputs: list[torch.Tensor] = []
        step = self.cloud_chunk_k
        for start in range(0, k_particles, step):
            end = min(k_particles, start + step)
            ck = end - start
            z_c = z_3d[:, start:end, :].reshape(bsz * ck, self.z_dim)
            rep = lambda t: t.unsqueeze(1).expand(bsz, ck, *t.shape[1:]).reshape(bsz * ck, *t.shape[1:])
            out_c = self._decode_chunk(
                z_c,
                rep(attn_in),
                rep(attn_prior),
                rep(ans_tok),
                rep(ans_seq_tok),
                rep(sp_tok),
                rep(txt_tok),
                rep(txt_mask_b),
                rep(hist_tok) if hist_tok is not None else None,
                rep(prev_mask_b) if prev_mask_b is not None else None,
            )
            outputs.append(out_c.view(bsz, ck, self.action_dim))
        return torch.cat(outputs, dim=1)


class UnjevSmHndlConcat201Generator(UnjevSmHndlMoEGenerator):
    """Candidate 1 Generator: 201-token 6-layer `.hndl` SwiGLU-MoE(8, h=768, top_k=2)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("arch", "concat201")
        kwargs.setdefault("d_model", 256)
        kwargs.setdefault("num_heads", 8)
        kwargs.setdefault("num_experts", 8)
        kwargs.setdefault("moe_hidden", 768)
        kwargs.setdefault("moe_top_k", 2)
        super().__init__(**kwargs)


class UnjevSmHndlFullRes606Generator(UnjevSmHndlMoEGenerator):
    """Candidate 2 Generator: 606-token 4-layer `.hndl` Full-Res 30x18 SwiGLU-MoE(8, h=512, top_k=2)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("arch", "fullres606")
        kwargs.setdefault("d_model", 256)
        kwargs.setdefault("num_heads", 8)
        kwargs.setdefault("num_experts", 8)
        kwargs.setdefault("moe_hidden", 512)
        kwargs.setdefault("moe_top_k", 2)
        super().__init__(**kwargs)


class UnjevSmHndlFullRes610Generator(UnjevSmHndlFullRes606Generator):
    """Iter 5 Long-Horizon Generator: 610-token FullRes-606 + 4 ActionHistoryEncoder tokens + raw 1/2.65 Q@K."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("history_len", 4)
        kwargs.setdefault("attn_feature_mode", "nonorm_global")
        kwargs.setdefault("attn_global_rms", 2.65)
        super().__init__(**kwargs)


class UnjevSmHndlAdaLNMoEGenerator(UnjevSmHndlMoEGenerator):
    """Candidate 3 Generator: 201-token 6-layer DiT AdaLN-Zero(z+h_ans) `.hndl` SwiGLU-MoE(8, h=768, top_k=2)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("arch", "adaln_moe")
        kwargs.setdefault("d_model", 256)
        kwargs.setdefault("num_heads", 8)
        kwargs.setdefault("num_experts", 8)
        kwargs.setdefault("moe_hidden", 768)
        kwargs.setdefault("moe_top_k", 2)
        super().__init__(**kwargs)


__all__ = [
    "HNDL_DIR",
    "UnjevSmHndlMoEGenerator",
    "UnjevSmHndlConcat201Generator",
    "UnjevSmHndlFullRes606Generator",
    "UnjevSmHndlAdaLNMoEGenerator",
    "compute_attn_features",
    "fold_2x2_spatial",
    "unfold_2x2_spatial",
]
