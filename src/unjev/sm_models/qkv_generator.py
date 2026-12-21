"""Single-pass Q_ans @ K_vis^T ParticleGAN Generator for unjev/sm (960x576, 30x18 attn + 15x9 vis).

Consumes unified `JevQKVLookup` / `JevQKVEncoder` features (0.8B or 4B Apache-2.0 Qwen3.5 VLM):
  - `attn_grid`:  `[B, 540, C_heads]` (`30x18` row-major `Q_ans @ K_vis^T` cross-modal attention maps)
  - `h_vis_grid`: `[B, 135, D_vis]`   (`15x9` row-major 2x2-avg-pooled visual tokens)
  - `h_txt`:      `[B, 64, D_txt]`    (index 0 = <NONE>, 1..63 = instruction tokens)
  - `txt_mask`:   `[B, 64]`           (bool validity mask)
  - `h_ans`:      `[B, D_ans]`        (multimodal Answer hidden state)
Outputs differentiable `[B, 142]` (or `[B, K, 142]` for `[B, K, Z]` latents) action tensors.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from unjev.models.generator import _CrossAttnBlock, _TransformerBlock
from unjev.sm_models.action_codec import (
    SM_ACTION_DIM,
    SM_NUM_ACTION_TYPES,
    SM_NUM_KEYS,
    SM_SPAN_LEN,
    compose_sm_action_tensor,
)
from unjev.sm_models.generator import build_2d_rect_grid_features


class _SpatialResConv2d(nn.Module):
    """Pre-LN 2D residual convolution block on `[B, C, H, W]` (strict orthogonal-init compatible)."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.ln2 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        h = self.conv1(F.gelu(h))
        h = self.ln2(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        h = self.conv2(F.gelu(h))
        return x + h


class UnjevSmQKVGenerator(nn.Module):
    """ParticleGAN Generator exploiting single-pass `Q_ans @ K_vis^T` spatial maps + `h_ans`."""

    def __init__(
        self,
        z_dim: int = 32,
        attn_channels: int = 48,
        vis_dim: int = 1024,
        txt_dim: int = 1024,
        ans_dim: int = 1024,
        d_model: int = 256,
        d_spatial: int = 192,
        num_heads: int = 4,
        attn_grid_h: int = 18,
        attn_grid_w: int = 30,
        vis_grid_h: int = 9,
        vis_grid_w: int = 15,
        max_txt_len: int = SM_SPAN_LEN,
        num_pos_freqs: int = 8,
        num_vis_queries: int = 4,
        ptr_scale: float = 3.0,
        refine_max: float = 0.10,
        gate_unused: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.attn_channels = int(attn_channels)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.ans_dim = int(ans_dim)
        self.d_model = int(d_model)
        self.d_spatial = int(d_spatial)
        self.num_heads = int(num_heads)
        self.attn_grid_h = int(attn_grid_h)
        self.attn_grid_w = int(attn_grid_w)
        self.vis_grid_h = int(vis_grid_h)
        self.vis_grid_w = int(vis_grid_w)
        self.max_txt_len = int(max_txt_len)
        self.num_pos_freqs = int(num_pos_freqs)
        self.num_vis_queries = int(num_vis_queries)
        self.ptr_scale = float(ptr_scale)
        self.refine_max = float(refine_max)
        self.gate_unused = bool(gate_unused)
        self.temperature = float(temperature)
        self.action_dim = SM_ACTION_DIM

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

        # 1. Global Answer state + Instruction token encoder
        self.ans_ln = nn.LayerNorm(self.ans_dim)
        self.ans_proj = nn.Linear(self.ans_dim, self.d_model)
        self.ans_out_ln = nn.LayerNorm(self.d_model)

        self.txt_ln = nn.LayerNorm(self.txt_dim)
        self.txt_proj = nn.Linear(self.txt_dim, self.d_model)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_model)
        self.txt_pool_q = nn.Embedding(2, self.d_model)
        self.txt_pool_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.txt_pool_proj = nn.Linear(2 * self.d_model, self.d_model)
        self.txt_out_ln = nn.LayerNorm(self.d_model)

        # 2. Coarse 15x9 visual encoder (global visual semantics & text-visual cross-attn)
        self.vis_ln = nn.LayerNorm(self.vis_dim)
        self.vis_proj = nn.Linear(self.vis_dim, self.d_model)
        self.vis_pos_proj = nn.Linear(pos_dim, self.d_model)
        self.vis_txt_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self = _TransformerBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)

        self.vis_pool_q = nn.Embedding(self.num_vis_queries, self.d_model)
        self.vis_pool_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.vis_pool_proj = nn.Linear(self.num_vis_queries * self.d_model, self.d_model)
        self.vis_out_ln = nn.LayerNorm(self.d_model)

        # 3. High-Res 30x18 Q@K Spatial Pyramid (preserves per-head spatial peaks + softmax probs!)
        self.attn_proj = nn.Linear(2 * self.attn_channels, self.d_spatial)
        self.attn_prior_head = nn.Linear(2 * self.attn_channels, 1)  # direct pretrained Q@K head combination!
        self.vis_to_spatial = nn.Linear(self.d_model, self.d_spatial)
        self.spatial_pos_proj = nn.Linear(pos_dim, self.d_spatial)
        self.spatial_film = nn.Linear(2 * self.d_model, 2 * self.d_spatial)
        self.conv1 = _SpatialResConv2d(self.d_spatial, dilation=1)
        self.conv2 = _SpatialResConv2d(self.d_spatial, dilation=2)
        self.conv3 = _SpatialResConv2d(self.d_spatial, dilation=1)
        self.spatial_out_proj = nn.Linear(self.d_spatial, self.d_model)
        self.spatial_k_ln = nn.LayerNorm(self.d_model)
        self.spatial_k = nn.Linear(self.d_model, self.d_model)

        # 4. Exact 50/50 RMS-balanced particle + multimodal context fusion
        self.cond_proj = nn.Linear(3 * self.d_model, self.d_model)
        self.cond_out_ln = nn.LayerNorm(self.d_model)
        self.z_proj = nn.Linear(self.z_dim, self.d_model)
        self.z_out_ln = nn.LayerNorm(self.d_model)
        self.fuse_fc1 = nn.Linear(2 * self.d_model, self.d_model)
        self.fuse_fc2 = nn.Linear(self.d_model, self.d_model)

        # 5. Particle-modulated Click Pointer over 30x18=540 cells + bounded sub-patch refinement
        self.click_txt_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.click_vis_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.ptr_q_ln = nn.LayerNorm(self.d_model)
        self.ptr_q = nn.Linear(self.d_model, self.d_model)
        self.xy_refine_fc1 = nn.Linear(2 * self.d_model, self.d_model)
        self.xy_refine_fc2 = nn.Linear(self.d_model, 2)

        # 6. Action-Type (5), Scroll (1), and Key (6) heads
        head_in = 5 * self.d_model
        self.type_fc1 = nn.Linear(head_in, self.d_model)
        self.type_fc2 = nn.Linear(self.d_model, SM_NUM_ACTION_TYPES)

        self.scroll_fc1 = nn.Linear(head_in, self.d_model)
        self.scroll_fc2 = nn.Linear(self.d_model, 1)

        self.key_fc1 = nn.Linear(head_in, self.d_model)
        self.key_fc2 = nn.Linear(self.d_model, SM_NUM_KEYS)

        # 7. Multimodal Instruction Span-Copy Pointer Heads (span_start, span_end)
        self.span_txt_vis_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.span_ans_film = nn.Linear(self.d_model, 2 * self.d_model)
        self.span_txt_self = _TransformerBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.span_k_ln = nn.LayerNorm(self.d_model)
        self.span_start_k = nn.Linear(self.d_model, self.d_model)
        self.span_end_k = nn.Linear(self.d_model, self.d_model)

        self.span_start_q_fc1 = nn.Linear(3 * self.d_model, self.d_model)
        self.span_start_q_ln = nn.LayerNorm(self.d_model)
        self.span_start_q = nn.Linear(self.d_model, self.d_model)

        self.span_end_q_fc1 = nn.Linear(3 * self.d_model, self.d_model)
        self.span_end_q_ln = nn.LayerNorm(self.d_model)
        self.span_end_q = nn.Linear(self.d_model, self.d_model)

    def forward(
        self,
        z: torch.Tensor,
        attn_grid: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
        h_ans: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z.ndim == 2:
            bsz = z.shape[0]
            num_k = 1
            z_flat = z
            multi_k = False
        elif z.ndim == 3:
            bsz, num_k, _ = z.shape
            z_flat = z.reshape(bsz * num_k, self.z_dim)
            multi_k = True
        else:
            raise ValueError(f"Expected z [B, Z] or [B, K, Z], got {tuple(z.shape)}")

        device = z.device
        dtype = z.dtype

        attn_f = attn_grid.to(device=device, dtype=dtype)  # [B, H_a*W_a, C_heads]
        vis_f = h_vis_grid.to(device=device, dtype=dtype)  # [B, H_v*W_v, D_vis]
        txt_f = h_txt.to(device=device, dtype=dtype)  # [B, 64, D_txt]
        l_txt = txt_f.shape[1]

        if txt_mask is None:
            txt_mask_b = torch.ones((bsz, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = txt_mask.to(device=device, dtype=torch.bool)
        mask_f = txt_mask_b.unsqueeze(-1).to(dtype=dtype)

        # --- Shared multimodal encoding (computed ONCE per screenshot before K expansion) ---
        if h_ans is None:
            c_ans = torch.zeros((bsz, self.d_model), device=device, dtype=dtype)
        else:
            c_ans = self.ans_out_ln(F.gelu(self.ans_proj(self.ans_ln(h_ans.to(device=device, dtype=dtype)))))

        txt_pos_idx = torch.arange(l_txt, device=device, dtype=torch.long).clamp(max=self.max_txt_len - 1)
        txt_tokens = self.txt_proj(self.txt_ln(txt_f)) + self.txt_pos_emb(txt_pos_idx).unsqueeze(0)
        tq0 = self.txt_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        t_pool = self.txt_pool_cross(tq0, txt_tokens, memory_mask=txt_mask_b).reshape(bsz, 2 * self.d_model)
        c_txt = self.txt_out_ln(F.gelu(self.txt_pool_proj(t_pool)))

        vis_pos = self.vis_pos_enc.to(device=device, dtype=dtype)
        vis_coarse = self.vis_proj(self.vis_ln(vis_f)) + self.vis_pos_proj(vis_pos).unsqueeze(0)
        vis_coarse = self.vis_txt_cross(vis_coarse, txt_tokens, memory_mask=txt_mask_b)
        vis_coarse = self.vis_self(vis_coarse)  # [B, 135, D]

        vq0 = self.vis_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        v_pool = self.vis_pool_cross(vq0, vis_coarse).reshape(bsz, self.num_vis_queries * self.d_model)
        c_vis = self.vis_out_ln(F.gelu(self.vis_pool_proj(v_pool)))

        c_global = self.cond_out_ln(F.gelu(self.cond_proj(torch.cat((c_ans, c_vis, c_txt), dim=-1))))

        # High-Res 30x18 spatial pyramid fusing per-head spatially-standardized Q@K + softmax peaks + vis_coarse
        attn_z = (attn_f - attn_f.mean(dim=1, keepdim=True)) * torch.rsqrt(
            attn_f.var(dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        attn_p = F.softmax(attn_f, dim=1) * 20.0
        attn_in = torch.cat((attn_z, attn_p), dim=-1)  # [B, 540, 2*C_heads]
        attn_prior = self.attn_prior_head(attn_in).squeeze(-1)  # [B, 540]
        attn_2d = (
            self.attn_proj(attn_in)
            .view(bsz, self.attn_grid_h, self.attn_grid_w, self.d_spatial)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        vis_2d = (
            self.vis_to_spatial(vis_coarse)
            .view(bsz, self.vis_grid_h, self.vis_grid_w, self.d_spatial)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        if (self.vis_grid_h, self.vis_grid_w) != (self.attn_grid_h, self.attn_grid_w):
            vis_2d = F.interpolate(
                vis_2d, size=(self.attn_grid_h, self.attn_grid_w), mode="bilinear", align_corners=False
            )
        pos_2d = (
            self.spatial_pos_proj(self.attn_pos_enc.to(device=device, dtype=dtype))
            .view(1, self.attn_grid_h, self.attn_grid_w, self.d_spatial)
            .permute(0, 3, 1, 2)
        )
        sp_2d = attn_2d + vis_2d + pos_2d
        gamma, beta = self.spatial_film(torch.cat((c_ans, c_txt), dim=-1)).chunk(2, dim=-1)
        sp_2d = sp_2d * (1.0 + 0.25 * torch.tanh(gamma)[:, :, None, None]) + 0.25 * beta[:, :, None, None]
        sp_2d = self.conv3(self.conv2(self.conv1(sp_2d)))
        spatial_feat = self.spatial_out_proj(
            sp_2d.permute(0, 2, 3, 1).reshape(bsz, self.attn_grid_h * self.attn_grid_w, self.d_spatial)
        )  # [B, 540, D]
        spatial_k = self.spatial_k(self.spatial_k_ln(spatial_feat))  # [B, 540, D]

        # Visually-grounded instruction tokens for open-vocab span-copy (strictly pad-masked!)
        span_txt = self.span_txt_vis_cross(txt_tokens, vis_coarse) * mask_f
        sg, sb = self.span_ans_film(c_ans).chunk(2, dim=-1)
        span_txt = (span_txt * (1.0 + 0.25 * torch.tanh(sg).unsqueeze(1)) + 0.25 * sb.unsqueeze(1)) * mask_f
        span_txt = self.span_txt_self(span_txt, mask=txt_mask_b) * mask_f
        span_ln = self.span_k_ln(span_txt)
        span_sk = self.span_start_k(span_ln)
        span_ek = self.span_end_k(span_ln)

        if multi_k:
            c_ans_k = c_ans.repeat_interleave(num_k, dim=0)
            c_vis_k = c_vis.repeat_interleave(num_k, dim=0)
            c_txt_k = c_txt.repeat_interleave(num_k, dim=0)
            c_global_k = c_global.repeat_interleave(num_k, dim=0)
            vis_coarse_k = vis_coarse.repeat_interleave(num_k, dim=0)
            txt_k = txt_tokens.repeat_interleave(num_k, dim=0)
            txt_mask_k = txt_mask_b.repeat_interleave(num_k, dim=0)
            spatial_feat_k = spatial_feat.repeat_interleave(num_k, dim=0)
            spatial_k_exp = spatial_k.repeat_interleave(num_k, dim=0)
            attn_prior_k = attn_prior.repeat_interleave(num_k, dim=0)
            span_txt_k = span_txt.repeat_interleave(num_k, dim=0)
            span_sk_k = span_sk.repeat_interleave(num_k, dim=0)
            span_ek_k = span_ek.repeat_interleave(num_k, dim=0)
        else:
            c_ans_k = c_ans
            c_vis_k = c_vis
            c_txt_k = c_txt
            c_global_k = c_global
            vis_coarse_k = vis_coarse
            txt_k = txt_tokens
            txt_mask_k = txt_mask_b
            spatial_feat_k = spatial_feat
            spatial_k_exp = spatial_k
            attn_prior_k = attn_prior
            span_txt_k = span_txt
            span_sk_k = span_sk
            span_ek_k = span_ek

        # --- Particle + Context Fusion ---
        z_feat = self.z_out_ln(self.z_proj(z_flat))
        q0 = F.gelu(self.fuse_fc1(torch.cat((z_feat, c_global_k), dim=-1)))
        q0 = q0 + self.fuse_fc2(F.gelu(q0))

        # --- Particle-Modulated Spatial Click Pointer over 30x18=540 cells ---
        q_txt = self.click_txt_cross(q0.unsqueeze(1), txt_k, memory_mask=txt_mask_k).squeeze(1)
        q1 = self.click_vis_cross(q_txt.unsqueeze(1), vis_coarse_k).squeeze(1)

        ptr_logits = (
            torch.bmm(spatial_k_exp, self.ptr_q(self.ptr_q_ln(q1)).unsqueeze(-1)).squeeze(-1)
            * (self.ptr_scale / math.sqrt(float(self.d_model)))
            + attn_prior_k
        )  # [BK, 540]
        alpha = F.softmax(ptr_logits, dim=-1)
        coords = self.attn_coords.to(device=device, dtype=dtype)
        xy_base = torch.matmul(alpha, coords)  # [BK, 2] in [-1, 1]^2
        v_sel = torch.bmm(alpha.unsqueeze(1), spatial_feat_k).squeeze(1)  # [BK, D]

        delta_raw = self.xy_refine_fc2(F.gelu(self.xy_refine_fc1(torch.cat((q1, v_sel), dim=-1))))
        margin = (1.0 - xy_base.abs()).clamp(min=0.0, max=self.refine_max)
        xy_raw = xy_base + margin * torch.tanh(delta_raw)

        # --- Action-Type (5), Scroll (1), Key (6) Heads ---
        shared_head = torch.cat((q1, v_sel, c_ans_k, c_vis_k, c_txt_k), dim=-1)
        type_logits = self.type_fc2(F.gelu(self.type_fc1(shared_head)))
        scroll_raw = self.scroll_fc2(F.gelu(self.scroll_fc1(shared_head)))
        key_logits = self.key_fc2(F.gelu(self.key_fc1(shared_head)))

        # --- Coherent Instruction Span-Copy Pointer Heads ---
        qs_h = F.gelu(self.span_start_q_fc1(torch.cat((q1, v_sel, c_ans_k), dim=-1)))
        qs = self.span_start_q(self.span_start_q_ln(qs_h))
        start_logits = torch.bmm(span_sk_k, qs.unsqueeze(-1)).squeeze(-1) * (
            3.0 / math.sqrt(float(self.d_model))
        )

        start_valid = txt_mask_k.clone()
        start_valid[:, 0] = False
        has_tok = start_valid.any(dim=-1, keepdim=True)
        fallback0 = torch.zeros_like(start_valid)
        fallback0[:, 0] = True
        start_valid = torch.where(has_tok, start_valid, fallback0)
        p_start_soft = F.softmax(start_logits.masked_fill(~start_valid, -1e4), dim=-1)
        t_start = torch.bmm(p_start_soft.unsqueeze(1), span_txt_k).squeeze(1)

        qe_h = F.gelu(self.span_end_q_fc1(torch.cat((q1, v_sel, t_start), dim=-1)))
        qe = self.span_end_q(self.span_end_q_ln(qe_h))
        end_logits = torch.bmm(span_ek_k, qe.unsqueeze(-1)).squeeze(-1) * (
            3.0 / math.sqrt(float(self.d_model))
        )

        action = compose_sm_action_tensor(
            type_logits,
            xy_raw,
            scroll_raw,
            key_logits,
            start_logits,
            end_logits,
            txt_mask=txt_mask_k,
            gate_unused=self.gate_unused,
            temperature=self.temperature,
        )
        if multi_k:
            return action.view(bsz, num_k, self.action_dim)
        return action
