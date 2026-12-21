"""fwAD-exact ParticleGAN Critic for unjev/sm (640x384 20x12 grid, D_action=142).

100% pure scalar critic D(action, h_vis_grid, h_txt, txt_mask) -> logit [B, 1]:
- Zero supervised auxiliary loss; zero F.grid_sample calls; zero LayerNorm on candidate path.
- 3-scale fwAD-safe Gaussian Spatial Cursor Readout (sigma = 0.05, 0.14, 0.30) on 20x12 grid.
- DirectSimplexMatch on span_start, span_end, key_out + direct spatial & scroll match heads
  eliminating bilinear cold-start saddle points while staying strictly fwAD-exact!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from unjev.models.critic import _ZeroNormResBlock
from unjev.models.generator import _CrossAttnBlock, _TransformerBlock
from unjev.sm_models.action_codec import (
    SM_ACTION_DIM,
    SM_NUM_ACTION_TYPES,
    SM_NUM_KEYS,
    SM_SPAN_LEN,
    split_sm_action_tensor,
)
from unjev.sm_models.generator import build_2d_rect_grid_features


class UnjevSmCritic(nn.Module):
    """Conditional ParticleGAN Critic for unjev/sm (L=0 Jev-Visual-101M + Span-Copy)."""

    def __init__(
        self,
        vlm_dim: int = 1024,
        d_cond: int = 192,
        d_trunk: int = 384,
        num_heads: int = 4,
        grid_h: int = 12,
        grid_w: int = 20,
        max_txt_len: int = SM_SPAN_LEN,
        sigma_fine: float = 0.05,
        sigma_mid: float = 0.14,
        sigma_nbhd: float = 0.30,
        num_pos_freqs: int = 8,
        num_vis_queries: int = 2,
        use_direct_type: bool = False,
        use_subpatch_click: bool = False,
        use_h_ans: bool = False,
        type_direct_scale: float = 1.0,
        click_direct_scale: float = 1.0,
        span_direct_scale: float = 1.0,
        key_direct_scale: float = 1.0,
        scroll_direct_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.vlm_dim = int(vlm_dim)
        self.d_cond = int(d_cond)
        self.d_trunk = int(d_trunk)
        self.num_heads = int(num_heads)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.max_txt_len = int(max_txt_len)
        self.sigma_fine = float(sigma_fine)
        self.sigma_mid = float(sigma_mid)
        self.sigma_nbhd = float(sigma_nbhd)
        self.num_pos_freqs = int(num_pos_freqs)
        self.num_vis_queries = int(num_vis_queries)
        self.use_direct_type = bool(use_direct_type)
        self.use_subpatch_click = bool(use_subpatch_click)
        self.use_h_ans = bool(use_h_ans)
        self.type_direct_scale = float(type_direct_scale)
        self.click_direct_scale = float(click_direct_scale)
        self.span_direct_scale = float(span_direct_scale)
        self.key_direct_scale = float(key_direct_scale)
        self.scroll_direct_scale = float(scroll_direct_scale)
        self.action_dim = SM_ACTION_DIM

        pos_dim = 2 + 4 * self.num_pos_freqs
        coords, pos_enc = build_2d_rect_grid_features(
            self.grid_h, self.grid_w, num_freqs=self.num_pos_freqs
        )
        self.register_buffer("grid_coords", coords, persistent=False)
        self.register_buffer("grid_pos_enc", pos_enc, persistent=False)
        pos_norm = torch.linspace(0.0, 1.0, self.max_txt_len, dtype=torch.float32)
        self.register_buffer("span_pos_norm", pos_norm, persistent=False)

        # 1. Conditioning encoders (strictly on detached VLM features; zero dual tangent here!)
        self.txt_ln = nn.LayerNorm(self.vlm_dim)
        self.txt_proj = nn.Linear(self.vlm_dim, self.d_cond)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_cond)
        self.txt_pool_q = nn.Embedding(2, self.d_cond)
        self.txt_pool_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.txt_pool_proj = nn.Linear(2 * self.d_cond, self.d_cond)

        self.vis_ln = nn.LayerNorm(self.vlm_dim)
        self.vis_proj = nn.Linear(self.vlm_dim, self.d_cond)
        self.vis_pos_proj = nn.Linear(pos_dim, self.d_cond)
        self.vis_txt_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self1 = _TransformerBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self2 = _TransformerBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)

        self.vis_pool_q = nn.Embedding(self.num_vis_queries, self.d_cond)
        self.vis_pool_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.vis_pool_proj = nn.Linear(self.num_vis_queries * self.d_cond, self.d_cond)

        if self.use_h_ans:
            self.ans_ln = nn.LayerNorm(self.vlm_dim)
            self.ans_proj = nn.Linear(self.vlm_dim, self.d_cond)

        # Visually-grounded instruction token verifier (conditioning-only!)
        self.span_txt_vis_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.span_txt_self = _TransformerBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)

        # 2. DirectSimplexMatch / Direct Spatial & Scroll Heads (conditioning-only projections -> linear in candidate!)
        self.vis_click_ln = nn.LayerNorm(self.d_cond)
        self.vis_click_head = nn.Linear(self.d_cond, 1)
        if self.use_subpatch_click:
            self.vis_offset_head = nn.Linear(self.d_cond, 2)

        self.exp_span_ln = nn.LayerNorm(self.d_cond)
        self.exp_start_head = nn.Linear(self.d_cond, 1)
        self.exp_end_head = nn.Linear(self.d_cond, 1)

        global_dim = (3 if self.use_h_ans else 2) * self.d_cond
        if self.use_direct_type:
            self.exp_type_ln = nn.LayerNorm(global_dim)
            self.exp_type_head = nn.Linear(global_dim, SM_NUM_ACTION_TYPES)

        self.exp_key_ln = nn.LayerNorm(global_dim)
        self.exp_key_head = nn.Linear(global_dim, SM_NUM_KEYS)

        self.exp_scroll_ln = nn.LayerNorm(global_dim)
        self.exp_scroll_head = nn.Linear(global_dim, 1)

        # 3. Pure Zero-Norm GELU Residual Scoring Trunk
        extra_scalars = (1 if self.use_direct_type else 0) + (2 if self.use_subpatch_click else 0)
        extra_vecs = 1 if self.use_h_ans else 0
        in_dim = (SM_NUM_ACTION_TYPES + 2 + 1 + SM_NUM_KEYS + 3 + 5 + extra_scalars) + (10 + extra_vecs) * self.d_cond
        self.trunk_in = nn.Linear(in_dim, self.d_trunk)
        self.res1 = _ZeroNormResBlock(self.d_trunk)
        self.res2 = _ZeroNormResBlock(self.d_trunk)
        self.res3 = _ZeroNormResBlock(self.d_trunk)
        self.readout = nn.Linear(self.d_trunk, 1)

    def _get_grid_buffers(
        self, n_vis: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if n_vis == self.grid_coords.shape[0]:
            return (
                self.grid_coords.to(device=device, dtype=dtype),
                self.grid_pos_enc.to(device=device, dtype=dtype),
            )
        side = int(math.isqrt(n_vis))
        if side * side == n_vis:
            return build_2d_rect_grid_features(
                side, side, num_freqs=self.num_pos_freqs, device=device, dtype=dtype
            )
        raise ValueError(
            f"Unexpected N_vis={n_vis} for grid ({self.grid_h}x{self.grid_w}={self.grid_h * self.grid_w})"
        )

    def forward(
        self,
        candidate: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
        h_ans: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = candidate.shape[0]
        device = candidate.device
        dtype = candidate.dtype

        p_type, xy_out, scroll_out, key_out, span_start, span_end = split_sm_action_tensor(candidate)
        p_click = p_type[:, 0:1]
        p_text = p_type[:, 1:2]
        p_scroll = p_type[:, 2:3]
        p_key = p_type[:, 3:4]

        h_vis_f = h_vis_grid.to(device=device, dtype=dtype)
        h_txt_f = h_txt.to(device=device, dtype=dtype)
        n_vis = h_vis_f.shape[1]
        l_txt = h_txt_f.shape[1]

        if txt_mask is None:
            txt_mask_b = torch.ones((bsz, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = txt_mask.to(device=device, dtype=torch.bool)

        # --- Conditioning encodings (detached from candidate -> zero dual tangents!) ---
        txt_pos_idx = torch.arange(l_txt, device=device, dtype=torch.long).clamp(max=self.max_txt_len - 1)
        txt_feat = self.txt_proj(self.txt_ln(h_txt_f)) + self.txt_pos_emb(txt_pos_idx).unsqueeze(0)  # [B, 64, d_cond]
        tq0 = self.txt_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        c_txt = F.gelu(
            self.txt_pool_proj(self.txt_pool_cross(tq0, txt_feat, memory_mask=txt_mask_b).reshape(bsz, 2 * self.d_cond))
        )  # [B, d_cond]

        coords, pos_enc = self._get_grid_buffers(n_vis, device, dtype)
        vis_feat = self.vis_proj(self.vis_ln(h_vis_f)) + self.vis_pos_proj(pos_enc).unsqueeze(0)
        vis_feat = self.vis_txt_cross(vis_feat, txt_feat, memory_mask=txt_mask_b)
        vis_feat = self.vis_self1(vis_feat)
        vis_feat = self.vis_self2(vis_feat)  # [B, N_vis, d_cond]

        vq0 = self.vis_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        c_vis = F.gelu(
            self.vis_pool_proj(
                self.vis_pool_cross(vq0, vis_feat).reshape(bsz, self.num_vis_queries * self.d_cond)
            )
        )  # [B, d_cond]

        if self.use_h_ans:
            if h_ans is None:
                c_ans = torch.zeros_like(c_vis)
            else:
                c_ans = F.gelu(self.ans_proj(self.ans_ln(h_ans.to(device=device, dtype=dtype))))
            global_pair = torch.cat((c_vis, c_txt, c_ans), dim=-1)
        else:
            c_ans = None
            global_pair = torch.cat((c_vis, c_txt), dim=-1)

        # Visually-grounded text tokens for span verification (strictly masked against pad leak!)
        mask_f = txt_mask_b.to(dtype=dtype)
        span_txt = self.span_txt_vis_cross(txt_feat, vis_feat) * mask_f.unsqueeze(-1)
        span_txt = self.span_txt_self(span_txt, mask=txt_mask_b) * mask_f.unsqueeze(-1)  # [B, 64, d_cond]

        # --- 3-Scale fwAD-Safe Gaussian Spatial Cursor Readout (+ optional sub-patch target alignment) ---
        diff = coords.unsqueeze(0) - xy_out.unsqueeze(1)  # [B, N_vis, 2]
        d2 = (diff * diff).sum(dim=-1)  # [B, N_vis]
        w_fine = F.softmax(-d2 / (2.0 * self.sigma_fine * self.sigma_fine), dim=-1)
        w_mid = F.softmax(-d2 / (2.0 * self.sigma_mid * self.sigma_mid), dim=-1)
        w_nbhd = F.softmax(-d2 / (2.0 * self.sigma_nbhd * self.sigma_nbhd), dim=-1)

        v_fine = torch.bmm(w_fine.unsqueeze(1), vis_feat).squeeze(1) * p_click
        v_mid = torch.bmm(w_mid.unsqueeze(1), vis_feat).squeeze(1) * p_click
        v_nbhd = torch.bmm(w_nbhd.unsqueeze(1), vis_feat).squeeze(1) * p_click

        vis_click_ln_out = self.vis_click_ln(vis_feat)
        vis_click_scores = self.vis_click_head(vis_click_ln_out).squeeze(-1)  # [B, N_vis]
        vis_click_scores = vis_click_scores - vis_click_scores.mean(dim=-1, keepdim=True)

        if self.use_subpatch_click:
            half_x = 1.0 / float(max(1, self.grid_w))
            half_y = 1.0 / float(max(1, self.grid_h))
            half_scale = torch.tensor([half_x, half_y], device=device, dtype=dtype).view(1, 1, 2)
            sub_off = torch.tanh(self.vis_offset_head(vis_click_ln_out)) * half_scale  # [B, N_vis, 2]
            target_xy = coords.unsqueeze(0) + sub_off  # [B, N_vis, 2] (conditioning-only!)
            diff_sub = target_xy - xy_out.unsqueeze(1)
            d2_sub = (diff_sub * diff_sub).sum(dim=-1)  # [B, N_vis]
            w_fine_sub = F.softmax(-d2_sub / (2.0 * self.sigma_fine * self.sigma_fine), dim=-1)
            # Strictly zero-mean across patches (zero negative bias vs TYPE/DONE!), fwAD-exact sub-patch alignment
            direct_click_logit = (
                (
                    0.65 * (w_fine_sub * vis_click_scores).sum(dim=-1, keepdim=True)
                    + 0.35 * (w_mid * vis_click_scores).sum(dim=-1, keepdim=True)
                )
                * p_click
                * self.click_direct_scale
            )
            rel_xy_fine = (w_fine_sub.unsqueeze(-1) * (xy_out.unsqueeze(1) - target_xy)).sum(dim=1) * p_click
        else:
            direct_click_logit = (
                (
                    0.65 * (w_fine * vis_click_scores).sum(dim=-1, keepdim=True)
                    + 0.35 * (w_mid * vis_click_scores).sum(dim=-1, keepdim=True)
                )
                * p_click
                * self.click_direct_scale
            )
            rel_xy_fine = None

        # --- DirectSimplexMatch for Span Start & End (fwAD-exact linear inner product!) ---
        span_ln = self.exp_span_ln(span_txt)
        pred_start = self.exp_start_head(span_ln).squeeze(-1)  # [B, 64]
        pred_end = self.exp_end_head(span_ln).squeeze(-1)  # [B, 64]
        mask_denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        pred_start = (pred_start - (pred_start * mask_f).sum(dim=-1, keepdim=True) / mask_denom) * mask_f
        pred_end = (pred_end - (pred_end * mask_f).sum(dim=-1, keepdim=True) / mask_denom) * mask_f

        direct_start_logit = (span_start * pred_start).sum(dim=-1, keepdim=True) * p_text * self.span_direct_scale
        direct_end_logit = (span_end * pred_end).sum(dim=-1, keepdim=True) * p_text * self.span_direct_scale

        # Candidate span token readouts & monotonic span-order geometry (all linear in candidate!)
        s_tok = torch.bmm(span_start.unsqueeze(1), span_txt).squeeze(1) * p_text  # [B, d_cond]
        e_tok = torch.bmm(span_end.unsqueeze(1), span_txt).squeeze(1) * p_text  # [B, d_cond]
        pos_w = self.span_pos_norm[:l_txt].to(device=device, dtype=dtype).unsqueeze(0)  # [1, 64]
        exp_s_pos = (span_start * pos_w).sum(dim=-1, keepdim=True) * p_text
        exp_e_pos = (span_end * pos_w).sum(dim=-1, keepdim=True) * p_text
        span_len_feat = exp_e_pos - exp_s_pos  # negative if inverted end < start!

        # --- DirectSimplexMatch for Action-Type (5), Key (6), and Direct Match for Scroll (1) ---
        if self.use_direct_type:
            pred_type = self.exp_type_head(self.exp_type_ln(global_pair))  # [B, 5]
            pred_type = pred_type - pred_type.mean(dim=-1, keepdim=True)
            direct_type_logit = (p_type * pred_type).sum(dim=-1, keepdim=True) * self.type_direct_scale
        else:
            direct_type_logit = None

        pred_key = self.exp_key_head(self.exp_key_ln(global_pair))  # [B, 6]
        pred_key = pred_key - pred_key.mean(dim=-1, keepdim=True)
        direct_key_logit = (key_out * pred_key).sum(dim=-1, keepdim=True) * p_key * self.key_direct_scale

        pred_scroll = torch.tanh(self.exp_scroll_head(self.exp_scroll_ln(global_pair)))  # [B, 1]
        direct_scroll_logit = (scroll_out * pred_scroll) * p_scroll * self.scroll_direct_scale

        # --- Pure Zero-Norm GELU Residual Scoring Trunk ---
        trunk_parts = [
            p_type,
            xy_out,
            scroll_out,
            key_out,
            exp_s_pos,
            exp_e_pos,
            span_len_feat,
            direct_click_logit,
            direct_start_logit,
            direct_end_logit,
            direct_key_logit,
            direct_scroll_logit,
        ]
        if direct_type_logit is not None:
            trunk_parts.append(direct_type_logit)
        if rel_xy_fine is not None:
            trunk_parts.append(rel_xy_fine)
        trunk_parts.extend(
            [
                c_vis,
                c_txt,
                v_fine,
                v_mid,
                v_nbhd,
                v_fine * c_txt,
                s_tok,
                e_tok,
                s_tok * c_vis,
                e_tok * c_vis,
            ]
        )
        if c_ans is not None:
            trunk_parts.append(c_ans)

        trunk_in = torch.cat(trunk_parts, dim=-1)
        h = F.gelu(self.trunk_in(trunk_in))
        h = self.res1(h)
        h = self.res2(h)
        h = self.res3(h)
        total = (
            self.readout(h)
            + direct_click_logit
            + direct_start_logit
            + direct_end_logit
            + direct_key_logit
            + direct_scroll_logit
        )
        if direct_type_logit is not None:
            total = total + direct_type_logit
        return total
