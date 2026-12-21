"""fwAD-exact Single-Pass Q_ans @ K_vis^T ParticleGAN Critic for unjev/sm (960x576, 30x18).

100% pure scalar ParticleGAN `unified_v20` critic (zero supervised loss, zero F.grid_sample,
zero LayerNorm on candidate path):
- Fuses `30x18` `attn_grid` (`Q_ans @ K_vis^T` heads) + upsampled `15x9` `h_vis_grid` + 2D Conv pyramid
  + `h_ans` + `h_txt` strictly on the detached conditioning path (zero dual tangents!).
- 3-scale `fwAD`-exact fixed-coordinate Gaussian Spatial Cursor Readout (`sigma = 0.045, 0.11, 0.26`)
  over all `540` spatial cells PLUS direct cursor readout of raw `attn_grid` heads!
- Centered `DirectSimplexMatch` on `p_type`, `span_start`, `span_end`, `key_out`, plus direct
  spatial click & scroll match logits — zero moving-target bias, float64 `fwAD` JVP exact `< 1e-9`!
"""

from __future__ import annotations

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
from unjev.sm_models.qkv_generator import _SpatialResConv2d


class UnjevSmQKVCritic(nn.Module):
    """Conditional ParticleGAN Critic exploiting `30x18` `Q_ans @ K_vis^T` maps + `h_ans`."""

    def __init__(
        self,
        attn_channels: int = 48,
        vis_dim: int = 1024,
        txt_dim: int = 1024,
        ans_dim: int = 1024,
        d_cond: int = 192,
        d_trunk: int = 384,
        num_heads: int = 4,
        attn_grid_h: int = 18,
        attn_grid_w: int = 30,
        vis_grid_h: int = 9,
        vis_grid_w: int = 15,
        max_txt_len: int = SM_SPAN_LEN,
        sigma_fine: float = 0.045,
        sigma_mid: float = 0.11,
        sigma_nbhd: float = 0.26,
        num_pos_freqs: int = 8,
        num_vis_queries: int = 4,
        use_direct_type: bool = True,
        type_direct_scale: float = 0.5,
        click_direct_scale: float = 1.5,
        span_direct_scale: float = 0.8,
        key_direct_scale: float = 1.0,
        scroll_direct_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.attn_channels = int(attn_channels)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.ans_dim = int(ans_dim)
        self.d_cond = int(d_cond)
        self.d_trunk = int(d_trunk)
        self.num_heads = int(num_heads)
        self.attn_grid_h = int(attn_grid_h)
        self.attn_grid_w = int(attn_grid_w)
        self.vis_grid_h = int(vis_grid_h)
        self.vis_grid_w = int(vis_grid_w)
        self.max_txt_len = int(max_txt_len)
        self.sigma_fine = float(sigma_fine)
        self.sigma_mid = float(sigma_mid)
        self.sigma_nbhd = float(sigma_nbhd)
        self.num_pos_freqs = int(num_pos_freqs)
        self.num_vis_queries = int(num_vis_queries)
        self.use_direct_type = bool(use_direct_type)
        self.type_direct_scale = float(type_direct_scale)
        self.click_direct_scale = float(click_direct_scale)
        self.span_direct_scale = float(span_direct_scale)
        self.key_direct_scale = float(key_direct_scale)
        self.scroll_direct_scale = float(scroll_direct_scale)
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
        pos_norm = torch.linspace(0.0, 1.0, self.max_txt_len, dtype=torch.float32)
        self.register_buffer("span_pos_norm", pos_norm, persistent=False)

        # 1. Conditioning encoders (strictly detached from candidate -> zero dual tangents!)
        self.ans_ln = nn.LayerNorm(self.ans_dim)
        self.ans_proj = nn.Linear(self.ans_dim, self.d_cond)

        self.txt_ln = nn.LayerNorm(self.txt_dim)
        self.txt_proj = nn.Linear(self.txt_dim, self.d_cond)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_cond)
        self.txt_pool_q = nn.Embedding(2, self.d_cond)
        self.txt_pool_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.txt_pool_proj = nn.Linear(2 * self.d_cond, self.d_cond)

        self.vis_ln = nn.LayerNorm(self.vis_dim)
        self.vis_proj = nn.Linear(self.vis_dim, self.d_cond)
        self.vis_pos_proj = nn.Linear(pos_dim, self.d_cond)
        self.vis_txt_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self = _TransformerBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)

        self.vis_pool_q = nn.Embedding(self.num_vis_queries, self.d_cond)
        self.vis_pool_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.vis_pool_proj = nn.Linear(self.num_vis_queries * self.d_cond, self.d_cond)

        # 30x18 Q@K spatial pyramid (preserves per-head spatial consensus spikes + softmax probs!)
        self.attn_proj = nn.Linear(2 * self.attn_channels, self.d_cond)
        self.attn_click_head = nn.Linear(2 * self.attn_channels, 1)  # direct pretrained Q@K click verifier!
        self.spatial_pos_proj = nn.Linear(pos_dim, self.d_cond)
        self.spatial_film = nn.Linear(2 * self.d_cond, 2 * self.d_cond)
        self.conv1 = _SpatialResConv2d(self.d_cond, dilation=1)
        self.conv2 = _SpatialResConv2d(self.d_cond, dilation=2)
        self.conv3 = _SpatialResConv2d(self.d_cond, dilation=1)

        # Visually-grounded instruction token verifier (strictly pad-masked!)
        self.span_txt_vis_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.span_ans_film = nn.Linear(self.d_cond, 2 * self.d_cond)
        self.span_txt_self = _TransformerBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)

        # 2. DirectSimplexMatch & Direct Spatial/Scroll Verifier Heads (linear in candidate!)
        self.vis_click_ln = nn.LayerNorm(self.d_cond)
        self.vis_click_head = nn.Linear(self.d_cond, 1)

        self.exp_span_ln = nn.LayerNorm(self.d_cond)
        self.exp_start_head = nn.Linear(self.d_cond, 1)
        self.exp_end_head = nn.Linear(self.d_cond, 1)

        global_dim = 3 * self.d_cond
        if self.use_direct_type:
            self.exp_type_ln = nn.LayerNorm(global_dim)
            self.exp_type_head = nn.Linear(global_dim, SM_NUM_ACTION_TYPES)

        self.exp_key_ln = nn.LayerNorm(global_dim)
        self.exp_key_head = nn.Linear(global_dim, SM_NUM_KEYS)

        self.exp_scroll_ln = nn.LayerNorm(global_dim)
        self.exp_scroll_head = nn.Linear(global_dim, 1)

        # 3. Pure Zero-Norm GELU Residual Scoring Trunk
        extra_s = 1 if self.use_direct_type else 0
        # Vectors (d_cond): c_ans, c_vis, c_txt, v_fine, v_mid, v_nbhd, v_fine*c_ans, s_tok, e_tok, s_tok*c_ans, e_tok*c_ans = 11
        # Plus direct raw attn_grid (spatial-z + softmax-prob) cursor readout (2 * attn_channels)
        in_dim = (SM_NUM_ACTION_TYPES + 2 + 1 + SM_NUM_KEYS + 3 + 5 + extra_s) + 11 * self.d_cond + 2 * self.attn_channels
        self.trunk_in = nn.Linear(in_dim, self.d_trunk)
        self.res1 = _ZeroNormResBlock(self.d_trunk)
        self.res2 = _ZeroNormResBlock(self.d_trunk)
        self.res3 = _ZeroNormResBlock(self.d_trunk)
        self.readout = nn.Linear(self.d_trunk, 1)

    def forward(
        self,
        candidate: torch.Tensor,
        attn_grid: torch.Tensor,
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

        attn_f = attn_grid.to(device=device, dtype=dtype)  # [B, 540, C_heads]
        vis_f = h_vis_grid.to(device=device, dtype=dtype)  # [B, 135, D_vis]
        txt_f = h_txt.to(device=device, dtype=dtype)  # [B, 64, D_txt]
        l_txt = txt_f.shape[1]

        if txt_mask is None:
            txt_mask_b = torch.ones((bsz, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = txt_mask.to(device=device, dtype=torch.bool)
        mask_f = txt_mask_b.to(dtype=dtype)

        # --- Conditioning encodings (detached from candidate -> zero dual tangents!) ---
        if h_ans is None:
            c_ans = torch.zeros((bsz, self.d_cond), device=device, dtype=dtype)
        else:
            c_ans = F.gelu(self.ans_proj(self.ans_ln(h_ans.to(device=device, dtype=dtype))))

        txt_pos_idx = torch.arange(l_txt, device=device, dtype=torch.long).clamp(max=self.max_txt_len - 1)
        txt_feat = self.txt_proj(self.txt_ln(txt_f)) + self.txt_pos_emb(txt_pos_idx).unsqueeze(0)
        tq0 = self.txt_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        c_txt = F.gelu(
            self.txt_pool_proj(self.txt_pool_cross(tq0, txt_feat, memory_mask=txt_mask_b).reshape(bsz, 2 * self.d_cond))
        )

        vis_pos = self.vis_pos_enc.to(device=device, dtype=dtype)
        vis_coarse = self.vis_proj(self.vis_ln(vis_f)) + self.vis_pos_proj(vis_pos).unsqueeze(0)
        vis_coarse = self.vis_txt_cross(vis_coarse, txt_feat, memory_mask=txt_mask_b)
        vis_coarse = self.vis_self(vis_coarse)

        vq0 = self.vis_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        c_vis = F.gelu(
            self.vis_pool_proj(
                self.vis_pool_cross(vq0, vis_coarse).reshape(bsz, self.num_vis_queries * self.d_cond)
            )
        )
        global_pair = torch.cat((c_ans, c_vis, c_txt), dim=-1)

        # High-Res 30x18 Q@K spatial pyramid (conditioning-only spatial per-head standardization!)
        attn_z = (attn_f - attn_f.mean(dim=1, keepdim=True)) * torch.rsqrt(
            attn_f.var(dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        attn_p = F.softmax(attn_f, dim=1) * 20.0
        attn_in = torch.cat((attn_z, attn_p), dim=-1)  # [B, 540, 2*C_heads]
        attn_2d = (
            self.attn_proj(attn_in)
            .view(bsz, self.attn_grid_h, self.attn_grid_w, self.d_cond)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        vis_2d = (
            vis_coarse.view(bsz, self.vis_grid_h, self.vis_grid_w, self.d_cond)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        if (self.vis_grid_h, self.vis_grid_w) != (self.attn_grid_h, self.attn_grid_w):
            vis_2d = F.interpolate(
                vis_2d, size=(self.attn_grid_h, self.attn_grid_w), mode="bilinear", align_corners=False
            )
        pos_2d = (
            self.spatial_pos_proj(self.attn_pos_enc.to(device=device, dtype=dtype))
            .view(1, self.attn_grid_h, self.attn_grid_w, self.d_cond)
            .permute(0, 3, 1, 2)
        )
        sp_2d = attn_2d + vis_2d + pos_2d
        gamma, beta = self.spatial_film(torch.cat((c_ans, c_txt), dim=-1)).chunk(2, dim=-1)
        sp_2d = sp_2d * (1.0 + 0.25 * torch.tanh(gamma)[:, :, None, None]) + 0.25 * beta[:, :, None, None]
        sp_2d = self.conv3(self.conv2(self.conv1(sp_2d)))
        spatial_feat = sp_2d.permute(0, 2, 3, 1).reshape(
            bsz, self.attn_grid_h * self.attn_grid_w, self.d_cond
        )  # [B, 540, d_cond]

        # Strictly pad-masked multimodal text tokens for span verification
        span_txt = self.span_txt_vis_cross(txt_feat, vis_coarse) * mask_f.unsqueeze(-1)
        sg, sb = self.span_ans_film(c_ans).chunk(2, dim=-1)
        span_txt = (span_txt * (1.0 + 0.25 * torch.tanh(sg).unsqueeze(1)) + 0.25 * sb.unsqueeze(1)) * mask_f.unsqueeze(-1)
        span_txt = self.span_txt_self(span_txt, mask=txt_mask_b) * mask_f.unsqueeze(-1)

        # --- 3-Scale fwAD-Safe Fixed-Coordinate Gaussian Spatial Cursor Readout on 30x18 ---
        coords = self.attn_coords.to(device=device, dtype=dtype)
        diff = coords.unsqueeze(0) - xy_out.unsqueeze(1)  # [B, 540, 2]
        d2 = (diff * diff).sum(dim=-1)  # [B, 540]
        w_fine = F.softmax(-d2 / (2.0 * self.sigma_fine * self.sigma_fine), dim=-1)
        w_mid = F.softmax(-d2 / (2.0 * self.sigma_mid * self.sigma_mid), dim=-1)
        w_nbhd = F.softmax(-d2 / (2.0 * self.sigma_nbhd * self.sigma_nbhd), dim=-1)

        v_fine = torch.bmm(w_fine.unsqueeze(1), spatial_feat).squeeze(1) * p_click
        v_mid = torch.bmm(w_mid.unsqueeze(1), spatial_feat).squeeze(1) * p_click
        v_nbhd = torch.bmm(w_nbhd.unsqueeze(1), spatial_feat).squeeze(1) * p_click
        attn_at_cursor = torch.bmm(w_fine.unsqueeze(1), attn_in).squeeze(1) * p_click  # [B, 2*C_heads]

        # Strictly zero-mean spatial click verifier combining Conv pyramid + raw Q@K heads!
        vis_click_scores = (
            self.vis_click_head(self.vis_click_ln(spatial_feat)).squeeze(-1)
            + self.attn_click_head(attn_in).squeeze(-1)
        )  # [B, 540]
        vis_click_scores = vis_click_scores - vis_click_scores.mean(dim=-1, keepdim=True)
        direct_click_logit = (
            (
                0.65 * (w_fine * vis_click_scores).sum(dim=-1, keepdim=True)
                + 0.35 * (w_mid * vis_click_scores).sum(dim=-1, keepdim=True)
            )
            * p_click
            * self.click_direct_scale
        )

        # --- DirectSimplexMatch for Span Start & End ---
        span_ln = self.exp_span_ln(span_txt)
        pred_start = self.exp_start_head(span_ln).squeeze(-1)
        pred_end = self.exp_end_head(span_ln).squeeze(-1)
        mask_denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        pred_start = (pred_start - (pred_start * mask_f).sum(dim=-1, keepdim=True) / mask_denom) * mask_f
        pred_end = (pred_end - (pred_end * mask_f).sum(dim=-1, keepdim=True) / mask_denom) * mask_f

        direct_start_logit = (span_start * pred_start).sum(dim=-1, keepdim=True) * p_text * self.span_direct_scale
        direct_end_logit = (span_end * pred_end).sum(dim=-1, keepdim=True) * p_text * self.span_direct_scale

        s_tok = torch.bmm(span_start.unsqueeze(1), span_txt).squeeze(1) * p_text
        e_tok = torch.bmm(span_end.unsqueeze(1), span_txt).squeeze(1) * p_text
        pos_w = self.span_pos_norm[:l_txt].to(device=device, dtype=dtype).unsqueeze(0)
        exp_s_pos = (span_start * pos_w).sum(dim=-1, keepdim=True) * p_text
        exp_e_pos = (span_end * pos_w).sum(dim=-1, keepdim=True) * p_text
        span_len_feat = exp_e_pos - exp_s_pos

        # --- DirectSimplexMatch for Action-Type (5), Key (6), and Direct Scroll (1) ---
        if self.use_direct_type:
            pred_type = self.exp_type_head(self.exp_type_ln(global_pair))
            pred_type = pred_type - pred_type.mean(dim=-1, keepdim=True)
            direct_type_logit = (p_type * pred_type).sum(dim=-1, keepdim=True) * self.type_direct_scale
        else:
            direct_type_logit = None

        pred_key = self.exp_key_head(self.exp_key_ln(global_pair))
        pred_key = pred_key - pred_key.mean(dim=-1, keepdim=True)
        direct_key_logit = (key_out * pred_key).sum(dim=-1, keepdim=True) * p_key * self.key_direct_scale

        pred_scroll = torch.tanh(self.exp_scroll_head(self.exp_scroll_ln(global_pair)))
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
        trunk_parts.extend(
            [
                c_ans,
                c_vis,
                c_txt,
                v_fine,
                v_mid,
                v_nbhd,
                v_fine * c_ans,
                s_tok,
                e_tok,
                s_tok * c_ans,
                e_tok * c_ans,
                attn_at_cursor,
            ]
        )

        h = F.gelu(self.trunk_in(torch.cat(trunk_parts, dim=-1)))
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
