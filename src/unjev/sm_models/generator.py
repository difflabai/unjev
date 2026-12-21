"""Conditional ParticleGAN Generator for unjev/sm (L=0 Jev-Visual-101M + Span-Copy).

Maps `(z, h_vis_grid [B, 240, 1024], h_txt [B, 64, 1024], txt_mask [B, 64]) -> action [B, 142]`
with ZERO `h_ans` dependency (no per-frame LM required -> ~90-103 FPS live on RTX A6000!).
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


def build_2d_rect_grid_features(
    grid_h: int,
    grid_w: int,
    num_freqs: int = 8,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return row-major 2D coordinates `[H*W, 2]` in `[-1, 1]^2` and Fourier pos enc `[H*W, 2+4*F]`."""
    xs = (torch.arange(grid_w, device=device, dtype=dtype) + 0.5) / float(grid_w) * 2.0 - 1.0
    ys = (torch.arange(grid_h, device=device, dtype=dtype) + 0.5) / float(grid_h) * 2.0 - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)  # [H*W, 2]

    freqs = (2.0 ** torch.arange(num_freqs, device=device, dtype=dtype)) * math.pi
    x_ang = coords[:, 0:1] * freqs.unsqueeze(0)
    y_ang = coords[:, 1:2] * freqs.unsqueeze(0)
    pos_enc = torch.cat(
        (coords, torch.sin(x_ang), torch.cos(x_ang), torch.sin(y_ang), torch.cos(y_ang)),
        dim=-1,
    )
    return coords, pos_enc


class UnjevSmGenerator(nn.Module):
    """Conditional ParticleGAN Generator for unjev/sm (640x384 20x12 grid, D_action=142).

    Architecture highlights:
    1. L=0 Vision-Only + Episode-Cached Text Conditioning (no `h_ans` required):
       - Attentive pooling over `h_txt [B, 64, 1024]` extracts a sharp instruction summary
         without template mean-pool anisotropy.
       - Visual-to-text cross-attention + 2 bidirectional 2D Transformer blocks over the
         `20x12 = 240` spatial grid handle real web UIs, scrollbars, focus rings, and Minesweeper.
       - Attentive visual pooling extracts global screen state `c_vis` natively inside G.
    2. Exact 1:1 RMS-balanced particle fusion (`z` + `c_global`) supporting both `[B, Z]`
       and vectorized `[B, K, Z]` multi-particle inference in one pass.
    3. Particle-modulated spatial click pointer over `20x12` patches + bounded sub-patch
       refinement (`xy_out` in `[-1, 1]^2`).
    4. Dedicated scroll (`scroll_dy` in `[-1, 1]`) and key (`6`-way) heads.
    5. Coherent Instruction Span-Copy pointer heads `(span_start, span_end)` over `h_txt`
       enriched by visual focus cross-attention, with `q_end` conditioned on soft expected
       start token `t_start` for zero-shot open-vocabulary typing!
    6. 100% strict `particlegan.init.deterministic_orthogonal_` compatible.
    """

    def __init__(
        self,
        z_dim: int = 32,
        vlm_dim: int = 1024,
        d_model: int = 256,
        num_heads: int = 4,
        grid_h: int = 12,
        grid_w: int = 20,
        max_txt_len: int = SM_SPAN_LEN,
        num_pos_freqs: int = 8,
        gate_unused: bool = True,
        temperature: float = 1.0,
        num_vis_queries: int = 2,
        ptr_scale: float = 3.0,
        refine_max: float = 0.14,
        use_h_ans: bool = False,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.vlm_dim = int(vlm_dim)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.max_txt_len = int(max_txt_len)
        self.num_pos_freqs = int(num_pos_freqs)
        self.gate_unused = bool(gate_unused)
        self.temperature = float(temperature)
        self.num_vis_queries = int(num_vis_queries)
        self.ptr_scale = float(ptr_scale)
        self.refine_max = float(refine_max)
        self.use_h_ans = bool(use_h_ans)
        self.action_dim = SM_ACTION_DIM

        pos_dim = 2 + 4 * self.num_pos_freqs
        coords, pos_enc = build_2d_rect_grid_features(
            self.grid_h, self.grid_w, num_freqs=self.num_pos_freqs
        )
        self.register_buffer("grid_coords", coords, persistent=False)
        self.register_buffer("grid_pos_enc", pos_enc, persistent=False)

        # 1. Instruction token encoder + attentive summary pooling (no mean-pool anisotropy)
        self.txt_ln = nn.LayerNorm(self.vlm_dim)
        self.txt_proj = nn.Linear(self.vlm_dim, self.d_model)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_model)
        self.txt_pool_q = nn.Embedding(2, self.d_model)
        self.txt_pool_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.txt_pool_proj = nn.Linear(2 * self.d_model, self.d_model)
        self.txt_out_ln = nn.LayerNorm(self.d_model)

        # 2. 2D Visual grid encoder (20x12) conditioned on token-level h_txt + 2-layer 2D reasoning
        self.vis_ln = nn.LayerNorm(self.vlm_dim)
        self.vis_proj = nn.Linear(self.vlm_dim, self.d_model)
        self.vis_pos_proj = nn.Linear(pos_dim, self.d_model)
        self.vis_cond_film = nn.Linear(self.d_model, 2 * self.d_model)
        self.vis_txt_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self1 = _TransformerBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self2 = _TransformerBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)

        # Attentive visual global summary (natively replaces LM h_ans at zero LM cost!)
        self.vis_pool_q = nn.Embedding(self.num_vis_queries, self.d_model)
        self.vis_pool_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.vis_pool_proj = nn.Linear(self.num_vis_queries * self.d_model, self.d_model)
        self.vis_out_ln = nn.LayerNorm(self.d_model)

        if self.use_h_ans:
            self.ans_ln = nn.LayerNorm(self.vlm_dim)
            self.ans_proj = nn.Linear(self.vlm_dim, self.d_model)
            self.ans_out_ln = nn.LayerNorm(self.d_model)

        # 3. Balanced particle + global state fusion (exact 50/50 RMS parity at step 0)
        self.cond_proj = nn.Linear((3 if self.use_h_ans else 2) * self.d_model, self.d_model)
        self.cond_out_ln = nn.LayerNorm(self.d_model)
        self.z_proj = nn.Linear(self.z_dim, self.d_model)
        self.z_out_ln = nn.LayerNorm(self.d_model)
        self.fuse_fc1 = nn.Linear(2 * self.d_model, self.d_model)
        self.fuse_fc2 = nn.Linear(self.d_model, self.d_model)

        # 4. Particle-modulated token-level text + visual cross-attn & spatial click pointer
        self.click_txt_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.click_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.ptr_q_ln = nn.LayerNorm(self.d_model)
        self.ptr_k_ln = nn.LayerNorm(self.d_model)
        self.ptr_q = nn.Linear(self.d_model, self.d_model)
        self.ptr_k = nn.Linear(self.d_model, self.d_model)
        self.xy_refine_fc1 = nn.Linear(2 * self.d_model, self.d_model)
        self.xy_refine_fc2 = nn.Linear(self.d_model, 2)

        # 5. Action-Type (5), Scroll (1), and Key (6) heads
        head_in = (5 if self.use_h_ans else 4) * self.d_model
        self.type_fc1 = nn.Linear(head_in, self.d_model)
        self.type_fc2 = nn.Linear(self.d_model, SM_NUM_ACTION_TYPES)

        self.scroll_fc1 = nn.Linear(head_in, self.d_model)
        self.scroll_fc2 = nn.Linear(self.d_model, 1)

        self.key_fc1 = nn.Linear(head_in, self.d_model)
        self.key_fc2 = nn.Linear(self.d_model, SM_NUM_KEYS)

        # 6. Visually-grounded Instruction Span-Copy pointer heads (span_start, span_end)
        self.span_txt_vis_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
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
        z: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
        h_ans: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = h_vis_grid.shape[0]
        if z.ndim == 3:
            if z.shape[0] != bsz:
                raise ValueError(f"z batch {z.shape[0]} != h_vis_grid batch {bsz}")
            num_k = z.shape[1]
            z_flat = z.reshape(bsz * num_k, z.shape[-1])
            multi_k = True
        elif z.ndim == 2:
            if z.shape[0] != bsz:
                raise ValueError(f"z batch {z.shape[0]} != h_vis_grid batch {bsz}")
            num_k = 1
            z_flat = z
            multi_k = False
        else:
            raise ValueError(f"Expected z with 2 or 3 dims, got shape {tuple(z.shape)}")

        dtype = z_flat.dtype
        device = z_flat.device
        h_vis_f = h_vis_grid.to(device=device, dtype=dtype)
        h_txt_f = h_txt.to(device=device, dtype=dtype)
        n_vis = h_vis_f.shape[1]
        l_txt = h_txt_f.shape[1]

        if txt_mask is None:
            txt_mask_b = torch.ones((bsz, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = txt_mask.to(device=device, dtype=torch.bool)

        # --- Shared conditioning encoding (computed ONCE per screenshot, before K expansion) ---
        txt_pos_idx = torch.arange(l_txt, device=device, dtype=torch.long).clamp(max=self.max_txt_len - 1)
        txt_tokens = self.txt_proj(self.txt_ln(h_txt_f)) + self.txt_pos_emb(txt_pos_idx).unsqueeze(0)  # [B, 64, D]
        tq0 = self.txt_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        t_pool = self.txt_pool_cross(tq0, txt_tokens, memory_mask=txt_mask_b).reshape(bsz, 2 * self.d_model)
        c_txt = self.txt_out_ln(F.gelu(self.txt_pool_proj(t_pool)))  # [B, D]

        coords, pos_enc = self._get_grid_buffers(n_vis, device, dtype)
        vis = self.vis_proj(self.vis_ln(h_vis_f)) + self.vis_pos_proj(pos_enc).unsqueeze(0)  # [B, 240, D]
        gamma, beta = self.vis_cond_film(c_txt).chunk(2, dim=-1)
        vis = vis * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        vis = self.vis_txt_cross(vis, txt_tokens, memory_mask=txt_mask_b)
        vis = self.vis_self1(vis)
        vis_tokens = self.vis_self2(vis)  # [B, 240, D]

        vq0 = self.vis_pool_q.weight.unsqueeze(0).expand(bsz, -1, -1)
        v_pool = self.vis_pool_cross(vq0, vis_tokens).reshape(bsz, self.num_vis_queries * self.d_model)
        c_vis = self.vis_out_ln(F.gelu(self.vis_pool_proj(v_pool)))  # [B, D]
        if self.use_h_ans:
            if h_ans is None:
                c_ans = torch.zeros_like(c_vis)
            else:
                c_ans = self.ans_out_ln(F.gelu(self.ans_proj(self.ans_ln(h_ans.to(device=device, dtype=dtype)))))
            c_global = self.cond_out_ln(F.gelu(self.cond_proj(torch.cat((c_vis, c_txt, c_ans), dim=-1))))
        else:
            c_ans = None
            c_global = self.cond_out_ln(F.gelu(self.cond_proj(torch.cat((c_vis, c_txt), dim=-1))))  # [B, D]

        # Visually-grounded instruction tokens for open-vocab span-copy (computed ONCE before K expansion)
        mask_f = txt_mask_b.unsqueeze(-1).to(dtype=dtype)
        span_txt = self.span_txt_vis_cross(txt_tokens, vis_tokens) * mask_f
        span_txt = self.span_txt_self(span_txt, mask=txt_mask_b) * mask_f  # [B, 64, D]
        span_txt_ln = self.span_k_ln(span_txt)
        span_sk = self.span_start_k(span_txt_ln)  # [B, 64, D]
        span_ek = self.span_end_k(span_txt_ln)  # [B, 64, D]

        if multi_k:
            c_vis_k = c_vis.repeat_interleave(num_k, dim=0)
            c_txt_k = c_txt.repeat_interleave(num_k, dim=0)
            c_ans_k = c_ans.repeat_interleave(num_k, dim=0) if c_ans is not None else None
            c_global_k = c_global.repeat_interleave(num_k, dim=0)
            vis_k = vis_tokens.repeat_interleave(num_k, dim=0)
            txt_k = txt_tokens.repeat_interleave(num_k, dim=0)
            txt_mask_k = txt_mask_b.repeat_interleave(num_k, dim=0)
            span_txt_k = span_txt.repeat_interleave(num_k, dim=0)
            span_sk_k = span_sk.repeat_interleave(num_k, dim=0)
            span_ek_k = span_ek.repeat_interleave(num_k, dim=0)
        else:
            c_vis_k = c_vis
            c_txt_k = c_txt
            c_ans_k = c_ans
            c_global_k = c_global
            vis_k = vis_tokens
            txt_k = txt_tokens
            txt_mask_k = txt_mask_b
            span_txt_k = span_txt
            span_sk_k = span_sk
            span_ek_k = span_ek

        # --- Particle + Global Fusion (1:1 RMS balance at step 0) ---
        z_feat = self.z_out_ln(self.z_proj(z_flat))
        q0 = F.gelu(self.fuse_fc1(torch.cat((z_feat, c_global_k), dim=-1)))
        q0 = q0 + self.fuse_fc2(F.gelu(q0))  # [BK, D]

        # --- Particle-Modulated Spatial Click Pointer ---
        q_txt = self.click_txt_cross(q0.unsqueeze(1), txt_k, memory_mask=txt_mask_k).squeeze(1)
        q1 = self.click_cross(q_txt.unsqueeze(1), vis_k).squeeze(1)  # [BK, D]

        ptr_logits = torch.bmm(
            self.ptr_k(self.ptr_k_ln(vis_k)), self.ptr_q(self.ptr_q_ln(q1)).unsqueeze(-1)
        ).squeeze(-1) * (self.ptr_scale / math.sqrt(float(self.d_model)))  # [BK, N_vis]
        alpha = F.softmax(ptr_logits, dim=-1)
        xy_base = torch.matmul(alpha, coords)  # [BK, 2] in [-1, 1]^2
        v_sel = torch.bmm(alpha.unsqueeze(1), vis_k).squeeze(1)  # [BK, D]

        delta_raw = self.xy_refine_fc2(F.gelu(self.xy_refine_fc1(torch.cat((q1, v_sel), dim=-1))))
        margin = (1.0 - xy_base.abs()).clamp(min=0.0, max=self.refine_max)
        xy_raw = xy_base + margin * torch.tanh(delta_raw)

        # --- Action-Type, Scroll, Key Heads ---
        if c_ans_k is not None:
            shared_head = torch.cat((q1, v_sel, c_vis_k, c_txt_k, c_ans_k), dim=-1)
        else:
            shared_head = torch.cat((q1, v_sel, c_vis_k, c_txt_k), dim=-1)
        type_logits = self.type_fc2(F.gelu(self.type_fc1(shared_head)))  # [BK, 5]
        scroll_raw = self.scroll_fc2(F.gelu(self.scroll_fc1(shared_head)))  # [BK, 1]
        key_logits = self.key_fc2(F.gelu(self.key_fc1(shared_head)))  # [BK, 6]

        # --- Instruction Span-Copy Pointer Heads (zero-shot open-vocab typing) ---
        qs_h = F.gelu(self.span_start_q_fc1(torch.cat((q1, v_sel, c_vis_k), dim=-1)))
        qs = self.span_start_q(self.span_start_q_ln(qs_h))  # [BK, D]
        start_logits = torch.bmm(span_sk_k, qs.unsqueeze(-1)).squeeze(-1) * (
            3.0 / math.sqrt(float(self.d_model))
        )  # [BK, 64]

        # Soft start-token summary informs end-pointer so (start, end) lock coherently onto the same substring
        start_valid = txt_mask_k.clone()
        start_valid[:, 0] = False
        has_tok = start_valid.any(dim=-1, keepdim=True)
        fallback0 = torch.zeros_like(start_valid)
        fallback0[:, 0] = True
        start_valid = torch.where(has_tok, start_valid, fallback0)
        p_start_soft = F.softmax(start_logits.masked_fill(~start_valid, -1e4), dim=-1)
        t_start = torch.bmm(p_start_soft.unsqueeze(1), span_txt_k).squeeze(1)  # [BK, D]

        qe_h = F.gelu(self.span_end_q_fc1(torch.cat((q1, v_sel, t_start), dim=-1)))
        qe = self.span_end_q(self.span_end_q_ln(qe_h))  # [BK, D]
        end_logits = torch.bmm(span_ek_k, qe.unsqueeze(-1)).squeeze(-1) * (
            3.0 / math.sqrt(float(self.d_model))
        )  # [BK, 64]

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
