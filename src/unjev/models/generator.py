"""ParticleGAN Generator G(z, h_ans, h_vis_grid, h_txt, txt_mask) -> interpretable action."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from unjev.models.action_codec import (
    CHAR_VOCAB_SIZE,
    MAX_TEXT_LEN,
    WORD_VOCAB_SIZE,
    action_dim_for_head,
    compose_action_tensor,
)


def build_2d_grid_features(
    grid_h: int,
    grid_w: int,
    num_freqs: int = 8,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build row-major 2D normalized patch centers in `[-1, 1]^2` and sinusoidal encodings.

    Returns:
        coords: `[grid_h * grid_w, 2]` with `(x, y)` in `[-1, 1]^2` (row-major: y varies outer, x varies inner)
        pos_enc: `[grid_h * grid_w, 2 + 4 * num_freqs]` concatenating `(x, y)` and 2D Fourier features
    """
    ys = torch.linspace(-1.0 + 1.0 / grid_h, 1.0 - 1.0 / grid_h, grid_h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0 + 1.0 / grid_w, 1.0 - 1.0 / grid_w, grid_w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack((gx, gy), dim=-1).reshape(grid_h * grid_w, 2)

    freqs = (2.0 ** torch.arange(num_freqs, device=device, dtype=dtype)) * math.pi
    ang_x = coords[:, 0:1] * freqs.unsqueeze(0)
    ang_y = coords[:, 1:2] * freqs.unsqueeze(0)
    pos_enc = torch.cat(
        (coords, torch.sin(ang_x), torch.cos(ang_x), torch.sin(ang_y), torch.cos(ang_y)),
        dim=-1,
    )
    return coords, pos_enc


class _ManualMultiHeadAttention(nn.Module):
    """Pure Linear + explicit softmax attention (strict deterministic_orthogonal_ & fwAD safe)."""

    def __init__(self, d_model: int, num_heads: int = 4) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.o_proj = nn.Linear(self.d_model, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, lq, _ = query.shape
        lk = key_value.shape[1]

        q = self.q_proj(query).view(bsz, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if key_valid_mask is not None:
            valid = key_valid_mask.to(dtype=torch.bool, device=scores.device)
            # Guarantee at least one valid key per row to avoid NaN softmax on empty instructions.
            has_any = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(has_any, valid, torch.ones_like(valid))
            scores = scores.masked_fill(~safe_valid[:, None, None, :], -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, lq, self.d_model)
        return self.o_proj(out)


class _TransformerBlock(nn.Module):
    """Pre-LN bidirectional attention + GELU FFN block built from standard layers only."""

    def __init__(self, d_model: int, num_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _ManualMultiHeadAttention(d_model, num_heads=num_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, d_model * ffn_mult)
        self.ffn2 = nn.Linear(d_model * ffn_mult, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, key_valid_mask=mask)
        x = x + self.ffn2(F.gelu(self.ffn1(self.ln2(x))))
        return x


class _CrossAttnBlock(nn.Module):
    """Pre-LN cross-attention + GELU FFN block built from standard layers only."""

    def __init__(self, d_model: int, num_heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = _ManualMultiHeadAttention(d_model, num_heads=num_heads)
        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, d_model * ffn_mult)
        self.ffn2 = nn.Linear(d_model * ffn_mult, d_model)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = query + self.attn(self.ln_q(query), self.ln_kv(memory), key_valid_mask=memory_mask)
        x = x + self.ffn2(F.gelu(self.ffn1(self.ln_ffn(x))))
        return x


class UnjevGenerator(nn.Module):
    """Conditional ParticleGAN generator mapping `(z, Jev-Vision-0.8B features) -> action`.

    Key architectural properties:
    1. Bidirectional 2D visual context mixing over `h_vis_grid` (12x12) conditioned on `h_ans`
       so every Minesweeper tile sees all 8 neighbors + instruction before action selection.
    2. Balanced 50/50 energy fusion between learnable particle `z` and `h_ans`.
    3. Particle-modulated spatial grounding pointer head over the 12x12 visual grid + smooth
       sub-patch refinement for translation-equivariant, multimodal click generation.
    4. Char-slot typing decoder (`[8, 37]`) cross-attending over Jev instruction + visual tokens
       for OOD word generalization (plus optional bounded-vocab `[65]` ablation mode).
    5. Supports both `[B, z_dim]` (training/eval) and `[B, K, z_dim]` (vectorized K-particle cloud).
    """

    def __init__(
        self,
        z_dim: int = 32,
        vlm_dim: int = 1024,
        d_model: int = 256,
        num_heads: int = 4,
        grid_size: int = 12,
        max_txt_len: int = 32,
        text_head: str = "char",
        num_pos_freqs: int = 8,
        gate_unused: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if text_head not in ("char", "vocab"):
            raise ValueError(f"Unsupported text_head={text_head!r}; expected 'char' or 'vocab'")
        self.z_dim = int(z_dim)
        self.vlm_dim = int(vlm_dim)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.grid_size = int(grid_size)
        self.max_txt_len = int(max_txt_len)
        self.text_head = str(text_head)
        self.num_pos_freqs = int(num_pos_freqs)
        self.gate_unused = bool(gate_unused)
        self.temperature = float(temperature)
        self.action_dim = action_dim_for_head(self.text_head)

        pos_dim = 2 + 4 * self.num_pos_freqs
        coords, pos_enc = build_2d_grid_features(self.grid_size, self.grid_size, num_freqs=self.num_pos_freqs)
        self.register_buffer("grid_coords", coords, persistent=False)
        self.register_buffer("grid_pos_enc", pos_enc, persistent=False)

        # 1. Frozen VLM feature projections (unit-RMS normalized first to tame Jev hidden scales)
        self.ans_ln = nn.LayerNorm(self.vlm_dim)
        self.ans_proj = nn.Linear(self.vlm_dim, self.d_model)
        self.ans_out_ln = nn.LayerNorm(self.d_model)

        self.vis_ln = nn.LayerNorm(self.vlm_dim)
        self.vis_proj = nn.Linear(self.vlm_dim, self.d_model)
        self.vis_pos_proj = nn.Linear(pos_dim, self.d_model)
        self.vis_cond_film = nn.Linear(2 * self.d_model, 2 * self.d_model)
        self.vis_txt_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self_block = _TransformerBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)

        self.txt_ln = nn.LayerNorm(self.vlm_dim)
        self.txt_proj = nn.Linear(self.vlm_dim, self.d_model)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_model)
        self.txt_out_ln = nn.LayerNorm(self.d_model)

        # 2. Balanced particle + global instruction fusion (exact 1:1 RMS parity at step 0)
        self.cond_proj = nn.Linear(2 * self.d_model, self.d_model)
        self.cond_out_ln = nn.LayerNorm(self.d_model)
        self.z_proj = nn.Linear(self.z_dim, self.d_model)
        self.z_out_ln = nn.LayerNorm(self.d_model)
        self.fuse_fc1 = nn.Linear(2 * self.d_model, self.d_model)
        self.fuse_fc2 = nn.Linear(self.d_model, self.d_model)

        # 3. Particle-modulated token-level instruction + visual cross-attention + spatial pointer click head
        self.click_txt_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.click_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
        self.ptr_q_ln = nn.LayerNorm(self.d_model)
        self.ptr_k_ln = nn.LayerNorm(self.d_model)
        self.ptr_q = nn.Linear(self.d_model, self.d_model)
        self.ptr_k = nn.Linear(self.d_model, self.d_model)
        self.xy_refine_fc1 = nn.Linear(2 * self.d_model, self.d_model)
        self.xy_refine_fc2 = nn.Linear(self.d_model, 2)

        # 4. Action-type head ({click, type, done})
        self.type_fc1 = nn.Linear(3 * self.d_model, self.d_model)
        self.type_fc2 = nn.Linear(self.d_model, 3)

        # 5. Text head: char-slot cross-attention decoder OR bounded vocab MLP
        if self.text_head == "char":
            self.slot_emb = nn.Embedding(MAX_TEXT_LEN, self.d_model)
            self.slot_mod = nn.Linear(2 * self.d_model, self.d_model)
            self.slot_cross1 = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
            self.slot_self = _TransformerBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
            self.slot_cross2 = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
            self.slot_out_ln = nn.LayerNorm(self.d_model)
            self.slot_head = nn.Linear(self.d_model, CHAR_VOCAB_SIZE)
        else:
            self.vocab_cross = _CrossAttnBlock(self.d_model, num_heads=self.num_heads, ffn_mult=2)
            self.vocab_fc1 = nn.Linear(3 * self.d_model, self.d_model)
            self.vocab_fc2 = nn.Linear(self.d_model, WORD_VOCAB_SIZE)

    def _get_grid_buffers(
        self, n_vis: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if n_vis == self.grid_coords.shape[0]:
            return self.grid_coords.to(device=device, dtype=dtype), self.grid_pos_enc.to(device=device, dtype=dtype)
        side = int(math.isqrt(n_vis))
        if side * side != n_vis:
            raise ValueError(f"Expected square spatial visual grid, got N_vis={n_vis}")
        return build_2d_grid_features(side, side, num_freqs=self.num_pos_freqs, device=device, dtype=dtype)

    def forward(
        self,
        z: torch.Tensor,
        h_ans: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = h_ans.shape[0]
        if z.ndim == 3:
            if z.shape[0] != bsz:
                raise ValueError(f"z batch {z.shape[0]} != h_ans batch {bsz}")
            num_k = z.shape[1]
            z_flat = z.reshape(bsz * num_k, z.shape[-1])
            multi_k = True
        elif z.ndim == 2:
            if z.shape[0] != bsz:
                raise ValueError(f"z batch {z.shape[0]} != h_ans batch {bsz}")
            num_k = 1
            z_flat = z
            multi_k = False
        else:
            raise ValueError(f"Expected z with 2 or 3 dims, got shape {tuple(z.shape)}")

        dtype = z_flat.dtype
        device = z_flat.device
        h_ans_f = h_ans.to(device=device, dtype=dtype)
        h_vis_f = h_vis_grid.to(device=device, dtype=dtype)
        h_txt_f = h_txt.to(device=device, dtype=dtype)
        n_vis = h_vis_f.shape[1]
        l_txt = h_txt_f.shape[1]

        if txt_mask is None:
            txt_mask_b = torch.ones((bsz, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = txt_mask.to(device=device, dtype=torch.bool)

        # --- Shared conditioning encoding (computed once per screenshot, before K expansion) ---
        c_ans = self.ans_out_ln(F.gelu(self.ans_proj(self.ans_ln(h_ans_f))))  # [B, D]

        txt_pos_idx = torch.arange(l_txt, device=device, dtype=torch.long).clamp(max=self.max_txt_len - 1)
        txt_tokens = self.txt_proj(self.txt_ln(h_txt_f)) + self.txt_pos_emb(txt_pos_idx).unsqueeze(0)  # [B, L_txt, D]
        mask_f = txt_mask_b.to(dtype=dtype).unsqueeze(-1)
        c_txt = self.txt_out_ln((txt_tokens * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0))  # [B, D]
        c_global = self.cond_out_ln(F.gelu(self.cond_proj(torch.cat((c_ans, c_txt), dim=-1))))  # [B, D]

        coords, pos_enc = self._get_grid_buffers(n_vis, device, dtype)
        vis = self.vis_proj(self.vis_ln(h_vis_f)) + self.vis_pos_proj(pos_enc).unsqueeze(0)  # [B, N_vis, D]
        gamma, beta = self.vis_cond_film(torch.cat((c_ans, c_txt), dim=-1)).chunk(2, dim=-1)
        vis = vis * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        # Direct visual-to-instruction cross-attention for field-name & button grounding (click_then_type / dialog)
        vis = self.vis_txt_cross(vis, txt_tokens, memory_mask=txt_mask_b)
        vis_tokens = self.vis_self_block(vis)  # [B, N_vis, D] — bidirectional 2D Minesweeper reasoning

        if multi_k:
            c_ans_k = c_ans.repeat_interleave(num_k, dim=0)
            c_global_k = c_global.repeat_interleave(num_k, dim=0)
            vis_k = vis_tokens.repeat_interleave(num_k, dim=0)
            txt_k = txt_tokens.repeat_interleave(num_k, dim=0)
            txt_mask_k = txt_mask_b.repeat_interleave(num_k, dim=0)
        else:
            c_ans_k = c_ans
            c_global_k = c_global
            vis_k = vis_tokens
            txt_k = txt_tokens
            txt_mask_k = txt_mask_b

        bk = bsz * num_k

        # --- Particle + Global Query Fusion (exact 50/50 RMS balance at step 0) ---
        z_feat = self.z_out_ln(self.z_proj(z_flat))
        q0 = F.gelu(self.fuse_fc1(torch.cat((z_feat, c_global_k), dim=-1)))
        q0 = q0 + self.fuse_fc2(F.gelu(q0))  # [BK, D]

        # --- Particle-Modulated Token-Level Text + Spatial Grounding Click Head ---
        q_txt = self.click_txt_cross(q0.unsqueeze(1), txt_k, memory_mask=txt_mask_k).squeeze(1)  # [BK, D]
        q1 = self.click_cross(q_txt.unsqueeze(1), vis_k).squeeze(1)  # [BK, D]
        # Factor 3.0 compensates Linear's 1/sqrt(3) RMS init on both ptr_q and ptr_k -> sharp unit-scale pointer logits
        ptr_logits = torch.bmm(
            self.ptr_k(self.ptr_k_ln(vis_k)), self.ptr_q(self.ptr_q_ln(q1)).unsqueeze(-1)
        ).squeeze(-1) * (3.0 / math.sqrt(float(self.d_model)))  # [BK, N_vis]
        alpha = F.softmax(ptr_logits, dim=-1)  # [BK, N_vis]
        xy_base = torch.matmul(alpha, coords)  # [BK, 2] in [-1, 1]^2
        v_sel = torch.bmm(alpha.unsqueeze(1), vis_k).squeeze(1)  # [BK, D]

        delta_raw = self.xy_refine_fc2(F.gelu(self.xy_refine_fc1(torch.cat((q1, v_sel), dim=-1))))
        # Smooth margin keeps xy_raw strictly inside [-1, 1] without corner shrinkage or hard-clamp dead grads.
        margin = (1.0 - xy_base.abs()).clamp(min=0.02, max=0.18)
        xy_raw = xy_base + margin * torch.tanh(delta_raw)

        # --- Action-Type Head ---
        type_logits = self.type_fc2(F.gelu(self.type_fc1(torch.cat((q1, v_sel, c_ans_k), dim=-1))))  # [BK, 3]

        # --- Text Head ---
        if self.text_head == "char":
            slot_ids = torch.arange(MAX_TEXT_LEN, device=device, dtype=torch.long)
            slots = self.slot_emb(slot_ids).unsqueeze(0).expand(bk, -1, -1)  # [BK, 8, D]
            slots = slots + self.slot_mod(
                torch.cat((q1, c_ans_k), dim=-1)
            ).unsqueeze(1)
            # Cross-attend directly over masked instruction tokens (no 144-token visual dilution) so
            # each slot locks crisply onto the quoted target word tokens in h_txt.
            slots = self.slot_cross1(slots, txt_k, memory_mask=txt_mask_k)
            slots = self.slot_self(slots)
            slots = self.slot_cross2(slots, txt_k, memory_mask=txt_mask_k)
            text_logits = self.slot_head(self.slot_out_ln(slots))  # [BK, 8, 37]
        else:
            txt_ctx = self.vocab_cross(q1.unsqueeze(1), txt_k, memory_mask=txt_mask_k).squeeze(1)
            text_logits = self.vocab_fc2(
                F.gelu(self.vocab_fc1(torch.cat((q1, txt_ctx, c_ans_k), dim=-1)))
            )  # [BK, 65]

        action = compose_action_tensor(
            type_logits,
            xy_raw,
            text_logits,
            text_head=self.text_head,
            gate_unused=self.gate_unused,
            temperature=self.temperature,
        )
        if multi_k:
            return action.view(bsz, num_k, self.action_dim)
        return action
