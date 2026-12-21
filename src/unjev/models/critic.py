"""fwAD-safe ParticleGAN Critic D(action, h_ans, h_vis_grid, h_txt, txt_mask) -> logit."""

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
    split_action_tensor,
)
from unjev.models.generator import _CrossAttnBlock, _TransformerBlock, build_2d_grid_features


class _ZeroNormResBlock(nn.Module):
    """Pure zero-norm GELU residual block preserving exact fwAD R1 Lipschitz geometry."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.fc2(F.gelu(self.fc1(x)))


class UnjevCritic(nn.Module):
    """Conditional critic with fwAD-safe Multi-Scale Gaussian Spatial Cursor Readout.

    Key architectural properties:
    1. Zero `F.grid_sample` calls (PyTorch `grid_sampler_2d` lacks forward-mode AD). Instead uses
       exact differentiable 2D Gaussian softmax kernels over the 12x12 visual grid at two scales:
       - `sigma_local = 0.08` (~1 patch / clicked tile)
       - `sigma_nbhd  = 0.25` (~3x3 Minesweeper neighborhood around clicked tile)
    2. Conditioning visual tokens run through 1 bidirectional 2D self-attention block so `D`
       evaluates Minesweeper neighbor clues/flags alongside the clicked tile.
    3. Typing verification branch cross-attends candidate char-slot probabilities directly to
       `h_txt` instruction tokens using manual softmax (intercepted cleanly by `DualSafeSoftmaxMode`
       and `UnifiedV20`'s `_FwADSafeAttentionMode`).
    4. Candidate scoring trunk is pure zero-norm GELU residual MLP (no LayerNorm/BatchNorm on
       candidate activations) for clean `UnifiedV20CriticPenalty` fwAD R1 regularization.
    """

    def __init__(
        self,
        vlm_dim: int = 1024,
        d_cond: int = 192,
        d_trunk: int = 384,
        d_text: int = 128,
        num_heads: int = 4,
        grid_size: int = 12,
        max_txt_len: int = 32,
        text_head: str = "char",
        sigma_local: float = 0.08,
        sigma_nbhd: float = 0.25,
        num_pos_freqs: int = 8,
    ) -> None:
        super().__init__()
        if text_head not in ("char", "vocab"):
            raise ValueError(f"Unsupported text_head={text_head!r}; expected 'char' or 'vocab'")
        self.vlm_dim = int(vlm_dim)
        self.d_cond = int(d_cond)
        self.d_trunk = int(d_trunk)
        self.d_text = int(d_text)
        self.num_heads = int(num_heads)
        self.grid_size = int(grid_size)
        self.max_txt_len = int(max_txt_len)
        self.text_head = str(text_head)
        self.sigma_local = float(sigma_local)
        self.sigma_nbhd = float(sigma_nbhd)
        self.num_pos_freqs = int(num_pos_freqs)
        self.action_dim = action_dim_for_head(self.text_head)

        pos_dim = 2 + 4 * self.num_pos_freqs
        coords, pos_enc = build_2d_grid_features(self.grid_size, self.grid_size, num_freqs=self.num_pos_freqs)
        self.register_buffer("grid_coords", coords, persistent=False)
        self.register_buffer("grid_pos_enc", pos_enc, persistent=False)

        # 1. Conditioning encoders (strictly on detached VLM features; no dual tangent here)
        self.ans_ln = nn.LayerNorm(self.vlm_dim)
        self.ans_proj = nn.Linear(self.vlm_dim, self.d_cond)

        self.vis_ln = nn.LayerNorm(self.vlm_dim)
        self.vis_proj = nn.Linear(self.vlm_dim, self.d_cond)
        self.vis_pos_proj = nn.Linear(pos_dim, self.d_cond)
        self.vis_txt_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.vis_self_block = _TransformerBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
        self.vis_click_ln = nn.LayerNorm(self.d_cond)
        self.vis_click_head = nn.Linear(self.d_cond, 1)

        self.txt_ln = nn.LayerNorm(self.vlm_dim)
        self.txt_proj = nn.Linear(self.vlm_dim, self.d_cond)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_cond)

        # 2. Token-level Typing Verification Branch (conditioning CrossAttn + DirectSimplexMatch, 100% fwAD-exact)
        if self.text_head == "char":
            # Conditioning-only expected char-slot extractor (2-layer token-level CrossAttn into h_txt)
            self.txt_to_text = nn.Linear(self.d_cond, self.d_text)
            self.exp_slot_emb = nn.Embedding(MAX_TEXT_LEN, self.d_text)
            self.exp_cross1 = _CrossAttnBlock(self.d_text, num_heads=4, ffn_mult=2)
            self.exp_self = _TransformerBlock(self.d_text, num_heads=4, ffn_mult=2)
            self.exp_cross2 = _CrossAttnBlock(self.d_text, num_heads=4, ffn_mult=2)
            self.exp_out_ln = nn.LayerNorm(self.d_text)
            # Direct simplex-space score head eliminating bilinear cold-start saddle point (strictly linear in candidate)
            self.exp_char_head = nn.Linear(self.d_text, CHAR_VOCAB_SIZE)
            # Zero-norm candidate char comparison fed to scoring trunk
            self.char_in = nn.Linear(CHAR_VOCAB_SIZE, self.d_text)
            self.char_slot_pos = nn.Embedding(MAX_TEXT_LEN, self.d_text)
            self.text_slot_fuse = nn.Linear(4 * self.d_text, self.d_text)
            self.text_out = nn.Linear(MAX_TEXT_LEN * self.d_text + MAX_TEXT_LEN, self.d_cond)
            extra_text_scalars = MAX_TEXT_LEN
        else:
            # Conditioning-only expected vocab extractor via token-level CrossAttn into h_txt
            self.vocab_exp_q = nn.Embedding(1, self.d_cond)
            self.vocab_exp_cross = _CrossAttnBlock(self.d_cond, num_heads=self.num_heads, ffn_mult=2)
            self.exp_out_ln = nn.LayerNorm(self.d_cond)
            # Direct simplex-space score head eliminating bilinear cold-start saddle point (strictly linear in candidate)
            self.exp_vocab_head = nn.Linear(self.d_cond, WORD_VOCAB_SIZE)
            self.vocab_fc1 = nn.Linear(WORD_VOCAB_SIZE, self.d_cond)
            self.vocab_fc2 = nn.Linear(4 * self.d_cond, self.d_cond)
            extra_text_scalars = 1

        # 3. Pure zero-norm GELU residual scoring trunk
        # Inputs: p_type(3) + xy(2) + c_ans + c_txt + v_local + v_nbhd + (v_local*c_ans) + (v_local*c_txt) + text_feat + (text_feat*c_txt) + text_scalars
        in_dim = 5 + 8 * self.d_cond + extra_text_scalars
        self.trunk_in = nn.Linear(in_dim, self.d_trunk)
        self.res1 = _ZeroNormResBlock(self.d_trunk)
        self.res2 = _ZeroNormResBlock(self.d_trunk)
        self.res3 = _ZeroNormResBlock(self.d_trunk)
        self.readout = nn.Linear(self.d_trunk, 1)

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
        candidate: torch.Tensor,
        h_ans: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = candidate.shape[0]
        device = candidate.device
        dtype = candidate.dtype

        p_type, xy_out, text_probs = split_action_tensor(candidate, text_head=self.text_head)
        p_click = p_type[:, 0:1]
        p_text = p_type[:, 1:2]

        h_ans_f = h_ans.to(device=device, dtype=dtype)
        h_vis_f = h_vis_grid.to(device=device, dtype=dtype)
        h_txt_f = h_txt.to(device=device, dtype=dtype)
        n_vis = h_vis_f.shape[1]
        l_txt = h_txt_f.shape[1]

        if txt_mask is None:
            txt_mask_b = torch.ones((bsz, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = txt_mask.to(device=device, dtype=torch.bool)

        # --- Conditioning encodings ---
        c_ans = F.gelu(self.ans_proj(self.ans_ln(h_ans_f)))  # [B, d_cond]

        txt_pos_idx = torch.arange(l_txt, device=device, dtype=torch.long).clamp(max=self.max_txt_len - 1)
        txt_feat = self.txt_proj(self.txt_ln(h_txt_f)) + self.txt_pos_emb(txt_pos_idx).unsqueeze(0)  # [B, L_txt, d_cond]
        mask_f = txt_mask_b.to(dtype=dtype).unsqueeze(-1)
        c_txt = (txt_feat * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)  # [B, d_cond]

        coords, pos_enc = self._get_grid_buffers(n_vis, device, dtype)
        vis_feat = self.vis_proj(self.vis_ln(h_vis_f)) + self.vis_pos_proj(pos_enc).unsqueeze(0)
        vis_feat = self.vis_txt_cross(vis_feat, txt_feat, memory_mask=txt_mask_b)
        vis_feat = self.vis_self_block(vis_feat)  # [B, N_vis, d_cond]

        # --- Multi-Scale fwAD-Safe Gaussian Spatial Cursor Readout ---
        # d2: [B, N_vis] squared distance from predicted click xy_out in [-1, 1]^2 to each grid center
        diff = coords.unsqueeze(0) - xy_out.unsqueeze(1)  # [B, N_vis, 2]
        d2 = (diff * diff).sum(dim=-1)  # [B, N_vis]
        inv_2s1 = 1.0 / (2.0 * self.sigma_local * self.sigma_local)
        inv_2s2 = 1.0 / (2.0 * self.sigma_nbhd * self.sigma_nbhd)
        w_local = F.softmax(-d2 * inv_2s1, dim=-1)  # [B, N_vis]
        w_nbhd = F.softmax(-d2 * inv_2s2, dim=-1)  # [B, N_vis]

        v_local = torch.bmm(w_local.unsqueeze(1), vis_feat).squeeze(1) * p_click  # [B, d_cond]
        v_nbhd = torch.bmm(w_nbhd.unsqueeze(1), vis_feat).squeeze(1) * p_click  # [B, d_cond]
        # Direct spatial cursor match score (centered across 144 grid patches; fwAD-exact via w_local)
        vis_click_scores = self.vis_click_head(self.vis_click_ln(vis_feat)).squeeze(-1)  # [B, N_vis]
        vis_click_scores = vis_click_scores - vis_click_scores.mean(dim=-1, keepdim=True)
        direct_click_logit = (w_local * vis_click_scores).sum(dim=-1, keepdim=True) * p_click  # [B, 1]

        # --- Token-Level Typing Verification Branch (with DirectSimplexMatch) ---
        if self.text_head == "char":
            slot_ids = torch.arange(MAX_TEXT_LEN, device=device, dtype=torch.long)
            txt_kv = self.txt_to_text(txt_feat)  # [B, L_txt, d_text]
            exp_slots = self.exp_slot_emb(slot_ids).unsqueeze(0).expand(bsz, -1, -1)
            exp_slots = self.exp_cross1(exp_slots, txt_kv, memory_mask=txt_mask_b)
            exp_slots = self.exp_self(exp_slots)
            exp_slots = self.exp_cross2(exp_slots, txt_kv, memory_mask=txt_mask_b)  # [B, 8, d_text]

            # Centered per-slot simplex-space score head (strictly linear in text_probs -> zero bilinear saddle)
            pred_char_scores = self.exp_char_head(self.exp_out_ln(exp_slots))  # [B, 8, 37]
            pred_char_scores = pred_char_scores - pred_char_scores.mean(dim=-1, keepdim=True)
            slot_simplex_match = (text_probs * pred_char_scores).sum(dim=-1) * p_text  # [B, 8]
            direct_text_logit = slot_simplex_match.sum(dim=-1, keepdim=True) / math.sqrt(float(MAX_TEXT_LEN))  # [B, 1]

            c_slots = self.char_in(text_probs) + self.char_slot_pos(slot_ids).unsqueeze(0)  # [B, 8, d_text]
            slot_match = c_slots * exp_slots
            slot_diff = c_slots - exp_slots
            slot_rep = F.gelu(
                self.text_slot_fuse(torch.cat((c_slots, exp_slots, slot_match, slot_diff), dim=-1))
            )  # [B, 8, d_text]
            text_feat = (
                self.text_out(
                    torch.cat((slot_rep.reshape(bsz, MAX_TEXT_LEN * self.d_text), slot_simplex_match), dim=-1)
                )
                * p_text
            )  # [B, d_cond]
            text_scalars = slot_simplex_match  # [B, 8]
        else:
            q0 = self.vocab_exp_q.weight.unsqueeze(0).expand(bsz, -1, -1)  # [B, 1, d_cond]
            exp_v = self.vocab_exp_cross(q0, txt_feat, memory_mask=txt_mask_b).squeeze(1)  # [B, d_cond]
            # Centered simplex-space score head (strictly linear in text_probs -> zero bilinear saddle)
            pred_vocab_scores = self.exp_vocab_head(self.exp_out_ln(exp_v))  # [B, 65]
            pred_vocab_scores = pred_vocab_scores - pred_vocab_scores.mean(dim=-1, keepdim=True)
            direct_text_logit = (text_probs * pred_vocab_scores).sum(dim=-1, keepdim=True) * p_text  # [B, 1]

            cand_v = self.vocab_fc1(text_probs)  # [B, d_cond]
            v_match = cand_v * exp_v
            v_diff = cand_v - exp_v
            text_scalars = direct_text_logit  # [B, 1]
            text_feat = (
                self.vocab_fc2(F.gelu(torch.cat((cand_v, exp_v, v_match, v_diff), dim=-1))) * p_text
            )  # [B, d_cond]

        # --- Pure Zero-Norm GELU Scoring Trunk ---
        trunk_in = torch.cat(
            (
                p_type,
                xy_out,
                c_ans,
                c_txt,
                v_local,
                v_nbhd,
                v_local * c_ans,
                v_local * c_txt,
                text_feat,
                text_feat * c_txt,
                text_scalars,
            ),
            dim=-1,
        )
        h = F.gelu(self.trunk_in(trunk_in))
        h = self.res1(h)
        h = self.res2(h)
        h = self.res3(h)
        return self.readout(h) + direct_text_logit + direct_click_logit
