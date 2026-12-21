"""Pure Zero-Norm Moonshot ParticleGAN Generator & Critic for unjev/md (FullRes-610/609, 6-Action with WAIT).

Straight-line CIFAR-aligned Pure NoNorm architecture (ZERO dead ablation branches):
- STRICTLY ZERO normalization layers anywhere in G or D (no LayerNorm, RMSNorm, BatchNorm, QK-Norm, AdaLN).
- Frozen VLM Input Hygiene (G & D): smooth `vlm_input_softcap` (`c * tanh(x / c)`) pre-projection on raw
  `h_vis_grid`, masked `h_txt`, and `h_ans` (slashing massive-activation outlier channels while preserving exact
  `0.00e+00` pad invariance), plus `attn_prob_softcap` on `attn_in[:, :, C:]` while preserving raw `F.softmax`
  for G's fixed VLM spatial centroids and peak confidences.
- Generator (`UnjevSmHndlNoNormFullRes610Generator`):
  4L unmasked 1D-RoPE NoNorm GELU-MoE backbone (`moe_nonorm_vanilla_rope_fullres606_g.hndl`, `d_head=64`,
  pre-RoPE `_QKSoftcapHook` on `q_proj/k_proj`) -> 2L Dense Zero-Norm Cross-Attention Readout (`[q_xy, q_act]`,
  `0` RoPE, `qk_softcap`, FlashAttention SDPA) -> 100% pure unbounded `nn.Linear` ByteGAN output heads
  (ZERO softmax/tanh/`_softcap`/gating on ANY output head!).
- Critic (`UnjevSmHndlNoNormFullRes609Critic`):
  3L Pure Dense 1D-RoPE Zero-Norm scene-cached backbone (`dense_nonorm_vanilla_rope_fullres606_d.hndl`, `0` MoE,
  `0` norms, `0` `qk_softcap`, exact periodic dedup & primal conditioning cache) -> balanced linear action
  embeddings + 3-scale `fwAD`-exact Gaussian spatial cursor readout + span pooling -> straight linear
  `trunk_in` -> 3 zero-norm GELU ResBlocks -> scalar `readout`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from hypergan.hndl_networks import build_network

from unjev.hndl_models.critic import (
    _SCENE_COND_CACHE,
    _SceneConditioningEntry,
    _find_exact_repeat_period,
    _has_dual_grad_or_inference,
    _repeat_batch,
)
from unjev.hndl_models.generator import HNDL_DIR
from unjev.hndl_models.history import ActionHistoryEncoder
from unjev.models.critic import _ZeroNormResBlock
from unjev.sm_models.action_codec import (
    SM_MAX_ACTION_TYPES,
    SM_NUM_KEYS,
    SM_SPAN_LEN,
    sm_action_dim,
    split_sm_action_tensor,
)
from unjev.sm_models.generator import build_2d_rect_grid_features

_MOONSHOT_GEN_HNDL = "moe_nonorm_vanilla_rope_fullres606_g.hndl"
_MOONSHOT_CRITIC_HNDL = "dense_nonorm_vanilla_rope_fullres606_d.hndl"


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """Smooth elementwise zero-norm tanh softcap (`c * tanh(x / c)`)."""
    if cap <= 0.0:
        return x
    return cap * torch.tanh(x / cap)


def compute_attn_features_nonorm(
    attn_grid: torch.Tensor,
    global_rms: float = 2.65,
    attn_prob_softcap: float = 3.0,
) -> torch.Tensor:
    """Fixed-scale `Q@K` logits + softcapped softmax spikes preserving raw peak-vs-flat amplitude."""
    inv_rms = 1.0 / float(global_rms)
    attn_raw = (attn_grid - attn_grid.mean(dim=1, keepdim=True)) * inv_rms
    attn_p = F.softmax(attn_grid, dim=1) * 20.0
    if attn_prob_softcap > 0.0:
        attn_p = _softcap(attn_p, attn_prob_softcap)
    return torch.cat((attn_raw, attn_p), dim=-1)


class _QKSoftcapHook:
    """Picklable, EMA/`deepcopy`-safe forward hook applying smooth `c * tanh(out / c)` to HNDL `q_proj`/`k_proj`.

    Attaching on HNDL's original `nn.Linear` layers preserves HNDL build-time `_verify_state()` and `state_dict()`
    keys identically while forcing `_packing._plain_linear()` to return `False` so HNDL QKV packing never bypasses
    the pre-RoPE Q/K softcap.
    """

    def __init__(self, softcap: float) -> None:
        if float(softcap) <= 0.0:
            raise ValueError(f"softcap must be > 0, got {softcap}")
        self.softcap = float(softcap)

    def __call__(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        return _softcap(output, self.softcap)

    def __repr__(self) -> str:
        return f"_QKSoftcapHook(softcap={self.softcap})"


def _wrap_attention_qk_softcap(backbone: nn.Module, qk_softcap: float) -> int:
    """Attach `_QKSoftcapHook` to `q_proj` and `k_proj` on every HNDL attention module in `backbone` (pre-RoPE)."""
    wrapped = 0
    hook = _QKSoftcapHook(qk_softcap)
    for mod in backbone.modules():
        q_proj = getattr(mod, "q_proj", None)
        k_proj = getattr(mod, "k_proj", None)
        if isinstance(q_proj, nn.Linear) and isinstance(k_proj, nn.Linear):
            q_proj.register_forward_hook(hook)
            k_proj.register_forward_hook(hook)
            wrapped += 1
    if wrapped == 0:
        raise RuntimeError("qk_softcap > 0 requested, but no attention q_proj/k_proj layers were found in backbone")
    return wrapped


class _ZeroNormCrossAttnBlock(nn.Module):
    """Pure zero-norm Cross-Attention + GELU FFN residual block (0 norms, 0 MoE, 0 RoPE, SDPA fast path)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        *,
        qk_softcap: float = 3.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        if float(qk_softcap) < 0.0:
            raise ValueError(f"qk_softcap must be >= 0, got {qk_softcap}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.ffn_dim = int(ffn_dim)
        self.qk_softcap = float(qk_softcap)

        self.q_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.o_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.ffn_up = nn.Linear(self.dim, self.ffn_dim, bias=True)
        self.ffn_down = nn.Linear(self.ffn_dim, self.dim, bias=True)

    def forward(self, q_in: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        bsz, n_q, _ = q_in.shape
        n_kv = kv.shape[1]
        q_lin = self.q_proj(q_in)
        k_lin = self.k_proj(kv)
        if self.qk_softcap > 0.0:
            q_lin = _softcap(q_lin, self.qk_softcap)
            k_lin = _softcap(k_lin, self.qk_softcap)
        q = q_lin.view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = k_lin.view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, n_kv, self.num_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        attn_merged = attn_out.transpose(1, 2).reshape(bsz, n_q, self.dim)
        h = q_in + self.o_proj(attn_merged)
        return h + self.ffn_down(F.gelu(self.ffn_up(h)))


class UnjevSmHndlNoNormFullRes610Generator(nn.Module):
    """Moonshot Pure Zero-Norm FullRes-610 Generator (1D-RoPE MoE + 2L XAttn Readout + Unbounded ByteGAN Heads)."""

    def __init__(
        self,
        z_dim: int = 128,
        num_action_types: int = SM_MAX_ACTION_TYPES,
        attn_channels: int = 128,
        vis_dim: int = 4096,
        txt_dim: int = 4096,
        ans_dim: int = 4096,
        d_model: int = 256,
        num_heads: int = 4,
        shared_ffn: int = 384,
        routed_ffn: int = 384,
        num_experts: int = 6,
        moe_top_k: int = 2,
        readout_layers: int = 2,
        readout_ffn_dim: int | None = None,
        attn_grid_h: int = 18,
        attn_grid_w: int = 30,
        vis_grid_h: int = 9,
        vis_grid_w: int = 15,
        max_txt_len: int = SM_SPAN_LEN,
        num_pos_freqs: int = 8,
        history_len: int = 4,
        attn_global_rms: float = 2.65,
        emb_init_std: float = 0.2,
        vlm_input_softcap: float = 3.0,
        attn_prob_softcap: float = 3.0,
        qk_softcap: float = 3.0,
        cloud_chunk_k: int = 4,
        stream_context_dim: int = 0,
    ) -> None:
        super().__init__()
        if d_model % 16 != 0 or routed_ffn % 16 != 0 or shared_ffn % 16 != 0:
            raise ValueError(
                f"d_model ({d_model}), shared_ffn ({shared_ffn}), routed_ffn ({routed_ffn}) must be multiples of 16"
            )
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        resolved_readout_layers = int(readout_layers)
        if resolved_readout_layers < 1:
            raise ValueError(f"readout_layers must be >= 1, got {readout_layers}")
        resolved_readout_ffn = (3 * int(d_model)) if readout_ffn_dim is None else int(readout_ffn_dim)
        if resolved_readout_ffn <= 0 or resolved_readout_ffn % 16 != 0:
            raise ValueError(f"readout_ffn_dim ({resolved_readout_ffn}) must be a positive multiple of 16")
        if float(vlm_input_softcap) < 0.0 or float(attn_prob_softcap) < 0.0 or float(qk_softcap) < 0.0:
            raise ValueError(
                f"vlm_input_softcap ({vlm_input_softcap}), attn_prob_softcap ({attn_prob_softcap}), "
                f"and qk_softcap ({qk_softcap}) must be >= 0"
            )
        if int(stream_context_dim) < 0:
            raise ValueError(f"stream_context_dim must be >= 0, got {stream_context_dim}")

        self.z_dim = int(z_dim)
        self.num_action_types = int(num_action_types)
        self.action_dim = sm_action_dim(self.num_action_types)
        self.attn_channels = int(attn_channels)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.ans_dim = int(ans_dim)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.shared_ffn = int(shared_ffn)
        self.routed_ffn = int(routed_ffn)
        self.num_experts = int(num_experts)
        self.moe_top_k = int(moe_top_k)
        self.readout_layers = resolved_readout_layers
        self.readout_ffn_dim = resolved_readout_ffn
        self.attn_grid_h = int(attn_grid_h)
        self.attn_grid_w = int(attn_grid_w)
        self.vis_grid_h = int(vis_grid_h)
        self.vis_grid_w = int(vis_grid_w)
        self.max_txt_len = int(max_txt_len)
        self.num_pos_freqs = int(num_pos_freqs)
        self.history_len = max(0, int(history_len))
        self.attn_global_rms = float(attn_global_rms)
        self.emb_init_std = float(emb_init_std)
        self.vlm_input_softcap = float(vlm_input_softcap)
        self.attn_prob_softcap = float(attn_prob_softcap)
        self.qk_softcap = float(qk_softcap)
        self.cloud_chunk_k = max(1, int(cloud_chunk_k))
        self.stream_context_dim = int(stream_context_dim)
        self.has_stream_context = self.stream_context_dim > 0
        # Exposed for ArenaAgent & eval_sm_holdout auto-configuration (unbounded ByteGAN outputs -> no unscale)
        self.gate_unused = False
        self.output_mode = "linear"
        self.use_xattn_readout = True
        self.use_rope = True

        self.n_attn_tokens = self.attn_grid_h * self.attn_grid_w  # 540
        self.seq_len = (
            2
            + (1 if self.has_stream_context else 0)
            + self.history_len
            + self.n_attn_tokens
            + self.max_txt_len
        )  # 610 (or 611 with stream_context, 606 if H=0)

        pos_dim = 2 + 4 * self.num_pos_freqs
        attn_coords, attn_pos = build_2d_rect_grid_features(
            self.attn_grid_h, self.attn_grid_w, num_freqs=self.num_pos_freqs
        )
        self.register_buffer("attn_coords", attn_coords, persistent=False)
        self.register_buffer("attn_pos_enc", attn_pos, persistent=False)

        # 1. Pure Zero-Norm Input Tokenizers
        attn_feat_dim = 2 * self.attn_channels
        self.ans_proj = nn.Linear(self.ans_dim, self.d_model)
        self.txt_proj = nn.Linear(self.txt_dim, self.d_model)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_model)
        self.vis_proj = nn.Linear(self.vis_dim, self.d_model)
        self.attn_full_proj = nn.Linear(attn_feat_dim, self.d_model)
        self.spatial_pos_proj = nn.Linear(pos_dim, self.d_model)
        self.tok_type_emb = nn.Embedding(4, self.d_model)
        self.z_proj = nn.Linear(self.z_dim, self.d_model)

        nn.init.normal_(self.txt_pos_emb.weight, mean=0.0, std=self.emb_init_std)
        nn.init.normal_(self.tok_type_emb.weight, mean=0.0, std=self.emb_init_std)

        self.txt_pad_emb = nn.Parameter(torch.empty(1, 1, self.d_model))
        nn.init.normal_(self.txt_pad_emb, mean=0.0, std=self.emb_init_std)
        if self.history_len > 0:
            self.history_encoder: ActionHistoryEncoder | None = ActionHistoryEncoder(
                d_model=self.d_model,
                history_len=self.history_len,
                num_pos_freqs=self.num_pos_freqs,
                use_norm=False,
                emb_init_std=self.emb_init_std,
                num_action_types=self.num_action_types,
            )
            self.hist_pad_emb: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_model))
            nn.init.normal_(self.hist_pad_emb, mean=0.0, std=self.emb_init_std)
        else:
            self.history_encoder = None
            self.hist_pad_emb = None

        if self.has_stream_context:
            self.stream_ctx_proj: nn.Linear | None = nn.Linear(self.stream_context_dim, self.d_model)
            self.stream_ctx_type_emb: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_model))
            nn.init.normal_(self.stream_ctx_type_emb, mean=0.0, std=self.emb_init_std)
        else:
            self.stream_ctx_proj = None
            self.stream_ctx_type_emb = None

        # 2. Pure Zero-Norm 1D-RoPE `.hndl` Shared-GELU + Sigmoid-MoE Backbone
        self.hndl_file = HNDL_DIR / _MOONSHOT_GEN_HNDL
        self.backbone = build_network(
            self.hndl_file.read_text(encoding="utf-8"),
            input_shape={"tokens": ["B", self.seq_len, self.d_model]},
            output_shape=["B", self.seq_len, self.d_model],
            parameters={
                "d_model": self.d_model,
                "heads": self.num_heads,
                "shared_ffn": self.shared_ffn,
                "routed_ffn": self.routed_ffn,
                "experts": self.num_experts,
                "top_k": self.moe_top_k,
            },
            input_dtype={"tokens": "float32"},
        )
        if self.qk_softcap > 0.0:
            _wrap_attention_qk_softcap(self.backbone, self.qk_softcap)

        # 3. 2L Dense Zero-Norm Cross-Attention Readout + 100% Pure Unbounded ByteGAN Linear Output Heads
        self.kv_coord_proj = nn.Linear(pos_dim, self.d_model)
        self.kv_attn_proj = nn.Linear(attn_feat_dim, self.d_model)
        self.q_xy_proj = nn.Linear(2 * self.d_model, self.d_model)
        self.vlm_xy_proj = nn.Linear(3 * self.attn_channels, self.d_model)
        self.q_act_proj = nn.Linear(4 * self.d_model, self.d_model)
        self.readout_blocks = nn.ModuleList(
            [
                _ZeroNormCrossAttnBlock(
                    self.d_model,
                    self.num_heads,
                    self.readout_ffn_dim,
                    qk_softcap=self.qk_softcap,
                )
                for _ in range(self.readout_layers)
            ]
        )

        act_in = 5 * self.d_model  # cat([dec_cat (4*d_model), q_act_out (d_model)])
        self.action_type_head = nn.Linear(act_in, self.num_action_types)
        self.xy_linear_head = nn.Linear(self.d_model, 2)
        self.scroll_head = nn.Linear(act_in, 1)
        self.key_head = nn.Linear(act_in, SM_NUM_KEYS)
        self.span_start_linear = nn.Linear(self.d_model, 1)
        self.span_end_linear = nn.Linear(self.d_model, 1)

    def _prepare_scene_tokens(
        self,
        attn_grid: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None,
        h_ans: torch.Tensor | None,
        prev_actions: torch.Tensor | None,
        prev_mask: torch.Tensor | None,
        stream_context: torch.Tensor | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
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

        # Compute raw VLM attention probabilities once; centroids & peaks strictly use raw softmax (never softcapped!)
        inv_rms = 1.0 / float(self.attn_global_rms)
        attn_raw = (attn_f - attn_f.mean(dim=1, keepdim=True)) * inv_rms
        raw_attn_p = F.softmax(attn_f, dim=1)
        attn_p_scaled = raw_attn_p * 20.0
        if self.attn_prob_softcap > 0.0:
            attn_p_scaled = _softcap(attn_p_scaled, self.attn_prob_softcap)
        attn_in = torch.cat((attn_raw, attn_p_scaled), dim=-1)

        coords = self.attn_coords.to(device=device, dtype=dtype)
        vlm_centroids = torch.einsum("bnc,nd->bcd", raw_attn_p, coords).reshape(bsz, 2 * self.attn_channels)
        vlm_peaks = raw_attn_p.max(dim=1).values
        vlm_xy_feat = torch.cat((vlm_centroids, vlm_peaks), dim=-1)

        if h_ans is None:
            ans_tok = torch.zeros((bsz, self.d_model), device=device, dtype=dtype)
        else:
            ans_f = h_ans.to(device=device, dtype=dtype)
            if self.vlm_input_softcap > 0.0:
                ans_f = _softcap(ans_f, self.vlm_input_softcap)
            ans_tok = self.ans_proj(ans_f)
        ans_seq_tok = ans_tok + self.tok_type_emb.weight[1].view(1, -1)

        txt_masked = txt_f * mask_f.unsqueeze(-1)
        if self.vlm_input_softcap > 0.0:
            vis_f = _softcap(vis_f, self.vlm_input_softcap)
            txt_masked = _softcap(txt_masked, self.vlm_input_softcap)

        pos_idx = torch.arange(l_txt, device=device, dtype=torch.long)
        txt_pos_type = self.txt_pos_emb(pos_idx).unsqueeze(0) + self.tok_type_emb.weight[3].view(1, 1, -1)
        txt_valid_tok = self.txt_proj(txt_masked) + txt_pos_type
        txt_pad = self.txt_pad_emb.to(device=device, dtype=dtype) + txt_pos_type
        txt_tok = torch.where(txt_mask_b.unsqueeze(-1), txt_valid_tok, txt_pad)
        txt_tok_for_hist = txt_valid_tok * mask_f.unsqueeze(-1)

        vis_proj = self.vis_proj(vis_f)
        vis_2d = vis_proj.view(bsz, self.vis_grid_h, self.vis_grid_w, self.d_model).permute(0, 3, 1, 2).contiguous()
        vis_up = (
            F.interpolate(vis_2d, size=(self.attn_grid_h, self.attn_grid_w), mode="bilinear", align_corners=False)
            .permute(0, 2, 3, 1)
            .reshape(bsz, self.n_attn_tokens, self.d_model)
        )
        sp_pos = self.spatial_pos_proj(self.attn_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
        sp_tok = vis_up + self.attn_full_proj(attn_in) + sp_pos + self.tok_type_emb.weight[2].view(1, 1, -1)

        if self.history_encoder is not None:
            assert self.hist_pad_emb is not None
            hist_tok, prev_mask_b = self.history_encoder(
                prev_actions, prev_mask, txt_tok_for_hist, device=device, dtype=dtype
            )
            rec_idx = torch.arange(self.history_len, device=device, dtype=torch.long)
            hist_pad = (
                self.hist_pad_emb.to(device=device, dtype=dtype)
                + self.history_encoder.recency_emb(rec_idx).unsqueeze(0)
                + self.history_encoder.hist_type_emb.to(device=device, dtype=dtype)
            )
            hist_tok = torch.where(prev_mask_b.unsqueeze(-1), hist_tok, hist_pad)
        else:
            hist_tok = None

        if not self.has_stream_context:
            if stream_context is not None:
                raise ValueError("stream_context was provided to generator with stream_context_dim=0")
            stream_tok: torch.Tensor | None = None
        else:
            assert self.stream_ctx_proj is not None and self.stream_ctx_type_emb is not None
            if stream_context is None:
                sc_f = torch.zeros((bsz, self.stream_context_dim), device=device, dtype=dtype)
            else:
                if (
                    stream_context.ndim != 2
                    or int(stream_context.shape[0]) != bsz
                    or int(stream_context.shape[1]) != self.stream_context_dim
                ):
                    raise ValueError(
                        f"Expected stream_context shape {(bsz, self.stream_context_dim)}, "
                        f"got {tuple(stream_context.shape)}"
                    )
                sc_f = stream_context.to(device=device, dtype=dtype)
            stream_tok = self.stream_ctx_proj(sc_f).unsqueeze(1) + self.stream_ctx_type_emb.to(
                device=device, dtype=dtype
            )

        return attn_in, vlm_xy_feat, ans_seq_tok, sp_tok, txt_tok, hist_tok, stream_tok

    def _decode_chunk(
        self,
        z_chunk: torch.Tensor,
        attn_in: torch.Tensor,
        vlm_xy_feat: torch.Tensor,
        ans_seq_tok: torch.Tensor,
        sp_tok: torch.Tensor,
        txt_tok: torch.Tensor,
        hist_tok: torch.Tensor | None,
        stream_tok: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = z_chunk.device
        dtype = z_chunk.dtype

        z_seq_tok = self.z_proj(z_chunk) + self.tok_type_emb.weight[0].view(1, -1)
        seq_parts: list[torch.Tensor] = [z_seq_tok.unsqueeze(1), ans_seq_tok.unsqueeze(1)]
        sp_off = 2
        if stream_tok is not None:
            seq_parts.append(stream_tok)
            sp_off += 1
        if hist_tok is not None:
            seq_parts.append(hist_tok)
            sp_off += self.history_len
        seq_parts.extend((sp_tok, txt_tok))
        tokens = torch.cat(seq_parts, dim=1)

        h_out = self.backbone(tokens=tokens)
        h_z = h_out[:, 0, :]
        h_ans_out = h_out[:, 1, :]
        h_ctx_hist_out = h_out[:, 2:sp_off, :]
        sp_540 = h_out[:, sp_off : sp_off + self.n_attn_tokens, :]
        h_txt_out = h_out[:, sp_off + self.n_attn_tokens :, :]

        dec_cat = torch.cat((h_z, h_ans_out, sp_540.mean(dim=1), h_txt_out.mean(dim=1)), dim=-1)

        kv_pos = self.kv_coord_proj(self.attn_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
        kv_sp = sp_540 + kv_pos + self.kv_attn_proj(attn_in)
        kv_seq = torch.cat((h_ans_out.unsqueeze(1), h_ctx_hist_out, kv_sp, h_txt_out), dim=1)

        q_xy = self.q_xy_proj(torch.cat((h_z, h_ans_out), dim=-1)) + self.vlm_xy_proj(vlm_xy_feat)
        q_act = self.q_act_proj(dec_cat)
        q_dec = torch.stack((q_xy, q_act), dim=1)  # [B, 2, d_model]
        for blk in self.readout_blocks:
            q_dec = blk(q_dec, kv_seq)
        q_xy_out = q_dec[:, 0, :]
        q_act_out = q_dec[:, 1, :]

        # 100% pure unbounded nn.Linear ByteGAN outputs (ZERO softmax/tanh/_softcap/gating!)
        act_feat = torch.cat((dec_cat, q_act_out), dim=-1)
        p_type = self.action_type_head(act_feat)
        xy_out = self.xy_linear_head(q_xy_out)
        scroll_out = self.scroll_head(act_feat)
        key_out = self.key_head(act_feat)
        span_start = self.span_start_linear(h_txt_out).squeeze(-1)
        span_end = self.span_end_linear(h_txt_out).squeeze(-1)
        return torch.cat((p_type, xy_out, scroll_out, key_out, span_start, span_end), dim=-1)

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
        stream_context: torch.Tensor | None = None,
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

        attn_in, vlm_xy_feat, ans_seq_tok, sp_tok, txt_tok, hist_tok, stream_tok = self._prepare_scene_tokens(
            attn_grid,
            h_vis_grid,
            h_txt,
            txt_mask,
            h_ans,
            prev_actions,
            prev_mask,
            stream_context,
            device=device,
            dtype=dtype,
        )

        if k_particles == 1:
            out_1 = self._decode_chunk(
                z_3d[:, 0, :], attn_in, vlm_xy_feat, ans_seq_tok, sp_tok, txt_tok, hist_tok, stream_tok
            )
            return out_1.unsqueeze(1) if z.ndim == 3 else out_1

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
                rep(vlm_xy_feat),
                rep(ans_seq_tok),
                rep(sp_tok),
                rep(txt_tok),
                rep(hist_tok) if hist_tok is not None else None,
                rep(stream_tok) if stream_tok is not None else None,
            )
            outputs.append(out_c.view(bsz, ck, self.action_dim))
        return torch.cat(outputs, dim=1)


class UnjevSmHndlNoNormFullRes609Critic(nn.Module):
    """Moonshot Pure Dense Zero-Norm FullRes-609 Critic (3L 1D-RoPE Dense + Balanced Linear Trunk + fwAD-exact)."""

    def __init__(
        self,
        num_action_types: int = SM_MAX_ACTION_TYPES,
        attn_channels: int = 128,
        vis_dim: int = 4096,
        txt_dim: int = 4096,
        ans_dim: int = 4096,
        d_cond: int = 256,
        d_trunk: int = 384,
        num_heads: int = 4,
        ffn_dim: int | None = None,
        attn_grid_h: int = 18,
        attn_grid_w: int = 30,
        vis_grid_h: int = 9,
        vis_grid_w: int = 15,
        max_txt_len: int = SM_SPAN_LEN,
        sigma_fine: float = 0.045,
        sigma_mid: float = 0.11,
        sigma_nbhd: float = 0.26,
        num_pos_freqs: int = 8,
        history_len: int = 4,
        attn_global_rms: float = 2.65,
        emb_init_std: float = 0.2,
        vlm_input_softcap: float = 3.0,
        attn_prob_softcap: float = 3.0,
        cache_conditioning: bool = True,
        stream_context_dim: int = 0,
    ) -> None:
        super().__init__()
        resolved_ffn_dim = (3 * int(d_cond)) if ffn_dim is None else int(ffn_dim)
        if d_cond % 16 != 0 or resolved_ffn_dim <= 0 or resolved_ffn_dim % 16 != 0:
            raise ValueError(f"d_cond ({d_cond}) and ffn_dim ({resolved_ffn_dim}) must be positive multiples of 16")
        if d_cond % num_heads != 0:
            raise ValueError(f"d_cond ({d_cond}) must be divisible by num_heads ({num_heads})")
        if float(vlm_input_softcap) < 0.0 or float(attn_prob_softcap) < 0.0:
            raise ValueError(
                f"vlm_input_softcap ({vlm_input_softcap}) and attn_prob_softcap ({attn_prob_softcap}) must be >= 0"
            )
        if int(stream_context_dim) < 0:
            raise ValueError(f"stream_context_dim must be >= 0, got {stream_context_dim}")

        self.num_action_types = int(num_action_types)
        self.action_dim = sm_action_dim(self.num_action_types)
        self.attn_channels = int(attn_channels)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.ans_dim = int(ans_dim)
        self.d_cond = int(d_cond)
        self.d_trunk = int(d_trunk)
        self.num_heads = int(num_heads)
        self.ffn_dim = int(resolved_ffn_dim)
        self.attn_grid_h = int(attn_grid_h)
        self.attn_grid_w = int(attn_grid_w)
        self.vis_grid_h = int(vis_grid_h)
        self.vis_grid_w = int(vis_grid_w)
        self.max_txt_len = int(max_txt_len)
        self.sigma_fine = float(sigma_fine)
        self.sigma_mid = float(sigma_mid)
        self.sigma_nbhd = float(sigma_nbhd)
        self.num_pos_freqs = int(num_pos_freqs)
        self.history_len = max(0, int(history_len))
        self.attn_global_rms = float(attn_global_rms)
        self.emb_init_std = float(emb_init_std)
        self.vlm_input_softcap = float(vlm_input_softcap)
        self.attn_prob_softcap = float(attn_prob_softcap)
        self.cache_conditioning = bool(cache_conditioning)
        self.stream_context_dim = int(stream_context_dim)
        self.has_stream_context = self.stream_context_dim > 0
        self.use_moe = False
        self.use_rope = True
        self.qk_softcap = 0.0

        self.n_attn_tokens = self.attn_grid_h * self.attn_grid_w  # 540
        self.seq_len = (
            1
            + (1 if self.has_stream_context else 0)
            + self.history_len
            + self.n_attn_tokens
            + self.max_txt_len
        )  # 609 (or 610 with stream_context, 605 if H=0)

        pos_dim = 2 + 4 * self.num_pos_freqs
        attn_coords, attn_pos = build_2d_rect_grid_features(
            self.attn_grid_h, self.attn_grid_w, num_freqs=self.num_pos_freqs
        )
        self.register_buffer("attn_coords", attn_coords, persistent=False)
        self.register_buffer("attn_pos_enc", attn_pos, persistent=False)
        self.register_buffer("span_pos_norm", torch.linspace(0.0, 1.0, self.max_txt_len, dtype=torch.float32), persistent=False)

        # 1. Pure Zero-Norm Conditioning Tokenizers
        attn_feat_dim = 2 * self.attn_channels
        self.ans_proj = nn.Linear(self.ans_dim, self.d_cond)
        self.txt_proj = nn.Linear(self.txt_dim, self.d_cond)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_cond)
        self.vis_proj = nn.Linear(self.vis_dim, self.d_cond)
        self.attn_full_proj = nn.Linear(attn_feat_dim, self.d_cond)
        self.spatial_pos_proj = nn.Linear(pos_dim, self.d_cond)
        self.tok_type_emb = nn.Embedding(3, self.d_cond)

        nn.init.normal_(self.txt_pos_emb.weight, mean=0.0, std=self.emb_init_std)
        nn.init.normal_(self.tok_type_emb.weight, mean=0.0, std=self.emb_init_std)

        self.txt_pad_emb = nn.Parameter(torch.empty(1, 1, self.d_cond))
        nn.init.normal_(self.txt_pad_emb, mean=0.0, std=self.emb_init_std)
        if self.history_len > 0:
            self.history_encoder: ActionHistoryEncoder | None = ActionHistoryEncoder(
                d_model=self.d_cond,
                history_len=self.history_len,
                num_pos_freqs=self.num_pos_freqs,
                use_norm=False,
                emb_init_std=self.emb_init_std,
                num_action_types=self.num_action_types,
            )
            self.hist_pad_emb: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_cond))
            nn.init.normal_(self.hist_pad_emb, mean=0.0, std=self.emb_init_std)
        else:
            self.history_encoder = None
            self.hist_pad_emb = None

        if self.has_stream_context:
            self.stream_ctx_proj: nn.Linear | None = nn.Linear(self.stream_context_dim, self.d_cond)
            self.stream_ctx_type_emb: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_cond))
            nn.init.normal_(self.stream_ctx_type_emb, mean=0.0, std=self.emb_init_std)
        else:
            self.stream_ctx_proj = None
            self.stream_ctx_type_emb = None

        # 2. Pure Dense 1D-RoPE Zero-Norm `.hndl` Conditioning Encoder (0 MoE, 0 norms, 0 qk_softcap)
        self.hndl_file = HNDL_DIR / _MOONSHOT_CRITIC_HNDL
        self.backbone = build_network(
            self.hndl_file.read_text(encoding="utf-8"),
            input_shape={"tokens": ["B", self.seq_len, self.d_cond]},
            output_shape=["B", self.seq_len, self.d_cond],
            parameters={
                "d_cond": self.d_cond,
                "heads": self.num_heads,
                "ffn_dim": self.ffn_dim,
            },
            input_dtype={"tokens": "float32"},
        )

        # 3. Balanced Linear Action Embeddings + Pure Zero-Norm GELU Residual Scoring Trunk (100% fwAD-exact!)
        self.action_emb_dim = self.d_cond
        self.p_type_emb = nn.Linear(self.num_action_types, self.action_emb_dim)
        self.xy_emb = nn.Linear(2, self.action_emb_dim)
        self.scroll_emb = nn.Linear(1, self.action_emb_dim)
        self.key_emb = nn.Linear(SM_NUM_KEYS, self.action_emb_dim)
        for emb_layer, fan_in in (
            (self.p_type_emb, self.num_action_types),
            (self.xy_emb, 2),
            (self.scroll_emb, 1),
            (self.key_emb, SM_NUM_KEYS),
        ):
            nn.init.normal_(emb_layer.weight, mean=0.0, std=2.0 / math.sqrt(float(fan_in)))
            nn.init.zeros_(emb_layer.bias)

        # 4 action embs + 3 span pos scalars + 8 (or 9 with stream_context) cond/cursor vectors + attn_at_cursor (2*C)
        n_cond_vecs = 9 if self.has_stream_context else 8
        in_dim = 4 * self.action_emb_dim + 3 + n_cond_vecs * self.d_cond + attn_feat_dim
        self.trunk_in = nn.Linear(in_dim, self.d_trunk)
        self.res1 = _ZeroNormResBlock(self.d_trunk)
        self.res2 = _ZeroNormResBlock(self.d_trunk)
        self.res3 = _ZeroNormResBlock(self.d_trunk)
        self.readout = nn.Linear(self.d_trunk, 1)

    def clear_conditioning_cache(self) -> None:
        """Release any cached primal scene conditioning tensors for this critic."""
        _SCENE_COND_CACHE.clear(self)

    def _encode_conditioning(
        self,
        attn_c: torch.Tensor,
        vis_c: torch.Tensor,
        txt_c: torch.Tensor,
        mask_c: torch.Tensor | None,
        ans_c: torch.Tensor | None,
        pa_c: torch.Tensor | None,
        pm_c: torch.Tensor | None,
        stream_c: torch.Tensor | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, ...]]:
        bsz_c = attn_c.shape[0]
        attn_f = attn_c.to(device=device, dtype=dtype)
        vis_f = vis_c.to(device=device, dtype=dtype)
        txt_f = txt_c.to(device=device, dtype=dtype)
        l_txt = txt_f.shape[1]
        if l_txt != self.max_txt_len:
            raise ValueError(f"Expected txt length {self.max_txt_len}, got {l_txt}")

        if mask_c is None:
            txt_mask_b = torch.ones((bsz_c, l_txt), dtype=torch.bool, device=device)
        else:
            txt_mask_b = mask_c.to(device=device, dtype=torch.bool)
        mask_f = txt_mask_b.to(dtype=dtype)

        attn_in = compute_attn_features_nonorm(
            attn_f, global_rms=self.attn_global_rms, attn_prob_softcap=self.attn_prob_softcap
        )

        if ans_c is None:
            ans_tok = torch.zeros((bsz_c, self.d_cond), device=device, dtype=dtype)
        else:
            ans_f = ans_c.to(device=device, dtype=dtype)
            if self.vlm_input_softcap > 0.0:
                ans_f = _softcap(ans_f, self.vlm_input_softcap)
            ans_tok = self.ans_proj(ans_f)
        ans_seq_tok = ans_tok + self.tok_type_emb.weight[0].view(1, -1)

        txt_masked = txt_f * mask_f.unsqueeze(-1)
        if self.vlm_input_softcap > 0.0:
            vis_f = _softcap(vis_f, self.vlm_input_softcap)
            txt_masked = _softcap(txt_masked, self.vlm_input_softcap)

        pos_idx = torch.arange(l_txt, device=device, dtype=torch.long)
        txt_pos_type = self.txt_pos_emb(pos_idx).unsqueeze(0) + self.tok_type_emb.weight[2].view(1, 1, -1)
        txt_valid_tok = self.txt_proj(txt_masked) + txt_pos_type
        txt_pad = self.txt_pad_emb.to(device=device, dtype=dtype) + txt_pos_type
        txt_tok = torch.where(txt_mask_b.unsqueeze(-1), txt_valid_tok, txt_pad)
        txt_tok_for_hist = txt_valid_tok * mask_f.unsqueeze(-1)

        vis_proj = self.vis_proj(vis_f)
        vis_2d = (
            vis_proj.view(bsz_c, self.vis_grid_h, self.vis_grid_w, self.d_cond)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        vis_up = (
            F.interpolate(vis_2d, size=(self.attn_grid_h, self.attn_grid_w), mode="bilinear", align_corners=False)
            .permute(0, 2, 3, 1)
            .reshape(bsz_c, self.n_attn_tokens, self.d_cond)
        )
        sp_pos = self.spatial_pos_proj(self.attn_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
        sp_tok = vis_up + self.attn_full_proj(attn_in) + sp_pos + self.tok_type_emb.weight[1].view(1, 1, -1)

        seq_parts: list[torch.Tensor] = [ans_seq_tok.unsqueeze(1)]
        sp_off = 1
        if self.has_stream_context:
            assert self.stream_ctx_proj is not None and self.stream_ctx_type_emb is not None
            if stream_c is None:
                sc_f = torch.zeros((bsz_c, self.stream_context_dim), device=device, dtype=dtype)
            else:
                if (
                    stream_c.ndim != 2
                    or int(stream_c.shape[0]) != bsz_c
                    or int(stream_c.shape[1]) != self.stream_context_dim
                ):
                    raise ValueError(
                        f"Expected stream_context shape {(bsz_c, self.stream_context_dim)}, "
                        f"got {tuple(stream_c.shape)}"
                    )
                sc_f = stream_c.to(device=device, dtype=dtype)
            stream_tok = self.stream_ctx_proj(sc_f).unsqueeze(1) + self.stream_ctx_type_emb.to(
                device=device, dtype=dtype
            )
            seq_parts.append(stream_tok)
            sp_off += 1

        if self.history_encoder is not None:
            assert self.hist_pad_emb is not None
            hist_tok, prev_mask_b = self.history_encoder(
                pa_c, pm_c, txt_tok_for_hist, device=device, dtype=dtype
            )
            rec_idx = torch.arange(self.history_len, device=device, dtype=torch.long)
            hist_pad = (
                self.hist_pad_emb.to(device=device, dtype=dtype)
                + self.history_encoder.recency_emb(rec_idx).unsqueeze(0)
                + self.history_encoder.hist_type_emb.to(device=device, dtype=dtype)
            )
            hist_tok = torch.where(prev_mask_b.unsqueeze(-1), hist_tok, hist_pad)
            seq_parts.append(hist_tok)
            sp_off += self.history_len

        seq_parts.extend((sp_tok, txt_tok))
        tokens = torch.cat(seq_parts, dim=1)

        h_out = self.backbone(tokens=tokens)
        c_ans = h_out[:, 0, :]
        c_stream: torch.Tensor | None = h_out[:, 1, :] if self.has_stream_context else None
        spatial_feat = h_out[:, sp_off : sp_off + self.n_attn_tokens, :]
        span_txt = h_out[:, sp_off + self.n_attn_tokens :, :]
        c_vis = spatial_feat.mean(dim=1)
        c_txt = span_txt.mean(dim=1)
        return h_out, (c_ans, c_vis, c_txt, spatial_feat, attn_in, span_txt, c_stream)

    def forward(
        self,
        candidate: torch.Tensor,
        attn_grid: torch.Tensor,
        h_vis_grid: torch.Tensor,
        h_txt: torch.Tensor,
        txt_mask: torch.Tensor | None = None,
        h_ans: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        prev_mask: torch.Tensor | None = None,
        stream_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if candidate.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected candidate action dim {self.action_dim} (num_action_types={self.num_action_types}), "
                f"got {candidate.shape[-1]}"
            )
        if not self.has_stream_context and stream_context is not None:
            raise ValueError("stream_context was provided to critic with stream_context_dim=0")
        bsz = candidate.shape[0]
        device = candidate.device
        dtype = candidate.dtype

        p_type, xy_out, scroll_out, key_out, span_start, span_end = split_sm_action_tensor(candidate)
        p_click = p_type[:, 0:1]
        p_text = p_type[:, 1:2]

        sc_active = stream_context if self.has_stream_context else None
        # Exact periodic conditioning dedup (UnifiedV20 penalty m=2,4)
        rep_m = _find_exact_repeat_period(
            attn_grid, h_vis_grid, h_txt, txt_mask, h_ans, prev_actions, prev_mask, sc_active
        )
        bsz_c = bsz // rep_m

        if rep_m == 1:
            cond_inputs: tuple[torch.Tensor | None, ...] = (
                attn_grid,
                h_vis_grid,
                h_txt,
                txt_mask,
                h_ans,
                prev_actions if self.history_encoder is not None else None,
                prev_mask if self.history_encoder is not None else None,
                sc_active,
            )
        else:
            cond_inputs = (
                attn_grid[:bsz_c],
                h_vis_grid[:bsz_c],
                h_txt[:bsz_c],
                txt_mask[:bsz_c] if txt_mask is not None else None,
                h_ans[:bsz_c] if h_ans is not None else None,
                prev_actions[:bsz_c] if (self.history_encoder is not None and prev_actions is not None) else None,
                prev_mask[:bsz_c] if (self.history_encoder is not None and prev_mask is not None) else None,
                sc_active[:bsz_c] if sc_active is not None else None,
            )

        l_txt = int(cond_inputs[2].shape[1])
        if l_txt != self.max_txt_len:
            raise ValueError(f"Expected txt length {self.max_txt_len}, got {l_txt}")

        cache_entry: _SceneConditioningEntry | None = None
        use_cache = (
            self.cache_conditioning
            and not torch.is_inference_mode_enabled()
            and not torch.compiler.is_compiling()
            and not _has_dual_grad_or_inference(cond_inputs)
        )
        if use_cache:
            cache_key = _SCENE_COND_CACHE.build_key(self, device=device, dtype=dtype, bsz_c=bsz_c)
            cache_entry = _SCENE_COND_CACHE.get(self, cache_key, cond_inputs)
        if cache_entry is not None:
            cond_out = cache_entry.outputs
        else:
            h_out, cond_out = self._encode_conditioning(
                cond_inputs[0],
                cond_inputs[1],
                cond_inputs[2],
                cond_inputs[3],
                cond_inputs[4],
                cond_inputs[5],
                cond_inputs[6],
                cond_inputs[7],
                device=device,
                dtype=dtype,
            )
            if use_cache:
                cache_entry = _SCENE_COND_CACHE.put(self, cache_key, cond_inputs, cond_out, h_out)

        c_ans, c_vis, c_txt, spatial_feat, attn_in, span_txt, c_stream = cond_out
        assert (
            c_ans is not None
            and c_vis is not None
            and c_txt is not None
            and spatial_feat is not None
            and attn_in is not None
            and span_txt is not None
        )
        if rep_m > 1:
            c_ans = _repeat_batch(c_ans, rep_m)
            c_vis = _repeat_batch(c_vis, rep_m)
            c_txt = _repeat_batch(c_txt, rep_m)
            spatial_feat = _repeat_batch(spatial_feat, rep_m)
            attn_in = _repeat_batch(attn_in, rep_m)
            span_txt = _repeat_batch(span_txt, rep_m)
            if c_stream is not None:
                c_stream = _repeat_batch(c_stream, rep_m)

        # 3-Scale fwAD-Exact Fixed-Coordinate Gaussian Spatial Cursor Readout on 30x18
        coords = self.attn_coords.to(device=device, dtype=dtype)
        diff = coords.unsqueeze(0) - xy_out.unsqueeze(1)
        d2 = (diff * diff).sum(dim=-1)
        w_fine = F.softmax(-d2 / (2.0 * self.sigma_fine * self.sigma_fine), dim=-1)
        w_mid = F.softmax(-d2 / (2.0 * self.sigma_mid * self.sigma_mid), dim=-1)
        w_nbhd = F.softmax(-d2 / (2.0 * self.sigma_nbhd * self.sigma_nbhd), dim=-1)

        v_fine = torch.bmm(w_fine.unsqueeze(1), spatial_feat).squeeze(1) * p_click
        v_mid = torch.bmm(w_mid.unsqueeze(1), spatial_feat).squeeze(1) * p_click
        v_nbhd = torch.bmm(w_nbhd.unsqueeze(1), spatial_feat).squeeze(1) * p_click
        attn_at_cursor = torch.bmm(w_fine.unsqueeze(1), attn_in).squeeze(1) * p_click

        s_tok = torch.bmm(span_start.unsqueeze(1), span_txt).squeeze(1) * p_text
        e_tok = torch.bmm(span_end.unsqueeze(1), span_txt).squeeze(1) * p_text
        pos_w = self.span_pos_norm[:l_txt].to(device=device, dtype=dtype).unsqueeze(0)
        exp_s_pos = (span_start * pos_w).sum(dim=-1, keepdim=True) * p_text
        exp_e_pos = (span_end * pos_w).sum(dim=-1, keepdim=True) * p_text
        span_len_feat = exp_e_pos - exp_s_pos

        trunk_parts: list[torch.Tensor] = [
            self.p_type_emb(p_type),
            self.xy_emb(xy_out),
            self.scroll_emb(scroll_out),
            self.key_emb(key_out),
            exp_s_pos,
            exp_e_pos,
            span_len_feat,
            c_ans,
            c_vis,
            c_txt,
        ]
        if c_stream is not None:
            trunk_parts.append(c_stream)
        trunk_parts.extend(
            (
                v_fine,
                v_mid,
                v_nbhd,
                s_tok,
                e_tok,
                attn_at_cursor,
            )
        )
        trunk_in = torch.cat(trunk_parts, dim=-1)
        h = self.trunk_in(trunk_in)
        h = self.res1(h)
        h = self.res2(h)
        h = self.res3(h)
        total = self.readout(h)
        if cache_entry is not None:
            _SCENE_COND_CACHE.attach_output_cleanup(self, cache_entry, total)
        return total


UnjevSmHndlNoNormGenerator = UnjevSmHndlNoNormFullRes610Generator
UnjevSmHndlNoNormCritic = UnjevSmHndlNoNormFullRes609Critic

__all__ = [
    "compute_attn_features_nonorm",
    "UnjevSmHndlNoNormGenerator",
    "UnjevSmHndlNoNormCritic",
    "UnjevSmHndlNoNormFullRes610Generator",
    "UnjevSmHndlNoNormFullRes609Critic",
]
