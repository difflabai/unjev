"""fwAD-exact HNDL MoE Transformer Critics for unjev/sm (960x576, 30x18 Q_ans@K_vis^T + h_vis + h_ans + h_txt).

100% pure scalar ParticleGAN `unified_v20` critics (zero supervised loss, zero F.grid_sample,
zero LayerNorm/MoE on candidate dual-tangent path):
- Runs the `.hndl` SwiGLU MoE Transformer STRICTLY on the action-independent conditioning tokens
  (`[ans_tok(1), spatial(135 or 540), txt(64)]`, zero dual tangents!) so `masked_attention` and
  `moe` never touch dual tensors and float64 `fwAD` JVP matches finite-diff `< 1e-10`.
- Unfolds `15x9 -> 30x18` (`540` cells) for `concat201` & `adaln_moe`, or uses native `540` cells
  for `fullres606`, then applies the proven 3-scale `fwAD`-exact fixed-coordinate Gaussian Spatial
  Cursor Readout (`sigma = 0.045, 0.11, 0.26`), centered `DirectSimplexMatch`, and pure zero-norm
  GELU residual scoring trunk.
"""

from __future__ import annotations

import itertools
import threading
import weakref
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F
from hypergan.hndl_networks import build_network

from unjev.models.critic import _ZeroNormResBlock
from unjev.sm_models.action_codec import (
    SM_ACTION_DIM,
    SM_NUM_ACTION_TYPES,
    SM_NUM_KEYS,
    SM_SPAN_LEN,
    split_sm_action_tensor,
)
from unjev.sm_models.generator import build_2d_rect_grid_features
from unjev.hndl_models.generator import (
    HNDL_DIR,
    HndlArchName,
    compute_attn_features,
    fold_2x2_spatial,
    unfold_2x2_spatial,
)

_CRITIC_HNDL_FILES: dict[str, str] = {
    "concat201": "moe_concat201_d.hndl",
    "fullres606": "moe_fullres606_d.hndl",
    "adaln_moe": "moe_adaln201_d.hndl",
}


def _find_exact_repeat_period(
    attn_grid: torch.Tensor,
    h_vis_grid: torch.Tensor,
    h_txt: torch.Tensor,
    txt_mask: torch.Tensor | None,
    h_ans: torch.Tensor | None,
    prev_actions: torch.Tensor | None = None,
    prev_mask: torch.Tensor | None = None,
    stream_context: torch.Tensor | None = None,
) -> int:
    """Detect exact periodic batch tiling `[p, ...] -> repeat(m, ...)` (e.g., UnifiedV20 penalty `m=2,4`).

    Mathematically exact in forward, fwAD JVP, and reverse-mode backward (chain rule over `.repeat(m)`),
    while cutting conditioning activation memory and compute by `m`x inside `UnifiedV20` penalty.
    """
    if torch.compiler.is_compiling():
        return 1
    bsz = int(attn_grid.shape[0])
    tensors = [
        t
        for t in (stream_context, h_ans, txt_mask, prev_mask, prev_actions, attn_grid, h_vis_grid, h_txt)
        if t is not None
    ]
    for m in (8, 4, 2):
        if bsz % m != 0:
            continue
        p = bsz // m
        if p == 0:
            continue
        t0 = tensors[0]
        v0 = t0.view(m, p, *t0.shape[1:])
        if not bool((v0 == v0[0:1]).all().item()):
            continue
        if len(tensors) == 1:
            return m
        checks = []
        for t in tensors[1:]:
            view = t.view(m, p, *t.shape[1:])
            checks.append((view == view[0:1]).all())
        if bool(torch.stack(checks).all().item()):
            return m
    return 1


def _repeat_batch(x: torch.Tensor, m: int) -> torch.Tensor:
    if m == 1:
        return x
    return x.repeat(m, *([1] * (x.ndim - 1)))


def _has_dual_grad_or_inference(tensors: tuple[torch.Tensor | None, ...]) -> bool:
    for t in tensors:
        if t is None:
            continue
        if t.requires_grad or t.is_inference():
            return True
        if t.is_floating_point() and fwAD.unpack_dual(t).tangent is not None:
            return True
    return False


def _safe_version(t: torch.Tensor | None) -> int | None:
    if t is None or t.is_inference():
        return None
    return t._version


class _SceneConditioningEntry:
    __slots__ = ("entry_id", "key", "cond_tensors", "cond_versions", "outputs", "alive", "needs_output_hook")

    def __init__(
        self,
        entry_id: int,
        key: tuple[Any, ...],
        cond_tensors: tuple[torch.Tensor | None, ...],
        cond_versions: tuple[int | None, ...],
        outputs: tuple[torch.Tensor | None, ...],
        alive: list[bool],
        needs_output_hook: bool,
    ) -> None:
        self.entry_id = entry_id
        self.key = key
        self.cond_tensors = cond_tensors
        self.cond_versions = cond_versions
        self.outputs = outputs
        self.alive = alive
        self.needs_output_hook = needs_output_hook


class _SceneConditioningCacheStore:
    """External WeakKeyDictionary store for per-critic live scene conditioning caching.

    Kept outside `nn.Module.__dict__` so `state_dict()`, `copy.deepcopy()`, and `torch.save()`
    never observe or serialize cached tensors, and entries are reclaimed automatically on GC.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._id_counter = itertools.count(1)
        self._entries: weakref.WeakKeyDictionary[nn.Module, dict[int, _SceneConditioningEntry]] = (
            weakref.WeakKeyDictionary()
        )

    @staticmethod
    def build_key(
        module: nn.Module,
        *,
        device: torch.device,
        dtype: torch.dtype,
        bsz_c: int,
    ) -> tuple[Any, ...]:
        ac_enabled = bool(torch.is_autocast_enabled(device.type))
        ac_dtype = torch.get_autocast_dtype(device.type) if ac_enabled else None
        param_sig = tuple((id(p), _safe_version(p), p.requires_grad) for p in module.parameters())
        buf_sig = tuple((id(b), _safe_version(b)) for b in module.buffers())
        return (
            str(device),
            dtype,
            bool(module.training),
            bool(torch.is_grad_enabled()),
            bool(torch.is_inference_mode_enabled()),
            ac_enabled,
            ac_dtype,
            int(bsz_c),
            param_sig,
            buf_sig,
        )

    @staticmethod
    def _tensors_match(
        incoming: tuple[torch.Tensor | None, ...],
        cached: tuple[torch.Tensor | None, ...],
        cached_versions: tuple[int | None, ...],
    ) -> bool:
        if len(incoming) != len(cached):
            return False
        # Fast path: identical tensor objects with unchanged version counters (0 GPU ops, 0 syncs)
        all_same_obj = True
        for a, b, v in zip(incoming, cached, cached_versions):
            if a is None or b is None:
                if a is not b:
                    return False
                continue
            if _safe_version(b) != v:
                return False
            if a is not b:
                all_same_obj = False
        if all_same_obj:
            return True

        # Exact value-equality path (handles periodic-repeat slices `t[:bsz_c]` from UnifiedV20 penalty)
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for a, b in zip(incoming, cached):
            if a is None or b is None:
                if a is not b:
                    return False
                continue
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                return False
            pairs.append((a, b))
        if not pairs:
            return True
        # Fail fast on smallest tensor first (e.g. h_ans / txt_mask) when batches differ
        pairs.sort(key=lambda ab: ab[0].numel())
        a0, b0 = pairs[0]
        if not bool((a0 == b0).all().item()):
            return False
        if len(pairs) == 1:
            return True
        checks = [(a == b).all() for a, b in pairs[1:]]
        return bool(torch.stack(checks).all().item())

    def get(
        self,
        module: nn.Module,
        key: tuple[Any, ...],
        cond_tensors: tuple[torch.Tensor | None, ...],
    ) -> _SceneConditioningEntry | None:
        tid = threading.get_ident()
        with self._lock:
            per_thread = self._entries.get(module)
            entry = per_thread.get(tid) if per_thread is not None else None
        if entry is None or not entry.alive or entry.key != key:
            return None
        if not self._tensors_match(cond_tensors, entry.cond_tensors, entry.cond_versions):
            return None
        return entry

    def put(
        self,
        module: nn.Module,
        key: tuple[Any, ...],
        cond_tensors: tuple[torch.Tensor | None, ...],
        outputs: tuple[torch.Tensor | None, ...],
        root_tensor: torch.Tensor,
    ) -> _SceneConditioningEntry:
        tid = threading.get_ident()
        entry_id = next(self._id_counter)
        alive = [True]
        versions = tuple(_safe_version(t) for t in cond_tensors)
        needs_output_hook = not root_tensor.requires_grad
        entry = _SceneConditioningEntry(
            entry_id=entry_id,
            key=key,
            cond_tensors=cond_tensors,
            cond_versions=versions,
            outputs=outputs,
            alive=alive,
            needs_output_hook=needs_output_hook,
        )
        with self._lock:
            per_thread = self._entries.get(module)
            if per_thread is None:
                per_thread = {}
                self._entries[module] = per_thread
            per_thread[tid] = entry

        if root_tensor.requires_grad:
            mod_ref = weakref.ref(module)
            store_ref = weakref.ref(self)

            # Capture ONLY plain ints/bools/weakrefs — NEVER `entry` or any tensor (avoids C++ AutogradMeta cycles!)
            def _invalidate_on_bwd(_grad: torch.Tensor) -> None:
                alive.clear()
                mod = mod_ref()
                store = store_ref()
                if mod is not None and store is not None:
                    store.clear_if_entry_id(mod, tid, entry_id)

            root_tensor.register_hook(_invalidate_on_bwd)
        return entry

    def attach_output_cleanup(
        self,
        module: nn.Module,
        entry: _SceneConditioningEntry | None,
        output_tensor: torch.Tensor,
    ) -> None:
        """For detached conditioning in G-step (`D` params frozen), drop cache during `g_loss.backward()`."""
        if entry is None or not entry.needs_output_hook or not output_tensor.requires_grad:
            return
        entry.needs_output_hook = False
        tid = threading.get_ident()
        entry_id = entry.entry_id
        mod_ref = weakref.ref(module)
        store_ref = weakref.ref(self)
        alive = entry.alive

        def _invalidate_on_out_bwd(_grad: torch.Tensor) -> None:
            alive.clear()
            mod = mod_ref()
            store = store_ref()
            if mod is not None and store is not None:
                store.clear_if_entry_id(mod, tid, entry_id)

        output_tensor.register_hook(_invalidate_on_out_bwd)

    def clear_if_entry_id(self, module: nn.Module, tid: int, entry_id: int) -> None:
        with self._lock:
            per_thread = self._entries.get(module)
            if per_thread is not None:
                cur = per_thread.get(tid)
                if cur is not None and cur.entry_id == entry_id:
                    per_thread.pop(tid, None)

    def clear(self, module: nn.Module) -> None:
        with self._lock:
            per_thread = self._entries.pop(module, None)
        if per_thread is not None:
            for e in per_thread.values():
                e.alive.clear()


_SCENE_COND_CACHE = _SceneConditioningCacheStore()


class UnjevSmHndlMoECritic(nn.Module):
    """Conditional ParticleGAN Critic with an `.hndl` SwiGLU MoE conditioning encoder."""

    def __init__(
        self,
        arch: HndlArchName = "concat201",
        attn_channels: int = 128,
        vis_dim: int = 2560,
        txt_dim: int = 2560,
        ans_dim: int = 2560,
        d_cond: int = 192,
        d_trunk: int = 384,
        num_heads: int = 6,
        num_experts: int = 8,
        moe_hidden: int = 768,
        moe_top_k: int = 2,
        attn_grid_h: int = 18,
        attn_grid_w: int = 30,
        vis_grid_h: int = 9,
        vis_grid_w: int = 15,
        max_txt_len: int = SM_SPAN_LEN,
        sigma_fine: float = 0.045,
        sigma_mid: float = 0.11,
        sigma_nbhd: float = 0.26,
        num_pos_freqs: int = 8,
        use_direct_type: bool = True,
        type_direct_scale: float = 0.5,
        click_direct_scale: float = 1.5,
        span_direct_scale: float = 0.8,
        key_direct_scale: float = 1.0,
        scroll_direct_scale: float = 1.0,
        cache_conditioning: bool = True,
    ) -> None:
        super().__init__()
        if arch not in _CRITIC_HNDL_FILES:
            raise ValueError(f"Unknown HNDL critic arch={arch!r}; expected one of {sorted(_CRITIC_HNDL_FILES)}")
        if d_cond % 16 != 0 or moe_hidden % 16 != 0:
            raise ValueError(f"d_cond ({d_cond}) and moe_hidden ({moe_hidden}) must be multiples of 16 for grouped_mm")
        if d_cond % num_heads != 0:
            raise ValueError(f"d_cond ({d_cond}) must be divisible by num_heads ({num_heads})")

        self.arch = str(arch)
        self.attn_channels = int(attn_channels)
        self.vis_dim = int(vis_dim)
        self.txt_dim = int(txt_dim)
        self.ans_dim = int(ans_dim)
        self.d_cond = int(d_cond)
        self.d_trunk = int(d_trunk)
        self.num_heads = int(num_heads)
        self.num_experts = int(num_experts)
        self.moe_hidden = int(moe_hidden)
        self.moe_top_k = int(moe_top_k)
        self.attn_grid_h = int(attn_grid_h)
        self.attn_grid_w = int(attn_grid_w)
        self.vis_grid_h = int(vis_grid_h)
        self.vis_grid_w = int(vis_grid_w)
        self.max_txt_len = int(max_txt_len)
        self.sigma_fine = float(sigma_fine)
        self.sigma_mid = float(sigma_mid)
        self.sigma_nbhd = float(sigma_nbhd)
        self.num_pos_freqs = int(num_pos_freqs)
        self.use_direct_type = bool(use_direct_type)
        self.type_direct_scale = float(type_direct_scale)
        self.click_direct_scale = float(click_direct_scale)
        self.span_direct_scale = float(span_direct_scale)
        self.key_direct_scale = float(key_direct_scale)
        self.scroll_direct_scale = float(scroll_direct_scale)
        self.cache_conditioning = bool(cache_conditioning)
        self.action_dim = SM_ACTION_DIM

        self.n_attn_tokens = self.attn_grid_h * self.attn_grid_w  # 540
        self.n_vis_tokens = self.vis_grid_h * self.vis_grid_w  # 135
        self.n_spatial_seq = self.n_attn_tokens if self.arch == "fullres606" else self.n_vis_tokens
        self.seq_len = 1 + self.n_spatial_seq + self.max_txt_len  # 200 or 605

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

        # 1. Detached Conditioning Tokenizers (zero dual tangents!)
        self.ans_ln = nn.LayerNorm(self.ans_dim)
        self.ans_proj = nn.Linear(self.ans_dim, self.d_cond)
        self.ans_out_ln = nn.LayerNorm(self.d_cond)

        self.txt_ln = nn.LayerNorm(self.txt_dim)
        self.txt_proj = nn.Linear(self.txt_dim, self.d_cond)
        self.txt_pos_emb = nn.Embedding(self.max_txt_len, self.d_cond)
        self.txt_out_ln = nn.LayerNorm(self.d_cond)

        self.vis_ln = nn.LayerNorm(self.vis_dim)
        self.vis_proj = nn.Linear(self.vis_dim, self.d_cond)

        attn_feat_dim = 2 * self.attn_channels
        self.attn_click_head = nn.Linear(attn_feat_dim, 1)  # direct pretrained Q@K click verifier!

        if self.arch == "fullres606":
            self.attn_full_proj = nn.Linear(attn_feat_dim, self.d_cond)
            self.spatial_pos_proj = nn.Linear(pos_dim, self.d_cond)
            self.spatial_in_ln = nn.LayerNorm(self.d_cond)
        else:
            self.attn_fold_proj = nn.Linear(4 * attn_feat_dim, self.d_cond)
            self.spatial_pos_proj = nn.Linear(pos_dim, self.d_cond)
            self.spatial_in_ln = nn.LayerNorm(self.d_cond)
            self.spatial_unfold = nn.Linear(self.d_cond, 4 * self.d_cond)
            self.fine_attn_skip = nn.Linear(attn_feat_dim, self.d_cond)
            self.fine_pos_skip = nn.Linear(pos_dim, self.d_cond)
            self.fine_out_ln = nn.LayerNorm(self.d_cond)

        # 3 modality token-type embeddings: 0=ans, 1=spatial, 2=txt
        self.tok_type_emb = nn.Embedding(3, self.d_cond)

        # 2. Native `.hndl` SwiGLU MoE Conditioning Encoder
        self.hndl_file = HNDL_DIR / _CRITIC_HNDL_FILES[self.arch]
        hndl_source = self.hndl_file.read_text(encoding="utf-8")
        params = {
            "d_cond": self.d_cond,
            "heads": self.num_heads,
            "experts": self.num_experts,
            "hidden": self.moe_hidden,
            "top_k": self.moe_top_k,
        }
        if self.arch == "adaln_moe":
            input_shape = {
                "tokens": ["B", self.seq_len, self.d_cond],
                "mask": ["B", self.seq_len],
                "cond": ["B", self.d_cond],
            }
            input_dtype = {"tokens": "float32", "mask": "bool", "cond": "float32"}
        else:
            input_shape = {
                "tokens": ["B", self.seq_len, self.d_cond],
                "mask": ["B", self.seq_len],
            }
            input_dtype = {"tokens": "float32", "mask": "bool"}

        self.backbone = build_network(
            hndl_source,
            input_shape=input_shape,
            output_shape=["B", self.seq_len, self.d_cond],
            parameters=params,
            input_dtype=input_dtype,
        )

        # 3. DirectSimplexMatch & Direct Spatial/Scroll Verifier Heads (linear in candidate!)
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

        # 4. Pure Zero-Norm GELU Residual Scoring Trunk (100% fwAD-exact!)
        extra_s = 1 if self.use_direct_type else 0
        in_dim = (
            (SM_NUM_ACTION_TYPES + 2 + 1 + SM_NUM_KEYS + 3 + 5 + extra_s)
            + 11 * self.d_cond
            + attn_feat_dim
        )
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

        attn_in = compute_attn_features(attn_f)  # [B_c, 540, 2*C]

        if ans_c is None:
            ans_tok = torch.zeros((bsz_c, self.d_cond), device=device, dtype=dtype)
        else:
            ans_tok = self.ans_out_ln(self.ans_proj(self.ans_ln(ans_c.to(device=device, dtype=dtype))))

        pos_idx = torch.arange(l_txt, device=device, dtype=torch.long)
        txt_raw = self.txt_proj(self.txt_ln(txt_f)) + self.txt_pos_emb(pos_idx).unsqueeze(0)
        txt_tok = (self.txt_out_ln(txt_raw) + self.tok_type_emb.weight[2].view(1, 1, -1)) * mask_f.unsqueeze(-1)

        vis_proj = self.vis_proj(self.vis_ln(vis_f))  # [B_c, 135, d_cond]
        if self.arch == "fullres606":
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
            sp_tok = self.spatial_in_ln(vis_up + self.attn_full_proj(attn_in) + sp_pos)
        else:
            attn_fold = fold_2x2_spatial(attn_in, self.vis_grid_h, self.vis_grid_w)
            sp_pos = self.spatial_pos_proj(self.vis_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
            sp_tok = self.spatial_in_ln(vis_proj + self.attn_fold_proj(attn_fold) + sp_pos)

        sp_tok = sp_tok + self.tok_type_emb.weight[1].view(1, 1, -1)
        ans_seq_tok = ans_tok + self.tok_type_emb.weight[0].view(1, -1)

        tokens = torch.cat((ans_seq_tok.unsqueeze(1), sp_tok, txt_tok), dim=1)
        prefix_mask = torch.ones((bsz_c, 1 + self.n_spatial_seq), dtype=torch.bool, device=device)
        seq_mask = torch.cat((prefix_mask, txt_mask_b), dim=1)

        if self.arch == "adaln_moe":
            h_out = self.backbone(tokens=tokens, mask=seq_mask, cond=ans_tok)
        else:
            h_out = self.backbone(tokens=tokens, mask=seq_mask)

        c_ans = h_out[:, 0, :]
        h_sp = h_out[:, 1 : 1 + self.n_spatial_seq, :]
        span_txt = h_out[:, 1 + self.n_spatial_seq :, :] * mask_f.unsqueeze(-1)

        if self.arch == "fullres606":
            spatial_feat = h_sp
        else:
            sp_unfold = unfold_2x2_spatial(self.spatial_unfold(h_sp), self.vis_grid_h, self.vis_grid_w)
            fine_pos = self.fine_pos_skip(self.attn_pos_enc.to(device=device, dtype=dtype)).unsqueeze(0)
            spatial_feat = self.fine_out_ln(sp_unfold + self.fine_attn_skip(attn_in) + fine_pos)

        c_vis = spatial_feat.mean(dim=1)
        mask_denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        c_txt = span_txt.sum(dim=1) / mask_denom
        global_pair = torch.cat((c_ans, c_vis, c_txt), dim=-1)

        # Compute conditioning-only verifier maps at batch B_c, then tile cleanly to B = rep_m * B_c
        vis_click_scores = (
            self.vis_click_head(self.vis_click_ln(spatial_feat)).squeeze(-1)
            + self.attn_click_head(attn_in).squeeze(-1)
        )
        vis_click_scores = vis_click_scores - vis_click_scores.mean(dim=-1, keepdim=True)

        span_ln = self.exp_span_ln(span_txt)
        pred_start = self.exp_start_head(span_ln).squeeze(-1)
        pred_end = self.exp_end_head(span_ln).squeeze(-1)
        pred_start = (pred_start - (pred_start * mask_f).sum(dim=-1, keepdim=True) / mask_denom) * mask_f
        pred_end = (pred_end - (pred_end * mask_f).sum(dim=-1, keepdim=True) / mask_denom) * mask_f

        if self.use_direct_type:
            pred_type = self.exp_type_head(self.exp_type_ln(global_pair))
            pred_type = pred_type - pred_type.mean(dim=-1, keepdim=True)
        else:
            pred_type = None

        pred_key = self.exp_key_head(self.exp_key_ln(global_pair))
        pred_key = pred_key - pred_key.mean(dim=-1, keepdim=True)
        pred_scroll = torch.tanh(self.exp_scroll_head(self.exp_scroll_ln(global_pair)))

        return h_out, (
            c_ans,
            c_vis,
            c_txt,
            spatial_feat,
            attn_in,
            span_txt,
            vis_click_scores,
            pred_start,
            pred_end,
            pred_type,
            pred_key,
            pred_scroll,
        )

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

        # --- Conditioning path (strictly primal — zero dual tangents!) ---
        # Deduplicate exact periodic conditioning tiles (e.g. UnifiedV20 penalty m=2,4) for exact m-x VRAM/compute savings.
        rep_m = _find_exact_repeat_period(attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
        bsz_c = bsz // rep_m

        if rep_m == 1:
            cond_inputs = (attn_grid, h_vis_grid, h_txt, txt_mask, h_ans)
        else:
            cond_inputs = (
                attn_grid[:bsz_c],
                h_vis_grid[:bsz_c],
                h_txt[:bsz_c],
                txt_mask[:bsz_c] if txt_mask is not None else None,
                h_ans[:bsz_c] if h_ans is not None else None,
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
                device=device,
                dtype=dtype,
            )
            if use_cache:
                cache_entry = _SCENE_COND_CACHE.put(self, cache_key, cond_inputs, cond_out, h_out)

        (
            c_ans,
            c_vis,
            c_txt,
            spatial_feat,
            attn_in,
            span_txt,
            vis_click_scores,
            pred_start,
            pred_end,
            pred_type,
            pred_key,
            pred_scroll,
        ) = cond_out
        assert (
            c_ans is not None
            and c_vis is not None
            and c_txt is not None
            and spatial_feat is not None
            and attn_in is not None
            and span_txt is not None
            and vis_click_scores is not None
            and pred_start is not None
            and pred_end is not None
            and pred_key is not None
            and pred_scroll is not None
        )

        if rep_m > 1:
            c_ans = _repeat_batch(c_ans, rep_m)
            c_vis = _repeat_batch(c_vis, rep_m)
            c_txt = _repeat_batch(c_txt, rep_m)
            spatial_feat = _repeat_batch(spatial_feat, rep_m)
            attn_in = _repeat_batch(attn_in, rep_m)
            span_txt = _repeat_batch(span_txt, rep_m)
            vis_click_scores = _repeat_batch(vis_click_scores, rep_m)
            pred_start = _repeat_batch(pred_start, rep_m)
            pred_end = _repeat_batch(pred_end, rep_m)
            if pred_type is not None:
                pred_type = _repeat_batch(pred_type, rep_m)
            pred_key = _repeat_batch(pred_key, rep_m)
            pred_scroll = _repeat_batch(pred_scroll, rep_m)

        # --- 3-Scale fwAD-Exact Fixed-Coordinate Gaussian Spatial Cursor Readout on 30x18 ---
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

        direct_click_logit = (
            (
                0.65 * (w_fine * vis_click_scores).sum(dim=-1, keepdim=True)
                + 0.35 * (w_mid * vis_click_scores).sum(dim=-1, keepdim=True)
            )
            * p_click
            * self.click_direct_scale
        )

        # --- DirectSimplexMatch for Span Start & End ---
        direct_start_logit = (span_start * pred_start).sum(dim=-1, keepdim=True) * p_text * self.span_direct_scale
        direct_end_logit = (span_end * pred_end).sum(dim=-1, keepdim=True) * p_text * self.span_direct_scale

        s_tok = torch.bmm(span_start.unsqueeze(1), span_txt).squeeze(1) * p_text
        e_tok = torch.bmm(span_end.unsqueeze(1), span_txt).squeeze(1) * p_text
        pos_w = self.span_pos_norm[:l_txt].to(device=device, dtype=dtype).unsqueeze(0)
        exp_s_pos = (span_start * pos_w).sum(dim=-1, keepdim=True) * p_text
        exp_e_pos = (span_end * pos_w).sum(dim=-1, keepdim=True) * p_text
        span_len_feat = exp_e_pos - exp_s_pos

        # --- DirectSimplexMatch for Action-Type (5), Key (6), and Direct Scroll (1) ---
        if pred_type is not None:
            direct_type_logit = (p_type * pred_type).sum(dim=-1, keepdim=True) * self.type_direct_scale
        else:
            direct_type_logit = None

        direct_key_logit = (key_out * pred_key).sum(dim=-1, keepdim=True) * p_key * self.key_direct_scale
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
        if cache_entry is not None:
            _SCENE_COND_CACHE.attach_output_cleanup(self, cache_entry, total)
        return total


class UnjevSmHndlConcat201Critic(UnjevSmHndlMoECritic):
    """Candidate 1 Critic: 200-token 4-layer `.hndl` SwiGLU-MoE(8, h=768, top_k=2)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("arch", "concat201")
        kwargs.setdefault("d_cond", 192)
        kwargs.setdefault("num_heads", 6)
        kwargs.setdefault("num_experts", 8)
        kwargs.setdefault("moe_hidden", 768)
        kwargs.setdefault("moe_top_k", 2)
        super().__init__(**kwargs)


class UnjevSmHndlFullRes606Critic(UnjevSmHndlMoECritic):
    """Candidate 2 Critic: 605-token 3-layer `.hndl` Full-Res 30x18 SwiGLU-MoE(8, h=512, top_k=2)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("arch", "fullres606")
        kwargs.setdefault("d_cond", 192)
        kwargs.setdefault("num_heads", 6)
        kwargs.setdefault("num_experts", 8)
        kwargs.setdefault("moe_hidden", 512)
        kwargs.setdefault("moe_top_k", 2)
        super().__init__(**kwargs)


class UnjevSmHndlAdaLNMoECritic(UnjevSmHndlMoECritic):
    """Candidate 3 Critic: 200-token 4-layer DiT AdaLN-Zero(h_ans) `.hndl` SwiGLU-MoE(8, h=768, top_k=2)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("arch", "adaln_moe")
        kwargs.setdefault("d_cond", 192)
        kwargs.setdefault("num_heads", 6)
        kwargs.setdefault("num_experts", 8)
        kwargs.setdefault("moe_hidden", 768)
        kwargs.setdefault("moe_top_k", 2)
        super().__init__(**kwargs)


__all__ = [
    "UnjevSmHndlMoECritic",
    "UnjevSmHndlConcat201Critic",
    "UnjevSmHndlFullRes606Critic",
    "UnjevSmHndlAdaLNMoECritic",
]
