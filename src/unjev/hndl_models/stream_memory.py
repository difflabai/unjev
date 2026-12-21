"""Domain observation projector + functional episode memory bridge for FullRes-610/609.

Composes a lightweight, strictly zero-norm observation projector over `unjev`'s
frozen VLM summary `h_ans` and most-recent action `prev_actions[:, 0]` with
`particlestream`'s pure functional episode memory (`FunctionalCausalStateMemory`
or `FunctionalFastWeightMemory`).

Key invariants:
- ZERO normalization layers anywhere (matches Moonshot Zero-Norm philosophy).
- ZERO hidden mutable module buffers — all temporal state travels explicitly in
  detached packed `mem_state: Tensor[B, state_dim]` (or structured state dict).
- `0.00e+00` pad invariance on masked `prev_actions` slots.
- Compatible with HyperGAN `ComponentGraph` during training (`StreamTrainer`),
  step-0/mid-run previews, `save_bundle`, and stateless `metric_evaluation_worker`
  by reading optional `batch.get("mem_state")` / `batch.get("episode_reset")`
  with automatic zero-state fallback when absent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from unjev.hndl_models.nonorm import _softcap
from unjev.sm_models.action_codec import SM_MAX_ACTION_TYPES, sm_action_dim


def _build_particlestream_memory(
    memory_kind: str,
    *,
    obs_dim: int,
    context_dim: int,
    decay: float,
    write_lr: float,
    memory_kwargs: Mapping[str, Any] | None = None,
) -> nn.Module:
    try:
        from particlestream.functional_memory import (
            FunctionalCausalStateMemory,
            FunctionalFastWeightMemory,
        )
    except ImportError as exc:
        raise ImportError(
            "UnjevEpisodeMemoryModule requires the 'particlestream' package with "
            "'particlestream.functional_memory' installed"
        ) from exc

    kind = str(memory_kind).strip().lower()
    extra = dict(memory_kwargs or {})
    if kind == "causal_state":
        return FunctionalCausalStateMemory(
            obs_dim=int(obs_dim),
            context_dim=int(context_dim),
            decay=float(decay),
            write_lr=float(write_lr),
            **extra,
        )
    if kind == "fast_weight":
        return FunctionalFastWeightMemory(
            obs_dim=int(obs_dim),
            context_dim=int(context_dim),
            decay=float(decay),
            write_lr=float(write_lr),
            **extra,
        )
    raise ValueError(
        f"memory_kind must be 'causal_state' or 'fast_weight', got {memory_kind!r}"
    )


class UnjevEpisodeMemoryModule(nn.Module):
    """Zero-norm `unjev` observation projector + `particlestream` functional episode memory."""

    def __init__(
        self,
        ans_dim: int = 4096,
        num_action_types: int = SM_MAX_ACTION_TYPES,
        obs_dim: int = 128,
        context_dim: int = 256,
        memory_kind: str = "causal_state",
        decay: float = 0.90,
        write_lr: float = 0.35,
        use_prev_action: bool = True,
        vlm_input_softcap: float = 3.0,
        obs_softcap: float = 3.0,
        mem_state_key: str = "mem_state",
        episode_reset_key: str = "episode_reset",
        memory_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if int(ans_dim) < 1 or int(obs_dim) < 1 or int(context_dim) < 1:
            raise ValueError(
                f"ans_dim ({ans_dim}), obs_dim ({obs_dim}), and context_dim ({context_dim}) must be >= 1"
            )
        if float(vlm_input_softcap) < 0.0 or float(obs_softcap) < 0.0:
            raise ValueError(
                f"vlm_input_softcap ({vlm_input_softcap}) and obs_softcap ({obs_softcap}) must be >= 0"
            )

        self.ans_dim = int(ans_dim)
        self.num_action_types = int(num_action_types)
        self.action_dim = sm_action_dim(self.num_action_types)
        self.obs_dim = int(obs_dim)
        self.context_dim = int(context_dim)
        self.memory_kind = str(memory_kind).strip().lower()
        self.decay = float(decay)
        self.write_lr = float(write_lr)
        self.use_prev_action = bool(use_prev_action)
        self.vlm_input_softcap = float(vlm_input_softcap)
        self.obs_softcap = float(obs_softcap)
        self.mem_state_key = str(mem_state_key)
        self.episode_reset_key = str(episode_reset_key)

        self.ans_obs_proj = nn.Linear(self.ans_dim, self.obs_dim)
        if self.use_prev_action:
            self.prev_act_obs_proj: nn.Linear | None = nn.Linear(self.action_dim, self.obs_dim, bias=False)
        else:
            self.prev_act_obs_proj = None

        self.memory = _build_particlestream_memory(
            self.memory_kind,
            obs_dim=self.obs_dim,
            context_dim=self.context_dim,
            decay=self.decay,
            write_lr=self.write_lr,
            memory_kwargs=memory_kwargs,
        )

    @property
    def state_dim(self) -> int:
        return int(getattr(self.memory, "state_dim"))

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        as_dict: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        return self.memory.initial_state(batch_size, device=device, dtype=dtype, as_dict=as_dict)

    def reset_slots(
        self,
        mem_state: torch.Tensor | dict[str, torch.Tensor],
        episode_reset: torch.Tensor,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        return self.memory.reset_slots(mem_state, episode_reset)

    def pack_state(self, mem_state: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        return self.memory.pack_state(mem_state)

    def unpack_state(self, mem_state: torch.Tensor | dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.memory.unpack_state(mem_state)

    def project_observation(
        self,
        h_ans: torch.Tensor | None,
        prev_actions: torch.Tensor | None = None,
        prev_mask: torch.Tensor | None = None,
        *,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        ref = self.ans_obs_proj.weight
        device = ref.device if h_ans is None else h_ans.device
        dtype = ref.dtype
        if h_ans is None:
            if batch_size is None:
                if prev_actions is None:
                    raise ValueError("Either h_ans, prev_actions, or batch_size must be provided")
                bsz = int(prev_actions.shape[0])
            else:
                bsz = int(batch_size)
            ans_f = torch.zeros((bsz, self.ans_dim), device=device, dtype=dtype)
        else:
            if h_ans.ndim != 2 or int(h_ans.shape[1]) != self.ans_dim:
                raise ValueError(f"Expected h_ans shape [B, {self.ans_dim}], got {tuple(h_ans.shape)}")
            bsz = int(h_ans.shape[0])
            ans_f = h_ans.to(device=ref.device, dtype=dtype)
            if self.vlm_input_softcap > 0.0:
                ans_f = _softcap(ans_f, self.vlm_input_softcap)

        obs = self.ans_obs_proj(ans_f)

        if self.prev_act_obs_proj is not None and prev_actions is not None:
            if prev_actions.ndim == 3:
                if int(prev_actions.shape[0]) != bsz or int(prev_actions.shape[2]) != self.action_dim:
                    raise ValueError(
                        f"Expected prev_actions shape ({bsz}, H, {self.action_dim}), "
                        f"got {tuple(prev_actions.shape)}"
                    )
                if int(prev_actions.shape[1]) > 0:
                    a_prev = prev_actions[:, 0, :].to(device=ref.device, dtype=dtype)
                    if prev_mask is not None:
                        if prev_mask.ndim != 2 or int(prev_mask.shape[0]) != bsz:
                            raise ValueError(
                                f"Expected prev_mask shape ({bsz}, H), got {tuple(prev_mask.shape)}"
                            )
                        m0 = prev_mask[:, 0:1].to(device=ref.device, dtype=dtype)
                    else:
                        m0 = (a_prev.detach().abs().sum(dim=-1, keepdim=True) > 1e-6).to(dtype=dtype)
                    obs = obs + self.prev_act_obs_proj(a_prev * m0)
            elif prev_actions.ndim == 2:
                if int(prev_actions.shape[0]) != bsz or int(prev_actions.shape[1]) != self.action_dim:
                    raise ValueError(
                        f"Expected prev_actions shape ({bsz}, {self.action_dim}), "
                        f"got {tuple(prev_actions.shape)}"
                    )
                a_prev = prev_actions.to(device=ref.device, dtype=dtype)
                if prev_mask is not None:
                    m0 = prev_mask.reshape(bsz, 1).to(device=ref.device, dtype=dtype)
                else:
                    m0 = (a_prev.detach().abs().sum(dim=-1, keepdim=True) > 1e-6).to(dtype=dtype)
                obs = obs + self.prev_act_obs_proj(a_prev * m0)
            else:
                raise ValueError(
                    f"Expected 2D or 3D prev_actions, got shape {tuple(prev_actions.shape)}"
                )

        if self.obs_softcap > 0.0:
            obs = _softcap(obs, self.obs_softcap)
        return obs

    def forward(
        self,
        h_ans: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        prev_mask: torch.Tensor | None = None,
        mem_state: torch.Tensor | dict[str, torch.Tensor] | None = None,
        episode_reset: torch.Tensor | None = None,
        batch: Mapping[str, Any] | None = None,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if batch is not None:
            if mem_state is None and self.mem_state_key in batch:
                mem_state = batch[self.mem_state_key]
            if episode_reset is None and self.episode_reset_key in batch:
                episode_reset = batch[self.episode_reset_key]

        obs = self.project_observation(h_ans, prev_actions, prev_mask)
        bsz = int(obs.shape[0])
        mem_dtype = torch.float64 if obs.dtype == torch.float64 else torch.float32
        obs_mem = obs.to(dtype=mem_dtype)

        ms_in: torch.Tensor | dict[str, torch.Tensor] | None = None
        if isinstance(mem_state, torch.Tensor):
            if int(mem_state.shape[0]) != bsz:
                raise ValueError(
                    f"Expected mem_state batch size {bsz}, got shape {tuple(mem_state.shape)}"
                )
            ms_in = mem_state.to(device=obs_mem.device, dtype=mem_dtype)
        elif isinstance(mem_state, Mapping):
            first = next(iter(mem_state.values()), None)
            if isinstance(first, torch.Tensor) and int(first.shape[0]) != bsz:
                raise ValueError(
                    f"Expected mem_state dict batch size {bsz}, got shape {tuple(first.shape)}"
                )
            ms_in = {
                k: (
                    v.to(device=obs_mem.device, dtype=mem_dtype)
                    if v.is_floating_point()
                    else v.to(device=obs_mem.device)
                )
                for k, v in mem_state.items()
            }
        elif mem_state is not None:
            raise TypeError(f"Unsupported mem_state type: {type(mem_state).__name__}")

        er_in: torch.Tensor | None = None
        if isinstance(episode_reset, torch.Tensor):
            if int(episode_reset.shape[0]) != bsz:
                raise ValueError(
                    f"Expected episode_reset batch size {bsz}, got shape {tuple(episode_reset.shape)}"
                )
            er_in = episode_reset.reshape(bsz).to(device=obs_mem.device, dtype=torch.bool)
        elif episode_reset is not None:
            raise TypeError(f"Unsupported episode_reset type: {type(episode_reset).__name__}")

        with torch.amp.autocast(device_type=obs_mem.device.type, enabled=False):
            ctx_mem, next_mem_state = self.memory(obs_mem, ms_in, episode_reset=er_in)

        context = ctx_mem.to(dtype=obs.dtype)
        return {
            "context": context,
            "next_mem_state": next_mem_state,
        }


def detect_memory_component_name(
    saved: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> str | None:
    """Detect the functional episode memory component name in a HyperGAN EMA bundle / config."""
    components = saved.get("components")
    if not isinstance(components, Mapping) or not components:
        return None

    # 1. Explicit `[engine.args] memory_component`
    if isinstance(config, Mapping):
        engine_cfg = config.get("engine")
        if isinstance(engine_cfg, Mapping):
            engine_args = engine_cfg.get("args")
            if isinstance(engine_args, Mapping):
                mc = engine_args.get("memory_component")
                if isinstance(mc, str) and mc in components:
                    return mc

    # 2. Downstream `generator.inputs.stream_context` binding (`components.<name>.*`)
    gen_spec = components.get("generator")
    if isinstance(gen_spec, Mapping):
        gen_inputs = gen_spec.get("inputs")
        if isinstance(gen_inputs, Mapping):
            sc_path = gen_inputs.get("stream_context")
            if isinstance(sc_path, str) and sc_path.startswith("components."):
                parts = sc_path.split(".")
                if len(parts) >= 2 and parts[1] in components:
                    return parts[1]

    # 3. Factory-name heuristic fallback
    for name, spec in components.items():
        if name in {"generator", "discriminator"} or not isinstance(spec, Mapping):
            continue
        factory = str(spec.get("factory", ""))
        if any(
            tok in factory
            for tok in ("UnjevEpisodeMemoryModule", "FunctionalCausalStateMemory", "FunctionalFastWeightMemory")
        ):
            return str(name)
    return None


def load_memory_component_from_bundle(
    saved: Mapping[str, Any],
    config: Mapping[str, Any] | None,
    device: torch.device | str,
) -> tuple[nn.Module | None, str | None]:
    """Load EMA functional episode memory module from an extracted HyperGAN bundle if present."""
    mem_name = detect_memory_component_name(saved, config)
    if mem_name is None:
        return None, None
    components = saved.get("components")
    model_states = saved.get("model_states")
    model_buffers = saved.get("model_buffers")
    if (
        not isinstance(components, Mapping)
        or not isinstance(model_states, Mapping)
        or mem_name not in model_states
    ):
        return None, None

    from hypergan.artifacts import _restore_buffers
    from hypergan.recipes import ComponentGraph

    mem_graph = (
        ComponentGraph({mem_name: components[mem_name]})
        .float()
        .eval()
        .requires_grad_(False)
    )
    mem_mod = mem_graph.models[mem_name]
    mem_mod.load_state_dict(model_states[mem_name])
    if isinstance(model_buffers, Mapping) and mem_name in model_buffers:
        _restore_buffers(mem_mod, model_buffers[mem_name])
    mem_mod = mem_mod.to(torch.device(device)).eval().requires_grad_(False)
    return mem_mod, mem_name


def _detach_mem_state(state: Any) -> Any:
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, Mapping):
        return {k: _detach_mem_state(v) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(_detach_mem_state(v) for v in state)
    return state


def slice_episode_mem_state(state: Any, indices: list[int] | torch.Tensor) -> Any:
    """Slice a batched detached `mem_state` along leading batch dim 0."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        idx = (
            indices.to(device=state.device, dtype=torch.long)
            if isinstance(indices, torch.Tensor)
            else torch.tensor(indices, device=state.device, dtype=torch.long)
        )
        return state.index_select(0, idx).detach()
    if isinstance(state, Mapping):
        return {k: slice_episode_mem_state(v, indices) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(slice_episode_mem_state(v, indices) for v in state)
    return state


def step_episode_memory(
    memory: nn.Module,
    feats: Mapping[str, Any],
    mem_state: Any,
    episode_reset: torch.Tensor | None,
) -> tuple[torch.Tensor, Any]:
    """Run one functional memory step and return `(stream_context[B, C], detached_next_mem_state)`."""
    if isinstance(memory, UnjevEpisodeMemoryModule):
        out = memory(
            h_ans=feats.get("h_ans"),
            prev_actions=feats.get("prev_actions"),
            prev_mask=feats.get("prev_mask"),
            mem_state=mem_state,
            episode_reset=episode_reset,
        )
    else:
        import inspect

        params = inspect.signature(memory.forward).parameters
        if "h_ans" in params:
            out = memory(
                h_ans=feats.get("h_ans"),
                prev_actions=feats.get("prev_actions"),
                prev_mask=feats.get("prev_mask"),
                mem_state=mem_state,
                episode_reset=episode_reset,
            )
        else:
            obs = feats.get("h_ans")
            if obs is None:
                raise ValueError("Custom functional memory requires 'h_ans' in feats")
            out = memory(obs, mem_state, episode_reset=episode_reset)

    if isinstance(out, Mapping):
        ctx = out.get("context", out.get("stream_context"))
        next_state = out.get("next_mem_state", out.get("mem_state"))
    elif isinstance(out, (tuple, list)) and len(out) == 2:
        ctx, next_state = out
    else:
        raise ValueError(
            f"Episode memory forward must return dict or 2-tuple, got {type(out).__name__}"
        )
    if not isinstance(ctx, torch.Tensor):
        raise ValueError("Episode memory forward did not return a Tensor stream_context")
    return ctx, _detach_mem_state(next_state)


__all__ = [
    "UnjevEpisodeMemoryModule",
    "detect_memory_component_name",
    "load_memory_component_from_bundle",
    "slice_episode_mem_state",
    "step_episode_memory",
]
