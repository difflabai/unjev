"""HNDL-defined MoE Transformer ParticleGAN architectures for unjev/sm (Iter 3 & Iter 4 NoNorm)."""

from unjev.hndl_models.critic import (
    UnjevSmHndlAdaLNMoECritic,
    UnjevSmHndlConcat201Critic,
    UnjevSmHndlFullRes606Critic,
    UnjevSmHndlMoECritic,
)
from unjev.hndl_models.generator import (
    HNDL_DIR,
    UnjevSmHndlAdaLNMoEGenerator,
    UnjevSmHndlConcat201Generator,
    UnjevSmHndlFullRes606Generator,
    UnjevSmHndlFullRes610Generator,
    UnjevSmHndlMoEGenerator,
)
from unjev.hndl_models.history import (
    ActionHistoryEncoder,
    RollingActionHistoryBuffer,
    compute_2d_fourier_xy,
    encode_prev_actions_from_rows,
    encode_prev_actions_list,
)
from unjev.hndl_models.nonorm import (
    UnjevSmHndlNoNormCritic,
    UnjevSmHndlNoNormFullRes609Critic,
    UnjevSmHndlNoNormFullRes610Generator,
    UnjevSmHndlNoNormGenerator,
    compute_attn_features_nonorm,
)
from unjev.hndl_models.stream_memory import UnjevEpisodeMemoryModule

__all__ = [
    "HNDL_DIR",
    "ActionHistoryEncoder",
    "RollingActionHistoryBuffer",
    "UnjevEpisodeMemoryModule",
    "compute_2d_fourier_xy",
    "encode_prev_actions_from_rows",
    "encode_prev_actions_list",
    "UnjevSmHndlMoEGenerator",
    "UnjevSmHndlConcat201Generator",
    "UnjevSmHndlFullRes606Generator",
    "UnjevSmHndlFullRes610Generator",
    "UnjevSmHndlAdaLNMoEGenerator",
    "UnjevSmHndlMoECritic",
    "UnjevSmHndlConcat201Critic",
    "UnjevSmHndlFullRes606Critic",
    "UnjevSmHndlAdaLNMoECritic",
    "compute_attn_features_nonorm",
    "UnjevSmHndlNoNormGenerator",
    "UnjevSmHndlNoNormCritic",
    "UnjevSmHndlNoNormFullRes610Generator",
    "UnjevSmHndlNoNormFullRes609Critic",
]
