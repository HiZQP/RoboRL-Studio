"""Transparent, self-contained RL algorithms for RL-Lab v3 (zero rsl_rl dependency)."""

from .base import BaseAlgo
from .networks import (
    ActorCriticGRU,
    ActorCriticMLP,
    EmpiricalNormalizer,
    GRUExportWrapper,
    HistoryCNNEncoder,
    MLPExportWrapper,
    build_policy_from_config,
)
from .ppo import PPO, PPOConfig, RolloutBatch
from .distill import DistillBatch, DistillConfig, Distiller

__all__ = [
    "BaseAlgo",
    "EmpiricalNormalizer",
    "HistoryCNNEncoder",
    "ActorCriticMLP",
    "ActorCriticGRU",
    "MLPExportWrapper",
    "GRUExportWrapper",
    "build_policy_from_config",
    "PPOConfig",
    "RolloutBatch",
    "PPO",
    "DistillConfig",
    "DistillBatch",
    "Distiller",
]
