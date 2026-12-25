"""Minimal algorithm protocol supporting both on-policy (PPO/DAgger) and future off-policy (SAC/TD3/AMP) learners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import torch


class BaseAlgo(ABC):
    """Minimal common interface for RL and imitation algorithms in RL-Lab v3."""

    @abstractmethod
    def act(
        self,
        obs: Any,
        deterministic: bool = False,
        hidden: Any = None,
    ) -> Any:
        """Compute action (and optional auxiliary outputs) from observation."""

    @abstractmethod
    def update(self, batch: Any) -> dict[str, float]:
        """Run one optimization step on a collected batch or replay buffer and return scalar stats."""

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Serialize algorithm and policy weights/optimizer/hyperparameters."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any], load_optimizer: bool = True) -> None:
        """Restore algorithm state from a checkpoint dictionary."""

    @abstractmethod
    def get_inference_policy(self, device: str | torch.device | None = None) -> Callable[..., Any]:
        """Return a fast eval-mode, no-grad inference callable."""

    # Optional hook for on-policy algorithms (PPO, DAgger/Distiller, etc.)
    def collect_rollout(self, env: Any, steps: int) -> Any:
        raise NotImplementedError(f"{self.__class__.__name__} does not implement on-policy collect_rollout()")

    # Optional hook for off-policy / replay-buffer algorithms (SAC, TD3, AMP, etc.)
    def observe_transition(
        self,
        obs: Any,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: Any,
        done: torch.Tensor,
        info: dict[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError(f"{self.__class__.__name__} does not implement off-policy observe_transition()")

    # Optional hook to drop cached rollout obs / RNN hidden states after shared-env evaluation
    def reset_rollout_state(self) -> None:
        return None
