"""Declarative multi-stage CurriculumManager with EMA gating & checkpoint persistence."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch


@dataclass
class CurriculumStage:
    """Single curriculum stage with advancement thresholds and dynamic parameter overrides."""

    name: str
    difficulty: float = 0.0
    min_stage_s: float = 10.0
    min_episodes: int = 32
    min_survival: float = 0.8
    max_metrics: dict[str, float] = field(default_factory=dict)
    min_metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "difficulty": float(self.difficulty),
            "min_stage_s": float(self.min_stage_s),
            "min_episodes": int(self.min_episodes),
            "min_survival": float(self.min_survival),
            "max_metrics": {k: float(v) for k, v in self.max_metrics.items()},
            "min_metrics": {k: float(v) for k, v in self.min_metrics.items()},
            "params": dict(self.params),
        }


class CurriculumManager:
    """Tracks EMA survival & episode metrics and advances stages automatically.

    Supports dynamic `stage.params` prefixed with:
    - `command.<key>` -> `env.set_command_bounds(**{key: value})`
    - `reward.<name>` -> `env.set_reward_weight(name, float(value))`
    - `dr.<term.attr>` or `dr.difficulty` -> `env.dr_pipeline.apply_param(...)`
    - `disturbance.<key>` -> `env.set_disturbance(**{key: value})`
    """

    def __init__(
        self,
        stages: Sequence[CurriculumStage],
        *,
        ema_tau_episodes: float = 128.0,
        start_stage: int = 0,
    ) -> None:
        if not stages:
            raise ValueError("CurriculumManager requires at least one CurriculumStage")
        self.stages: list[CurriculumStage] = list(stages)
        self.ema_tau_episodes: float = max(float(ema_tau_episodes), 1.0)
        self._stage_idx: int = max(0, min(int(start_stage), len(self.stages) - 1))

        self.ema_survival: float = 0.0
        self.ema_metrics: dict[str, float] = {}
        self.stage_episodes: int = 0
        self.stage_elapsed_s: float = 0.0
        self.total_episodes: int = 0
        self.history: list[dict[str, Any]] = []
        self._has_survival_obs: bool = False
        self._step_tracked: bool = False

    @property
    def stage_idx(self) -> int:
        return self._stage_idx

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self._stage_idx]

    @property
    def stage_name(self) -> str:
        return self.current_stage.name

    @property
    def difficulty(self) -> float:
        return float(self.current_stage.difficulty)

    @property
    def is_final_stage(self) -> bool:
        return self._stage_idx >= len(self.stages) - 1

    def bind(self, env: Any) -> None:
        self.apply_stage(env, self._stage_idx)

    def apply_stage(self, env: Any, stage_idx: int | None = None) -> None:
        if stage_idx is not None:
            self._stage_idx = max(0, min(int(stage_idx), len(self.stages) - 1))
        stage = self.current_stage
        dr = getattr(env, "dr_pipeline", None)
        if dr is not None:
            dr.set_difficulty(float(stage.difficulty))

        cmd_updates: dict[str, Any] = {}
        dist_updates: dict[str, Any] = {}
        for key, val in stage.params.items():
            if key.startswith("command."):
                cmd_updates[key.split(".", 1)[1]] = val
            elif key.startswith("reward."):
                env.set_reward_weight(key.split(".", 1)[1], float(val))
            elif key.startswith("dr."):
                if dr is not None:
                    dr.apply_param(key.split(".", 1)[1], val)
            elif key.startswith("disturbance."):
                dist_updates[key.split(".", 1)[1]] = val
            elif key.startswith("env."):
                attr = key.split(".", 1)[1]
                if hasattr(env, attr):
                    setattr(env, attr, val)

        if cmd_updates and hasattr(env, "set_command_bounds"):
            env.set_command_bounds(**cmd_updates)
        if dist_updates and hasattr(env, "set_disturbance"):
            env.set_disturbance(**dist_updates)

    def on_step(self, dt: float) -> None:
        self._step_tracked = True
        self.stage_elapsed_s += max(0.0, float(dt))

    def _can_advance(self) -> bool:
        if self.is_final_stage:
            return False
        st = self.current_stage
        if self.stage_elapsed_s < float(st.min_stage_s):
            return False
        if self.stage_episodes < int(st.min_episodes):
            return False
        if not self._has_survival_obs or self.ema_survival < float(st.min_survival):
            return False
        for k, lim in st.max_metrics.items():
            if k not in self.ema_metrics or self.ema_metrics[k] > float(lim):
                return False
        for k, floor in st.min_metrics.items():
            if k not in self.ema_metrics or self.ema_metrics[k] < float(floor):
                return False
        return True

    def on_episode_end(
        self,
        env: Any,
        env_ids: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        episode_steps: torch.Tensor,
        metrics: dict[str, torch.Tensor | float] | None = None,
    ) -> bool:
        """Update EMA stats for completed `env_ids` and advance stage when criteria pass.

        Returns True iff stage advanced.
        """
        del truncated
        if env_ids.numel() == 0:
            return False
        count = int(env_ids.numel())
        term_done = terminated[env_ids] if terminated.shape[0] > count or int(env_ids.max().item()) >= count else terminated
        if terminated.ndim == 1 and terminated.shape[0] >= int(env_ids.max().item()) + 1:
            term_done = terminated[env_ids]
        else:
            term_done = terminated
        batch_survival = float((~term_done.to(dtype=torch.bool)).float().mean().item())

        alpha = 1.0 - math.exp(-float(count) / self.ema_tau_episodes)
        if not self._has_survival_obs:
            self.ema_survival = batch_survival
            self._has_survival_obs = True
        else:
            self.ema_survival = (1.0 - alpha) * self.ema_survival + alpha * batch_survival

        if metrics:
            for k, v in metrics.items():
                if isinstance(v, torch.Tensor):
                    if v.ndim >= 1 and v.shape[0] >= int(env_ids.max().item()) + 1:
                        mv = float(v[env_ids].float().mean().item())
                    else:
                        mv = float(v.float().mean().item())
                else:
                    mv = float(v)
                if math.isfinite(mv):
                    if k not in self.ema_metrics:
                        self.ema_metrics[k] = mv
                    else:
                        self.ema_metrics[k] = (1.0 - alpha) * self.ema_metrics[k] + alpha * mv

        self.stage_episodes += count
        self.total_episodes += count
        if not self._step_tracked:
            step_dt = float(getattr(env, "step_dt", 0.02))
            if episode_steps.ndim >= 1 and episode_steps.shape[0] >= int(env_ids.max().item()) + 1:
                mean_steps = float(episode_steps[env_ids].float().mean().item())
            else:
                mean_steps = float(episode_steps.float().mean().item())
            self.stage_elapsed_s += mean_steps * step_dt

        if self._can_advance():
            prev_stage = self.current_stage.name
            self.history.append(
                {
                    "from_stage": prev_stage,
                    "from_idx": self._stage_idx,
                    "to_idx": self._stage_idx + 1,
                    "to_stage": self.stages[self._stage_idx + 1].name,
                    "total_episodes": self.total_episodes,
                    "stage_episodes": self.stage_episodes,
                    "stage_elapsed_s": round(self.stage_elapsed_s, 3),
                    "ema_survival": round(self.ema_survival, 4),
                    "ema_metrics": {k: round(v, 5) for k, v in self.ema_metrics.items()},
                }
            )
            self._stage_idx += 1
            self.stage_episodes = 0
            self.stage_elapsed_s = 0.0
            self.apply_stage(env, self._stage_idx)
            print(
                f"[Curriculum] Advanced {prev_stage} -> {self.stage_name} "
                f"(stage={self._stage_idx}, difficulty={self.difficulty:.2f}, "
                f"ema_survival={self.ema_survival:.3f})",
                flush=True,
            )
            return True

        return False

    def status_dict(self) -> dict[str, Any]:
        return {
            "stage_idx": int(self._stage_idx),
            "stage_name": self.stage_name,
            "num_stages": len(self.stages),
            "difficulty": float(self.difficulty),
            "ema_survival": round(float(self.ema_survival), 4),
            "ema_metrics": {k: round(float(v), 5) for k, v in self.ema_metrics.items()},
            "stage_episodes": int(self.stage_episodes),
            "stage_elapsed_s": round(float(self.stage_elapsed_s), 3),
            "total_episodes": int(self.total_episodes),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage_idx": int(self._stage_idx),
            "ema_tau_episodes": float(self.ema_tau_episodes),
            "ema_survival": float(self.ema_survival),
            "has_survival_obs": bool(self._has_survival_obs),
            "ema_metrics": {k: float(v) for k, v in self.ema_metrics.items()},
            "stage_episodes": int(self.stage_episodes),
            "stage_elapsed_s": float(self.stage_elapsed_s),
            "total_episodes": int(self.total_episodes),
            "history": list(self.history),
        }

    def load_state_dict(self, state: dict[str, Any], env: Any = None) -> None:
        if not isinstance(state, dict):
            return
        self._stage_idx = max(0, min(int(state.get("stage_idx", 0)), len(self.stages) - 1))
        self.ema_survival = float(state.get("ema_survival", 0.0))
        self._has_survival_obs = bool(state.get("has_survival_obs", self.ema_survival > 0.0))
        self.ema_metrics = {str(k): float(v) for k, v in (state.get("ema_metrics") or {}).items()}
        self.stage_episodes = int(state.get("stage_episodes", 0))
        self.stage_elapsed_s = float(state.get("stage_elapsed_s", 0.0))
        self.total_episodes = int(state.get("total_episodes", 0))
        self.history = list(state.get("history") or [])
        if env is not None:
            self.apply_stage(env, self._stage_idx)
