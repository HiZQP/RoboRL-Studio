"""GPU vectorized command samplers with live curriculum bound mutation (TaskEnv compatible)."""

from __future__ import annotations

from typing import Any

import torch


def _extract_device(state_or_device: Any, default: torch.device) -> torch.device:
    if state_or_device is None:
        return default
    if isinstance(state_or_device, (torch.device, str)):
        return torch.device(state_or_device)
    if hasattr(state_or_device, "device"):
        return torch.device(state_or_device.device)
    return default


class BaseCommandSampler:
    """Base interface for vectorized task command samplers."""

    dim: int = 1
    col_names: tuple[str, ...] = ("cmd_0",)

    def __init__(self, resample_time_s: float = 4.0) -> None:
        self.resample_time_s = float(resample_time_s)
        self._cmd: torch.Tensor | None = None
        self._timer: torch.Tensor | None = None
        self._num_envs: int = 0
        self._device: torch.device = torch.device("cpu")
        self._locked_constant: torch.Tensor | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return self.col_names

    @property
    def command_names(self) -> tuple[str, ...]:
        return self.col_names

    def bind(self, num_envs: int, device: str | torch.device) -> None:
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self._cmd = torch.zeros(self._num_envs, self.dim, device=self._device)
        self._timer = torch.zeros(self._num_envs, device=self._device)
        all_ids = torch.arange(self._num_envs, device=self._device)
        self.resample(all_ids)

    def _ensure_bound(self, num_envs: int, device: torch.device) -> None:
        if self._cmd is None or self._num_envs != num_envs or self._device != device:
            self.bind(num_envs, device)

    def _sample_values(self, n: int, device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    def sample(self, env_ids: torch.Tensor, state_or_device: Any = None) -> torch.Tensor:
        dev = _extract_device(state_or_device, env_ids.device if isinstance(env_ids, torch.Tensor) else self._device)
        n = int(env_ids.numel()) if isinstance(env_ids, torch.Tensor) else int(env_ids)
        if self._locked_constant is not None:
            vals = self._locked_constant.to(dev).expand(n, self.dim).clone()
        else:
            vals = self._sample_values(n, dev)
        if self._cmd is not None and isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0:
            if int(env_ids.max().item()) < self._cmd.shape[0]:
                self._cmd[env_ids.to(self._device)] = vals.to(self._device)
                if self._timer is not None:
                    self._timer[env_ids.to(self._device)] = 0.0
        return vals

    def resample(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        assert self._cmd is not None and self._timer is not None
        vals = self._sample_values(int(env_ids.numel()), self._device)
        if self._locked_constant is not None:
            vals = self._locked_constant.to(self._device).expand_as(vals).clone()
        self._cmd[env_ids] = vals
        self._timer[env_ids] = 0.0

    def reset(self, env_ids: torch.Tensor, state: Any = None) -> torch.Tensor:
        return self.sample(env_ids, state)

    def step(self, state_or_dt: Any) -> torch.Tensor | None:
        if isinstance(state_or_dt, (int, float)):
            dt = float(state_or_dt)
            assert self._cmd is not None and self._timer is not None
        else:
            dt = float(getattr(state_or_dt, "dt", 0.02))
            num_envs = int(getattr(state_or_dt, "num_envs", self._num_envs or 1))
            dev = torch.device(getattr(state_or_dt, "device", self._device))
            self._ensure_bound(num_envs, dev)
            # Sync any external command written by TaskEnv
            if hasattr(state_or_dt, "command") and state_or_dt.command.shape == self._cmd.shape:
                self._cmd.copy_(state_or_dt.command)

        assert self._cmd is not None and self._timer is not None
        if self._locked_constant is not None:
            self._cmd[:] = self._locked_constant.to(self._device)
            return self._cmd
        self._timer += dt
        expired = (self._timer >= self.resample_time_s).nonzero(as_tuple=False).squeeze(-1)
        if expired.numel() > 0:
            self.resample(expired)
        return self._cmd

    def get(self) -> torch.Tensor:
        assert self._cmd is not None
        return self._cmd

    def set_constant(self, values: list[float] | torch.Tensor | None) -> None:
        if values is None:
            self._locked_constant = None
            return
        t = torch.as_tensor(values, dtype=torch.float32, device=self._device).reshape(1, self.dim)
        self._locked_constant = t
        if self._cmd is not None:
            self._cmd[:] = t
        if self._timer is not None:
            self._timer.zero_()

    def set_bounds(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else float(v))


class StandCommandSampler(BaseCommandSampler):
    """6D command vector with zero linear/angular velocity and target standing height."""

    dim: int = 6
    col_names: tuple[str, ...] = ("vx", "vy", "roll", "pitch", "yaw", "height")

    def __init__(
        self,
        height_range: tuple[float, float] = (0.48, 0.56),
        resample_time_s: float = 5.0,
    ) -> None:
        super().__init__(resample_time_s=resample_time_s)
        self.height_range = (float(height_range[0]), float(height_range[1]))

    def _sample_values(self, n: int, device: torch.device) -> torch.Tensor:
        out = torch.zeros(n, 6, device=device)
        lo, hi = self.height_range
        out[:, 5] = torch.empty(n, device=device).uniform_(lo, hi)
        return out


class PlanarVel6DCommandSampler(BaseCommandSampler):
    """6D planar velocity + posture + height command sampler: (vx, vy, roll, pitch, yaw, height)."""

    dim: int = 6
    col_names: tuple[str, ...] = ("vx", "vy", "roll", "pitch", "yaw", "height")

    def __init__(
        self,
        vx_range: tuple[float, float] = (-0.6, 1.0),
        vy_range: tuple[float, float] = (-0.2, 0.2),
        roll_range: tuple[float, float] = (-0.08, 0.08),
        pitch_range: tuple[float, float] = (-0.08, 0.08),
        yaw_range: tuple[float, float] = (-1.0, 1.0),
        height_range: tuple[float, float] = (0.46, 0.58),
        stand_prob: float = 0.15,
        resample_time_s: float = 4.0,
    ) -> None:
        super().__init__(resample_time_s=resample_time_s)
        self.vx_range = (float(vx_range[0]), float(vx_range[1]))
        self.vy_range = (float(vy_range[0]), float(vy_range[1]))
        self.roll_range = (float(roll_range[0]), float(roll_range[1]))
        self.pitch_range = (float(pitch_range[0]), float(pitch_range[1]))
        self.yaw_range = (float(yaw_range[0]), float(yaw_range[1]))
        self.height_range = (float(height_range[0]), float(height_range[1]))
        self.stand_prob = float(stand_prob)

    def _sample_values(self, n: int, device: torch.device) -> torch.Tensor:
        out = torch.zeros(n, 6, device=device)
        ranges = (
            self.vx_range,
            self.vy_range,
            self.roll_range,
            self.pitch_range,
            self.yaw_range,
            self.height_range,
        )
        for i, (lo, hi) in enumerate(ranges):
            out[:, i] = torch.empty(n, device=device).uniform_(lo, hi)
        if self.stand_prob > 0.0:
            stand_mask = torch.rand(n, device=device) < self.stand_prob
            out[stand_mask, :5] = 0.0
        return out


class CartpoleCommandSampler(BaseCommandSampler):
    """1D cart target position command sampler."""

    dim: int = 1
    col_names: tuple[str, ...] = ("target_x",)

    def __init__(
        self,
        target_x_range: tuple[float, float] = (-0.8, 0.8),
        resample_time_s: float = 5.0,
    ) -> None:
        super().__init__(resample_time_s=resample_time_s)
        self.target_x_range = (float(target_x_range[0]), float(target_x_range[1]))

    def _sample_values(self, n: int, device: torch.device) -> torch.Tensor:
        lo, hi = self.target_x_range
        return torch.empty(n, 1, device=device).uniform_(lo, hi)
