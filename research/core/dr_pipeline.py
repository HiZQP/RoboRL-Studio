"""First-class declarative Domain Randomization pipeline for RL-Lab v3.

Provides composable GPU-native DR terms (`DRTerm` + `DRPipeline`) wired cleanly
into `TaskEnv` and automatically isolated inside `env.eval_mode()`:
- `ControlGainDR`: per-env kp/kd/strength scaling + control delay probability
- `PushVelocityDR`: periodic random horizontal root velocity impulses
- `SustainedForceDR`: periodic sustained external forces on base body
- `MassPayloadDR`: per-env body mass randomization (PhysX view in Isaac Sim, tracked buffer in mock)
- `FrictionDR`: per-env static/dynamic friction randomization (PhysX view in Isaac Sim, tracked buffer in mock)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch


class DRTerm:
    """Base class for declarative domain randomization plugins."""

    name: str = "dr_term"
    enabled: bool = True

    def bind(self, env: Any) -> None:
        """Bind term buffers / PhysX handles once the environment is initialized."""

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        """Apply episode-reset randomization for `env_ids`."""

    def on_step(self, env: Any, difficulty: float = 1.0) -> None:
        """Apply per-step randomization / disturbances scaled by `difficulty`."""

    def set_enabled(self, enabled: bool, env: Any = None) -> None:
        prev = self.enabled
        self.enabled = bool(enabled)
        if env is not None:
            if prev and not self.enabled:
                self.on_disable(env)
            elif not prev and self.enabled:
                self.on_enable(env)

    def on_disable(self, env: Any) -> None:
        """Hook called when DR is disabled (e.g. entering eval_mode)."""

    def on_enable(self, env: Any) -> None:
        """Hook called when DR is re-enabled (e.g. exiting eval_mode)."""

    def set_param(self, key: str, value: Any) -> bool:
        if hasattr(self, key):
            cur = getattr(self, key)
            if isinstance(cur, tuple) and isinstance(value, (list, tuple)):
                setattr(self, key, tuple(float(v) for v in value))
            elif isinstance(cur, bool):
                setattr(self, key, bool(value))
            elif isinstance(cur, int) and not isinstance(cur, bool):
                setattr(self, key, int(value))
            elif isinstance(cur, float):
                setattr(self, key, float(value))
            else:
                setattr(self, key, value)
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.__class__.__name__, "enabled": bool(self.enabled)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "enabled" in state:
            self.enabled = bool(state["enabled"])


def _interp_range(lo: float, hi: float, difficulty: float, center: float = 1.0) -> tuple[float, float]:
    d = max(0.0, min(1.0, float(difficulty)))
    return center + (lo - center) * d, center + (hi - center) * d


@dataclass
class ControlGainDR(DRTerm):
    """Per-env PD/PI gain scaling, actuator strength scaling, and 1-step control delay DR."""

    kp_range: tuple[float, float] = (0.8, 1.2)
    kd_range: tuple[float, float] = (0.8, 1.2)
    strength_range: tuple[float, float] = (0.85, 1.15)
    delay_prob: float = 0.5
    scale_with_difficulty: bool = False
    name: str = "control_gain"
    enabled: bool = True

    def __post_init__(self) -> None:
        self.kp_range = (float(self.kp_range[0]), float(self.kp_range[1]))
        self.kd_range = (float(self.kd_range[0]), float(self.kd_range[1]))
        self.strength_range = (float(self.strength_range[0]), float(self.strength_range[1]))
        self.delay_prob = float(self.delay_prob)
        self._difficulty: float = 1.0
        self.current_delay_prob: float = self.delay_prob

    def _effective_delay_prob(self) -> float:
        d = max(0.0, min(1.0, self._difficulty)) if self.scale_with_difficulty else 1.0
        return float(self.delay_prob) * d

    def bind(self, env: Any) -> None:
        self.current_delay_prob = self._effective_delay_prob()
        if self.enabled:
            env.control_pipeline.delay_prob = self.current_delay_prob

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0:
            return
        m = int(env_ids.numel())
        dev = env.device
        d = max(0.0, min(1.0, self._difficulty)) if self.scale_with_difficulty else 1.0
        kp_lo, kp_hi = _interp_range(self.kp_range[0], self.kp_range[1], d, center=1.0)
        kd_lo, kd_hi = _interp_range(self.kd_range[0], self.kd_range[1], d, center=1.0)
        st_lo, st_hi = _interp_range(self.strength_range[0], self.strength_range[1], d, center=1.0)

        kp = kp_lo + (kp_hi - kp_lo) * torch.rand((m, 1), device=dev)
        kd = kd_lo + (kd_hi - kd_lo) * torch.rand((m, 1), device=dev)
        st = st_lo + (st_hi - st_lo) * torch.rand((m, 1), device=dev)
        env.control_pipeline.set_gain_scales(env_ids, kp=kp, kd=kd, strength=st)
        self.current_delay_prob = self._effective_delay_prob()
        env.control_pipeline.delay_prob = self.current_delay_prob

    def on_step(self, env: Any, difficulty: float = 1.0) -> None:
        self._difficulty = float(difficulty)
        self.current_delay_prob = self._effective_delay_prob()
        if self.enabled:
            env.control_pipeline.delay_prob = self.current_delay_prob

    def on_disable(self, env: Any) -> None:
        env.control_pipeline.reset_gain_scales()
        env.control_pipeline.delay_prob = 0.0

    def on_enable(self, env: Any) -> None:
        # Preserve curriculum/difficulty-scaled delay_prob instead of overwriting with raw self.delay_prob
        env.control_pipeline.delay_prob = float(self.current_delay_prob)

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d.update(
            {
                "kp_range": list(self.kp_range),
                "kd_range": list(self.kd_range),
                "strength_range": list(self.strength_range),
                "delay_prob": float(self.delay_prob),
                "scale_with_difficulty": bool(self.scale_with_difficulty),
            }
        )
        return d


@dataclass
class PushVelocityDR(DRTerm):
    """Periodic random horizontal velocity impulse applied directly to the robot root."""

    interval_s: float = 5.0
    max_vel_xy: float = 0.25
    max_vel_z: float = 0.0
    scale_with_difficulty: bool = True
    name: str = "push_vel"
    enabled: bool = True

    def __post_init__(self) -> None:
        self._timer: torch.Tensor | None = None
        self.last_push_count: int = 0
        self.total_pushes: int = 0

    def bind(self, env: Any) -> None:
        n, dev = env.num_envs, env.device
        self._timer = torch.rand(n, device=dev) * max(float(self.interval_s), env.step_dt)

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if self._timer is None or env_ids.numel() == 0:
            return
        self._timer[env_ids] = (
            torch.rand(env_ids.numel(), device=env.device) * max(float(self.interval_s), env.step_dt)
        )

    def on_step(self, env: Any, difficulty: float = 1.0) -> None:
        self.last_push_count = 0
        if not self.enabled or self._timer is None:
            return
        dt = float(env.step_dt)
        self._timer -= dt
        due = self._timer <= 0.0
        if not bool(due.any().item()):
            return
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        scale = max(0.0, float(difficulty)) if self.scale_with_difficulty else 1.0
        m = int(ids.numel())
        dev = env.device
        dv = torch.zeros((m, 3), dtype=torch.float32, device=dev)
        if self.max_vel_xy > 0.0 and scale > 0.0:
            dv[:, :2] = (torch.rand((m, 2), device=dev) * 2.0 - 1.0) * (float(self.max_vel_xy) * scale)
        if self.max_vel_z > 0.0 and scale > 0.0:
            dv[:, 2] = (torch.rand(m, device=dev) * 2.0 - 1.0) * (float(self.max_vel_z) * scale)
        if scale > 0.0 and (self.max_vel_xy > 0.0 or self.max_vel_z > 0.0):
            env.apply_root_velocity_impulse(ids, dv)
            self.last_push_count = m
            self.total_pushes += m
        # Reschedule with +/-20% jitter
        jitter = 0.8 + 0.4 * torch.rand(m, device=dev)
        self._timer[ids] = max(float(self.interval_s), dt) * jitter

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d.update(
            {
                "interval_s": float(self.interval_s),
                "max_vel_xy": float(self.max_vel_xy),
                "max_vel_z": float(self.max_vel_z),
                "scale_with_difficulty": bool(self.scale_with_difficulty),
                "total_pushes": int(self.total_pushes),
            }
        )
        return d


@dataclass
class SustainedForceDR(DRTerm):
    """Periodic sustained external wrench applied to robot base body."""

    interval_s: float = 3.0
    duration_s: float = 0.6
    max_force_n: float = 8.0
    active_prob: float = 0.5
    force_z_ratio: float = 0.0
    scale_with_difficulty: bool = True
    name: str = "sustained_force"
    enabled: bool = True

    def __post_init__(self) -> None:
        self._timer: torch.Tensor | None = None
        self._remaining: torch.Tensor | None = None
        self._force_w: torch.Tensor | None = None

    def bind(self, env: Any) -> None:
        n, dev = env.num_envs, env.device
        self._timer = torch.rand(n, device=dev) * max(float(self.interval_s), env.step_dt)
        self._remaining = torch.zeros(n, dtype=torch.float32, device=dev)
        self._force_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if self._timer is None or self._remaining is None or self._force_w is None:
            return
        if env_ids.numel() == 0:
            return
        self._timer[env_ids] = (
            torch.rand(env_ids.numel(), device=env.device) * max(float(self.interval_s), env.step_dt)
        )
        self._remaining[env_ids] = 0.0
        self._force_w[env_ids] = 0.0

    def on_step(self, env: Any, difficulty: float = 1.0) -> None:
        if not self.enabled or self._timer is None or self._remaining is None or self._force_w is None:
            return
        dt = float(env.step_dt)
        self._timer -= dt
        self._remaining = (self._remaining - dt).clamp(min=0.0)
        still_active = self._remaining > 0.0
        self._force_w = torch.where(still_active.unsqueeze(-1), self._force_w, torch.zeros_like(self._force_w))

        due = self._timer <= 0.0
        if bool(due.any().item()):
            ids = due.nonzero(as_tuple=False).squeeze(-1)
            m = int(ids.numel())
            dev = env.device
            self._timer[ids] = max(float(self.interval_s), dt) * (0.8 + 0.4 * torch.rand(m, device=dev))
            scale = max(0.0, float(difficulty)) if self.scale_with_difficulty else 1.0
            if scale > 0.0 and self.max_force_n > 0.0:
                keep = torch.rand(m, device=dev) < float(self.active_prob)
                chosen = ids[keep]
                if chosen.numel() > 0:
                    k = int(chosen.numel())
                    ang = torch.rand(k, device=dev) * (2.0 * 3.14159265)
                    mag = torch.rand(k, device=dev) * (float(self.max_force_n) * scale)
                    fx = mag * torch.cos(ang)
                    fy = mag * torch.sin(ang)
                    fz = (
                        (torch.rand(k, device=dev) * 2.0 - 1.0)
                        * (float(self.max_force_n) * float(self.force_z_ratio) * scale)
                        if self.force_z_ratio > 0.0
                        else torch.zeros(k, device=dev)
                    )
                    self._force_w[chosen] = torch.stack([fx, fy, fz], dim=-1)
                    self._remaining[chosen] = max(float(self.duration_s), dt)

        if bool((self._remaining > 0.0).any().item()):
            env.add_dr_external_force(self._force_w)

    def on_disable(self, env: Any) -> None:
        del env
        if self._remaining is not None:
            self._remaining.zero_()
        if self._force_w is not None:
            self._force_w.zero_()

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d.update(
            {
                "interval_s": float(self.interval_s),
                "duration_s": float(self.duration_s),
                "max_force_n": float(self.max_force_n),
                "active_prob": float(self.active_prob),
                "scale_with_difficulty": bool(self.scale_with_difficulty),
            }
        )
        return d


@dataclass
class MassPayloadDR(DRTerm):
    """Per-env rigid-body mass delta + proportional inertia tensor scaling (PhysX view or mock)."""

    body_pattern: str = "base.*"
    mass_delta_range: tuple[float, float] = (-0.3, 0.3)
    min_mass: float = 0.05
    apply_once_at_init: bool = False
    randomize_every_n_resets: int = 1
    nominal_mass_mock: float = 1.0
    name: str = "mass_payload"
    enabled: bool = True

    def __post_init__(self) -> None:
        self.mass_delta_range = (float(self.mass_delta_range[0]), float(self.mass_delta_range[1]))
        self.apply_once_at_init = bool(self.apply_once_at_init)
        self.randomize_every_n_resets = max(1, int(self.randomize_every_n_resets))
        self._body_ids: list[int] = []
        self._default_masses_cpu: torch.Tensor | None = None
        self._default_inertias_cpu: torch.Tensor | None = None
        self.applied_deltas: torch.Tensor | None = None
        self.applied_inertia_scale: torch.Tensor | None = None
        self.mock_base_masses: torch.Tensor | None = None
        self.mock_masses: torch.Tensor | None = None
        self.mock_base_inertias: torch.Tensor | None = None
        self.mock_inertias: torch.Tensor | None = None
        self._saved_deltas: torch.Tensor | None = None
        self._reset_counts: torch.Tensor | None = None
        self._initialized_once: bool = False
        self.apply_count: int = 0
        self._warned_physx_ops: set[str] = set()

    def _warn_physx_once(self, op: str, exc: Exception) -> None:
        if op not in self._warned_physx_ops:
            self._warned_physx_ops.add(op)
            print(
                f"[WARN][DR:{self.name}] PhysX '{op}' failed "
                f"({type(exc).__name__}: {exc}); falling back to tracked buffer."
            )

    def bind(self, env: Any) -> None:
        n, dev = env.num_envs, env.device
        self.applied_deltas = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        self.applied_inertia_scale = torch.ones((n, 1), dtype=torch.float32, device=dev)
        self._reset_counts = torch.zeros(n, dtype=torch.long, device=dev)
        self._initialized_once = False
        self.apply_count = 0
        self._warned_physx_ops.clear()

        self.mock_base_masses = torch.full((n, 1), float(self.nominal_mass_mock), dtype=torch.float32, device=dev)
        self.mock_masses = self.mock_base_masses.clone()
        eye9 = torch.eye(3, dtype=torch.float32, device=dev).reshape(1, 9)
        self.mock_base_inertias = eye9.expand(n, 9).clone()
        self.mock_inertias = self.mock_base_inertias.clone()

        robot = getattr(env, "_robot", None)
        if robot is not None:
            try:
                ids, _ = robot.find_bodies(self.body_pattern)
                self._body_ids = [int(i) for i in ids] if ids else [0]
            except Exception as exc:
                self._warn_physx_once("find_bodies", exc)
                self._body_ids = [0]
            try:
                self._default_masses_cpu = robot.root_physx_view.get_masses().clone().cpu()
            except Exception as exc:
                self._warn_physx_once("get_masses", exc)
                self._default_masses_cpu = None
            try:
                self._default_inertias_cpu = robot.root_physx_view.get_inertias().clone().cpu()
            except Exception as exc:
                self._warn_physx_once("get_inertias", exc)
                self._default_inertias_cpu = None
        else:
            self._body_ids = [0]
            self._default_masses_cpu = None
            self._default_inertias_cpu = None

    def _apply_deltas(self, env: Any, env_ids: torch.Tensor, deltas: torch.Tensor) -> None:
        assert self.applied_deltas is not None and self.applied_inertia_scale is not None
        self.applied_deltas[env_ids] = deltas

        robot = getattr(env, "_robot", None)
        if robot is not None and self._default_masses_cpu is not None and self._body_ids:
            try:
                masses = robot.root_physx_view.get_masses().clone().cpu()
                inertias = (
                    robot.root_physx_view.get_inertias().clone().cpu()
                    if self._default_inertias_cpu is not None
                    else None
                )
                ids_cpu = env_ids.detach().cpu()
                d_cpu = deltas.detach().cpu().squeeze(-1)
                last_ratio_cpu: torch.Tensor | None = None
                for b_id in self._body_ids:
                    base_m = self._default_masses_cpu[ids_cpu, b_id]
                    new_m = (base_m + d_cpu).clamp(min=float(self.min_mass))
                    ratio = new_m / base_m.clamp(min=1e-6)
                    masses[ids_cpu, b_id] = new_m
                    last_ratio_cpu = ratio
                    if inertias is not None and self._default_inertias_cpu is not None:
                        scale_view = ratio.reshape(-1, *([1] * (inertias.ndim - 2)))
                        inertias[ids_cpu, b_id] = self._default_inertias_cpu[ids_cpu, b_id] * scale_view
                robot.root_physx_view.set_masses(masses, ids_cpu)
                if inertias is not None:
                    robot.root_physx_view.set_inertias(inertias, ids_cpu)
                if last_ratio_cpu is not None:
                    self.applied_inertia_scale[env_ids] = last_ratio_cpu.to(env.device).unsqueeze(-1)
                return
            except Exception as exc:
                self._warn_physx_once("set_masses/set_inertias", exc)

        # Mock / fallback tracking with exact proportional inertia scaling
        assert self.mock_base_masses is not None and self.mock_masses is not None
        assert self.mock_base_inertias is not None and self.mock_inertias is not None
        base_m = self.mock_base_masses[env_ids]
        new_m = (base_m + deltas).clamp(min=float(self.min_mass))
        ratio = new_m / base_m.clamp(min=1e-6)
        self.mock_masses[env_ids] = new_m
        self.mock_inertias[env_ids] = self.mock_base_inertias[env_ids] * ratio
        self.applied_inertia_scale[env_ids] = ratio

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0 or self.applied_deltas is None:
            return
        if self.apply_once_at_init and self._initialized_once:
            return
        if (not self.apply_once_at_init) and self.randomize_every_n_resets > 1 and self._reset_counts is not None:
            self._reset_counts[env_ids] += 1
            counts = self._reset_counts[env_ids]
            due_mask = ((counts - 1) % self.randomize_every_n_resets) == 0
            env_ids = env_ids[due_mask]
            if env_ids.numel() == 0:
                return

        lo, hi = self.mass_delta_range
        deltas = lo + (hi - lo) * torch.rand((env_ids.numel(), 1), device=env.device)
        self._apply_deltas(env, env_ids, deltas)
        self._initialized_once = True
        self.apply_count += 1

    def on_disable(self, env: Any) -> None:
        if self.applied_deltas is not None:
            self._saved_deltas = self.applied_deltas.clone()
            self.applied_deltas.zero_()
        if self.applied_inertia_scale is not None:
            self.applied_inertia_scale.fill_(1.0)
        if self.mock_base_masses is not None and self.mock_masses is not None:
            self.mock_masses.copy_(self.mock_base_masses)
        if self.mock_base_inertias is not None and self.mock_inertias is not None:
            self.mock_inertias.copy_(self.mock_base_inertias)
        robot = getattr(env, "_robot", None)
        if robot is not None and self._default_masses_cpu is not None:
            try:
                all_ids = torch.arange(env.num_envs, dtype=torch.long)
                robot.root_physx_view.set_masses(self._default_masses_cpu.clone(), all_ids)
                if self._default_inertias_cpu is not None:
                    robot.root_physx_view.set_inertias(self._default_inertias_cpu.clone(), all_ids)
            except Exception as exc:
                self._warn_physx_once("restore_masses/inertias", exc)

    def on_enable(self, env: Any) -> None:
        if self._saved_deltas is not None and self._initialized_once:
            all_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
            self._apply_deltas(env, all_ids, self._saved_deltas)

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d.update(
            {
                "body_pattern": self.body_pattern,
                "mass_delta_range": list(self.mass_delta_range),
                "apply_once_at_init": bool(self.apply_once_at_init),
                "randomize_every_n_resets": int(self.randomize_every_n_resets),
                "body_ids": list(self._body_ids),
                "apply_count": int(self.apply_count),
            }
        )
        return d


@dataclass
class FrictionDR(DRTerm):
    """Per-env static & dynamic friction randomization (PhysX view when in Isaac Sim, tracked buffer in mock)."""

    static_range: tuple[float, float] = (0.5, 1.2)
    dynamic_range: tuple[float, float] = (0.4, 1.0)
    apply_once_at_init: bool = False
    randomize_every_n_resets: int = 1
    name: str = "friction"
    enabled: bool = True

    def __post_init__(self) -> None:
        self.static_range = (float(self.static_range[0]), float(self.static_range[1]))
        self.dynamic_range = (float(self.dynamic_range[0]), float(self.dynamic_range[1]))
        self.apply_once_at_init = bool(self.apply_once_at_init)
        self.randomize_every_n_resets = max(1, int(self.randomize_every_n_resets))
        self._default_materials_cpu: torch.Tensor | None = None
        self.applied_friction: torch.Tensor | None = None  # [N, 2] (static, dynamic)
        self._saved_friction: torch.Tensor | None = None
        self._reset_counts: torch.Tensor | None = None
        self._initialized_once: bool = False
        self.apply_count: int = 0
        self._warned_physx_ops: set[str] = set()

    def _warn_physx_once(self, op: str, exc: Exception) -> None:
        if op not in self._warned_physx_ops:
            self._warned_physx_ops.add(op)
            print(
                f"[WARN][DR:{self.name}] PhysX '{op}' failed "
                f"({type(exc).__name__}: {exc}); friction randomization may not be active in PhysX."
            )

    def bind(self, env: Any) -> None:
        self.applied_friction = torch.ones((env.num_envs, 2), dtype=torch.float32, device=env.device)
        self._reset_counts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._initialized_once = False
        self.apply_count = 0
        self._warned_physx_ops.clear()
        robot = getattr(env, "_robot", None)
        if robot is not None:
            try:
                self._default_materials_cpu = robot.root_physx_view.get_material_properties().clone().cpu()
            except Exception as exc:
                self._warn_physx_once("get_material_properties", exc)
                self._default_materials_cpu = None

    def _apply_friction(self, env: Any, env_ids: torch.Tensor, s_val: torch.Tensor, d_val: torch.Tensor) -> None:
        assert self.applied_friction is not None
        self.applied_friction[env_ids, 0] = s_val
        self.applied_friction[env_ids, 1] = d_val

        robot = getattr(env, "_robot", None)
        if robot is not None and self._default_materials_cpu is not None:
            try:
                mats = robot.root_physx_view.get_material_properties().clone().cpu()
                ids_cpu = env_ids.detach().cpu()
                mats[ids_cpu, :, 0] = s_val.detach().cpu().unsqueeze(-1)
                mats[ids_cpu, :, 1] = d_val.detach().cpu().unsqueeze(-1)
                robot.root_physx_view.set_material_properties(mats, ids_cpu)
            except Exception as exc:
                self._warn_physx_once("set_material_properties", exc)

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0 or self.applied_friction is None:
            return
        if self.apply_once_at_init and self._initialized_once:
            return
        if (not self.apply_once_at_init) and self.randomize_every_n_resets > 1 and self._reset_counts is not None:
            self._reset_counts[env_ids] += 1
            counts = self._reset_counts[env_ids]
            due_mask = ((counts - 1) % self.randomize_every_n_resets) == 0
            env_ids = env_ids[due_mask]
            if env_ids.numel() == 0:
                return

        m = int(env_ids.numel())
        dev = env.device
        s_lo, s_hi = self.static_range
        d_lo, d_hi = self.dynamic_range
        s_val = s_lo + (s_hi - s_lo) * torch.rand(m, device=dev)
        d_val = (d_lo + (d_hi - d_lo) * torch.rand(m, device=dev)).clamp(max=s_val)
        self._apply_friction(env, env_ids, s_val, d_val)
        self._initialized_once = True
        self.apply_count += 1

    def on_disable(self, env: Any) -> None:
        if self.applied_friction is not None:
            self._saved_friction = self.applied_friction.clone()
            self.applied_friction.fill_(1.0)
        robot = getattr(env, "_robot", None)
        if robot is not None and self._default_materials_cpu is not None:
            try:
                all_ids = torch.arange(env.num_envs, dtype=torch.long)
                robot.root_physx_view.set_material_properties(self._default_materials_cpu.clone(), all_ids)
            except Exception as exc:
                self._warn_physx_once("restore_material_properties", exc)

    def on_enable(self, env: Any) -> None:
        if self._saved_friction is not None and self._initialized_once:
            all_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
            self._apply_friction(env, all_ids, self._saved_friction[:, 0], self._saved_friction[:, 1])

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d.update(
            {
                "static_range": list(self.static_range),
                "dynamic_range": list(self.dynamic_range),
                "apply_once_at_init": bool(self.apply_once_at_init),
                "randomize_every_n_resets": int(self.randomize_every_n_resets),
                "apply_count": int(self.apply_count),
            }
        )
        return d


class DRPipeline:
    """Composable manager of DRTerm plugins attached to a TaskEnv."""

    def __init__(self, terms: Sequence[DRTerm] = (), *, enabled: bool = True, difficulty: float = 1.0) -> None:
        self.terms: list[DRTerm] = list(terms)
        self.enabled: bool = bool(enabled)
        self.difficulty: float = float(difficulty)
        self._by_name: dict[str, DRTerm] = {}
        for t in self.terms:
            if t.name in self._by_name:
                raise ValueError(f"Duplicate DRTerm name '{t.name}' in DRPipeline")
            self._by_name[t.name] = t

    def get(self, name: str) -> DRTerm:
        return self._by_name[name]

    def bind(self, env: Any) -> None:
        for t in self.terms:
            t.bind(env)

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0:
            return
        for t in self.terms:
            if t.enabled:
                t.on_reset(env, env_ids)

    def on_step(self, env: Any, difficulty: float | None = None) -> None:
        if difficulty is not None:
            self.difficulty = float(difficulty)
        if not self.enabled:
            return
        for t in self.terms:
            if t.enabled:
                t.on_step(env, difficulty=self.difficulty)

    def set_enabled(self, enabled: bool, env: Any = None) -> None:
        prev = self.enabled
        self.enabled = bool(enabled)
        if env is not None and prev != self.enabled:
            for t in self.terms:
                if not self.enabled:
                    t.on_disable(env)
                elif t.enabled:
                    t.on_enable(env)

    def set_difficulty(self, difficulty: float) -> None:
        self.difficulty = float(difficulty)

    def apply_param(self, key: str, value: Any) -> None:
        """Apply dotted curriculum param like `difficulty=0.5` or `push_vel.max_vel_xy=0.3`."""
        if key == "difficulty":
            self.set_difficulty(float(value))
            return
        if key == "enabled":
            self.enabled = bool(value)
            return
        if "." in key:
            term_name, attr = key.split(".", 1)
            if term_name in self._by_name:
                self._by_name[term_name].set_param(attr, value)
                return
        # Fallback: broadcast attribute to matching terms
        for t in self.terms:
            if hasattr(t, key):
                t.set_param(key, value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "difficulty": float(self.difficulty),
            "terms": {t.name: t.state_dict() for t in self.terms},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "enabled" in state:
            self.enabled = bool(state["enabled"])
        if "difficulty" in state:
            self.difficulty = float(state["difficulty"])
        terms_sd = state.get("terms") or {}
        for name, tsd in terms_sd.items():
            if name in self._by_name and isinstance(tsd, dict):
                self._by_name[name].load_state_dict(tsd)
