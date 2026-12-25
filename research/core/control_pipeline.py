"""Pluggable Action Mapping (50-100Hz) & Actuator Control Pipeline (500Hz substeps).

Single pure-PyTorch implementation for every control law (PositionPD, VelocityPI,
TorquePassthrough, PassiveElements, motor speed cutoff, 1-step delay DR, torque rate tracking).
Setting `compile_fast=True` wraps the fused 500Hz substep kernel with
`torch.compile(mode="reduce-overhead")` with graceful fallback to eager PyTorch.
"""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from core.robot_spec import PassiveElement, RobotSpec


# ---------------------------------------------------------------------------
# Action Mappers (Policy frequency: 50-100Hz)
# ---------------------------------------------------------------------------

class ActionMapper:
    """Maps policy normalized actions [-1, 1] into actuator target dictionaries."""

    def bind(self, robot_spec: RobotSpec, device: torch.device) -> None:
        self._robot_spec = robot_spec
        self._device = device

    def action_dim(self, robot_spec: RobotSpec) -> int:
        raise NotImplementedError

    def action_columns(self, robot_spec: RobotSpec) -> list[str]:
        raise NotImplementedError

    def map(
        self,
        action: torch.Tensor,
        state: Any,
        robot_spec: RobotSpec,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError


def _resolve_group_indices(robot_spec: RobotSpec, group: str | None) -> list[int]:
    if group is None:
        return list(range(robot_spec.num_joints))
    return robot_spec.group_indices(group)


def _resolve_group_joint_names(robot_spec: RobotSpec, group: str | None) -> list[str]:
    if group is None:
        return robot_spec.all_joint_names()
    return list(robot_spec.get_group(group).joint_names)


def _to_param_tensor(
    val: float | Sequence[float],
    length: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(val, (int, float)):
        return torch.full((length,), float(val), dtype=torch.float32, device=device)
    t = torch.tensor(list(val), dtype=torch.float32, device=device)
    if t.numel() != length:
        raise ValueError(f"Expected scalar or length {length}, got {t.numel()}")
    return t


def _to_float_list(val: float | Sequence[float], length: int) -> list[float]:
    if isinstance(val, (int, float)):
        return [float(val)] * length
    out = [float(v) for v in val]
    if len(out) != length:
        raise ValueError(f"Expected scalar or length {length}, got {len(out)}")
    return out


class JointPositionMapper(ActionMapper):
    """Maps action in [-1, 1] linearly across joint position limits [lower, upper]."""

    def __init__(self, group: str | None = None, scale: float = 1.0) -> None:
        self.group = group
        self.scale = float(scale)
        self._indices: list[int] = []
        self._mid: torch.Tensor | None = None
        self._half: torch.Tensor | None = None

    def bind(self, robot_spec: RobotSpec, device: torch.device) -> None:
        super().bind(robot_spec, device)
        self._indices = _resolve_group_indices(robot_spec, self.group)
        lims = robot_spec.limits_tensor(device)[self._indices]  # [K, 2]
        self._mid = 0.5 * (lims[:, 0] + lims[:, 1])
        self._half = 0.5 * (lims[:, 1] - lims[:, 0]) * self.scale

    def action_dim(self, robot_spec: RobotSpec) -> int:
        return len(_resolve_group_indices(robot_spec, self.group))

    def action_columns(self, robot_spec: RobotSpec) -> list[str]:
        return [f"pos.{n}" for n in _resolve_group_joint_names(robot_spec, self.group)]

    def map(self, action: torch.Tensor, state: Any, robot_spec: RobotSpec) -> dict[str, torch.Tensor]:
        del state
        assert self._mid is not None and self._half is not None
        n = action.shape[0]
        j = robot_spec.num_joints
        pos = torch.zeros((n, j), dtype=torch.float32, device=action.device)
        mask = torch.zeros(j, dtype=torch.bool, device=action.device)
        pos[:, self._indices] = self._mid + self._half * action.clamp(-1.0, 1.0)
        mask[self._indices] = True
        return {"pos_target": pos, "pos_mask": mask}


class PositionResidualMapper(ActionMapper):
    """Maps action to pos_target = nominal + scale * action (clamped to joint limits)."""

    def __init__(
        self,
        group: str | None = None,
        scale: float | Sequence[float] = 0.5,
        nominal: Sequence[float] | None = None,
        clip_to_limits: bool = True,
    ) -> None:
        self.group = group
        self.scale = scale
        self.nominal = list(nominal) if nominal is not None else None
        self.clip_to_limits = bool(clip_to_limits)
        self._indices: list[int] = []
        self._nom_t: torch.Tensor | None = None
        self._scale_t: torch.Tensor | None = None
        self._lo: torch.Tensor | None = None
        self._hi: torch.Tensor | None = None

    def bind(self, robot_spec: RobotSpec, device: torch.device) -> None:
        super().bind(robot_spec, device)
        self._indices = _resolve_group_indices(robot_spec, self.group)
        k = len(self._indices)
        if self.nominal is not None:
            self._nom_t = _to_param_tensor(self.nominal, k, device)
        else:
            self._nom_t = robot_spec.default_joint_pos_tensor(device)[self._indices]
        self._scale_t = _to_param_tensor(self.scale, k, device)
        lims = robot_spec.limits_tensor(device)[self._indices]
        self._lo = lims[:, 0]
        self._hi = lims[:, 1]

    def action_dim(self, robot_spec: RobotSpec) -> int:
        return len(_resolve_group_indices(robot_spec, self.group))

    def action_columns(self, robot_spec: RobotSpec) -> list[str]:
        return [f"pos_res.{n}" for n in _resolve_group_joint_names(robot_spec, self.group)]

    def map(self, action: torch.Tensor, state: Any, robot_spec: RobotSpec) -> dict[str, torch.Tensor]:
        del state
        assert self._nom_t is not None and self._scale_t is not None
        assert self._lo is not None and self._hi is not None
        n = action.shape[0]
        j = robot_spec.num_joints
        pos = torch.zeros((n, j), dtype=torch.float32, device=action.device)
        mask = torch.zeros(j, dtype=torch.bool, device=action.device)
        tgt = self._nom_t + self._scale_t * action.clamp(-1.0, 1.0)
        if self.clip_to_limits:
            tgt = torch.clamp(tgt, self._lo, self._hi)
        pos[:, self._indices] = tgt
        mask[self._indices] = True
        return {"pos_target": pos, "pos_mask": mask}


class PolarIKMapper(ActionMapper):
    """Maps virtual leg polar actions (angle, length) per leg to (hip, knee) joint positions.

    Expects `group` joints arranged in (hip, knee) pairs (e.g. 2 joints for 1 leg or 4 joints
    for L/R legs: `[leg_L_hip, leg_L_knee, leg_R_hip, leg_R_knee]`), or a custom `ik_fn`.
    """

    def __init__(
        self,
        group: str,
        l1: float = 0.22,
        l2: float = 0.22,
        angle_range: tuple[float, float] = (-0.6, 0.6),
        length_range: tuple[float, float] = (0.16, 0.38),
        knee_sign: float = 1.0,
        ik_fn: Callable[[torch.Tensor, Any, RobotSpec], torch.Tensor] | None = None,
    ) -> None:
        self.group = group
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.angle_range = (float(angle_range[0]), float(angle_range[1]))
        self.length_range = (float(length_range[0]), float(length_range[1]))
        self.knee_sign = float(knee_sign)
        self.ik_fn = ik_fn
        self._indices: list[int] = []
        self._lo: torch.Tensor | None = None
        self._hi: torch.Tensor | None = None

    def bind(self, robot_spec: RobotSpec, device: torch.device) -> None:
        super().bind(robot_spec, device)
        self._indices = _resolve_group_indices(robot_spec, self.group)
        if self.ik_fn is None and len(self._indices) % 2 != 0:
            raise ValueError(
                f"PolarIKMapper on group '{self.group}' requires even number of joints (hip/knee pairs), "
                f"got {len(self._indices)}"
            )
        lims = robot_spec.limits_tensor(device)[self._indices]
        self._lo = lims[:, 0]
        self._hi = lims[:, 1]

    def action_dim(self, robot_spec: RobotSpec) -> int:
        return len(_resolve_group_indices(robot_spec, self.group))

    def action_columns(self, robot_spec: RobotSpec) -> list[str]:
        num_legs = len(_resolve_group_indices(robot_spec, self.group)) // 2
        cols: list[str] = []
        for i in range(num_legs):
            cols.extend([f"polar.{self.group}_leg{i}_angle", f"polar.{self.group}_leg{i}_length"])
        return cols if cols else [f"polar.{n}" for n in _resolve_group_joint_names(robot_spec, self.group)]

    def map(self, action: torch.Tensor, state: Any, robot_spec: RobotSpec) -> dict[str, torch.Tensor]:
        assert self._lo is not None and self._hi is not None
        n = action.shape[0]
        j = robot_spec.num_joints
        pos = torch.zeros((n, j), dtype=torch.float32, device=action.device)
        mask = torch.zeros(j, dtype=torch.bool, device=action.device)

        act = action.clamp(-1.0, 1.0)
        if self.ik_fn is not None:
            q_group = self.ik_fn(act, state, robot_spec)
        else:
            num_legs = len(self._indices) // 2
            pairs = act.reshape(n, num_legs, 2)
            a_mid = 0.5 * (self.angle_range[0] + self.angle_range[1])
            a_half = 0.5 * (self.angle_range[1] - self.angle_range[0])
            l_mid = 0.5 * (self.length_range[0] + self.length_range[1])
            l_half = 0.5 * (self.length_range[1] - self.length_range[0])

            theta = a_mid + a_half * pairs[..., 0]
            length = (l_mid + l_half * pairs[..., 1]).clamp(
                min=abs(self.l1 - self.l2) + 1e-4,
                max=(self.l1 + self.l2) - 1e-4,
            )
            # Law of cosines for 2-link planar leg
            cos_knee = ((length * length - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)).clamp(
                -1.0 + 1e-6, 1.0 - 1e-6
            )
            q_knee = self.knee_sign * torch.acos(cos_knee)
            cos_alpha = (
                (length * length + self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * length)
            ).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            alpha = torch.acos(cos_alpha)
            q_hip = theta - self.knee_sign * alpha
            q_group = torch.stack([q_hip, q_knee], dim=-1).reshape(n, num_legs * 2)

        q_group = torch.clamp(q_group, self._lo, self._hi)
        pos[:, self._indices] = q_group
        mask[self._indices] = True
        return {"pos_target": pos, "pos_mask": mask}


class VelocityTargetMapper(ActionMapper):
    """Maps action in [-1, 1] to joint velocity targets scaled by max_vel."""

    def __init__(
        self,
        group: str | None = None,
        scale: float = 1.0,
        max_vel: float | Sequence[float] | None = None,
    ) -> None:
        self.group = group
        self.scale = float(scale)
        self.max_vel = max_vel
        self._indices: list[int] = []
        self._vmax: torch.Tensor | None = None

    def bind(self, robot_spec: RobotSpec, device: torch.device) -> None:
        super().bind(robot_spec, device)
        self._indices = _resolve_group_indices(robot_spec, self.group)
        if self.max_vel is not None:
            self._vmax = _to_param_tensor(self.max_vel, len(self._indices), device) * self.scale
        else:
            self._vmax = robot_spec.max_vel_tensor(device)[self._indices] * self.scale

    def action_dim(self, robot_spec: RobotSpec) -> int:
        return len(_resolve_group_indices(robot_spec, self.group))

    def action_columns(self, robot_spec: RobotSpec) -> list[str]:
        return [f"vel.{n}" for n in _resolve_group_joint_names(robot_spec, self.group)]

    def map(self, action: torch.Tensor, state: Any, robot_spec: RobotSpec) -> dict[str, torch.Tensor]:
        del state
        assert self._vmax is not None
        n = action.shape[0]
        j = robot_spec.num_joints
        vel = torch.zeros((n, j), dtype=torch.float32, device=action.device)
        mask = torch.zeros(j, dtype=torch.bool, device=action.device)
        vel[:, self._indices] = self._vmax * action.clamp(-1.0, 1.0)
        mask[self._indices] = True
        return {"vel_target": vel, "vel_mask": mask}


class DirectTorqueMapper(ActionMapper):
    """Maps action in [-1, 1] directly to joint torque targets scaled by max_torque."""

    def __init__(
        self,
        group: str | None = None,
        scale: float = 1.0,
        max_torque: float | Sequence[float] | None = None,
    ) -> None:
        self.group = group
        self.scale = float(scale)
        self.max_torque = max_torque
        self._indices: list[int] = []
        self._tmax: torch.Tensor | None = None

    def bind(self, robot_spec: RobotSpec, device: torch.device) -> None:
        super().bind(robot_spec, device)
        self._indices = _resolve_group_indices(robot_spec, self.group)
        if self.max_torque is not None:
            self._tmax = _to_param_tensor(self.max_torque, len(self._indices), device) * self.scale
        else:
            self._tmax = robot_spec.max_torque_tensor(device)[self._indices] * self.scale

    def action_dim(self, robot_spec: RobotSpec) -> int:
        return len(_resolve_group_indices(robot_spec, self.group))

    def action_columns(self, robot_spec: RobotSpec) -> list[str]:
        return [f"torque.{n}" for n in _resolve_group_joint_names(robot_spec, self.group)]

    def map(self, action: torch.Tensor, state: Any, robot_spec: RobotSpec) -> dict[str, torch.Tensor]:
        del state
        assert self._tmax is not None
        n = action.shape[0]
        j = robot_spec.num_joints
        tau = torch.zeros((n, j), dtype=torch.float32, device=action.device)
        mask = torch.zeros(j, dtype=torch.bool, device=action.device)
        tau[:, self._indices] = self._tmax * action.clamp(-1.0, 1.0)
        mask[self._indices] = True
        return {"torque_target": tau, "torque_mask": mask}


class CompositeActionMapper(ActionMapper):
    """Composes multiple per-group ActionMappers for arbitrary robot morphologies."""

    def __init__(self, mappers: Sequence[ActionMapper]) -> None:
        if not mappers:
            raise ValueError("CompositeActionMapper requires at least one child mapper")
        self.mappers: list[ActionMapper] = list(mappers)
        self._slices: list[slice] = []

    def bind(self, robot_spec: RobotSpec, device: torch.device) -> None:
        super().bind(robot_spec, device)
        self._slices = []
        cursor = 0
        for m in self.mappers:
            m.bind(robot_spec, device)
            d = m.action_dim(robot_spec)
            self._slices.append(slice(cursor, cursor + d))
            cursor += d

    def action_dim(self, robot_spec: RobotSpec) -> int:
        return sum(m.action_dim(robot_spec) for m in self.mappers)

    def action_columns(self, robot_spec: RobotSpec) -> list[str]:
        cols: list[str] = []
        for m in self.mappers:
            cols.extend(m.action_columns(robot_spec))
        return cols

    def map(self, action: torch.Tensor, state: Any, robot_spec: RobotSpec) -> dict[str, torch.Tensor]:
        n = action.shape[0]
        j = robot_spec.num_joints
        dev = action.device
        pos_target = torch.zeros((n, j), dtype=torch.float32, device=dev)
        vel_target = torch.zeros((n, j), dtype=torch.float32, device=dev)
        torque_target = torch.zeros((n, j), dtype=torch.float32, device=dev)

        for m, sl in zip(self.mappers, self._slices):
            sub = m.map(action[:, sl], state, robot_spec)
            if "pos_target" in sub:
                pos_target = pos_target + sub["pos_target"]
            if "vel_target" in sub:
                vel_target = vel_target + sub["vel_target"]
            if "torque_target" in sub:
                torque_target = torque_target + sub["torque_target"]

        return {
            "pos_target": pos_target,
            "vel_target": vel_target,
            "torque_target": torque_target,
        }


# ---------------------------------------------------------------------------
# Actuator Controllers (Physics substep frequency: ~500Hz)
# ---------------------------------------------------------------------------

class ActuatorController:
    """Base actuator control law for a joint group (or all joints if group=None)."""

    group: str | None = None
    effort_limit: float | Sequence[float] | None = None

    def resolve_indices(self, robot_spec: RobotSpec) -> list[int]:
        return _resolve_group_indices(robot_spec, self.group)


@dataclass
class PositionPD(ActuatorController):
    """Joint-space PD controller: tau = kp * (q_des - q) - kd * qd."""

    group: str | None = None
    kp: float | Sequence[float] = 40.0
    kd: float | Sequence[float] = 1.5
    effort_limit: float | Sequence[float] | None = None


@dataclass
class VelocityPI(ActuatorController):
    """Joint-space velocity PI controller: tau = kv * (qd_des - qd) + ki * int(qd_des - qd)."""

    group: str | None = None
    kv: float | Sequence[float] = 1.0
    ki: float | Sequence[float] = 0.0
    effort_limit: float | Sequence[float] | None = None
    integral_limit: float = 5.0


@dataclass
class TorquePassthrough(ActuatorController):
    """Direct torque passthrough with effort limiting."""

    group: str | None = None
    effort_limit: float | Sequence[float] | None = None


@dataclass
class CompositeController(ActuatorController):
    """Combines per-group controllers, passive elements, speed cutoff, and delay DR."""

    controllers: list[ActuatorController] = field(default_factory=list)
    passive_elements: list[PassiveElement] = field(default_factory=list)
    max_speed_cutoff: bool = True
    delay_prob: float = 0.0


# ---------------------------------------------------------------------------
# Pure-PyTorch Fused 500Hz Substep Kernel (torch.compile compatible!)
# ---------------------------------------------------------------------------

def _substep_kernel(
    pos_target: torch.Tensor,
    vel_target: torch.Tensor,
    torque_target: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    vel_integral: torch.Tensor,
    kp: torch.Tensor,
    kd: torch.Tensor,
    kv: torch.Tensor,
    ki: torch.Tensor,
    kp_scale: torch.Tensor,
    kd_scale: torch.Tensor,
    strength: torch.Tensor,
    int_limit: torch.Tensor,
    pos_mask: torch.Tensor,
    vel_mask: torch.Tensor,
    tau_mask: torch.Tensor,
    effort_limit: torch.Tensor,
    max_vel: torch.Tensor,
    dt: float,
    enable_speed_cutoff: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure tensor substep kernel with zero Python side effects (CUDA Graph / torch.compile safe)."""
    # Position PD branch (per-env kp/kd DR scaling)
    tau_pd = (kp * kp_scale) * (pos_target - joint_pos) - (kd * kd_scale) * joint_vel

    # Velocity PI branch (per-env gain scaling)
    vel_err = vel_target - joint_vel
    new_integral = (vel_integral + vel_err * dt).clamp(-int_limit, int_limit)
    new_integral = new_integral * vel_mask
    tau_pi = (kv * kp_scale) * vel_err + (ki * kd_scale) * new_integral

    # Combine active controller modes per joint and apply actuator strength scaling
    tau = (tau_pd * pos_mask + tau_pi * vel_mask + torque_target * tau_mask) * strength
    eff_lim = effort_limit * strength

    # Motor back-EMF speed cutoff envelope: linearly tapers torque in direction of velocity
    # when |qd| exceeds 0.85 * max_vel, reaching 0 available aiding torque at max_vel.
    if enable_speed_cutoff:
        vmax = max_vel.clamp(min=1e-4)
        speed_ratio = joint_vel.abs() / vmax
        # Available torque scale in the direction of velocity: 1.0 up to 0.85*vmax, 0.0 at 1.0*vmax
        aiding_scale = ((1.0 - speed_ratio) / 0.15).clamp(0.0, 1.0)
        aiding = (tau * joint_vel) > 0.0
        pos_lim = torch.where(joint_vel > 0.0, eff_lim * aiding_scale, eff_lim)
        neg_lim = torch.where(joint_vel < 0.0, -eff_lim * aiding_scale, -eff_lim)
        tau_cut = torch.clamp(tau, min=neg_lim, max=pos_lim)
        tau = torch.where(aiding, tau_cut, tau)

    # Final motor effort limit clamp
    tau = torch.clamp(tau, min=-eff_lim, max=eff_lim)
    return tau, new_integral


# ---------------------------------------------------------------------------
# ControlPipeline
# ---------------------------------------------------------------------------

class ControlPipeline:
    """Unified ActionMapper (50Hz) + ActuatorController (500Hz) pipeline with optional torch.compile."""

    def __init__(
        self,
        mapper: ActionMapper,
        controller: ActuatorController,
        *,
        compile_fast: bool = False,
        delay_prob: float | None = None,
        max_speed_cutoff: bool | None = None,
        passive_elements: Sequence[PassiveElement] | None = None,
    ) -> None:
        self.mapper = mapper
        self.controller = controller
        self.compile_fast = bool(compile_fast)
        self.compiled_active: bool = False
        self.compile_backend: str = "eager"

        if isinstance(controller, CompositeController):
            self.delay_prob = float(controller.delay_prob if delay_prob is None else delay_prob)
            self.max_speed_cutoff = bool(
                controller.max_speed_cutoff if max_speed_cutoff is None else max_speed_cutoff
            )
            self._extra_passives = list(controller.passive_elements)
        else:
            self.delay_prob = float(0.0 if delay_prob is None else delay_prob)
            self.max_speed_cutoff = bool(True if max_speed_cutoff is None else max_speed_cutoff)
            self._extra_passives = []

        if passive_elements is not None:
            self._extra_passives.extend(passive_elements)

        self._bound = False
        self._robot_spec: RobotSpec | None = None
        self._device: torch.device = torch.device("cpu")
        self._num_envs: int = 0
        self._kernel: Callable = _substep_kernel

        # Precomputed per-joint tensors [1, J]
        self._kp: torch.Tensor | None = None
        self._kd: torch.Tensor | None = None
        self._kv: torch.Tensor | None = None
        self._ki: torch.Tensor | None = None
        self._int_limit: torch.Tensor | None = None
        self._pos_mask: torch.Tensor | None = None
        self._vel_mask: torch.Tensor | None = None
        self._tau_mask: torch.Tensor | None = None
        self._effort_limit: torch.Tensor | None = None
        self._max_vel: torch.Tensor | None = None
        self._passive_specs: list[tuple[PassiveElement, list[int]]] = []

        # Runtime GPU buffers
        self._kp_scale: torch.Tensor | None = None
        self._kd_scale: torch.Tensor | None = None
        self._strength: torch.Tensor | None = None
        self._delay_active_mask: torch.Tensor | None = None
        self._vel_integral: torch.Tensor | None = None
        self.raw_action: torch.Tensor | None = None
        self.prev_action: torch.Tensor | None = None
        self.prev_prev_action: torch.Tensor | None = None
        self.applied_targets: dict[str, torch.Tensor] = {}
        self._prev_targets: dict[str, torch.Tensor] = {}
        self.motor_torque: torch.Tensor | None = None
        self._prev_torque: torch.Tensor | None = None
        self.torque_rate: torch.Tensor | None = None

    @property
    def action_dim(self) -> int:
        if self._robot_spec is None:
            raise RuntimeError("ControlPipeline must be bound before querying action_dim")
        return self.mapper.action_dim(self._robot_spec)

    def action_schema(self, robot_spec: RobotSpec | None = None) -> dict[str, Any]:
        spec = robot_spec or self._robot_spec
        if spec is None:
            raise RuntimeError("RobotSpec required to build action_schema")
        cols = self.mapper.action_columns(spec)
        return {
            "dim": len(cols),
            "columns": cols,
            "mapper": self.mapper.__class__.__name__,
            "controller": self.controller.__class__.__name__,
            "compile_fast": self.compile_fast,
            "compiled_active": self.compiled_active,
            "compile_backend": self.compile_backend,
        }

    def describe_control(self, robot_spec: RobotSpec | None = None) -> dict[str, Any]:
        """Return structured per-group mapper + actuator controller spec for schema-driven Sim2Sim & eval."""
        spec = robot_spec or self._robot_spec
        if spec is None:
            raise RuntimeError("RobotSpec required to call describe_control()")

        j = spec.num_joints
        kp_arr = [0.0] * j
        kd_arr = [0.0] * j
        kv_arr = [0.0] * j
        ki_arr = [0.0] * j
        int_lim_arr = [5.0] * j
        eff_arr: list[float] = []
        def_pos_all: list[float] = []
        max_vel_all: list[float] = []
        max_tau_all: list[float] = []
        for g in spec.joint_groups:
            eff_arr.extend(g.max_torque_tuple())
            def_pos_all.extend(g.default_pos_tuple())
            max_vel_all.extend(g.max_vel_tuple())
            max_tau_all.extend(g.max_torque_tuple())
        mode_arr = ["none"] * j

        ctrl_list = (
            self.controller.controllers
            if isinstance(self.controller, CompositeController)
            else [self.controller]
        )
        for ctrl in ctrl_list:
            ids = ctrl.resolve_indices(spec)
            k = len(ids)
            if ctrl.effort_limit is not None:
                vals = _to_float_list(ctrl.effort_limit, k)
                for idx, v in zip(ids, vals):
                    eff_arr[idx] = v
            if isinstance(ctrl, PositionPD):
                kps = _to_float_list(ctrl.kp, k)
                kds = _to_float_list(ctrl.kd, k)
                for idx, kp_v, kd_v in zip(ids, kps, kds):
                    kp_arr[idx] = kp_v
                    kd_arr[idx] = kd_v
                    mode_arr[idx] = "position_pd"
            elif isinstance(ctrl, VelocityPI):
                kvs = _to_float_list(ctrl.kv, k)
                kis = _to_float_list(ctrl.ki, k)
                for idx, kv_v, ki_v in zip(ids, kvs, kis):
                    kv_arr[idx] = kv_v
                    ki_arr[idx] = ki_v
                    int_lim_arr[idx] = float(ctrl.integral_limit)
                    mode_arr[idx] = "velocity_pi"
            elif isinstance(ctrl, TorquePassthrough):
                for idx in ids:
                    mode_arr[idx] = "direct_torque"

        # Map child mappers to joint indices and action indices
        child_mappers = (
            list(self.mapper.mappers)
            if isinstance(self.mapper, CompositeActionMapper)
            else [self.mapper]
        )
        joint_action_idx: dict[int, int] = {}
        joint_mapper_info: dict[int, tuple[str, dict[str, Any]]] = {}
        act_cursor = 0
        for m in child_mappers:
            d = m.action_dim(spec)
            m_indices = _resolve_group_indices(spec, getattr(m, "group", None))
            m_type = "custom"
            m_params: dict[str, Any] = {}
            if isinstance(m, PositionResidualMapper):
                m_type = "position_residual"
                scale_list = _to_float_list(m.scale, len(m_indices))
                nom_list = (
                    _to_float_list(m.nominal, len(m_indices))
                    if m.nominal is not None
                    else [def_pos_all[i] for i in m_indices]
                )
                m_params = {
                    "scale": scale_list,
                    "nominal": nom_list,
                    "clip_to_limits": bool(m.clip_to_limits),
                }
            elif isinstance(m, JointPositionMapper):
                m_type = "joint_position"
                m_params = {"scale": float(m.scale)}
            elif isinstance(m, PolarIKMapper):
                m_type = "polar_ik"
                m_params = {
                    "l1": float(m.l1),
                    "l2": float(m.l2),
                    "angle_range": [float(m.angle_range[0]), float(m.angle_range[1])],
                    "length_range": [float(m.length_range[0]), float(m.length_range[1])],
                    "knee_sign": float(m.knee_sign),
                }
            elif isinstance(m, VelocityTargetMapper):
                m_type = "velocity_target"
                vmax = (
                    _to_float_list(m.max_vel, len(m_indices))
                    if m.max_vel is not None
                    else [max_vel_all[i] for i in m_indices]
                )
                m_params = {
                    "scale": float(m.scale),
                    "max_vel": vmax,
                }
            elif isinstance(m, DirectTorqueMapper):
                m_type = "direct_torque"
                tmax = (
                    _to_float_list(m.max_torque, len(m_indices))
                    if m.max_torque is not None
                    else [max_tau_all[i] for i in m_indices]
                )
                m_params = {
                    "scale": float(m.scale),
                    "max_torque": tmax,
                }

            for local_i, j_idx in enumerate(m_indices):
                if local_i < d:
                    joint_action_idx[j_idx] = act_cursor + local_i
                joint_mapper_info[j_idx] = (m_type, m_params)
            act_cursor += d

        groups_out: list[dict[str, Any]] = []
        for g in spec.joint_groups:
            j_ids = spec.group_indices(g.name)
            g_modes = [mode_arr[i] for i in j_ids]
            # Primary control mode for group
            non_none_modes = [m for m in g_modes if m != "none"]
            ctrl_mode = non_none_modes[0] if non_none_modes else "none"
            m_info = joint_mapper_info.get(j_ids[0]) if j_ids else None
            mapper_type = m_info[0] if m_info is not None else "none"
            mapper_params = dict(m_info[1]) if m_info is not None else {}
            act_ids = [joint_action_idx[i] for i in j_ids if i in joint_action_idx]

            groups_out.append(
                {
                    "name": g.name,
                    "joint_names": list(g.joint_names),
                    "joint_indices": list(j_ids),
                    "action_indices": act_ids,
                    "mapper_type": mapper_type,
                    "mapper_params": mapper_params,
                    "control_mode": ctrl_mode,
                    "kp": [kp_arr[i] for i in j_ids],
                    "kd": [kd_arr[i] for i in j_ids],
                    "kv": [kv_arr[i] for i in j_ids],
                    "ki": [ki_arr[i] for i in j_ids],
                    "integral_limit": [int_lim_arr[i] for i in j_ids],
                    "effort_limit": [eff_arr[i] for i in j_ids],
                    "offsets": list(g.offsets_tuple()),
                    "limits": [list(p) for p in g.limits_tuple()],
                    "max_vel": list(g.max_vel_tuple()),
                    "max_torque": list(g.max_torque_tuple()),
                    "default_pos": list(g.default_pos_tuple()),
                }
            )

        all_passives: list[dict[str, Any]] = []
        seen_p: set[str] = set()
        for p in list(spec.passive_elements) + list(self._extra_passives):
            if p.name not in seen_p:
                all_passives.append(p.to_dict())
                seen_p.add(p.name)

        cols = self.mapper.action_columns(spec)
        return {
            "action_dim": len(cols),
            "action_columns": cols,
            "all_joint_names": spec.all_joint_names(),
            "sim_dt": float(spec.sim_dt),
            "decimation": int(spec.decimation),
            "step_dt": float(spec.step_dt),
            "max_speed_cutoff": bool(self.max_speed_cutoff),
            "delay_prob": float(self.delay_prob),
            "passive_elements": all_passives,
            "groups": groups_out,
        }

    def set_gain_scales(
        self,
        env_ids: torch.Tensor | None,
        kp: float | torch.Tensor | None = None,
        kd: float | torch.Tensor | None = None,
        strength: float | torch.Tensor | None = None,
    ) -> None:
        """Set per-env kp/kd/strength scale factors [N, 1] (used by ControlGainDR & eval_mode)."""
        if not self._bound:
            raise RuntimeError("ControlPipeline.set_gain_scales called before bind()")
        assert self._kp_scale is not None and self._kd_scale is not None and self._strength is not None

        def _assign(buf: torch.Tensor, val: float | torch.Tensor | None) -> None:
            if val is None:
                return
            if isinstance(val, (int, float)):
                if env_ids is None:
                    buf.fill_(float(val))
                else:
                    buf[env_ids] = float(val)
                return
            t = val.to(device=buf.device, dtype=buf.dtype)
            if t.ndim == 1:
                t = t.unsqueeze(-1)
            if env_ids is None:
                buf.copy_(t)
            else:
                buf[env_ids] = t

        _assign(self._kp_scale, kp)
        _assign(self._kd_scale, kd)
        _assign(self._strength, strength)

    def reset_gain_scales(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset per-env kp/kd/strength scales to 1.0."""
        self.set_gain_scales(env_ids, kp=1.0, kd=1.0, strength=1.0)

    def get_gain_scales(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._kp_scale is not None and self._kd_scale is not None and self._strength is not None
        return self._kp_scale.clone(), self._kd_scale.clone(), self._strength.clone()

    def bind(self, robot_spec: RobotSpec, num_envs: int, device: str | torch.device) -> None:
        self._robot_spec = robot_spec
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        j = robot_spec.num_joints

        self.mapper.bind(robot_spec, self._device)
        a_dim = self.mapper.action_dim(robot_spec)

        kp = torch.zeros(j, dtype=torch.float32, device=self._device)
        kd = torch.zeros(j, dtype=torch.float32, device=self._device)
        kv = torch.zeros(j, dtype=torch.float32, device=self._device)
        ki = torch.zeros(j, dtype=torch.float32, device=self._device)
        int_limit = torch.full((j,), 5.0, dtype=torch.float32, device=self._device)
        pos_mask = torch.zeros(j, dtype=torch.float32, device=self._device)
        vel_mask = torch.zeros(j, dtype=torch.float32, device=self._device)
        tau_mask = torch.zeros(j, dtype=torch.float32, device=self._device)
        effort_limit = robot_spec.max_torque_tensor(self._device).clone()
        max_vel = robot_spec.max_vel_tensor(self._device).clone()

        ctrl_list = (
            self.controller.controllers
            if isinstance(self.controller, CompositeController)
            else [self.controller]
        )
        for ctrl in ctrl_list:
            ids = ctrl.resolve_indices(robot_spec)
            k = len(ids)
            if ctrl.effort_limit is not None:
                effort_limit[ids] = _to_param_tensor(ctrl.effort_limit, k, self._device)
            if isinstance(ctrl, PositionPD):
                kp[ids] = _to_param_tensor(ctrl.kp, k, self._device)
                kd[ids] = _to_param_tensor(ctrl.kd, k, self._device)
                pos_mask[ids] = 1.0
            elif isinstance(ctrl, VelocityPI):
                kv[ids] = _to_param_tensor(ctrl.kv, k, self._device)
                ki[ids] = _to_param_tensor(ctrl.ki, k, self._device)
                int_limit[ids] = float(ctrl.integral_limit)
                vel_mask[ids] = 1.0
            elif isinstance(ctrl, TorquePassthrough):
                tau_mask[ids] = 1.0
            else:
                raise TypeError(f"Unsupported ActuatorController type: {type(ctrl)}")

        self._kp = kp.unsqueeze(0)
        self._kd = kd.unsqueeze(0)
        self._kv = kv.unsqueeze(0)
        self._ki = ki.unsqueeze(0)
        self._int_limit = int_limit.unsqueeze(0)
        self._pos_mask = pos_mask.unsqueeze(0)
        self._vel_mask = vel_mask.unsqueeze(0)
        self._tau_mask = tau_mask.unsqueeze(0)
        self._effort_limit = effort_limit.unsqueeze(0)
        self._max_vel = max_vel.unsqueeze(0)

        # Combine passive elements from RobotSpec and controller (deduplicated by name)
        all_passives: list[PassiveElement] = []
        seen_p: set[str] = set()
        for p in list(robot_spec.passive_elements) + list(self._extra_passives):
            if p.name not in seen_p:
                all_passives.append(p)
                seen_p.add(p.name)
        self._passive_specs = [(p, p.resolve_indices(robot_spec)) for p in all_passives]

        # Runtime state buffers
        self._kp_scale = torch.ones((self._num_envs, 1), dtype=torch.float32, device=self._device)
        self._kd_scale = torch.ones((self._num_envs, 1), dtype=torch.float32, device=self._device)
        self._strength = torch.ones((self._num_envs, 1), dtype=torch.float32, device=self._device)
        self._delay_active_mask = torch.zeros((self._num_envs, 1), dtype=torch.bool, device=self._device)
        self._vel_integral = torch.zeros((self._num_envs, j), dtype=torch.float32, device=self._device)
        self.raw_action = torch.zeros((self._num_envs, a_dim), dtype=torch.float32, device=self._device)
        self.prev_action = torch.zeros((self._num_envs, a_dim), dtype=torch.float32, device=self._device)
        self.prev_prev_action = torch.zeros((self._num_envs, a_dim), dtype=torch.float32, device=self._device)
        self.motor_torque = torch.zeros((self._num_envs, j), dtype=torch.float32, device=self._device)
        self._prev_torque = torch.zeros((self._num_envs, j), dtype=torch.float32, device=self._device)
        self.torque_rate = torch.zeros((self._num_envs, j), dtype=torch.float32, device=self._device)

        zeros_j = lambda: torch.zeros((self._num_envs, j), dtype=torch.float32, device=self._device)
        self.applied_targets = {
            "pos_target": robot_spec.default_joint_pos_tensor(self._device).unsqueeze(0).expand(self._num_envs, j).clone(),
            "vel_target": zeros_j(),
            "torque_target": zeros_j(),
        }
        self._prev_targets = {k: v.clone() for k, v in self.applied_targets.items()}

        # Optional fused substep compilation:
        # 1) torch.compile(mode="reduce-overhead") when a C compiler is available for Inductor
        # 2) torch.jit.script (NvFuser / TorchScript C++ CUDA fusion — 4x+ speedup without gcc)
        # 3) Graceful fallback to eager PyTorch
        self._kernel = _substep_kernel
        self.compiled_active = False
        self.compile_backend = "eager"
        if self.compile_fast:
            cc = os.environ.get("CC")
            has_cc = bool(
                (cc and shutil.which(cc))
                or shutil.which("gcc")
                or shutil.which("cc")
                or shutil.which("clang")
            )
            if has_cc and hasattr(torch, "compile"):
                try:
                    self._kernel = torch.compile(_substep_kernel, mode="reduce-overhead")
                    self.compiled_active = True
                    self.compile_backend = "torch.compile"
                except Exception as exc:
                    print(f"[WARN] ControlPipeline torch.compile failed ({exc}); trying torch.jit.script.")
            if not self.compiled_active:
                try:
                    self._kernel = torch.jit.script(_substep_kernel)
                    self.compiled_active = True
                    self.compile_backend = "torch.jit.script"
                except Exception as exc:
                    print(f"[WARN] ControlPipeline torch.jit.script failed ({exc}); falling back to eager PyTorch.")
                    self._kernel = _substep_kernel
                    self.compiled_active = False
                    self.compile_backend = "eager"

        self._bound = True

    def reset(self, env_ids: torch.Tensor) -> None:
        if not self._bound or env_ids.numel() == 0:
            return
        assert self._robot_spec is not None
        assert self._vel_integral is not None and self.raw_action is not None
        assert self.prev_action is not None and self.prev_prev_action is not None
        assert self.motor_torque is not None and self._prev_torque is not None and self.torque_rate is not None

        self._vel_integral[env_ids] = 0.0
        if self._delay_active_mask is not None:
            self._delay_active_mask[env_ids] = False
        self.raw_action[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        self.prev_prev_action[env_ids] = 0.0
        self.motor_torque[env_ids] = 0.0
        self._prev_torque[env_ids] = 0.0
        self.torque_rate[env_ids] = 0.0

        def_pos = self._robot_spec.default_joint_pos_tensor(self._device)
        self.applied_targets["pos_target"][env_ids] = def_pos
        self.applied_targets["vel_target"][env_ids] = 0.0
        self.applied_targets["torque_target"][env_ids] = 0.0
        for k in ("pos_target", "vel_target", "torque_target"):
            self._prev_targets[k][env_ids] = self.applied_targets[k][env_ids]

    def prepare(self, raw_action: torch.Tensor, state: Any) -> dict[str, torch.Tensor]:
        """Called once per policy step (50-100Hz): maps actions and applies optional 1-step delay DR."""
        if not self._bound:
            raise RuntimeError("ControlPipeline.prepare called before bind()")
        assert self._robot_spec is not None
        assert self.raw_action is not None and self.prev_action is not None and self.prev_prev_action is not None

        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(self.raw_action)
        self.raw_action.copy_(raw_action)

        mapped = self.mapper.map(raw_action, state, self._robot_spec)
        j = self._robot_spec.num_joints
        new_targets = {
            "pos_target": mapped.get("pos_target", torch.zeros((self._num_envs, j), device=self._device)),
            "vel_target": mapped.get("vel_target", torch.zeros((self._num_envs, j), device=self._device)),
            "torque_target": mapped.get("torque_target", torch.zeros((self._num_envs, j), device=self._device)),
        }

        if self.delay_prob > 0.0:
            delayed = (torch.rand((self._num_envs, 1), device=self._device) < self.delay_prob)
            if self._delay_active_mask is not None:
                self._delay_active_mask.copy_(delayed)
            for k in ("pos_target", "vel_target", "torque_target"):
                chosen = torch.where(delayed, self._prev_targets[k], new_targets[k])
                self._prev_targets[k].copy_(new_targets[k])
                self.applied_targets[k].copy_(chosen)
        else:
            if self._delay_active_mask is not None:
                self._delay_active_mask.zero_()
            for k in ("pos_target", "vel_target", "torque_target"):
                self._prev_targets[k].copy_(new_targets[k])
                self.applied_targets[k].copy_(new_targets[k])

        return self.applied_targets

    def substep(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor, dt: float) -> torch.Tensor:
        """Called every physics substep (~500Hz): returns total joint torque [N, J]."""
        if not self._bound:
            raise RuntimeError("ControlPipeline.substep called before bind()")
        assert self._vel_integral is not None
        assert self._kp is not None and self._kd is not None and self._kv is not None and self._ki is not None
        assert self._kp_scale is not None and self._kd_scale is not None and self._strength is not None
        assert self._int_limit is not None and self._pos_mask is not None and self._vel_mask is not None
        assert self._tau_mask is not None and self._effort_limit is not None and self._max_vel is not None
        assert self.motor_torque is not None and self._prev_torque is not None and self.torque_rate is not None

        kernel_args = (
            self.applied_targets["pos_target"],
            self.applied_targets["vel_target"],
            self.applied_targets["torque_target"],
            joint_pos,
            joint_vel,
            self._vel_integral,
            self._kp,
            self._kd,
            self._kv,
            self._ki,
            self._kp_scale,
            self._kd_scale,
            self._strength,
            self._int_limit,
            self._pos_mask,
            self._vel_mask,
            self._tau_mask,
            self._effort_limit,
            self._max_vel,
            float(dt),
            self.max_speed_cutoff,
        )

        try:
            tau, new_int = self._kernel(*kernel_args)
        except Exception as exc:
            if self.compiled_active:
                if self.compile_backend == "torch.compile":
                    print(f"[WARN] ControlPipeline torch.compile failed at runtime ({exc}); falling back to torch.jit.script.")
                    try:
                        self._kernel = torch.jit.script(_substep_kernel)
                        self.compile_backend = "torch.jit.script"
                        self.compiled_active = True
                        tau, new_int = self._kernel(*kernel_args)
                    except Exception:
                        self._kernel = _substep_kernel
                        self.compile_backend = "eager"
                        self.compiled_active = False
                        tau, new_int = _substep_kernel(*kernel_args)
                else:
                    print(f"[WARN] ControlPipeline compiled kernel failed at runtime ({exc}); falling back to eager.")
                    self._kernel = _substep_kernel
                    self.compile_backend = "eager"
                    self.compiled_active = False
                    tau, new_int = _substep_kernel(*kernel_args)
            else:
                raise

        self._vel_integral.copy_(new_int)

        # Add passive mechanical elements (LinearDamping, GasSpring, etc.)
        if self._passive_specs:
            tau = tau.clone()
            for elem, ids in self._passive_specs:
                if ids:
                    tau[:, ids] = tau[:, ids] + elem.compute_torque(joint_pos[:, ids], joint_vel[:, ids])

        self._prev_torque.copy_(self.motor_torque)
        self.motor_torque.copy_(tau)
        self.torque_rate.copy_((tau - self._prev_torque) / max(float(dt), 1e-6))
        return tau
