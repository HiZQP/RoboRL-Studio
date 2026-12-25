"""Plugin-based GPU sensor pipeline for RL-Lab v3.

Provides clean SensorSpec / SensorInstance abstractions and built-in sensors:
- IMUSensorSpec: roll, pitch, yaw, projected_gravity, ang_vel_b, lin_acc_b, DR bias & noise
- EncoderSensorSpec: canonical-order joint pos/vel (with offsets) + per-group views + noise
- ContactSensorSpec: Isaac Lab ContactSensor net forces + per-ContactGroup support/illegal masks
- RayCasterSpec: yaw-aligned (nx, ny) height scan around base using exact terrain height_at(pts)
  or optional Isaac Lab RayCaster, working cleanly on flat planes and procedural terrains alike.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import torch


# ---------------------------------------------------------------------------
# Pure-PyTorch quaternion & angle utilities (w, x, y, z convention, matching Isaac Lab)
# ---------------------------------------------------------------------------

def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v [N, 3] from world frame to body frame using quaternion q [N, 4] (wxyz)."""
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


def quat_to_euler_xyz(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert quaternion q [N, 4] (wxyz) to (roll, pitch, yaw) in [-pi, pi]."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0)
    pitch = torch.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)
    return wrap_to_pi(roll), wrap_to_pi(pitch), wrap_to_pi(yaw)


# ---------------------------------------------------------------------------
# Sensor Plugin Base Classes
# ---------------------------------------------------------------------------

@dataclass
class SensorSpec:
    """Declarative sensor configuration. Subclasses implement build() -> SensorInstance."""

    name: str

    def build(self) -> "SensorInstance":
        raise NotImplementedError


class SensorInstance:
    """Runtime sensor instance attached to a TaskEnv."""

    def __init__(self, spec: SensorSpec) -> None:
        self.spec = spec
        self.name = spec.name
        self._eval_disable_noise: bool = False

    def spawn(self, scene: Any, env: Any) -> None:
        """Optional hook called during _setup_scene to add Isaac Lab sensors to scene."""

    def bind(self, env: Any) -> None:
        """Called once after scene/sim initialization to allocate GPU buffers and resolve indices."""

    def read(self, env: Any) -> dict[str, torch.Tensor]:
        """Read current sensor outputs as dict[str, Tensor] of leading shape [num_envs, ...]."""
        raise NotImplementedError

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset per-env buffers / domain randomization state for env_ids."""

    def enter_eval_mode(self) -> Any:
        """Save noise/bias state and disable sensor noise & DR biases for clean evaluation."""
        saved = self._eval_disable_noise
        self._eval_disable_noise = True
        return saved

    def exit_eval_mode(self, saved: Any) -> None:
        """Restore sensor noise/bias state saved by enter_eval_mode()."""
        self._eval_disable_noise = bool(saved)


class SensorPipeline:
    """Manages an ordered collection of SensorInstance plugins."""

    def __init__(self, specs: list[SensorSpec] | tuple[SensorSpec, ...] = ()) -> None:
        self.specs: list[SensorSpec] = list(specs)
        self.instances: dict[str, SensorInstance] = {}
        for spec in self.specs:
            if spec.name in self.instances:
                raise ValueError(f"Duplicate sensor name '{spec.name}' in SensorPipeline")
            self.instances[spec.name] = spec.build()

    def add(self, spec: SensorSpec) -> None:
        if spec.name in self.instances:
            raise ValueError(f"Duplicate sensor name '{spec.name}' in SensorPipeline")
        self.specs.append(spec)
        self.instances[spec.name] = spec.build()

    def get(self, name: str) -> SensorInstance:
        return self.instances[name]

    def spawn(self, scene: Any, env: Any) -> None:
        for inst in self.instances.values():
            inst.spawn(scene, env)

    def bind(self, env: Any) -> None:
        for inst in self.instances.values():
            inst.bind(env)

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        for inst in self.instances.values():
            inst.reset(env_ids)

    def read_all(self, env: Any) -> dict[str, dict[str, torch.Tensor]]:
        out: dict[str, dict[str, torch.Tensor]] = {}
        for name, inst in self.instances.items():
            out[name] = inst.read(env)
        return out

    def enter_eval_mode(self) -> dict[str, Any]:
        return {name: inst.enter_eval_mode() for name, inst in self.instances.items()}

    def exit_eval_mode(self, saved: dict[str, Any]) -> None:
        for name, inst in self.instances.items():
            if name in saved:
                inst.exit_eval_mode(saved[name])


# ---------------------------------------------------------------------------
# 1. IMU Sensor
# ---------------------------------------------------------------------------

@dataclass
class IMUSensorSpec(SensorSpec):
    """Inertial Measurement Unit with attitude, projected gravity, gyro, accel, bias DR, and noise."""

    name: str = "imu"
    body_name: str | None = None
    gyro_noise_std: float = 0.0
    attitude_noise_std: float = 0.0
    accel_noise_std: float = 0.0
    bias_rp_range: float = 0.0
    bias_gyro_range: float = 0.0
    gravity_z: float = -9.81

    def build(self) -> "IMUSensor":
        return IMUSensor(self)


class IMUSensor(SensorInstance):
    spec: IMUSensorSpec

    def __init__(self, spec: IMUSensorSpec) -> None:
        super().__init__(spec)
        self._body_idx: int | None = None
        self._bias_rp: torch.Tensor | None = None
        self._bias_gyro: torch.Tensor | None = None
        self._prev_lin_vel_w: torch.Tensor | None = None
        self._just_reset: torch.Tensor | None = None
        self._gravity_vec: torch.Tensor | None = None
        self._gravity_unit: torch.Tensor | None = None

    def bind(self, env: Any) -> None:
        n, dev = env.num_envs, env.device
        self._bias_rp = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        self._bias_gyro = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._prev_lin_vel_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._just_reset = torch.ones(n, dtype=torch.bool, device=dev)
        self._gravity_vec = torch.tensor(
            [0.0, 0.0, float(self.spec.gravity_z)], dtype=torch.float32, device=dev
        ).unsqueeze(0).expand(n, 3)
        self._gravity_unit = torch.tensor(
            [0.0, 0.0, -1.0], dtype=torch.float32, device=dev
        ).unsqueeze(0).expand(n, 3)

        if self.spec.body_name and getattr(env, "_robot", None) is not None:
            try:
                ids, _ = env._robot.find_bodies(self.spec.body_name)
                if ids:
                    self._body_idx = int(ids[0])
            except Exception:
                self._body_idx = None

    def enter_eval_mode(self) -> dict[str, Any]:
        saved = {
            "disable_noise": self._eval_disable_noise,
            "bias_rp": self._bias_rp.clone() if self._bias_rp is not None else None,
            "bias_gyro": self._bias_gyro.clone() if self._bias_gyro is not None else None,
        }
        self._eval_disable_noise = True
        if self._bias_rp is not None:
            self._bias_rp.zero_()
        if self._bias_gyro is not None:
            self._bias_gyro.zero_()
        return saved

    def exit_eval_mode(self, saved: Any) -> None:
        if isinstance(saved, dict):
            self._eval_disable_noise = bool(saved.get("disable_noise", False))
            if self._bias_rp is not None and saved.get("bias_rp") is not None:
                self._bias_rp.copy_(saved["bias_rp"])
            if self._bias_gyro is not None and saved.get("bias_gyro") is not None:
                self._bias_gyro.copy_(saved["bias_gyro"])
        else:
            self._eval_disable_noise = bool(saved)

    def reset(self, env_ids: torch.Tensor) -> None:
        assert self._bias_rp is not None and self._bias_gyro is not None
        assert self._just_reset is not None and self._prev_lin_vel_w is not None
        m = int(env_ids.numel())
        if (not self._eval_disable_noise) and self.spec.bias_rp_range > 0.0:
            self._bias_rp[env_ids] = (
                (torch.rand((m, 2), device=self._bias_rp.device) * 2.0 - 1.0)
                * self.spec.bias_rp_range
            )
        else:
            self._bias_rp[env_ids] = 0.0

        if (not self._eval_disable_noise) and self.spec.bias_gyro_range > 0.0:
            self._bias_gyro[env_ids] = (
                (torch.rand((m, 3), device=self._bias_gyro.device) * 2.0 - 1.0)
                * self.spec.bias_gyro_range
            )
        else:
            self._bias_gyro[env_ids] = 0.0

        self._prev_lin_vel_w[env_ids] = 0.0
        self._just_reset[env_ids] = True

    def read(self, env: Any) -> dict[str, torch.Tensor]:
        assert self._bias_rp is not None and self._bias_gyro is not None
        assert self._prev_lin_vel_w is not None and self._just_reset is not None
        assert self._gravity_unit is not None and self._gravity_vec is not None

        if self._body_idx is not None and getattr(env, "_robot", None) is not None:
            data = env._robot.data
            quat_w = data.body_quat_w[:, self._body_idx]
            lin_vel_w = data.body_lin_vel_w[:, self._body_idx]
            ang_vel_w = data.body_ang_vel_w[:, self._body_idx]
            lin_vel_b = quat_rotate_inverse(quat_w, lin_vel_w)
            ang_vel_b = quat_rotate_inverse(quat_w, ang_vel_w)
        else:
            quat_w = env._raw_root_quat_w()
            lin_vel_w = env._raw_root_lin_vel_w()
            ang_vel_w = env._raw_root_ang_vel_w()
            lin_vel_b = quat_rotate_inverse(quat_w, lin_vel_w)
            ang_vel_b = quat_rotate_inverse(quat_w, ang_vel_w)

        true_roll, true_pitch, true_yaw = quat_to_euler_xyz(quat_w)
        true_proj_g = quat_rotate_inverse(quat_w, self._gravity_unit)

        dt = max(float(env.step_dt), 1e-6)
        lin_acc_w = (lin_vel_w - self._prev_lin_vel_w) / dt
        lin_acc_w = torch.where(self._just_reset.unsqueeze(-1), torch.zeros_like(lin_acc_w), lin_acc_w)
        self._prev_lin_vel_w.copy_(lin_vel_w)
        self._just_reset.zero_()
        # Proper specific force sensed by accelerometer: a_world - g_world rotated into body frame
        true_lin_acc_b = quat_rotate_inverse(quat_w, lin_acc_w - self._gravity_vec)

        roll = wrap_to_pi(true_roll + self._bias_rp[:, 0])
        pitch = wrap_to_pi(true_pitch + self._bias_rp[:, 1])
        yaw = true_yaw
        proj_g = true_proj_g
        gyro = ang_vel_b + self._bias_gyro
        accel = true_lin_acc_b

        if not self._eval_disable_noise:
            if self.spec.attitude_noise_std > 0.0:
                n_rp = torch.randn_like(self._bias_rp) * self.spec.attitude_noise_std
                roll = wrap_to_pi(roll + n_rp[:, 0])
                pitch = wrap_to_pi(pitch + n_rp[:, 1])
                proj_g = proj_g + torch.randn_like(proj_g) * self.spec.attitude_noise_std
                proj_g = proj_g / proj_g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            if self.spec.gyro_noise_std > 0.0:
                gyro = gyro + torch.randn_like(gyro) * self.spec.gyro_noise_std
            if self.spec.accel_noise_std > 0.0:
                accel = accel + torch.randn_like(accel) * self.spec.accel_noise_std

        return {
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "rp": torch.stack([roll, pitch], dim=-1),
            "rpy": torch.stack([roll, pitch, yaw], dim=-1),
            "projected_gravity": proj_g,
            "ang_vel_b": gyro,
            "lin_vel_b": lin_vel_b,
            "lin_acc_b": accel,
            # Clean ground-truth channels for asymmetric critic:
            "true_roll": true_roll,
            "true_pitch": true_pitch,
            "true_yaw": true_yaw,
            "true_rp": torch.stack([true_roll, true_pitch], dim=-1),
            "true_rpy": torch.stack([true_roll, true_pitch, true_yaw], dim=-1),
            "true_projected_gravity": true_proj_g,
            "true_ang_vel_b": ang_vel_b,
            "true_lin_acc_b": true_lin_acc_b,
        }


# ---------------------------------------------------------------------------
# 2. Encoder Sensor
# ---------------------------------------------------------------------------

@dataclass
class EncoderSensorSpec(SensorSpec):
    """Joint encoder sensor returning offset-compensated positions/velocities & per-group slices."""

    name: str = "encoder"
    pos_noise_std: float = 0.0
    vel_noise_std: float = 0.0
    use_offsets: bool = True

    def build(self) -> "EncoderSensor":
        return EncoderSensor(self)


class EncoderSensor(SensorInstance):
    spec: EncoderSensorSpec

    def __init__(self, spec: EncoderSensorSpec) -> None:
        super().__init__(spec)
        self._offsets: torch.Tensor | None = None

    def bind(self, env: Any) -> None:
        self._offsets = env.robot_spec.offsets_tensor(device=env.device)

    def read(self, env: Any) -> dict[str, torch.Tensor]:
        assert self._offsets is not None
        raw_q = env._raw_canonical_joint_pos()
        raw_qd = env._raw_canonical_joint_vel()

        true_q = raw_q - self._offsets.unsqueeze(0) if self.spec.use_offsets else raw_q
        true_qd = raw_qd

        q = true_q
        qd = true_qd
        if not self._eval_disable_noise:
            if self.spec.pos_noise_std > 0.0:
                q = q + torch.randn_like(q) * self.spec.pos_noise_std
            if self.spec.vel_noise_std > 0.0:
                qd = qd + torch.randn_like(qd) * self.spec.vel_noise_std

        out: dict[str, torch.Tensor] = {
            "joint_pos": q,
            "joint_vel": qd,
            "true_joint_pos": true_q,
            "true_joint_vel": true_qd,
        }
        for group in env.robot_spec.joint_groups:
            sl = env.robot_spec.group_slice(group.name)
            out[f"pos.{group.name}"] = q[:, sl]
            out[f"vel.{group.name}"] = qd[:, sl]
            out[f"true_pos.{group.name}"] = true_q[:, sl]
            out[f"true_vel.{group.name}"] = true_qd[:, sl]
        return out


# ---------------------------------------------------------------------------
# 3. Contact Sensor
# ---------------------------------------------------------------------------

@dataclass
class ContactSensorSpec(SensorSpec):
    """Wraps Isaac Lab ContactSensor and exposes per-ContactGroup support/illegal masks."""

    name: str = "contact"
    prim_path: str = "/World/envs/env_.*/Robot/.*"
    history_length: int | None = None
    default_force_threshold: float = 1.0

    def build(self) -> "ContactSensorPlugin":
        return ContactSensorPlugin(self)


class ContactSensorPlugin(SensorInstance):
    spec: ContactSensorSpec

    def __init__(self, spec: ContactSensorSpec) -> None:
        super().__init__(spec)
        self._isaac_sensor: Any = None
        self._group_body_ids: dict[str, list[int]] = {}
        self._group_thresholds: dict[str, float] = {}
        self._group_illegal: dict[str, bool] = {}

    def spawn(self, scene: Any, env: Any) -> None:
        if not getattr(env, "has_isaac_scene", False):
            return
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        hist = int(self.spec.history_length or env.robot_spec.decimation)
        sensor = ContactSensor(
            ContactSensorCfg(
                prim_path=self.spec.prim_path,
                update_period=0.0,
                history_length=max(hist, 1),
                debug_vis=False,
            )
        )
        scene.sensors[f"contact_{self.name}"] = sensor
        self._isaac_sensor = sensor

    def bind(self, env: Any) -> None:
        self._group_body_ids.clear()
        self._group_thresholds.clear()
        self._group_illegal.clear()

        for cg in env.robot_spec.contact_groups:
            self._group_thresholds[cg.name] = float(cg.force_threshold)
            self._group_illegal[cg.name] = bool(cg.illegal)
            ids: list[int] = []
            if self._isaac_sensor is not None:
                for pat in cg.body_patterns:
                    try:
                        matched_ids, _ = self._isaac_sensor.find_bodies(pat)
                        for idx in matched_ids:
                            if int(idx) not in ids:
                                ids.append(int(idx))
                    except Exception:
                        # Fallback regex check against sensor body names if available
                        body_names = getattr(self._isaac_sensor, "body_names", []) or []
                        rx = re.compile(pat)
                        for idx, bn in enumerate(body_names):
                            if rx.fullmatch(bn) or rx.search(bn):
                                if idx not in ids:
                                    ids.append(idx)
            else:
                # Mock mode: deterministic 1 body index per ContactGroup
                ids = [len(self._group_body_ids)]
            self._group_body_ids[cg.name] = ids

    def read(self, env: Any) -> dict[str, torch.Tensor]:
        n, dev = env.num_envs, env.device
        if self._isaac_sensor is not None:
            data = self._isaac_sensor.data
            net_forces_w = data.net_forces_w  # [N, B, 3]
            hist = getattr(data, "net_forces_w_history", None)
            if hist is not None and hist.ndim == 4:
                # Max norm across substep history so brief contacts are caught reliably
                force_norms = torch.linalg.norm(hist, dim=-1).max(dim=1).values  # [N, B]
            else:
                force_norms = torch.linalg.norm(net_forces_w, dim=-1)  # [N, B]
        else:
            # Mock backend contact forces
            num_groups = max(len(env.robot_spec.contact_groups), 1)
            net_forces_w = getattr(env, "_mock_contact_forces_w", None)
            if net_forces_w is None:
                net_forces_w = torch.zeros((n, num_groups, 3), dtype=torch.float32, device=dev)
                # Simulate ground support on non-illegal groups when near ground
                root_z = env._raw_root_pos_w()[:, 2]
                for idx, cg in enumerate(env.robot_spec.contact_groups):
                    if not cg.illegal:
                        net_forces_w[:, idx, 2] = torch.where(root_z > 0.05, 50.0, 0.0)
                    else:
                        net_forces_w[:, idx, 2] = torch.where(root_z < 0.08, 50.0, 0.0)
            force_norms = torch.linalg.norm(net_forces_w, dim=-1)

        out: dict[str, torch.Tensor] = {
            "net_forces_w": net_forces_w,
            "force_norms": force_norms,
        }
        illegal_any = torch.zeros(n, dtype=torch.bool, device=dev)

        for cg in env.robot_spec.contact_groups:
            ids = self._group_body_ids.get(cg.name, [])
            thr = self._group_thresholds[cg.name]
            if ids:
                g_forces = force_norms[:, ids]  # [N, Bg]
                g_contact = g_forces > thr
                g_any = g_contact.any(dim=-1)  # [N]
                g_max = g_forces.max(dim=-1, keepdim=True).values  # [N, 1]
            else:
                g_forces = torch.zeros((n, 1), dtype=torch.float32, device=dev)
                g_contact = torch.zeros((n, 1), dtype=torch.bool, device=dev)
                g_any = torch.zeros(n, dtype=torch.bool, device=dev)
                g_max = torch.zeros((n, 1), dtype=torch.float32, device=dev)

            out[f"force.{cg.name}"] = g_forces
            out[f"max_force.{cg.name}"] = g_max
            out[f"contact.{cg.name}"] = g_contact.float()
            out[f"support.{cg.name}"] = g_any.float().unsqueeze(-1)
            out[f"any_contact.{cg.name}"] = g_any
            if cg.illegal:
                illegal_any = illegal_any | g_any

        out["illegal_contact"] = illegal_any
        out["illegal_contact_float"] = illegal_any.float().unsqueeze(-1)
        return out


# ---------------------------------------------------------------------------
# 4. RayCaster / Height Scan Sensor
# ---------------------------------------------------------------------------

@dataclass
class RayCasterSpec(SensorSpec):
    """Yaw-aligned height scan grid around robot base.

    Uses exact terrain height query `terrain.height_at(pts)` by default so it works
    seamlessly on flat planes, analytic slopes, heightfields, and procedural meshes
    without fragile USD mesh path lookups. Optionally wraps Isaac Lab `RayCaster`.
    """

    name: str = "height_scan"
    nx: int | None = None
    ny: int | None = None
    size: tuple[float, float] = (1.0, 0.8)
    resolution: float = 0.2
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_aligned: bool = True
    clip_range: tuple[float, float] = (-2.0, 2.0)
    noise_std: float = 0.0
    use_isaac_raycaster: bool = False
    mesh_prim_paths: tuple[str, ...] = ("/World/Ground",)

    def grid_shape(self) -> tuple[int, int]:
        if self.nx is not None and self.ny is not None:
            return int(self.nx), int(self.ny)
        nx = max(1, int(round(float(self.size[0]) / max(float(self.resolution), 1e-4))) + 1)
        ny = max(1, int(round(float(self.size[1]) / max(float(self.resolution), 1e-4))) + 1)
        return nx, ny

    @property
    def num_points(self) -> int:
        nx, ny = self.grid_shape()
        return nx * ny

    def build(self) -> "RayCasterSensor":
        return RayCasterSensor(self)


class RayCasterSensor(SensorInstance):
    spec: RayCasterSpec

    def __init__(self, spec: RayCasterSpec) -> None:
        super().__init__(spec)
        self._local_xy: torch.Tensor | None = None  # [K, 2]
        self._isaac_raycaster: Any = None

    def spawn(self, scene: Any, env: Any) -> None:
        if not self.spec.use_isaac_raycaster or not getattr(env, "has_isaac_scene", False):
            return
        try:
            from isaaclab.sensors import RayCaster, RayCasterCfg, patterns

            nx, ny = self.spec.grid_shape()
            sx = (nx - 1) * float(self.spec.resolution)
            sy = (ny - 1) * float(self.spec.resolution)
            rc = RayCaster(
                RayCasterCfg(
                    prim_path=f"/World/envs/env_.*/Robot/{env.robot_spec.base_body_name}",
                    offset=RayCasterCfg.OffsetCfg(pos=tuple(float(v) for v in self.spec.offset)),
                    attach_yaw_only=bool(self.spec.yaw_aligned),
                    pattern_cfg=patterns.GridPatternCfg(
                        resolution=float(self.spec.resolution),
                        size=(sx, sy),
                    ),
                    debug_vis=False,
                    mesh_prim_paths=list(self.spec.mesh_prim_paths),
                )
            )
            scene.sensors[f"raycaster_{self.name}"] = rc
            self._isaac_raycaster = rc
        except Exception as exc:
            print(
                f"[WARN] RayCasterSensor '{self.name}' falling back to analytic terrain.height_at: {exc}"
            )
            self._isaac_raycaster = None

    def bind(self, env: Any) -> None:
        nx, ny = self.spec.grid_shape()
        res = float(self.spec.resolution)
        ox, oy, _ = self.spec.offset
        xs = (torch.arange(nx, dtype=torch.float32, device=env.device) - 0.5 * (nx - 1)) * res + ox
        ys = (torch.arange(ny, dtype=torch.float32, device=env.device) - 0.5 * (ny - 1)) * res + oy
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        self._local_xy = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [K, 2]

    def read(self, env: Any) -> dict[str, torch.Tensor]:
        assert self._local_xy is not None
        root_pos = env._raw_root_pos_w()  # [N, 3]

        if self._isaac_raycaster is not None:
            try:
                hits_z = self._isaac_raycaster.data.ray_hits_w[..., 2]  # [N, K]
                hits_z = torch.nan_to_num(hits_z, nan=0.0, posinf=0.0, neginf=0.0)
                heights_w = hits_z
            except Exception:
                heights_w = self._query_terrain(env, root_pos)
        else:
            heights_w = self._query_terrain(env, root_pos)

        rel_h = root_pos[:, 2:3] + float(self.spec.offset[2]) - heights_w
        lo, hi = float(self.spec.clip_range[0]), float(self.spec.clip_range[1])
        true_scan = rel_h.clamp(lo, hi)
        scan = true_scan
        if (not self._eval_disable_noise) and self.spec.noise_std > 0.0:
            scan = (scan + torch.randn_like(scan) * self.spec.noise_std).clamp(lo, hi)

        return {
            "height_scan": scan,
            "true_height_scan": true_scan,
            "heights_w": heights_w,
        }

    def _query_terrain(self, env: Any, root_pos: torch.Tensor) -> torch.Tensor:
        assert self._local_xy is not None
        n = root_pos.shape[0]
        k = self._local_xy.shape[0]
        local_xy = self._local_xy.unsqueeze(0).expand(n, k, 2)

        if self.spec.yaw_aligned:
            _, _, yaw = quat_to_euler_xyz(env._raw_root_quat_w())
            cos_y = torch.cos(yaw).unsqueeze(-1)  # [N, 1]
            sin_y = torch.sin(yaw).unsqueeze(-1)
            lx = local_xy[..., 0]
            ly = local_xy[..., 1]
            rx = cos_y * lx - sin_y * ly
            ry = sin_y * lx + cos_y * ly
            world_xy = torch.stack([rx, ry], dim=-1) + root_pos[:, None, :2]
        else:
            world_xy = local_xy + root_pos[:, None, :2]

        flat_xy = world_xy.reshape(n * k, 2)
        flat_h = env.terrain_height_at(flat_xy)
        return flat_h.reshape(n, k)
