"""Morphology-agnostic robot specification and USD inspection utilities.

Zero hardcoded joint counts, joint names, or robot-specific assumptions.
All Isaac Lab / USD imports are lazy so this module can be imported cleanly
without starting Isaac Sim Kit.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch


def _expand_scalar_or_seq(
    value: float | Sequence[float],
    length: int,
    field_name: str,
    group_name: str,
) -> tuple[float, ...]:
    if isinstance(value, (int, float)):
        return tuple(float(value) for _ in range(length))
    vals = tuple(float(v) for v in value)
    if len(vals) != length:
        raise ValueError(
            f"JointGroup '{group_name}' field '{field_name}' expects scalar or length {length}, got {len(vals)}"
        )
    return vals


def _expand_limits(
    limit: tuple[float, float] | Sequence[tuple[float, float]],
    length: int,
    group_name: str,
) -> tuple[tuple[float, float], ...]:
    if (
        isinstance(limit, (tuple, list))
        and len(limit) == 2
        and isinstance(limit[0], (int, float))
        and isinstance(limit[1], (int, float))
    ):
        lo, hi = float(limit[0]), float(limit[1])
        if lo > hi:
            raise ValueError(f"JointGroup '{group_name}' limit lower {lo} > upper {hi}")
        return tuple((lo, hi) for _ in range(length))
    pairs = tuple((float(p[0]), float(p[1])) for p in limit)
    if len(pairs) != length:
        raise ValueError(
            f"JointGroup '{group_name}' limit expects (lo, hi) or {length} pairs, got {len(pairs)}"
        )
    for lo, hi in pairs:
        if lo > hi:
            raise ValueError(f"JointGroup '{group_name}' limit lower {lo} > upper {hi}")
    return pairs


@dataclass
class JointGroup:
    """Semantic group of actuated joints (e.g. 'legs', 'wheels', 'arm', 'cart')."""

    name: str
    joint_names: tuple[str, ...] | list[str]
    offset: float | Sequence[float] = 0.0
    limit: tuple[float, float] | Sequence[tuple[float, float]] = (-math.pi, math.pi)
    max_vel: float | Sequence[float] = 20.0
    max_torque: float | Sequence[float] = 20.0
    default_pos: float | Sequence[float] = 0.0
    armature: float | Sequence[float] = 0.0

    def __post_init__(self) -> None:
        self.joint_names = tuple(str(n) for n in self.joint_names)
        if not self.joint_names:
            raise ValueError(f"JointGroup '{self.name}' must contain at least one joint name")
        # Validate shapes eagerly so bad configs fail fast.
        self.offsets_tuple()
        self.limits_tuple()
        self.max_vel_tuple()
        self.max_torque_tuple()
        self.default_pos_tuple()
        self.armature_tuple()

    @property
    def size(self) -> int:
        return len(self.joint_names)

    def offsets_tuple(self) -> tuple[float, ...]:
        return _expand_scalar_or_seq(self.offset, self.size, "offset", self.name)

    def limits_tuple(self) -> tuple[tuple[float, float], ...]:
        return _expand_limits(self.limit, self.size, self.name)

    def max_vel_tuple(self) -> tuple[float, ...]:
        return _expand_scalar_or_seq(self.max_vel, self.size, "max_vel", self.name)

    def max_torque_tuple(self) -> tuple[float, ...]:
        return _expand_scalar_or_seq(self.max_torque, self.size, "max_torque", self.name)

    def default_pos_tuple(self) -> tuple[float, ...]:
        return _expand_scalar_or_seq(self.default_pos, self.size, "default_pos", self.name)

    def armature_tuple(self) -> tuple[float, ...]:
        return _expand_scalar_or_seq(self.armature, self.size, "armature", self.name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "joint_names": list(self.joint_names),
            "offset": list(self.offsets_tuple()),
            "limit": [list(p) for p in self.limits_tuple()],
            "max_vel": list(self.max_vel_tuple()),
            "max_torque": list(self.max_torque_tuple()),
            "default_pos": list(self.default_pos_tuple()),
            "armature": list(self.armature_tuple()),
        }


@dataclass
class ContactGroup:
    """Semantic group of rigid bodies monitored for support or illegal contact."""

    name: str
    body_patterns: tuple[str, ...] | list[str]
    force_threshold: float = 1.0
    illegal: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.body_patterns, str):
            self.body_patterns = (self.body_patterns,)
        else:
            self.body_patterns = tuple(str(p) for p in self.body_patterns)
        if not self.body_patterns:
            raise ValueError(f"ContactGroup '{self.name}' must have at least one body pattern")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "body_patterns": list(self.body_patterns),
            "force_threshold": float(self.force_threshold),
            "illegal": bool(self.illegal),
        }


@dataclass
class PassiveElement:
    """Base class for passive mechanical elements applied at physics substeps."""

    name: str
    joint_names: tuple[str, ...] | list[str] = ()
    group: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.joint_names, str):
            self.joint_names = (self.joint_names,)
        else:
            self.joint_names = tuple(str(n) for n in self.joint_names)

    def resolve_indices(self, spec: "RobotSpec") -> list[int]:
        if self.joint_names:
            return [spec.joint_index(n) for n in self.joint_names]
        if self.group is not None:
            return spec.group_indices(self.group)
        return list(range(spec.num_joints))

    def compute_torque(self, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """Compute passive joint torque for selected joints. Shapes: [N, K] -> [N, K]."""
        return torch.zeros_like(q)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "joint_names": list(self.joint_names),
            "group": self.group,
        }


@dataclass
class LinearDamping(PassiveElement):
    """Passive linear spring-damper element: tau = -k*(q - eq) - c*qd."""

    damping: float = 0.0
    stiffness: float = 0.0
    equilibrium: float = 0.0

    def compute_torque(self, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        return -self.stiffness * (q - self.equilibrium) - self.damping * qd

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "damping": float(self.damping),
                "stiffness": float(self.stiffness),
                "equilibrium": float(self.equilibrium),
            }
        )
        return d


@dataclass
class GasSpring(PassiveElement):
    """Kinematic gas-spring element using virtual work tau = sign * F(L) * dL/dq."""

    ax: float = 0.140801276794
    az: float = 0.000021313794
    bx: float = 0.031670879957
    bz: float = -0.020998937216
    l_min: float = 0.100
    l_max: float = 0.160
    f_ext_n: float = 45.0
    progression: float = 1.17
    sign: float = 1.0

    def compute_torque(self, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        del qd
        c_const = self.ax * self.ax + self.az * self.az + self.bx * self.bx + self.bz * self.bz
        d_const = self.ax * self.bx + self.az * self.bz
        h_const = self.az * self.bx - self.ax * self.bz
        cos_q = torch.cos(q)
        sin_q = torch.sin(q)
        length_sq = (c_const - 2.0 * (d_const * cos_q + h_const * sin_q)).clamp(min=1e-8)
        length = torch.sqrt(length_sq)
        arm = (d_const * sin_q - h_const * cos_q) / length
        stroke = max(self.l_max - self.l_min, 1e-6)
        compression = ((self.l_max - length) / stroke).clamp(0.0, 1.0)
        force = self.f_ext_n * (1.0 + (self.progression - 1.0) * compression)
        return self.sign * force * arm

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(
            {
                "ax": self.ax,
                "az": self.az,
                "bx": self.bx,
                "bz": self.bz,
                "l_min": self.l_min,
                "l_max": self.l_max,
                "f_ext_n": self.f_ext_n,
                "progression": self.progression,
                "sign": self.sign,
            }
        )
        return d


@dataclass
class RobotSpec:
    """Complete declarative specification of any articulated robot."""

    name: str
    usd_path: str
    mjcf_path: str = ""
    sim_dt: float = 0.002
    decimation: int = 10
    spawn_pos: tuple[float, float, float] = (0.0, 0.0, 0.5)
    joint_groups: list[JointGroup] = field(default_factory=list)
    contact_groups: list[ContactGroup] = field(default_factory=list)
    passive_elements: list[PassiveElement] = field(default_factory=list)
    default_env_spacing: float = 2.0
    solver_pos_iters: int = 8
    solver_vel_iters: int = 2
    # Extended optional fields with safe defaults:
    spawn_rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    base_body_name: str = "base_link"
    fix_root_link: bool = False
    self_collisions: bool = False
    effort_limit_sim: float = 100.0
    velocity_limit_sim: float = 100.0
    max_linear_velocity: float = 100.0
    max_angular_velocity: float = 100.0
    contact_offset: float = 0.002
    rest_offset: float = 0.0
    support_footprint_xy: tuple[tuple[float, float], ...] = ()
    spawn_clearance_m: float = 0.0
    nominal_height: float | None = None
    min_eval_height: float | None = None
    eval_vel_target: float = 0.5
    eval_push_vel: float = 0.25
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.spawn_pos = tuple(float(v) for v in self.spawn_pos)  # type: ignore[assignment]
        self.spawn_rot = tuple(float(v) for v in self.spawn_rot)  # type: ignore[assignment]
        self.support_footprint_xy = tuple(
            (float(p[0]), float(p[1])) for p in (self.support_footprint_xy or ())
        )
        self.spawn_clearance_m = float(self.spawn_clearance_m)
        self.nominal_height = float(self.nominal_height) if self.nominal_height is not None else None
        self.min_eval_height = float(self.min_eval_height) if self.min_eval_height is not None else None
        self.eval_vel_target = float(self.eval_vel_target)
        self.eval_push_vel = float(self.eval_push_vel)
        seen_groups: set[str] = set()
        seen_joints: set[str] = set()
        for g in self.joint_groups:
            if g.name in seen_groups:
                raise ValueError(f"Duplicate JointGroup name '{g.name}' in RobotSpec '{self.name}'")
            seen_groups.add(g.name)
            for jn in g.joint_names:
                if jn in seen_joints:
                    raise ValueError(f"Duplicate joint name '{jn}' in RobotSpec '{self.name}'")
                seen_joints.add(jn)

    @property
    def num_joints(self) -> int:
        return sum(g.size for g in self.joint_groups)

    @property
    def step_dt(self) -> float:
        return float(self.sim_dt) * int(self.decimation)

    @property
    def effective_nominal_height(self) -> float:
        return float(self.nominal_height) if self.nominal_height is not None else float(self.spawn_pos[2])

    @property
    def effective_min_eval_height(self) -> float:
        if self.min_eval_height is not None:
            return float(self.min_eval_height)
        return 0.45 * self.effective_nominal_height

    def eval_metadata(self) -> dict[str, Any]:
        return {
            "nominal_height": self.effective_nominal_height,
            "min_eval_height": self.effective_min_eval_height,
            "eval_vel_target": float(self.eval_vel_target),
            "eval_push_vel": float(self.eval_push_vel),
            "fix_root_link": bool(self.fix_root_link),
            "support_footprint_xy": [list(p) for p in self.support_footprint_xy],
            "spawn_clearance_m": float(self.spawn_clearance_m),
        }

    def all_joint_names(self) -> list[str]:
        names: list[str] = []
        for g in self.joint_groups:
            names.extend(g.joint_names)
        return names

    def group_names(self) -> list[str]:
        return [g.name for g in self.joint_groups]

    def get_group(self, name: str) -> JointGroup:
        for g in self.joint_groups:
            if g.name == name:
                return g
        raise KeyError(f"JointGroup '{name}' not found in RobotSpec '{self.name}'. Available: {self.group_names()}")

    def group_slice(self, name: str) -> slice:
        offset = 0
        for g in self.joint_groups:
            if g.name == name:
                return slice(offset, offset + g.size)
            offset += g.size
        raise KeyError(f"JointGroup '{name}' not found in RobotSpec '{self.name}'. Available: {self.group_names()}")

    def group_indices(self, name: str) -> list[int]:
        sl = self.group_slice(name)
        return list(range(sl.start, sl.stop))

    def joint_index(self, joint_name: str) -> int:
        names = self.all_joint_names()
        try:
            return names.index(joint_name)
        except ValueError as exc:
            raise KeyError(f"Joint '{joint_name}' not found in RobotSpec '{self.name}'") from exc

    def default_joint_positions(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for g in self.joint_groups:
            for name, pos in zip(g.joint_names, g.default_pos_tuple()):
                out[name] = float(pos)
        return out

    def default_joint_pos_tensor(self, device: str | torch.device = "cpu") -> torch.Tensor:
        vals: list[float] = []
        for g in self.joint_groups:
            vals.extend(g.default_pos_tuple())
        return torch.tensor(vals, dtype=torch.float32, device=device)

    def offsets_tensor(self, device: str | torch.device = "cpu") -> torch.Tensor:
        vals: list[float] = []
        for g in self.joint_groups:
            vals.extend(g.offsets_tuple())
        return torch.tensor(vals, dtype=torch.float32, device=device)

    def limits_tensor(self, device: str | torch.device = "cpu") -> torch.Tensor:
        pairs: list[tuple[float, float]] = []
        for g in self.joint_groups:
            pairs.extend(g.limits_tuple())
        if not pairs:
            return torch.zeros((0, 2), dtype=torch.float32, device=device)
        return torch.tensor(pairs, dtype=torch.float32, device=device)

    def max_vel_tensor(self, device: str | torch.device = "cpu") -> torch.Tensor:
        vals: list[float] = []
        for g in self.joint_groups:
            vals.extend(g.max_vel_tuple())
        return torch.tensor(vals, dtype=torch.float32, device=device)

    def max_torque_tensor(self, device: str | torch.device = "cpu") -> torch.Tensor:
        vals: list[float] = []
        for g in self.joint_groups:
            vals.extend(g.max_torque_tuple())
        return torch.tensor(vals, dtype=torch.float32, device=device)

    def armature_dict(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for g in self.joint_groups:
            for name, arm in zip(g.joint_names, g.armature_tuple()):
                out[name] = float(arm)
        return out

    def build_articulation_cfg(self, prim_path: str = "/World/envs/env_.*/Robot") -> Any:
        """Build an Isaac Lab ArticulationCfg lazily (requires Isaac Kit active)."""
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg

        usd_file = str(Path(self.usd_path).resolve())
        armature_map = self.armature_dict()
        # Use regex dict if any non-zero armature, else 0.0 scalar
        armature_val: float | dict[str, float] = (
            armature_map if any(v > 0.0 for v in armature_map.values()) else 0.0
        )

        # In USD, initial joint pos should include offset if offsets are non-zero.
        init_joint_pos: dict[str, float] = {}
        for g in self.joint_groups:
            for jn, dpos, off in zip(g.joint_names, g.default_pos_tuple(), g.offsets_tuple()):
                init_joint_pos[jn] = float(dpos + off)

        return ArticulationCfg(
            prim_path=prim_path,
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd_file,
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=1.0,
                    max_linear_velocity=float(self.max_linear_velocity),
                    max_angular_velocity=float(self.max_angular_velocity),
                    linear_damping=0.0,
                    angular_damping=0.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=bool(self.self_collisions),
                    fix_root_link=bool(self.fix_root_link),
                    solver_position_iteration_count=int(self.solver_pos_iters),
                    solver_velocity_iteration_count=int(self.solver_vel_iters),
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=float(self.contact_offset),
                    rest_offset=float(self.rest_offset),
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=self.spawn_pos,
                rot=self.spawn_rot,
                joint_pos=init_joint_pos or {".*": 0.0},
                joint_vel={".*": 0.0},
            ),
            actuators={
                "efforts": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    armature=armature_val,
                    stiffness=0.0,
                    damping=0.0,
                    effort_limit_sim=float(self.effort_limit_sim),
                    velocity_limit_sim=float(self.velocity_limit_sim),
                )
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "usd_path": str(self.usd_path),
            "mjcf_path": str(self.mjcf_path),
            "sim_dt": float(self.sim_dt),
            "decimation": int(self.decimation),
            "step_dt": self.step_dt,
            "spawn_pos": list(self.spawn_pos),
            "spawn_rot": list(self.spawn_rot),
            "base_body_name": self.base_body_name,
            "fix_root_link": bool(self.fix_root_link),
            "default_env_spacing": float(self.default_env_spacing),
            "solver_pos_iters": int(self.solver_pos_iters),
            "solver_vel_iters": int(self.solver_vel_iters),
            "num_joints": self.num_joints,
            "all_joint_names": self.all_joint_names(),
            "joint_groups": [g.to_dict() for g in self.joint_groups],
            "contact_groups": [c.to_dict() for c in self.contact_groups],
            "passive_elements": [p.to_dict() for p in self.passive_elements],
            "support_footprint_xy": [list(p) for p in self.support_footprint_xy],
            "spawn_clearance_m": float(self.spawn_clearance_m),
            "nominal_height": self.nominal_height,
            "min_eval_height": self.min_eval_height,
            "effective_nominal_height": self.effective_nominal_height,
            "effective_min_eval_height": self.effective_min_eval_height,
            "eval_vel_target": float(self.eval_vel_target),
            "eval_push_vel": float(self.eval_push_vel),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# USD Inspection & RobotSpec Skeleton Generator
# ---------------------------------------------------------------------------

def _inspect_with_pxr_stage(usd_path: str) -> dict[str, Any]:
    from pxr import Usd, UsdPhysics  # type: ignore

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise RuntimeError(f"pxr.Usd.Stage.Open returned None for {usd_path}")

    joints: list[dict[str, Any]] = []
    bodies: list[dict[str, Any]] = []

    for prim in stage.Traverse():
        type_name = prim.GetTypeName()
        path_str = str(prim.GetPath())
        name = prim.GetName()

        is_joint = prim.IsA(UsdPhysics.Joint) or "Joint" in type_name
        if is_joint:
            j_info: dict[str, Any] = {
                "name": name,
                "type": type_name,
                "path": path_str,
                "axis": None,
                "lower_limit": None,
                "upper_limit": None,
                "body0": None,
                "body1": None,
                "max_force": None,
            }
            for attr_name, key in [
                ("physics:axis", "axis"),
                ("physics:lowerLimit", "lower_limit"),
                ("physics:upperLimit", "upper_limit"),
                ("drive:angular:physics:maxForce", "max_force"),
                ("drive:linear:physics:maxForce", "max_force"),
            ]:
                attr = prim.GetAttribute(attr_name)
                if attr and attr.HasAuthoredValueOpinion():
                    val = attr.Get()
                    if val is not None:
                        if key in ("lower_limit", "upper_limit") and "Revolute" in type_name:
                            # USD PhysicsRevoluteJoint limits are authored in degrees.
                            j_info[key] = round(math.radians(float(val)), 6)
                        elif isinstance(val, (int, float)):
                            j_info[key] = float(val)
                        else:
                            j_info[key] = str(val)
            for rel_name, key in [("physics:body0", "body0"), ("physics:body1", "body1")]:
                rel = prim.GetRelationship(rel_name)
                if rel:
                    targets = rel.GetTargets()
                    if targets:
                        j_info[key] = str(targets[0])
            if "Fixed" not in type_name:
                joints.append(j_info)
            continue

        has_rb = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        has_col = prim.HasAPI(UsdPhysics.CollisionAPI)
        has_art = prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        if has_rb or has_art:
            bodies.append(
                {
                    "name": name,
                    "path": path_str,
                    "has_rigid_body": bool(has_rb),
                    "has_collision": bool(has_col),
                    "has_articulation_root": bool(has_art),
                }
            )

    return {"joints": joints, "bodies": bodies, "backend": "pxr"}


def _try_pxr_subprocess(usd_path: str) -> dict[str, Any] | None:
    """Attempt fast standalone pxr inspection using Isaac Sim's omni.usd.libs without booting Kit."""
    ext_dirs = sorted(
        glob.glob("/isaac_env/lib/python*/site-packages/isaacsim/extscache/omni.usd.libs-*")
    )
    if not ext_dirs:
        return None
    usd_dir = ext_dirs[0]
    lib_dirs = [
        d
        for d in [
            os.path.join(usd_dir, "bin"),
            os.path.join(usd_dir, "lib"),
            usd_dir,
        ]
        if os.path.isdir(d)
    ]
    # Also include carb / kit libs if present in isaacsim/kit
    kit_dirs = glob.glob("/isaac_env/lib/python*/site-packages/isaacsim/kit")
    for kd in kit_dirs:
        if os.path.isdir(kd):
            lib_dirs.append(kd)

    env = os.environ.copy()
    env["PYTHONPATH"] = usd_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )

    script = (
        "import json, math, sys\n"
        "from pxr import Usd, UsdPhysics\n"
        "stage = Usd.Stage.Open(sys.argv[1])\n"
        "if stage is None: raise RuntimeError('Stage.Open failed')\n"
        "joints, bodies = [], []\n"
        "for prim in stage.Traverse():\n"
        "    tn, p, n = prim.GetTypeName(), str(prim.GetPath()), prim.GetName()\n"
        "    if prim.IsA(UsdPhysics.Joint) or 'Joint' in tn:\n"
        "        if 'Fixed' in tn: continue\n"
        "        j = {'name': n, 'type': tn, 'path': p, 'axis': None, 'lower_limit': None, 'upper_limit': None, 'body0': None, 'body1': None, 'max_force': None}\n"
        "        for an, k in [('physics:axis','axis'),('physics:lowerLimit','lower_limit'),('physics:upperLimit','upper_limit'),('drive:angular:physics:maxForce','max_force'),('drive:linear:physics:maxForce','max_force')]:\n"
        "            a = prim.GetAttribute(an)\n"
        "            if a and a.HasAuthoredValueOpinion():\n"
        "                v = a.Get()\n"
        "                if v is not None:\n"
        "                    if k in ('lower_limit','upper_limit') and 'Revolute' in tn: j[k] = round(math.radians(float(v)), 6)\n"
        "                    elif isinstance(v, (int, float)): j[k] = float(v)\n"
        "                    else: j[k] = str(v)\n"
        "        for rn, k in [('physics:body0','body0'),('physics:body1','body1')]:\n"
        "            r = prim.GetRelationship(rn)\n"
        "            if r and r.GetTargets(): j[k] = str(r.GetTargets()[0])\n"
        "        joints.append(j)\n"
        "    else:\n"
        "        rb, col, art = prim.HasAPI(UsdPhysics.RigidBodyAPI), prim.HasAPI(UsdPhysics.CollisionAPI), prim.HasAPI(UsdPhysics.ArticulationRootAPI)\n"
        "        if rb or art:\n"
        "            bodies.append({'name': n, 'path': p, 'has_rigid_body': bool(rb), 'has_collision': bool(col), 'has_articulation_root': bool(art)})\n"
        "print(json.dumps({'joints': joints, 'bodies': bodies, 'backend': 'pxr_subprocess'}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, usd_path],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            # Parse last JSON line
            for line in reversed(proc.stdout.strip().splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    return json.loads(line)
    except Exception:
        return None
    return None


def _inspect_usda_text(text: str) -> dict[str, Any]:
    """Pure-Python parser for ASCII .usda files when pxr is unavailable."""
    joints: list[dict[str, Any]] = []
    bodies: list[dict[str, Any]] = []

    def_pat = re.compile(r'def\s+(\w+)\s+"([^"]+)"')
    lines = text.splitlines()
    stack: list[tuple[str, str, int, dict[str, Any]]] = []
    depth = 0

    for line in lines:
        stripped = line.strip()
        m = def_pat.search(stripped)
        if m:
            prim_type, prim_name = m.group(1), m.group(2)
            parent_path = "/" + "/".join(item[1] for item in stack) if stack else ""
            path = f"{parent_path}/{prim_name}" if parent_path != "/" else f"/{prim_name}"
            meta: dict[str, Any] = {
                "name": prim_name,
                "type": prim_type,
                "path": path,
                "axis": None,
                "lower_limit": None,
                "upper_limit": None,
                "body0": None,
                "body1": None,
                "max_force": None,
                "has_rigid_body": False,
                "has_collision": False,
                "has_articulation_root": False,
            }
            stack.append((prim_type, prim_name, depth, meta))

        if stack:
            cur = stack[-1][3]
            if "PhysicsRigidBodyAPI" in stripped:
                cur["has_rigid_body"] = True
            if "PhysicsCollisionAPI" in stripped:
                cur["has_collision"] = True
            if "PhysicsArticulationRootAPI" in stripped:
                cur["has_articulation_root"] = True
            if "physics:axis" in stripped and "=" in stripped:
                val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                cur["axis"] = val
            if "physics:lowerLimit" in stripped and "=" in stripped:
                try:
                    v = float(stripped.split("=", 1)[1].strip())
                    cur["lower_limit"] = (
                        round(math.radians(v), 6) if "Revolute" in cur["type"] else v
                    )
                except ValueError:
                    pass
            if "physics:upperLimit" in stripped and "=" in stripped:
                try:
                    v = float(stripped.split("=", 1)[1].strip())
                    cur["upper_limit"] = (
                        round(math.radians(v), 6) if "Revolute" in cur["type"] else v
                    )
                except ValueError:
                    pass
            if "physics:body0" in stripped and "<" in stripped:
                bm = re.search(r"<([^>]+)>", stripped)
                if bm:
                    cur["body0"] = bm.group(1)
            if "physics:body1" in stripped and "<" in stripped:
                bm = re.search(r"<([^>]+)>", stripped)
                if bm:
                    cur["body1"] = bm.group(1)

        depth += stripped.count("{") - stripped.count("}")
        while stack and depth <= stack[-1][2]:
            ptype, _pname, _d, meta = stack.pop()
            if "Joint" in ptype and "Fixed" not in ptype:
                joints.append(
                    {
                        "name": meta["name"],
                        "type": meta["type"],
                        "path": meta["path"],
                        "axis": meta["axis"],
                        "lower_limit": meta["lower_limit"],
                        "upper_limit": meta["upper_limit"],
                        "body0": meta["body0"],
                        "body1": meta["body1"],
                        "max_force": meta["max_force"],
                    }
                )
            elif meta["has_rigid_body"] or meta["has_articulation_root"]:
                bodies.append(
                    {
                        "name": meta["name"],
                        "path": meta["path"],
                        "has_rigid_body": meta["has_rigid_body"],
                        "has_collision": meta["has_collision"],
                        "has_articulation_root": meta["has_articulation_root"],
                    }
                )

    return {"joints": joints, "bodies": bodies, "backend": "usda_text"}


def _generate_skeleton_code(usd_path: str, name: str, joints: list[dict[str, Any]], bodies: list[dict[str, Any]]) -> str:
    joint_names = [j["name"] for j in joints]
    limits = []
    for j in joints:
        lo = j["lower_limit"] if j["lower_limit"] is not None else -3.14159
        hi = j["upper_limit"] if j["upper_limit"] is not None else 3.14159
        if lo > hi:
            lo, hi = -3.14159, 3.14159
        limits.append((round(float(lo), 4), round(float(hi), 4)))
    base_name = bodies[0]["name"] if bodies else "base_link"
    lines = [
        "from core.robot_spec import ContactGroup, JointGroup, RobotSpec",
        "",
        f"def build_{re.sub(r'[^a-zA-Z0-9_]', '_', name)}_spec() -> RobotSpec:",
        "    return RobotSpec(",
        f"        name={name!r},",
        f"        usd_path={usd_path!r},",
        f"        base_body_name={base_name!r},",
        "        sim_dt=0.002,",
        "        decimation=10,",
        "        spawn_pos=(0.0, 0.0, 0.5),",
        "        joint_groups=[",
        "            JointGroup(",
        "                name='all_joints',",
        f"                joint_names={joint_names!r},",
        f"                limit={limits!r},",
        "                max_vel=20.0,",
        "                max_torque=20.0,",
        "                default_pos=0.0,",
        "            ),",
        "        ],",
        "        contact_groups=[",
        f"            ContactGroup(name='base', body_patterns=['{base_name}'], force_threshold=1.0, illegal=True),",
        "        ],",
        "    )",
    ]
    return "\n".join(lines) + "\n"


def inspect_usd(usd_path: str | Path) -> dict[str, Any]:
    """Inspect a USD/USDA file and return joints, bodies, limits, and a RobotSpec skeleton."""
    path = Path(usd_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"USD file not found: {path}")

    warnings: list[str] = []
    parsed: dict[str, Any] | None = None

    # 1. Try in-process pxr (already active inside Isaac Sim / Kit)
    try:
        import pxr  # type: ignore  # noqa: F401
        parsed = _inspect_with_pxr_stage(str(path))
    except Exception:
        parsed = None

    # 2. Try fast subprocess pxr using Isaac Sim extscache libs
    if parsed is None:
        parsed = _try_pxr_subprocess(str(path))

    # 3. Try pure-Python USDA ASCII parser
    if parsed is None:
        head = path.read_bytes()[:64]
        if head.startswith(b"#usda"):
            parsed = _inspect_usda_text(path.read_text(encoding="utf-8", errors="ignore"))
        else:
            warnings.append(
                "Binary USD crate detected and standalone pxr unavailable without Isaac Kit; "
                "run inside an active Isaac Sim session or convert to .usda for full inspection."
            )
            parsed = {"joints": [], "bodies": [], "backend": "unavailable"}

    joints = parsed["joints"]
    bodies = parsed["bodies"]
    robot_name = path.stem if path.stem != "robot" else path.parent.name
    skeleton = _generate_skeleton_code(str(path), robot_name, joints, bodies)

    return {
        "usd_path": str(path),
        "name": robot_name,
        "backend": parsed["backend"],
        "joints": joints,
        "bodies": bodies,
        "joint_names": [j["name"] for j in joints],
        "body_names": [b["name"] for b in bodies],
        "num_joints": len(joints),
        "num_bodies": len(bodies),
        "warnings": warnings,
        "skeleton_code": skeleton,
    }
