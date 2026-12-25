"""Single-robot platform binding (1 Docker = 1 Robot) for RL-Lab v3.

All core/ engine modules remain 100% morphology-agnostic; this module binds the
live platform instance to a single active robot so CLI, Studio API, and Web UI
stay focused and clutter-free. Updated atomically by `onboarding.activate_robot()`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from core.robot_spec import RobotSpec

ACTIVE_ROBOT: str | None = "wheel_biped_ref"
ACTIVE_ROBOT_TITLE: str = "Wheel-Biped Reference (6-DOF)"
ACTIVE_ROBOT_DESCRIPTION: str = "6-DOF wheel-biped reference robot (legs PositionPD + wheels VelocityPI)"


def load_robot_spec_module(robot_id: str) -> Any:
    """Import (or reload) robots.<robot_id>.spec dynamically."""
    mod_name = f"robots.{robot_id}.spec"
    mod = importlib.import_module(mod_name)
    return importlib.reload(mod)


def load_robot_spec(robot_id: str) -> RobotSpec:
    """Construct a fresh RobotSpec for any robot under robots/<robot_id>/spec.py."""
    mod = load_robot_spec_module(robot_id)
    for fn_name in ("build_robot_spec", f"make_{robot_id}_spec", "make_wheel_biped_spec", "build_spec"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn()
    for attr_name in ("ROBOT_SPEC", "WHEEL_BIPED_SPEC", "SPEC"):
        obj = getattr(mod, attr_name, None)
        if isinstance(obj, RobotSpec):
            return obj
    raise AttributeError(f"robots.{robot_id}.spec does not expose build_robot_spec() or ROBOT_SPEC")


def get_active_robot_spec() -> RobotSpec:
    """Return a fresh RobotSpec instance for the single active robot of this platform."""
    return load_robot_spec(ACTIVE_ROBOT)


def get_active_robot_info() -> dict[str, Any]:
    """Return structured metadata describing the single active robot."""
    spec = get_active_robot_spec()
    research_dir = Path(__file__).resolve().parent
    spec_path = research_dir / "robots" / spec.name / "spec.py"
    return {
        "name": spec.name,
        "title": ACTIVE_ROBOT_TITLE,
        "description": ACTIVE_ROBOT_DESCRIPTION,
        "dof": int(spec.num_joints),
        "joint_names": list(spec.all_joint_names()),
        "joint_groups": [g.to_dict() for g in spec.joint_groups],
        "contact_groups": [c.to_dict() for c in spec.contact_groups],
        "usd_path": spec.usd_path,
        "mjcf_path": spec.mjcf_path,
        "spec_path": str(spec_path),
        "sim_dt": float(spec.sim_dt),
        "decimation": int(spec.decimation),
        "control_hz": round(1.0 / max(float(spec.step_dt), 1e-6), 2),
        "spawn_pos": [float(v) for v in spec.spawn_pos],
    }


__all__ = [
    "ACTIVE_ROBOT",
    "ACTIVE_ROBOT_TITLE",
    "ACTIVE_ROBOT_DESCRIPTION",
    "load_robot_spec_module",
    "load_robot_spec",
    "get_active_robot_spec",
    "get_active_robot_info",
]
