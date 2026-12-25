"""Robot packages under /workspace/v3/research/robots/."""

from __future__ import annotations

from pathlib import Path

from core.robot_spec import RobotSpec

from .wheel_biped_ref.spec import WHEEL_BIPED_SPEC, make_wheel_biped_spec

_ROBOTS_DIR = Path(__file__).resolve().parent


def list_robots() -> list[str]:
    names: list[str] = []
    for child in sorted(_ROBOTS_DIR.iterdir()):
        if child.is_dir() and not child.name.startswith(("_", ".")) and (child / "spec.py").exists():
            names.append(child.name)
    return names


def get_robot_spec(name: str | None = None) -> RobotSpec:
    from active_robot import ACTIVE_ROBOT, load_robot_spec

    target = name or ACTIVE_ROBOT
    if target not in list_robots():
        raise KeyError(f"Unknown robot '{target}'. Available: {list_robots()}")
    return load_robot_spec(target)


__all__ = [
    "WHEEL_BIPED_SPEC",
    "get_robot_spec",
    "list_robots",
    "make_wheel_biped_spec",
]
