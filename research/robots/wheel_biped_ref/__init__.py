"""Robot package: wheel_biped_ref (5 fixed entry modules + symmetry)."""

from .control import build_control_pipeline
from .dr import build_dr_pipeline
from .observations import build_obs_pipeline
from .sensors import build_sensors
from .spec import (
    ROBOT_DESCRIPTION,
    ROBOT_SPEC,
    ROBOT_TITLE,
    WHEEL_BIPED_SPEC,
    build_robot_spec,
    make_wheel_biped_spec,
)
from .symmetry import build_wheel_biped_symmetry_fn

__all__ = [
    "ROBOT_TITLE",
    "ROBOT_DESCRIPTION",
    "ROBOT_SPEC",
    "WHEEL_BIPED_SPEC",
    "build_robot_spec",
    "make_wheel_biped_spec",
    "build_wheel_biped_symmetry_fn",
    "build_sensors",
    "build_obs_pipeline",
    "build_control_pipeline",
    "build_dr_pipeline",
]
