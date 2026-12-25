"""8-DOF heterogeneous arm-walker validation robot (upper arm + wheels + legs in distinct joint order)."""

from .spec import ARM_WALKER_SPEC, make_arm_walker_spec

__all__ = ["ARM_WALKER_SPEC", "make_arm_walker_spec"]
