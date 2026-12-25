"""RobotSpec for 2-DOF cartpole_demo (cart_slider + pole_hinge)."""

from __future__ import annotations

import math
from pathlib import Path

from core.robot_spec import JointGroup, RobotSpec

_DIR = Path(__file__).resolve().parent


def make_cartpole_spec() -> RobotSpec:
    return RobotSpec(
        name="cartpole_demo",
        usd_path=str(_DIR / "cartpole_demo.usd"),
        mjcf_path=str(_DIR / "cartpole_demo.xml"),
        sim_dt=0.005,
        decimation=4,
        spawn_pos=(0.0, 0.0, 1.0),
        joint_groups=[
            JointGroup(
                name="cart",
                joint_names=("cart_slider",),
                offset=0.0,
                limit=(-3.0, 3.0),
                max_vel=10.0,
                max_torque=50.0,
                default_pos=0.0,
            ),
            JointGroup(
                name="pole",
                joint_names=("pole_hinge",),
                offset=0.0,
                limit=(-math.pi, math.pi),
                max_vel=20.0,
                max_torque=0.0,
                default_pos=0.0,
            ),
        ],
        contact_groups=[],
        passive_elements=[],
        default_env_spacing=4.0,
        solver_pos_iters=4,
        solver_vel_iters=0,
        base_body_name="rail_link",
        fix_root_link=True,
    )


CARTPOLE_SPEC = make_cartpole_spec()
