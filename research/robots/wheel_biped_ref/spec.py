"""RobotSpec for 6-DOF wheel_biped_ref (legs + wheels)."""

from __future__ import annotations

import math
from pathlib import Path

from core.robot_spec import ContactGroup, JointGroup, LinearDamping, RobotSpec

_DIR = Path(__file__).resolve().parent


def make_wheel_biped_spec() -> RobotSpec:
    return RobotSpec(
        name="wheel_biped_ref",
        usd_path=str(_DIR / "wheel_biped_ref.usd"),
        mjcf_path=str(_DIR / "wheel_biped_ref.xml"),
        sim_dt=0.002,
        decimation=10,
        spawn_pos=(0.0, 0.0, 0.56),
        joint_groups=[
            JointGroup(
                name="legs",
                joint_names=("leg_L_hip", "leg_L_knee", "leg_R_hip", "leg_R_knee"),
                offset=0.0,
                limit=[(-1.2, 1.4), (-2.2, -0.15), (-1.2, 1.4), (-2.2, -0.15)],
                max_vel=15.0,
                max_torque=60.0,
                default_pos=[0.55, -1.10, 0.55, -1.10],
            ),
            JointGroup(
                name="wheels",
                joint_names=("wheel_L", "wheel_R"),
                offset=0.0,
                limit=(-1e6, 1e6),
                max_vel=30.0,
                max_torque=25.0,
                default_pos=[0.0, 0.0],
            ),
        ],
        contact_groups=[
            ContactGroup(
                name="wheels",
                body_patterns=("wheel_L_link", "wheel_R_link"),
                force_threshold=1.0,
                illegal=False,
            ),
            ContactGroup(
                name="illegal",
                body_patterns=("base_link", "thigh_L", "thigh_R", "shin_L", "shin_R"),
                force_threshold=5.0,
                illegal=True,
            ),
        ],
        passive_elements=[
            LinearDamping(name="leg_passive_damp", group="legs", damping=0.08),
            LinearDamping(name="wheel_bearing_damp", group="wheels", damping=0.02),
        ],
        default_env_spacing=2.5,
        solver_pos_iters=8,
        solver_vel_iters=2,
        base_body_name="base_link",
        fix_root_link=False,
        support_footprint_xy=((0.0, 0.22), (0.0, -0.22)),
        nominal_height=0.54,
        eval_vel_target=0.6,
        eval_push_vel=0.35,
    )


ROBOT_TITLE = "Wheel-Biped Reference (6-DOF)"
ROBOT_DESCRIPTION = "6-DOF 轮足参考机器人（双腿 4 关节 PositionPD + 双轮 2 关节 VelocityPI / DirectTorque）"
build_robot_spec = make_wheel_biped_spec
WHEEL_BIPED_SPEC = make_wheel_biped_spec()
ROBOT_SPEC = WHEEL_BIPED_SPEC
