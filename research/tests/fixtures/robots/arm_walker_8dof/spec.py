"""RobotSpec for 8-DOF arm_walker_8dof with deliberately different joint order from wheel_biped_ref."""

from __future__ import annotations

from pathlib import Path

from core.robot_spec import ContactGroup, JointGroup, LinearDamping, RobotSpec

_DIR = Path(__file__).resolve().parent


def make_arm_walker_spec() -> RobotSpec:
    return RobotSpec(
        name="arm_walker_8dof",
        usd_path=str(_DIR / "arm_walker_8dof.usd"),
        mjcf_path=str(_DIR / "arm_walker_8dof.xml"),
        sim_dt=0.002,
        decimation=10,
        spawn_pos=(0.0, 0.0, 0.56),
        # Deliberately distinct order: upper first, then wheels (R before L), then legs (R before L)
        joint_groups=[
            JointGroup(
                name="upper",
                joint_names=("arm_yaw", "arm_pitch"),
                offset=0.0,
                limit=[(-1.57, 1.57), (-1.2, 1.2)],
                max_vel=10.0,
                max_torque=20.0,
                default_pos=[0.0, -0.35],
            ),
            JointGroup(
                name="wheels",
                joint_names=("wheel_R", "wheel_L"),
                offset=0.0,
                limit=(-1e6, 1e6),
                max_vel=30.0,
                max_torque=25.0,
                default_pos=[0.0, 0.0],
            ),
            JointGroup(
                name="legs",
                joint_names=("leg_R_hip", "leg_R_knee", "leg_L_hip", "leg_L_knee"),
                offset=0.0,
                limit=[(-1.2, 1.4), (-2.2, -0.15), (-1.2, 1.4), (-2.2, -0.15)],
                max_vel=15.0,
                max_torque=60.0,
                default_pos=[0.55, -1.10, 0.55, -1.10],
            ),
        ],
        contact_groups=[
            ContactGroup(
                name="wheels",
                body_patterns=("wheel_R_link", "wheel_L_link"),
                force_threshold=1.0,
                illegal=False,
            ),
            ContactGroup(
                name="illegal",
                body_patterns=(
                    "base_link",
                    "turret_link",
                    "arm_link",
                    "thigh_L",
                    "thigh_R",
                    "shin_L",
                    "shin_R",
                ),
                force_threshold=5.0,
                illegal=True,
            ),
        ],
        passive_elements=[
            LinearDamping(name="upper_damp", group="upper", damping=0.06),
            LinearDamping(name="leg_damp", group="legs", damping=0.08),
            LinearDamping(name="wheel_damp", group="wheels", damping=0.02),
        ],
        default_env_spacing=2.5,
        solver_pos_iters=8,
        solver_vel_iters=2,
        base_body_name="base_link",
        fix_root_link=False,
    )


ARM_WALKER_SPEC = make_arm_walker_spec()
