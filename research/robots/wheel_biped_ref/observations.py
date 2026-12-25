"""观测固定入口 — wheel_biped_ref (6-DOF 轮足参考机器人)。"""

from __future__ import annotations

from typing import Any

import torch

from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
from core.robot_spec import RobotSpec


def build_obs_pipeline(cfg: Any, spec: RobotSpec) -> ObsPipeline:
    """构建非对称 Actor / Critic 观测管道（IMU + 腿部位置/速度 + 轮速 + 上步动作 + 指令）。"""
    policy_terms = [
        ObsTerm(
            "imu_rp",
            lambda s: torch.stack([s.sensor("imu", "roll"), s.sensor("imu", "pitch")], dim=-1),
            history=2,
            unit="rad",
            component_names=("roll", "pitch"),
        ),
        ObsTerm("imu_ang_vel", "imu.ang_vel_b", scale=0.25, history=2, unit="rad/s", component_names=("x", "y", "z")),
        ObsTerm("proj_grav", "imu.projected_gravity", history=1, unit="g", component_names=("x", "y", "z")),
        ObsTerm("legs_q", "joint_pos", group="legs", history=2, unit="rad"),
        ObsTerm("legs_qd", "joint_vel", group="legs", scale=0.1, history=2, unit="rad/s"),
        ObsTerm("wheels_qd", "joint_vel", group="wheels", scale=0.05, history=2, unit="rad/s"),
        ObsTerm("prev_action", "last_action", history=1, unit="norm"),
        ObsTerm("cmd", "command", history=1, unit="cmd"),
    ]
    critic_terms = list(policy_terms) + [
        ObsTerm("base_lin_vel", "lin_vel_b", scale=0.5, history=1, unit="m/s", component_names=("x", "y", "z")),
        ObsTerm("base_height", lambda s: s.root_height.unsqueeze(-1), scale=1.0, history=1, unit="m", component_names=("z",)),
        ObsTerm(
            "wheel_contact",
            lambda s: s.contact_support("wheels").float().unsqueeze(-1),
            history=1,
            unit="bool",
            component_names=("wheels",),
        ),
    ]
    return ObsPipeline(
        {
            "policy": ObsGroup("policy", policy_terms, enable_noise=True),
            "critic": ObsGroup("critic", critic_terms, enable_noise=False),
        }
    )
