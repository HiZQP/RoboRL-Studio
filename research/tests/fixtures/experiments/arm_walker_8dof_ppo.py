"""8-DOF Arm-Walker heterogeneous robot PPO baseline (proving zero hardcoded indices)."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.config import AlgoCfg, BaseExperimentCfg, cfg_field
from core.control_pipeline import (
    CompositeActionMapper,
    CompositeController,
    ControlPipeline,
    PositionPD,
    PositionResidualMapper,
    VelocityPI,
    VelocityTargetMapper,
)
from core.task_env import TaskEnv
from experiments._common import build_ppo_for_env, wheel_biped_obs_pipeline, wheel_biped_reward_fns, wheel_biped_sensors
from tests.fixtures.robots.arm_walker_8dof import make_arm_walker_spec
from tasks.commands import PlanarVel6DCommandSampler
from tasks.terminations import height_bounds, illegal_contact, tilt_limit
from tasks.terrains import FlatTerrain


@dataclass
class ArmWalker8DOFPPO(BaseExperimentCfg):
    id: str = cfg_field("arm_walker_8dof_ppo", group="meta", readonly=True)
    title: str = cfg_field("Arm-Walker 8-DOF Heterogeneous PPO", group="meta", readonly=True)
    description: str = cfg_field("8-DOF robot (upper turret+arm, wheels, legs in distinct order) proving zero hardcoded joint indices.", group="meta", readonly=True)
    robot: str = cfg_field("arm_walker_8dof", group="meta", readonly=True)
    num_envs: int = cfg_field(256, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(40, group="training", min_val=1, max_val=5000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    algo: AlgoCfg = field(default_factory=lambda: AlgoCfg(hidden_dims=[256, 128, 64], lr=3e-4))
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: {
            "track_lin_vel": 1.8,
            "track_ang_vel": 0.6,
            "track_height": 1.2,
            "track_roll_pitch": 0.8,
            "upper_hold": 1.5,
            "orientation": -2.5,
            "action_rate": -0.02,
            "action_smoothness": -0.01,
            "torque_l2": -1e-4,
            "joint_vel_l2": -5e-4,
            "leg_symmetry": -0.4,
            "alive": 1.0,
        },
        group="rewards",
    )
    eval_suites: list[str] = cfg_field(default_factory=lambda: ["balance", "arm_hold"], group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: ["arm_walker", "8dof", "heterogeneous"], group="meta")


def build_env(cfg: ArmWalker8DOFPPO, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
    spec = make_arm_walker_spec()
    ctrl = ControlPipeline(
        mapper=CompositeActionMapper(
            [
                PositionResidualMapper(group="upper", scale=0.6),
                VelocityTargetMapper(group="wheels", scale=0.6),
                PositionResidualMapper(group="legs", scale=0.55),
            ]
        ),
        controller=CompositeController(
            controllers=[
                PositionPD(group="upper", kp=35.0, kd=2.0),
                VelocityPI(group="wheels", kv=1.8, ki=0.05),
                PositionPD(group="legs", kp=65.0, kd=3.5),
            ]
        ),
        compile_fast=cfg.compile_control,
    )
    return TaskEnv(
        robot_spec=spec,
        sensors=wheel_biped_sensors(with_height_scan=False),
        obs_pipeline=wheel_biped_obs_pipeline(history_imu=2, history_legs=2, include_upper=True),
        control_pipeline=ctrl,
        rewards=wheel_biped_reward_fns(cfg.rewards, include_upper=True),
        reward_weights=cfg.rewards,
        terminations={"tilt": tilt_limit, "height": height_bounds, "contact": illegal_contact},
        command_sampler=PlanarVel6DCommandSampler(vx_range=(-0.4, 0.7)),
        terrain=FlatTerrain(),
        num_envs=cfg.num_envs,
        episode_length_s=15.0,
        device=device,
        sim_backend=sim_backend,
        gui=cfg.gui,
        seed=cfg.seed,
    )


def build_algo(cfg: ArmWalker8DOFPPO, env: TaskEnv):
    return build_ppo_for_env(cfg, env)
