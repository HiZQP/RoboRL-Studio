"""6-DOF Wheel-Biped PPO with DirectTorque control (swaps ONLY ControlPipeline)."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.config import AlgoCfg, BaseExperimentCfg, cfg_field, register_experiment
from core.control_pipeline import (
    CompositeActionMapper,
    CompositeController,
    ControlPipeline,
    DirectTorqueMapper,
    TorquePassthrough,
)
from core.task_env import TaskEnv
from experiments._common import build_ppo_for_env, wheel_biped_obs_pipeline, wheel_biped_reward_fns, wheel_biped_sensors
from robots.wheel_biped_ref import make_wheel_biped_spec
from tasks.commands import PlanarVel6DCommandSampler
from tasks.terminations import height_bounds, illegal_contact, tilt_limit
from tasks.terrains import FlatTerrain


@register_experiment
@dataclass
class WheelBipedTorqueCfg(BaseExperimentCfg):
    id: str = cfg_field("wheel_biped_torque", group="meta", readonly=True)
    title: str = cfg_field("Wheel-Biped 6-DOF (Direct Torque)", group="meta", readonly=True)
    description: str = cfg_field("Same 6-DOF robot swapping ONLY ControlPipeline to DirectTorque.", group="meta", readonly=True)
    robot: str = cfg_field("wheel_biped_ref", group="meta", readonly=True)
    num_envs: int = cfg_field(256, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(50, group="training", min_val=1, max_val=5000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    torque_scale: float = cfg_field(0.75, group="control", min_val=0.1, max_val=1.0)
    algo: AlgoCfg = field(default_factory=lambda: AlgoCfg(hidden_dims=[256, 128, 64], lr=3e-4))
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: {
            "track_lin_vel": 2.0,
            "track_ang_vel": 0.8,
            "track_height": 1.2,
            "track_roll_pitch": 0.8,
            "orientation": -2.5,
            "action_rate": -0.02,
            "action_smoothness": -0.01,
            "torque_l2": -2e-4,
            "joint_vel_l2": -5e-4,
            "leg_symmetry": -0.4,
            "alive": 1.0,
        },
        group="rewards",
    )
    eval_suites: list[str] = cfg_field(default_factory=lambda: ["balance", "vel_track"], group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: ["wheel_biped", "torque", "6dof"], group="meta")


def build_env(cfg: WheelBipedTorqueCfg, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
    spec = make_wheel_biped_spec()
    ctrl = ControlPipeline(
        mapper=CompositeActionMapper(
            [
                DirectTorqueMapper(group="legs", scale=cfg.torque_scale),
                DirectTorqueMapper(group="wheels", scale=cfg.torque_scale),
            ]
        ),
        controller=CompositeController(
            controllers=[
                TorquePassthrough(group="legs"),
                TorquePassthrough(group="wheels"),
            ]
        ),
        compile_fast=cfg.compile_control,
    )
    return TaskEnv(
        robot_spec=spec,
        sensors=wheel_biped_sensors(with_height_scan=False),
        obs_pipeline=wheel_biped_obs_pipeline(history_imu=2, history_legs=2, include_proj_grav=True),
        control_pipeline=ctrl,
        rewards=wheel_biped_reward_fns(cfg.rewards),
        reward_weights=cfg.rewards,
        terminations={"tilt": tilt_limit, "height": height_bounds, "contact": illegal_contact},
        command_sampler=PlanarVel6DCommandSampler(),
        terrain=FlatTerrain(),
        num_envs=cfg.num_envs,
        episode_length_s=15.0,
        device=device,
        sim_backend=sim_backend,
        gui=cfg.gui,
        seed=cfg.seed,
    )


def build_algo(cfg: WheelBipedTorqueCfg, env: TaskEnv):
    return build_ppo_for_env(cfg, env)
