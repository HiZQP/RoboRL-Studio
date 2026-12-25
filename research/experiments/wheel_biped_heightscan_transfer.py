"""6-DOF Wheel-Biped with RayCaster height scan + history/obs change for --transfer auto."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.config import AlgoCfg, BaseExperimentCfg, cfg_field, register_experiment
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
from robots.wheel_biped_ref import make_wheel_biped_spec
from tasks.commands import PlanarVel6DCommandSampler
from tasks.terminations import height_bounds, illegal_contact, terrain_boundary_complete, tilt_limit
from tasks.terrains import MixedResearchTerrain


@register_experiment
@dataclass
class WheelBipedHeightScanTransferCfg(BaseExperimentCfg):
    id: str = cfg_field("wheel_biped_heightscan_transfer", group="meta", readonly=True)
    title: str = cfg_field("Wheel-Biped HeightScan + Auto Transfer", group="meta", readonly=True)
    description: str = cfg_field(
        "Adds RayCaster height scan, increases IMU/leg history 2->3, adds wheel_q, drops proj_grav for --transfer auto.",
        group="meta",
        readonly=True,
    )
    robot: str = cfg_field("wheel_biped_ref", group="meta", readonly=True)
    num_envs: int = cfg_field(256, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(40, group="training", min_val=1, max_val=5000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    history_len: int = cfg_field(3, group="obs", min_val=1, max_val=8)
    algo: AlgoCfg = field(default_factory=lambda: AlgoCfg(hidden_dims=[256, 128, 64], lr=2e-4))
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: {
            "track_lin_vel": 2.2,
            "track_ang_vel": 0.8,
            "track_height": 1.4,
            "track_roll_pitch": 0.8,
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
    eval_suites: list[str] = cfg_field(default_factory=lambda: ["balance", "terrain_traverse"], group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: ["wheel_biped", "heightscan", "transfer", "terrain"], group="meta")


def build_env(cfg: WheelBipedHeightScanTransferCfg, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
    spec = make_wheel_biped_spec()
    ctrl = ControlPipeline(
        mapper=CompositeActionMapper(
            [
                PositionResidualMapper(group="legs", scale=0.55),
                VelocityTargetMapper(group="wheels", scale=0.6),
            ]
        ),
        controller=CompositeController(
            controllers=[
                PositionPD(group="legs", kp=65.0, kd=3.5),
                VelocityPI(group="wheels", kv=1.8, ki=0.05),
            ]
        ),
        compile_fast=cfg.compile_control,
    )
    return TaskEnv(
        robot_spec=spec,
        sensors=wheel_biped_sensors(with_height_scan=True),
        obs_pipeline=wheel_biped_obs_pipeline(
            history_imu=cfg.history_len,
            history_legs=cfg.history_len,
            include_proj_grav=False,
            include_wheel_q=True,
            include_height_scan=True,
        ),
        control_pipeline=ctrl,
        rewards=wheel_biped_reward_fns(cfg.rewards),
        reward_weights=cfg.rewards,
        terminations={"tilt": tilt_limit, "height": height_bounds, "contact": illegal_contact},
        truncations={"terrain_complete": terrain_boundary_complete},
        command_sampler=PlanarVel6DCommandSampler(),
        terrain=MixedResearchTerrain(),
        num_envs=cfg.num_envs,
        episode_length_s=15.0,
        device=device,
        sim_backend=sim_backend,
        gui=cfg.gui,
        seed=cfg.seed,
    )


def build_algo(cfg: WheelBipedHeightScanTransferCfg, env: TaskEnv):
    return build_ppo_for_env(cfg, env)
