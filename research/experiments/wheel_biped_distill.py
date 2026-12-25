"""Teacher-Student DAgger Distillation experiment for wheel_biped_ref."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from algos import ActorCriticMLP, DistillConfig, Distiller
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
from core.session import LabSession
from core.task_env import TaskEnv
from experiments._common import wheel_biped_obs_pipeline, wheel_biped_reward_fns, wheel_biped_sensors
from robots.wheel_biped_ref import make_wheel_biped_spec
from tasks.commands import PlanarVel6DCommandSampler
from tasks.terminations import height_bounds, illegal_contact, tilt_limit
from tasks.terrains import FlatTerrain


@register_experiment
@dataclass
class WheelBipedDistillCfg(BaseExperimentCfg):
    id: str = cfg_field("wheel_biped_distill", group="meta", readonly=True)
    title: str = cfg_field("Wheel-Biped Teacher-Student Distillation", group="meta", readonly=True)
    description: str = cfg_field("DAgger MSE/KL policy distillation from privileged teacher to deployable student.", group="meta", readonly=True)
    robot: str = cfg_field("wheel_biped_ref", group="meta", readonly=True)
    num_envs: int = cfg_field(128, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(20, group="training", min_val=1, max_val=2000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    loss_type: str = cfg_field("mse+kl", group="distill", choices=["mse", "kl", "mse+kl"])
    dagger_beta_start: float = cfg_field(1.0, group="distill", min_val=0.0, max_val=1.0)
    dagger_beta_end: float = cfg_field(0.1, group="distill", min_val=0.0, max_val=1.0)
    algo: AlgoCfg = field(default_factory=lambda: AlgoCfg(name="distill", hidden_dims=[128, 64], lr=1e-3))
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: {
            "track_lin_vel": 2.0,
            "track_ang_vel": 0.6,
            "track_height": 1.0,
            "orientation": -2.0,
            "action_rate": -0.02,
            "torque_l2": -1e-4,
            "joint_vel_l2": -5e-4,
            "alive": 1.0,
        },
        group="rewards",
    )
    eval_suites: list[str] = cfg_field(default_factory=lambda: ["balance", "vel_track"], group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: ["wheel_biped", "distill", "dagger"], group="meta")


def build_env(cfg: WheelBipedDistillCfg, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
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


def build_algo(cfg: WheelBipedDistillCfg, env: TaskEnv, teacher_ckpt: str | None = None) -> Distiller:
    student = ActorCriticMLP(
        actor_dim=env.obs_dim,
        critic_dim=env.critic_dim,
        action_dim=env.action_dim,
        hidden_dims=tuple(cfg.algo.hidden_dims),
        activation=cfg.algo.activation,
        init_noise_std=cfg.algo.init_noise_std,
        empirical_norm=cfg.algo.empirical_norm,
    )
    dcfg = DistillConfig(
        lr=cfg.algo.lr,
        loss_type=cfg.loss_type,
        dagger_beta_start=cfg.dagger_beta_start,
        dagger_beta_end=cfg.dagger_beta_end,
        dagger_decay_iters=max(1, cfg.total_iters),
        teacher_obs_key="policy" if teacher_ckpt else "critic",
        student_obs_key="policy",
    )
    if teacher_ckpt:
        return Distiller.from_teacher_checkpoint(teacher_ckpt, student, cfg=dcfg, device=env.device)
    # Standalone privileged teacher taking full critic obs
    teacher = ActorCriticMLP(
        actor_dim=env.critic_dim,
        critic_dim=env.critic_dim,
        action_dim=env.action_dim,
        hidden_dims=(256, 128, 64),
        activation=cfg.algo.activation,
        empirical_norm=True,
    )
    return Distiller(teacher=teacher, student=student, cfg=dcfg, device=env.device)


def train(
    s: LabSession,
    cfg: WheelBipedDistillCfg,
    *,
    from_ckpt: str | None = None,
    transfer_mode: str = "auto",
) -> dict[str, Any]:
    env = build_env(cfg, sim_backend="isaac", device=s.device)
    distiller = build_algo(cfg, env, teacher_ckpt=from_ckpt)
    s.write_json("interface_schema.json", env.get_interface_schema())
    best_rmse = 1e9
    try:
        for it in s.iterations(cfg.total_iters):
            batch = distiller.collect_rollout(env, cfg.steps_per_env)
            stats = distiller.update(batch)
            s.log(it, stats)
            rmse = float(stats.get("distill/action_rmse", 1e9))
            if rmse < best_rmse:
                best_rmse = rmse
                s.save_checkpoint(distiller, name="model_best.pt", env=env, is_best=True)
        final_ckpt = s.save_checkpoint(distiller, name="model_final.pt", env=env)
        return {"final_ckpt": str(final_ckpt), "best_action_rmse": best_rmse}
    finally:
        env.close()
