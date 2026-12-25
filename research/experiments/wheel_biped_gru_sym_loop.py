"""6-DOF Wheel-Biped GRU PPO + Left-Right Symmetry + Explicit Custom Research Loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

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
from eval.suite import evaluate_policy
from experiments._common import build_ppo_for_env, wheel_biped_obs_pipeline, wheel_biped_reward_fns, wheel_biped_sensors
from robots.wheel_biped_ref import build_wheel_biped_symmetry_fn, make_wheel_biped_spec
from tasks.commands import PlanarVel6DCommandSampler
from tasks.terminations import height_bounds, illegal_contact, tilt_limit
from tasks.terrains import FlatTerrain


@register_experiment
@dataclass
class WheelBipedGRUSymLoopCfg(BaseExperimentCfg):
    id: str = cfg_field("wheel_biped_gru_sym_loop", group="meta", readonly=True)
    title: str = cfg_field("Wheel-Biped GRU + Mirror Symmetry + Custom Loop", group="meta", readonly=True)
    description: str = cfg_field(
        "Recurrent GRU PPO with schema-driven mirror symmetry loss, mid-run dynamic reward curriculum, periodic eval, and degradation rollback.",
        group="meta",
        readonly=True,
    )
    robot: str = cfg_field("wheel_biped_ref", group="meta", readonly=True)
    num_envs: int = cfg_field(256, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(30, group="training", min_val=2, max_val=5000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    eval_interval: int = cfg_field(10, group="training", min_val=1, max_val=500)
    symmetry_coef: float = cfg_field(0.20, group="algo", min_val=0.0, max_val=2.0)
    rollback_drop_ratio: float = cfg_field(0.35, group="loop", min_val=0.05, max_val=0.95)
    test_rollback_iter: int = cfg_field(-1, group="loop", description="Optional iter index to force rollback branch test (-1 disables)")
    algo: AlgoCfg = field(
        default_factory=lambda: AlgoCfg(name="ppo_gru", hidden_dims=[128, 64], lr=3e-4, init_noise_std=0.25)
    )
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: {
            "track_lin_vel": 2.0,
            "track_ang_vel": 0.8,
            "track_height": 1.2,
            "track_roll_pitch": 0.8,
            "orientation": -2.0,
            "action_rate": -0.02,
            "action_smoothness": -0.01,
            "torque_l2": -1e-4,
            "joint_vel_l2": -5e-4,
            "leg_symmetry": -0.4,
            "alive": 1.0,
        },
        group="rewards",
    )
    eval_suites: list[str] = cfg_field(default_factory=lambda: ["balance", "vel_track"], group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: ["wheel_biped", "gru", "symmetry", "custom_loop"], group="meta")


def build_env(cfg: WheelBipedGRUSymLoopCfg, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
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
        obs_pipeline=wheel_biped_obs_pipeline(history_imu=1, history_legs=1, include_proj_grav=True),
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


def build_algo(cfg: WheelBipedGRUSymLoopCfg, env: TaskEnv):
    sym_fn = build_wheel_biped_symmetry_fn(env.get_interface_schema())
    return build_ppo_for_env(cfg, env, recurrent=True, symmetry_fn=sym_fn, symmetry_coef=cfg.symmetry_coef)


def train(
    s: LabSession,
    cfg: WheelBipedGRUSymLoopCfg,
    *,
    from_ckpt: str | None = None,
    transfer_mode: str = "auto",
) -> dict[str, Any]:
    """Explicit research iteration loop: dynamic reward curriculum, periodic eval, best ckpt & rollback."""
    env = build_env(cfg, sim_backend="isaac", device=s.device)
    algo = build_algo(cfg, env)
    s.write_json("interface_schema.json", env.get_interface_schema())

    if from_ckpt:
        s.load_checkpoint(from_ckpt, model=algo.policy, algo=algo, env=env, transfer_mode=transfer_mode)

    best_score = -1e9
    best_snapshot: dict[str, Any] | None = None
    rollback_count = 0
    mid_iter = max(1, cfg.total_iters // 2)
    cur_ori_w = float(cfg.rewards.get("orientation", -2.0))

    try:
        for it in s.iterations(cfg.total_iters):
            # 1. Mid-run dynamic reward weight curriculum mutation
            if it == mid_iter:
                cur_ori_w = cur_ori_w * 1.5
                env.set_reward_weight("orientation", cur_ori_w)
                print(f"[gru_sym_loop] iter={it}: dynamically updated orientation weight -> {cur_ori_w:.3f}")

            rollout = algo.collect_rollout(env, cfg.steps_per_env)
            stats = algo.update(rollout)
            ep_ret = float(stats.get("rollout/ep_return", stats.get("rollout/mean_reward", 0.0)))
            rolled_back = 0.0

            # 2. Best snapshot & degradation rollback guard
            if best_snapshot is None or ep_ret >= best_score:
                best_score = ep_ret
                best_snapshot = copy.deepcopy(algo.state_dict())
                s.save_checkpoint(algo, name="model_best.pt", env=env, is_best=True)
            else:
                degraded = (best_score > 0.5) and (ep_ret < best_score * (1.0 - cfg.rollback_drop_ratio))
                forced = cfg.test_rollback_iter >= 0 and it == cfg.test_rollback_iter
                if degraded or forced:
                    algo.load_state_dict(best_snapshot, load_optimizer=False)
                    algo.scale_lr(0.5)
                    rollback_count += 1
                    rolled_back = 1.0
                    print(f"[gru_sym_loop] iter={it}: rollback #{rollback_count} triggered -> restored best snapshot, lr={algo.lr:.2e}")

            # 3. Periodic standardized physical evaluation
            if cfg.eval_interval > 0 and (it + 1) % cfg.eval_interval == 0:
                ev = evaluate_policy(env, algo.policy, suites=cfg.eval_suites, steps_per_suite=60, out_dir=s.run_dir)
                stats["eval_score"] = float(ev["score"])
                stats["eval/score"] = float(ev["score"])
                stats["eval/survival_rate"] = float(ev["survival_rate"])

            stats["curriculum/orientation_weight"] = cur_ori_w
            stats["loop/rollback_triggered"] = rolled_back
            stats["loop/rollback_count"] = float(rollback_count)
            s.log(it, stats)

            if cfg.save_interval > 0 and (it + 1) % cfg.save_interval == 0:
                s.save_checkpoint(algo, name=f"iter_{it + 1}.pt", env=env)

        ckpt_name = "model_stopped.pt" if getattr(s, "should_stop", False) else "model_final.pt"
        final_ckpt = s.save_checkpoint(algo, name=ckpt_name, env=env)
        return {"final_ckpt": str(final_ckpt), "best_score": best_score, "rollback_count": rollback_count}
    finally:
        env.close()
