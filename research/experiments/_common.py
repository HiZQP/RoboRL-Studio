"""Shared concise builders for RL-Lab v3 experiments (skipped by experiment discovery)."""

from __future__ import annotations

from typing import Any

import torch

from algos import ActorCriticGRU, ActorCriticMLP, PPO, PPOConfig
from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
from core.sensors import ContactSensorSpec, EncoderSensorSpec, IMUSensorSpec, RayCasterSpec
from tasks.rewards import (
    action_rate,
    action_smoothness,
    alive,
    joint_vel_l2,
    leg_symmetry,
    orientation_flat,
    torque_l2,
    track_ang_vel,
    track_height,
    track_lin_vel,
    track_roll_pitch,
    upper_hold,
)


def wheel_biped_sensors(with_height_scan: bool = False) -> list[Any]:
    specs: list[Any] = [
        IMUSensorSpec(name="imu", gyro_noise_std=0.02, attitude_noise_std=0.01),
        EncoderSensorSpec(name="encoder", pos_noise_std=0.005, vel_noise_std=0.05),
        ContactSensorSpec(name="contact"),
    ]
    if with_height_scan:
        specs.append(
            RayCasterSpec(
                name="height_scan",
                nx=5,
                ny=3,
                size=(1.0, 0.6),
                resolution=0.25,
                use_isaac_raycaster=False,
            )
        )
    return specs


def wheel_biped_obs_pipeline(
    *,
    history_imu: int = 2,
    history_legs: int = 2,
    include_proj_grav: bool = True,
    include_wheel_q: bool = False,
    include_height_scan: bool = False,
    include_upper: bool = False,
) -> ObsPipeline:
    policy_terms: list[ObsTerm] = [
        ObsTerm("imu_rp", lambda s: torch.stack([s.sensor("imu", "roll"), s.sensor("imu", "pitch")], dim=-1), history=history_imu, unit="rad", component_names=("roll", "pitch")),
        ObsTerm("imu_ang_vel", "imu.ang_vel_b", scale=0.25, history=history_imu, unit="rad/s", component_names=("x", "y", "z")),
    ]
    if include_proj_grav:
        policy_terms.append(ObsTerm("proj_grav", "imu.projected_gravity", history=1, unit="g", component_names=("x", "y", "z")))
    policy_terms.extend(
        [
            ObsTerm("leg_q", "joint_pos", group="legs", history=history_legs, unit="rad"),
            ObsTerm("leg_qd", "joint_vel", group="legs", scale=0.1, history=history_legs, unit="rad/s"),
            ObsTerm("wheel_qd", "joint_vel", group="wheels", scale=0.05, history=2, unit="rad/s"),
        ]
    )
    if include_wheel_q:
        policy_terms.append(ObsTerm("wheel_q", "joint_pos", group="wheels", scale=0.1, history=1, unit="rad"))
    if include_upper:
        policy_terms.extend(
            [
                ObsTerm("upper_q", "joint_pos", group="upper", history=2, unit="rad"),
                ObsTerm("upper_qd", "joint_vel", group="upper", scale=0.1, history=2, unit="rad/s"),
            ]
        )
    if include_height_scan:
        policy_terms.append(ObsTerm("height_scan", "height_scan.height_scan", scale=1.0, history=1, unit="m"))
    policy_terms.extend(
        [
            ObsTerm("prev_action", "last_action", history=1, unit="norm"),
            ObsTerm("cmd", "command", history=1, unit="cmd"),
        ]
    )

    critic_terms: list[ObsTerm] = list(policy_terms) + [
        ObsTerm("base_lin_vel", "lin_vel_b", scale=0.5, history=1, unit="m/s", component_names=("x", "y", "z")),
        ObsTerm("base_height", lambda s: s.root_height.unsqueeze(-1), scale=1.0, history=1, unit="m", component_names=("z",)),
        ObsTerm("wheel_contact", lambda s: s.contact_support("wheels").float().unsqueeze(-1), history=1, unit="bool", component_names=("support",)),
    ]
    return ObsPipeline(
        {
            "policy": ObsGroup("policy", policy_terms, enable_noise=True),
            "critic": ObsGroup("critic", critic_terms, enable_noise=False),
        }
    )


def wheel_biped_reward_fns(
    weights: dict[str, float] | None = None,
    *,
    include_upper: bool = False,
) -> dict[str, Any]:
    all_fns: dict[str, Any] = {
        "track_lin_vel": track_lin_vel,
        "track_ang_vel": track_ang_vel,
        "track_height": track_height,
        "track_roll_pitch": track_roll_pitch,
        "orientation": orientation_flat,
        "action_rate": action_rate,
        "action_smoothness": action_smoothness,
        "torque_l2": torque_l2,
        "joint_vel_l2": joint_vel_l2,
        "leg_symmetry": leg_symmetry,
        "alive": alive,
    }
    if include_upper:
        all_fns["upper_hold"] = upper_hold
    if weights is None:
        return all_fns
    unknown = [k for k in weights if k not in all_fns]
    if unknown:
        raise KeyError(f"Unknown reward term(s) {unknown}; available: {sorted(all_fns.keys())}")
    return {k: all_fns[k] for k in weights}


def build_ppo_for_env(
    cfg: Any,
    env: Any,
    *,
    recurrent: bool = False,
    symmetry_fn: Any = None,
    symmetry_coef: float = 0.0,
) -> PPO:
    ac = cfg.algo
    critic_hidden = getattr(ac, "critic_hidden_dims", None)
    norm_eps = float(getattr(ac, "norm_eps", 1e-2))
    if recurrent or str(ac.name).lower() == "ppo_gru":
        policy = ActorCriticGRU(
            actor_dim=env.obs_dim,
            critic_dim=env.critic_dim,
            action_dim=env.action_dim,
            rnn_hidden=int(getattr(ac, "rnn_hidden", 128)),
            rnn_layers=int(getattr(ac, "rnn_layers", 1)),
            mlp_dims=tuple(ac.hidden_dims[-2:] if len(ac.hidden_dims) >= 2 else (128, 64)),
            activation=ac.activation,
            init_noise_std=ac.init_noise_std,
            empirical_norm=ac.empirical_norm,
            critic_hidden_dims=tuple(critic_hidden) if critic_hidden is not None else None,
            norm_eps=norm_eps,
        )
    else:
        policy = ActorCriticMLP(
            actor_dim=env.obs_dim,
            critic_dim=env.critic_dim,
            action_dim=env.action_dim,
            hidden_dims=tuple(ac.hidden_dims),
            activation=ac.activation,
            init_noise_std=ac.init_noise_std,
            empirical_norm=ac.empirical_norm,
            critic_hidden_dims=tuple(critic_hidden) if critic_hidden is not None else None,
            norm_eps=norm_eps,
        )
    ppo_cfg = PPOConfig(
        lr=ac.lr,
        gamma=ac.gamma,
        lam=ac.lam,
        clip_param=ac.clip_param,
        value_loss_coef=ac.value_loss_coef,
        entropy_coef=ac.entropy_coef,
        desired_kl=ac.desired_kl,
        kl_schedule=ac.schedule,
        max_grad_norm=ac.max_grad_norm,
        num_epochs=ac.num_learning_epochs,
        num_mini_batches=ac.num_mini_batches,
        symmetry_coef=symmetry_coef,
    )
    return PPO(policy, ppo_cfg, device=env.device, symmetry_fn=symmetry_fn)
