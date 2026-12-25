"""2-DOF Cartpole PPO baseline experiment."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.config import AlgoCfg, BaseExperimentCfg, cfg_field
from core.control_pipeline import CompositeActionMapper, CompositeController, ControlPipeline, DirectTorqueMapper, TorquePassthrough
from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
from core.sensors import EncoderSensorSpec
from core.task_env import TaskEnv
from experiments._common import build_ppo_for_env
from tests.fixtures.robots.cartpole_demo import make_cartpole_spec
from tasks.commands import CartpoleCommandSampler
from tasks.rewards import action_rate, alive, pole_upright
from tasks.terminations import pole_angle_limit
from tasks.terrains import FlatTerrain


@dataclass
class CartpolePPOCfg(BaseExperimentCfg):
    id: str = cfg_field("cartpole_ppo", group="meta", readonly=True)
    title: str = cfg_field("Cartpole 2-DOF PPO Baseline", group="meta", readonly=True)
    description: str = cfg_field("Ultra-fast 2-DOF cartpole stabilization validation task.", group="meta", readonly=True)
    robot: str = cfg_field("cartpole_demo", group="meta", readonly=True)
    num_envs: int = cfg_field(256, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(30, group="training", min_val=1, max_val=2000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    algo: AlgoCfg = field(default_factory=lambda: AlgoCfg(hidden_dims=[64, 64], lr=1e-3, init_noise_std=0.4))
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: {"pole_upright": 2.0, "alive": 0.5, "action_rate": -0.02},
        group="rewards",
    )
    eval_suites: list[str] = cfg_field(default_factory=lambda: ["cartpole_hold"], group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: ["cartpole", "2dof", "baseline"], group="meta")


def build_env(cfg: CartpolePPOCfg, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
    spec = make_cartpole_spec()
    obs = ObsPipeline(
        {
            "policy": ObsGroup(
                "policy",
                [
                    ObsTerm("cart_q", "joint_pos", group="cart", unit="m"),
                    ObsTerm("cart_qd", "joint_vel", group="cart", scale=0.2, unit="m/s"),
                    ObsTerm("pole_q", "joint_pos", group="pole", unit="rad"),
                    ObsTerm("pole_qd", "joint_vel", group="pole", scale=0.2, unit="rad/s"),
                    ObsTerm("cmd", "command", unit="m"),
                ],
                enable_noise=False,
            ),
        }
    )
    ctrl = ControlPipeline(
        mapper=CompositeActionMapper([DirectTorqueMapper(group="cart", scale=1.0)]),
        controller=CompositeController(controllers=[TorquePassthrough(group="cart")]),
        compile_fast=cfg.compile_control,
    )
    return TaskEnv(
        robot_spec=spec,
        sensors=[EncoderSensorSpec(name="encoder")],
        obs_pipeline=obs,
        control_pipeline=ctrl,
        rewards={"pole_upright": pole_upright, "alive": alive, "action_rate": action_rate},
        reward_weights=cfg.rewards,
        terminations={"pole_limit": pole_angle_limit},
        command_sampler=CartpoleCommandSampler(),
        terrain=FlatTerrain(),
        num_envs=cfg.num_envs,
        episode_length_s=10.0,
        device=device,
        sim_backend=sim_backend,
        gui=cfg.gui,
        seed=cfg.seed,
    )


def build_algo(cfg: CartpolePPOCfg, env: TaskEnv):
    return build_ppo_for_env(cfg, env)
