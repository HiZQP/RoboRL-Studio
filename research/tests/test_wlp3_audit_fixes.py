"""Targeted tests for WLP3 migration audit upgrades:
1. Multi-point support footprint terrain spawn height (0 wheel penetration on steep ridge)
2. Zero hardcoded 0.54m/0.20m eval assumptions on a 0.21m-tall robot + eval_mode() DR/noise isolation
3. Joint-name-bound MuJoCo Sim2Sim on reversed/scrambled MJCF order + schema-driven control_spec gains
4. URDF support_footprint_xy inference + BaseAlgo protocol satisfaction
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

RESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(RESEARCH_DIR) not in sys.path or sys.path[0] != str(RESEARCH_DIR):
    sys.path.insert(0, str(RESEARCH_DIR))

from algos import ActorCriticMLP, BaseAlgo, Distiller, PPO
from core.control_pipeline import (
    CompositeActionMapper,
    CompositeController,
    ControlPipeline,
    PositionPD,
    PositionResidualMapper,
    VelocityPI,
    VelocityTargetMapper,
)
from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
from core.robot_spec import JointGroup, RobotSpec
from core.sensors import EncoderSensorSpec, IMUSensorSpec
from core.task_env import TaskEnv
from eval.sim2sim import run_sim2sim
from eval.suite import evaluate_policy
from onboarding import inspect_asset
from robots.wheel_biped_ref import make_wheel_biped_spec
from tasks.commands import PlanarVel6DCommandSampler
from tasks.rewards import alive
from tasks.terrains import BaseTerrain, FlatTerrain, MixedResearchTerrain


class _SteepRidgeTerrain(BaseTerrain):
    """Analytic 35mm / 1.2m cross-slope ridge matching the WLP3 steep-ridge spawn stress test."""

    name = "steep_ridge"

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        y = xy[..., 1]
        return 0.035 * torch.sin(2.0 * math.pi * y / 1.2)

    def spawn(self, scene=None, env=None, *, prim_path="/World/Ground"):
        return [prim_path]


def test_multipoint_support_footprint_spawn_zero_penetration() -> None:
    terrain = _SteepRidgeTerrain()
    footprint = ((0.0, 0.15), (0.0, -0.15))

    # 32 envs spread across y in [-4.5, 4.5] with varied yaw angles
    n = 32
    xs = torch.linspace(-3.0, 3.0, n)
    ys = torch.linspace(-4.5, 4.5, n)
    xy = torch.stack([xs, ys], dim=-1)
    yaws = torch.linspace(0.0, 2.0 * math.pi, n)

    spawn_g = terrain.spawn_height_at(xy, footprint_xy=footprint, yaw=yaws)
    assert spawn_g.shape == (n,)

    # Verify center AND both yaw-rotated wheel positions have height <= spawn_g (zero underground penetration!)
    center_h = terrain.height_at(xy)
    assert bool((spawn_g >= center_h - 1e-6).all())
    for dx, dy in footprint:
        rx = torch.cos(yaws) * dx - torch.sin(yaws) * dy
        ry = torch.sin(yaws) * dx + torch.cos(yaws) * dy
        wheel_xy = torch.stack([xs + rx, ys + ry], dim=-1)
        wheel_g = terrain.height_at(wheel_xy)
        assert bool((spawn_g >= wheel_g - 1e-6).all()), "Uphill wheel penetrated terrain!"

    # Also verify MixedResearchTerrain smooth spawn_flat_radius_m pad
    mt = MixedResearchTerrain(spawn_flat_radius_m=1.5, spawn_blend_m=1.0)
    near_origin = torch.tensor([[0.0, 0.0], [0.5, 0.5], [-1.0, 0.2]])
    assert float(mt.height_at(near_origin).abs().max().item()) < 1e-6
    far_pts = torch.tensor([[4.0, 3.0], [-5.0, 4.0]])
    assert float(mt.height_at(far_pts).abs().max().item()) > 1e-3

    # Also verify TaskEnv._reset_idx uses support_footprint_xy on a 0.21m-tall robot with zero wheel penetration
    small_spec = RobotSpec(
        name="mini_wlp_21cm",
        usd_path="",
        sim_dt=0.002,
        decimation=10,
        spawn_pos=(0.0, 0.0, 0.21),
        joint_groups=[
            JointGroup("legs", ("leg_L_hip", "leg_R_hip"), limit=(-1.0, 1.0), default_pos=0.0),
            JointGroup("wheels", ("wheel_L", "wheel_R"), limit=(-1e6, 1e6), default_pos=0.0),
        ],
        support_footprint_xy=footprint,
        spawn_clearance_m=0.005,
        nominal_height=0.21,
    )
    obs = ObsPipeline({"policy": ObsGroup("policy", [ObsTerm("cmd", "command")])})
    ctrl = ControlPipeline(
        CompositeActionMapper([PositionResidualMapper("legs", scale=0.3), VelocityTargetMapper("wheels", scale=0.5)]),
        CompositeController([PositionPD("legs", kp=30.0, kd=1.5), VelocityPI("wheels", kv=1.0, ki=0.0)]),
    )
    env = TaskEnv(
        robot_spec=small_spec,
        sensors=[EncoderSensorSpec()],
        obs_pipeline=obs,
        control_pipeline=ctrl,
        rewards={"alive": alive},
        reward_weights={"alive": 1.0},
        terminations={},
        command_sampler=PlanarVel6DCommandSampler(height_range=(0.18, 0.24)),
        terrain=terrain,
        num_envs=32,
        device="cpu",
        sim_backend="mock",
    )
    try:
        env.reset()
        root_pos = env.state.root_pos_w
        origins_xy = root_pos[:, :2]
        expected_min_z = terrain.spawn_height_at(origins_xy, footprint_xy=footprint) + 0.21 + 0.005
        assert bool((root_pos[:, 2] >= expected_min_z - 1e-5).all())
    finally:
        env.close()


def test_small_021m_robot_eval_no_hardcoded_heights_and_eval_mode_isolation() -> None:
    small_spec = RobotSpec(
        name="mini_wlp_21cm",
        usd_path="",
        sim_dt=0.002,
        decimation=10,
        spawn_pos=(0.0, 0.0, 0.21),
        joint_groups=[
            JointGroup("legs", ("leg_L_hip", "leg_R_hip"), limit=(-1.0, 1.0), default_pos=0.0),
            JointGroup("wheels", ("wheel_L", "wheel_R"), limit=(-1e6, 1e6), default_pos=0.0),
        ],
        support_footprint_xy=((0.0, 0.15), (0.0, -0.15)),
        nominal_height=0.21,
        min_eval_height=0.095,
        eval_vel_target=0.35,
        eval_push_vel=0.20,
    )
    obs = ObsPipeline(
        {
            "policy": ObsGroup(
                "policy",
                [
                    ObsTerm("imu_rp", lambda s: torch.stack([s.sensor("imu", "roll"), s.sensor("imu", "pitch")], dim=-1), noise_std=0.05),
                    ObsTerm("cmd", "command"),
                ],
                enable_noise=True,
            )
        }
    )
    ctrl = ControlPipeline(
        CompositeActionMapper([PositionResidualMapper("legs", scale=0.3), VelocityTargetMapper("wheels", scale=0.5)]),
        CompositeController([PositionPD("legs", kp=30.0, kd=1.5), VelocityPI("wheels", kv=1.0, ki=0.0)], delay_prob=0.5),
    )
    env = TaskEnv(
        robot_spec=small_spec,
        sensors=[
            IMUSensorSpec(name="imu", gyro_noise_std=0.05, attitude_noise_std=0.05, bias_rp_range=0.08),
            EncoderSensorSpec(name="encoder"),
        ],
        obs_pipeline=obs,
        control_pipeline=ctrl,
        rewards={"alive": alive},
        reward_weights={"alive": 1.0},
        terminations={},
        command_sampler=PlanarVel6DCommandSampler(height_range=(0.18, 0.24)),
        terrain=FlatTerrain(),
        num_envs=8,
        device="cpu",
        sim_backend="mock",
        disturbance={"enabled": True, "interval_s": 0.5, "force_xy": 10.0},
    )
    try:
        env.reset()
        # Verify eval_mode disables delay & disturbance and restores cleanly on exit
        assert env.control_pipeline.delay_prob == pytest.approx(0.5)
        with env.eval_mode(disable_noise=True, disable_delay=True, disable_disturbance=True, disable_dr=True):
            assert env.control_pipeline.delay_prob == pytest.approx(0.0)
            imu_inst = env.sensor_pipeline.get("imu")
            if imu_inst is not None and hasattr(imu_inst, "_bias_rp") and imu_inst._bias_rp is not None:
                assert float(imu_inst._bias_rp.abs().max().item()) == 0.0
        assert env.control_pipeline.delay_prob == pytest.approx(0.5)

        policy = ActorCriticMLP(env.obs_dim, env.critic_dim, env.action_dim, hidden_dims=(32,))
        rep = evaluate_policy(env, policy, suites=["balance", "vel_track", "push_bench"], steps_per_suite=20)
        assert rep["eval_params"]["nominal_height"] == pytest.approx(0.21)
        assert rep["eval_params"]["min_eval_height"] == pytest.approx(0.095)
        # Critical check: 0.21m robot MUST survive cleanly and NOT trigger a hardcoded 0.20m fall!
        assert rep["suites"]["balance"]["survival_rate"] == pytest.approx(1.0)
        assert rep["suites"]["balance"]["height_err_rmse_m"] < 0.05
    finally:
        env.close()


def _make_2dof_mjcf(reversed_order: bool) -> str:
    """Build two physically identical 2-DOF MJCFs with opposite joint AND actuator declaration order."""
    j_a = """
      <body name="link_a" pos="0 0.15 0">
        <joint name="joint_alpha" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5" damping="0.05"/>
        <inertial pos="0 0 -0.08" mass="0.5" diaginertia="0.002 0.002 0.001"/>
        <geom type="box" pos="0 0 -0.08" size="0.02 0.02 0.08"/>
      </body>"""
    j_b = """
      <body name="link_b" pos="0 -0.15 0">
        <joint name="joint_beta" type="hinge" axis="0 1 0" limited="false" damping="0.02"/>
        <inertial pos="0 0 -0.08" mass="0.5" diaginertia="0.002 0.002 0.001"/>
        <geom type="cylinder" pos="0 0 -0.08" size="0.05 0.02" quat="0.7071068 0.7071068 0 0"/>
      </body>"""
    a_a = '<motor name="act_alpha" joint="joint_alpha" ctrlrange="-40 40"/>'
    a_b = '<motor name="act_beta" joint="joint_beta" ctrlrange="-20 20"/>'
    bodies = (j_b + j_a) if reversed_order else (j_a + j_b)
    acts = (a_b + "\n    " + a_a) if reversed_order else (a_a + "\n    " + a_b)
    return f"""<mujoco model="order_test">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom type="plane" size="10 10 0.1"/>
    <body name="base_link" pos="0 0 0.21">
      <freejoint name="root_free"/>
      <inertial pos="0 0 0" mass="3.0" diaginertia="0.04 0.04 0.04"/>
      <geom type="box" size="0.10 0.10 0.05"/>
      {bodies}
    </body>
  </worldbody>
  <actuator>
    {acts}
  </actuator>
</mujoco>
"""


def test_sim2sim_strict_joint_name_binding_on_reversed_mjcf_and_control_spec(tmp_path: Path) -> None:
    """Verify Sim2Sim gives identical rollout on reversed MJCF tree order AND honors schema control_spec gains."""
    torch.manual_seed(7)
    policy = ActorCriticMLP(4, 4, 2, hidden_dims=(16,)).eval()
    with torch.no_grad():
        policy.actor[-1].bias.fill_(0.8)
    wrap = policy.export_module()
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    x0 = torch.randn(1, 4)
    torch.onnx.export(wrap, (x0,), str(bdir / "policy.onnx"), opset_version=17, input_names=["obs"], output_names=["action"])
    with torch.no_grad():
        a0 = wrap(x0)
    (bdir / "test_vectors.json").write_text(
        json.dumps({"vectors": [{"obs": x0.numpy().tolist(), "action": a0.numpy().tolist()}]})
    )

    def _write_schema(kp_val: float, kd_val: float, kv_val: float) -> None:
        schema = {
            "schema_version": "v3.1",
            "robot": "order_test_mini",
            "spawn_pos": [0.0, 0.0, 0.21],
            "robot_eval": {
                "nominal_height": 0.21,
                "min_eval_height": 0.09,
                "eval_vel_target": 0.3,
                "eval_push_vel": 0.2,
                "fix_root_link": False,
            },
            "obs_groups": {
                "policy": {
                    "dim": 4,
                    "columns": [
                        "joint_pos.joint_alpha",
                        "joint_vel.joint_alpha",
                        "joint_pos.joint_beta",
                        "joint_vel.joint_beta",
                    ],
                }
            },
            "action": {"dim": 2, "columns": ["leg.joint_alpha", "wheel.joint_beta"]},
            "control_spec": {
                "action_dim": 2,
                "all_joint_names": ["joint_alpha", "joint_beta"],
                "sim_dt": 0.002,
                "decimation": 10,
                "max_speed_cutoff": True,
                "groups": [
                    {
                        "name": "leg",
                        "joint_names": ["joint_alpha"],
                        "action_indices": [0],
                        "mapper_type": "position_residual",
                        "mapper_params": {"scale": [0.5], "nominal": [0.25], "clip_to_limits": True},
                        "control_mode": "position_pd",
                        "kp": [kp_val],
                        "kd": [kd_val],
                        "effort_limit": [40.0],
                        "offsets": [0.0],
                        "limits": [[-1.5, 1.5]],
                        "max_vel": [15.0],
                        "max_torque": [40.0],
                        "default_pos": [0.25],
                    },
                    {
                        "name": "wheel",
                        "joint_names": ["joint_beta"],
                        "action_indices": [1],
                        "mapper_type": "velocity_target",
                        "mapper_params": {"scale": [0.5]},
                        "control_mode": "velocity_pi",
                        "kv": [kv_val],
                        "ki": [0.1],
                        "integral_limit": 5.0,
                        "effort_limit": [20.0],
                        "offsets": [0.0],
                        "limits": [[-1e6, 1e6]],
                        "max_vel": [20.0],
                        "max_torque": [20.0],
                        "default_pos": [0.0],
                    },
                ],
            },
        }
        (bdir / "interface_schema.json").write_text(json.dumps(schema))

    mj_fwd = tmp_path / "fwd.xml"
    mj_rev = tmp_path / "rev.xml"
    mj_fwd.write_text(_make_2dof_mjcf(reversed_order=False), encoding="utf-8")
    mj_rev.write_text(_make_2dof_mjcf(reversed_order=True), encoding="utf-8")

    _write_schema(kp_val=80.0, kd_val=4.0, kv_val=3.0)
    rep_fwd = run_sim2sim(bdir, mjcf_path=mj_fwd, duration_s=0.4)
    rep_rev = run_sim2sim(bdir, mjcf_path=mj_rev, duration_s=0.4)

    assert rep_fwd["ok"] and rep_rev["ok"]
    assert rep_fwd["control_source"] == "interface_schema.control_spec"
    assert rep_fwd["nominal_height_m"] == pytest.approx(0.21)
    assert rep_fwd["min_eval_height_m"] == pytest.approx(0.09)
    # Confirm reversed MJCF actually has swapped joint & actuator indices yet identical rollout physics!
    assert rep_fwd["joint_binding"]["joint_alpha"]["jid"] != rep_rev["joint_binding"]["joint_alpha"]["jid"]
    assert rep_fwd["joint_binding"]["joint_alpha"]["act_idx"] != rep_rev["joint_binding"]["joint_alpha"]["act_idx"]
    assert rep_fwd["torque_rms"] == pytest.approx(rep_rev["torque_rms"], abs=1e-4)
    assert rep_fwd["tilt_rms_rad"] == pytest.approx(rep_rev["tilt_rms_rad"], abs=1e-4)
    assert rep_fwd["mean_height_m"] == pytest.approx(rep_rev["mean_height_m"], abs=1e-4)

    # Confirm changing kp/kd/kv in control_spec actually changes executed torques (zero hardcoded kp=65/kd=3.5!)
    _write_schema(kp_val=5.0, kd_val=0.2, kv_val=0.2)
    rep_low = run_sim2sim(bdir, mjcf_path=mj_fwd, duration_s=0.4)
    assert rep_low["torque_rms"] < rep_fwd["torque_rms"] * 0.25


def test_sim2sim_with_real_control_pipeline_describe_control_schema(tmp_path: Path) -> None:
    """Verify Sim2Sim runs cleanly on an actual ControlPipeline.describe_control() schema (list integral_limit)."""
    from experiments.wheel_biped_pd import WheelBipedPDCfg, build_env

    cfg = WheelBipedPDCfg(num_envs=4)
    env = build_env(cfg, sim_backend="mock", device="cpu")
    try:
        env.reset()
        schema = env.get_interface_schema()
        assert "control_spec" in schema and "robot_eval" in schema
        # Confirm real ControlPipeline.describe_control() emits list integral_limit on wheels
        wheel_g = next(g for g in schema["control_spec"]["groups"] if g["name"] == "wheels")
        assert isinstance(wheel_g["integral_limit"], list)

        pol = ActorCriticMLP(env.obs_dim, env.critic_dim, env.action_dim, hidden_dims=(32,)).eval()
        wrap = pol.export_module()
        bdir = tmp_path / "wb_bundle"
        bdir.mkdir()
        x0 = torch.randn(1, env.obs_dim)
        torch.onnx.export(wrap, (x0,), str(bdir / "policy.onnx"), opset_version=17, input_names=["obs"], output_names=["action"])
        with torch.no_grad():
            a0 = wrap(x0)
        (bdir / "test_vectors.json").write_text(
            json.dumps({"vectors": [{"obs": x0.numpy().tolist(), "action": a0.numpy().tolist()}]})
        )
        (bdir / "interface_schema.json").write_text(json.dumps(schema))

        rep = run_sim2sim(bdir, duration_s=0.4)
        assert rep["ok"] is True
        assert rep["control_source"] == "interface_schema.control_spec"
        assert rep["nominal_height_m"] == pytest.approx(0.54)
        assert rep["steps"] > 0
    finally:
        env.close()


def test_onboarding_footprint_inference_wheel_biped_spec_and_base_algo() -> None:
    wb_spec = make_wheel_biped_spec()
    assert wb_spec.support_footprint_xy == ((0.0, 0.22), (0.0, -0.22))
    assert wb_spec.effective_nominal_height == pytest.approx(0.54)

    wb_urdf = RESEARCH_DIR / "robots" / "wheel_biped_ref" / "wheel_biped_ref.urdf"
    insp = inspect_asset(wb_urdf)
    assert sorted(insp["suggested_support_footprint_xy"]) == [[0.0, -0.22], [0.0, 0.22]]
    assert insp["suggested_nominal_height"] > 0.0

    # BaseAlgo protocol satisfaction
    p1 = ActorCriticMLP(4, 4, 2, hidden_dims=(16,))
    p2 = ActorCriticMLP(4, 4, 2, hidden_dims=(16,))
    ppo = PPO(p1)
    dist = Distiller(p1, p2)
    assert isinstance(ppo, BaseAlgo)
    assert isinstance(dist, BaseAlgo)
    obs = {"policy": torch.randn(3, 4)}
    assert ppo.act(obs, deterministic=True).shape == (3, 2)
    assert dist.act(obs, deterministic=True).shape == (3, 2)
