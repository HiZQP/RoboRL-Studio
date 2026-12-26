"""Targeted regression tests for the final 6 surgical audit fixes (`#159` Items 1, 2, 3, 6)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest
import torch

RESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(RESEARCH_DIR) not in sys.path or sys.path[0] != str(RESEARCH_DIR):
    sys.path.insert(0, str(RESEARCH_DIR))


# ---------------------------------------------------------------------------
# Item 1: eval/video.py — non-zero joint offsets & dynamic mjJNT_FREE lookup
# ---------------------------------------------------------------------------


def test_video_nonzero_offsets_and_non_index_zero_freejoint(tmp_path: Path) -> None:
    from eval.video import (
        _apply_frame_to_mujoco_data,
        _find_free_joint,
        render_trajectory_mp4,
    )

    # MJCF where joint index 0 is a fixed-world hinge (qposadr=0), and the robot's
    # mjJNT_FREE freejoint is at jid=1 (qposadr=1..7), followed by hip_l & knee_l!
    mjcf_xml = """<mujoco model="offset_non0_free">
  <option timestep="0.002"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.8 0.8 0.8 1"/>
    <body name="marker_arm" pos="-1.5 0 0.5">
      <joint name="aux_world_hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.02"/>
    </body>
    <body name="base" pos="0 0 0.5">
      <joint name="root_free" type="free"/>
      <geom type="box" size="0.12 0.08 0.05" mass="3.0" rgba="0.2 0.5 0.8 1"/>
      <body name="thigh" pos="0 0 -0.05">
        <joint name="hip_l" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.22" size="0.025" mass="0.8"/>
        <body name="shin" pos="0 0 -0.22">
          <joint name="knee_l" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.22" size="0.02" mass="0.6"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    mjcf_path = tmp_path / "offset_non0_free.xml"
    mjcf_path.write_text(mjcf_xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    # Confirm freejoint is NOT index 0
    assert int(model.jnt_type[0]) != int(mujoco.mjtJoint.mjJNT_FREE)
    has_free, free_adr = _find_free_joint(model)
    assert has_free is True
    assert free_adr == 1

    off_hip = 0.74
    off_knee = -math.pi / 2.0
    q_can_hip = 0.15
    q_can_knee = -0.25
    root_pos = np.array([1.2, -0.35, 0.58], dtype=np.float32)
    root_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # 1. Explicit dict offsets
    data.qpos[:] = 0.0
    _apply_frame_to_mujoco_data(
        model,
        data,
        root_pos=root_pos,
        root_quat=root_quat,
        joint_pos=np.array([q_can_hip, q_can_knee], dtype=np.float32),
        joint_names=["hip_l", "knee_l"],
        joint_offsets={"hip_l": off_hip, "knee_l": off_knee},
    )
    hip_adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_l")])
    knee_adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_l")])

    # Aux joint at qpos[0] must remain untouched; freejoint at qpos[1:8] must be populated
    assert float(data.qpos[0]) == pytest.approx(0.0, abs=1e-7)
    assert np.allclose(data.qpos[1:4], root_pos, atol=1e-6)
    assert np.allclose(data.qpos[4:8], root_quat, atol=1e-6)
    # Sign parity with core/sensors.py (q_canonical = q_raw - offset => q_mj = q_canonical + offset)
    assert float(data.qpos[hip_adr]) == pytest.approx(q_can_hip + off_hip, abs=1e-6)
    assert float(data.qpos[knee_adr]) == pytest.approx(q_can_knee + off_knee, abs=1e-6)

    # 2. control_spec offset fallback parity
    data.qpos[:] = 0.0
    ctrl_spec = {
        "groups": [
            {"name": "legs", "joint_names": ["hip_l", "knee_l"], "offsets": [off_hip, off_knee]},
        ]
    }
    _apply_frame_to_mujoco_data(
        model,
        data,
        root_pos=root_pos,
        root_quat=root_quat,
        joint_pos=np.array([q_can_hip, q_can_knee], dtype=np.float32),
        joint_names=["hip_l", "knee_l"],
        control_spec=ctrl_spec,
    )
    assert float(data.qpos[hip_adr]) == pytest.approx(q_can_hip + off_hip, abs=1e-6)
    assert float(data.qpos[knee_adr]) == pytest.approx(q_can_knee + off_knee, abs=1e-6)

    # 3. End-to-end subprocess MP4 render with offsets & non-index-0 freejoint
    traj = {
        "robot": "offset_non0_free",
        "suite": "balance",
        "joint_names": ["hip_l", "knee_l"],
        "joint_offsets": [off_hip, off_knee],
        "root_pos": np.tile(root_pos, (4, 1)),
        "root_quat": np.tile(root_quat, (4, 1)),
        "root_rpy": np.zeros((4, 3), dtype=np.float32),
        "joint_pos": np.tile(np.array([q_can_hip, q_can_knee], dtype=np.float32), (4, 1)),
        "vx": np.zeros(4, dtype=np.float32),
        "cmd_vx": np.zeros(4, dtype=np.float32),
        "time_s": np.arange(4, dtype=np.float32) * 0.02,
        "survived": np.ones(4, dtype=bool),
    }
    mp4_path = tmp_path / "offset_video.mp4"
    info = render_trajectory_mp4(traj, out_path=mp4_path, mjcf_path=mjcf_path, width=320, height=180, fps=20)
    assert info["valid"] is True and info["frames"] == 4


# ---------------------------------------------------------------------------
# Item 2: eval/suite.py — push impulse, 3D/4D commands, fixed-base non-pole arm
# ---------------------------------------------------------------------------


class _CustomDimCommandSampler:
    def __init__(self, dim: int, names: tuple[str, ...]) -> None:
        self.dim = int(dim)
        self.names = tuple(names)
        self._locked_constant: list[float] | None = None

    def set_constant(self, vals: list[float] | None) -> None:
        self._locked_constant = list(vals) if vals is not None else None

    def sample(self, env_ids: torch.Tensor, state: Any) -> torch.Tensor:
        n = int(env_ids.numel())
        dev = state.device
        if self._locked_constant is not None:
            return (
                torch.tensor(self._locked_constant, dtype=torch.float32, device=dev)
                .unsqueeze(0)
                .expand(n, -1)
                .clone()
            )
        return torch.zeros((n, self.dim), dtype=torch.float32, device=dev)


def _make_zero_policy(action_dim: int):
    class _ZeroPol:
        is_recurrent = False

        def eval(self):
            return self

        def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
            return torch.zeros((obs.shape[0], action_dim), dtype=obs.dtype, device=obs.device)

    return _ZeroPol()


def test_eval_suite_push_impulse_3d_commands_and_fixed_base_arm() -> None:
    from core.control_pipeline import (
        CompositeActionMapper,
        CompositeController,
        ControlPipeline,
        PositionPD,
        PositionResidualMapper,
    )
    from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
    from core.robot_spec import JointGroup, RobotSpec
    from core.sensors import EncoderSensorSpec, IMUSensorSpec
    from core.task_env import TaskEnv
    from eval.suite import evaluate_policy
    from tasks.rewards import alive
    from tasks.terrains import FlatTerrain

    # --- A & B: Floating-base robot with 3D command sampler (vx, vy, yaw) + push_bench spy ---
    fb_spec = RobotSpec(
        name="quad_3d_cmd",
        usd_path="/tmp/dummy.usd",
        spawn_pos=(0.0, 0.0, 0.45),
        nominal_height=0.45,
        min_eval_height=0.20,
        eval_vel_target=0.8,
        eval_push_vel=0.35,
        joint_groups=[
            JointGroup(name="legs", joint_names=("j0", "j1"), max_torque=30.0, max_vel=12.0),
        ],
    )
    obs3 = ObsPipeline(
        {
            "policy": ObsGroup(
                "policy",
                [
                    ObsTerm("q", "joint_pos", group="legs"),
                    ObsTerm("cmd", "command"),
                ],
            )
        }
    )
    ctrl3 = ControlPipeline(
        mapper=CompositeActionMapper([PositionResidualMapper(group="legs", scale=0.5)]),
        controller=CompositeController([PositionPD(group="legs", kp=40.0, kd=2.0)]),
    )
    env3 = TaskEnv(
        robot_spec=fb_spec,
        sensors=[IMUSensorSpec(name="imu"), EncoderSensorSpec(name="encoder")],
        obs_pipeline=obs3,
        control_pipeline=ctrl3,
        rewards={"alive": alive},
        reward_weights={"alive": 1.0},
        terminations={},
        command_sampler=_CustomDimCommandSampler(3, ("vx", "vy", "yaw")),
        terrain=FlatTerrain(),
        num_envs=4,
        device="cpu",
        sim_backend="mock",
    )

    impulse_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    force_calls: list[Any] = []
    orig_impulse = env3.apply_root_velocity_impulse
    orig_force = env3.set_external_force

    def spy_impulse(env_ids: torch.Tensor, dv: torch.Tensor) -> None:
        impulse_calls.append((env_ids.clone(), dv.clone()))
        orig_impulse(env_ids, dv)

    def spy_force(force: Any) -> None:
        force_calls.append(force)
        orig_force(force)

    env3.apply_root_velocity_impulse = spy_impulse  # type: ignore[method-assign]
    env3.set_external_force = spy_force  # type: ignore[method-assign]

    try:
        rep = evaluate_policy(
            env3,
            _make_zero_policy(2),
            suites=["balance", "vel_track", "terrain_traverse", "push_bench"],
            steps_per_suite=105,
        )
        # 3D command width preserved (no 6D->3D obs crash!)
        assert int(env3._command.shape[-1]) == 3
        assert "balance" in rep["suites"] and "vel_track" in rep["suites"] and "push_bench" in rep["suites"]
        # push_bench called apply_root_velocity_impulse at steps 50 and 100, NEVER set_external_force!
        assert len(impulse_calls) == 2
        assert len(force_calls) == 0
        assert float(impulse_calls[0][1][0].item()) == pytest.approx(0.35, abs=1e-6)
        assert float(impulse_calls[0][1][1].item()) == pytest.approx(0.35 * 0.25, abs=1e-6)
    finally:
        env3.close()

    # --- C: Fixed-base non-pole robot arm (spawn z=0.0 < min_eval_height) running `balance` ---
    arm_spec = RobotSpec(
        name="fixed_table_arm",
        usd_path="/tmp/dummy_arm.usd",
        fix_root_link=True,
        spawn_pos=(0.0, 0.0, 0.0),
        nominal_height=0.40,
        min_eval_height=0.25,  # intentionally above spawn z=0.0!
        joint_groups=[
            JointGroup(name="arm", joint_names=("shoulder", "elbow"), max_torque=25.0, max_vel=8.0),
        ],
    )
    obs_arm = ObsPipeline(
        {
            "policy": ObsGroup(
                "policy",
                [
                    ObsTerm("arm_q", "joint_pos", group="arm"),
                    ObsTerm("cmd", "command"),
                ],
            )
        }
    )
    ctrl_arm = ControlPipeline(
        mapper=CompositeActionMapper([PositionResidualMapper(group="arm", scale=0.4)]),
        controller=CompositeController([PositionPD(group="arm", kp=30.0, kd=1.5)]),
    )
    env_arm = TaskEnv(
        robot_spec=arm_spec,
        sensors=[EncoderSensorSpec(name="encoder")],
        obs_pipeline=obs_arm,
        control_pipeline=ctrl_arm,
        rewards={"alive": alive},
        reward_weights={"alive": 1.0},
        terminations={},
        command_sampler=_CustomDimCommandSampler(4, ("vx", "vy", "yaw", "height")),
        terrain=FlatTerrain(),
        num_envs=4,
        device="cpu",
        sim_backend="mock",
    )
    try:
        rep_arm = evaluate_policy(env_arm, _make_zero_policy(2), suites=["balance"], steps_per_suite=20)
        assert rep_arm["suites"]["balance"]["survival_rate"] == 1.0
    finally:
        env_arm.close()


# ---------------------------------------------------------------------------
# Item 3: eval/sim2sim.py — passive_elements & linear back-EMF taper parity
# ---------------------------------------------------------------------------


def test_sim2sim_passive_elements_and_back_emf_taper_parity(tmp_path: Path) -> None:
    from core.control_pipeline import (
        CompositeActionMapper,
        CompositeController,
        ControlPipeline,
        PositionPD,
        PositionResidualMapper,
        VelocityPI,
        VelocityTargetMapper,
    )
    from core.robot_spec import GasSpring, JointGroup, LinearDamping, RobotSpec
    from eval.sim2sim import (
        _compute_group_targets,
        _compute_sim2sim_substep_torques,
        _resolve_passive_elements,
    )

    passives = [
        LinearDamping(name="hip_damp", joint_names=("hip",), damping=1.5, stiffness=4.0, equilibrium=0.2),
        GasSpring(name="hip_gas", joint_names=("hip",), f_ext_n=45.0, progression=1.17, sign=1.0),
    ]
    spec = RobotSpec(
        name="parity_bot",
        usd_path="/tmp/dummy.usd",
        sim_dt=0.002,
        decimation=10,
        joint_groups=[
            JointGroup(name="leg", joint_names=("hip",), max_torque=20.0, max_vel=10.0, limit=(-1.5, 1.5)),
            JointGroup(name="wheel", joint_names=("wheel_l",), max_torque=15.0, max_vel=10.0),
        ],
        passive_elements=passives,
    )
    ctrl = ControlPipeline(
        mapper=CompositeActionMapper(
            [
                PositionResidualMapper(group="leg", scale=0.6),
                VelocityTargetMapper(group="wheel", scale=1.0),
            ]
        ),
        controller=CompositeController(
            controllers=[
                PositionPD(group="leg", kp=60.0, kd=2.0),
                VelocityPI(group="wheel", kv=2.5, ki=0.2, integral_limit=3.0),
            ],
            max_speed_cutoff=True,
        ),
    )
    ctrl.bind(spec, num_envs=1, device="cpu")
    control_spec = ctrl.describe_control(spec)
    assert len(control_spec["passive_elements"]) == 2

    resolved_passives = _resolve_passive_elements(control_spec, None, ["hip", "wheel_l"])
    assert len(resolved_passives) == 2

    # Test across ALL speed regimes: <0.85*vmax, inside [0.85, 1.0]*vmax (aiding & braking), >=vmax
    raw_action = np.array([0.85, 1.0], dtype=np.float32)
    ctrl.prepare(torch.tensor(raw_action).unsqueeze(0), state=None)
    group_targets = [(g, _compute_group_targets(g, raw_action)) for g in control_spec["groups"]]

    vel_int_s2s = {"hip": 0.0, "wheel_l": 0.0}
    test_states = [
        (0.10, 5.0, 0.0, 5.0),     # below 0.85 * max_vel
        (0.10, 8.8, 0.0, 8.8),     # inside taper [0.85, 1.0], aiding
        (0.10, 9.25, 0.0, 9.25),   # mid-taper (50% envelope), aiding
        (0.10, 9.7, 0.0, 9.7),     # near vmax (20% envelope), aiding
        (0.10, 11.2, 0.0, 11.2),   # above vmax (0% aiding)
        (0.10, -9.4, 0.0, -9.4),   # negative velocity, braking against positive torque
        (-0.35, -9.4, 0.0, -9.4),  # negative velocity + negative target
    ]

    max_err = 0.0
    for q_hip, qd_hip, q_wh, qd_wh in test_states:
        q_t = torch.tensor([[q_hip, q_wh]], dtype=torch.float32)
        qd_t = torch.tensor([[qd_hip, qd_wh]], dtype=torch.float32)
        tau_cp = ctrl.substep(q_t, qd_t, spec.sim_dt)[0].detach().cpu().numpy()

        _, passive_tau, total_tau = _compute_sim2sim_substep_torques(
            group_targets=group_targets,
            passive_elements=resolved_passives,
            q_canonical={"hip": q_hip, "wheel_l": q_wh},
            qd_map={"hip": qd_hip, "wheel_l": qd_wh},
            vel_integral=vel_int_s2s,
            sim_dt=spec.sim_dt,
            max_speed_cutoff=True,
        )
        assert abs(passive_tau["hip"]) > 1e-3  # verify passive elements actually contributed!
        tau_s2s = np.array([total_tau["hip"], total_tau["wheel_l"]], dtype=np.float64)
        err = float(np.max(np.abs(tau_cp - tau_s2s)))
        max_err = max(max_err, err)

    assert max_err < 1e-5, f"Sim2Sim vs ControlPipeline torque parity mismatch: {max_err:.3e}"

    # End-to-end MuJoCo closed-loop run_sim2sim() with passive_elements in interface_schema.json
    from algos.networks import ActorCriticMLP
    from core.export import export_policy
    from eval.sim2sim import run_sim2sim

    mjcf_xml = """<mujoco model="parity_bot">
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1"/>
    <body name="base" pos="0 0 0.5">
      <geom type="box" size="0.1 0.1 0.05" mass="3.0"/>
      <body name="leg" pos="0 0 -0.05">
        <joint name="hip" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.025" mass="1.0"/>
        <body name="wheel" pos="0 0 -0.25">
          <joint name="wheel_l" type="hinge" axis="0 1 0"/>
          <geom type="cylinder" size="0.06 0.02" mass="0.3"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_act" joint="hip" ctrlrange="-20 20"/>
    <motor name="wheel_act" joint="wheel_l" ctrlrange="-15 15"/>
  </actuator>
</mujoco>
"""
    mjcf_p = tmp_path / "parity_bot.xml"
    mjcf_p.write_text(mjcf_xml, encoding="utf-8")
    pol = ActorCriticMLP(actor_dim=4, critic_dim=4, action_dim=2, hidden_dims=(32, 32))
    ckpt_p = tmp_path / "parity_ckpt.pt"
    torch.save(
        {
            "policy_cfg": pol.config_dict(),
            "policy_state_dict": pol.state_dict(),
            "interface_schema": {
                "robot": "parity_bot",
                "actor_dim": 4,
                "action_dim": 2,
                "sim_dt": 0.002,
                "decimation": 10,
                "obs_groups": {
                    "policy": {
                        "dim": 4,
                        "columns": ["joint_pos.hip", "joint_vel.hip", "joint_vel.wheel_l", "prev_action.0"],
                        "terms": [],
                    }
                },
                "action": {"dim": 2, "columns": ["pos.hip", "vel.wheel_l"]},
                "control_spec": control_spec,
            },
        },
        str(ckpt_p),
    )
    bundle_dir = tmp_path / "parity_bundle"
    export_policy(ckpt_p, bundle_dir, fmt="bundle", verify=True)
    s2s_rep = run_sim2sim(bundle_dir, mjcf_path=mjcf_p, duration_s=0.2)
    assert s2s_rep["ok"] is True
    assert s2s_rep["passive_elements_count"] == 2
    assert s2s_rep["steps_completed"] >= 1


# ---------------------------------------------------------------------------
# Item 6: algos/networks.py (critic_hidden_dims + norm_eps) + cli.py Off-Policy
# ---------------------------------------------------------------------------


def test_asymmetric_critic_hidden_dims_norm_eps_and_onnx_export(tmp_path: Path) -> None:
    from algos.networks import ActorCriticGRU, ActorCriticMLP, EmpiricalNormalizer, build_policy_from_config
    from core.export import export_policy

    # 1. EmpiricalNormalizer default eps=1e-2 + custom norm_eps kwarg
    n_def = EmpiricalNormalizer(6)
    assert n_def.eps == pytest.approx(1e-2)
    n_custom = EmpiricalNormalizer(6, norm_eps=5e-3)
    assert n_custom.eps == pytest.approx(5e-3)

    # 2. Asymmetric ActorCriticMLP (different actor vs critic hidden dims + custom norm_eps)
    mlp = ActorCriticMLP(
        actor_dim=10,
        critic_dim=18,
        action_dim=3,
        hidden_dims=(64, 32),
        critic_hidden_dims=(256, 128, 64),
        norm_eps=5e-3,
    )
    assert mlp.actor_norm is not None and mlp.actor_norm.eps == pytest.approx(5e-3)
    assert mlp.critic_norm is not None and mlp.critic_norm.eps == pytest.approx(5e-3)
    actor_lins = [m.out_features for m in mlp.actor if isinstance(m, torch.nn.Linear)]
    critic_lins = [m.out_features for m in mlp.critic if isinstance(m, torch.nn.Linear)]
    assert actor_lins == [64, 32, 3]
    assert critic_lins == [256, 128, 64, 1]

    cfg_mlp = mlp.config_dict()
    assert cfg_mlp["critic_hidden_dims"] == [256, 128, 64]
    assert cfg_mlp["norm_eps"] == pytest.approx(5e-3)
    rebuilt = build_policy_from_config(cfg_mlp)
    rebuilt.load_state_dict(mlp.state_dict(), strict=True)
    assert rebuilt.critic_hidden_dims == (256, 128, 64)
    assert rebuilt.norm_eps == pytest.approx(5e-3)

    # 3. Backwards compatibility with legacy config_dict (no critic_hidden_dims / norm_eps keys)
    legacy_cfg = {
        "arch": "mlp",
        "actor_dim": 10,
        "critic_dim": 18,
        "action_dim": 3,
        "hidden_dims": [64, 32],
    }
    legacy_pol = build_policy_from_config(legacy_cfg)
    assert legacy_pol.critic_hidden_dims == (64, 32)
    assert legacy_pol.norm_eps == pytest.approx(1e-2)

    # 4. Asymmetric ActorCriticGRU roundtrip
    gru = ActorCriticGRU(
        actor_dim=8,
        critic_dim=14,
        action_dim=2,
        rnn_hidden=32,
        mlp_dims=(48,),
        critic_hidden_dims=(128, 64),
        norm_eps=2e-3,
    )
    gru_rebuilt = build_policy_from_config(gru.config_dict())
    gru_rebuilt.load_state_dict(gru.state_dict(), strict=True)
    assert gru_rebuilt.critic_hidden_dims == (128, 64)
    assert gru_rebuilt.norm_eps == pytest.approx(2e-3)

    # 5. Export asymmetric MLP checkpoint to ONNX/SDK v2 bundle & verify parity
    ckpt_path = tmp_path / "asym_mlp.pt"
    torch.save(
        {
            "policy_cfg": cfg_mlp,
            "policy_state_dict": mlp.state_dict(),
            "interface_schema": {
                "robot": "asym_test_bot",
                "actor_dim": 10,
                "action_dim": 3,
                "obs_groups": {
                    "policy": {
                        "dim": 10,
                        "columns": [f"obs_{i}" for i in range(10)],
                        "terms": [],
                    }
                },
                "action": {"dim": 3, "columns": ["a0", "a1", "a2"]},
            },
        },
        str(ckpt_path),
    )
    out_dir = tmp_path / "export_out"
    exp_rep = export_policy(ckpt_path, out_dir, fmt="bundle", verify=True)
    assert exp_rep["verification"]["verified"] is True
    assert float(exp_rep["verification"]["onnx_max_abs_err"]) < 1e-4
    assert exp_rep.get("critic_hidden_dims") == [256, 128, 64]
    assert float(exp_rep.get("norm_eps", 0.0)) == pytest.approx(5e-3)

    # 6. Verify AlgoCfg -> build_ppo_for_env forwards critic_hidden_dims & norm_eps cleanly
    from active_robot import ACTIVE_ROBOT
    from core.config import discover_experiments
    from experiments._common import build_ppo_for_env

    entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
    entry = next(e for _, e in sorted(entries.items()) if str(e.robot or e.make_cfg().robot) == str(ACTIVE_ROBOT))
    cfg = entry.make_cfg({"num_envs": 2, "algo.critic_hidden_dims": "128,64", "algo.norm_eps": "0.005"})
    env = entry.build_env(cfg, sim_backend="mock", device="cpu")
    try:
        ppo = build_ppo_for_env(cfg, env)
        assert ppo.policy.critic_hidden_dims == (128, 64)
        assert ppo.policy.norm_eps == pytest.approx(5e-3)
        assert ppo.policy.actor_norm is not None and ppo.policy.actor_norm.eps == pytest.approx(5e-3)
    finally:
        env.close()


def test_cli_default_train_loop_supports_off_policy_base_algo(tmp_path: Path) -> None:
    import cli as cli_mod
    from active_robot import ACTIVE_ROBOT
    from algos.base import BaseAlgo
    from algos.networks import ActorCriticMLP
    from core.config import discover_experiments
    from core.session import LabSession

    class _MockOffPolicyAlgo(BaseAlgo):
        """Off-policy BaseAlgo subclass: implements observe_transition(), NOT collect_rollout()."""

        def __init__(self, obs_dim: int, critic_dim: int, action_dim: int) -> None:
            self.policy = ActorCriticMLP(obs_dim, critic_dim, action_dim, hidden_dims=(32, 32))
            self.transitions_observed = 0
            self.updates_called = 0
            self.last_batch_arg: Any = "UNSET"

        def act(self, obs: Any, deterministic: bool = False, hidden: Any = None) -> torch.Tensor:
            x = obs["policy"] if isinstance(obs, dict) else obs
            return self.policy.act_inference(x)

        def observe_transition(
            self,
            obs: Any,
            action: torch.Tensor,
            reward: torch.Tensor,
            next_obs: Any,
            done: torch.Tensor,
            info: dict[str, Any] | None = None,
        ) -> None:
            self.transitions_observed += 1

        def update(self, batch: Any) -> dict[str, float]:
            self.updates_called += 1
            self.last_batch_arg = batch
            return {"loss/q": 0.123, "replay/size": float(self.transitions_observed)}

        def state_dict(self) -> dict[str, Any]:
            return {
                "policy_cfg": self.policy.config_dict(),
                "policy_state_dict": self.policy.state_dict(),
                "updates": self.updates_called,
            }

        def load_state_dict(self, state: dict[str, Any], load_optimizer: bool = True) -> None:
            if "policy_state_dict" in state:
                self.policy.load_state_dict(state["policy_state_dict"])

        def get_inference_policy(self, device: str | torch.device | None = None):
            return self.policy.act_inference

    entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
    entry = next(e for _, e in sorted(entries.items()) if str(e.robot or e.make_cfg().robot) == str(ACTIVE_ROBOT))
    cfg = entry.make_cfg({"num_envs": 4, "total_iters": 3, "steps_per_env": 4, "eval_interval": 0, "save_interval": 0})
    env = entry.build_env(cfg, sim_backend="mock", device="cpu")
    algo = _MockOffPolicyAlgo(env.obs_dim, env.critic_dim, env.action_dim)

    assert cli_mod._is_on_policy_algo(algo) is False
    assert cli_mod._is_off_policy_algo(algo) is True

    run_dir = tmp_path / "off_policy_run"
    try:
        with LabSession(cfg, run_dir=run_dir, mode="train", launch_sim=False, close_sim_on_exit=False, device="cpu") as s:
            res = cli_mod._run_default_train_loop(s, cfg, env, algo)
        assert res["mode"] == "off_policy"
        assert algo.transitions_observed == 3 * 4
        assert algo.updates_called == 3
        assert (run_dir / "checkpoints" / "model_final.pt").is_file()
        assert (run_dir / "checkpoints" / "model_best.pt").is_file()
        hist_lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(hist_lines) == 3
        row0 = json.loads(hist_lines[0])
        assert "mean_reward" in row0 and "loss/q" in row0
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Final 5-item audit closure regression tests
# ---------------------------------------------------------------------------


def test_periodic_eval_resets_ppo_and_off_policy_rollout_state(tmp_path: Path) -> None:
    """Periodic eval_interval must flush cached obs/hidden/episode state for both PPO and Off-Policy."""
    import cli as cli_mod
    from active_robot import ACTIVE_ROBOT
    from algos.base import BaseAlgo
    from algos.networks import ActorCriticGRU, ActorCriticMLP
    from algos.ppo import PPO, PPOConfig
    from core.config import discover_experiments
    from core.session import LabSession

    entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
    entry = next(e for _, e in sorted(entries.items()) if str(e.robot or e.make_cfg().robot) == str(ACTIVE_ROBOT))

    # 1. On-policy recurrent PPO: verify reset_rollout_state() clears _last_obs & GRU hidden after eval
    cfg_ppo = entry.make_cfg(
        {"num_envs": 4, "total_iters": 2, "steps_per_env": 4, "eval_interval": 1, "save_interval": 0}
    )
    env_ppo = entry.build_env(cfg_ppo, sim_backend="mock", device="cpu")
    reset_calls_ppo = 0
    orig_reset_ppo = env_ppo.reset

    def _counting_reset_ppo(*a: Any, **kw: Any) -> Any:
        nonlocal reset_calls_ppo
        reset_calls_ppo += 1
        return orig_reset_ppo(*a, **kw)

    env_ppo.reset = _counting_reset_ppo  # type: ignore[method-assign]
    policy_gru = ActorCriticGRU(
        actor_dim=env_ppo.obs_dim,
        critic_dim=env_ppo.critic_dim,
        action_dim=env_ppo.action_dim,
        rnn_hidden=16,
        mlp_dims=(32,),
    )
    ppo = PPO(policy_gru, PPOConfig(num_epochs=1, num_mini_batches=1), device="cpu")
    ppo_reset_hook_calls = 0
    orig_ppo_reset_hook = ppo.reset_rollout_state

    def _spy_ppo_reset() -> None:
        nonlocal ppo_reset_hook_calls
        ppo_reset_hook_calls += 1
        orig_ppo_reset_hook()

    ppo.reset_rollout_state = _spy_ppo_reset  # type: ignore[method-assign]
    try:
        with LabSession(
            cfg_ppo, run_dir=tmp_path / "ppo_eval_sync", mode="train", launch_sim=False, close_sim_on_exit=False, device="cpu"
        ) as s:
            cli_mod._run_default_train_loop(s, cfg_ppo, env_ppo, ppo)
        assert ppo_reset_hook_calls == 2
        assert ppo._last_obs is None
        assert ppo._h_actor is None and ppo._h_critic is None
    finally:
        env_ppo.close()

    # 2. Off-policy: verify first transition after eval starts from fresh post-eval reset obs (step 0)
    class _TrackingOffPolicy(BaseAlgo):
        def __init__(self, obs_dim: int, critic_dim: int, action_dim: int) -> None:
            self.policy = ActorCriticMLP(obs_dim, critic_dim, action_dim, hidden_dims=(32,))
            self.reset_hook_calls = 0
            self.obs_history: list[torch.Tensor] = []

        def act(self, obs: Any, deterministic: bool = False, hidden: Any = None) -> Any:
            p = obs["policy"] if isinstance(obs, dict) else obs
            return torch.zeros((p.shape[0], self.policy.action_dim), dtype=torch.float32)

        def observe_transition(
            self,
            obs: Any,
            action: torch.Tensor,
            reward: torch.Tensor,
            next_obs: Any,
            done: torch.Tensor,
            info: dict[str, Any] | None = None,
        ) -> None:
            p = obs["policy"] if isinstance(obs, dict) else obs
            self.obs_history.append(p.detach().clone())

        def reset_rollout_state(self) -> None:
            self.reset_hook_calls += 1

        def update(self, batch: Any) -> dict[str, float]:
            return {"loss/q": 0.0}

        def state_dict(self) -> dict[str, Any]:
            return {"policy_cfg": self.policy.config_dict(), "policy_state_dict": self.policy.state_dict()}

        def load_state_dict(self, state: dict[str, Any], load_optimizer: bool = True) -> None:
            pass

        def get_inference_policy(self, device: str | torch.device | None = None):
            return self.policy.act_inference

    cfg_off = entry.make_cfg(
        {"num_envs": 4, "total_iters": 2, "steps_per_env": 4, "eval_interval": 1, "save_interval": 0}
    )
    env_off = entry.build_env(cfg_off, sim_backend="mock", device="cpu")
    off_algo = _TrackingOffPolicy(env_off.obs_dim, env_off.critic_dim, env_off.action_dim)
    post_eval_reset_obs: list[torch.Tensor] = []
    orig_reset_off = env_off.reset

    def _spy_reset_off(*a: Any, **kw: Any) -> Any:
        out = orig_reset_off(*a, **kw)
        obs0 = out[0] if isinstance(out, tuple) else out
        post_eval_reset_obs.append(obs0["policy"].detach().clone())
        return out

    env_off.reset = _spy_reset_off  # type: ignore[method-assign]
    try:
        with LabSession(
            cfg_off, run_dir=tmp_path / "off_eval_sync", mode="train", launch_sim=False, close_sim_on_exit=False, device="cpu"
        ) as s:
            cli_mod._run_default_train_loop(s, cfg_off, env_off, off_algo)
        assert off_algo.reset_hook_calls == 2
        assert len(off_algo.obs_history) == 8
        # Step 4 (first step of iteration 2) must match the fresh post-eval env.reset() obs (not step 3's pre-eval obs!)
        # post_eval_reset_obs[-2] is the reset right after iter 0's eval (before iter 1 starts);
        # verify step 4 matches one of the reset obs recorded between iter 0 and iter 1.
        step4_obs = off_algo.obs_history[4]
        assert any(torch.allclose(step4_obs, r, atol=1e-6) for r in post_eval_reset_obs[1:])
    finally:
        env_off.close()


def test_physx_dr_logs_warning_once_on_failure(capsys: pytest.CaptureFixture[str]) -> None:
    """MassPayloadDR and FrictionDR must emit a visible [WARN] once instead of silently swallowing PhysX errors."""
    from types import SimpleNamespace
    from core.dr_pipeline import FrictionDR, MassPayloadDR

    class _FailingPhysXView:
        def get_masses(self) -> torch.Tensor:
            return torch.ones((4, 2), dtype=torch.float32)

        def get_inertias(self) -> torch.Tensor:
            return torch.eye(3, dtype=torch.float32).reshape(1, 1, 9).expand(4, 2, 9).clone()

        def set_masses(self, *a: Any, **kw: Any) -> None:
            raise RuntimeError("simulated PhysX set_masses failure")

        def get_material_properties(self) -> torch.Tensor:
            return torch.ones((4, 2, 3), dtype=torch.float32)

        def set_material_properties(self, *a: Any, **kw: Any) -> None:
            raise RuntimeError("simulated PhysX set_material_properties failure")

    fake_robot = SimpleNamespace(
        find_bodies=lambda pat: ([0], ["base"]),
        root_physx_view=_FailingPhysXView(),
    )
    fake_env = SimpleNamespace(num_envs=4, device=torch.device("cpu"), _robot=fake_robot)

    mass_dr = MassPayloadDR(mass_delta_range=(0.2, 0.2), apply_once_at_init=False)
    fric_dr = FrictionDR(static_range=(0.6, 0.6), dynamic_range=(0.5, 0.5), apply_once_at_init=False)
    mass_dr.bind(fake_env)
    fric_dr.bind(fake_env)

    ids = torch.arange(4, dtype=torch.long)
    mass_dr.on_reset(fake_env, ids)
    mass_dr.on_reset(fake_env, ids)  # second call must be deduplicated
    fric_dr.on_reset(fake_env, ids)
    fric_dr.on_reset(fake_env, ids)

    out = capsys.readouterr().out
    assert out.count("[WARN][DR:mass_payload] PhysX 'set_masses/set_inertias' failed") == 1
    assert out.count("[WARN][DR:friction] PhysX 'set_material_properties' failed") == 1


def test_eval_mode_isolates_scene_and_manual_forces_and_on_reset() -> None:
    """eval_mode() must clear & restore manual/scene external forces and respect SceneHooks.disable_in_eval on reset."""
    from core.control_pipeline import ControlPipeline, PositionPD, PositionResidualMapper
    from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
    from core.robot_spec import JointGroup, RobotSpec
    from core.sensors import SensorPipeline
    from core.task_env import SceneHooks, TaskEnv

    spec = RobotSpec(
        name="eval_iso_bot",
        usd_path="/tmp/dummy.usd",
        sim_dt=0.01,
        decimation=2,
        joint_groups=[JointGroup(name="g", joint_names=("j0",), max_torque=10.0, limit=(-1.0, 1.0))],
    )
    obs_p = ObsPipeline([ObsGroup(name="policy", terms=[ObsTerm("q", "joint_pos", group="g")])])
    ctrl_p = ControlPipeline(mapper=PositionResidualMapper("g", scale=0.5), controller=PositionPD("g", kp=20.0, kd=1.0))

    reset_calls = 0

    def _on_reset(_env: Any, _ids: torch.Tensor) -> None:
        nonlocal reset_calls
        reset_calls += 1

    hooks = SceneHooks(on_reset=_on_reset, disable_in_eval=True)
    env = TaskEnv(
        robot_spec=spec,
        sensors=SensorPipeline([]),
        obs_pipeline=obs_p,
        control_pipeline=ctrl_p,
        rewards={"alive": (lambda s: torch.ones(s.num_envs, device=s.device), 1.0)},
        terminations={},
        scene_hooks=hooks,
        num_envs=3,
        device="cpu",
        sim_backend="mock",
    )
    try:
        assert reset_calls == 1  # initial reset in __init__
        env.set_external_force([5.0, -2.0, 0.0])
        env._scene_step_force_w.fill_(3.5)
        env._scene_substep_force_w.fill_(1.5)

        with env.eval_mode():
            assert env._manual_external_force_w is None
            assert float(env._scene_step_force_w.abs().max().item()) == 0.0
            assert float(env._scene_substep_force_w.abs().max().item()) == 0.0
            env.reset()
            assert reset_calls == 1  # skipped because disable_in_eval=True

        assert env._manual_external_force_w is not None
        assert torch.allclose(env._manual_external_force_w[0], torch.tensor([5.0, -2.0, 0.0]))
        assert torch.allclose(env._scene_step_force_w, torch.full((3, 3), 3.5))
        assert torch.allclose(env._scene_substep_force_w, torch.full((3, 3), 1.5))
        env.reset()
        assert reset_calls == 2  # resumed after exiting eval_mode
        assert float(env._scene_step_force_w.abs().max().item()) == 0.0
    finally:
        env.close()


def test_readonly_core_blocks_source_save_and_lrelu_in_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backend save_research_source() must enforce readonly_core, and AlgoCfg schema must expose 'lrelu'."""
    from core.config import AlgoCfg, to_json_schema
    if str(RESEARCH_DIR.parent) not in sys.path:
        sys.path.insert(0, str(RESEARCH_DIR.parent))
    import studio.api as studio_api

    schema = to_json_schema(AlgoCfg())
    act_field = next(f for f in schema if f["path"] == "activation")
    assert "lrelu" in act_field["choices"]

    assert studio_api._is_core_protected_path("core/config.py") is True
    assert studio_api._is_core_protected_path("tasks/rewards.py") is True
    assert studio_api._is_core_protected_path("eval/suite.py") is True
    assert studio_api._is_core_protected_path("cli.py") is True
    assert studio_api._is_core_protected_path("robots/wheel_biped_ref/spec.py") is False
    assert studio_api._is_core_protected_path("workspace/my_helper.py") is False

    monkeypatch.setattr(studio_api, "_load_workspace_prefs", lambda: {"show_core": False})
    with pytest.raises(ValueError, match="只读内核"):
        studio_api.save_research_source("core/config.py", "# blocked\n")


def test_robot_visual_config_roundtrip_and_rollback() -> None:
    """Round-trip read/write across all 5 robot fixed entry files + lambda preservation + rollback."""
    import shutil
    from robot_visual_config import read_robot_visual_config, write_robot_visual_config

    src_dir = RESEARCH_DIR / "robots" / "wheel_biped_ref"
    tmp_id = "ut_visual_cfg_bot"
    dst_dir = RESEARCH_DIR / "robots" / tmp_id
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)

    try:
        # 1. Read baseline config
        cfg = read_robot_visual_config(tmp_id)
        assert cfg["ok"] is True
        assert cfg["dof"] == 6
        assert cfg["observations"]["separate_critic"] is True
        pol_names = [t["name"] for t in cfg["observations"]["policy"]]
        cri_names = [t["name"] for t in cfg["observations"]["critic"]]
        assert "imu_rp" in pol_names
        assert "base_height" in cri_names and "wheel_contact" in cri_names
        imu_term = next(t for t in cfg["observations"]["policy"] if t["name"] == "imu_rp")
        assert imu_term["kind"] == "expr" and "lambda s:" in imu_term["expr"]

        # 2. Write spec.py (modify sim_dt, joint limit, add passive element, keep relative asset path)
        sp = cfg["spec"]
        sp["title"] = "Visual Config Edited Bot"
        sp["joint_groups"][0]["joints"][0]["max_torque"] = 22.5
        sp["passive_elements"].append(
            {"type": "LinearDamping", "name": "ut_damp", "group": "wheels", "damping": 0.12, "stiffness": 0.0, "equilibrium": 0.0}
        )
        res_sp = write_robot_visual_config("spec", sp, tmp_id)
        assert res_sp["ok"] is True
        assert res_sp["config"]["spec"]["title"] == "Visual Config Edited Bot"
        assert res_sp["config"]["spec"]["joint_groups"][0]["joints"][0]["max_torque"] == pytest.approx(22.5)
        assert any(p["name"] == "ut_damp" for p in res_sp["config"]["spec"]["passive_elements"])
        spec_src = (dst_dir / "spec.py").read_text(encoding="utf-8")
        assert "_DIR /" in spec_src

        # 3. Write sensors.py (add RayCasterSpec + tweak IMU noise)
        sn = res_sp["config"]["sensors"]
        sn["items"].append(
            {
                "type": "raycaster",
                "name": "height_scan",
                "size": [1.0, 0.8],
                "resolution": 0.2,
                "offset": [0.0, 0.0, 0.0],
                "yaw_aligned": True,
                "clip_range": [-2.0, 2.0],
                "noise_std": 0.01,
            }
        )
        res_sn = write_robot_visual_config("sensors", sn, tmp_id)
        assert any(s["type"] == "raycaster" and s["name"] == "height_scan" for s in res_sn["config"]["sensors"]["items"])

        # 4. Write observations.py (preserve lambdas + tweak history + add standard term)
        ob = res_sn["config"]["observations"]
        ob["policy"][0]["history"] = 3  # imu_rp lambda term -> history 3 (dim 6)
        ob["policy"].append(
            {
                "name": "ut_torques",
                "kind": "source",
                "source": "motor_torque",
                "group": "wheels",
                "scale": 0.1,
                "history": 1,
                "noise_std": 0.0,
                "unit": "N·m",
            }
        )
        res_ob = write_robot_visual_config("observations", ob, tmp_id)
        imu_after = next(t for t in res_ob["config"]["observations"]["policy"] if t["name"] == "imu_rp")
        assert imu_after["kind"] == "expr" and "lambda s:" in imu_after["expr"]
        assert imu_after["history"] == 3 and imu_after["dim"] == 6
        ut_trq = next(t for t in res_ob["config"]["observations"]["policy"] if t["name"] == "ut_torques")
        assert ut_trq["dim"] == 2

        # 5. Write control.py (JointPositionMapper + per-joint kp list)
        ct = res_ob["config"]["control"]
        ct["delay_prob"] = 0.25
        ct["groups"][0]["mapper_type"] = "JointPositionMapper"
        ct["groups"][0]["mapper_scale"] = 0.8
        ct["groups"][0]["kp"] = [70.0, 60.0, 70.0, 60.0]
        res_ct = write_robot_visual_config("control", ct, tmp_id)
        assert res_ct["config"]["control"]["delay_prob"] == pytest.approx(0.25)
        assert res_ct["config"]["control"]["groups"][0]["mapper_type"] == "JointPositionMapper"
        assert res_ct["config"]["control"]["groups"][0]["kp"] == [70.0, 60.0, 70.0, 60.0]

        # 6. Write dr.py (enable ControlGainDR + MassPayloadDR)
        dr = res_ct["config"]["dr"]
        dr["control_gain"]["enabled"] = True
        dr["control_gain"]["delay_prob"] = 0.4
        dr["mass_payload"]["enabled"] = True
        dr["mass_payload"]["mass_delta_range"] = [-0.25, 0.35]
        res_dr = write_robot_visual_config("dr", dr, tmp_id)
        assert res_dr["config"]["dr"]["control_gain"]["enabled"] is True
        assert res_dr["config"]["dr"]["control_gain"]["delay_prob"] == pytest.approx(0.4)
        assert res_dr["config"]["dr"]["mass_payload"]["enabled"] is True

        # 7. Validation & rollback on invalid observations expression (original file must survive intact!)
        obs_before = (dst_dir / "observations.py").read_text(encoding="utf-8")
        bad_ob = res_dr["config"]["observations"]
        bad_ob["policy"][0]["expr"] = "lambda s: s.non_existent_attr_xyz()"
        with pytest.raises(ValueError):
            write_robot_visual_config("observations", bad_ob, tmp_id)
        assert (dst_dir / "observations.py").read_text(encoding="utf-8") == obs_before
    finally:
        for mod_k in [k for k in list(sys.modules) if k.startswith(f"robots.{tmp_id}")]:
            sys.modules.pop(mod_k, None)
        if dst_dir.exists():
            shutil.rmtree(dst_dir, ignore_errors=True)


