"""Unit tests for RL-Lab v3 core upgrades (#118):
- BUG #1: Multi-point support footprint terrain spawn (zero uphill wheel penetration)
- BUG #2: env.eval_mode() clean isolation & restore + control_spec / robot_eval schema export
- GAP #3: Declarative DRPipeline (ControlGainDR, PushVelocityDR, SustainedForceDR, MassPayloadDR, FrictionDR)
          and CurriculumManager stage advancement + LabSession checkpoint round-trip
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from core.config import BaseExperimentCfg
from core.control_pipeline import (
    CompositeActionMapper,
    CompositeController,
    ControlPipeline,
    DirectTorqueMapper,
    PositionPD,
    PositionResidualMapper,
    TorquePassthrough,
    VelocityPI,
    VelocityTargetMapper,
)
from core.curriculum import CurriculumManager, CurriculumStage
from core.dr_pipeline import (
    ControlGainDR,
    DRPipeline,
    FrictionDR,
    MassPayloadDR,
    PushVelocityDR,
    SustainedForceDR,
)
from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
from core.robot_spec import ContactGroup, JointGroup, RobotSpec
from core.sensors import ContactSensorSpec, EncoderSensorSpec, IMUSensorSpec, RayCasterSpec
from core.session import LabSession
from core.task_env import TaskEnv


class _SteepRidgeTerrain:
    """Analytic 35mm / 1.2m steep triangular ridge along Y (matches worst-case WLP3 geometry)."""

    def __init__(self, peak_m: float = 0.035, half_width_m: float = 1.2) -> None:
        self.peak_m = peak_m
        self.half_width_m = half_width_m

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        # Steep linear slope + cross-ridge so any y-offset has significant height delta
        y = xy[..., 1]
        x = xy[..., 0]
        ridge = self.peak_m * (1.0 - (y.abs() / self.half_width_m)).clamp(min=0.0)
        slope = 0.25 * torch.sin(0.8 * x + 0.9 * y)
        return ridge + slope


class _SimpleCmd:
    dim = 3
    names = ("vx", "vy", "wz")

    def __init__(self) -> None:
        self.bounds = {"vx_max": 0.3}

    def set_bounds(self, **kwargs) -> None:
        self.bounds.update(kwargs)

    def sample(self, env_ids: torch.Tensor, state) -> torch.Tensor:
        out = torch.zeros((env_ids.numel(), 3), device=state.device)
        out[:, 0] = float(self.bounds.get("vx_max", 0.3))
        return out


def _make_wlp3_scale_spec() -> RobotSpec:
    return RobotSpec(
        name="wlp3_scale_test",
        usd_path="/tmp/dummy_wlp3.usd",
        sim_dt=0.002,
        decimation=10,
        spawn_pos=(0.0, 0.0, 0.21),
        default_env_spacing=3.0,
        support_footprint_xy=((0.0, 0.15), (0.0, -0.15)),
        spawn_clearance_m=0.005,
        nominal_height=0.21,
        min_eval_height=0.10,
        eval_vel_target=0.6,
        eval_push_vel=0.3,
        joint_groups=[
            JointGroup(
                name="legs",
                joint_names=["leg_L_hip", "leg_L_knee", "leg_R_hip", "leg_R_knee"],
                offset=[0.0, 0.05, 0.0, 0.05],
                limit=(-1.2, 1.2),
                max_vel=15.0,
                max_torque=20.0,
                default_pos=[0.1, -0.3, 0.1, -0.3],
            ),
            JointGroup(
                name="wheels",
                joint_names=["wheel_L", "wheel_R"],
                limit=(-100.0, 100.0),
                max_vel=25.0,
                max_torque=8.0,
                default_pos=0.0,
            ),
        ],
        contact_groups=[
            ContactGroup("wheels", ["wheel_.*"], force_threshold=1.0, illegal=False),
            ContactGroup("base", ["base_link"], force_threshold=1.0, illegal=True),
        ],
    )


def _make_env(
    *,
    num_envs: int = 32,
    terrain=None,
    dr_pipeline=None,
    curriculum=None,
    compile_fast: bool = False,
    reset_randomizer=None,
    episode_length_s: float = 0.2,
    episode_metric_fns=None,
):
    spec = _make_wlp3_scale_spec()
    obs_pipe = ObsPipeline(
        {
            "policy": ObsGroup(
                "policy",
                [
                    ObsTerm("imu_rp", "imu.rp", noise_std=0.05),
                    ObsTerm("gyro", "imu.ang_vel_b", noise_std=0.1),
                    ObsTerm("leg_q", "joint_pos", group="legs"),
                    ObsTerm("wheel_qd", "joint_vel", group="wheels"),
                    ObsTerm("scan", "height_scan.height_scan"),
                    ObsTerm("cmd", "command"),
                ],
            ),
            "critic": ObsGroup(
                "critic",
                [
                    ObsTerm("imu_rp", "imu.true_rp"),
                    ObsTerm("all_q", "joint_pos"),
                    ObsTerm("all_qd", "joint_vel"),
                    ObsTerm("cmd", "command"),
                ],
            ),
        }
    )
    ctrl = ControlPipeline(
        CompositeActionMapper(
            [
                PositionResidualMapper("legs", scale=0.4),
                VelocityTargetMapper("wheels", scale=0.8),
            ]
        ),
        CompositeController(
            [
                PositionPD("legs", kp=35.0, kd=1.2),
                VelocityPI("wheels", kv=0.9, ki=0.1),
            ],
            delay_prob=0.5,
        ),
        compile_fast=compile_fast,
    )
    return TaskEnv(
        robot_spec=spec,
        sensors=[
            IMUSensorSpec(
                attitude_noise_std=0.05,
                gyro_noise_std=0.1,
                bias_rp_range=0.08,
                bias_gyro_range=0.12,
            ),
            EncoderSensorSpec(pos_noise_std=0.02, vel_noise_std=0.05),
            ContactSensorSpec(),
            RayCasterSpec(nx=3, ny=3, resolution=0.2, noise_std=0.03),
        ],
        obs_pipeline=obs_pipe,
        control_pipeline=ctrl,
        rewards={
            "alive": (lambda s: torch.ones(s.num_envs, device=s.device), 1.0),
            "torque_l2": (lambda s: -(s.motor_torque ** 2).mean(dim=-1), 0.001),
        },
        terminations={"tilt": lambda s: s.roll.abs() > 1.5},
        command_sampler=_SimpleCmd(),
        terrain=terrain,
        disturbance={"enabled": True, "force_xy": 10.0, "interval_s": 0.02, "duration_s": 0.04, "prob": 1.0},
        dr_pipeline=dr_pipeline,
        curriculum=curriculum,
        episode_metric_fns=episode_metric_fns,
        reset_randomizer=reset_randomizer,
        num_envs=num_envs,
        episode_length_s=episode_length_s,
        device="cpu",
        sim_backend="mock",
    )


# ---------------------------------------------------------------------------
# 1. BUG #1: Multi-point support footprint terrain spawn
# ---------------------------------------------------------------------------

def test_multipoint_support_footprint_spawn_zero_penetration():
    terrain = _SteepRidgeTerrain(peak_m=0.035, half_width_m=1.2)

    # Also test random yaw in reset_randomizer to verify yaw-rotated footprint clearance!
    def _rand_yaw(env, env_ids, root_state, q, qd):
        del env, env_ids, q, qd
        m = root_state.shape[0]
        yaws = torch.linspace(-math.pi, math.pi, m, device=root_state.device)
        root_state[:, 3] = torch.cos(0.5 * yaws)
        root_state[:, 4] = 0.0
        root_state[:, 5] = 0.0
        root_state[:, 6] = torch.sin(0.5 * yaws)

    env = _make_env(num_envs=32, terrain=terrain, reset_randomizer=_rand_yaw)
    env.reset()
    st = env.state
    yaw = st.yaw
    c, s = torch.cos(yaw), torch.sin(yaw)

    # Check BOTH wheel support points AND center are strictly >= ground elevation at every env!
    for dx, dy in ((0.0, 0.0), (0.0, 0.15), (0.0, -0.15)):
        wx = st.root_pos_w[:, 0] + c * dx - s * dy
        wy = st.root_pos_w[:, 1] + s * dx + c * dy
        gz = terrain.height_at(torch.stack([wx, wy], dim=-1))
        wheel_bottom_z = st.root_pos_w[:, 2] - env.robot_spec.spawn_pos[2]
        min_margin = float((wheel_bottom_z - gz).min().item())
        assert min_margin >= env.robot_spec.spawn_clearance_m - 1e-5, f"Penetration detected: {min_margin}"


# ---------------------------------------------------------------------------
# 2. BUG #2: eval_mode() isolation + gain scales + schema control_spec & robot_eval
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("compile_fast", [False, True])
def test_eval_mode_isolation_and_gain_scales(compile_fast: bool):
    dr = DRPipeline(
        [
            ControlGainDR(kp_range=(0.7, 1.3), kd_range=(0.7, 1.3), strength_range=(0.8, 1.2), delay_prob=0.8),
            PushVelocityDR(interval_s=0.02, max_vel_xy=0.5),
            SustainedForceDR(interval_s=0.02, duration_s=0.1, max_force_n=12.0, active_prob=1.0),
            MassPayloadDR(body_pattern="base.*", mass_delta_range=(-0.2, 0.2)),
            FrictionDR(static_range=(0.5, 1.1), dynamic_range=(0.4, 0.9)),
        ]
    )
    env = _make_env(num_envs=16, dr_pipeline=dr, compile_fast=compile_fast)
    env.reset()

    # Before eval_mode: IMU bias, DR gain scales, delay_prob, obs noise are all active
    imu = env.sensor_pipeline.get("imu")
    assert imu._bias_rp.abs().max().item() > 0.0
    kp_before, kd_before, st_before = env.control.get_gain_scales()
    assert (kp_before - 1.0).abs().max().item() > 1e-4
    assert env.control.delay_prob == pytest.approx(0.8)

    # Confirm gain scales visibly change motor torque in substep (both eager & compiled)
    env.control.prepare(torch.ones(16, 6) * 0.5, env.state)
    t_dr = env.control.substep(torch.zeros(16, 6), torch.zeros(16, 6), 0.002).clone()

    with env.eval_mode(disable_noise=True, disable_delay=True, disable_disturbance=True, disable_dr=True):
        # Reset inside eval_mode must KEEP zero bias, nominal 1.0 gains, zero delay, zero noise!
        env.reset()
        assert imu._bias_rp.abs().max().item() == 0.0
        assert imu._bias_gyro.abs().max().item() == 0.0
        assert env.control.delay_prob == 0.0
        assert dr.enabled is False
        kp_e, kd_e, st_e = env.control.get_gain_scales()
        assert torch.allclose(kp_e, torch.ones_like(kp_e))
        assert torch.allclose(kd_e, torch.ones_like(kd_e))
        assert torch.allclose(st_e, torch.ones_like(st_e))

        # Sensor readings inside eval_mode are exact ground truth (zero noise!)
        imu_read = imu.read(env)
        assert torch.allclose(imu_read["rp"], imu_read["true_rp"], atol=1e-6)
        assert torch.allclose(imu_read["ang_vel_b"], imu_read["true_ang_vel_b"], atol=1e-6)
        enc_read = env.sensor_pipeline.get("encoder").read(env)
        assert torch.allclose(enc_read["joint_pos"], enc_read["true_joint_pos"], atol=1e-6)

        # Two consecutive obs computes with no step must be bit-identical (zero obs noise)
        o1 = env.obs_pipeline.compute(env.state, update_history=False)["policy"]
        o2 = env.obs_pipeline.compute(env.state, update_history=False)["policy"]
        assert torch.allclose(o1, o2, atol=0.0)

        # Manual push via set_external_force still works inside eval_mode, while training disturbance is off
        env.step(torch.zeros(16, 6))
        assert env._external_force_w.abs().max().item() == 0.0
        assert env._dr_external_force_w.abs().max().item() == 0.0
        env.set_external_force([5.0, 0.0, 0.0])
        env.step(torch.zeros(16, 6))
        assert torch.allclose(env._external_force_w[:, 0], torch.full((16,), 5.0))
        env.set_external_force(None)

        # Nominal torque vs DR torque differs
        env.control.prepare(torch.ones(16, 6) * 0.5, env.state)
        t_nom = env.control.substep(torch.zeros(16, 6), torch.zeros(16, 6), 0.002).clone()
        assert (t_dr - t_nom).abs().max().item() > 1e-2

    # After exiting eval_mode: ALL prior states cleanly restored!
    assert env.control.delay_prob == pytest.approx(0.8)
    assert dr.enabled is True
    assert imu._bias_rp.abs().max().item() > 0.0
    kp_after, kd_after, st_after = env.control.get_gain_scales()
    assert torch.allclose(kp_after, kp_before)
    assert torch.allclose(kd_after, kd_before)
    assert torch.allclose(st_after, st_before)
    assert env.obs_pipeline.groups["policy"].enable_noise is True


def test_interface_schema_exports_control_spec_and_robot_eval():
    env = _make_env(num_envs=8)
    schema = env.get_interface_schema()

    assert "robot_eval" in schema
    reval = schema["robot_eval"]
    assert reval["nominal_height"] == pytest.approx(0.21)
    assert reval["min_eval_height"] == pytest.approx(0.10)
    assert reval["eval_vel_target"] == pytest.approx(0.6)
    assert reval["eval_push_vel"] == pytest.approx(0.3)
    assert reval["support_footprint_xy"] == [[0.0, 0.15], [0.0, -0.15]]

    assert "control_spec" in schema
    cspec = schema["control_spec"]
    assert cspec["action_dim"] == 6
    assert len(cspec["groups"]) == 2
    g_legs, g_wheels = cspec["groups"]
    assert g_legs["name"] == "legs"
    assert g_legs["mapper_type"] == "position_residual"
    assert g_legs["control_mode"] == "position_pd"
    assert g_legs["kp"] == [35.0, 35.0, 35.0, 35.0]
    assert g_legs["kd"] == [1.2, 1.2, 1.2, 1.2]
    assert g_legs["action_indices"] == [0, 1, 2, 3]
    assert g_wheels["name"] == "wheels"
    assert g_wheels["mapper_type"] == "velocity_target"
    assert g_wheels["control_mode"] == "velocity_pi"
    assert g_wheels["kv"] == [0.9, 0.9]
    assert g_wheels["ki"] == [0.1, 0.1]
    assert g_wheels["action_indices"] == [4, 5]


# ---------------------------------------------------------------------------
# 3. GAP #3: DRPipeline + CurriculumManager advancement + Checkpoint persistence
# ---------------------------------------------------------------------------

def test_dr_pipeline_and_curriculum_advancement_and_checkpoint_roundtrip(tmp_path: Path):
    dr = DRPipeline(
        [
            ControlGainDR(kp_range=(0.85, 1.15), kd_range=(0.85, 1.15), strength_range=(0.9, 1.1), delay_prob=0.25),
            PushVelocityDR(interval_s=0.04, max_vel_xy=0.4, scale_with_difficulty=True),
            SustainedForceDR(interval_s=0.04, duration_s=0.04, max_force_n=6.0, active_prob=1.0, scale_with_difficulty=True),
        ]
    )
    stages = [
        CurriculumStage(
            name="stage0_stand",
            difficulty=0.0,
            min_stage_s=0.1,
            min_episodes=16,
            min_survival=0.8,
            max_metrics={"tilt": 0.3},
            params={"command.vx_max": 0.2, "reward.alive": 1.0},
        ),
        CurriculumStage(
            name="stage1_walk",
            difficulty=0.6,
            min_stage_s=0.1,
            min_episodes=16,
            min_survival=0.8,
            max_metrics={"tilt": 0.3},
            params={"command.vx_max": 0.9, "reward.alive": 2.0, "dr.push_vel.max_vel_xy": 0.6},
        ),
        CurriculumStage(
            name="stage2_hard",
            difficulty=1.0,
            params={"command.vx_max": 1.5, "reward.alive": 3.0},
        ),
    ]
    curr = CurriculumManager(stages, ema_tau_episodes=16.0)
    env = _make_env(
        num_envs=16,
        dr_pipeline=dr,
        curriculum=curr,
        episode_length_s=0.08,  # 4 steps -> quick timeout survival episodes
        episode_metric_fns={"tilt": lambda s: s.roll.abs() + s.pitch.abs()},
    )

    assert curr.stage_idx == 0
    assert env.command_sampler.bounds["vx_max"] == pytest.approx(0.2)
    assert dr.difficulty == pytest.approx(0.0)

    # Step through enough episodes (all survive to timeout with tilt=0) -> advances stage0 -> stage1!
    for _ in range(15):
        _, _, _, _, extras = env.step(torch.zeros(16, 6))
        assert "curriculum" in extras

    assert curr.stage_idx >= 1
    assert env.get_reward_weights()["alive"] >= 2.0
    assert env.command_sampler.bounds["vx_max"] >= 0.9
    assert dr.get("push_vel").total_pushes > 0

    # Round-trip save & load via LabSession preserves exact curriculum stage & EMA state!
    cfg = BaseExperimentCfg(id="curr_test", robot="wlp3_scale_test", num_envs=16, total_iters=2)
    dummy_model = torch.nn.Linear(env.obs_dim, env.action_dim)
    with LabSession(cfg, run_dir=tmp_path / "run_curr", launch_sim=False, device="cpu") as s:
        ckpt_path = s.save_checkpoint(dummy_model, name="model_final.pt", env=env)
        saved_stage = curr.stage_idx
        saved_surv = curr.ema_survival

        # Create fresh curriculum at stage 0 and load checkpoint
        curr2 = CurriculumManager(stages, ema_tau_episodes=16.0)
        env2 = _make_env(num_envs=16, dr_pipeline=DRPipeline([]), curriculum=curr2, episode_length_s=0.08)
        assert curr2.stage_idx == 0
        s.load_checkpoint(ckpt_path, model=torch.nn.Linear(env.obs_dim, env.action_dim), env=env2, transfer_mode="none")
        assert curr2.stage_idx == saved_stage
        assert curr2.ema_survival == pytest.approx(saved_surv, rel=1e-5)
        assert env2.get_reward_weights()["alive"] == env.get_reward_weights()["alive"]


# ---------------------------------------------------------------------------
# 4. P0-1 Part A: LabSession write_provenance=False & write_status=False
# ---------------------------------------------------------------------------

def test_lab_session_preserves_provenance_and_status_when_disabled(tmp_path: Path):
    run_dir = tmp_path / "existing_train_run"
    train_cfg = BaseExperimentCfg(id="train_exp", robot="wlp3_scale_test", num_envs=32, total_iters=50)

    # First create a normal training session that writes provenance + status.json
    with LabSession(train_cfg, run_dir=run_dir, mode="train", launch_sim=False, device="cpu") as s:
        s.log(10, {"ep_return_mean": 42.5}, print_console=False)

    guarded_files = [
        run_dir / "config_resolved.yaml",
        run_dir / "config_resolved.json",
        run_dir / "git_commit.txt",
        run_dir / "git_diff.patch",
        run_dir / "status.json",
    ]
    before_bytes = {p.name: p.read_bytes() for p in guarded_files}
    assert all(len(b) > 0 for k, b in before_bytes.items() if k != "git_diff.patch")

    # Now enter an eval LabSession pointing at the SAME run_dir with write_provenance=False, write_status=False
    eval_cfg = BaseExperimentCfg(id="different_eval_cfg", robot="other_bot", num_envs=4, total_iters=1)
    with LabSession(
        eval_cfg,
        run_dir=run_dir,
        mode="eval",
        launch_sim=False,
        device="cpu",
        write_provenance=False,
        write_status=False,
    ) as eval_s:
        assert eval_s.write_provenance is False
        assert eval_s.write_status is False
        assert eval_s.writer is None
        eval_s.write_json("eval.json", {"score": 88.0})

    # Verify every single guarded file is BYTE-IDENTICAL!
    for p in guarded_files:
        assert p.read_bytes() == before_bytes[p.name], f"{p.name} was modified!"
    assert (run_dir / "eval.json").is_file()


# ---------------------------------------------------------------------------
# 5. Final Audit Fixes (#158): eval_mode delay_prob preservation, MassPayloadDR
#    inertia scaling + throttling, set_command width safety, apply_push_velocity
# ---------------------------------------------------------------------------

def test_eval_mode_preserves_difficulty_scaled_delay_prob():
    ctrl_dr = ControlGainDR(
        kp_range=(0.8, 1.2),
        kd_range=(0.8, 1.2),
        strength_range=(0.9, 1.1),
        delay_prob=0.8,
        scale_with_difficulty=True,
    )
    dr = DRPipeline([ctrl_dr], difficulty=0.25)
    env = _make_env(num_envs=8, dr_pipeline=dr)
    # Apply difficulty=0.25 -> scaled delay_prob should be 0.8 * 0.25 = 0.20 (NOT raw 0.80!)
    dr.on_step(env, difficulty=0.25)
    env.reset()
    assert env.control.delay_prob == pytest.approx(0.20, abs=1e-6)

    with env.eval_mode(disable_delay=True, disable_dr=True):
        assert env.control.delay_prob == 0.0
        assert dr.enabled is False

    # Exiting eval_mode MUST preserve curriculum-scaled 0.20 (not clobber to raw 0.80!)
    assert dr.enabled is True
    assert env.control.delay_prob == pytest.approx(0.20, abs=1e-6)
    assert ctrl_dr.current_delay_prob == pytest.approx(0.20, abs=1e-6)


def test_mass_payload_inertia_scaling_and_reset_throttling():
    mass_dr = MassPayloadDR(
        body_pattern="base.*",
        mass_delta_range=(0.5, 0.5),  # deterministic +0.5 on 1.0kg mock base -> 1.5x mass & 1.5x inertia!
        nominal_mass_mock=1.0,
        apply_once_at_init=True,
    )
    fric_dr = FrictionDR(static_range=(0.6, 1.0), dynamic_range=(0.5, 0.9), randomize_every_n_resets=3)
    dr = DRPipeline([mass_dr, fric_dr])
    env = _make_env(num_envs=8, dr_pipeline=dr)

    # First reset applied both
    assert mass_dr.apply_count == 1
    assert torch.allclose(mass_dr.mock_masses, torch.full((8, 1), 1.5))
    assert torch.allclose(mass_dr.applied_inertia_scale, torch.full((8, 1), 1.5))
    expected_inertia = torch.eye(3).reshape(1, 9).expand(8, 9) * 1.5
    assert torch.allclose(mass_dr.mock_inertias, expected_inertia)

    # Subsequent resets MUST NOT re-apply when apply_once_at_init=True
    env.reset()
    env.reset()
    assert mass_dr.apply_count == 1
    # FrictionDR with randomize_every_n_resets=3: reset #1 applied, #2 & #3 skipped, #4 applies!
    assert fric_dr.apply_count == 1
    env.reset()
    assert fric_dr.apply_count == 2

    # eval_mode disables to nominal 1.0 mass/inertia and restores 1.5x cleanly on exit!
    with env.eval_mode(disable_dr=True):
        assert torch.allclose(mass_dr.mock_masses, torch.full((8, 1), 1.0))
        assert torch.allclose(mass_dr.mock_inertias, torch.eye(3).reshape(1, 9).expand(8, 9))
    assert torch.allclose(mass_dr.mock_masses, torch.full((8, 1), 1.5))
    assert torch.allclose(mass_dr.mock_inertias, expected_inertia)


def test_set_command_width_safety_and_apply_push_velocity():
    env = _make_env(num_envs=8)
    assert env.command_dim == 3

    # Passing wider 6D command safely slices to 3D without breaking obs width!
    env.set_command([0.5, -0.2, 0.3, 0.1, 0.2, 0.4])
    assert env._command.shape == (8, 3)
    assert torch.allclose(env._command[0], torch.tensor([0.5, -0.2, 0.3]))

    # Passing narrower 1D command zero-pads to 3D cleanly
    env.set_command([0.7])
    assert env._command.shape == (8, 3)
    assert torch.allclose(env._command[0], torch.tensor([0.7, 0.0, 0.0]))

    # apply_push_velocity supports BOTH 2D [vx, vy] and 3D [vx, vy, vz] deltas
    ids = torch.tensor([0, 2], dtype=torch.long)
    before = env._raw_root_lin_vel_w()[ids].clone()
    env.apply_push_velocity(ids, [0.4, -0.3])
    after_2d = env._raw_root_lin_vel_w()[ids].clone()
    assert torch.allclose(after_2d - before, torch.tensor([[0.4, -0.3, 0.0], [0.4, -0.3, 0.0]]))

    env.apply_push_velocity(ids, [0.0, 0.0, 0.25])
    after_3d = env._raw_root_lin_vel_w()[ids].clone()
    assert torch.allclose(after_3d - after_2d, torch.tensor([[0.0, 0.0, 0.25], [0.0, 0.0, 0.25]]))


def test_export_preserves_critic_hidden_dims_and_norm_eps(tmp_path: Path):
    from core.export import export_policy

    # Construct a minimal asymmetric checkpoint with distinct critic_hidden_dims & custom norm_eps=1e-2
    actor = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.ELU(), torch.nn.Linear(32, 2))
    critic = torch.nn.Sequential(
        torch.nn.Linear(10, 64), torch.nn.ELU(), torch.nn.Linear(64, 32), torch.nn.ELU(), torch.nn.Linear(32, 1)
    )
    sd = {
        "actor_norm._mean": torch.zeros(1, 6),
        "actor_norm._var": torch.ones(1, 6),
        "actor_norm._std": torch.ones(1, 6),
        "actor_norm.count": torch.tensor(10.0, dtype=torch.float64),
    }
    for k, v in actor.state_dict().items():
        sd[f"actor.{k}"] = v
    for k, v in critic.state_dict().items():
        sd[f"critic.{k}"] = v

    ckpt = {
        "robot": "asym_test",
        "policy_state_dict": sd,
        "policy_cfg": {
            "arch": "mlp",
            "actor_dim": 6,
            "critic_dim": 10,
            "action_dim": 2,
            "hidden_dims": [32],
            "critic_hidden_dims": [64, 32],
            "norm_eps": 1e-2,
            "activation": "elu",
            "empirical_norm": True,
        },
        "interface_schema": {
            "robot": "asym_test",
            "obs_groups": {"policy": {"dim": 6, "columns": [f"o{i}" for i in range(6)]}},
            "action": {"dim": 2, "columns": ["a0", "a1"]},
        },
    }
    ckpt_path = tmp_path / "asym_mlp.pt"
    torch.save(ckpt, ckpt_path)
    rep = export_policy(ckpt_path, tmp_path / "out", fmt="bundle", verify=True)
    assert rep["ok"] is True
    assert rep["verification"]["verified"] is True
    assert rep["critic_hidden_dims"] == [64, 32]
    assert rep["norm_eps"] == pytest.approx(1e-2)



