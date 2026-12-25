"""Pytest suite verifying single-robot platform binding AND multi-morphology zero-hardcoding."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import mujoco
import pytest

RESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(RESEARCH_DIR) not in sys.path or sys.path[0] != str(RESEARCH_DIR):
    sys.path.insert(0, str(RESEARCH_DIR))

from active_robot import ACTIVE_ROBOT, get_active_robot_info, get_active_robot_spec
from core.config import discover_experiments
from core.robot_spec import inspect_usd
from tests.fixtures.experiments import arm_walker_8dof_ppo, cartpole_ppo
from tests.fixtures.robots.arm_walker_8dof import make_arm_walker_spec
from tests.fixtures.robots.cartpole_demo import make_cartpole_spec


def _run_cli(*args: str) -> dict:
    cmd = [sys.executable, str(RESEARCH_DIR / "cli.py"), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
    return json.loads(res.stdout)


def test_single_robot_platform_binding_and_cli() -> None:
    info = get_active_robot_info()
    assert info["name"] == ACTIVE_ROBOT
    assert info["dof"] >= 1
    assert info["control_hz"] > 0.0
    assert Path(info["usd_path"]).exists()

    cli_info = _run_cli("robot-info", "--json")
    assert cli_info["name"] == ACTIVE_ROBOT
    assert cli_info["dof"] == info["dof"]
    assert len(cli_info["joint_groups"]) >= 1

    exp_payload = _run_cli("list-experiments", "--json")
    assert exp_payload["robot"]["name"] == ACTIVE_ROBOT
    assert len(exp_payload["experiments"]) >= 1
    assert all(e["robot"] == ACTIVE_ROBOT for e in exp_payload["experiments"])


def test_live_experiments_only_target_active_robot() -> None:
    entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
    active_entries = {k: v for k, v in entries.items() if v.make_cfg().robot == ACTIVE_ROBOT}
    assert len(active_entries) >= 1
    for eid, entry in active_entries.items():
        cfg = entry.make_cfg({"num_envs": 4})
        assert cfg.robot == ACTIVE_ROBOT, f"{eid} targets {cfg.robot} != {ACTIVE_ROBOT}"
        env = entry.build_env(cfg, sim_backend="mock", device="cpu")
        try:
            env.reset()
            algo = entry.build_algo(cfg, env)
            batch = algo.collect_rollout(env, steps=4)
            stats = algo.update(batch)
            assert stats, f"Empty stats for {eid}"
        finally:
            env.close()


@pytest.mark.parametrize(
    "label,spec_fn,expected_dof,expected_joints",
    [
        ("cartpole_demo", make_cartpole_spec, 2, ["cart_slider", "pole_hinge"]),
        (
            "wheel_biped_ref",
            lambda: __import__("robots.wheel_biped_ref", fromlist=["make_wheel_biped_spec"]).make_wheel_biped_spec(),
            6,
            ["leg_L_hip", "leg_L_knee", "leg_R_hip", "leg_R_knee", "wheel_L", "wheel_R"],
        ),
        (
            "arm_walker_8dof",
            make_arm_walker_spec,
            8,
            ["arm_yaw", "arm_pitch", "wheel_R", "wheel_L", "leg_R_hip", "leg_R_knee", "leg_L_hip", "leg_L_knee"],
        ),
    ],
)
def test_multi_morphology_assets_and_zero_hardcoding(
    label: str, spec_fn, expected_dof: int, expected_joints: list[str]
) -> None:
    spec = spec_fn()
    assert spec.num_joints == expected_dof
    assert spec.all_joint_names() == expected_joints
    assert Path(spec.usd_path).exists()
    assert Path(spec.mjcf_path).exists()

    # Verify USD inspection discovers every joint cleanly
    insp = inspect_usd(spec.usd_path)
    usd_joints = set(insp.get("joint_names", insp.get("joints", [])))
    assert set(expected_joints).issubset(usd_joints)

    # Verify MuJoCo 3.3.7 loads and steps matching MJCF cleanly
    model = mujoco.MjModel.from_xml_path(spec.mjcf_path)
    data = mujoco.MjData(model)
    for _ in range(20):
        mujoco.mj_step(model, data)


def test_fixture_experiments_multi_dof_ppo_e2e() -> None:
    # 2-DOF cartpole fixture
    cp_cfg = cartpole_ppo.CartpolePPOCfg(num_envs=4)
    cp_env = cartpole_ppo.build_env(cp_cfg, sim_backend="mock", device="cpu")
    try:
        assert cp_env.obs_dim == 5 and cp_env.action_dim == 1
        cp_algo = cartpole_ppo.build_algo(cp_cfg, cp_env)
        st = cp_algo.update(cp_algo.collect_rollout(cp_env, steps=4))
        assert "loss/total" in st
    finally:
        cp_env.close()

    # 8-DOF heterogeneous arm-walker fixture (distinct joint order!)
    aw_cfg = arm_walker_8dof_ppo.ArmWalker8DOFPPO(num_envs=4)
    aw_env = arm_walker_8dof_ppo.build_env(aw_cfg, sim_backend="mock", device="cpu")
    try:
        assert aw_env.obs_dim == 55 and aw_env.action_dim == 8
        schema = aw_env.get_interface_schema()
        assert schema["action"]["dim"] == 8
        aw_algo = arm_walker_8dof_ppo.build_algo(aw_cfg, aw_env)
        st = aw_algo.update(aw_algo.collect_rollout(aw_env, steps=4))
        assert "loss/total" in st
    finally:
        aw_env.close()
