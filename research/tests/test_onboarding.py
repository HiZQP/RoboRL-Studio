"""Unit & integration tests for the First-Time Robot Import & Onboarding Engine."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

RESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(RESEARCH_DIR) not in sys.path or sys.path[0] != str(RESEARCH_DIR):
    sys.path.insert(0, str(RESEARCH_DIR))

from onboarding import (
    activate_robot,
    generate_robot_scaffold,
    inspect_asset,
    onboarding_status,
)


def _run_cli(*args: str) -> dict:
    cmd = [sys.executable, str(RESEARCH_DIR / "cli.py"), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=True)
    return json.loads(res.stdout)


def test_inspect_urdf_and_usd_and_zip(tmp_path: Path) -> None:
    wb_urdf = RESEARCH_DIR / "robots" / "wheel_biped_ref" / "wheel_biped_ref.urdf"
    wb_usd = RESEARCH_DIR / "robots" / "wheel_biped_ref" / "wheel_biped_ref.usd"
    wb_xml = RESEARCH_DIR / "robots" / "wheel_biped_ref" / "wheel_biped_ref.xml"

    # 1. URDF inspection
    u_info = inspect_asset(wb_urdf)
    assert u_info["ok"] is True
    assert u_info["asset_type"] == "urdf"
    assert u_info["num_joints"] == 6
    assert u_info["base_body_name"] == "base_link"
    assert "legs" in u_info["suggested_groups"]
    assert "wheels" in u_info["suggested_groups"]
    assert "wheel_L_link" in u_info["suggested_contacts"]["support"]
    assert "base_link" in u_info["suggested_contacts"]["illegal"]
    assert u_info["mjcf_path"] == str(wb_xml)

    # 2. USD inspection
    s_info = inspect_asset(wb_usd)
    assert s_info["ok"] is True
    assert s_info["asset_type"] == "usd"
    assert s_info["num_joints"] == 6
    assert "legs" in s_info["suggested_groups"]
    assert "wheels" in s_info["suggested_groups"]

    # 3. Safe ZIP inspection (URDF + MJCF)
    good_zip = tmp_path / "pkg.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.write(wb_urdf, "robot/wheel_biped_ref.urdf")
        zf.write(wb_xml, "robot/wheel_biped_ref.xml")
    z_info = inspect_asset(good_zip)
    assert z_info["ok"] is True
    assert z_info["num_joints"] == 6
    assert z_info["mjcf_path"] and Path(z_info["mjcf_path"]).exists()

    # 4. Zip-slip rejection
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.urdf", "<robot name='evil'/>")
    with pytest.raises(ValueError, match="zip-slip|Unsafe"):
        inspect_asset(bad_zip)


def test_scaffold_generation_usd_activate_and_restore(tmp_path: Path) -> None:
    robot_id = "ut_onboard_bot"
    robot_dir = RESEARCH_DIR / "robots" / robot_id
    exp_dir = RESEARCH_DIR / "experiments" / f"{robot_id}_baseline"
    wb_usd = RESEARCH_DIR / "robots" / "wheel_biped_ref" / "wheel_biped_ref.usd"

    st0 = _run_cli("onboard", "status", "--json")
    assert st0["ok"] is True and st0["initialized"] is True
    orig_active = st0["active_robot"] or "wheel_biped_ref"

    try:
        insp = _run_cli("onboard", "inspect", str(wb_usd), "--json")
        assert insp["ok"] is True and insp["num_joints"] == 6

        payload = {
            "robot_id": robot_id,
            "title": "Unit Test Onboard Bot (6-DOF)",
            "description": "Temporary scaffold test robot",
            "asset_path": str(wb_usd),
            "sim_dt": 0.002,
            "decimation": 10,
            "spawn_z": 0.56,
            "joint_groups": [
                {
                    "name": "legs",
                    "control_mode": "position_pd",
                    "kp": 60.0,
                    "kd": 3.0,
                    "joints": [j for j in insp["joints"] if j["suggested_group"] == "legs"],
                },
                {
                    "name": "wheels",
                    "control_mode": "velocity_pi",
                    "kv": 1.8,
                    "ki": 0.05,
                    "joints": [j for j in insp["joints"] if j["suggested_group"] == "wheels"],
                },
            ],
            "contact_groups": insp["suggested_contacts"],
            "sensors": {"imu": True, "encoder": True, "contact": True, "raycaster": False},
            "activate": True,
        }
        spec_json = tmp_path / "spec_payload.json"
        spec_json.write_text(json.dumps(payload), encoding="utf-8")

        gen = _run_cli("onboard", "generate", "--spec-json", str(spec_json), "--json")
        assert gen["ok"] is True
        assert gen["robot_id"] == robot_id
        assert gen["activated"] is True
        assert Path(gen["spec_path"]).exists()
        for fkey in ("spec", "sensors", "observations", "control", "dr"):
            assert Path(gen["robot_files"][fkey]).is_file()
        assert Path(gen["experiment_path"]).exists()
        for cfn in ("config.py", "scene.py", "rewards.py", "terminations.py", "env.py"):
            assert (exp_dir / cfn).is_file(), f"Missing {cfn}"
        assert Path(gen["usd_path"]).exists()

        # Verify list-experiments now shows ONLY ut_onboard_bot_baseline!
        exps_new = _run_cli("list-experiments", "--json")
        assert exps_new["robot"]["name"] == robot_id
        assert [e["id"] for e in exps_new["experiments"]] == [f"{robot_id}_baseline"]

        # Verify generated experiment runs mock PPO step cleanly!
        from core.config import discover_experiments

        entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
        entry = entries[f"{robot_id}_baseline"]
        cfg = entry.make_cfg({"num_envs": 4})
        env = entry.build_env(cfg, sim_backend="mock", device="cpu")
        try:
            env.reset()
            algo = entry.build_algo(cfg, env)
            st = algo.update(algo.collect_rollout(env, steps=4))
            assert "loss/total" in st
        finally:
            env.close()

        # Switch back to wheel_biped_ref via cli.py onboard activate & verify 5 experiments
        act = _run_cli("onboard", "activate", "wheel_biped_ref", "--json")
        assert act["ok"] is True and act["active_robot"] == "wheel_biped_ref"

        exps_wb = _run_cli("list-experiments", "--json")
        assert exps_wb["robot"]["name"] == "wheel_biped_ref"
        assert len(exps_wb["experiments"]) == 5
    finally:
        activate_robot(orig_active)
        if robot_dir.exists():
            shutil.rmtree(robot_dir)
        if exp_dir.exists():
            shutil.rmtree(exp_dir, ignore_errors=True)


def test_fixed_base_underactuated_double_pendulum_urdf_only(tmp_path: Path) -> None:
    """Verify fixed-base heuristic, passive control_mode, auto-MJCF, multi-DOF cartpole_hold eval & 3D MP4 video."""
    dp_urdf = tmp_path / "double_pendulum_ut.urdf"
    dp_urdf.write_text(
        """<?xml version="1.0"?>
<robot name="double_pendulum_ut">
  <link name="rail_link">
    <inertial><mass value="5.0"/><inertia ixx="0.02" iyy="1.0" izz="1.0" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="5.0 0.04 0.04"/></geometry><material name="g"><color rgba="0.4 0.4 0.45 1"/></material></visual>
  </link>
  <link name="cart_link">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.3 0.2 0.14"/></geometry><material name="b"><color rgba="0.2 0.5 0.9 1"/></material></visual>
    <collision><geometry><box size="0.3 0.2 0.14"/></geometry></collision>
  </link>
  <joint name="cart_slider" type="prismatic">
    <parent link="rail_link"/><child link="cart_link"/>
    <origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.5" upper="2.5" effort="60.0" velocity="10.0"/>
  </joint>
  <link name="pole1_link">
    <inertial><origin xyz="0 0 0.3"/><mass value="0.2"/><inertia ixx="0.006" iyy="0.006" izz="0.0005" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.3"/><geometry><cylinder radius="0.02" length="0.6"/></geometry><material name="o"><color rgba="0.95 0.45 0.15 1"/></material></visual>
    <collision><origin xyz="0 0 0.3"/><geometry><cylinder radius="0.02" length="0.6"/></geometry></collision>
  </link>
  <joint name="pole1_hinge" type="revolute">
    <parent link="cart_link"/><child link="pole1_link"/>
    <origin xyz="0 0 0.07"/><axis xyz="0 1 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="0.0" velocity="20.0"/>
  </joint>
  <link name="pole2_link">
    <inertial><origin xyz="0 0 0.25"/><mass value="0.15"/><inertia ixx="0.004" iyy="0.004" izz="0.0004" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.25"/><geometry><cylinder radius="0.018" length="0.5"/></geometry><material name="t"><color rgba="0.2 0.85 0.65 1"/></material></visual>
    <collision><origin xyz="0 0 0.25"/><geometry><cylinder radius="0.018" length="0.5"/></geometry></collision>
  </link>
  <joint name="pole2_hinge" type="revolute">
    <parent link="pole1_link"/><child link="pole2_link"/>
    <origin xyz="0 0 0.6"/><axis xyz="0 1 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="0.0" velocity="20.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    insp = inspect_asset(dp_urdf)
    assert insp["ok"] is True
    assert insp["suggested_fix_root_link"] is True
    assert insp["suggested_contacts"]["illegal"] == []
    assert insp["suggested_groups"]["cart"]["control_mode"] == "direct_torque"
    assert insp["suggested_groups"]["pole"]["control_mode"] == "passive"
    assert insp["suggested_groups"]["pole"]["joints"] == ["pole1_hinge", "pole2_hinge"]

    robot_id = "ut_double_pend"
    robot_dir = RESEARCH_DIR / "robots" / robot_id
    exp_dir = RESEARCH_DIR / "experiments" / f"{robot_id}_baseline"
    orig_active = onboarding_status().get("active_robot") or "wheel_biped_ref"
    try:
        payload = {
            "robot_id": robot_id,
            "title": "UT Double Pendulum (3-DOF)",
            "asset_path": str(dp_urdf),
            "fix_root_link": True,
            "sim_dt": 0.005,
            "decimation": 4,
            "spawn_z": 1.0,
            "joint_groups": [
                {
                    "name": "cart",
                    "control_mode": "direct_torque",
                    "joints": [j for j in insp["joints"] if j["suggested_group"] == "cart"],
                },
                {
                    "name": "pole",
                    "control_mode": "passive",
                    "joints": [j for j in insp["joints"] if j["suggested_group"] == "pole"],
                },
            ],
            "contact_groups": {"support": [], "illegal": []},
            "sensors": {"imu": False, "encoder": True, "contact": False, "raycaster": False},
            "activate": False,
        }
        gen = generate_robot_scaffold(payload)
        assert gen["ok"] is True
        assert gen["converted_from_urdf"] is True
        assert gen["mjcf_path"] and Path(gen["mjcf_path"]).exists()
        # Verify 5 fixed robot files + dynamic cart_limit = 0.95 * 2.5 = 2.375 in course package env.py
        for fkey in ("spec", "sensors", "observations", "control", "dr"):
            assert Path(gen["robot_files"][fkey]).is_file()
        exp_src = (exp_dir / "terminations.py").read_text(encoding="utf-8")
        assert "> 2.375" in exp_src

        # Verify generated baseline builds, steps PPO, runs multi-DOF cartpole_hold eval & renders real MuJoCo 3D MP4!
        from core.config import discover_experiments
        from eval.suite import evaluate_policy

        entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
        entry = entries[f"{robot_id}_baseline"]
        cfg = entry.make_cfg({"num_envs": 4})
        env = entry.build_env(cfg, sim_backend="mock", device="cpu")
        try:
            assert env.action_dim == 1  # only cart actuated; 2 poles passive!
            assert env.robot_spec.num_joints == 3
            assert env.robot_spec.fix_root_link is True
            algo = entry.build_algo(cfg, env)
            st = algo.update(algo.collect_rollout(env, steps=4))
            assert "loss/total" in st

            ev = evaluate_policy(
                env,
                algo.policy,
                suites=["cartpole_hold"],
                steps_per_suite=20,
                out_dir=tmp_path / "ev_out",
                record_video=True,
            )
            assert "cart_pos_rmse_m" in ev["metrics"]
            assert "pole_tilt_rms_rad" in ev["metrics"]
            assert "vel_rmse" not in ev["metrics"]
            assert "max_disp_m" not in ev["metrics"]
            assert ev["video"] and ev["video"]["valid"] is True
            assert ev["video"]["renderer"].startswith("mujoco_")
            assert ev["video"]["size_bytes"] > 5000
        finally:
            env.close()
    finally:
        activate_robot(orig_active)
        if robot_dir.exists():
            shutil.rmtree(robot_dir)
        if exp_dir.exists():
            shutil.rmtree(exp_dir, ignore_errors=True)
