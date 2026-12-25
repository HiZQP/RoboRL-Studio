"""Unit & integration tests for 5-file Course Packages (`course_manager.py`) & `SceneHooks`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

RESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(RESEARCH_DIR) not in sys.path or sys.path[0] != str(RESEARCH_DIR):
    sys.path.insert(0, str(RESEARCH_DIR))

from core.config import discover_experiments
from core.task_env import SceneHooks
from course_manager import create_course, delete_course, list_courses


def _run_cli(*args: str, check: bool = True) -> tuple[int, dict]:
    cmd = [sys.executable, str(RESEARCH_DIR / "cli.py"), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if check and res.returncode != 0:
        raise AssertionError(f"CLI failed {args}: rc={res.returncode}\nOUT:{res.stdout}\nERR:{res.stderr}")
    return res.returncode, json.loads(res.stdout)


def test_course_package_crud_all_three_modes_and_guards(tmp_path: Path) -> None:
    rc, initial = _run_cli("course", "list", "--json")
    assert rc == 0 and initial["ok"] is True
    assert len(initial["courses"]) >= 1
    base_id = initial["courses"][0]["id"]
    active_robot = initial["robot"]

    # Confirm user workspace package is importable directly
    import workspace  # noqa: F401
    assert (RESEARCH_DIR / "workspace" / "configs").is_dir()
    assert (RESEARCH_DIR / "workspace" / "resources").is_dir()

    if len(initial["courses"]) == 1:
        assert initial["courses"][0]["deletable"] is False
        rc_del, del_err = _run_cli("course", "delete", base_id, "--json", check=False)
        assert rc_del != 0 and del_err["ok"] is False

    with pytest.raises(ValueError):
        create_course({"mode": "flat_standard", "course_id": "Bad-Name"})
    with pytest.raises(ValueError):
        create_course({"mode": "flat_standard", "course_id": "_common"})
    with pytest.raises(ValueError):
        create_course({"mode": "flat_standard", "course_id": base_id})

    created_ids = ["ut_course_flat", "ut_course_derive", "ut_course_loop"]
    try:
        # 1. flat_standard 5-file Course Package (config / scene / rewards / terminations / env)
        p_flat = tmp_path / "flat.json"
        p_flat.write_text(
            json.dumps(
                {
                    "mode": "flat_standard",
                    "course_id": "ut_course_flat",
                    "title": "UT Flat 5-File Package",
                    "description": "Flat ground with DR & curriculum",
                    "enable_dr": True,
                    "enable_curriculum": True,
                    "control_mode": "default",
                }
            ),
            encoding="utf-8",
        )
        _, r_flat = _run_cli("course", "create", "--spec-json", str(p_flat), "--json")
        assert r_flat["ok"] is True and r_flat["id"] == "ut_course_flat"
        assert r_flat["is_package"] is True
        flat_pkg = Path(r_flat["package_dir"])
        for fn in ("__init__.py", "config.py", "scene.py", "rewards.py", "terminations.py", "env.py"):
            assert (flat_pkg / fn).is_file(), f"Missing {fn} in course package"
        scene_src = (flat_pkg / "scene.py").read_text(encoding="utf-8")
        rew_src = (flat_pkg / "rewards.py").read_text(encoding="utf-8")
        cfg_src = (flat_pkg / "config.py").read_text(encoding="utf-8")
        env_src = (flat_pkg / "env.py").read_text(encoding="utf-8")
        assert "FlatTerrain()" in scene_src and "build_scene_hooks" in scene_src
        assert "DEFAULT_REWARD_WEIGHTS" in rew_src and "from .rewards import DEFAULT_REWARD_WEIGHTS" in cfg_src
        assert "build_dr_pipeline" in env_src and "CurriculumManager" in env_src and "scene_hooks=" in env_src

        # Verify editing DEFAULT_REWARD_WEIGHTS in rewards.py propagates automatically into config.py defaults on reload!
        rew_src_edited = rew_src.replace('"alive": 1.0,', '"alive": 2.75,')
        assert rew_src_edited != rew_src
        (flat_pkg / "rewards.py").write_text(rew_src_edited, encoding="utf-8")
        reloaded = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
        assert reloaded["ut_course_flat"].make_cfg().rewards["alive"] == pytest.approx(2.75)

        # Add a custom user helper file inside ut_course_flat to confirm deep-copy derive preserves it!
        (flat_pkg / "my_custom_helper.py").write_text("HELPER_MAGIC = 42\n", encoding="utf-8")

        # 2. derive from ut_course_flat (must deep-copy entire package including user helper + edited rewards!)
        p_der = tmp_path / "derive.json"
        p_der.write_text(
            json.dumps(
                {
                    "mode": "derive",
                    "course_id": "ut_course_derive",
                    "source_id": "ut_course_flat",
                    "title": "UT Derived Package",
                }
            ),
            encoding="utf-8",
        )
        _, r_der = _run_cli("course", "create", "--spec-json", str(p_der), "--json")
        assert r_der["ok"] is True and r_der["id"] == "ut_course_derive"
        der_pkg = Path(r_der["package_dir"])
        assert (der_pkg / "my_custom_helper.py").is_file()
        assert "HELPER_MAGIC = 42" in (der_pkg / "my_custom_helper.py").read_text(encoding="utf-8")

        # 3. custom_loop Course Package (5 core files + train.py)
        p_loop = tmp_path / "loop.json"
        p_loop.write_text(
            json.dumps(
                {
                    "mode": "custom_loop",
                    "course_id": "ut_course_loop",
                    "title": "UT Explicit Loop",
                    "control_mode": "direct_torque",
                }
            ),
            encoding="utf-8",
        )
        _, r_loop = _run_cli("course", "create", "--spec-json", str(p_loop), "--json")
        assert r_loop["ok"] is True and r_loop["id"] == "ut_course_loop"
        assert (Path(r_loop["package_dir"]) / "train.py").is_file()
        assert r_loop["experiment"]["has_custom_train"] is True
        assert "train" in r_loop["course_files"]

        # Verify course list sees all 3 new packages
        _, after = _run_cli("course", "list", "--json")
        by_id = {c["id"]: c for c in after["courses"]}
        for cid in created_ids:
            assert cid in by_id and by_id[cid]["deletable"] is True
            assert by_id[cid]["is_package"] is True
            assert {"config", "scene", "rewards", "terminations", "env"}.issubset(set(by_id[cid]["course_files"].keys()))
        assert "train" in by_id["ut_course_loop"]["course_files"]
        assert by_id["ut_course_derive"]["template_kind"] == "derive"
        assert by_id["ut_course_flat"]["template_kind"] == "flat_standard"

        # Verify mock-env build + DRPipeline + PPO rollout + update on ALL 3 generated packages
        entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
        for cid in created_ids:
            entry = entries[cid]
            cfg = entry.make_cfg({"num_envs": 4})
            assert cfg.robot == active_robot
            env = entry.build_env(cfg, sim_backend="mock", device="cpu")
            try:
                if cid in ("ut_course_flat", "ut_course_derive"):
                    assert env.dr_pipeline is not None
                env.reset()
                algo = entry.build_algo(cfg, env)
                st = algo.update(algo.collect_rollout(env, steps=4))
                assert "loss/total" in st
            finally:
                env.close()

        for cid in created_ids:
            _, r_del = _run_cli("course", "delete", cid, "--json")
            assert r_del["ok"] is True and r_del["deleted"] == cid
            assert not (RESEARCH_DIR / "experiments" / cid).exists()
    finally:
        for cid in created_ids:
            pkg = RESEARCH_DIR / "experiments" / cid
            if pkg.is_dir():
                shutil.rmtree(pkg, ignore_errors=True)
            f = RESEARCH_DIR / "experiments" / f"{cid}.py"
            if f.exists():
                f.unlink()


def test_last_course_guard_and_floating_base_flat_package(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import course_manager as cm
    from active_robot import load_robot_spec

    monkeypatch.setattr(
        cm,
        "list_courses",
        lambda: {
            "ok": True,
            "robot": "dummy_bot",
            "courses": [
                {
                    "id": "only_course",
                    "is_package": True,
                    "package_dir": str(RESEARCH_DIR / "experiments" / "only_course"),
                    "file_path": str(RESEARCH_DIR / "experiments" / "only_course" / "config.py"),
                    "deletable": False,
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="最后一个课程|1"):
        cm.delete_course("only_course")

    spec = load_robot_spec("wheel_biped_ref")
    files_map = cm._render_flat_course_package(
        mode="flat_standard",
        course_id="ut_wb_flat_check",
        title="Wheel-Biped Flat Check",
        description="Floating-base 5-file package + DR + Curriculum",
        spec=spec,
        enable_dr=True,
        enable_curriculum=True,
        control_mode="default",
    )
    assert "FlatTerrain()" in files_map["scene.py"] and "PlanarVel6DCommandSampler" in files_map["scene.py"]
    assert "DEFAULT_REWARD_WEIGHTS" in files_map["rewards.py"]
    assert "tilt_limit" in files_map["terminations.py"]
    assert "CurriculumManager" in files_map["env.py"] and "from robots.wheel_biped_ref.dr import build_dr_pipeline" in files_map["env.py"]

    pkg_dir = RESEARCH_DIR / "experiments" / "ut_wb_flat_check"
    try:
        pkg_dir.mkdir(parents=True, exist_ok=False)
        for fn, code in files_map.items():
            (pkg_dir / fn).write_text(code, encoding="utf-8")
        entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
        entry = entries["ut_wb_flat_check"]
        cfg = entry.make_cfg({"num_envs": 4})
        env = entry.build_env(cfg, sim_backend="mock", device="cpu")
        try:
            assert env.dr_pipeline is not None
            env.reset()
            algo = entry.build_algo(cfg, env)
            st = algo.update(algo.collect_rollout(env, steps=4))
            assert "loss/total" in st
        finally:
            env.close()
    finally:
        if pkg_dir.is_dir():
            shutil.rmtree(pkg_dir, ignore_errors=True)
        from core.config import EXPERIMENT_REGISTRY
        EXPERIMENT_REGISTRY.pop("ut_wb_flat_check", None)
        for k in [m for m in list(sys.modules) if m == "experiments.ut_wb_flat_check" or m.startswith("experiments.ut_wb_flat_check.")]:
            sys.modules.pop(k, None)


def test_scene_hooks_lifecycle_forces_objects_and_eval_isolation() -> None:
    """Verify SceneHooks setup/reset/step/substep, scene_objects visibility in rewards, and disable_in_eval."""
    from core.task_env import TaskEnv
    from robots.wheel_biped_ref.control import build_control_pipeline
    from robots.wheel_biped_ref.observations import build_obs_pipeline
    from robots.wheel_biped_ref.sensors import build_sensors
    from robots.wheel_biped_ref.spec import build_robot_spec

    spec = build_robot_spec()
    counts = {"before": 0, "after": 0, "reset": 0, "step": 0, "substep": 0}
    seen_box_in_reward = {"ok": False}

    def _before(scene, env):
        counts["before"] += 1
        env.scene_objects["wind_target"] = torch.zeros((env.num_envs, 3), device=env.device)

    def _after(scene, env):
        counts["after"] += 1
        return ["/World/StaticWall"]

    def _on_reset(env, env_ids):
        counts["reset"] += 1
        env.scene_objects["wind_target"][env_ids] = torch.tensor([1.5, 0.0, 0.0], device=env.device)

    def _on_step(env, state):
        counts["step"] += 1
        # Constant wind force along +X during step
        env.add_scene_external_force([20.0, 0.0, 0.0])

    def _on_substep(env):
        counts["substep"] += 1
        # Unidirectional tether/spring pull along +Y per substep
        env.add_scene_external_force([0.0, 10.0, 0.0])

    def _rew_uses_scene_obj(state):
        if "wind_target" in state.scene_objects and state.scene_objects["wind_target"].shape == (state.num_envs, 3):
            seen_box_in_reward["ok"] = True
        return torch.ones(state.num_envs, device=state.device)

    hooks = SceneHooks(
        setup_before_clone=_before,
        setup_after_clone=_after,
        on_reset=_on_reset,
        on_step=_on_step,
        on_substep=_on_substep,
        disable_in_eval=True,
    )

    class _DummyCfg:
        compile_control = False

    env = TaskEnv(
        robot_spec=spec,
        sensors=build_sensors(_DummyCfg(), spec),
        obs_pipeline=build_obs_pipeline(_DummyCfg(), spec),
        control_pipeline=build_control_pipeline(_DummyCfg(), spec),
        rewards={"scene_obj_rew": _rew_uses_scene_obj},
        reward_weights={"scene_obj_rew": 1.0},
        terminations={},
        scene_hooks=hooks,
        num_envs=4,
        device="cpu",
        sim_backend="mock",
    )
    try:
        assert counts["before"] == 1 and counts["after"] == 1
        env.reset()
        assert counts["reset"] >= 1
        assert torch.allclose(env.scene_objects["wind_target"][:, 0], torch.full((4,), 1.5))

        v0 = env._mock_root_lin_vel_w.clone()
        env.step(torch.zeros((4, env.action_dim)))
        assert counts["step"] == 1
        assert counts["substep"] == spec.decimation
        assert seen_box_in_reward["ok"] is True
        # Both +X (on_step) and +Y (on_substep) forces accelerated root velocity
        assert float((env._mock_root_lin_vel_w[:, 0] - v0[:, 0]).mean()) > 0.01
        assert float((env._mock_root_lin_vel_w[:, 1] - v0[:, 1]).mean()) > 0.005

        # Inside eval_mode(), disable_in_eval=True must suppress on_step/on_substep
        step_before_eval = counts["step"]
        sub_before_eval = counts["substep"]
        with env.eval_mode():
            env.step(torch.zeros((4, env.action_dim)))
        assert counts["step"] == step_before_eval
        assert counts["substep"] == sub_before_eval
    finally:
        env.close()
