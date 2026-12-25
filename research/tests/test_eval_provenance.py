"""Regression tests verifying `cli.py eval` preserves existing training run provenance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

RESEARCH_DIR = Path(__file__).resolve().parent.parent
if str(RESEARCH_DIR) not in sys.path or sys.path[0] != str(RESEARCH_DIR):
    sys.path.insert(0, str(RESEARCH_DIR))

from active_robot import ACTIVE_ROBOT
from core.config import discover_experiments


def _pick_active_entry():
    entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
    for eid, entry in sorted(entries.items()):
        cfg = entry.make_cfg()
        if str(entry.robot or cfg.robot) == str(ACTIVE_ROBOT):
            return eid, entry
    raise AssertionError(f"No experiment found for active robot {ACTIVE_ROBOT!r}")


def _make_dummy_ckpt(ckpt_path: Path, exp_id: str, entry) -> None:
    cfg = entry.make_cfg({"num_envs": 2})
    env = entry.build_env(cfg, sim_backend="mock", device="cpu")
    try:
        env.reset()
        algo = entry.build_algo(cfg, env)
        schema = env.get_interface_schema()
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "exp_id": exp_id,
                "interface_schema": schema,
                "policy_cfg": algo.policy.get_config() if hasattr(algo.policy, "get_config") else None,
                "policy_state_dict": algo.policy.state_dict(),
                "algo_state_dict": algo.state_dict(),
            },
            str(ckpt_path),
        )
    finally:
        env.close()


def test_cli_eval_preserves_existing_training_run_provenance(tmp_path: Path) -> None:
    exp_id, entry = _pick_active_entry()
    run_dir = tmp_path / "train_run_001"
    run_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = run_dir / "checkpoints" / "model_final.pt"
    _make_dummy_ckpt(ckpt_path, exp_id, entry)

    # Sentinel provenance & status files from an original 512-env training run
    sentinel_files = {
        "config_resolved.yaml": f"id: {exp_id}\nnum_envs: 512\ntotal_iters: 120\ntags:\n- sweep_sentinel\n",
        "config_resolved.json": json.dumps(
            {"id": exp_id, "num_envs": 512, "total_iters": 120, "tags": ["sweep_sentinel"]},
            indent=2,
        ),
        "git_commit.txt": json.dumps(
            {"commit": "deadbeef1234567890", "branch": "main", "dirty": False, "source": "git"},
            indent=2,
        ),
        "git_diff.patch": "diff --git a/experiments/foo.py b/experiments/foo.py\n+# original training diff\n",
        "status.json": json.dumps(
            {"run_id": "train_run_001", "mode": "train", "phase": "completed", "iter": 120, "total_iters": 120},
            indent=2,
        ),
        "history.jsonl": json.dumps({"iter": 119, "ep_return_mean": 88.5}) + "\n",
    }
    before_bytes: dict[str, bytes] = {}
    for name, content in sentinel_files.items():
        p = run_dir / name
        p.write_text(content, encoding="utf-8")
        before_bytes[name] = p.read_bytes()

    cmd = [
        sys.executable,
        str(RESEARCH_DIR / "cli.py"),
        "eval",
        str(ckpt_path),
        "--exp",
        exp_id,
        "--run-dir",
        str(run_dir),
        "--steps",
        "6",
        "--sim-backend",
        "mock",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"cli.py eval failed:\nOUT:{res.stdout}\nERR:{res.stderr}"

    # 1. Every single original training provenance & status file must remain byte-identical!
    for name, expected in before_bytes.items():
        actual = (run_dir / name).read_bytes()
        assert actual == expected, f"cli.py eval clobbered {name}!"

    # 2. eval.json must be written cleanly with valid physical metrics
    eval_json_path = run_dir / "eval.json"
    assert eval_json_path.is_file()
    ev = json.loads(eval_json_path.read_text(encoding="utf-8"))
    assert "score" in ev and "survival_rate" in ev

    # 3. eval_config.json must capture eval-specific settings instead of overwriting config_resolved.*
    eval_cfg_path = run_dir / "eval_config.json"
    assert eval_cfg_path.is_file()
    ecfg = json.loads(eval_cfg_path.read_text(encoding="utf-8"))
    assert ecfg["exp_id"] == exp_id
    assert ecfg["steps_per_suite"] == 6
    assert int(ecfg["num_envs"]) <= 32


def test_cli_eval_writes_provenance_in_brand_new_eval_dir(tmp_path: Path) -> None:
    exp_id, entry = _pick_active_entry()
    ckpt_path = tmp_path / "src_ckpt" / "model_final.pt"
    _make_dummy_ckpt(ckpt_path, exp_id, entry)

    fresh_dir = tmp_path / "dedicated_eval_run"
    cmd = [
        sys.executable,
        str(RESEARCH_DIR / "cli.py"),
        "eval",
        str(ckpt_path),
        "--exp",
        exp_id,
        "--run-dir",
        str(fresh_dir),
        "--steps",
        "6",
        "--sim-backend",
        "mock",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"cli.py eval (fresh dir) failed:\nOUT:{res.stdout}\nERR:{res.stderr}"

    # Brand-new dedicated eval directory SHOULD write provenance + status normally
    assert (fresh_dir / "eval.json").is_file()
    assert (fresh_dir / "config_resolved.yaml").is_file()
    assert (fresh_dir / "config_resolved.json").is_file()
    assert (fresh_dir / "git_commit.txt").is_file()
    assert (fresh_dir / "status.json").is_file()
    status = json.loads((fresh_dir / "status.json").read_text(encoding="utf-8"))
    assert status["mode"] == "eval"
    assert status["phase"] == "completed"
    assert not (fresh_dir / "eval_config.json").exists()
