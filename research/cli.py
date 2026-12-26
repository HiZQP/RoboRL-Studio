"""Canonical CLI entrypoint for RL-Lab v3 research workflows.

Usage:
  PYTHONPATH=/workspace/v3/research /isaac_env/bin/python /workspace/v3/research/cli.py <cmd> ...

Commands:
  robot-info [--json]
  list-experiments [--json]
  course list [--json]
  course create --spec-json <json_file> [--json]
  course delete <course_id> [--json]
  onboard status [--json]
  onboard inspect <path> [--json]
  onboard generate --spec-json <json_file> [--json]
  onboard activate <robot_id> [--json]
  preview-transfer --exp <id> --from-ckpt <path> [--overrides-json <json>]
  smoke <exp> [--run-dir ...] [--set k=v ...] [--from <ckpt>] [--transfer auto|strict|none]
  run <exp> [--run-dir ...] [--set k=v ...] [--from <ckpt>] [--transfer auto|strict|none] [--tag ...] [--gui] [--eval-after] [--record-video]
  eval <ckpt> [--exp <id>] [--run-dir ...] [--record-video] [--sim2sim]
  sim2sim <ckpt> [--out <dir>] [--bundle-dir <dir>] [--duration 4.0] [--cmd-vx 0.0] [--record-video] [--force]
  export <ckpt> [--format onnx|torchscript|bundle] [--out <dir>] [--verify] [--force]
  robot inspect <usd_path>
  diff <run_a_dir> <run_b_dir> [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

RESEARCH_DIR = Path(__file__).resolve().parent
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))


def _default_run_dir(exp_id: str, mode: str) -> Path:
    env_dir = os.environ.get("RL_RUN_DIR")
    if env_dir:
        return Path(env_dir)
    data_dir = Path(os.environ.get("RL_DATA_DIR", "/workspace/v3/data"))
    ts = time.strftime("%Y%m%d_%H%M%S")
    return data_dir / "runs" / f"{exp_id}_{mode}_{ts}"


def _cmd_robot_info(args: argparse.Namespace) -> int:
    from active_robot import get_active_robot_info

    info = get_active_robot_info()
    if args.json:
        print(json.dumps(info, ensure_ascii=False))
    else:
        print(f"Active Robot : {info['title']} ({info['name']})")
        print(f"DOF          : {info['dof']} ({', '.join(info['joint_names'])})")
        print(f"Control Rate : {info['control_hz']} Hz (sim_dt={info['sim_dt']}, decimation={info['decimation']})")
        print(f"USD Asset    : {info['usd_path']}")
        print(f"MJCF Asset   : {info['mjcf_path']}")
    return 0


def _cmd_course_list(args: argparse.Namespace) -> int:
    from course_manager import list_courses

    try:
        res = list_courses()
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def _cmd_course_create(args: argparse.Namespace) -> int:
    from course_manager import create_course

    try:
        payload = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
        res = create_course(payload)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def _cmd_course_delete(args: argparse.Namespace) -> int:
    from course_manager import delete_course

    try:
        res = delete_course(args.course_id)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def _cmd_onboard_status(args: argparse.Namespace) -> int:
    from onboarding import onboarding_status

    res = onboarding_status()
    print(json.dumps(res, ensure_ascii=False))
    return 0


def _cmd_onboard_inspect(args: argparse.Namespace) -> int:
    from onboarding import inspect_asset

    res = inspect_asset(args.path)
    print(json.dumps(res, ensure_ascii=False))
    return 0


def _cmd_onboard_generate(args: argparse.Namespace) -> int:
    from onboarding import generate_robot_scaffold

    spec_path = Path(args.spec_json)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    res = generate_robot_scaffold(payload)
    print(json.dumps(res, ensure_ascii=False))
    return 0


def _cmd_onboard_activate(args: argparse.Namespace) -> int:
    from onboarding import activate_robot

    res = activate_robot(args.robot_id)
    print(json.dumps(res, ensure_ascii=False))
    return 0


def _cmd_list_experiments(args: argparse.Namespace) -> int:
    import importlib
    import active_robot as active_mod
    from core.config import discover_experiments

    importlib.reload(active_mod)
    active_id = active_mod.ACTIVE_ROBOT
    robot_info = active_mod.get_active_robot_info()
    entries = discover_experiments(RESEARCH_DIR / "experiments", reload=True)
    exps: list[dict[str, Any]] = []
    for _, entry in sorted(entries.items()):
        summary = entry.to_summary()
        if summary.get("robot") != active_id:
            continue
        exps.append(summary)

    payload = {"robot": robot_info, "experiments": exps}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"Active Robot: {robot_info['title']} ({robot_info['name']}, {robot_info['dof']} DOF)")
        print(f"{'EXPERIMENT':36s} {'TITLE'}")
        print("-" * 80)
        for e in exps:
            print(f"{e['id']:36s} {e['title']}")
    return 0


def _load_src_schema_from_ckpt(ckpt_path: Path) -> dict[str, Any]:
    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("interface_schema"):
        return dict(ckpt["interface_schema"])
    # Check sibling run_dir/interface_schema.json
    for parent in (ckpt_path.parent, ckpt_path.parent.parent):
        cand = parent / "interface_schema.json"
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    return {}


def _cmd_preview_transfer(args: argparse.Namespace) -> int:
    from core.config import discover_experiments
    from core.obs_pipeline import preview_transfer

    entries = discover_experiments(RESEARCH_DIR / "experiments")
    if args.exp not in entries:
        raise KeyError(f"Unknown experiment '{args.exp}'. Available: {sorted(entries.keys())}")
    entry = entries[args.exp]

    overrides: dict[str, Any] | None = None
    if args.overrides_json:
        overrides = json.loads(args.overrides_json)
    cfg = entry.make_cfg(overrides)
    cfg.num_envs = 2
    cfg.compile_control = False

    if entry.build_env is None:
        raise RuntimeError(f"Experiment '{args.exp}' does not define build_env()")
    # Fast CPU mock backend avoids launching Isaac Sim for sub-second Web preview
    env = entry.build_env(cfg, sim_backend="mock", device="cpu")
    try:
        dst_schema = env.get_interface_schema()
    finally:
        env.close()

    src_schema = _load_src_schema_from_ckpt(Path(args.from_ckpt))
    report = preview_transfer(src_schema, dst_schema)
    report["exp_id"] = args.exp
    report["from_ckpt"] = str(args.from_ckpt)
    report["dst_robot"] = dst_schema.get("robot", cfg.robot)
    report["src_robot"] = src_schema.get("robot", "unknown")
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    from core.config import discover_experiments
    from core.session import LabSession
    from core.smoke import run_smoke

    entries = discover_experiments(RESEARCH_DIR / "experiments")
    if args.exp not in entries:
        raise KeyError(f"Unknown experiment '{args.exp}'. Available: {sorted(entries.keys())}")
    entry = entries[args.exp]

    set_list = list(args.set or [])
    cfg = entry.make_cfg(set_list)
    # Keep smoke fast (<30s) unless user explicitly overrode num_envs
    if not any(s.split("=", 1)[0].strip() == "num_envs" for s in set_list):
        cfg.num_envs = min(int(cfg.num_envs), 32)
    cfg.compile_control = False
    cfg.gui = False

    sim_backend = str(getattr(args, "sim_backend", None) or os.environ.get("RL_SIM_BACKEND", "isaac") or "isaac")
    is_mock = sim_backend == "mock"
    run_dir = Path(args.run_dir) if args.run_dir else _default_run_dir(args.exp, "smoke")
    with LabSession(
        cfg,
        run_dir=run_dir,
        mode="smoke",
        gui=False,
        launch_sim=not is_mock,
        close_sim_on_exit=not is_mock,
        device="cpu" if is_mock else None,
        repo_dir=RESEARCH_DIR,
    ) as s:
        if entry.build_env is None or entry.build_algo is None:
            raise RuntimeError(f"Experiment '{args.exp}' missing build_env or build_algo")
        env = entry.build_env(cfg, sim_backend=sim_backend, device=s.device)
        try:
            s.write_json("interface_schema.json", env.get_interface_schema())
            algo = entry.build_algo(cfg, env)
            if args.from_ckpt:
                s.load_checkpoint(
                    args.from_ckpt,
                    model=algo.policy,
                    algo=algo,
                    env=env,
                    transfer_mode=args.transfer,
                )
            report = run_smoke(
                env,
                algo,
                steps=int(args.steps),
                iters=int(args.iters),
                run_dir=s.run_dir,
                session=s,
                print_report=True,
            )
            return 0 if str(report.get("status", "ok")).lower() != "fail" else 2
        finally:
            env.close()


def _reconstruct_policy_from_ckpt(ckpt_path: Path, device: str) -> tuple[Any, dict[str, Any]]:
    import torch
    from algos.networks import build_policy_from_config

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    algo_sd = ckpt.get("algo_state_dict") or ckpt.get("algo") or {}
    policy_cfg = ckpt.get("policy_cfg") or ckpt.get("model_meta") or algo_sd.get("policy_cfg")
    sd = ckpt.get("policy_state_dict") or ckpt.get("model_state_dict") or algo_sd.get("policy_state_dict") or ckpt
    if policy_cfg is None:
        # Infer basic MLP dims from state_dict
        from core.export import _infer_meta_from_state_dict

        policy_cfg = _infer_meta_from_state_dict(sd)
        policy_cfg.setdefault("critic_dim", policy_cfg["actor_dim"])
    policy = build_policy_from_config(policy_cfg).to(device)
    policy.load_state_dict(sd, strict=False)
    policy.eval()
    return policy, ckpt


def _is_on_policy_algo(algo: Any) -> bool:
    """Return True if algo implements on-policy collect_rollout() (not just BaseAlgo's stub)."""
    from algos.base import BaseAlgo

    if not hasattr(algo, "collect_rollout"):
        return False
    cls_fn = getattr(type(algo), "collect_rollout", None)
    return cls_fn is not None and cls_fn is not BaseAlgo.collect_rollout


def _is_off_policy_algo(algo: Any) -> bool:
    """Return True if algo implements off-policy observe_transition() (not just BaseAlgo's stub)."""
    from algos.base import BaseAlgo

    if not hasattr(algo, "observe_transition"):
        return False
    cls_fn = getattr(type(algo), "observe_transition", None)
    return cls_fn is not None and cls_fn is not BaseAlgo.observe_transition


def _resolve_eval_policy(algo: Any) -> Any:
    pol = getattr(algo, "policy", None)
    if pol is not None:
        return pol
    if hasattr(algo, "get_inference_policy") and callable(algo.get_inference_policy):
        return algo.get_inference_policy()
    return algo


def _run_default_train_loop(
    s: Any,
    cfg: Any,
    env: Any,
    algo: Any,
    *,
    from_ckpt: str | None = None,
    transfer_mode: str = "auto",
    eval_after: bool = False,
    record_video: bool = False,
) -> dict[str, Any]:
    """Default training loop supporting BOTH on-policy (collect_rollout) and off-policy (observe_transition) algos."""
    import torch
    from eval.suite import evaluate_policy

    s.write_json("interface_schema.json", env.get_interface_schema())
    if from_ckpt:
        s.load_checkpoint(
            from_ckpt,
            model=getattr(algo, "policy", None),
            algo=algo,
            env=env,
            transfer_mode=transfer_mode,
        )

    on_policy = _is_on_policy_algo(algo)
    off_policy = (not on_policy) and _is_off_policy_algo(algo)
    if not on_policy and not off_policy:
        raise TypeError(
            f"Algorithm {type(algo).__name__} must implement either collect_rollout() or observe_transition()"
        )

    best_ret = -1e9
    off_obs: Any = None
    off_ep_ret: torch.Tensor | None = None
    off_ep_len: torch.Tensor | None = None
    off_total_steps = 0

    for it in s.iterations(cfg.total_iters):
        if on_policy:
            rollout = algo.collect_rollout(env, cfg.steps_per_env)
            stats = dict(algo.update(rollout) or {})
        else:
            if off_obs is None:
                reset_out = env.reset()
                off_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            step_rewards: list[float] = []
            ep_returns_done: list[float] = []
            ep_lens_done: list[float] = []
            for _ in range(int(cfg.steps_per_env)):
                act_out = algo.act(off_obs, deterministic=False)
                action = act_out[0] if isinstance(act_out, tuple) else act_out
                step_out = env.step(action)
                if len(step_out) == 5:
                    next_obs, reward, terminated, truncated, extras = step_out
                    done = terminated.to(dtype=torch.bool) | truncated.to(dtype=torch.bool)
                    info = dict(extras) if isinstance(extras, dict) else {}
                    info.setdefault("time_outs", truncated)
                else:
                    next_obs, reward, done_raw, extras = step_out
                    done = done_raw.to(dtype=torch.bool)
                    info = dict(extras) if isinstance(extras, dict) else {}
                algo.observe_transition(off_obs, action, reward, next_obs, done, info=info)
                r_t = reward.detach().float().reshape(-1)
                off_total_steps += int(r_t.numel())
                step_rewards.append(float(r_t.mean().item()))
                if off_ep_ret is None or off_ep_ret.shape != r_t.shape:
                    off_ep_ret = torch.zeros_like(r_t)
                    off_ep_len = torch.zeros_like(r_t)
                assert off_ep_len is not None
                off_ep_ret += r_t
                off_ep_len += 1.0
                done_b = done.detach().bool().reshape(-1)
                if bool(done_b.any().item()):
                    ep_returns_done.extend(off_ep_ret[done_b].cpu().tolist())
                    ep_lens_done.extend(off_ep_len[done_b].cpu().tolist())
                    off_ep_ret[done_b] = 0.0
                    off_ep_len[done_b] = 0.0
                off_obs = next_obs

            stats = dict(algo.update(None) or {})
            if step_rewards:
                stats.setdefault("rollout/mean_reward", float(sum(step_rewards) / len(step_rewards)))
            if ep_returns_done:
                stats.setdefault("rollout/ep_return", float(sum(ep_returns_done) / len(ep_returns_done)))
            if ep_lens_done:
                stats.setdefault("rollout/ep_len", float(sum(ep_lens_done) / len(ep_lens_done)))
            stats.setdefault("rollout/total_steps", float(off_total_steps))

        # Mirror canonical metric names for LabSession & Web charts
        if "rollout/mean_reward" in stats:
            stats.setdefault("mean_reward", stats["rollout/mean_reward"])
        if "rollout/ep_return" in stats:
            stats.setdefault("ep_return_mean", stats["rollout/ep_return"])

        ep_ret = float(stats.get("ep_return_mean", stats.get("mean_reward", 0.0)))
        if ep_ret >= best_ret:
            best_ret = ep_ret
            s.save_checkpoint(algo, name="model_best.pt", env=env, is_best=True)

        if cfg.eval_interval > 0 and (it + 1) % cfg.eval_interval == 0:
            ev = evaluate_policy(
                env,
                _resolve_eval_policy(algo),
                suites=cfg.eval_suites,
                steps_per_suite=60,
                out_dir=s.run_dir,
            )
            stats["eval_score"] = float(ev["score"])
            stats["eval/survival_rate"] = float(ev["survival_rate"])
            # Periodic eval resets & steps the shared env; clear cached rollout state so the
            # next training step never pairs a pre-eval obs/hidden with post-eval env state.
            if hasattr(algo, "reset_rollout_state"):
                algo.reset_rollout_state()
            off_obs = None
            off_ep_ret = None
            off_ep_len = None
            if (not on_policy) or getattr(algo, "_last_obs", None) is not None:
                reset_out = env.reset()
                if not on_policy:
                    off_obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out

        s.log(it, stats)

        if cfg.save_interval > 0 and (it + 1) % cfg.save_interval == 0:
            s.save_checkpoint(algo, name=f"iter_{it + 1}.pt", env=env)

    ckpt_name = "model_stopped.pt" if getattr(s, "should_stop", False) else "model_final.pt"
    final_ckpt = s.save_checkpoint(algo, name=ckpt_name, env=env)

    if eval_after or record_video:
        evaluate_policy(
            env,
            _resolve_eval_policy(algo),
            suites=cfg.eval_suites,
            steps_per_suite=100,
            out_dir=s.run_dir,
            record_video=bool(record_video),
        )
    return {"final_ckpt": str(final_ckpt), "best_return": best_ret, "mode": "on_policy" if on_policy else "off_policy"}


def _cmd_run(args: argparse.Namespace) -> int:
    from core.config import discover_experiments
    from core.session import LabSession
    from eval.suite import evaluate_policy

    entries = discover_experiments(RESEARCH_DIR / "experiments")
    if args.exp not in entries:
        raise KeyError(f"Unknown experiment '{args.exp}'. Available: {sorted(entries.keys())}")
    entry = entries[args.exp]

    cfg = entry.make_cfg(list(args.set or []))
    if args.gui:
        cfg.gui = True
    if args.tag:
        if args.tag not in cfg.tags:
            cfg.tags.append(str(args.tag))

    sim_backend = str(getattr(args, "sim_backend", "isaac") or "isaac")
    is_mock = sim_backend == "mock"
    run_dir = Path(args.run_dir) if args.run_dir else _default_run_dir(args.exp, "train")
    with LabSession(
        cfg,
        run_dir=run_dir,
        mode="train",
        gui=bool(cfg.gui),
        launch_sim=not is_mock,
        close_sim_on_exit=not is_mock,
        device="cpu" if is_mock else None,
        repo_dir=RESEARCH_DIR,
    ) as s:
        if entry.train_fn is not None:
            result = entry.train_fn(
                s,
                cfg,
                from_ckpt=args.from_ckpt,
                transfer_mode=args.transfer,
            )
            if args.eval_after or args.record_video:
                final_ckpt = Path(result.get("final_ckpt", s.ckpt_dir / "model_final.pt"))
                if not final_ckpt.exists():
                    for cand in ("model_best.pt", "model_final.pt", "model_stopped.pt"):
                        if (s.ckpt_dir / cand).exists():
                            final_ckpt = s.ckpt_dir / cand
                            break
                if final_ckpt.exists() and entry.build_env is not None:
                    eval_cfg = entry.make_cfg(list(args.set or []))
                    eval_cfg.num_envs = min(int(eval_cfg.num_envs), 32)
                    eval_cfg.compile_control = False
                    env = entry.build_env(eval_cfg, sim_backend=sim_backend, device=s.device)
                    try:
                        pol, _ = _reconstruct_policy_from_ckpt(final_ckpt, s.device)
                        evaluate_policy(
                            env,
                            pol,
                            suites=cfg.eval_suites,
                            steps_per_suite=100,
                            out_dir=s.run_dir,
                            record_video=bool(args.record_video),
                        )
                    finally:
                        env.close()
            return 0

        if entry.build_env is None or entry.build_algo is None:
            raise RuntimeError(f"Experiment '{args.exp}' must define either train() or build_env()+build_algo()")

        env = entry.build_env(cfg, sim_backend=sim_backend, device=s.device)
        try:
            algo = entry.build_algo(cfg, env)
            _run_default_train_loop(
                s,
                cfg,
                env,
                algo,
                from_ckpt=args.from_ckpt,
                transfer_mode=args.transfer,
                eval_after=bool(args.eval_after),
                record_video=bool(args.record_video),
            )
        finally:
            env.close()
    return 0


def _infer_exp_id_from_ckpt(ckpt_path: Path, ckpt: dict[str, Any]) -> str | None:
    cfg = ckpt.get("config") or {}
    if isinstance(cfg, dict) and cfg.get("id"):
        return str(cfg["id"])
    for parent in (ckpt_path.parent, ckpt_path.parent.parent):
        cfile = parent / "config_resolved.json"
        if cfile.exists():
            try:
                data = json.loads(cfile.read_text(encoding="utf-8"))
                if data.get("id"):
                    return str(data["id"])
            except Exception:
                pass
    return None


def _has_existing_run_provenance(run_dir: Path) -> bool:
    """Return True if run_dir already holds provenance/history from an existing run."""
    return (
        (run_dir / "config_resolved.json").exists()
        or (run_dir / "config_resolved.yaml").exists()
        or (run_dir / "history.jsonl").exists()
    )


def _cmd_eval(args: argparse.Namespace) -> int:
    from core.config import discover_experiments, to_dict
    from core.export import export_policy
    from core.session import LabSession
    from eval.sim2sim import run_sim2sim
    from eval.suite import evaluate_policy

    ckpt_path = Path(args.ckpt).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    entries = discover_experiments(RESEARCH_DIR / "experiments")
    import torch

    ckpt_meta = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    exp_id = args.exp or _infer_exp_id_from_ckpt(ckpt_path, ckpt_meta)
    if not exp_id or exp_id not in entries:
        raise KeyError(f"Could not determine valid experiment id (got '{exp_id}'). Pass --exp <id>.")
    entry = entries[exp_id]

    cfg = entry.make_cfg()
    cfg.num_envs = min(int(cfg.num_envs), 32)
    cfg.compile_control = False
    cfg.gui = False

    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif os.environ.get("RL_RUN_DIR"):
        run_dir = Path(os.environ["RL_RUN_DIR"])
    elif ckpt_path.parent.name == "checkpoints":
        run_dir = ckpt_path.parent.parent
    else:
        run_dir = _default_run_dir(exp_id, "eval")
    run_dir.mkdir(parents=True, exist_ok=True)

    sim_backend = str(getattr(args, "sim_backend", "isaac") or "isaac")
    is_mock = sim_backend == "mock"
    preserve_existing = _has_existing_run_provenance(run_dir)
    suites = [x.strip() for x in args.suites.split(",") if x.strip()] if args.suites else cfg.eval_suites

    if preserve_existing:
        _write_json_atomic(
            run_dir / "eval_config.json",
            {
                "exp_id": exp_id,
                "ckpt_path": str(ckpt_path),
                "num_envs": int(cfg.num_envs),
                "suites": list(suites),
                "steps_per_suite": int(args.steps),
                "record_video": bool(args.record_video),
                "sim2sim": bool(args.sim2sim),
                "sim_backend": sim_backend,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "cfg": to_dict(cfg),
            },
        )

    with LabSession(
        cfg,
        run_dir=run_dir,
        mode="eval",
        gui=False,
        launch_sim=not is_mock,
        close_sim_on_exit=not is_mock,
        device="cpu" if is_mock else None,
        repo_dir=RESEARCH_DIR,
        write_provenance=not preserve_existing,
        write_status=not preserve_existing,
    ) as s:
        if entry.build_env is None:
            raise RuntimeError(f"Experiment '{exp_id}' missing build_env()")
        env = entry.build_env(cfg, sim_backend=sim_backend, device=s.device)
        try:
            pol, _ = _reconstruct_policy_from_ckpt(ckpt_path, s.device)
            eval_report = evaluate_policy(
                env,
                pol,
                suites=suites,
                steps_per_suite=int(args.steps),
                out_dir=run_dir,
                record_video=bool(args.record_video),
            )
        finally:
            env.close()

        if args.sim2sim:
            bundle_dir = run_dir / "sim2sim_bundle"
            export_policy(ckpt_path, bundle_dir, fmt="bundle", verify=True)
            s2s = run_sim2sim(
                bundle_dir,
                duration_s=3.0,
                record_video_path=(run_dir / "videos" / "sim2sim.mp4") if args.record_video else None,
                out_report_path=run_dir / "sim2sim_report.json",
            )
            eval_report["sim2sim"] = s2s

        print(json.dumps(eval_report, ensure_ascii=False), flush=True)
    return 0


def _ckpt_fingerprint(ckpt_path: Path) -> dict[str, Any]:
    st = ckpt_path.stat()
    h = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return {
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": h.hexdigest(),
        "ckpt_mtime_ns": int(st.st_mtime_ns),
        "ckpt_size": int(st.st_size),
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _bundle_is_fresh(bundle_dir: Path, ckpt_path: Path, fp: dict[str, Any], *, fmt: str = "bundle") -> bool:
    from core.export import EXPORT_SDK_VERSION

    onnx_file = bundle_dir / "policy.onnx"
    ts_file = bundle_dir / "policy.ts"
    schema_file = bundle_dir / "interface_schema.json"
    if fmt == "torchscript":
        if not (ts_file.exists() and schema_file.exists()):
            return False
    else:
        if not (onnx_file.exists() and schema_file.exists()):
            return False
    if fmt == "bundle":
        if not (
            (bundle_dir / "bundle.zip").exists()
            and (bundle_dir / "python" / "policy_runner.py").exists()
            and (bundle_dir / "cpp" / "include" / "policy_meta.hpp").exists()
        ):
            return False

    meta_file = bundle_dir / "bundle_meta.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if fmt == "bundle" and int(meta.get("sdk_version", 1)) < EXPORT_SDK_VERSION:
                return False
            if meta.get("ckpt_sha256") and meta.get("ckpt_sha256") != fp["ckpt_sha256"]:
                return False
            if meta.get("ckpt_sha256") == fp["ckpt_sha256"]:
                return True
        except Exception:
            return False

    if fmt == "bundle":
        return False

    # Fallback when exported without bundle_meta.json: compare mtime against checkpoint
    artifact = ts_file if fmt == "torchscript" else onnx_file
    return artifact.stat().st_mtime_ns >= ckpt_path.stat().st_mtime_ns


def _cmd_sim2sim(args: argparse.Namespace) -> int:
    from eval.sim2sim import run_sim2sim

    ckpt_path = Path(args.ckpt).resolve()
    if not ckpt_path.exists():
        payload = {"ok": False, "error": f"Checkpoint not found: {ckpt_path}"}
        print(json.dumps(payload, ensure_ascii=False))
        return 1

    out_dir = Path(args.out).resolve() if args.out else ckpt_path.parent / f"sim2sim_{ckpt_path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = Path(args.bundle_dir).resolve() if args.bundle_dir else (out_dir / "bundle")
    report_path = out_dir / "sim2sim_report.json"
    video_path = (out_dir / "sim2sim.mp4") if args.record_video else None

    try:
        fp = _ckpt_fingerprint(ckpt_path)
        reused_bundle = (not bool(args.force)) and _bundle_is_fresh(bundle_dir, ckpt_path, fp, fmt="bundle")
        if not reused_bundle:
            from core.export import export_policy

            exp_rep = export_policy(ckpt_path, bundle_dir, fmt="bundle", verify=True)
            _write_json_atomic(
                bundle_dir / "bundle_meta.json",
                {**fp, "format": "bundle", "sdk_version": int(exp_rep.get("sdk_version", 2))},
            )

        rep = run_sim2sim(
            bundle_dir,
            duration_s=float(args.duration),
            cmd_vx=float(args.cmd_vx),
            record_video_path=video_path,
            out_report_path=report_path,
        )
        rep["reused_bundle"] = bool(reused_bundle)
        _write_json_atomic(report_path, rep)
        summary = {
            "ok": bool(rep.get("ok", False)),
            "robot": rep.get("robot", "unknown"),
            "engine": rep.get("engine", "mujoco"),
            "reused_bundle": bool(reused_bundle),
            "parity_max_abs_err": float(rep.get("parity_max_abs_err", rep.get("parity", {}).get("max_abs_err", 0.0))),
            "survival_rate": float(rep.get("survival_rate", 0.0)),
            "mean_tilt_rad": float(rep.get("mean_tilt_rad", 0.0)),
            "tilt_rms_rad": float(rep.get("tilt_rms_rad", 0.0)),
            "torque_rms": float(rep.get("torque_rms", 0.0)),
            "score": float(rep.get("score", 0.0)),
            "steps": int(rep.get("steps", rep.get("steps_completed", 0))),
            "target_steps": int(rep.get("target_steps", 0)),
            "duration_s": float(rep.get("duration_s", rep.get("sim_duration_s", 0.0))),
            "video_path": str(video_path) if (video_path is not None and video_path.exists()) else None,
            "report_path": str(report_path),
            "bundle_dir": str(bundle_dir),
            "video": rep.get("video"),
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if summary["ok"] else 1
    except Exception as exc:
        payload = {
            "ok": False,
            "robot": "unknown",
            "reused_bundle": False,
            "report_path": str(report_path),
            "error": str(exc),
        }
        print(json.dumps(payload, ensure_ascii=False))
        return 1


def _cmd_export(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.ckpt).resolve()
    out_dir = Path(args.out).resolve() if args.out else ckpt_path.parent / f"export_{ckpt_path.stem}"
    fp = _ckpt_fingerprint(ckpt_path)
    report_file = out_dir / "export_report.json"

    if (
        not bool(args.force)
        and report_file.exists()
        and _bundle_is_fresh(out_dir, ckpt_path, fp, fmt=str(args.format))
    ):
        try:
            cached = json.loads(report_file.read_text(encoding="utf-8"))
            cached["reused_export"] = True
            print(json.dumps(cached, ensure_ascii=False))
            return 0
        except Exception:
            pass

    from core.export import export_policy

    report = export_policy(
        ckpt_path,
        out_dir,
        fmt=args.format,
        verify=bool(args.verify),
    )
    _write_json_atomic(
        out_dir / "bundle_meta.json",
        {**fp, "format": str(args.format), "sdk_version": int(report.get("sdk_version", 2))},
    )
    report["reused_export"] = False
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _cmd_robot_inspect(args: argparse.Namespace) -> int:
    from core.robot_spec import inspect_usd

    info = inspect_usd(args.usd_path)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_robot_config_read(args: argparse.Namespace) -> int:
    from robot_visual_config import read_robot_visual_config

    try:
        res = read_robot_visual_config(args.robot)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def _cmd_robot_config_write(args: argparse.Namespace) -> int:
    from robot_visual_config import write_robot_visual_config

    try:
        payload = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
        res = write_robot_visual_config(args.section, payload, args.robot)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def _cmd_diff(args: argparse.Namespace) -> int:
    from core.provenance import compute_run_diff

    diff = compute_run_diff(Path(args.run_a), Path(args.run_b), repo_dir=RESEARCH_DIR)
    if args.json:
        print(json.dumps(diff, ensure_ascii=False))
    else:
        print("=== Config Diff ===")
        print(diff.get("config_diff") or "(no config differences)")
        print("\n=== Git Summary ===")
        print(json.dumps(diff.get("git_summary", {}), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rl-v3", description="RL-Lab v3 Research CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_rinfo = sub.add_parser("robot-info", help="Show active robot metadata for this platform instance")
    p_rinfo.add_argument("--json", action="store_true")
    p_rinfo.set_defaults(func=_cmd_robot_info)

    p_list = sub.add_parser("list-experiments", help="List all registered experiments for the active robot")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=_cmd_list_experiments)

    p_course = sub.add_parser("course", help="Course development & management (list, create, delete)")
    c_sub = p_course.add_subparsers(dest="course_cmd", required=True)

    p_cl = c_sub.add_parser("list", help="List courses for the active robot")
    p_cl.add_argument("--json", action="store_true")
    p_cl.set_defaults(func=_cmd_course_list)

    p_cc = c_sub.add_parser("create", help="Generate a new course from a template")
    p_cc.add_argument("--spec-json", required=True)
    p_cc.add_argument("--json", action="store_true")
    p_cc.set_defaults(func=_cmd_course_create)

    p_cd = c_sub.add_parser("delete", help="Delete a course script (refuses last remaining course)")
    p_cd.add_argument("course_id")
    p_cd.add_argument("--json", action="store_true")
    p_cd.set_defaults(func=_cmd_course_delete)

    p_ob = sub.add_parser("onboard", help="First-time robot import & onboarding workflow")
    ob_sub = p_ob.add_subparsers(dest="onboard_cmd", required=True)

    p_ob_st = ob_sub.add_parser("status", help="Show onboarding initialization status & available robots")
    p_ob_st.add_argument("--json", action="store_true")
    p_ob_st.set_defaults(func=_cmd_onboard_status)

    p_ob_in = ob_sub.add_parser("inspect", help="Inspect a .urdf, .usd/.usda/.usdc, .zip, or .xml robot asset")
    p_ob_in.add_argument("path")
    p_ob_in.add_argument("--json", action="store_true")
    p_ob_in.set_defaults(func=_cmd_onboard_inspect)

    p_ob_gen = ob_sub.add_parser("generate", help="Generate robot spec + baseline experiment scaffold")
    p_ob_gen.add_argument("--spec-json", required=True)
    p_ob_gen.add_argument("--json", action="store_true")
    p_ob_gen.set_defaults(func=_cmd_onboard_generate)

    p_ob_act = ob_sub.add_parser("activate", help="Switch active robot bound to active_robot.py")
    p_ob_act.add_argument("robot_id")
    p_ob_act.add_argument("--json", action="store_true")
    p_ob_act.set_defaults(func=_cmd_onboard_activate)

    p_prev = sub.add_parser("preview-transfer", help="Preview semantic column-name transfer")
    p_prev.add_argument("--exp", required=True)
    p_prev.add_argument("--from-ckpt", required=True)
    p_prev.add_argument("--overrides-json", default=None)
    p_prev.set_defaults(func=_cmd_preview_transfer)

    _default_backend = os.environ.get("RL_SIM_BACKEND", "isaac")
    if _default_backend not in ("isaac", "mock"):
        _default_backend = "isaac"

    p_smoke = sub.add_parser("smoke", help="30-second smoke health check")
    p_smoke.add_argument("exp")
    p_smoke.add_argument("--run-dir", default=None)
    p_smoke.add_argument("--set", action="append", default=[])
    p_smoke.add_argument("--from", dest="from_ckpt", default=None)
    p_smoke.add_argument("--transfer", default="auto", choices=["auto", "strict", "none"])
    p_smoke.add_argument("--steps", type=int, default=24)
    p_smoke.add_argument("--iters", type=int, default=3)
    p_smoke.add_argument("--sim-backend", default=_default_backend, choices=["isaac", "mock"])
    p_smoke.set_defaults(func=_cmd_smoke)

    p_run = sub.add_parser("run", help="Run full RL training experiment")
    p_run.add_argument("exp")
    p_run.add_argument("--run-dir", default=None)
    p_run.add_argument("--set", action="append", default=[])
    p_run.add_argument("--from", dest="from_ckpt", default=None)
    p_run.add_argument("--transfer", default="auto", choices=["auto", "strict", "none"])
    p_run.add_argument("--tag", default=None)
    p_run.add_argument("--gui", action="store_true")
    p_run.add_argument("--eval-after", action="store_true")
    p_run.add_argument("--record-video", action="store_true")
    p_run.add_argument("--sim-backend", default=_default_backend, choices=["isaac", "mock"])
    p_run.set_defaults(func=_cmd_run)

    p_eval = sub.add_parser("eval", help="Evaluate checkpoint with physical suites, MP4 video, and Sim2Sim")
    p_eval.add_argument("ckpt")
    p_eval.add_argument("--exp", default=None)
    p_eval.add_argument("--run-dir", default=None)
    p_eval.add_argument("--record-video", action="store_true")
    p_eval.add_argument("--sim2sim", action="store_true")
    p_eval.add_argument("--suites", default=None)
    p_eval.add_argument("--steps", type=int, default=100)
    p_eval.add_argument("--sim-backend", default=_default_backend, choices=["isaac", "mock"])
    p_eval.set_defaults(func=_cmd_eval)

    p_s2s = sub.add_parser("sim2sim", help="Export ONNX bundle (or reuse existing) and run MuJoCo 3.3.7 Sim2Sim verification")
    p_s2s.add_argument("ckpt")
    p_s2s.add_argument("--out", default=None)
    p_s2s.add_argument("--bundle-dir", default=None, help="Reusable ONNX bundle directory (skips re-export when fresh)")
    p_s2s.add_argument("--duration", type=float, default=4.0)
    p_s2s.add_argument("--cmd-vx", type=float, default=0.0)
    p_s2s.add_argument("--record-video", action="store_true")
    p_s2s.add_argument("--force", action="store_true", help="Force fresh ONNX bundle export even if cached")
    p_s2s.set_defaults(func=_cmd_sim2sim)

    p_exp = sub.add_parser("export", help="Export checkpoint to ONNX / TorchScript / bundle")
    p_exp.add_argument("ckpt")
    p_exp.add_argument("--format", default="bundle", choices=["onnx", "torchscript", "bundle"])
    p_exp.add_argument("--out", default=None)
    p_exp.add_argument("--verify", action="store_true")
    p_exp.add_argument("--force", action="store_true", help="Force fresh export even if cached")
    p_exp.set_defaults(func=_cmd_export)

    p_rob = sub.add_parser("robot", help="Robot asset utilities")
    rob_sub = p_rob.add_subparsers(dest="robot_cmd", required=True)
    p_insp = rob_sub.add_parser("inspect", help="Inspect USD articulation & generate RobotSpec skeleton")
    p_insp.add_argument("usd_path")
    p_insp.set_defaults(func=_cmd_robot_inspect)

    p_rcfg = sub.add_parser("robot-config", help="Read / write structured visual configuration for active robot")
    rcfg_sub = p_rcfg.add_subparsers(dest="rcfg_cmd", required=True)
    p_rc_r = rcfg_sub.add_parser("read", help="Read structured config across all 5 robot fixed entry files")
    p_rc_r.add_argument("--robot", default=None)
    p_rc_r.add_argument("--json", action="store_true")
    p_rc_r.set_defaults(func=_cmd_robot_config_read)
    p_rc_w = rcfg_sub.add_parser("write", help="Write one robot fixed entry file from structured JSON")
    p_rc_w.add_argument("--section", required=True, choices=["spec", "sensors", "observations", "control", "dr"])
    p_rc_w.add_argument("--spec-json", required=True)
    p_rc_w.add_argument("--robot", default=None)
    p_rc_w.add_argument("--json", action="store_true")
    p_rc_w.set_defaults(func=_cmd_robot_config_write)

    p_diff = sub.add_parser("diff", help="Compute config and Git diff between two runs")
    p_diff.add_argument("run_a")
    p_diff.add_argument("run_b")
    p_diff.add_argument("--json", action="store_true")
    p_diff.set_defaults(func=_cmd_diff)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
