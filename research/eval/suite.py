"""Standardized reward-agnostic physical evaluation suites for RL-Lab v3.

All heights, target velocities, and push magnitudes are derived dynamically from `RobotSpec`
(`effective_nominal_height`, `effective_min_eval_height`, `eval_vel_target`, `eval_push_vel`)
and every suite runs inside `env.eval_mode(...)` so training noise/bias/delay/DR never leak into eval.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .video import render_trajectory_mp4


def _eval_mode_ctx(env: Any) -> Any:
    if hasattr(env, "eval_mode") and callable(env.eval_mode):
        return env.eval_mode(
            disable_noise=True,
            disable_delay=True,
            disable_disturbance=True,
            disable_dr=True,
        )
    return contextlib.nullcontext()


def _resolve_robot_eval_params(robot_spec: Any, cfg: Any = None) -> dict[str, float]:
    spawn_z = 0.50
    if robot_spec is not None and hasattr(robot_spec, "spawn_pos"):
        sp = robot_spec.spawn_pos
        if isinstance(sp, (list, tuple)) and len(sp) >= 3:
            spawn_z = float(sp[2])

    nom_h = getattr(robot_spec, "effective_nominal_height", None) if robot_spec is not None else None
    if nom_h is None and robot_spec is not None:
        nom_h = getattr(robot_spec, "nominal_height", None)
    if nom_h is None and cfg is not None:
        nom_h = getattr(cfg, "nominal_height", None)
    nom_h_f = float(nom_h) if nom_h is not None else spawn_z

    min_h = getattr(robot_spec, "effective_min_eval_height", None) if robot_spec is not None else None
    if min_h is None and robot_spec is not None:
        min_h = getattr(robot_spec, "min_eval_height", None)
    min_h_f = float(min_h) if min_h is not None else (0.45 * nom_h_f)

    eval_vel = float(getattr(robot_spec, "eval_vel_target", 0.5)) if robot_spec is not None else 0.5
    eval_push = float(getattr(robot_spec, "eval_push_vel", 0.25)) if robot_spec is not None else 0.25
    return {
        "nominal_height": nom_h_f,
        "min_eval_height": min_h_f,
        "eval_vel_target": eval_vel,
        "eval_push_vel": eval_push,
    }


def _build_suite_spec(suite_name: str, params: dict[str, float]) -> dict[str, Any]:
    nom_h = params["nominal_height"]
    vx = params["eval_vel_target"]
    yaw_v = min(0.35, 0.5 * abs(vx))
    push_v = params["eval_push_vel"]

    specs: dict[str, dict[str, Any]] = {
        "balance": {"steps": 150, "cmd": [0.0, 0.0, 0.0, 0.0, 0.0, nom_h], "push_steps": []},
        "vel_track": {"steps": 150, "cmd": [vx, 0.0, 0.0, 0.0, yaw_v, nom_h], "push_steps": []},
        "push_bench": {
            "steps": 150,
            "cmd": [0.0, 0.0, 0.0, 0.0, 0.0, nom_h],
            "push_steps": [50, 100],
            "push_dv": push_v,
        },
        "terrain_traverse": {"steps": 150, "cmd": [vx, 0.0, 0.0, 0.0, 0.0, nom_h], "push_steps": []},
        "cartpole_hold": {"steps": 180, "cmd": [0.0], "push_steps": []},
        "arm_hold": {"steps": 150, "cmd": [0.7 * vx, 0.0, 0.0, 0.0, 0.0, nom_h], "push_steps": []},
    }
    return specs.get(suite_name, specs["balance"])


def _adapt_eval_command(
    raw_cmd: Sequence[float],
    cmd_dim: int,
    params: dict[str, float],
    cmd_names: Sequence[str] = (),
) -> list[float]:
    """Adapt canonical 6D/1D eval commands cleanly to arbitrary env command_dim (1D/2D/3D/4D/6D)."""
    d = int(cmd_dim)
    if d <= 0:
        return []
    src = [float(v) for v in raw_cmd]
    vx = src[0] if len(src) >= 1 else 0.0
    vy = src[1] if len(src) >= 2 else 0.0
    roll = src[2] if len(src) >= 6 else 0.0
    pitch = src[3] if len(src) >= 6 else 0.0
    yaw = src[4] if len(src) >= 6 else (src[2] if len(src) == 3 else 0.0)
    nom_h = float(params["nominal_height"])

    if cmd_names and len(cmd_names) == d:
        semantic = {
            "vx": vx,
            "lin_vel_x": vx,
            "vel_x": vx,
            "vy": vy,
            "lin_vel_y": vy,
            "vel_y": vy,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "yaw_rate": yaw,
            "ang_vel_z": yaw,
            "wz": yaw,
            "height": nom_h,
            "base_height": nom_h,
            "z": nom_h,
            "target_x": 0.0,
        }
        adapted: list[float] = []
        for idx, cname in enumerate(cmd_names):
            key = str(cname).strip().lower()
            if key in semantic:
                adapted.append(float(semantic[key]))
            else:
                adapted.append(float(src[idx]) if idx < len(src) else 0.0)
        return adapted

    if len(src) == d:
        return list(src)
    if d == 1:
        return [vx]
    if d == 2:
        return [vx, yaw]
    if d == 3:
        return [vx, vy, yaw]
    if d == 4:
        return [vx, vy, yaw, nom_h]
    if d < len(src):
        return list(src[:d])
    return list(src) + [0.0] * (d - len(src))


def _policy_step(policy: Any, obs_dict: dict[str, torch.Tensor], hidden: Any) -> tuple[torch.Tensor, Any]:
    actor_obs = obs_dict["policy"] if isinstance(obs_dict, dict) else obs_dict
    if hasattr(policy, "act_inference"):
        if getattr(policy, "is_recurrent", False):
            act, next_h = policy.act_inference(actor_obs, hidden=hidden)
            return act, next_h
        return policy.act_inference(actor_obs), None
    out = policy(obs_dict, hidden=hidden) if hidden is not None else policy(obs_dict)
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


def _run_single_suite(
    env: Any,
    policy: Any,
    suite_name: str,
    params: dict[str, float],
    steps: int | None = None,
    record_traj: bool = False,
) -> tuple[dict[str, float], dict[str, Any] | None]:
    spec = _build_suite_spec(suite_name, params)
    n_steps = int(steps or spec["steps"])
    nom_h = params["nominal_height"]
    min_h = params["min_eval_height"]

    cmd_sampler = getattr(env, "command_sampler", None)
    cmd_vals = list(spec["cmd"])
    prev_locked = getattr(cmd_sampler, "_locked_constant", None) if cmd_sampler is not None else None

    with _eval_mode_ctx(env):
        try:
            reset_out = env.reset()
            obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
            actor_obs = obs["policy"] if isinstance(obs, dict) else obs
            num_envs = actor_obs.shape[0]
            dev = actor_obs.device

            cmd_dim = int(getattr(env, "command_dim", 0) or 0)
            if cmd_dim <= 0:
                env_cmd = getattr(env, "_command", None)
                if isinstance(env_cmd, torch.Tensor) and env_cmd.ndim >= 2:
                    cmd_dim = int(env_cmd.shape[-1])
                elif cmd_sampler is not None:
                    cmd_dim = int(getattr(cmd_sampler, "dim", len(cmd_vals)) or 0)
                else:
                    cmd_dim = len(cmd_vals)
            cmd_names = tuple(getattr(env, "_command_names", ()) or getattr(cmd_sampler, "names", ()) or ())
            adapted_cmd = _adapt_eval_command(cmd_vals, cmd_dim, params, cmd_names=cmd_names)

            if adapted_cmd:
                if cmd_sampler is not None and hasattr(cmd_sampler, "set_constant"):
                    if len(adapted_cmd) == int(getattr(cmd_sampler, "dim", len(adapted_cmd))):
                        cmd_sampler.set_constant(adapted_cmd)
                if hasattr(env, "set_command"):
                    try:
                        env.set_command(adapted_cmd)
                    except Exception:
                        pass

            hidden = None
            if getattr(policy, "is_recurrent", False) and hasattr(policy, "init_actor_hidden"):
                hidden = policy.init_actor_hidden(num_envs, dev)

            alive_mask = torch.ones(num_envs, dtype=torch.bool, device=dev)
            surv_steps = torch.zeros(num_envs, device=dev)

            state0 = getattr(env, "state", None)
            init_xy = state0.root_pos_w[:, :2].clone() if state0 is not None else torch.zeros(num_envs, 2, device=dev)
            max_disp = torch.zeros(num_envs, device=dev)

            vel_err_sq_sum = 0.0
            tilt_sq_sum = 0.0
            height_err_sq_sum = 0.0
            torque_sq_sum = 0.0
            upper_err_sq_sum = 0.0
            upper_samples = 0
            metric_samples = 0

            traj_root_pos: list[np.ndarray] = []
            traj_root_quat: list[np.ndarray] = []
            traj_root_rpy: list[np.ndarray] = []
            traj_jpos: list[np.ndarray] = []
            traj_vx: list[float] = []
            traj_cmd_vx: list[float] = []
            traj_time: list[float] = []
            traj_surv: list[bool] = []
            ctrl_dt = float(getattr(env, "step_dt", getattr(state0, "dt", 0.02)))
            robot_spec = getattr(env, "robot_spec", None)
            robot_name = getattr(robot_spec, "name", "robot")
            is_fixed_base = bool(getattr(robot_spec, "fix_root_link", False))
            all_joint_names = (
                robot_spec.all_joint_names()
                if robot_spec is not None and hasattr(robot_spec, "all_joint_names")
                else []
            )
            all_joint_offsets = (
                [float(v) for v in robot_spec.offsets_tensor(torch.device("cpu")).tolist()]
                if robot_spec is not None and hasattr(robot_spec, "offsets_tensor")
                else [0.0] * len(all_joint_names)
            )

            push_steps = set(spec.get("push_steps", []))
            push_dv = float(spec.get("push_dv", params["eval_push_vel"]))
            used_ext_force_fallback = False

            with torch.no_grad():
                for t in range(n_steps):
                    if push_steps:
                        if hasattr(env, "apply_root_velocity_impulse"):
                            if t in push_steps:
                                all_ids = torch.arange(num_envs, dtype=torch.long, device=dev)
                                dv_3d = torch.tensor(
                                    [push_dv, 0.25 * push_dv, 0.0], dtype=torch.float32, device=dev
                                )
                                env.apply_root_velocity_impulse(all_ids, dv_3d)
                        elif hasattr(env, "apply_push_velocity"):
                            if t in push_steps:
                                try:
                                    env.apply_push_velocity(vx=push_dv, vy=0.25 * push_dv)
                                except Exception:
                                    pass
                        elif hasattr(env, "apply_push"):
                            if t in push_steps:
                                try:
                                    env.apply_push(vx=push_dv, vy=0.25 * push_dv)
                                except Exception:
                                    pass
                        elif hasattr(env, "set_external_force"):
                            used_ext_force_fallback = True
                            in_push = any(0 <= (t - ps) < 5 for ps in push_steps)
                            if in_push:
                                env.set_external_force([40.0 * push_dv, 20.0 * push_dv, 0.0])
                            else:
                                env.set_external_force(None)

                    action, hidden = _policy_step(policy, obs, hidden)
                    step_out = env.step(action)
                    if len(step_out) == 5:
                        obs, _, terminated, truncated, _ = step_out
                        term = terminated.to(device=dev, dtype=torch.bool)
                        done = term | truncated.to(device=dev, dtype=torch.bool)
                    else:
                        obs, _, done_raw, extras = step_out
                        done = done_raw.to(device=dev, dtype=torch.bool)
                        to = extras.get("time_outs", torch.zeros_like(done)).to(device=dev, dtype=torch.bool)
                        term = done & (~to)

                    if getattr(policy, "is_recurrent", False) and hidden is not None and hasattr(policy, "reset_hidden"):
                        hidden = policy.reset_hidden(hidden, done)

                    st = getattr(env, "state", None)
                    if st is not None:
                        surv_steps += alive_mask.float()
                        alive_f = alive_mask.float()
                        denom = max(float(alive_f.sum().item()), 1.0)

                        if suite_name == "cartpole_hold":
                            try:
                                avail_groups = (
                                    list(robot_spec.group_names())
                                    if robot_spec is not None and hasattr(robot_spec, "group_names")
                                    else []
                                )
                                pole_grp = next((g for g in ("pole", "poles", "passive") if g in avail_groups), None)
                                cart_grp = next((g for g in ("cart", "slider") if g in avail_groups), None)
                                if pole_grp is not None:
                                    pq = st.joint_pos(pole_grp)
                                    tilt_per_env = pq.pow(2).mean(dim=-1) if pq.dim() > 1 else pq.pow(2)
                                    tilt_sq_sum += float((tilt_per_env * alive_f).sum().item() / denom)
                                else:
                                    jq = st.joint_pos()
                                    if jq.shape[-1] > 1:
                                        tilt_per_env = jq[:, 1:].pow(2).mean(dim=-1)
                                        tilt_sq_sum += float((tilt_per_env * alive_f).sum().item() / denom)
                                if cart_grp is not None:
                                    cx = st.joint_pos(cart_grp)
                                    cx_per_env = cx.pow(2).mean(dim=-1) if cx.dim() > 1 else cx.pow(2)
                                    vel_err_sq_sum += float((cx_per_env * alive_f).sum().item() / denom)
                            except Exception:
                                pass
                        else:
                            cmd_vx_t = (
                                st.command[:, 0]
                                if isinstance(st.command, torch.Tensor) and st.command.dim() == 2 and st.command.shape[-1] > 0
                                else torch.zeros(num_envs, device=dev)
                            )
                            v_err = (st.lin_vel_b[:, 0] - cmd_vx_t).pow(2)
                            tilt_sq = st.roll.pow(2) + st.pitch.pow(2)
                            th = getattr(st, "terrain_height", None)
                            rel_h = (
                                st.root_pos_w[:, 2] - th.reshape(-1)
                                if th is not None
                                else st.root_pos_w[:, 2]
                            )
                            h_err = (rel_h - nom_h).pow(2)
                            vel_err_sq_sum += float((v_err * alive_f).sum().item() / denom)
                            tilt_sq_sum += float((tilt_sq * alive_f).sum().item() / denom)
                            height_err_sq_sum += float((h_err * alive_f).sum().item() / denom)
                            disp = torch.linalg.norm(st.root_pos_w[:, :2] - init_xy, dim=-1)
                            max_disp = torch.maximum(max_disp, disp * alive_f)

                            # Dynamic robot-scaled fall guard (skip for fixed-base arms/robots!)
                            if not is_fixed_base:
                                term = term | (rel_h < min_h)

                        if suite_name == "arm_hold":
                            try:
                                uq = st.joint_pos("upper")
                                if robot_spec is not None and hasattr(robot_spec, "get_group"):
                                    udef = torch.tensor(
                                        robot_spec.get_group("upper").default_pos_tuple(),
                                        dtype=uq.dtype,
                                        device=uq.device,
                                    ).unsqueeze(0)
                                else:
                                    udef = torch.zeros_like(uq)
                                u_err = (uq - udef).pow(2).mean(dim=-1)
                                upper_err_sq_sum += float((u_err * alive_f).sum().item() / denom)
                                upper_samples += 1
                            except Exception:
                                pass

                        tau_sq = st.motor_torque.pow(2).mean(dim=-1)
                        torque_sq_sum += float((tau_sq * alive_f).sum().item() / denom)
                        metric_samples += 1

                        if record_traj:
                            traj_root_pos.append(st.root_pos_w[0].detach().cpu().numpy())
                            traj_root_quat.append(st.root_quat_w[0].detach().cpu().numpy())
                            traj_root_rpy.append(
                                np.array(
                                    [float(st.roll[0].item()), float(st.pitch[0].item()), float(st.yaw[0].item())],
                                    dtype=np.float32,
                                )
                            )
                            traj_jpos.append(st.joint_pos()[0].detach().cpu().numpy())
                            traj_vx.append(float(st.lin_vel_b[0, 0].item()))
                            cmd0 = (
                                float(st.command[0, 0].item())
                                if isinstance(st.command, torch.Tensor) and st.command.numel() > 0
                                else 0.0
                            )
                            traj_cmd_vx.append(cmd0)
                            traj_time.append(float(t * ctrl_dt))
                            traj_surv.append(bool(alive_mask[0].item()))

                    alive_mask = alive_mask & (~term)

            if used_ext_force_fallback and hasattr(env, "set_external_force"):
                env.set_external_force(None)
        finally:
            if cmd_sampler is not None and hasattr(cmd_sampler, "set_constant"):
                cmd_sampler.set_constant(prev_locked)

    ms = max(metric_samples, 1)
    survival_rate = float((surv_steps / max(n_steps, 1)).mean().item())
    vel_rmse = float(math.sqrt(vel_err_sq_sum / ms))
    tilt_rms = float(math.sqrt(tilt_sq_sum / ms))
    height_err_rmse = float(math.sqrt(height_err_sq_sum / ms))
    torque_rms = float(math.sqrt(torque_sq_sum / ms))
    max_disp_m = float(max_disp.mean().item())

    score = 100.0 * survival_rate * math.exp(-1.2 * tilt_rms) * math.exp(-0.5 * vel_rmse) * math.exp(-0.01 * torque_rms)
    if upper_samples > 0:
        upper_rms = float(math.sqrt(upper_err_sq_sum / upper_samples))
        score *= math.exp(-0.8 * upper_rms)
    else:
        upper_rms = 0.0
    score = float(max(0.0, min(100.0, score)))

    if suite_name == "cartpole_hold":
        metrics: dict[str, float] = {
            "survival_rate": round(survival_rate, 4),
            "cart_pos_rmse_m": round(vel_rmse, 4),
            "pole_tilt_rms_rad": round(tilt_rms, 4),
            "torque_rms": round(torque_rms, 4),
            "score": round(score, 2),
        }
    else:
        metrics = {
            "survival_rate": round(survival_rate, 4),
            "vel_rmse": round(vel_rmse, 4),
            "tilt_rms_rad": round(tilt_rms, 4),
            "height_err_rmse_m": round(height_err_rmse, 4),
            "max_disp_m": round(max_disp_m, 4),
            "torque_rms": round(torque_rms, 4),
            "score": round(score, 2),
        }
        if upper_samples > 0:
            metrics["upper_err_rms"] = round(upper_rms, 4)

    traj = None
    if record_traj and traj_time:
        traj = {
            "robot": robot_name,
            "suite": suite_name,
            "fix_root_link": is_fixed_base,
            "joint_names": all_joint_names,
            "joint_offsets": all_joint_offsets,
            "root_pos": np.asarray(traj_root_pos, dtype=np.float32),
            "root_quat": np.asarray(traj_root_quat, dtype=np.float32),
            "root_rpy": np.asarray(traj_root_rpy, dtype=np.float32),
            "joint_pos": np.asarray(traj_jpos, dtype=np.float32),
            "vx": np.asarray(traj_vx, dtype=np.float32),
            "cmd_vx": np.asarray(traj_cmd_vx, dtype=np.float32),
            "time_s": np.asarray(traj_time, dtype=np.float32),
            "survived": np.asarray(traj_surv, dtype=bool),
        }
    return metrics, traj


def evaluate_policy(
    env: Any,
    policy: Any,
    suites: Sequence[str] | None = None,
    steps_per_suite: int = 120,
    out_dir: str | Path | None = None,
    record_video: bool = False,
    video_name: str = "eval.mp4",
    cfg: Any = None,
) -> dict[str, Any]:
    """Run standardized reward-agnostic physical evaluation suites and optionally render eval.mp4."""
    t0 = time.perf_counter()
    if hasattr(policy, "eval"):
        policy.eval()

    robot_spec = getattr(env, "robot_spec", None)
    robot_name = getattr(robot_spec, "name", "robot")
    mjcf_path = getattr(robot_spec, "mjcf_path", None)
    if (not mjcf_path or not Path(str(mjcf_path)).exists()) and robot_spec is not None and getattr(robot_spec, "usd_path", None):
        usd_dir = Path(str(robot_spec.usd_path)).parent
        for pat in ("*.xml", "*.urdf"):
            cands = sorted(usd_dir.glob(pat))
            if cands:
                mjcf_path = str(cands[0])
                break

    params = _resolve_robot_eval_params(robot_spec, cfg=cfg)

    if not suites:
        if "cartpole" in robot_name or bool(getattr(robot_spec, "fix_root_link", False)):
            suites = ["cartpole_hold"]
        elif "arm_walker" in robot_name:
            suites = ["balance", "arm_hold"]
        else:
            suites = ["balance", "vel_track", "push_bench"]

    suite_results: dict[str, dict[str, float]] = {}
    recorded_traj: dict[str, Any] | None = None
    for idx, sname in enumerate(suites):
        want_traj = bool(record_video and idx == 0)
        metrics, traj = _run_single_suite(
            env,
            policy,
            sname,
            params=params,
            steps=steps_per_suite,
            record_traj=want_traj,
        )
        suite_results[sname] = metrics
        if traj is not None:
            recorded_traj = traj

    ordered_keys = [
        "survival_rate",
        "cart_pos_rmse_m",
        "pole_tilt_rms_rad",
        "vel_rmse",
        "tilt_rms_rad",
        "height_err_rmse_m",
        "max_disp_m",
        "torque_rms",
        "upper_err_rms",
        "score",
    ]
    agg: dict[str, float] = {}
    for k in ordered_keys:
        vals = [m[k] for m in suite_results.values() if k in m]
        if vals:
            agg[k] = round(float(sum(vals) / len(vals)), 4 if k != "score" else 2)

    video_info = None
    if record_video and recorded_traj is not None and out_dir is not None:
        vid_path = Path(out_dir) / "videos" / video_name
        ctrl_dt = float(getattr(env, "step_dt", 0.02))
        fps = max(15, min(30, int(round(1.0 / max(ctrl_dt, 1e-3)))))
        video_info = render_trajectory_mp4(
            recorded_traj,
            out_path=vid_path,
            mjcf_path=mjcf_path,
            fps=fps,
            robot_spec=robot_spec,
        )

    report: dict[str, Any] = {
        "robot": robot_name,
        "eval_params": params,
        "suites": suite_results,
        "metrics": agg,
        **agg,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "video": video_info,
    }

    if out_dir is not None:
        out_p = Path(out_dir) / "eval.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(out_p)
    return report
