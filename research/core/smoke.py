"""Fast 30-second smoke health check for RL-Lab v3 tasks and algorithms.

Inspects:
- NaN / Inf counts across observations, actions, rewards, torques, and updates
- Per-term observation min / max / mean / std with automatic anomaly warnings (>50, std<1e-6)
- Action saturation % (|a| >= 0.99)
- Step-0 termination % (instant failures right after reset)
- Reward term mean & absolute share % breakdown
- Prints a formatted diagnostic table and writes `smoke_report.json`
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _select_action(
    algo_or_policy: Any,
    obs: dict[str, torch.Tensor],
    action_dim: int,
    num_envs: int,
    device: torch.device,
    hidden: Any,
) -> tuple[torch.Tensor, Any]:
    if algo_or_policy is None:
        return (torch.rand((num_envs, action_dim), device=device) * 2.0 - 1.0), hidden

    policy = getattr(algo_or_policy, "policy", algo_or_policy)
    if hasattr(policy, "act"):
        with torch.no_grad():
            out = policy.act(obs["policy"], deterministic=False, hidden=hidden, update_norm=False)
        if isinstance(out, tuple):
            return out[0], out[-1]
        return out, hidden
    if callable(policy):
        with torch.no_grad():
            res = policy(obs["policy"])
        if isinstance(res, tuple):
            return res[0], res[-1]
        return res, hidden
    return (torch.rand((num_envs, action_dim), device=device) * 2.0 - 1.0), hidden


def _format_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    bar = "=" * 78
    lines.append(bar)
    lines.append(
        f" RL-Lab v3 SMOKE HEALTH CHECK | robot={report['robot']} | status={report['status']} "
        f"| {report['elapsed_s']:.2f}s ({report['steps_per_sec']:.0f} env-steps/s)"
    )
    lines.append(bar)
    lines.append(
        f" NaN: {report['nan_count']}   Inf: {report['inf_count']}   "
        f"Action Sat(|a|>=0.99): {report['action_saturation_pct']:.2f}%   "
        f"Step-0 Term: {report['step0_termination_pct']:.2f}%   "
        f"Term/Step: {report['termination_pct']:.2f}%"
    )
    lines.append("-" * 78)
    lines.append(" Observation Terms (policy):")
    lines.append(f"  {'Term':<22} {'Dim':>4} {'Min':>9} {'Max':>9} {'Mean':>9} {'Std':>9}  Flags")
    for t in report["obs_terms"].get("policy", []):
        flags = ", ".join(t["warnings"]) if t["warnings"] else "ok"
        lines.append(
            f"  {t['name']:<22} {t['dim']:>4} {t['min']:>9.3f} {t['max']:>9.3f} "
            f"{t['mean']:>9.3f} {t['std']:>9.3f}  {flags}"
        )
    lines.append("-" * 78)
    lines.append(" Reward Terms Breakdown:")
    lines.append(f"  {'Term':<26} {'Mean':>11} {'Std':>10} {'AbsShare%':>10}")
    for r in report["reward_terms"]:
        lines.append(
            f"  {r['name']:<26} {r['mean']:>11.5f} {r['std']:>10.5f} {r['abs_share_pct']:>9.2f}%"
        )
    if report.get("algo_updates"):
        lines.append("-" * 78)
        last_u = report["algo_updates"][-1]
        summary = "  ".join(
            f"{k}={v:.4g}" for k, v in list(last_u.items())[:6] if isinstance(v, (int, float))
        )
        lines.append(f" Algo Update Check ({len(report['algo_updates'])} iters): {summary}")
    if report["warnings"]:
        lines.append("-" * 78)
        lines.append(" Warnings:")
        for w in report["warnings"]:
            lines.append(f"  - {w}")
    lines.append(bar)
    return "\n".join(lines)


def run_smoke(
    env: Any,
    algo_or_policy: Any = None,
    *,
    steps: int = 24,
    iters: int = 3,
    run_dir: str | Path | None = None,
    session: Any = None,
    print_report: bool = True,
) -> dict[str, Any]:
    """Run a fast eager health check on `env` (and optional `algo_or_policy`)."""
    t0 = time.perf_counter()
    device = env.device
    num_envs = int(env.num_envs)
    action_dim = int(env.action_dim)
    schema = env.get_interface_schema() if hasattr(env, "get_interface_schema") else {}
    robot_name = getattr(getattr(env, "robot_spec", None), "name", schema.get("robot", "unknown"))

    nan_count = 0
    inf_count = 0
    total_steps = int(steps) * int(iters)
    total_env_steps = total_steps * num_envs

    obs_samples: dict[str, list[torch.Tensor]] = {"policy": [], "critic": []}
    reward_term_samples: dict[str, list[torch.Tensor]] = {}
    reward_totals: list[torch.Tensor] = []

    sat_count = 0
    act_elem_count = 0
    per_col_sat = torch.zeros(action_dim, dtype=torch.float64)

    step0_term_count = 0
    step0_opportunity_count = 0
    term_count = 0
    trunc_count = 0
    termination_reason_sums: dict[str, float] = {}

    obs, _ = env.reset()
    policy = getattr(algo_or_policy, "policy", algo_or_policy)
    hidden = (
        policy.init_hidden(num_envs, device)
        if policy is not None and getattr(policy, "is_recurrent", False) and hasattr(policy, "init_hidden")
        else None
    )
    if isinstance(hidden, tuple):
        hidden = hidden[0]

    # Step 1: Collect raw step diagnostics across `iters * steps` steps
    prev_ep_steps = env.episode_length_buf.clone()
    for step_idx in range(total_steps):
        action, hidden = _select_action(algo_or_policy, obs, action_dim, num_envs, device, hidden)
        action = action.to(device=device, dtype=torch.float32)

        nan_count += int(torch.isnan(action).sum().item())
        inf_count += int(torch.isinf(action).sum().item())

        sat_mask = action.abs() >= 0.99
        sat_count += int(sat_mask.sum().item())
        act_elem_count += int(action.numel())
        per_col_sat += sat_mask.float().sum(dim=0).double().cpu()

        was_fresh = prev_ep_steps == 0
        obs, rew, terminated, truncated, extras = env.step(action)
        done = terminated | truncated
        if hidden is not None and hasattr(policy, "reset_hidden"):
            hidden = policy.reset_hidden(hidden, done)

        # Count NaN / Inf across outputs
        for g_name, g_tensor in obs.items():
            nan_count += int(torch.isnan(g_tensor).sum().item())
            inf_count += int(torch.isinf(g_tensor).sum().item())
            if g_name in obs_samples:
                obs_samples[g_name].append(g_tensor.detach().cpu())

        nan_count += int(torch.isnan(rew).sum().item())
        inf_count += int(torch.isinf(rew).sum().item())
        reward_totals.append(rew.detach().cpu())

        state = extras.get("state")
        if state is not None and hasattr(state, "motor_torque"):
            mt = state.motor_torque
            nan_count += int(torch.isnan(mt).sum().item())
            inf_count += int(torch.isinf(mt).sum().item())

        # Step-0 termination check (envs that were at step 0 before step() and immediately terminated)
        fresh_count = int(was_fresh.sum().item())
        if fresh_count > 0:
            step0_opportunity_count += fresh_count
            step0_term_count += int((was_fresh & terminated).sum().item())

        term_count += int(terminated.sum().item())
        trunc_count += int(truncated.sum().item())
        for rname, rfrac in (extras.get("termination_reasons") or {}).items():
            termination_reason_sums[rname] = termination_reason_sums.get(rname, 0.0) + float(rfrac)

        for tname, tval in (extras.get("reward_terms_raw") or {}).items():
            reward_term_samples.setdefault(tname, []).append(tval.detach().cpu())

        prev_ep_steps = env.episode_length_buf.clone()

    # Step 2: Optional algorithm rollout + update health check
    algo_updates: list[dict[str, Any]] = []
    if algo_or_policy is not None and hasattr(algo_or_policy, "collect_rollout") and hasattr(algo_or_policy, "update"):
        if hasattr(algo_or_policy, "reset_rollout_state"):
            algo_or_policy.reset_rollout_state()
        for _ in range(int(iters)):
            rollout = algo_or_policy.collect_rollout(env, steps=int(steps))
            u_stats = algo_or_policy.update(rollout)
            clean_u: dict[str, Any] = {}
            for k, v in (u_stats or {}).items():
                if isinstance(v, (int, float)):
                    fv = float(v)
                    if not torch.isfinite(torch.tensor(fv)):
                        nan_count += 1
                    clean_u[str(k)] = fv
            algo_updates.append(clean_u)

    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    warnings_list: list[str] = []

    # Per-term observation statistics & warnings
    obs_terms_report: dict[str, list[dict[str, Any]]] = {}
    obs_groups_schema = schema.get("obs_groups", {})
    for g_name in ("policy", "critic"):
        if not obs_samples[g_name]:
            continue
        cat = torch.cat(obs_samples[g_name], dim=0)  # [T*N, D]
        g_terms_meta = obs_groups_schema.get(g_name, {}).get("terms", [])
        if not g_terms_meta:
            g_terms_meta = [{"name": g_name, "start": 0, "stop": cat.shape[1], "dim": cat.shape[1]}]

        rows: list[dict[str, Any]] = []
        for tm in g_terms_meta:
            s, e = int(tm["start"]), int(tm["stop"])
            sub = cat[:, s:e]
            finite_mask = torch.isfinite(sub)
            term_warns: list[str] = []
            if not bool(finite_mask.all().item()):
                term_warns.append("non_finite")
                safe = torch.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                safe = sub
            tmin = float(safe.min().item()) if safe.numel() else 0.0
            tmax = float(safe.max().item()) if safe.numel() else 0.0
            tmean = float(safe.mean().item()) if safe.numel() else 0.0
            tstd = float(safe.std(unbiased=False).item()) if safe.numel() else 0.0
            if max(abs(tmin), abs(tmax)) > 50.0:
                term_warns.append("extreme_magnitude(>50)")
            if tstd < 1e-6:
                term_warns.append("near_constant(std<1e-6)")
            if g_name == "policy":
                for tw in term_warns:
                    warnings_list.append(f"obs.{g_name}.{tm['name']}: {tw}")
            rows.append(
                {
                    "name": tm["name"],
                    "start": s,
                    "stop": e,
                    "dim": int(e - s),
                    "min": round(tmin, 6),
                    "max": round(tmax, 6),
                    "mean": round(tmean, 6),
                    "std": round(tstd, 6),
                    "warnings": term_warns,
                }
            )
        obs_terms_report[g_name] = rows

    # Reward breakdown
    raw_means: list[tuple[str, float, float, float]] = []
    abs_sum = 0.0
    for rname, chunks in reward_term_samples.items():
        v = torch.cat(chunks, dim=0)
        v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        rmean = float(v.mean().item())
        rstd = float(v.std(unbiased=False).item())
        rabs = float(v.abs().mean().item())
        abs_sum += rabs
        raw_means.append((rname, rmean, rstd, rabs))

    reward_weights = env.get_reward_weights() if hasattr(env, "get_reward_weights") else {}
    reward_report: list[dict[str, Any]] = []
    for rname, rmean, rstd, rabs in sorted(raw_means, key=lambda x: -x[3]):
        share = (100.0 * rabs / abs_sum) if abs_sum > 1e-12 else 0.0
        entry: dict[str, Any] = {
            "name": rname,
            "mean": round(rmean, 6),
            "std": round(rstd, 6),
            "abs_mean": round(rabs, 6),
            "abs_share_pct": round(share, 2),
        }
        if rname in reward_weights:
            entry["weight"] = round(float(reward_weights[rname]), 6)
        reward_report.append(entry)

    all_rew = torch.cat(reward_totals, dim=0) if reward_totals else torch.zeros(1)
    action_sat_pct = (100.0 * sat_count / max(act_elem_count, 1))
    step0_term_pct = (100.0 * step0_term_count / max(step0_opportunity_count, 1))
    term_pct = (100.0 * term_count / max(total_env_steps, 1))
    trunc_pct = (100.0 * trunc_count / max(total_env_steps, 1))

    if action_sat_pct > 50.0:
        warnings_list.append(f"high_action_saturation ({action_sat_pct:.1f}%)")
    if step0_term_pct > 10.0:
        warnings_list.append(f"step0_termination_high ({step0_term_pct:.1f}%)")
    if nan_count > 0 or inf_count > 0:
        warnings_list.append(f"non_finite_detected (nan={nan_count}, inf={inf_count})")

    status = "PASS" if (nan_count == 0 and inf_count == 0 and step0_term_pct < 50.0) else "FAIL"

    act_cols = schema.get("action", {}).get("columns", [f"act_{i}" for i in range(action_dim)])
    per_col_sat_pct = {
        (act_cols[i] if i < len(act_cols) else f"act_{i}"): round(
            100.0 * float(per_col_sat[i].item()) / max(total_env_steps, 1), 2
        )
        for i in range(action_dim)
    }

    report: dict[str, Any] = {
        "status": status,
        "robot": robot_name,
        "num_envs": num_envs,
        "steps": int(steps),
        "iters": int(iters),
        "total_env_steps": total_env_steps,
        "elapsed_s": round(elapsed_s, 3),
        "steps_per_sec": round(total_env_steps / elapsed_s, 1),
        "nan_count": int(nan_count),
        "inf_count": int(inf_count),
        "action_saturation_pct": round(action_sat_pct, 3),
        "action_saturation_by_col": per_col_sat_pct,
        "step0_termination_pct": round(step0_term_pct, 3),
        "termination_pct": round(term_pct, 3),
        "truncation_pct": round(trunc_pct, 3),
        "termination_reasons_mean": {
            k: round(v / max(total_steps, 1), 5) for k, v in termination_reason_sums.items()
        },
        "reward_total_mean": round(float(torch.nan_to_num(all_rew).mean().item()), 6),
        "obs_terms": obs_terms_report,
        "reward_terms": reward_report,
        "algo_updates": algo_updates,
        "warnings": warnings_list,
    }

    target_dir = Path(run_dir) if run_dir is not None else (getattr(session, "run_dir", None))
    if target_dir is not None:
        _atomic_write_json(Path(target_dir) / "smoke_report.json", report)
        if schema:
            _atomic_write_json(Path(target_dir) / "interface_schema.json", schema)

    if print_report:
        print(_format_table(report), flush=True)

    return report
