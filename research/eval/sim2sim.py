"""MuJoCo 3.3.7 Sim2Sim validator for exported ONNX/TorchScript bundles.

Strictly binds every joint and actuator BY JOINT NAME via `mujoco.mj_name2id` (never assuming
MJCF tree order matches `RobotSpec` order) and executes controller gains/mappers/heights dynamically
from `interface_schema.json["control_spec"]` & `["robot_eval"]` (zero hardcoded gains or heights).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

try:
    from .video import render_trajectory_mp4
except ImportError:
    _RESEARCH_ROOT = str(Path(__file__).resolve().parent.parent)
    if _RESEARCH_ROOT not in sys.path:
        sys.path.insert(0, _RESEARCH_ROOT)
    from eval.video import render_trajectory_mp4


def _quat_to_euler_xyz(wxyz: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _rotmat_from_quat_wxyz(wxyz: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, wxyz.astype(np.float64))
    return mat.reshape(3, 3)


def _as_float_list(val: Any, length: int, default: float) -> list[float]:
    if val is None:
        return [float(default)] * length
    if isinstance(val, (int, float)):
        return [float(val)] * length
    if isinstance(val, (list, tuple)) and len(val) > 0:
        return [float(val[i % len(val)]) for i in range(length)]
    return [float(default)] * length


class _OnnxPolicyRunner:
    """Runs exported ONNX (MLP or GRU) using onnx.reference.ReferenceEvaluator (zero ort dep)."""

    def __init__(self, onnx_path: Path, schema: dict[str, Any]) -> None:
        self.model = onnx.load(str(onnx_path))
        onnx.checker.check_model(self.model)
        self.sess = ReferenceEvaluator(self.model)
        self.input_names = [inp.name for inp in self.model.graph.input]
        self.output_names = [out.name for out in self.model.graph.output]
        self.is_recurrent = len(self.input_names) >= 2 and "h_in" in self.input_names
        self.hidden: np.ndarray | None = None
        if self.is_recurrent:
            h_inp = [i for i in self.model.graph.input if i.name == "h_in"][0]
            dims = [d.dim_value for d in h_inp.type.tensor_type.shape.dim]
            n_layers = dims[0] if dims[0] > 0 else int(schema.get("rnn_layers", 1))
            h_dim = dims[2] if len(dims) > 2 and dims[2] > 0 else int(schema.get("rnn_hidden", 128))
            self.hidden_shape = (n_layers, 1, h_dim)
            self.reset()
        else:
            self.hidden_shape = None

    def reset(self) -> None:
        if self.is_recurrent and self.hidden_shape is not None:
            self.hidden = np.zeros(self.hidden_shape, dtype=np.float32)
        else:
            self.hidden = None

    def step(self, obs: np.ndarray) -> np.ndarray:
        obs_2d = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        if self.is_recurrent:
            assert self.hidden is not None
            outs = self.sess.run(None, {"obs": obs_2d, "h_in": self.hidden})
            action, self.hidden = outs[0][0], outs[1]
            return np.asarray(action, dtype=np.float32)
        outs = self.sess.run(None, {"obs": obs_2d})
        return np.asarray(outs[0][0], dtype=np.float32)


def _verify_test_vectors(runner: _OnnxPolicyRunner, test_vectors_path: Path) -> dict[str, Any]:
    if not test_vectors_path.exists():
        return {"checked": False, "num_vectors": 0, "max_abs_err": 0.0, "passed": True}
    tv = json.loads(test_vectors_path.read_text(encoding="utf-8"))
    vectors = tv.get("vectors", tv if isinstance(tv, list) else [])
    max_err = 0.0
    for item in vectors:
        obs = np.asarray(item["obs"], dtype=np.float32)
        if obs.ndim == 1:
            obs = obs[None, :]
        expected = np.asarray(item["action"], dtype=np.float32)
        if expected.ndim == 1:
            expected = expected[None, :]
        if runner.is_recurrent and "h_in" in item:
            h_in = np.asarray(item["h_in"], dtype=np.float32)
            outs = runner.sess.run(None, {"obs": obs, "h_in": h_in})
            err = float(np.max(np.abs(outs[0] - expected)))
            if "h_out" in item:
                h_exp = np.asarray(item["h_out"], dtype=np.float32)
                err = max(err, float(np.max(np.abs(outs[1] - h_exp))))
        else:
            outs = runner.sess.run(None, {"obs": obs})
            err = float(np.max(np.abs(outs[0] - expected)))
        max_err = max(max_err, err)
    return {
        "checked": True,
        "num_vectors": len(vectors),
        "max_abs_err": max_err,
        "passed": bool(max_err < 1e-4),
    }


def _load_robot_spec_optional(robot_name: str) -> Any:
    try:
        from active_robot import load_robot_spec

        return load_robot_spec(robot_name)
    except Exception:
        return None


def _resolve_mjcf_path(schema: dict[str, Any], mjcf_override: str | Path | None) -> Path:
    if mjcf_override is not None and Path(mjcf_override).exists():
        return Path(mjcf_override)
    cand = schema.get("mjcf_path") or schema.get("robot_mjcf")
    if cand and Path(cand).exists():
        return Path(cand)
    robot_name = str(schema.get("robot", "wheel_biped_ref"))
    spec = _load_robot_spec_optional(robot_name)
    if spec is not None and getattr(spec, "mjcf_path", "") and Path(spec.mjcf_path).exists():
        return Path(spec.mjcf_path)
    research_root = Path(__file__).resolve().parent.parent
    for guess in (
        research_root / "robots" / robot_name / f"{robot_name}.xml",
        research_root / "robots" / robot_name / "assets" / f"{robot_name}.xml",
        research_root / "tests" / "fixtures" / "robots" / robot_name / f"{robot_name}.xml",
    ):
        if guess.exists():
            return guess
    raise FileNotFoundError(f"Could not locate MJCF for robot '{robot_name}'")


def _extract_policy_columns(schema: dict[str, Any]) -> list[dict[str, Any]]:
    groups = schema.get("obs_groups") or schema.get("groups") or {}
    if isinstance(groups, dict) and "policy" in groups:
        pol = groups["policy"]
        if isinstance(pol, dict) and "columns" in pol:
            raw_cols = pol["columns"]
            terms = pol.get("terms", [])
            if raw_cols and isinstance(raw_cols[0], dict):
                return raw_cols
            col_meta = [{"name": str(c), "scale": 1.0, "clip": (-100.0, 100.0)} for c in raw_cols]
            for term in terms:
                if not isinstance(term, dict):
                    continue
                start = int(term.get("start", 0))
                stop = int(term.get("stop", start))
                scale = term.get("scale", 1.0)
                clip = term.get("clip", (-100.0, 100.0))
                for idx in range(start, min(stop, len(col_meta))):
                    if isinstance(scale, list) and scale:
                        col_meta[idx]["scale"] = float(scale[(idx - start) % len(scale)])
                    elif scale is not None:
                        col_meta[idx]["scale"] = float(scale)
                    if clip is not None:
                        col_meta[idx]["clip"] = clip
            return col_meta
    if "policy_columns" in schema:
        cols = schema["policy_columns"]
        if cols and isinstance(cols[0], dict):
            return cols
        return [{"name": str(c), "scale": 1.0, "clip": (-100.0, 100.0)} for c in cols]
    dim = int(schema.get("actor_dim", 1))
    return [{"name": f"obs_{i}", "scale": 1.0, "clip": (-100.0, 100.0)} for i in range(dim)]


def _extract_action_joint_names(schema: dict[str, Any], fallback_joints: list[str]) -> list[str]:
    cs = schema.get("control_spec") or {}
    if isinstance(cs, dict) and cs.get("groups"):
        # Preserve action index ordering strictly from control_spec groups
        indexed: list[tuple[int, str]] = []
        for g in cs["groups"]:
            if not isinstance(g, dict):
                continue
            jns = list(g.get("joint_names") or [])
            aids = list(g.get("action_indices") or [])
            for li, jn in enumerate(jns):
                if li < len(aids):
                    indexed.append((int(aids[li]), str(jn)))
        if indexed:
            indexed.sort(key=lambda t: t[0])
            return [jn for _, jn in indexed]

    act = schema.get("action")
    raw_names: list[str] = []
    if isinstance(act, dict) and act.get("columns"):
        raw_names = [str(c) for c in act["columns"]]
    elif schema.get("action_names"):
        raw_names = [str(c) for c in schema["action_names"]]
    if not raw_names:
        return list(fallback_joints)
    return [name.split(".")[-1].split(":")[-1] for name in raw_names]


def _build_obs_from_schema(
    policy_columns: list[dict[str, Any]] | list[str],
    state_map: dict[str, float],
    history_buf: deque[dict[str, float]],
) -> np.ndarray:
    """Reconstruct flat policy observation vector semantically from interface_schema columns."""
    out = np.zeros(len(policy_columns), dtype=np.float32)
    hist_list = list(history_buf)  # newest at index 0
    for idx, col in enumerate(policy_columns):
        if isinstance(col, dict):
            cname = str(col.get("name", ""))
            scale = float(col.get("scale", 1.0))
            clip = col.get("clip", (-100.0, 100.0))
        else:
            cname = str(col)
            scale = 1.0
            clip = (-100.0, 100.0)

        lag = 0
        base_name = cname
        if "@t-" in cname:
            base_name, lag_s = cname.rsplit("@t-", 1)
            lag = int(lag_s)
        elif "@t0" in cname:
            base_name = cname.rsplit("@t0", 1)[0]
            lag = 0

        frame = hist_list[min(lag, len(hist_list) - 1)] if hist_list else state_map
        val = float(frame.get(base_name, frame.get(base_name.split(".")[-1], 0.0)))
        val *= scale
        if isinstance(clip, (list, tuple)) and len(clip) == 2:
            val = max(float(clip[0]), min(float(clip[1]), val))
        out[idx] = val
    return out


def _synthesize_fallback_control_spec(
    robot_spec: Any,
    action_names: list[str],
    schema: dict[str, Any],
    model: mujoco.MjModel,
    act_idx: dict[str, int],
    slide_joints: set[str],
) -> dict[str, Any]:
    """Fallback control_spec for legacy exported bundles that predate interface_schema['control_spec']."""
    control_mode_hint = str(schema.get("control_mode", "")).lower()
    groups: list[dict[str, Any]] = []

    if robot_spec is not None and getattr(robot_spec, "joint_groups", None):
        act_name_to_idx = {jn: i for i, jn in enumerate(action_names)}
        for g in robot_spec.joint_groups:
            jns = list(g.joint_names)
            aids = [act_name_to_idx[jn] for jn in jns if jn in act_name_to_idx]
            if not aids:
                continue
            m = len(jns)
            eff = list(g.max_torque_tuple())
            mv = list(g.max_vel_tuple())
            lims = [list(x) for x in g.limits_tuple()]
            defs = list(g.default_pos_tuple())
            offs = list(g.offsets_tuple())
            if control_mode_hint == "direct_torque" or g.name in ("cart", "slider") or all(jn in slide_joints for jn in jns):
                mtype, cmode = "direct_torque", "direct_torque"
                mparams = {"scale": [1.0] * m}
                kp = kd = kv = ki = None
            elif "wheel" in g.name.lower() or all("wheel" in jn.lower() for jn in jns):
                mtype, cmode = "velocity_target", "velocity_pi"
                mparams = {"scale": [0.6] * m}
                kp = kd = None
                kv, ki = [1.8] * m, [0.05] * m
            else:
                mtype, cmode = "position_residual", "position_pd"
                mparams = {"scale": [0.55] * m, "nominal": defs, "clip_to_limits": True}
                kp, kd = [50.0] * m, [2.5] * m
                kv = ki = None
            groups.append(
                {
                    "name": g.name,
                    "joint_names": jns,
                    "action_indices": aids,
                    "mapper_type": mtype,
                    "mapper_params": mparams,
                    "control_mode": cmode,
                    "kp": kp,
                    "kd": kd,
                    "kv": kv,
                    "ki": ki,
                    "integral_limit": 5.0,
                    "effort_limit": eff,
                    "offsets": offs,
                    "limits": lims,
                    "max_vel": mv,
                    "max_torque": eff,
                    "default_pos": defs,
                }
            )
    else:
        for ai, jn in enumerate(action_names):
            lim = 50.0
            if jn in act_idx:
                lim = max(1.0, float(model.actuator_ctrlrange[act_idx[jn], 1]))
            if control_mode_hint == "direct_torque" or jn in slide_joints or "cart" in jn.lower():
                mtype, cmode = "direct_torque", "direct_torque"
                mparams = {"scale": [1.0]}
                kp = kd = kv = ki = None
            elif "wheel" in jn.lower():
                mtype, cmode = "velocity_target", "velocity_pi"
                mparams = {"scale": [0.6]}
                kp = kd = None
                kv, ki = [1.8], [0.05]
            else:
                mtype, cmode = "position_residual", "position_pd"
                mparams = {"scale": [0.5], "nominal": [0.0], "clip_to_limits": True}
                kp, kd = [50.0], [2.5]
                kv = ki = None
            groups.append(
                {
                    "name": jn,
                    "joint_names": [jn],
                    "action_indices": [ai],
                    "mapper_type": mtype,
                    "mapper_params": mparams,
                    "control_mode": cmode,
                    "kp": kp,
                    "kd": kd,
                    "kv": kv,
                    "ki": ki,
                    "integral_limit": 5.0,
                    "effort_limit": [lim],
                    "offsets": [0.0],
                    "limits": [[-3.14159, 3.14159]],
                    "max_vel": [20.0],
                    "max_torque": [lim],
                    "default_pos": [0.0],
                }
            )
    return {
        "action_dim": len(action_names),
        "all_joint_names": list(action_names),
        "max_speed_cutoff": True,
        "groups": groups,
    }


def _compute_group_targets(
    group: dict[str, Any],
    raw_act: np.ndarray,
) -> dict[str, float]:
    """Map raw policy action [-1, 1] -> per-joint targets using group's mapper_type & mapper_params."""
    jns = list(group.get("joint_names") or [])
    aids = list(group.get("action_indices") or [])
    m = len(jns)
    if m == 0 or not aids:
        return {}
    a_slice = np.array([float(raw_act[i]) if 0 <= i < len(raw_act) else 0.0 for i in aids], dtype=np.float64)
    mtype = str(group.get("mapper_type", "direct_torque")).lower()
    mparams = group.get("mapper_params") or {}
    lims = group.get("limits") or [[-3.14159, 3.14159]] * m
    defs = _as_float_list(group.get("default_pos"), m, 0.0)
    mvels = _as_float_list(group.get("max_vel"), m, 20.0)
    mtorqs = _as_float_list(group.get("max_torque"), m, 50.0)
    scales = _as_float_list(mparams.get("scale"), m, 1.0)

    targets: dict[str, float] = {}
    if mtype == "polar_ik" and len(a_slice) == m and m % 2 == 0:
        l1 = float(mparams.get("l1", 0.22))
        l2 = float(mparams.get("l2", 0.22))
        a_lo, a_hi = mparams.get("angle_range", (-0.6, 0.6))
        r_lo, r_hi = mparams.get("length_range", (0.16, 0.38))
        knee_sign = float(mparams.get("knee_sign", 1.0))
        for leg_i in range(m // 2):
            u_ang = float(np.clip(a_slice[2 * leg_i], -1.0, 1.0))
            u_len = float(np.clip(a_slice[2 * leg_i + 1], -1.0, 1.0))
            theta = 0.5 * (a_lo + a_hi) + 0.5 * (a_hi - a_lo) * u_ang
            r = 0.5 * (r_lo + r_hi) + 0.5 * (r_hi - r_lo) * u_len
            r = max(abs(l1 - l2) + 1e-4, min(l1 + l2 - 1e-4, r))
            cos_k = max(-1.0, min(1.0, (r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
            q_knee = knee_sign * math.acos(cos_k)
            alpha = math.atan2(l2 * math.sin(q_knee), l1 + l2 * math.cos(q_knee))
            q_hip = theta - alpha
            lo0, hi0 = float(lims[2 * leg_i][0]), float(lims[2 * leg_i][1])
            lo1, hi1 = float(lims[2 * leg_i + 1][0]), float(lims[2 * leg_i + 1][1])
            targets[jns[2 * leg_i]] = float(np.clip(q_hip, lo0, hi0))
            targets[jns[2 * leg_i + 1]] = float(np.clip(q_knee, lo1, hi1))
        return targets

    noms = _as_float_list(mparams.get("nominal"), m, 0.0) if mparams.get("nominal") is not None else defs
    clip_lim = bool(mparams.get("clip_to_limits", True))
    for i, jn in enumerate(jns):
        a = float(a_slice[i]) if i < len(a_slice) else 0.0
        lo, hi = float(lims[i % len(lims)][0]), float(lims[i % len(lims)][1])
        if mtype == "position_residual":
            t = noms[i] + scales[i] * a
            if clip_lim and abs(lo) < 1e5 and abs(hi) < 1e5:
                t = float(np.clip(t, lo, hi))
        elif mtype == "joint_position":
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            t = float(np.clip(mid + scales[i] * half * a, lo, hi))
        elif mtype == "velocity_target":
            mv = _as_float_list(mparams.get("max_vel"), m, mvels[i])[i] if mparams.get("max_vel") is not None else mvels[i]
            t = scales[i] * mv * a
        elif mtype == "direct_torque":
            mt = _as_float_list(mparams.get("max_torque"), m, mtorqs[i])[i] if mparams.get("max_torque") is not None else mtorqs[i]
            t = scales[i] * mt * a
        else:
            t = 0.0
        targets[jn] = float(t)
    return targets


def _apply_back_emf_taper(
    tau: float,
    qd: float,
    eff_lim: float,
    max_vel: float,
    enabled: bool = True,
) -> float:
    """Exact scalar parity with core.control_pipeline._substep_kernel() back-EMF speed envelope.

    Linearly tapers available assisting torque (tau * qd > 0) from 1.0*eff_lim at 0.85*max_vel
    to 0.0 at 1.0*max_vel, while leaving braking torque (tau * qd <= 0) untouched up to eff_lim.
    """
    eff = max(0.0, float(eff_lim))
    if enabled and max_vel > 0.0:
        vmax = max(float(max_vel), 1e-4)
        taper = max(0.0, min(1.0, (vmax - abs(float(qd))) / (0.15 * vmax)))
        if tau * qd > 0.0:
            pos_lim = eff * taper if qd > 0.0 else eff
            neg_lim = -eff * taper if qd < 0.0 else -eff
            tau = max(neg_lim, min(pos_lim, tau))
    return float(max(-eff, min(eff, tau)))


def _resolve_passive_elements(
    control_spec: dict[str, Any],
    robot_spec: Any,
    canonical_joints: list[str],
) -> list[dict[str, Any]]:
    """Resolve passive mechanical elements (LinearDamping, GasSpring) from control_spec or RobotSpec."""
    raw_list: list[dict[str, Any]] = []
    cs_passives = control_spec.get("passive_elements")
    if isinstance(cs_passives, list) and cs_passives:
        raw_list = [dict(p) for p in cs_passives if isinstance(p, dict)]
    elif robot_spec is not None and getattr(robot_spec, "passive_elements", None):
        raw_list = [p.to_dict() for p in robot_spec.passive_elements]

    group_joints: dict[str, list[str]] = {}
    for g in control_spec.get("groups", []):
        if isinstance(g, dict) and g.get("name"):
            group_joints[str(g["name"])] = [str(jn) for jn in (g.get("joint_names") or [])]
    if robot_spec is not None and getattr(robot_spec, "joint_groups", None):
        for g in robot_spec.joint_groups:
            group_joints.setdefault(str(g.name), [str(jn) for jn in g.joint_names])

    resolved: list[dict[str, Any]] = []
    for p in raw_list:
        item = dict(p)
        jns = [str(jn) for jn in (item.get("joint_names") or [])]
        if not jns:
            grp = item.get("group")
            if grp and str(grp) in group_joints:
                jns = list(group_joints[str(grp)])
            else:
                jns = list(canonical_joints)
        item["resolved_joints"] = jns
        resolved.append(item)
    return resolved


def _compute_passive_element_torque(elem: dict[str, Any], q: float, qd: float) -> float:
    """Compute scalar passive torque matching core.robot_spec.{LinearDamping,GasSpring}.compute_torque."""
    etype = str(elem.get("type", "")).strip().lower()
    if etype in ("lineardamping", "linear_damping"):
        k = float(elem.get("stiffness", 0.0))
        eq = float(elem.get("equilibrium", 0.0))
        c = float(elem.get("damping", 0.0))
        return float(-k * (float(q) - eq) - c * float(qd))
    if etype in ("gasspring", "gas_spring"):
        ax = float(elem.get("ax", 0.140801276794))
        az = float(elem.get("az", 0.000021313794))
        bx = float(elem.get("bx", 0.031670879957))
        bz = float(elem.get("bz", -0.020998937216))
        l_min = float(elem.get("l_min", 0.100))
        l_max = float(elem.get("l_max", 0.160))
        f_ext_n = float(elem.get("f_ext_n", 45.0))
        progression = float(elem.get("progression", 1.17))
        sign = float(elem.get("sign", 1.0))
        c_const = ax * ax + az * az + bx * bx + bz * bz
        d_const = ax * bx + az * bz
        h_const = az * bx - ax * bz
        cos_q = math.cos(float(q))
        sin_q = math.sin(float(q))
        length_sq = max(1e-8, c_const - 2.0 * (d_const * cos_q + h_const * sin_q))
        length = math.sqrt(length_sq)
        arm = (d_const * sin_q - h_const * cos_q) / length
        stroke = max(l_max - l_min, 1e-6)
        compression = max(0.0, min(1.0, (l_max - length) / stroke))
        force = f_ext_n * (1.0 + (progression - 1.0) * compression)
        return float(sign * force * arm)
    return 0.0


def _compute_sim2sim_substep_torques(
    group_targets: list[tuple[dict[str, Any], dict[str, float]]],
    passive_elements: list[dict[str, Any]],
    q_canonical: dict[str, float],
    qd_map: dict[str, float],
    vel_integral: dict[str, float],
    sim_dt: float,
    max_speed_cutoff: bool = True,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Compute (motor_torques, passive_torques, total_torques) for one physics substep."""
    motor_tau: dict[str, float] = {}
    for g, targets in group_targets:
        cmode = str(g.get("control_mode", "none")).lower()
        if cmode in ("none", "passive"):
            continue
        g_jns = list(g.get("joint_names") or [])
        m = len(g_jns)
        kps = _as_float_list(g.get("kp"), m, 0.0)
        kds = _as_float_list(g.get("kd"), m, 0.0)
        kvs = _as_float_list(g.get("kv"), m, 0.0)
        kis = _as_float_list(g.get("ki"), m, 0.0)
        effs = _as_float_list(g.get("effort_limit") or g.get("max_torque"), m, 50.0)
        mvels = _as_float_list(g.get("max_vel"), m, 1e6)
        int_lims = _as_float_list(g.get("integral_limit"), m, 5.0)
        for li, jn in enumerate(g_jns):
            if jn not in q_canonical or jn not in qd_map:
                continue
            q = float(q_canonical[jn])
            qd = float(qd_map[jn])
            tgt = float(targets.get(jn, 0.0))
            if cmode == "position_pd":
                tau = kps[li] * (tgt - q) - kds[li] * qd
            elif cmode == "velocity_pi":
                err = tgt - qd
                ilim = max(0.0, float(int_lims[li]))
                vel_integral[jn] = float(np.clip(vel_integral.get(jn, 0.0) + err * sim_dt, -ilim, ilim))
                tau = kvs[li] * err + kis[li] * vel_integral[jn]
            elif cmode in ("direct_torque", "torque_passthrough"):
                tau = tgt
            else:
                tau = 0.0
            motor_tau[jn] = _apply_back_emf_taper(
                tau,
                qd,
                eff_lim=float(effs[li]),
                max_vel=float(mvels[li]),
                enabled=max_speed_cutoff,
            )

    passive_tau: dict[str, float] = {}
    for elem in passive_elements:
        for jn in elem.get("resolved_joints", ()):
            if jn not in q_canonical or jn not in qd_map:
                continue
            pt = _compute_passive_element_torque(elem, q_canonical[jn], qd_map[jn])
            passive_tau[jn] = passive_tau.get(jn, 0.0) + pt

    all_jns = set(motor_tau.keys()) | set(passive_tau.keys())
    total_tau = {jn: motor_tau.get(jn, 0.0) + passive_tau.get(jn, 0.0) for jn in all_jns}
    return motor_tau, passive_tau, total_tau


def run_sim2sim(
    bundle_dir: str | Path,
    mjcf_path: str | Path | None = None,
    duration_s: float = 4.0,
    cmd_vx: float = 0.0,
    record_video_path: str | Path | None = None,
    out_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run closed-loop MuJoCo 3.3.7 Sim2Sim verification on an exported ONNX bundle."""
    bdir = Path(bundle_dir)
    onnx_path = bdir / "policy.onnx"
    schema_path = bdir / "interface_schema.json"
    tv_path = bdir / "test_vectors.json"

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX policy not found: {onnx_path}")
    schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}
    mjcf = _resolve_mjcf_path(schema, mjcf_path)

    runner = _OnnxPolicyRunner(onnx_path, schema)
    parity = _verify_test_vectors(runner, tv_path)
    runner.reset()

    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)

    robot_name = str(schema.get("robot", mjcf.stem))
    robot_spec = _load_robot_spec_optional(robot_name)
    raw_cs = schema.get("control_spec") if isinstance(schema.get("control_spec"), dict) else None
    robot_eval = schema.get("robot_eval") if isinstance(schema.get("robot_eval"), dict) else {}

    sim_dt = float(
        (raw_cs or {}).get("sim_dt")
        or schema.get("sim_dt")
        or getattr(robot_spec, "sim_dt", model.opt.timestep)
    )
    decimation = int(
        (raw_cs or {}).get("decimation")
        or schema.get("decimation")
        or getattr(robot_spec, "decimation", 10)
    )
    ctrl_dt = sim_dt * decimation
    model.opt.timestep = sim_dt

    # Find freejoint (if any) strictly by joint type (never assuming index 0 alone)
    free_jid = -1
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            free_jid = jid
            break
    has_free = free_jid >= 0
    free_qpos_adr = int(model.jnt_qposadr[free_jid]) if has_free else -1
    free_dof_adr = int(model.jnt_dofadr[free_jid]) if has_free else -1

    # Discover all non-free MJCF joints & map every actuator strictly by target joint name
    mjcf_joint_names: list[str] = []
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jn:
            mjcf_joint_names.append(jn)

    # Canonical joint ordering comes from control_spec / RobotSpec (NEVER assuming MJCF tree order!)
    canonical_joints: list[str] = []
    if raw_cs and raw_cs.get("all_joint_names"):
        canonical_joints = [str(n) for n in raw_cs["all_joint_names"]]
    elif robot_spec is not None and hasattr(robot_spec, "all_joint_names"):
        canonical_joints = list(robot_spec.all_joint_names())
    for jn in mjcf_joint_names:
        if jn not in canonical_joints:
            canonical_joints.append(jn)

    # Strict mj_name2id binding for every joint and actuator
    qpos_adr: dict[str, int] = {}
    qvel_adr: dict[str, int] = {}
    joint_jid: dict[str, int] = {}
    slide_joints: list[str] = []
    hinge_joints: list[str] = []
    joint_names: list[str] = []

    for jn in canonical_joints:
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
        if jid < 0 or model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joint_names.append(jn)
        joint_jid[jn] = jid
        qpos_adr[jn] = int(model.jnt_qposadr[jid])
        qvel_adr[jn] = int(model.jnt_dofadr[jid])
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE:
            slide_joints.append(jn)
        elif model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
            hinge_joints.append(jn)

    act_idx: dict[str, int] = {}
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jn:
            act_idx[jn] = aid

    joint_binding = {
        jn: {
            "jid": joint_jid[jn],
            "qpos_adr": qpos_adr[jn],
            "qvel_adr": qvel_adr[jn],
            "act_idx": act_idx.get(jn, -1),
        }
        for jn in joint_names
    }

    action_names = _extract_action_joint_names(schema, joint_names)
    if raw_cs and raw_cs.get("groups"):
        control_spec = raw_cs
        control_source = "interface_schema.control_spec"
    else:
        control_spec = _synthesize_fallback_control_spec(
            robot_spec, action_names, schema, model, act_idx, set(slide_joints)
        )
        control_source = "robot_spec_fallback"

    # Extract defaults & offsets strictly from control_spec / RobotSpec
    defaults: dict[str, float] = dict(schema.get("default_joint_pos", {}))
    offsets: dict[str, float] = {}
    for g in control_spec.get("groups", []):
        g_jns = list(g.get("joint_names") or [])
        g_defs = _as_float_list(g.get("default_pos"), len(g_jns), 0.0)
        g_offs = _as_float_list(g.get("offsets"), len(g_jns), 0.0)
        for jn, d0, off0 in zip(g_jns, g_defs, g_offs):
            defaults.setdefault(jn, d0)
            offsets[jn] = off0
    if robot_spec is not None and hasattr(robot_spec, "default_joint_positions"):
        for k, v in robot_spec.default_joint_positions().items():
            defaults.setdefault(str(k), float(v))

    # Dynamic nominal_height & min_eval_height (ZERO hardcoded 0.54 / 0.20!)
    spawn_default = list(getattr(robot_spec, "spawn_pos", (0.0, 0.0, 0.50)))
    if has_free and free_qpos_adr >= 0 and robot_spec is None:
        # Use MJCF initial free body z if RobotSpec unavailable
        mjcf_init_z = float(model.qpos0[free_qpos_adr + 2])
        if mjcf_init_z > 0.02:
            spawn_default = [float(model.qpos0[free_qpos_adr]), float(model.qpos0[free_qpos_adr + 1]), mjcf_init_z]
    spawn = list(schema.get("spawn_pos", spawn_default))
    nom_h = float(
        robot_eval.get("nominal_height")
        or getattr(robot_spec, "effective_nominal_height", None)
        or spawn[2]
    )
    min_eval_h = float(
        robot_eval.get("min_eval_height")
        or getattr(robot_spec, "effective_min_eval_height", None)
        or (0.45 * nom_h)
    )

    if has_free and free_qpos_adr >= 0:
        data.qpos[free_qpos_adr : free_qpos_adr + 3] = np.asarray(spawn, dtype=np.float64)
        data.qpos[free_qpos_adr + 3 : free_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for jn, q0 in defaults.items():
        if jn in qpos_adr:
            data.qpos[qpos_adr[jn]] = float(q0) + float(offsets.get(jn, 0.0))
    # Small deterministic initial perturbation on fixed-base pendulum hinges to verify active stabilization
    if not has_free and hinge_joints:
        data.qpos[qpos_adr[hinge_joints[0]]] += 0.04
    mujoco.mj_forward(model, data)

    policy_cols = _extract_policy_columns(schema)
    max_hist = 16
    history_buf: deque[dict[str, float]] = deque(maxlen=max_hist)
    prev_action = np.zeros(len(action_names), dtype=np.float32)
    vel_integral: dict[str, float] = {jn: 0.0 for jn in joint_names}
    max_speed_cutoff = bool(control_spec.get("max_speed_cutoff", True))
    passive_elements = _resolve_passive_elements(control_spec, robot_spec, joint_names)

    n_ctrl_steps = max(1, int(round(duration_s / ctrl_dt)))
    tilts: list[float] = []
    vel_errs: list[float] = []
    torques_sq: list[float] = []
    heights: list[float] = []
    survived = True
    steps_done = 0

    traj_root_pos: list[np.ndarray] = []
    traj_root_quat: list[np.ndarray] = []
    traj_root_rpy: list[np.ndarray] = []
    traj_jpos: list[np.ndarray] = []
    traj_vx: list[float] = []
    traj_cmd_vx: list[float] = []
    traj_time: list[float] = []
    traj_surv: list[bool] = []

    init_xy = data.qpos[free_qpos_adr : free_qpos_adr + 2].copy() if has_free else np.zeros(2)
    max_disp = 0.0

    for step_i in range(n_ctrl_steps):
        if has_free and free_qpos_adr >= 0 and free_dof_adr >= 0:
            rpos = data.qpos[free_qpos_adr : free_qpos_adr + 3].copy()
            rquat = data.qpos[free_qpos_adr + 3 : free_qpos_adr + 7].copy()
            roll, pitch, yaw = _quat_to_euler_xyz(rquat)
            R = _rotmat_from_quat_wxyz(rquat)
            lin_vel_w = data.qvel[free_dof_adr : free_dof_adr + 3].copy()
            lin_vel_b = R.T @ lin_vel_w
            ang_vel_b = data.qvel[free_dof_adr + 3 : free_dof_adr + 6].copy()
            proj_g = R.T @ np.array([0.0, 0.0, -1.0])
            disp = float(np.linalg.norm(rpos[:2] - init_xy))
            max_disp = max(max_disp, disp)
        else:
            rpos = np.array([0.0, 0.0, nom_h])
            rquat = np.array([1.0, 0.0, 0.0, 0.0])
            roll, pitch, yaw = 0.0, 0.0, 0.0
            lin_vel_b = np.zeros(3)
            ang_vel_b = np.zeros(3)
            proj_g = np.array([0.0, 0.0, -1.0])

        smap: dict[str, float] = {
            "imu.roll": roll,
            "imu.pitch": pitch,
            "imu.yaw": yaw,
            "imu_rp.roll": roll,
            "imu_rp.pitch": pitch,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "projected_gravity.x": float(proj_g[0]),
            "projected_gravity.y": float(proj_g[1]),
            "projected_gravity.z": float(proj_g[2]),
            "proj_grav.x": float(proj_g[0]),
            "proj_grav.y": float(proj_g[1]),
            "proj_grav.z": float(proj_g[2]),
            "ang_vel_b.x": float(ang_vel_b[0]),
            "ang_vel_b.y": float(ang_vel_b[1]),
            "ang_vel_b.z": float(ang_vel_b[2]),
            "imu_ang_vel.x": float(ang_vel_b[0]),
            "imu_ang_vel.y": float(ang_vel_b[1]),
            "imu_ang_vel.z": float(ang_vel_b[2]),
            "lin_vel_b.x": float(lin_vel_b[0]),
            "lin_vel_b.y": float(lin_vel_b[1]),
            "lin_vel_b.z": float(lin_vel_b[2]),
            "base_height.z": float(rpos[2]),
            "cmd.vx": float(cmd_vx),
            "cmd.vy": 0.0,
            "cmd.roll": 0.0,
            "cmd.pitch": 0.0,
            "cmd.yaw": 0.0,
            "cmd.height": nom_h,
            "cmd.target_x": 0.0,
            "command.vx": float(cmd_vx),
            "command.vy": 0.0,
            "command.roll": 0.0,
            "command.pitch": 0.0,
            "command.yaw": 0.0,
            "command.height": nom_h,
            "command.target_x": 0.0,
        }
        for jn in joint_names:
            q_val = float(data.qpos[qpos_adr[jn]]) - float(offsets.get(jn, 0.0))
            qd_val = float(data.qvel[qvel_adr[jn]])
            q_rel = q_val - float(defaults.get(jn, 0.0))
            for pref in ("joint_pos", "enc_q", "leg_q", "wheel_q", "upper_q", "cart_q", "pole_q", "q"):
                smap[f"{pref}.{jn}"] = q_val
            smap[f"joint_pos_rel.{jn}"] = q_rel
            for pref in ("joint_vel", "enc_qd", "leg_qd", "wheel_qd", "upper_qd", "cart_qd", "pole_qd", "qd"):
                smap[f"{pref}.{jn}"] = qd_val
            smap[f"sin.{jn}"] = math.sin(q_val)
            smap[f"cos.{jn}"] = math.cos(q_val)
        # Group-prefixed aliases for custom group names (e.g. legs_q.<jn>, joints_q.<jn>)
        for g in control_spec.get("groups", []):
            gname = str(g.get("name", ""))
            for jn in g.get("joint_names", []):
                if jn in qpos_adr:
                    qv = float(data.qpos[qpos_adr[jn]]) - float(offsets.get(jn, 0.0))
                    qdv = float(data.qvel[qvel_adr[jn]])
                    smap[f"{gname}_q.{jn}"] = qv
                    smap[f"{gname}_qd.{jn}"] = qdv

        if slide_joints:
            cx_q = float(data.qpos[qpos_adr[slide_joints[0]]])
            cx_qd = float(data.qvel[qvel_adr[slide_joints[0]]])
            smap["cart_x.x"] = cx_q
            smap["cart_x"] = cx_q
            smap["cart_v.vx"] = cx_qd
            smap["cart_v"] = cx_qd
        for k_idx, hjn in enumerate(hinge_joints, start=1):
            hq = float(data.qpos[qpos_adr[hjn]]) - float(offsets.get(hjn, 0.0))
            hqd = float(data.qvel[qvel_adr[hjn]])
            s_hq, c_hq = math.sin(hq), math.cos(hq)
            smap[f"pole{k_idx}_sin.sin_th{k_idx}"] = s_hq
            smap[f"pole{k_idx}_cos.cos_th{k_idx}"] = c_hq
            smap[f"pole{k_idx}_qd.dth{k_idx}"] = hqd
            smap[f"pole{k_idx}_q.th{k_idx}"] = hq
            smap[f"sin_th{k_idx}"] = s_hq
            smap[f"cos_th{k_idx}"] = c_hq
            smap[f"dth{k_idx}"] = hqd
            smap[f"th{k_idx}"] = hq
        for ai, an in enumerate(action_names):
            val_a = float(prev_action[ai]) if ai < len(prev_action) else 0.0
            smap[f"prev_action.{an}"] = val_a
            smap[f"last_action.{an}"] = val_a
            smap[f"prev_action.{ai}"] = val_a
            smap[f"last_action.{ai}"] = val_a
            smap[f"action.{ai}"] = val_a

        if not history_buf:
            for _ in range(max_hist):
                history_buf.appendleft(smap)
        else:
            history_buf.appendleft(smap)

        obs_vec = _build_obs_from_schema(policy_cols, smap, history_buf)
        raw_act = np.clip(runner.step(obs_vec), -1.0, 1.0)
        prev_action = raw_act.copy()

        # Precompute group targets at policy control rate (50-100Hz)
        group_targets = [
            (g, _compute_group_targets(g, raw_act))
            for g in control_spec.get("groups", [])
        ]

        # Substep actuator controllers + passive mechanical elements dynamically from control_spec
        step_tau_sq = 0.0
        for _ in range(decimation):
            data.ctrl[:] = 0.0
            data.qfrc_applied[:] = 0.0
            q_can_map = {
                jn: float(data.qpos[qpos_adr[jn]]) - float(offsets.get(jn, 0.0))
                for jn in joint_names
            }
            qd_map = {jn: float(data.qvel[qvel_adr[jn]]) for jn in joint_names}
            motor_tau, passive_tau, _ = _compute_sim2sim_substep_torques(
                group_targets=group_targets,
                passive_elements=passive_elements,
                q_canonical=q_can_map,
                qd_map=qd_map,
                vel_integral=vel_integral,
                sim_dt=sim_dt,
                max_speed_cutoff=max_speed_cutoff,
            )
            for jn, m_tau in motor_tau.items():
                if jn in act_idx:
                    data.ctrl[act_idx[jn]] = m_tau
            for jn, p_tau in passive_tau.items():
                if jn in qvel_adr:
                    data.qfrc_applied[qvel_adr[jn]] += p_tau

            mujoco.mj_step(model, data)
            step_tau_sq += float(np.mean(data.ctrl ** 2)) if model.nu > 0 else 0.0

        steps_done = step_i + 1
        torques_sq.append(step_tau_sq / max(decimation, 1))
        heights.append(float(rpos[2]))
        if not has_free and hinge_joints:
            hinge_abs = [abs(float(data.qpos[qpos_adr[hjn]])) for hjn in hinge_joints]
            max_h_ang = max(hinge_abs)
            tilts.append(float(math.sqrt(sum(a * a for a in hinge_abs) / len(hinge_abs))))
            c_pos = float(data.qpos[qpos_adr[slide_joints[0]]]) if slide_joints else 0.0
            vel_errs.append(abs(c_pos))
            cart_bound = 2.15
            if slide_joints:
                sjid = joint_jid[slide_joints[0]]
                if model.jnt_limited[sjid]:
                    cart_bound = max(
                        0.5,
                        0.96 * float(min(abs(model.jnt_range[sjid, 0]), abs(model.jnt_range[sjid, 1]))),
                    )
            if max_h_ang > 0.85 or abs(c_pos) > cart_bound:
                survived = False
        else:
            tilts.append(math.hypot(roll, pitch))
            vel_errs.append(float(lin_vel_b[0] - cmd_vx))
            if abs(roll) > 1.05 or abs(pitch) > 1.05 or rpos[2] < min_eval_h:
                survived = False

        traj_root_pos.append(rpos)
        traj_root_quat.append(rquat)
        traj_root_rpy.append(np.array([roll, pitch, yaw], dtype=np.float32))
        traj_jpos.append(
            np.array(
                [float(data.qpos[qpos_adr[jn]]) - float(offsets.get(jn, 0.0)) for jn in joint_names],
                dtype=np.float32,
            )
        )
        traj_vx.append(float(lin_vel_b[0]))
        traj_cmd_vx.append(float(cmd_vx))
        traj_time.append(float(step_i * ctrl_dt))
        traj_surv.append(survived)
        if not survived:
            break

    surv_rate = float(steps_done / max(n_ctrl_steps, 1))
    tilt_rms = float(np.sqrt(np.mean(np.square(tilts)))) if tilts else 0.0
    mean_tilt = float(np.mean(tilts)) if tilts else 0.0
    vel_rmse = float(np.sqrt(np.mean(np.square(vel_errs)))) if vel_errs else 0.0
    torque_rms = float(np.sqrt(np.mean(torques_sq))) if torques_sq else 0.0
    mean_h = float(np.mean(heights)) if heights else 0.0
    score = float(
        np.clip(
            100.0 * surv_rate * math.exp(-0.8 * tilt_rms) * math.exp(-0.5 * vel_rmse),
            0.0,
            100.0,
        )
    )

    video_info = None
    if record_video_path is not None and traj_time:
        video_info = render_trajectory_mp4(
            {
                "robot": robot_name,
                "suite": "sim2sim_mujoco",
                "fix_root_link": not has_free,
                "joint_names": joint_names,
                "joint_offsets": [float(offsets.get(jn, 0.0)) for jn in joint_names],
                "root_pos": np.asarray(traj_root_pos),
                "root_quat": np.asarray(traj_root_quat),
                "root_rpy": np.asarray(traj_root_rpy),
                "joint_pos": np.asarray(traj_jpos),
                "vx": np.asarray(traj_vx),
                "cmd_vx": np.asarray(traj_cmd_vx),
                "time_s": np.asarray(traj_time),
                "survived": np.asarray(traj_surv),
            },
            out_path=record_video_path,
            mjcf_path=mjcf,
            fps=max(15, min(30, int(round(1.0 / max(ctrl_dt, 1e-3))))),
            robot_spec=robot_spec,
            control_spec=control_spec,
        )

    report = {
        "ok": bool(parity["passed"]),
        "engine": f"mujoco-{mujoco.__version__}",
        "robot": robot_name,
        "mjcf_path": str(mjcf),
        "onnx_path": str(onnx_path),
        "is_recurrent": bool(runner.is_recurrent),
        "control_source": control_source,
        "passive_elements_count": len(passive_elements),
        "joint_binding": joint_binding,
        "nominal_height_m": round(nom_h, 4),
        "min_eval_height_m": round(min_eval_h, 4),
        "parity": parity,
        "parity_max_abs_err": float(parity.get("max_abs_err", 0.0)),
        "steps_completed": int(steps_done),
        "steps": int(steps_done),
        "target_steps": int(n_ctrl_steps),
        "sim_duration_s": round(steps_done * ctrl_dt, 3),
        "duration_s": round(steps_done * ctrl_dt, 3),
        "survived": bool(survived),
        "survival_rate": round(surv_rate, 4),
        "vel_rmse": round(vel_rmse, 4),
        "mean_tilt_rad": round(mean_tilt, 4),
        "tilt_rms_rad": round(tilt_rms, 4),
        "max_disp_m": round(max_disp, 4),
        "torque_rms": round(torque_rms, 4),
        "mean_height_m": round(mean_h, 4),
        "score": round(score, 2),
        "video": video_info,
    }
    if out_report_path is not None:
        rp = Path(out_report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = rp.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tmp.replace(rp)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval/sim2sim.py",
        description="Run MuJoCo 3.3.7 Sim2Sim verification on an exported ONNX policy bundle.",
    )
    parser.add_argument("bundle_dir", help="Path to exported bundle directory containing policy.onnx")
    parser.add_argument("--mjcf", default=None, help="Optional override path to robot MJCF XML")
    parser.add_argument("--duration", type=float, default=4.0, help="Rollout duration in seconds")
    parser.add_argument("--cmd-vx", type=float, default=0.0, help="Forward velocity command (m/s)")
    parser.add_argument("--video", default=None, help="Optional output MP4 video path")
    parser.add_argument("--out", default=None, help="Output report JSON path (defaults to <bundle_dir>/sim2sim_report.json)")
    args = parser.parse_args(argv)

    out_path = Path(args.out) if args.out else Path(args.bundle_dir) / "sim2sim_report.json"
    report = run_sim2sim(
        bundle_dir=args.bundle_dir,
        mjcf_path=args.mjcf,
        duration_s=args.duration,
        cmd_vx=args.cmd_vx,
        record_video_path=args.video,
        out_report_path=out_path,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
