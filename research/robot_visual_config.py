"""Structured introspection & safe Python serializer for the 5 fixed robot entry files.

Reads and writes (as single-source-of-truth Python, never a parallel config file):
  - robots/<robot>/spec.py          (RobotSpec, JointGroups, ContactGroups, PassiveElements)
  - robots/<robot>/sensors.py       (IMUSensorSpec, EncoderSensorSpec, ContactSensorSpec, RayCasterSpec)
  - robots/<robot>/observations.py  (ObsPipeline policy/critic ObsTerms + verbatim custom lambda/expr preservation)
  - robots/<robot>/control.py       (ControlPipeline CompositeActionMapper + CompositeController)
  - robots/<robot>/dr.py            (DRPipeline ControlGainDR / PushVelocityDR / SustainedForceDR / MassPayloadDR / FrictionDR)

All writes are syntax-compiled, atomically swapped, and live-import smoke-tested with automatic rollback on failure.
"""

from __future__ import annotations

import ast
import importlib
import math
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from typing import Any

RESEARCH_DIR = Path(__file__).resolve().parent
if str(RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(RESEARCH_DIR))


STANDARD_OBS_SOURCES: list[dict[str, Any]] = [
    {"source": "joint_pos", "label": "关节位置 (joint_pos)", "needs_group": True, "unit": "rad"},
    {"source": "joint_vel", "label": "关节速度 (joint_vel)", "needs_group": True, "unit": "rad/s"},
    {"source": "motor_torque", "label": "电机力矩 (motor_torque)", "needs_group": True, "unit": "N·m"},
    {"source": "imu.ang_vel_b", "label": "IMU 角速度 (imu.ang_vel_b)", "needs_group": False, "unit": "rad/s"},
    {"source": "imu.projected_gravity", "label": "IMU 重力投影 (imu.projected_gravity)", "needs_group": False, "unit": "g"},
    {"source": "imu.rp", "label": "IMU 俯仰/滚转 (imu.rp)", "needs_group": False, "unit": "rad"},
    {"source": "imu.rpy", "label": "IMU 欧拉角 (imu.rpy)", "needs_group": False, "unit": "rad"},
    {"source": "lin_vel_b", "label": "基座线速度 (lin_vel_b · 特权)", "needs_group": False, "unit": "m/s"},
    {"source": "ang_vel_b", "label": "真实角速度 (ang_vel_b · 特权)", "needs_group": False, "unit": "rad/s"},
    {"source": "projected_gravity", "label": "真实重力投影 (projected_gravity)", "needs_group": False, "unit": "g"},
    {"source": "root_pos_w", "label": "世界坐标位置 (root_pos_w · 特权)", "needs_group": False, "unit": "m"},
    {"source": "last_action", "label": "上一步动作 (last_action)", "needs_group": False, "unit": "norm"},
    {"source": "command", "label": "任务指令 (command)", "needs_group": False, "unit": "cmd"},
    {"source": "height_scan.heights", "label": "地形高度扫描 (height_scan.heights)", "needs_group": False, "unit": "m"},
]


def _resolve_robot_id(robot_id: str | None) -> str:
    if robot_id:
        return str(robot_id).strip()
    import active_robot as ar

    ar = importlib.reload(ar)
    if not ar.ACTIVE_ROBOT:
        raise RuntimeError("尚未激活机器人，请先完成 4 步导入向导。")
    return str(ar.ACTIVE_ROBOT)


def _robot_dir(robot_id: str) -> Path:
    d = RESEARCH_DIR / "robots" / robot_id
    if not d.is_dir():
        raise FileNotFoundError(f"未找到机器人目录 robots/{robot_id}")
    return d


def _reload_robot_module(robot_id: str, stem: str) -> Any:
    mod_name = f"robots.{robot_id}.{stem}"
    if mod_name in sys.modules:
        return importlib.reload(sys.modules[mod_name])
    return importlib.import_module(mod_name)


def _fmt_num(v: float | int) -> str:
    fv = float(v)
    if abs(fv) < 1e-12:
        return "0.0"
    if abs(fv) >= 1e5:
        return f"{fv:.6g}"
    s = f"{fv:.6f}".rstrip("0").rstrip(".")
    if "." not in s and "e" not in s.lower():
        s += ".0"
    return s


def _rel_asset_expr(asset_path: str, robot_dir: Path) -> str:
    raw = str(asset_path or "").strip()
    if not raw:
        return '""'
    try:
        rd = robot_dir.resolve()
        p = Path(raw)
        if not p.is_absolute():
            rel = p.as_posix().lstrip("./")
            return f"str(_DIR / {rel!r})"
        pr = p.resolve()
        if rd in pr.parents:
            rel = pr.relative_to(rd).as_posix()
            return f"str(_DIR / {rel!r})"
    except Exception:
        pass
    return repr(raw)


def _extract_obs_ast_exprs(obs_py: Path) -> tuple[dict[str, str], list[str], list[str]]:
    """Extract verbatim Python source for ObsTerm callables, extra imports, and top-level helpers."""
    exprs_by_name: dict[str, str] = {}
    extra_imports: list[str] = []
    extra_defs: list[str] = []
    if not obs_py.is_file():
        return exprs_by_name, extra_imports, extra_defs
    src = obs_py.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return exprs_by_name, extra_imports, extra_defs

    std_mods = {"__future__", "typing", "torch", "math", "core.obs_pipeline", "core.robot_spec"}
    for idx, node in enumerate(tree.body):
        if idx == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # module docstring
        if isinstance(node, ast.Import):
            seg = ast.get_source_segment(src, node)
            if seg and not all(a.name in std_mods for a in node.names):
                extra_imports.append(seg)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            seg = ast.get_source_segment(src, node)
            if seg and mod not in std_mods:
                extra_imports.append(seg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "build_obs_pipeline":
            continue
        else:
            seg = ast.get_source_segment(src, node)
            if seg and seg.strip():
                extra_defs.append(seg.strip())

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name != "ObsTerm":
            continue
        term_name: str | None = None
        src_node: ast.AST | None = None
        if len(node.args) >= 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            term_name = node.args[0].value
        if len(node.args) >= 2:
            src_node = node.args[1]
        for kw in node.keywords:
            if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                term_name = kw.value.value
            elif kw.arg == "fn_or_source":
                src_node = kw.value
        if term_name and src_node is not None and not (
            isinstance(src_node, ast.Constant) and isinstance(src_node.value, str)
        ):
            seg = ast.get_source_segment(src, src_node)
            if seg:
                exprs_by_name[term_name] = seg.strip()
    return exprs_by_name, extra_imports, extra_defs


def _extract_extra_imports(py_path: Path, std_mods: set[str]) -> list[str]:
    out: list[str] = []
    if not py_path.is_file():
        return out
    src = py_path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.Import):
            seg = ast.get_source_segment(src, node)
            if seg and not all(a.name in std_mods for a in node.names):
                out.append(seg)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            seg = ast.get_source_segment(src, node)
            if seg and mod not in std_mods:
                out.append(seg)
    return out


# ---------------------------------------------------------------------------
# READ: Live Introspection across all 5 robot files
# ---------------------------------------------------------------------------

def _read_spec_section(robot_id: str, r_dir: Path) -> tuple[Any, dict[str, Any]]:
    from active_robot import load_robot_spec, load_robot_spec_module

    mod = load_robot_spec_module(robot_id)
    spec = load_robot_spec(robot_id)
    title = str(getattr(mod, "ROBOT_TITLE", "") or spec.name)
    desc = str(getattr(mod, "ROBOT_DESCRIPTION", "") or "")

    groups_out: list[dict[str, Any]] = []
    for g in spec.joint_groups:
        offs = g.offsets_tuple()
        lims = g.limits_tuple()
        vels = g.max_vel_tuple()
        trqs = g.max_torque_tuple()
        defs = g.default_pos_tuple()
        arms = g.armature_tuple()
        joints = []
        for idx, jn in enumerate(g.joint_names):
            joints.append(
                {
                    "name": jn,
                    "offset": float(offs[idx]),
                    "limit_lo": float(lims[idx][0]),
                    "limit_hi": float(lims[idx][1]),
                    "default_pos": float(defs[idx]),
                    "max_vel": float(vels[idx]),
                    "max_torque": float(trqs[idx]),
                    "armature": float(arms[idx]),
                }
            )
        groups_out.append({"name": g.name, "joints": joints})

    contacts_out = [c.to_dict() for c in spec.contact_groups]
    passives_out = [p.to_dict() for p in spec.passive_elements]

    usd_rel = spec.usd_path
    mjcf_rel = spec.mjcf_path
    try:
        p = Path(spec.usd_path).resolve()
        if r_dir.resolve() in p.parents:
            usd_rel = p.relative_to(r_dir.resolve()).as_posix()
    except Exception:
        pass
    try:
        if spec.mjcf_path:
            p = Path(spec.mjcf_path).resolve()
            if r_dir.resolve() in p.parents:
                mjcf_rel = p.relative_to(r_dir.resolve()).as_posix()
    except Exception:
        pass

    return spec, {
        "file": f"robots/{robot_id}/spec.py",
        "name": spec.name,
        "title": title,
        "description": desc,
        "usd_path": usd_rel,
        "mjcf_path": mjcf_rel,
        "sim_dt": float(spec.sim_dt),
        "decimation": int(spec.decimation),
        "control_hz": round(1.0 / max(float(spec.step_dt), 1e-6), 2),
        "num_joints": int(spec.num_joints),
        "spawn_pos": [float(v) for v in spec.spawn_pos],
        "spawn_rot": [float(v) for v in spec.spawn_rot],
        "default_env_spacing": float(spec.default_env_spacing),
        "solver_pos_iters": int(spec.solver_pos_iters),
        "solver_vel_iters": int(spec.solver_vel_iters),
        "base_body_name": str(spec.base_body_name),
        "fix_root_link": bool(spec.fix_root_link),
        "self_collisions": bool(spec.self_collisions),
        "support_footprint_xy": [[float(x), float(y)] for x, y in spec.support_footprint_xy],
        "spawn_clearance_m": float(spec.spawn_clearance_m),
        "nominal_height": float(spec.nominal_height) if spec.nominal_height is not None else None,
        "min_eval_height": float(spec.min_eval_height) if spec.min_eval_height is not None else None,
        "eval_vel_target": float(spec.eval_vel_target),
        "eval_push_vel": float(spec.eval_push_vel),
        "joint_groups": groups_out,
        "contact_groups": contacts_out,
        "passive_elements": passives_out,
    }


def _read_sensors_section(robot_id: str, spec: Any, r_dir: Path) -> tuple[list[Any], dict[str, Any]]:
    from core.sensors import ContactSensorSpec, EncoderSensorSpec, IMUSensorSpec, RayCasterSpec

    mod = _reload_robot_module(robot_id, "sensors")
    sensor_list = list(mod.build_sensors(SimpleNamespace(), spec))
    items: list[dict[str, Any]] = []
    for s in sensor_list:
        if isinstance(s, IMUSensorSpec):
            items.append(
                {
                    "type": "imu",
                    "name": s.name,
                    "body_name": s.body_name or "",
                    "gyro_noise_std": float(s.gyro_noise_std),
                    "attitude_noise_std": float(s.attitude_noise_std),
                    "accel_noise_std": float(s.accel_noise_std),
                    "bias_rp_range": float(s.bias_rp_range),
                    "bias_gyro_range": float(s.bias_gyro_range),
                }
            )
        elif isinstance(s, EncoderSensorSpec):
            items.append(
                {
                    "type": "encoder",
                    "name": s.name,
                    "pos_noise_std": float(s.pos_noise_std),
                    "vel_noise_std": float(s.vel_noise_std),
                    "use_offsets": bool(s.use_offsets),
                }
            )
        elif isinstance(s, ContactSensorSpec):
            items.append(
                {
                    "type": "contact",
                    "name": s.name,
                    "prim_path": str(s.prim_path),
                    "default_force_threshold": float(s.default_force_threshold),
                }
            )
        elif isinstance(s, RayCasterSpec):
            items.append(
                {
                    "type": "raycaster",
                    "name": s.name,
                    "size": [float(s.size[0]), float(s.size[1])],
                    "resolution": float(s.resolution),
                    "offset": [float(v) for v in s.offset],
                    "yaw_aligned": bool(s.yaw_aligned),
                    "clip_range": [float(s.clip_range[0]), float(s.clip_range[1])],
                    "noise_std": float(s.noise_std),
                }
            )
        else:
            items.append(
                {
                    "type": "custom",
                    "name": getattr(s, "name", s.__class__.__name__),
                    "class_name": s.__class__.__name__,
                }
            )

    return sensor_list, {
        "file": f"robots/{robot_id}/sensors.py",
        "items": items,
    }


def _scalar_or_list_val(v: Any) -> float | list[float]:
    if isinstance(v, (list, tuple)):
        arr = [float(x) for x in v]
        if arr and all(abs(x - arr[0]) < 1e-9 for x in arr):
            return arr[0]
        return arr
    return float(v)


def _fmt_scalar_or_list(v: Any, default: float = 0.0) -> str:
    if isinstance(v, str):
        parts = [p.strip() for p in v.split(",") if p.strip()]
        if len(parts) > 1:
            return "[" + ", ".join(_fmt_num(float(p)) for p in parts) + "]"
        return _fmt_num(float(parts[0]) if parts else default)
    if isinstance(v, (list, tuple)):
        if not v:
            return _fmt_num(default)
        arr = [float(x) for x in v]
        if all(abs(x - arr[0]) < 1e-9 for x in arr):
            return _fmt_num(arr[0])
        return "[" + ", ".join(_fmt_num(x) for x in arr) + "]"
    return _fmt_num(float(default if v is None else v))


def _read_control_section(robot_id: str, spec: Any, r_dir: Path) -> tuple[Any, dict[str, Any]]:
    from core.control_pipeline import (
        CompositeActionMapper,
        CompositeController,
        DirectTorqueMapper,
        JointPositionMapper,
        PolarIKMapper,
        PositionPD,
        PositionResidualMapper,
        TorquePassthrough,
        VelocityPI,
        VelocityTargetMapper,
    )

    mod = _reload_robot_module(robot_id, "control")
    ctrl = mod.build_control_pipeline(SimpleNamespace(compile_control=False), spec)
    src = (r_dir / "control.py").read_text(encoding="utf-8", errors="replace") if (r_dir / "control.py").is_file() else ""
    has_custom_modes = "if mode ==" in src or "elif mode ==" in src

    mappers_by_group: dict[str, Any] = {}
    if isinstance(ctrl.mapper, CompositeActionMapper):
        for m in ctrl.mapper.mappers:
            grp = getattr(m, "group", None) or (spec.joint_groups[0].name if spec.joint_groups else "default")
            mappers_by_group[str(grp)] = m
    else:
        grp = getattr(ctrl.mapper, "group", None) or (spec.joint_groups[0].name if spec.joint_groups else "default")
        mappers_by_group[str(grp)] = ctrl.mapper

    ctrls_by_group: dict[str, Any] = {}
    if isinstance(ctrl.controller, CompositeController):
        for c in ctrl.controller.controllers:
            grp = getattr(c, "group", None) or (spec.joint_groups[0].name if spec.joint_groups else "default")
            ctrls_by_group[str(grp)] = c
    else:
        grp = getattr(ctrl.controller, "group", None) or (spec.joint_groups[0].name if spec.joint_groups else "default")
        ctrls_by_group[str(grp)] = ctrl.controller

    groups_out: list[dict[str, Any]] = []
    for jg in spec.joint_groups:
        gname = jg.name
        m = mappers_by_group.get(gname)
        c = ctrls_by_group.get(gname)
        enabled = (m is not None) or (c is not None)

        m_type = "PositionResidualMapper"
        m_scale: float | list[float] = 0.5
        polar_params: dict[str, Any] = {
            "angle_range": [-0.6, 0.6],
            "length_range": [0.18, 0.36],
            "l1": 0.2,
            "l2": 0.2,
            "knee_sign": -1.0,
        }
        if isinstance(m, PositionResidualMapper):
            m_type = "PositionResidualMapper"
            m_scale = _scalar_or_list_val(m.scale)
        elif isinstance(m, JointPositionMapper):
            m_type = "JointPositionMapper"
            m_scale = float(m.scale)
        elif isinstance(m, VelocityTargetMapper):
            m_type = "VelocityTargetMapper"
            m_scale = float(m.scale)
        elif isinstance(m, DirectTorqueMapper):
            m_type = "DirectTorqueMapper"
            m_scale = float(m.scale)
        elif isinstance(m, PolarIKMapper):
            m_type = "PolarIKMapper"
            m_scale = 1.0
            polar_params = {
                "angle_range": [float(m.angle_range[0]), float(m.angle_range[1])],
                "length_range": [float(m.length_range[0]), float(m.length_range[1])],
                "l1": float(m.l1),
                "l2": float(m.l2),
                "knee_sign": float(m.knee_sign),
            }

        c_type = "PositionPD"
        kp: float | list[float] = 40.0
        kd: float | list[float] = 2.0
        kv: float | list[float] = 1.5
        ki: float | list[float] = 0.05
        int_lim = 5.0
        if isinstance(c, PositionPD):
            c_type = "PositionPD"
            kp = _scalar_or_list_val(c.kp)
            kd = _scalar_or_list_val(c.kd)
        elif isinstance(c, VelocityPI):
            c_type = "VelocityPI"
            kv = _scalar_or_list_val(c.kv)
            ki = _scalar_or_list_val(c.ki)
            int_lim = float(c.integral_limit[0] if isinstance(c.integral_limit, (list, tuple)) else c.integral_limit)
        elif isinstance(c, TorquePassthrough):
            c_type = "TorquePassthrough"

        groups_out.append(
            {
                "group": gname,
                "joint_names": list(jg.joint_names),
                "enabled": bool(enabled),
                "mapper_type": m_type,
                "mapper_scale": m_scale,
                "polar": polar_params,
                "controller_type": c_type,
                "kp": kp,
                "kd": kd,
                "kv": kv,
                "ki": ki,
                "integral_limit": int_lim,
            }
        )

    return ctrl, {
        "file": f"robots/{robot_id}/control.py",
        "delay_prob": float(ctrl.delay_prob),
        "max_speed_cutoff": bool(ctrl.max_speed_cutoff),
        "has_custom_modes": bool(has_custom_modes),
        "groups": groups_out,
    }


def _dry_run_obs_schema(spec: Any, sensors: list[Any], obs_pipeline: Any, ctrl: Any, *, strict: bool = False) -> dict[str, Any]:
    """Bind ObsPipeline via a 1-env mock TaskEnv to obtain exact live dims & [start:stop] slices."""
    try:
        from core.task_env import TaskEnv
        from tasks.commands import PlanarVel6DCommandSampler, StandCommandSampler
        import torch

        cmd_sampler = StandCommandSampler() if spec.fix_root_link else PlanarVel6DCommandSampler()
        env = TaskEnv(
            robot_spec=spec,
            sensors=sensors,
            obs_pipeline=obs_pipeline,
            control_pipeline=ctrl,
            rewards={"alive": (lambda s: torch.ones(s.num_envs, device=s.device), 1.0)},
            terminations={},
            command_sampler=cmd_sampler,
            num_envs=1,
            device="cpu",
            sim_backend="mock",
        )
        try:
            return env.get_interface_schema()
        finally:
            env.close()
    except Exception:
        if strict:
            raise
        return {}


def _read_observations_section(
    robot_id: str, spec: Any, sensors: list[Any], ctrl: Any, r_dir: Path, *, strict: bool = False
) -> dict[str, Any]:
    mod = _reload_robot_module(robot_id, "observations")
    obs_p = mod.build_obs_pipeline(SimpleNamespace(), spec)
    exprs_by_name, extra_imports, _extra_defs = _extract_obs_ast_exprs(r_dir / "observations.py")
    schema = _dry_run_obs_schema(spec, sensors, obs_p, ctrl, strict=strict)
    obs_groups_meta = schema.get("obs_groups") if isinstance(schema, dict) else {}

    def _serialize_group(g_name: str) -> tuple[list[dict[str, Any]], bool, int]:
        grp = obs_p.groups.get(g_name)
        if grp is None:
            return [], False, 0
        g_meta = obs_groups_meta.get(g_name) if isinstance(obs_groups_meta, dict) else {}
        terms_meta_map: dict[str, dict[str, Any]] = {}
        if isinstance(g_meta, dict):
            for tm in g_meta.get("terms") or []:
                if isinstance(tm, dict) and tm.get("name"):
                    terms_meta_map[str(tm["name"])] = tm
        out_terms: list[dict[str, Any]] = []
        for t in grp.terms:
            is_str = isinstance(t.fn_or_source, str)
            expr = "" if is_str else exprs_by_name.get(t.name, "")
            tm = terms_meta_map.get(t.name, {})
            scale_val: Any = t.scale
            if isinstance(scale_val, (list, tuple)):
                scale_val = [float(x) for x in scale_val]
            else:
                scale_val = float(scale_val)
            clip_val: Any = None
            if t.clip is not None:
                clip_val = [float(t.clip[0]), float(t.clip[1])] if isinstance(t.clip, (list, tuple)) else float(t.clip)
            out_terms.append(
                {
                    "name": str(t.name),
                    "kind": "source" if is_str else "expr",
                    "source": str(t.fn_or_source) if is_str else "",
                    "expr": expr,
                    "group": str(t.group) if t.group is not None else "",
                    "scale": scale_val,
                    "history": int(t.history),
                    "clip": clip_val,
                    "noise_std": float(t.noise_std),
                    "unit": str(t.unit or ""),
                    "component_names": list(t.component_names) if t.component_names else [],
                    "dim": int(tm["dim"]) if "dim" in tm else None,
                    "frame_dim": int(tm["frame_dim"]) if "frame_dim" in tm else (
                        int(tm["dim"]) // max(1, int(t.history)) if "dim" in tm else None
                    ),
                    "start": int(tm["start"]) if "start" in tm else None,
                    "stop": int(tm["stop"]) if "stop" in tm else None,
                    "columns": list(tm.get("columns") or []),
                }
            )
        dim_total = int(g_meta.get("dim")) if isinstance(g_meta, dict) and "dim" in g_meta else sum(
            int(x["dim"] or 0) for x in out_terms
        )
        return out_terms, bool(grp.enable_noise), dim_total

    pol_terms, pol_noise, pol_dim = _serialize_group("policy")
    cri_terms, cri_noise, cri_dim = _serialize_group("critic")

    def _sig(ts: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [
            (t["name"], t["kind"], t["source"], t["expr"], t["group"], t["scale"], t["history"], t["clip"], t["noise_std"], t["unit"], tuple(t["component_names"]))
            for t in ts
        ]

    separate_critic = _sig(pol_terms) != _sig(cri_terms)

    return {
        "file": f"robots/{robot_id}/observations.py",
        "policy_enable_noise": pol_noise,
        "critic_enable_noise": cri_noise,
        "separate_critic": separate_critic,
        "policy_dim": pol_dim,
        "critic_dim": cri_dim,
        "policy": pol_terms,
        "critic": cri_terms,
        "extra_imports": extra_imports,
        "available_sources": STANDARD_OBS_SOURCES,
    }


def _read_dr_section(robot_id: str, spec: Any, r_dir: Path) -> dict[str, Any]:
    from core.dr_pipeline import (
        ControlGainDR,
        FrictionDR,
        MassPayloadDR,
        PushVelocityDR,
        SustainedForceDR,
    )

    mod = _reload_robot_module(robot_id, "dr")
    dr_p = mod.build_dr_pipeline(SimpleNamespace(enable_dr=True, dr_scale=1.0), spec)
    terms = list(dr_p.terms) if dr_p is not None else []

    data: dict[str, Any] = {
        "file": f"robots/{robot_id}/dr.py",
        "control_gain": {
            "enabled": False,
            "kp_range": [0.85, 1.15],
            "kd_range": [0.85, 1.15],
            "strength_range": [0.88, 1.12],
            "delay_prob": 0.35,
            "scale_with_difficulty": True,
        },
        "push_velocity": {
            "enabled": False,
            "interval_s": 5.0,
            "max_vel_xy": 0.25,
            "max_vel_z": 0.0,
            "scale_with_difficulty": True,
        },
        "sustained_force": {
            "enabled": False,
            "interval_s": 6.0,
            "duration_s": 0.8,
            "max_force_xy": 15.0,
            "max_force_z": 0.0,
            "scale_with_difficulty": True,
        },
        "mass_payload": {
            "enabled": False,
            "body_pattern": str(spec.base_body_name),
            "mass_delta_range": [-0.3, 0.3],
            "min_mass": 0.1,
            "apply_once_at_init": True,
            "randomize_every_n_resets": 1,
        },
        "friction": {
            "enabled": False,
            "static_range": [0.5, 1.2],
            "dynamic_range": [0.4, 1.0],
            "apply_once_at_init": True,
            "randomize_every_n_resets": 1,
        },
    }

    for t in terms:
        if isinstance(t, ControlGainDR):
            data["control_gain"] = {
                "enabled": bool(t.enabled),
                "kp_range": [float(t.kp_range[0]), float(t.kp_range[1])],
                "kd_range": [float(t.kd_range[0]), float(t.kd_range[1])],
                "strength_range": [float(t.strength_range[0]), float(t.strength_range[1])],
                "delay_prob": float(t.delay_prob),
                "scale_with_difficulty": bool(t.scale_with_difficulty),
            }
        elif isinstance(t, PushVelocityDR):
            data["push_velocity"] = {
                "enabled": bool(t.enabled),
                "interval_s": float(t.interval_s),
                "max_vel_xy": float(t.max_vel_xy),
                "max_vel_z": float(t.max_vel_z),
                "scale_with_difficulty": bool(t.scale_with_difficulty),
            }
        elif isinstance(t, SustainedForceDR):
            data["sustained_force"] = {
                "enabled": bool(t.enabled),
                "interval_s": float(t.interval_s),
                "duration_s": float(t.duration_s),
                "max_force_xy": float(t.max_force_xy),
                "max_force_z": float(t.max_force_z),
                "scale_with_difficulty": bool(t.scale_with_difficulty),
            }
        elif isinstance(t, MassPayloadDR):
            data["mass_payload"] = {
                "enabled": bool(t.enabled),
                "body_pattern": str(t.body_pattern),
                "mass_delta_range": [float(t.mass_delta_range[0]), float(t.mass_delta_range[1])],
                "min_mass": float(t.min_mass),
                "apply_once_at_init": bool(t.apply_once_at_init),
                "randomize_every_n_resets": int(t.randomize_every_n_resets),
            }
        elif isinstance(t, FrictionDR):
            data["friction"] = {
                "enabled": bool(t.enabled),
                "static_range": [float(t.static_range[0]), float(t.static_range[1])],
                "dynamic_range": [float(t.dynamic_range[0]), float(t.dynamic_range[1])],
                "apply_once_at_init": bool(t.apply_once_at_init),
                "randomize_every_n_resets": int(t.randomize_every_n_resets),
            }

    return data


def read_robot_visual_config(robot_id: str | None = None, *, strict_obs: bool = False) -> dict[str, Any]:
    rid = _resolve_robot_id(robot_id)
    r_dir = _robot_dir(rid)

    spec_obj, spec_sec = _read_spec_section(rid, r_dir)
    sensors_obj, sensors_sec = _read_sensors_section(rid, spec_obj, r_dir)
    ctrl_obj, ctrl_sec = _read_control_section(rid, spec_obj, r_dir)
    obs_sec = _read_observations_section(rid, spec_obj, sensors_obj, ctrl_obj, r_dir, strict=strict_obs)
    dr_sec = _read_dr_section(rid, spec_obj, r_dir)

    return {
        "ok": True,
        "robot": rid,
        "title": spec_sec["title"],
        "description": spec_sec["description"],
        "dof": spec_sec["num_joints"],
        "control_hz": spec_sec["control_hz"],
        "joint_group_names": [g["name"] for g in spec_sec["joint_groups"]],
        "spec": spec_sec,
        "sensors": sensors_sec,
        "observations": obs_sec,
        "control": ctrl_sec,
        "dr": dr_sec,
    }


# ---------------------------------------------------------------------------
# WRITE: Clean Python Code Generators + Atomic Compile/Import Smoke Verification
# ---------------------------------------------------------------------------

def _render_spec_py(robot_id: str, r_dir: Path, d: dict[str, Any], old_src: str) -> str:
    sim_dt = float(d.get("sim_dt", 0.002))
    decimation = int(d.get("decimation", 10))
    if sim_dt <= 0 or decimation < 1:
        raise ValueError("sim_dt 必须大于 0 且 decimation 必须为正整数")

    jgroups = d.get("joint_groups") or []
    if not jgroups:
        raise ValueError("至少需要保留 1 个关节组 (JointGroup)")

    has_gas = any((p.get("type") == "GasSpring") for p in (d.get("passive_elements") or []))
    imports = ["ContactGroup", "JointGroup", "LinearDamping", "RobotSpec"]
    if has_gas:
        imports.insert(1, "GasSpring")

    usd_expr = _rel_asset_expr(str(d.get("usd_path") or ""), r_dir)
    mjcf_expr = _rel_asset_expr(str(d.get("mjcf_path") or ""), r_dir)

    spawn_pos = d.get("spawn_pos") or [0.0, 0.0, 0.5]
    spawn_rot = d.get("spawn_rot") or [1.0, 0.0, 0.0, 0.0]
    title = str(d.get("title") or robot_id)
    desc = str(d.get("description") or "")

    lines: list[str] = [
        f'"""构型与关节参数固定入口 — {robot_id} ({title})。"""',
        "",
        "from __future__ import annotations",
        "",
        "from pathlib import Path",
        "",
        f"from core.robot_spec import {', '.join(imports)}",
        "",
        "_DIR = Path(__file__).resolve().parent",
        "",
        f"ROBOT_TITLE = {title!r}",
        f"ROBOT_DESCRIPTION = {desc!r}",
        "",
        "",
        "def build_robot_spec() -> RobotSpec:",
        "    return RobotSpec(",
        f"        name={robot_id!r},",
        f"        usd_path={usd_expr},",
        f"        mjcf_path={mjcf_expr},",
        f"        sim_dt={_fmt_num(sim_dt)},",
        f"        decimation={decimation},",
        f"        spawn_pos=({_fmt_num(spawn_pos[0])}, {_fmt_num(spawn_pos[1])}, {_fmt_num(spawn_pos[2])}),",
    ]
    if any(abs(float(spawn_rot[i]) - (1.0 if i == 0 else 0.0)) > 1e-6 for i in range(4)):
        lines.append(
            f"        spawn_rot=({_fmt_num(spawn_rot[0])}, {_fmt_num(spawn_rot[1])}, {_fmt_num(spawn_rot[2])}, {_fmt_num(spawn_rot[3])}),"
        )

    lines.append("        joint_groups=[")
    for g in jgroups:
        gname = str(g.get("name") or "").strip()
        joints = g.get("joints") or []
        if not gname or not joints:
            raise ValueError(f"关节组 {gname!r} 名称与关节列表不能为空")
        jnames = tuple(str(j["name"]).strip() for j in joints)
        offs = [float(j.get("offset", 0.0)) for j in joints]
        lims = []
        for j in joints:
            lo = float(j.get("limit_lo", -math.pi))
            hi = float(j.get("limit_hi", math.pi))
            if lo > hi:
                raise ValueError(f"关节 {j['name']} 下限 {lo} 不能大于上限 {hi}")
            lims.append((lo, hi))
        vels = [float(j.get("max_vel", 20.0)) for j in joints]
        trqs = [float(j.get("max_torque", 20.0)) for j in joints]
        defs = [float(j.get("default_pos", 0.0)) for j in joints]
        arms = [float(j.get("armature", 0.0)) for j in joints]

        lines.append("            JointGroup(")
        lines.append(f"                name={gname!r},")
        lines.append(f"                joint_names={jnames!r},")
        lines.append(f"                offset=[{', '.join(_fmt_num(v) for v in offs)}],")
        lines.append(f"                limit=[{', '.join(f'({_fmt_num(a)}, {_fmt_num(b)})' for a, b in lims)}],")
        lines.append(f"                max_vel=[{', '.join(_fmt_num(v) for v in vels)}],")
        lines.append(f"                max_torque=[{', '.join(_fmt_num(v) for v in trqs)}],")
        lines.append(f"                default_pos=[{', '.join(_fmt_num(v) for v in defs)}],")
        if any(abs(v) > 1e-9 for v in arms):
            lines.append(f"                armature=[{', '.join(_fmt_num(v) for v in arms)}],")
        lines.append("            ),")
    lines.append("        ],")

    # ContactGroups
    cgroups = d.get("contact_groups") or []
    lines.append("        contact_groups=[")
    for cg in cgroups:
        cname = str(cg.get("name") or "").strip()
        pats = cg.get("body_patterns") or []
        if isinstance(pats, str):
            pats = [x.strip() for x in pats.split(",") if x.strip()]
        pats_t = tuple(str(x).strip() for x in pats if str(x).strip())
        if not cname or not pats_t:
            continue
        lines.append("            ContactGroup(")
        lines.append(f"                name={cname!r},")
        lines.append(f"                body_patterns={pats_t!r},")
        lines.append(f"                force_threshold={_fmt_num(float(cg.get('force_threshold', 1.0)))},")
        lines.append(f"                illegal={bool(cg.get('illegal', False))!r},")
        lines.append("            ),")
    lines.append("        ],")

    # PassiveElements
    passives = d.get("passive_elements") or []
    lines.append("        passive_elements=[")
    for pe in passives:
        ptype = str(pe.get("type") or "LinearDamping")
        pname = str(pe.get("name") or "").strip()
        if not pname:
            continue
        grp = pe.get("group") or None
        jns = pe.get("joint_names") or []
        if isinstance(jns, str):
            jns = [x.strip() for x in jns.split(",") if x.strip()]
        jns_t = tuple(str(x) for x in jns if str(x).strip())
        target_arg = f"joint_names={jns_t!r}" if jns_t else f"group={str(grp)!r}"
        if ptype == "GasSpring":
            lines.append(
                f"            GasSpring(name={pname!r}, {target_arg}, "
                f"ax={_fmt_num(pe.get('ax', 0.140801))}, az={_fmt_num(pe.get('az', 0.000021))}, "
                f"bx={_fmt_num(pe.get('bx', 0.031671))}, bz={_fmt_num(pe.get('bz', -0.020999))}, "
                f"l_min={_fmt_num(pe.get('l_min', 0.1))}, l_max={_fmt_num(pe.get('l_max', 0.16))}, "
                f"f_ext_n={_fmt_num(pe.get('f_ext_n', 45.0))}, progression={_fmt_num(pe.get('progression', 1.17))}, "
                f"sign={_fmt_num(pe.get('sign', 1.0))}),"
            )
        else:
            args = [f"name={pname!r}", target_arg, f"damping={_fmt_num(pe.get('damping', 0.0))}"]
            stiff = float(pe.get("stiffness", 0.0))
            eq = float(pe.get("equilibrium", 0.0))
            if abs(stiff) > 1e-9:
                args.append(f"stiffness={_fmt_num(stiff)}")
            if abs(eq) > 1e-9:
                args.append(f"equilibrium={_fmt_num(eq)}")
            lines.append(f"            LinearDamping({', '.join(args)}),")
    lines.append("        ],")

    lines.append(f"        default_env_spacing={_fmt_num(d.get('default_env_spacing', 2.5))},")
    lines.append(f"        solver_pos_iters={int(d.get('solver_pos_iters', 8))},")
    lines.append(f"        solver_vel_iters={int(d.get('solver_vel_iters', 2))},")
    lines.append(f"        base_body_name={str(d.get('base_body_name') or 'base_link')!r},")
    lines.append(f"        fix_root_link={bool(d.get('fix_root_link', False))!r},")
    if bool(d.get("self_collisions", False)):
        lines.append("        self_collisions=True,")
    fp = d.get("support_footprint_xy") or []
    if fp:
        fp_s = ", ".join(f"({_fmt_num(p[0])}, {_fmt_num(p[1])})" for p in fp)
        if len(fp) == 1:
            fp_s += ","
        lines.append(f"        support_footprint_xy=({fp_s}),")
    if float(d.get("spawn_clearance_m", 0.0)) != 0.0:
        lines.append(f"        spawn_clearance_m={_fmt_num(d.get('spawn_clearance_m', 0.0))},")
    if d.get("nominal_height") is not None and str(d.get("nominal_height")).strip() != "":
        lines.append(f"        nominal_height={_fmt_num(d['nominal_height'])},")
    if d.get("min_eval_height") is not None and str(d.get("min_eval_height")).strip() != "":
        lines.append(f"        min_eval_height={_fmt_num(d['min_eval_height'])},")
    lines.append(f"        eval_vel_target={_fmt_num(d.get('eval_vel_target', 0.5))},")
    lines.append(f"        eval_push_vel={_fmt_num(d.get('eval_push_vel', 0.25))},")
    lines.append("    )")
    lines.append("")
    lines.append("")
    if "make_wheel_biped_spec" in old_src:
        lines.append("make_wheel_biped_spec = build_robot_spec")
    lines.append("ROBOT_SPEC = build_robot_spec()")
    if "WHEEL_BIPED_SPEC" in old_src:
        lines.append("WHEEL_BIPED_SPEC = ROBOT_SPEC")
    lines.append("")
    return "\n".join(lines)


def _render_sensors_py(robot_id: str, d: dict[str, Any]) -> str:
    items = d.get("items") or []
    cls_set: set[str] = {"SensorSpec"}
    body_lines: list[str] = []
    seen_names: set[str] = set()
    for it in items:
        stype = str(it.get("type") or "").lower()
        name = str(it.get("name") or "").strip()
        if not name:
            raise ValueError("传感器名称不能为空")
        if name in seen_names:
            raise ValueError(f"传感器名称重复：{name}")
        seen_names.add(name)
        if stype == "imu":
            cls_set.add("IMUSensorSpec")
            args = [f"name={name!r}"]
            if str(it.get("body_name") or "").strip():
                args.append(f"body_name={str(it['body_name']).strip()!r}")
            for k in ("gyro_noise_std", "attitude_noise_std", "accel_noise_std", "bias_rp_range", "bias_gyro_range"):
                v = float(it.get(k, 0.0))
                if v != 0.0 or k in ("gyro_noise_std", "attitude_noise_std"):
                    args.append(f"{k}={_fmt_num(v)}")
            body_lines.append(f"        IMUSensorSpec({', '.join(args)}),")
        elif stype == "encoder":
            cls_set.add("EncoderSensorSpec")
            args = [
                f"name={name!r}",
                f"pos_noise_std={_fmt_num(it.get('pos_noise_std', 0.0))}",
                f"vel_noise_std={_fmt_num(it.get('vel_noise_std', 0.0))}",
            ]
            if not bool(it.get("use_offsets", True)):
                args.append("use_offsets=False")
            body_lines.append(f"        EncoderSensorSpec({', '.join(args)}),")
        elif stype == "contact":
            cls_set.add("ContactSensorSpec")
            args = [f"name={name!r}"]
            pp = str(it.get("prim_path") or "/World/envs/env_.*/Robot/.*").strip()
            if pp and pp != "/World/envs/env_.*/Robot/.*":
                args.append(f"prim_path={pp!r}")
            thr = float(it.get("default_force_threshold", 1.0))
            if thr != 1.0:
                args.append(f"default_force_threshold={_fmt_num(thr)}")
            body_lines.append(f"        ContactSensorSpec({', '.join(args)}),")
        elif stype == "raycaster":
            cls_set.add("RayCasterSpec")
            sz = it.get("size") or [1.0, 0.8]
            off = it.get("offset") or [0.0, 0.0, 0.0]
            cl = it.get("clip_range") or [-2.0, 2.0]
            args = [
                f"name={name!r}",
                f"size=({_fmt_num(sz[0])}, {_fmt_num(sz[1])})",
                f"resolution={_fmt_num(it.get('resolution', 0.2))}",
                f"offset=({_fmt_num(off[0])}, {_fmt_num(off[1])}, {_fmt_num(off[2])})",
                f"yaw_aligned={bool(it.get('yaw_aligned', True))!r}",
                f"clip_range=({_fmt_num(cl[0])}, {_fmt_num(cl[1])})",
                f"noise_std={_fmt_num(it.get('noise_std', 0.0))}",
            ]
            body_lines.append(f"        RayCasterSpec({', '.join(args)}),")
        else:
            raise ValueError(f"暂不支持通过可视化保存自定义传感器类型 {stype!r}，请在 VS Code 中直接编辑 sensors.py")

    imp_list = ", ".join(sorted(cls_set))
    lines = [
        f'"""传感器固定入口 — {robot_id}。"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "from core.robot_spec import RobotSpec",
        f"from core.sensors import {imp_list}",
        "",
        "",
        "def build_sensors(cfg: Any, spec: RobotSpec) -> list[SensorSpec]:",
        f'    """返回 {robot_id} 的全部传感器配置。"""',
        "    return [",
        *body_lines,
        "    ]",
        "",
    ]
    return "\n".join(lines)


def _format_obs_term(t: dict[str, Any]) -> str:
    name = str(t.get("name") or "").strip()
    if not name:
        raise ValueError("观测项名称不能为空")
    kind = str(t.get("kind") or "source")
    if kind == "expr":
        expr = str(t.get("expr") or "").strip()
        if not expr:
            raise ValueError(f"自定义观测项 {name!r} 缺少表达式，请在 VS Code 中编辑 observations.py")
        # Validate expression syntax safely
        ast.parse(expr, mode="eval")
        src_arg = expr
    else:
        src_str = str(t.get("source") or "").strip()
        if not src_str:
            raise ValueError(f"观测项 {name!r} 缺少数据源 (source)")
        src_arg = repr(src_str)

    args = [repr(name), src_arg]
    grp = str(t.get("group") or "").strip()
    if grp:
        args.append(f"group={grp!r}")
    scale = t.get("scale", 1.0)
    if isinstance(scale, list):
        args.append(f"scale=[{', '.join(_fmt_num(x) for x in scale)}]")
    else:
        sf = float(scale)
        if abs(sf - 1.0) > 1e-9:
            args.append(f"scale={_fmt_num(sf)}")
    hist = int(t.get("history", 1))
    if hist < 1:
        raise ValueError(f"观测项 {name!r} 的 history 必须 >= 1")
    if hist != 1:
        args.append(f"history={hist}")
    clip = t.get("clip")
    if "clip" in t and clip is None:
        args.append("clip=None")
    elif clip is not None and clip != "":
        if isinstance(clip, list) and len(clip) == 2:
            c0, c1 = float(clip[0]), float(clip[1])
            if not (abs(c0 + 100.0) < 1e-6 and abs(c1 - 100.0) < 1e-6):
                args.append(f"clip=({_fmt_num(c0)}, {_fmt_num(c1)})")
        else:
            args.append(f"clip={_fmt_num(float(clip))}")
    nstd = float(t.get("noise_std", 0.0))
    if nstd != 0.0:
        args.append(f"noise_std={_fmt_num(nstd)}")
    unit = str(t.get("unit") or "").strip()
    if unit:
        args.append(f"unit={unit!r}")
    cnames = t.get("component_names") or []
    if isinstance(cnames, str):
        cnames = [x.strip() for x in cnames.split(",") if x.strip()]
    if cnames:
        cnames_t = tuple(str(x).strip() for x in cnames if str(x).strip())
        if cnames_t:
            args.append(f"component_names={cnames_t!r}")
    return f"        ObsTerm({', '.join(args)}),"


def _render_observations_py(robot_id: str, r_dir: Path, d: dict[str, Any]) -> str:
    pol = d.get("policy") or []
    if not pol:
        raise ValueError("Actor (policy) 观测列表至少需要 1 个观测项")
    separate = bool(d.get("separate_critic", False))
    cri = (d.get("critic") or []) if separate else pol
    if separate and not cri:
        raise ValueError("启用独立 Critic 时，Critic 观测列表不能为空")

    pol_noise = bool(d.get("policy_enable_noise", True))
    cri_noise = bool(d.get("critic_enable_noise", False))

    _, extra_imports, extra_defs = _extract_obs_ast_exprs(r_dir / "observations.py")
    lines = [
        f'"""观测固定入口 — {robot_id}。"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "import torch",
        "",
        "from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm",
        "from core.robot_spec import RobotSpec",
    ]
    if extra_imports:
        lines.append("")
        lines.extend(extra_imports)
    if extra_defs:
        lines.append("")
        lines.append("")
        lines.append("\n\n".join(extra_defs))

    lines.extend(
        [
            "",
            "",
            "def build_obs_pipeline(cfg: Any, spec: RobotSpec) -> ObsPipeline:",
            f'    """构建 {robot_id} 的 Actor / Critic 观测管道。"""',
            "    policy_terms = [",
            *[_format_obs_term(t) for t in pol],
            "    ]",
        ]
    )
    if separate:
        lines.extend(
            [
                "    critic_terms = [",
                *[_format_obs_term(t) for t in cri],
                "    ]",
            ]
        )
    else:
        lines.append("    critic_terms = list(policy_terms)")

    lines.extend(
        [
            "    return ObsPipeline(",
            "        {",
            f'            "policy": ObsGroup("policy", policy_terms, enable_noise={pol_noise!r}),',
            f'            "critic": ObsGroup("critic", critic_terms, enable_noise={cri_noise!r}),',
            "        }",
            "    )",
            "",
        ]
    )
    return "\n".join(lines)


def _render_control_py(robot_id: str, d: dict[str, Any]) -> str:
    groups = [g for g in (d.get("groups") or []) if bool(g.get("enabled", True))]
    if not groups:
        raise ValueError("至少需要启用 1 个受控关节组")

    delay_prob = max(0.0, min(1.0, float(d.get("delay_prob", 0.0))))
    max_speed_cutoff = bool(d.get("max_speed_cutoff", True))

    imports: set[str] = {"CompositeActionMapper", "CompositeController", "ControlPipeline"}
    mapper_lines: list[str] = []
    ctrl_lines: list[str] = []

    for g in groups:
        gname = str(g.get("group") or "").strip()
        if not gname:
            raise ValueError("关节组名称不能为空")
        m_type = str(g.get("mapper_type") or "PositionResidualMapper")
        m_scale = g.get("mapper_scale", 0.5)
        if m_type == "PositionResidualMapper":
            imports.add("PositionResidualMapper")
            mapper_lines.append(f"            PositionResidualMapper(group={gname!r}, scale={_fmt_scalar_or_list(m_scale, 0.5)}),")
        elif m_type in ("JointPositionMapper", "PositionTargetMapper"):
            imports.add("JointPositionMapper")
            mapper_lines.append(f"            JointPositionMapper(group={gname!r}, scale={_fmt_num(float(m_scale if not isinstance(m_scale, list) else m_scale[0]))}),")
        elif m_type == "VelocityTargetMapper":
            imports.add("VelocityTargetMapper")
            mapper_lines.append(f"            VelocityTargetMapper(group={gname!r}, scale={_fmt_num(float(m_scale if not isinstance(m_scale, list) else m_scale[0]))}),")
        elif m_type == "DirectTorqueMapper":
            imports.add("DirectTorqueMapper")
            mapper_lines.append(f"            DirectTorqueMapper(group={gname!r}, scale={_fmt_num(float(m_scale if not isinstance(m_scale, list) else m_scale[0]))}),")
        elif m_type == "PolarIKMapper":
            imports.add("PolarIKMapper")
            pol = g.get("polar") or {}
            ar = pol.get("angle_range") or [-0.6, 0.6]
            lr = pol.get("length_range") or [0.18, 0.36]
            mapper_lines.append(
                f"            PolarIKMapper(group={gname!r}, "
                f"angle_range=({_fmt_num(ar[0])}, {_fmt_num(ar[1])}), "
                f"length_range=({_fmt_num(lr[0])}, {_fmt_num(lr[1])}), "
                f"l1={_fmt_num(pol.get('l1', 0.2))}, l2={_fmt_num(pol.get('l2', 0.2))}, "
                f"knee_sign={_fmt_num(pol.get('knee_sign', -1.0))}),"
            )
        else:
            raise ValueError(f"不支持的动作映射类型：{m_type}")

        c_type = str(g.get("controller_type") or "PositionPD")
        if c_type == "PositionPD":
            imports.add("PositionPD")
            ctrl_lines.append(
                f"            PositionPD(group={gname!r}, kp={_fmt_scalar_or_list(g.get('kp', 40.0), 40.0)}, kd={_fmt_scalar_or_list(g.get('kd', 2.0), 2.0)}),"
            )
        elif c_type == "VelocityPI":
            imports.add("VelocityPI")
            ctrl_lines.append(
                f"            VelocityPI(group={gname!r}, kv={_fmt_scalar_or_list(g.get('kv', 1.5), 1.5)}, ki={_fmt_scalar_or_list(g.get('ki', 0.05), 0.05)}, "
                f"integral_limit={_fmt_num(g.get('integral_limit', 5.0))}),"
            )
        elif c_type == "TorquePassthrough":
            imports.add("TorquePassthrough")
            ctrl_lines.append(f"            TorquePassthrough(group={gname!r}),")
        else:
            raise ValueError(f"不支持的控制器类型：{c_type}")

    imp_block = ",\n    ".join(sorted(imports))
    lines = [
        f'"""控制器与动作映射固定入口 — {robot_id}。"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "from core.control_pipeline import (",
        f"    {imp_block},",
        ")",
        "from core.robot_spec import RobotSpec",
        "",
        "",
        "def build_control_pipeline(",
        "    cfg: Any,",
        "    spec: RobotSpec,",
        "    *,",
        '    control_mode: str = "default",',
        ") -> ControlPipeline:",
        f'    """构建 {robot_id} 的动作映射与底层执行器控制管道。"""',
        "    del control_mode",
        "    mapper = CompositeActionMapper(",
        "        [",
        *mapper_lines,
        "        ]",
        "    )",
        "    controller = CompositeController(",
        "        controllers=[",
        *ctrl_lines,
        "        ],",
        f"        delay_prob={_fmt_num(delay_prob)},",
        f"        max_speed_cutoff={max_speed_cutoff!r},",
        "    )",
        "    return ControlPipeline(",
        "        mapper=mapper,",
        "        controller=controller,",
        '        compile_fast=bool(getattr(cfg, "compile_control", False)),',
        "    )",
        "",
    ]
    return "\n".join(lines)


def _render_dr_py(robot_id: str, d: dict[str, Any]) -> str:
    imports: set[str] = {"DRPipeline"}
    term_lines: list[str] = []

    cg = d.get("control_gain") or {}
    if bool(cg.get("enabled")):
        imports.add("ControlGainDR")
        kp = cg.get("kp_range") or [0.85, 1.15]
        kd = cg.get("kd_range") or [0.85, 1.15]
        st = cg.get("strength_range") or [0.88, 1.12]
        term_lines.extend(
            [
                "            ControlGainDR(",
                f"                kp_range=({_fmt_num(kp[0])}, {_fmt_num(kp[1])}),",
                f"                kd_range=({_fmt_num(kd[0])}, {_fmt_num(kd[1])}),",
                f"                strength_range=({_fmt_num(st[0])}, {_fmt_num(st[1])}),",
                f"                delay_prob={_fmt_num(cg.get('delay_prob', 0.35))},",
                f"                scale_with_difficulty={bool(cg.get('scale_with_difficulty', True))!r},",
                "            ),",
            ]
        )

    pv = d.get("push_velocity") or {}
    if bool(pv.get("enabled")):
        imports.add("PushVelocityDR")
        term_lines.extend(
            [
                "            PushVelocityDR(",
                f"                interval_s={_fmt_num(pv.get('interval_s', 5.0))},",
                f"                max_vel_xy={_fmt_num(pv.get('max_vel_xy', 0.25))},",
                f"                max_vel_z={_fmt_num(pv.get('max_vel_z', 0.0))},",
                f"                scale_with_difficulty={bool(pv.get('scale_with_difficulty', True))!r},",
                "            ),",
            ]
        )

    sf = d.get("sustained_force") or {}
    if bool(sf.get("enabled")):
        imports.add("SustainedForceDR")
        term_lines.extend(
            [
                "            SustainedForceDR(",
                f"                interval_s={_fmt_num(sf.get('interval_s', 6.0))},",
                f"                duration_s={_fmt_num(sf.get('duration_s', 0.8))},",
                f"                max_force_xy={_fmt_num(sf.get('max_force_xy', 15.0))},",
                f"                max_force_z={_fmt_num(sf.get('max_force_z', 0.0))},",
                f"                scale_with_difficulty={bool(sf.get('scale_with_difficulty', True))!r},",
                "            ),",
            ]
        )

    mp = d.get("mass_payload") or {}
    if bool(mp.get("enabled")):
        imports.add("MassPayloadDR")
        mr = mp.get("mass_delta_range") or [-0.3, 0.3]
        term_lines.extend(
            [
                "            MassPayloadDR(",
                f"                body_pattern={str(mp.get('body_pattern') or 'base_link')!r},",
                f"                mass_delta_range=({_fmt_num(mr[0])}, {_fmt_num(mr[1])}),",
                f"                min_mass={_fmt_num(mp.get('min_mass', 0.1))},",
                f"                apply_once_at_init={bool(mp.get('apply_once_at_init', True))!r},",
                f"                randomize_every_n_resets={max(1, int(mp.get('randomize_every_n_resets', 1)))},",
                "            ),",
            ]
        )

    fr = d.get("friction") or {}
    if bool(fr.get("enabled")):
        imports.add("FrictionDR")
        sr = fr.get("static_range") or [0.5, 1.2]
        dr = fr.get("dynamic_range") or [0.4, 1.0]
        term_lines.extend(
            [
                "            FrictionDR(",
                f"                static_range=({_fmt_num(sr[0])}, {_fmt_num(sr[1])}),",
                f"                dynamic_range=({_fmt_num(dr[0])}, {_fmt_num(dr[1])}),",
                f"                apply_once_at_init={bool(fr.get('apply_once_at_init', True))!r},",
                f"                randomize_every_n_resets={max(1, int(fr.get('randomize_every_n_resets', 1)))},",
                "            ),",
            ]
        )

    imp_block = ",\n    ".join(sorted(imports))
    lines = [
        f'"""域随机化（DR）固定入口 — {robot_id}。',
        "",
        "机制集中在此定义，具体是否开启及整体强度由每门课程 `config.py` 的 `enable_dr` 与 `dr_scale` 驱动。",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "from core.dr_pipeline import (",
        f"    {imp_block},",
        ")",
        "from core.robot_spec import RobotSpec",
        "",
        "",
        "def build_dr_pipeline(cfg: Any, spec: RobotSpec) -> DRPipeline | None:",
        '    """当课程启用 `enable_dr=True` 时构建 DRPipeline；关闭时返回 None。"""',
        '    if not bool(getattr(cfg, "enable_dr", False)):',
        "        return None",
        '    scale = max(0.0, float(getattr(cfg, "dr_scale", 1.0)))',
        "    if scale <= 0.0:",
        "        return None",
        "    return DRPipeline(",
        "        terms=[",
        *term_lines,
        "        ],",
        "        enabled=True,",
        "        difficulty=min(1.0, scale),",
        "    )",
        "",
    ]
    return "\n".join(lines)


def write_robot_visual_config(
    section: str,
    data: dict[str, Any],
    robot_id: str | None = None,
) -> dict[str, Any]:
    sec = str(section or "").strip().lower()
    if sec not in ("spec", "sensors", "observations", "control", "dr"):
        raise ValueError(f"不支持的配置分区：{section!r}")
    if not isinstance(data, dict):
        raise ValueError("data 必须为 JSON 对象")

    rid = _resolve_robot_id(robot_id)
    r_dir = _robot_dir(rid)
    target = r_dir / f"{sec}.py"
    old_src = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""

    if sec == "spec":
        new_src = _render_spec_py(rid, r_dir, data, old_src)
    elif sec == "sensors":
        new_src = _render_sensors_py(rid, data)
    elif sec == "observations":
        new_src = _render_observations_py(rid, r_dir, data)
    elif sec == "control":
        new_src = _render_control_py(rid, data)
    else:
        new_src = _render_dr_py(rid, data)

    rel_path = f"robots/{rid}/{sec}.py"
    # 1. Strict Python compile check before touching disk
    compile(new_src, rel_path, "exec")

    # 2. Atomic write with automatic rollback if live import/smoke fails
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(new_src, encoding="utf-8", newline="\n")
    os.replace(tmp, target)

    try:
        refreshed = read_robot_visual_config(rid, strict_obs=(sec == "observations"))
    except Exception as exc:
        # Roll back atomically to previous known-good source
        if old_src:
            rb = target.with_name(f".{target.name}.rb.{os.getpid()}.tmp")
            rb.write_text(old_src, encoding="utf-8", newline="\n")
            os.replace(rb, target)
        raise ValueError(f"保存 {rel_path} 后校验失败（已自动回滚原文件）：{exc}") from None

    return {
        "ok": True,
        "saved_section": sec,
        "saved_file": rel_path,
        "config": refreshed,
    }
