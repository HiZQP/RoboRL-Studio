"""First-Time Robot Import & Onboarding Engine for RL-Lab v3 (1 Docker = 1 Robot).

Provides:
  - inspect_asset(path): parses .urdf, .usd/.usda/.usdc, .zip (zip-slip protected), and .xml (MJCF)
  - convert_urdf_to_usd(urdf_path, out_usd_path): runs Isaac Lab UrdfConverter in an isolated subprocess
  - generate_robot_scaffold(spec_payload): copies/converts assets, generates robots/<id>/spec.py
    and experiments/<id>_baseline.py, validates syntax, and optionally activates the robot
  - activate_robot(robot_id): atomically updates active_robot.py
  - onboarding_status(): returns initialization state, active robot, and available robots
"""

from __future__ import annotations

import argparse
import importlib
import json
import keyword
import math
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

RESEARCH_DIR = Path(__file__).resolve().parent
ROBOTS_DIR = RESEARCH_DIR / "robots"
EXPERIMENTS_DIR = RESEARCH_DIR / "experiments"
ACTIVE_ROBOT_FILE = RESEARCH_DIR / "active_robot.py"

ROBOT_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}$")
GROUP_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
SUPPORTED_ASSET_EXTS = {".urdf", ".usd", ".usda", ".usdc", ".zip", ".xml"}
USD_EXTS = {".usd", ".usda", ".usdc"}

_WHEEL_RE = re.compile(r"wheel|tire|roller|caster", re.IGNORECASE)
_LEG_RE = re.compile(r"leg|hip|knee|thigh|shin|calf|ankle|foot|abad|hfe|kfe", re.IGNORECASE)
_ARM_RE = re.compile(r"arm|turret|gimbal|shoulder|elbow|wrist|gripper|head|neck|waist|pan|tilt", re.IGNORECASE)
_CART_RE = re.compile(r"cart|slider|rail", re.IGNORECASE)
_POLE_PASSIVE_RE = re.compile(r"pole|pendulum|passive|free", re.IGNORECASE)
_FIXED_BASE_LINK_RE = re.compile(r"rail|world|ground|pedestal|mount|table|stand|fixed|track|gantry", re.IGNORECASE)
_SUPPORT_LINK_RE = re.compile(r"wheel|foot|sole|toe|tire|caster", re.IGNORECASE)
_ILLEGAL_LINK_RE = re.compile(
    r"base|torso|body|chassis|trunk|pelvis|thigh|shin|upper_leg|lower_leg|arm|turret|head|link_0",
    re.IGNORECASE,
)
_BASE_LINK_RE = re.compile(r"base|chassis|trunk|torso|pelvis|body|rail|pedestal", re.IGNORECASE)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sanitize_robot_id(raw: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").lower()).strip("_")
    if not s or not s[0].isalpha():
        s = f"robot_{s}" if s else "custom_robot"
    s = s[:32].rstrip("_")
    if len(s) < 2:
        s = (s + "_bot")[:32]
    if keyword.iskeyword(s):
        s = f"{s}_bot"
    return s


def _safe_float(val: Any, default: float) -> float:
    if val is None:
        return float(default)
    try:
        f = float(val)
        return f if math.isfinite(f) else float(default)
    except Exception:
        return float(default)


def _classify_joint(name: str, jtype: str, effort: float | None = None) -> tuple[str, dict[str, Any]]:
    jt = (jtype or "").lower()
    if (effort is not None and effort <= 0.0) or _POLE_PASSIVE_RE.search(name):
        gname = "pole" if re.search(r"pole|pendulum", name, re.IGNORECASE) else "passive"
        return gname, {"control_mode": "passive"}
    if _WHEEL_RE.search(name) or "continuous" in jt:
        return "wheels", {"control_mode": "velocity_pi", "kv": 1.8, "ki": 0.05}
    if _LEG_RE.search(name):
        return "legs", {"control_mode": "position_pd", "kp": 65.0, "kd": 3.5}
    if _ARM_RE.search(name):
        return "arm", {"control_mode": "position_pd", "kp": 35.0, "kd": 2.0}
    if _CART_RE.search(name) or "prismatic" in jt:
        return "cart", {"control_mode": "direct_torque"}
    return "joints", {"control_mode": "position_pd", "kp": 40.0, "kd": 2.0}


def _build_suggestions(
    joints: list[dict[str, Any]],
    links: list[str],
    root_link: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], str, float, bool]:
    suggested_groups: dict[str, dict[str, Any]] = {}
    for j in joints:
        gname, gdefaults = _classify_joint(j["name"], j.get("type", "revolute"), j.get("effort"))
        j["suggested_group"] = gname
        if gname not in suggested_groups:
            suggested_groups[gname] = {
                "name": gname,
                "control_mode": gdefaults["control_mode"],
                "kp": gdefaults.get("kp", 40.0),
                "kd": gdefaults.get("kd", 2.0),
                "kv": gdefaults.get("kv", 1.8),
                "ki": gdefaults.get("ki", 0.05),
                "joints": [],
            }
        suggested_groups[gname]["joints"].append(j["name"])

    base_body = root_link or ""
    if not base_body:
        for lk in links:
            if _BASE_LINK_RE.search(lk):
                base_body = lk
                break
    if not base_body and links:
        base_body = links[0]

    first_is_prismatic = bool(joints and str(joints[0].get("type", "")).lower() == "prismatic")
    has_passive = any(g.get("control_mode") == "passive" for g in suggested_groups.values())
    has_locomotion = "legs" in suggested_groups or "wheels" in suggested_groups
    suggested_fix_root_link = bool(
        (base_body and _FIXED_BASE_LINK_RE.search(base_body))
        or first_is_prismatic
        or (has_passive and not has_locomotion)
    )

    support = [lk for lk in links if _SUPPORT_LINK_RE.search(lk)]
    support_set = set(support)
    if suggested_fix_root_link and not support:
        illegal: list[str] = []
    else:
        illegal = [
            lk
            for lk in links
            if lk not in support_set
            and _ILLEGAL_LINK_RE.search(lk)
            and not (suggested_fix_root_link and lk == base_body)
        ]
        if not illegal and root_link and root_link not in support_set and not suggested_fix_root_link:
            illegal = [root_link]

    if suggested_fix_root_link:
        spawn_z = 1.0 if (first_is_prismatic or has_passive or (base_body and re.search(r"rail|track|gantry", base_body, re.IGNORECASE))) else 0.0
    else:
        spawn_z = 0.56 if has_locomotion else 0.40
    return suggested_groups, {"support": support, "illegal": illegal}, base_body, spawn_z, suggested_fix_root_link


def _detect_xml_kind(xml_path: Path) -> str:
    try:
        head = xml_path.read_text(encoding="utf-8", errors="ignore")[:4096]
    except Exception:
        return "unknown"
    if "<robot" in head:
        return "urdf"
    if "<mujoco" in head:
        return "mjcf"
    return "xml"


def _find_sibling_mjcf(asset_path: Path) -> str | None:
    parent = asset_path.parent
    for cand in sorted(parent.glob("*.xml")):
        if cand.resolve() == asset_path.resolve():
            continue
        if _detect_xml_kind(cand) == "mjcf":
            return str(cand)
    return None


def _inspect_urdf(urdf_path: Path) -> dict[str, Any]:
    warnings: list[str] = []
    tree = ET.parse(str(urdf_path))
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root element in URDF, found <{root.tag}>")

    robot_name = root.attrib.get("name") or urdf_path.stem
    links: list[str] = []
    mesh_refs: list[str] = []
    for link_el in root.findall("link"):
        lname = link_el.attrib.get("name", "").strip()
        if lname:
            links.append(lname)
        for mesh_el in link_el.findall(".//mesh"):
            fn = mesh_el.attrib.get("filename", "").strip()
            if fn:
                mesh_refs.append(fn)
                if fn.startswith("package://"):
                    warnings.append(f"Mesh uses ROS package URI (may need relative path or zip): {fn}")
                else:
                    resolved = (urdf_path.parent / fn).resolve()
                    if not resolved.exists():
                        warnings.append(f"Referenced mesh not found on disk: {fn}")

    child_links: set[str] = set()
    link_edges: list[tuple[str, str, tuple[float, float, float]]] = []
    joints: list[dict[str, Any]] = []
    for j_el in root.findall("joint"):
        jname = j_el.attrib.get("name", "").strip()
        jtype = j_el.attrib.get("type", "fixed").strip().lower()
        parent_el = j_el.find("parent")
        child_el = j_el.find("child")
        parent_name = parent_el.attrib.get("link", "") if parent_el is not None else ""
        child_name = child_el.attrib.get("link", "") if child_el is not None else ""
        if child_name:
            child_links.add(child_name)
        orig_el = j_el.find("origin")
        xyz_raw = orig_el.attrib.get("xyz", "0 0 0") if orig_el is not None else "0 0 0"
        try:
            xyz_parts = [float(v) for v in xyz_raw.split()[:3]]
            xyz = (
                xyz_parts[0] if len(xyz_parts) > 0 else 0.0,
                xyz_parts[1] if len(xyz_parts) > 1 else 0.0,
                xyz_parts[2] if len(xyz_parts) > 2 else 0.0,
            )
        except Exception:
            xyz = (0.0, 0.0, 0.0)
        if parent_name and child_name:
            link_edges.append((parent_name, child_name, xyz))
        if not jname or jtype == "fixed":
            continue

        axis_el = j_el.find("axis")
        axis_raw = axis_el.attrib.get("xyz", "0 1 0") if axis_el is not None else "0 1 0"
        try:
            axis = [float(x) for x in axis_raw.split()[:3]]
            if len(axis) != 3:
                axis = [0.0, 1.0, 0.0]
        except Exception:
            axis = [0.0, 1.0, 0.0]

        lim_el = j_el.find("limit")
        unlimited = jtype == "continuous"
        if unlimited:
            lower, upper = -1e6, 1e6
            effort = _safe_float(lim_el.attrib.get("effort") if lim_el is not None else None, 25.0)
            velocity = _safe_float(lim_el.attrib.get("velocity") if lim_el is not None else None, 30.0)
        elif lim_el is not None:
            lower = _safe_float(lim_el.attrib.get("lower"), -math.pi)
            upper = _safe_float(lim_el.attrib.get("upper"), math.pi)
            effort = _safe_float(lim_el.attrib.get("effort"), 60.0)
            velocity = _safe_float(lim_el.attrib.get("velocity"), 15.0)
        else:
            lower, upper, effort, velocity = -math.pi, math.pi, 40.0, 15.0
            warnings.append(f"Joint '{jname}' missing <limit>; using default bounds [-pi, pi], effort=40, vel=15.")

        if lower > upper:
            lower, upper = upper, lower
        default_pos = 0.0 if (lower <= 0.0 <= upper) else round(0.5 * (lower + upper), 4)

        joints.append(
            {
                "name": jname,
                "type": jtype,
                "lower": round(lower, 6),
                "upper": round(upper, 6),
                "unlimited": unlimited,
                "effort": round(max(effort, 0.0), 4),
                "velocity": round(max(velocity, 0.1), 4),
                "offset": 0.0,
                "default_pos": round(default_pos, 4),
                "axis": axis,
                "parent": parent_name,
                "child": child_name,
            }
        )

    root_candidates = [lk for lk in links if lk not in child_links]
    root_link = root_candidates[0] if root_candidates else (links[0] if links else None)
    suggested_groups, suggested_contacts, base_body, spawn_z, fix_root = _build_suggestions(joints, links, root_link)

    # Accumulate relative link positions from root_link along URDF kinematic tree to infer support_footprint_xy
    link_pos: dict[str, tuple[float, float, float]] = {}
    if root_link:
        link_pos[root_link] = (0.0, 0.0, 0.0)
        adj: dict[str, list[tuple[str, tuple[float, float, float]]]] = {}
        for p_l, c_l, xyz in link_edges:
            adj.setdefault(p_l, []).append((c_l, xyz))
        queue = [root_link]
        while queue:
            cur = queue.pop(0)
            cx, cy, cz = link_pos[cur]
            for nxt, (dx, dy, dz) in adj.get(cur, []):
                if nxt not in link_pos:
                    link_pos[nxt] = (cx + dx, cy + dy, cz + dz)
                    queue.append(nxt)

    footprint_xy: list[list[float]] = []
    seen_fp: set[tuple[float, float]] = set()
    for s_lk in suggested_contacts.get("support", []):
        if s_lk in link_pos:
            fx = round(link_pos[s_lk][0], 4)
            fy = round(link_pos[s_lk][1], 4)
            if (fx, fy) not in seen_fp:
                seen_fp.add((fx, fy))
                footprint_xy.append([fx, fy])

    if not joints:
        warnings.append("No actuated (non-fixed) joints detected in URDF.")

    return {
        "ok": True,
        "asset_path": str(urdf_path),
        "asset_type": "urdf",
        "robot_name": robot_name,
        "suggested_robot_id": _sanitize_robot_id(robot_name),
        "mjcf_path": _find_sibling_mjcf(urdf_path),
        "joints": joints,
        "links": links,
        "mesh_refs": mesh_refs,
        "num_joints": len(joints),
        "num_links": len(links),
        "base_body_name": base_body,
        "suggested_spawn_z": spawn_z,
        "suggested_nominal_height": round(spawn_z, 4),
        "suggested_support_footprint_xy": footprint_xy,
        "suggested_fix_root_link": fix_root,
        "suggested_sensors": {
            "imu": not fix_root,
            "encoder": True,
            "contact": bool(suggested_contacts["support"] or suggested_contacts["illegal"]),
            "raycaster": False,
        },
        "suggested_groups": suggested_groups,
        "suggested_contacts": suggested_contacts,
        "warnings": warnings,
    }


def _inspect_usd_asset(usd_path: Path) -> dict[str, Any]:
    from core.robot_spec import inspect_usd

    raw = inspect_usd(usd_path)
    warnings = list(raw.get("warnings", []))
    links = list(raw.get("body_names", []))
    root_link = None
    for b in raw.get("bodies", []):
        if isinstance(b, dict) and b.get("has_articulation_root"):
            root_link = b.get("name")
            break

    joints: list[dict[str, Any]] = []
    for j in raw.get("joints", []):
        if not isinstance(j, dict):
            continue
        jname = str(j.get("name", "")).strip()
        jtype_raw = str(j.get("type", "PhysicsRevoluteJoint"))
        if not jname or "fixed" in jtype_raw.lower():
            continue
        jtype = "prismatic" if "prismatic" in jtype_raw.lower() else "revolute"
        lo_raw = j.get("lower_limit")
        hi_raw = j.get("upper_limit")
        unlimited = lo_raw is None or hi_raw is None or (abs(_safe_float(lo_raw, 0.0)) > 1e5)
        if unlimited:
            jtype = "continuous" if jtype == "revolute" else jtype
            lower, upper = -1e6, 1e6
        else:
            lower = _safe_float(lo_raw, -math.pi)
            upper = _safe_float(hi_raw, math.pi)
            if lower > upper:
                lower, upper = upper, lower
        effort = _safe_float(j.get("max_force"), 60.0 if jtype != "continuous" else 25.0)
        if effort <= 0.0 or effort > 1e5:
            effort = 25.0 if jtype == "continuous" else 60.0
        velocity = _safe_float(j.get("max_velocity"), 30.0 if jtype == "continuous" else 15.0)
        if velocity <= 0.0 or velocity > 1e5:
            velocity = 30.0 if jtype == "continuous" else 15.0
        default_pos = 0.0 if (lower <= 0.0 <= upper) else round(0.5 * (lower + upper), 4)

        b0 = str(j.get("body0", "")).rsplit("/", 1)[-1]
        b1 = str(j.get("body1", "")).rsplit("/", 1)[-1]
        axis_map = {"X": [1.0, 0.0, 0.0], "Y": [0.0, 1.0, 0.0], "Z": [0.0, 0.0, 1.0]}
        axis = axis_map.get(str(j.get("axis", "Y")).upper(), [0.0, 1.0, 0.0])

        joints.append(
            {
                "name": jname,
                "type": jtype,
                "lower": round(lower, 6),
                "upper": round(upper, 6),
                "unlimited": unlimited,
                "effort": round(effort, 4),
                "velocity": round(velocity, 4),
                "offset": 0.0,
                "default_pos": round(default_pos, 4),
                "axis": axis,
                "parent": b0,
                "child": b1,
            }
        )

    robot_name = str(raw.get("name") or usd_path.stem)
    suggested_groups, suggested_contacts, base_body, spawn_z, fix_root = _build_suggestions(joints, links, root_link)
    return {
        "ok": True,
        "asset_path": str(usd_path),
        "asset_type": "usd",
        "robot_name": robot_name,
        "suggested_robot_id": _sanitize_robot_id(robot_name),
        "mjcf_path": _find_sibling_mjcf(usd_path),
        "joints": joints,
        "links": links,
        "mesh_refs": [],
        "num_joints": len(joints),
        "num_links": len(links),
        "base_body_name": base_body,
        "suggested_spawn_z": spawn_z,
        "suggested_fix_root_link": fix_root,
        "suggested_sensors": {
            "imu": not fix_root,
            "encoder": True,
            "contact": bool(suggested_contacts["support"] or suggested_contacts["illegal"]),
            "raycaster": False,
        },
        "suggested_groups": suggested_groups,
        "suggested_contacts": suggested_contacts,
        "warnings": warnings,
    }


def _inspect_mjcf(mjcf_path: Path) -> dict[str, Any]:
    tree = ET.parse(str(mjcf_path))
    root = tree.getroot()
    if root.tag != "mujoco":
        raise ValueError(f"Expected <mujoco> root element in MJCF XML, found <{root.tag}>")

    robot_name = root.attrib.get("model") or mjcf_path.stem
    links: list[str] = []
    joints: list[dict[str, Any]] = []

    def _walk_body(el: ET.Element, parent_name: str) -> None:
        bname = el.attrib.get("name", "").strip()
        if bname:
            links.append(bname)
        for j_el in el.findall("joint"):
            jname = j_el.attrib.get("name", "").strip()
            jtype = j_el.attrib.get("type", "hinge").strip().lower()
            if not jname or jtype == "free":
                continue
            limited = j_el.attrib.get("limited", "false").lower() == "true"
            rng = j_el.attrib.get("range", "")
            if limited and rng:
                parts = rng.split()
                lower = _safe_float(parts[0], -math.pi)
                upper = _safe_float(parts[1] if len(parts) > 1 else None, math.pi)
            else:
                lower, upper = -1e6, 1e6
            mapped_type = "prismatic" if jtype == "slide" else ("continuous" if not limited else "revolute")
            axis_raw = j_el.attrib.get("axis", "0 1 0").split()
            axis = [_safe_float(axis_raw[i] if i < len(axis_raw) else 0.0, 0.0) for i in range(3)]
            default_pos = 0.0 if (lower <= 0.0 <= upper) else round(0.5 * (lower + upper), 4)
            joints.append(
                {
                    "name": jname,
                    "type": mapped_type,
                    "lower": round(lower, 6),
                    "upper": round(upper, 6),
                    "unlimited": not limited,
                    "effort": 25.0 if not limited else 60.0,
                    "velocity": 30.0 if not limited else 15.0,
                    "offset": 0.0,
                    "default_pos": round(default_pos, 4),
                    "axis": axis,
                    "parent": parent_name,
                    "child": bname,
                }
            )
        for child_b in el.findall("body"):
            _walk_body(child_b, bname or parent_name)

    wb = root.find("worldbody")
    if wb is not None:
        for top_b in wb.findall("body"):
            _walk_body(top_b, "world")

    root_link = links[0] if links else None
    suggested_groups, suggested_contacts, base_body, spawn_z, fix_root = _build_suggestions(joints, links, root_link)
    warnings = [
        "MJCF (.xml) parsed for inspection & Sim2Sim; Isaac Lab physics training requires a .urdf or .usd model."
    ]
    return {
        "ok": True,
        "asset_path": str(mjcf_path),
        "asset_type": "mjcf",
        "robot_name": robot_name,
        "suggested_robot_id": _sanitize_robot_id(robot_name),
        "mjcf_path": str(mjcf_path),
        "joints": joints,
        "links": links,
        "mesh_refs": [],
        "num_joints": len(joints),
        "num_links": len(links),
        "base_body_name": base_body,
        "suggested_spawn_z": spawn_z,
        "suggested_fix_root_link": fix_root,
        "suggested_sensors": {
            "imu": not fix_root,
            "encoder": True,
            "contact": bool(suggested_contacts["support"] or suggested_contacts["illegal"]),
            "raycaster": False,
        },
        "suggested_groups": suggested_groups,
        "suggested_contacts": suggested_contacts,
        "warnings": warnings,
    }


def _safe_extract_zip(zip_path: Path, dst_dir: Path) -> list[Path]:
    dst_root = dst_dir.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        for info in zf.infolist():
            member = info.filename
            if not member or member.startswith("__MACOSX/"):
                continue
            rel = Path(member)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe zip entry rejected (zip-slip): {member}")
            target = (dst_root / rel).resolve()
            if not str(target).startswith(str(dst_root) + os.sep) and target != dst_root:
                raise ValueError(f"Unsafe zip target rejected: {member}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, open(target, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted.append(target)
    return extracted


def _inspect_zip(zip_path: Path) -> dict[str, Any]:
    out_dir = zip_path.parent / f"{zip_path.stem}_unpacked"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    files = _safe_extract_zip(zip_path, out_dir)

    urdfs = [f for f in files if f.suffix.lower() == ".urdf"]
    usds = [
        f
        for f in files
        if f.suffix.lower() in USD_EXTS
        and "configuration" not in [p.lower() for p in f.relative_to(out_dir).parts]
    ]
    mjcfs = [f for f in files if f.suffix.lower() == ".xml" and _detect_xml_kind(f) == "mjcf"]
    urdf_xmls = [f for f in files if f.suffix.lower() == ".xml" and _detect_xml_kind(f) == "urdf"]
    urdfs.extend(urdf_xmls)

    urdfs.sort(key=lambda p: (len(p.parts), p.name))
    usds.sort(key=lambda p: (len(p.parts), p.name))
    mjcfs.sort(key=lambda p: (len(p.parts), p.name))

    if urdfs:
        res = _inspect_urdf(urdfs[0])
    elif usds:
        res = _inspect_usd_asset(usds[0])
    elif mjcfs:
        res = _inspect_mjcf(mjcfs[0])
    else:
        raise ValueError("ZIP archive contains no .urdf, .usd/.usda/.usdc, or MJCF .xml file")

    if mjcfs and not res.get("mjcf_path"):
        res["mjcf_path"] = str(mjcfs[0])
    res["source_zip"] = str(zip_path)
    res["extracted_dir"] = str(out_dir)
    res["extracted_files_count"] = len(files)
    return res


def inspect_asset(path: str | Path) -> dict[str, Any]:
    """Inspect a .urdf, .usd/.usda/.usdc, .zip, or MJCF .xml robot asset."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Asset file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".zip":
        return _inspect_zip(p)
    if ext == ".urdf":
        return _inspect_urdf(p)
    if ext in USD_EXTS:
        return _inspect_usd_asset(p)
    if ext == ".xml":
        kind = _detect_xml_kind(p)
        if kind == "urdf":
            return _inspect_urdf(p)
        if kind == "mjcf":
            return _inspect_mjcf(p)
        raise ValueError(f"Unrecognized XML root in {p.name}; expected <robot> (URDF) or <mujoco> (MJCF)")
    raise ValueError(f"Unsupported asset extension '{ext}'. Supported: {sorted(SUPPORTED_ASSET_EXTS)}")


def _convert_urdf_inprocess(urdf_path: Path, out_usd_path: Path, fix_base: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher({"headless": True})
    sim_app = app_launcher.app
    try:
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

        out_usd_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = UrdfConverterCfg(
            asset_path=str(urdf_path),
            usd_dir=str(out_usd_path.parent),
            usd_file_name=out_usd_path.name,
            force_usd_conversion=True,
            make_instanceable=True,
            fix_base=bool(fix_base),
            merge_fixed_joints=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="none",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
        )
        converter = UrdfConverter(cfg)
        result = {
            "ok": True,
            "urdf_path": str(urdf_path),
            "usd_path": str(converter.usd_path),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print(json.dumps(result), flush=True)
        return result
    finally:
        sim_app.close()


def convert_urdf_to_usd(
    urdf_path: str | Path,
    out_usd_path: str | Path,
    *,
    fix_base: bool = False,
    timeout: int = 160,
) -> dict[str, Any]:
    """Convert URDF + sibling meshes to a PhysX-ready USD via Isaac Lab UrdfConverter subprocess."""
    src = Path(urdf_path).resolve()
    dst = Path(out_usd_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"URDF not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{RESEARCH_DIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_convert-urdf",
        str(src),
        "--_out-usd",
        str(dst),
    ]
    if fix_base:
        cmd.append("--_fix-base")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    if not dst.exists():
        tail = (proc.stderr or proc.stdout or "").strip()[-1200:]
        raise RuntimeError(f"UrdfConverter failed (rc={proc.returncode}): {tail}")

    # Parse final JSON line if present (sim_app.close() may flush warnings around stdout)
    parsed: dict[str, Any] = {}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                break
            except Exception:
                pass
    return {
        "ok": True,
        "urdf_path": str(src),
        "usd_path": str(dst),
        "elapsed_s": parsed.get("elapsed_s", round(time.perf_counter() - t0, 2)),
    }


def generate_mjcf_from_urdf(
    urdf_path: str | Path,
    out_mjcf_path: str | Path,
    *,
    robot_id: str,
    sim_dt: float = 0.002,
    spawn_z: float = 0.56,
    fix_root_link: bool = False,
    joint_groups: list[dict[str, Any]] | None = None,
) -> Path | None:
    """Auto-generate a visual+physics MuJoCo 3.3.7 MJCF (.xml) from a URDF for 3D video & Sim2Sim."""
    import mujoco

    src = Path(urdf_path).resolve()
    dst = Path(out_mjcf_path).resolve()
    if not src.exists():
        return None
    try:
        urdf_root = ET.fromstring(src.read_text(encoding="utf-8"))
        # Preserve visuals & non-static links during MuJoCo URDF import
        mj_el = urdf_root.find("mujoco")
        if mj_el is None:
            mj_el = ET.Element("mujoco")
            urdf_root.insert(0, mj_el)
        comp = mj_el.find("compiler")
        if comp is None:
            comp = ET.SubElement(mj_el, "compiler")
        comp.attrib.setdefault("discardvisual", "false")
        comp.attrib.setdefault("fusestatic", "false")
        comp.attrib.setdefault("balanceinertia", "true")

        tmp_urdf = src.parent / f"._{robot_id}_mj_tmp.urdf"
        tmp_raw = dst.parent / f"._{robot_id}_mj_raw.xml"
        try:
            tmp_urdf.write_text(ET.tostring(urdf_root, encoding="unicode"), encoding="utf-8")
            model = mujoco.MjModel.from_xml_path(str(tmp_urdf))
            mujoco.mj_saveLastXML(str(tmp_raw), model)
            mj_tree = ET.parse(str(tmp_raw))
        finally:
            if tmp_urdf.exists():
                tmp_urdf.unlink()
            if tmp_raw.exists():
                tmp_raw.unlink()

        root = mj_tree.getroot()
        root.attrib["model"] = robot_id

        # Option & visual settings (offscreen 960x540 + pleasant lighting)
        opt = root.find("option")
        if opt is None:
            opt = ET.Element("option")
            root.insert(0, opt)
        opt.attrib["timestep"] = str(float(sim_dt))
        opt.attrib["gravity"] = "0 0 -9.81"
        opt.attrib["integrator"] = "implicitfast"

        vis = root.find("visual")
        if vis is None:
            vis = ET.Element("visual")
            root.insert(1, vis)
        if vis.find("headlight") is None:
            ET.SubElement(vis, "headlight", {"diffuse": "0.72 0.72 0.75", "ambient": "0.38 0.38 0.40", "specular": "0.2 0.2 0.2"})
        if vis.find("global") is None:
            ET.SubElement(vis, "global", {"offwidth": "960", "offheight": "540"})

        asset = root.find("asset")
        if asset is None:
            asset = ET.Element("asset")
            root.insert(2, asset)
        if not any(t.attrib.get("name") == "grid" for t in asset.findall("texture")):
            ET.SubElement(
                asset,
                "texture",
                {"name": "grid", "type": "2d", "builtin": "checker", "rgb1": "0.14 0.17 0.22", "rgb2": "0.20 0.24 0.30", "width": "512", "height": "512"},
            )
        if not any(m.attrib.get("name") == "floor_mat" for m in asset.findall("material")):
            ET.SubElement(asset, "material", {"name": "floor_mat", "texture": "grid", "texrepeat": "24 24", "reflectance": "0.12"})

        wb = root.find("worldbody")
        if wb is not None:
            existing_children = list(wb)
            top_bodies = wb.findall("body")
            top_geoms = wb.findall("geom")
            if fix_root_link:
                # Elevate entire fixed-base assembly (rail geoms + child bodies) together to spawn_z
                wrapper = ET.Element("body", {"name": f"{robot_id}_mount", "pos": f"0 0 {float(spawn_z):.4f}"})
                for ch in existing_children:
                    wb.remove(ch)
                    wrapper.append(ch)
                wb.append(wrapper)
            elif len(top_bodies) == 1 and not top_geoms:
                root_b = top_bodies[0]
                root_b.attrib["pos"] = f"0 0 {float(spawn_z):.4f}"
                if root_b.find("freejoint") is None:
                    root_b.insert(0, ET.Element("freejoint", {"name": "root_free"}))
            else:
                wrapper = ET.Element("body", {"name": f"{robot_id}_base", "pos": f"0 0 {float(spawn_z):.4f}"})
                wrapper.append(ET.Element("freejoint", {"name": "root_free"}))
                if not any(ch.tag == "inertial" for ch in existing_children):
                    wrapper.append(ET.Element("inertial", {"pos": "0 0 0", "mass": "5.0", "diaginertia": "0.1 0.1 0.1"}))
                for ch in existing_children:
                    wb.remove(ch)
                    wrapper.append(ch)
                wb.append(wrapper)

            # Prepend lights + checker floor plane
            wb.insert(0, ET.Element("geom", {"name": "floor", "type": "plane", "size": "40 40 0.1", "material": "floor_mat", "friction": "1.1 0.005 0.0001"}))
            wb.insert(0, ET.Element("light", {"pos": "-2 3 4", "dir": "0.3 -0.5 -0.8", "diffuse": "0.45 0.48 0.52"}))
            wb.insert(0, ET.Element("light", {"pos": "2 -3 5", "dir": "-0.3 0.5 -0.8", "diffuse": "0.9 0.9 0.9"}))

        # Add motor actuators for every actuated (non-passive) joint
        if joint_groups:
            act_el = root.find("actuator")
            if act_el is None:
                act_el = ET.SubElement(root, "actuator")
            existing_acts = {m.attrib.get("joint") for m in act_el.findall("motor")}
            for g in joint_groups:
                if g.get("control_mode") == "passive":
                    continue
                for j in g.get("joints", []):
                    jn = str(j["name"])
                    if jn in existing_acts:
                        continue
                    lim = max(_safe_float(j.get("max_torque", j.get("effort")), 50.0), 1.0)
                    ET.SubElement(act_el, "motor", {"name": f"{jn}_act", "joint": jn, "ctrlrange": f"{-lim:.2f} {lim:.2f}"})

        ET.indent(mj_tree, space="  ")
        xml_str = ET.tostring(root, encoding="unicode")
        _atomic_write_text(dst, xml_str)
        # Verify MuJoCo loads the generated MJCF cleanly
        mujoco.MjModel.from_xml_path(str(dst))
        return dst
    except Exception:
        if dst.exists():
            try:
                dst.unlink()
            except Exception:
                pass
        return None


def _copy_asset_tree(src_file: Path, dst_assets_dir: Path) -> Path:
    """Copy asset file and sibling mesh/configuration/texture folders into dst_assets_dir."""
    dst_assets_dir.mkdir(parents=True, exist_ok=True)
    src_dir = src_file.parent.resolve()
    dst_dir = dst_assets_dir.resolve()
    if src_dir == dst_dir:
        return src_file

    # Copy asset file itself
    dst_file = dst_dir / src_file.name
    shutil.copy2(src_file, dst_file)

    # Copy companion directories (meshes, textures, configuration, stl, dae, materials, etc.)
    for child in src_dir.iterdir():
        if child.name.startswith(".") or child.name == "__pycache__":
            continue
        if child.is_dir():
            target = dst_dir / child.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(child, target)
        elif child.is_file() and child.resolve() != src_file.resolve():
            if child.suffix.lower() in {
                ".stl", ".obj", ".dae", ".mtl", ".png", ".jpg", ".jpeg", ".tga",
                ".usd", ".usda", ".usdc", ".xml", ".urdf", ".yaml", ".yml",
            }:
                shutil.copy2(child, dst_dir / child.name)
    return dst_file


def _render_spec_py(
    *,
    robot_id: str,
    title: str,
    description: str,
    usd_rel: str,
    mjcf_rel: str,
    sim_dt: float,
    decimation: int,
    spawn_z: float,
    base_body_name: str,
    fix_root_link: bool,
    joint_groups: list[dict[str, Any]],
    support_links: list[str],
    illegal_links: list[str],
    support_footprint_xy: list[tuple[float, float]] | None = None,
    nominal_height: float | None = None,
) -> str:
    jg_blocks: list[str] = []
    for g in joint_groups:
        jnames = tuple(j["name"] for j in g["joints"])
        offsets = [round(_safe_float(j.get("offset"), 0.0), 6) for j in g["joints"]]
        limits = [(round(_safe_float(j.get("lower"), -math.pi), 6), round(_safe_float(j.get("upper"), math.pi), 6)) for j in g["joints"]]
        max_vels = [round(max(_safe_float(j.get("max_vel", j.get("velocity")), 15.0), 0.1), 4) for j in g["joints"]]
        max_torques = [round(max(_safe_float(j.get("max_torque", j.get("effort")), 40.0), 0.0), 4) for j in g["joints"]]
        def_pos = [round(_safe_float(j.get("default_pos"), 0.0), 6) for j in g["joints"]]
        jg_blocks.append(
            f"""            JointGroup(
                name={g['name']!r},
                joint_names={jnames!r},
                offset={offsets!r},
                limit={limits!r},
                max_vel={max_vels!r},
                max_torque={max_torques!r},
                default_pos={def_pos!r},
            ),"""
        )

    cg_blocks: list[str] = []
    if support_links:
        cg_blocks.append(
            f"""            ContactGroup(
                name="support",
                body_patterns={tuple(support_links)!r},
                force_threshold=1.0,
                illegal=False,
            ),"""
        )
    if illegal_links:
        cg_blocks.append(
            f"""            ContactGroup(
                name="illegal",
                body_patterns={tuple(illegal_links)!r},
                force_threshold=5.0,
                illegal=True,
            ),"""
        )

    pe_blocks = [
        f"""            LinearDamping(name={f"{g['name']}_damp"!r}, group={g['name']!r}, damping={0.02 if g['control_mode'] == 'velocity_pi' else 0.06}),"""
        for g in joint_groups
        if g.get("control_mode") != "passive"
    ]

    fp_tuple = tuple((round(float(p[0]), 4), round(float(p[1]), 4)) for p in (support_footprint_xy or []))
    nom_h_val = round(float(nominal_height if nominal_height is not None else spawn_z), 4)
    mjcf_expr = f'str(_DIR / {mjcf_rel!r})' if mjcf_rel else '""'
    return f'''"""Auto-generated RobotSpec for {robot_id} ({title})."""

from __future__ import annotations

from pathlib import Path

from core.robot_spec import ContactGroup, JointGroup, LinearDamping, RobotSpec

_DIR = Path(__file__).resolve().parent

ROBOT_TITLE = {title!r}
ROBOT_DESCRIPTION = {description!r}


def build_robot_spec() -> RobotSpec:
    return RobotSpec(
        name={robot_id!r},
        usd_path=str(_DIR / {usd_rel!r}),
        mjcf_path={mjcf_expr},
        sim_dt={float(sim_dt)},
        decimation={int(decimation)},
        spawn_pos=(0.0, 0.0, {float(spawn_z)}),
        joint_groups=[
{chr(10).join(jg_blocks)}
        ],
        contact_groups=[
{chr(10).join(cg_blocks)}
        ],
        passive_elements=[
{chr(10).join(pe_blocks)}
        ],
        default_env_spacing=2.5,
        solver_pos_iters=8,
        solver_vel_iters=2,
        base_body_name={base_body_name!r},
        fix_root_link={bool(fix_root_link)},
        support_footprint_xy={fp_tuple!r},
        nominal_height={nom_h_val!r},
    )


ROBOT_SPEC = build_robot_spec()
'''


def _render_sensors_py(
    *,
    robot_id: str,
    title: str,
    fix_root_link: bool,
    support_links: list[str],
    illegal_links: list[str],
    sensors_cfg: dict[str, bool],
) -> str:
    use_imu = bool(sensors_cfg.get("imu", not fix_root_link))
    use_enc = bool(sensors_cfg.get("encoder", True))
    use_contact = bool(sensors_cfg.get("contact", not fix_root_link)) and bool(support_links or illegal_links)
    use_ray = bool(sensors_cfg.get("raycaster", False))

    sensor_lines: list[str] = []
    if use_imu:
        sensor_lines.append('        IMUSensorSpec(name="imu", gyro_noise_std=0.02, attitude_noise_std=0.01),')
    if use_enc:
        sensor_lines.append('        EncoderSensorSpec(name="encoder", pos_noise_std=0.005, vel_noise_std=0.05),')
    if use_contact:
        sensor_lines.append('        ContactSensorSpec(name="contact"),')
    if use_ray:
        sensor_lines.append(
            '        RayCasterSpec(name="height_scan", nx=5, ny=3, size=(1.0, 0.6), resolution=0.25, use_isaac_raycaster=False),'
        )
    if not sensor_lines:
        sensor_lines.append('        EncoderSensorSpec(name="encoder", pos_noise_std=0.005, vel_noise_std=0.05),')

    return f'''"""传感器固定入口 — {robot_id} ({title})。

修改本文件并保存后，所有课程下次运行即刻生效。
复杂自研传感器/状态估计模块可放在 `workspace/`，在此 `from workspace.xxx import ...`。
"""

from __future__ import annotations

from typing import Any

from core.robot_spec import RobotSpec
from core.sensors import ContactSensorSpec, EncoderSensorSpec, IMUSensorSpec, RayCasterSpec, SensorSpec


def build_sensors(cfg: Any, spec: RobotSpec) -> list[SensorSpec]:
    """返回 {robot_id} 的全部传感器配置。"""
    return [
{chr(10).join(sensor_lines)}
    ]
'''


def _render_observations_py(
    *,
    robot_id: str,
    title: str,
    fix_root_link: bool,
    joint_groups: list[dict[str, Any]],
    support_links: list[str],
    illegal_links: list[str],
    sensors_cfg: dict[str, bool],
) -> str:
    use_imu = bool(sensors_cfg.get("imu", not fix_root_link))
    use_contact = bool(sensors_cfg.get("contact", not fix_root_link)) and bool(support_links or illegal_links)
    use_ray = bool(sensors_cfg.get("raycaster", False))

    obs_lines: list[str] = []
    if use_imu:
        obs_lines.append(
            '        ObsTerm("imu_rp", lambda s: torch.stack([s.sensor("imu", "roll"), s.sensor("imu", "pitch")], dim=-1), history=2, unit="rad", component_names=("roll", "pitch")),'
        )
        obs_lines.append(
            '        ObsTerm("imu_ang_vel", "imu.ang_vel_b", scale=0.25, history=2, unit="rad/s", component_names=("x", "y", "z")),'
        )
        obs_lines.append(
            '        ObsTerm("proj_grav", "imu.projected_gravity", history=1, unit="g", component_names=("x", "y", "z")),'
        )
    for g in joint_groups:
        gname = g["name"]
        cmode = g["control_mode"]
        hist = 1 if fix_root_link else 2
        if cmode != "velocity_pi":
            obs_lines.append(f'        ObsTerm({f"{gname}_q"!r}, "joint_pos", group={gname!r}, history={hist}, unit="rad"),')
        obs_lines.append(
            f'        ObsTerm({f"{gname}_qd"!r}, "joint_vel", group={gname!r}, scale={0.05 if cmode == "velocity_pi" else 0.1}, history={hist}, unit="rad/s"),'
        )
    if use_ray:
        obs_lines.append('        ObsTerm("height_scan", "height_scan.height_scan", scale=1.0, history=1, unit="m"),')
    obs_lines.append('        ObsTerm("prev_action", "last_action", history=1, unit="norm"),')
    obs_lines.append('        ObsTerm("cmd", "command", history=1, unit="cmd"),')

    critic_extra: list[str] = []
    if not fix_root_link:
        critic_extra.extend(
            [
                '        ObsTerm("base_lin_vel", "lin_vel_b", scale=0.5, history=1, unit="m/s", component_names=("x", "y", "z")),',
                '        ObsTerm("base_height", lambda s: s.root_height.unsqueeze(-1), scale=1.0, history=1, unit="m", component_names=("z",)),',
            ]
        )
    if use_contact and support_links:
        critic_extra.append(
            '        ObsTerm("support_contact", lambda s: s.contact_support("support").float().unsqueeze(-1), history=1, unit="bool", component_names=("support",)),'
        )

    return f'''"""观测固定入口 — {robot_id} ({title})。

定义 Actor (`policy`) 与 Critic (`critic`) 观测项、历史帧与缩放；
平台会自动派生 `interface_schema.json` 并支持增删观测列后的按列名权重热迁移。
"""

from __future__ import annotations

from typing import Any

import torch

from core.obs_pipeline import ObsGroup, ObsPipeline, ObsTerm
from core.robot_spec import RobotSpec


def build_obs_pipeline(cfg: Any, spec: RobotSpec) -> ObsPipeline:
    """构建 {robot_id} 的观测管道。"""
    policy_terms = [
{chr(10).join(obs_lines)}
    ]
    critic_terms = list(policy_terms) + [
{chr(10).join(critic_extra)}
    ]
    return ObsPipeline(
        {{
            "policy": ObsGroup("policy", policy_terms, enable_noise=True),
            "critic": ObsGroup("critic", critic_terms, enable_noise=False),
        }}
    )
'''


def _render_control_py(
    *,
    robot_id: str,
    title: str,
    joint_groups: list[dict[str, Any]],
) -> str:
    actuated_groups = [g for g in joint_groups if g.get("control_mode") != "passive"]
    if not actuated_groups and joint_groups:
        actuated_groups = [joint_groups[0]]

    def_mappers: list[str] = []
    def_ctrls: list[str] = []
    torq_mappers: list[str] = []
    torq_ctrls: list[str] = []
    pd_mappers: list[str] = []
    pd_ctrls: list[str] = []

    for g in actuated_groups:
        gname = g["name"]
        cmode = g["control_mode"]
        torq_mappers.append(f'            DirectTorqueMapper(group={gname!r}, scale=0.8),')
        torq_ctrls.append(f'            TorquePassthrough(group={gname!r}),')
        if cmode == "velocity_pi":
            kv = _safe_float(g.get("kv"), 1.8)
            ki = _safe_float(g.get("ki"), 0.05)
            def_mappers.append(f'            VelocityTargetMapper(group={gname!r}, scale=0.6),')
            def_ctrls.append(f'            VelocityPI(group={gname!r}, kv={kv}, ki={ki}),')
            pd_mappers.append(f'            VelocityTargetMapper(group={gname!r}, scale=0.6),')
            pd_ctrls.append(f'            VelocityPI(group={gname!r}, kv={kv}, ki={ki}),')
        elif cmode == "direct_torque":
            def_mappers.append(f'            DirectTorqueMapper(group={gname!r}, scale=0.8),')
            def_ctrls.append(f'            TorquePassthrough(group={gname!r}),')
            pd_mappers.append(f'            PositionResidualMapper(group={gname!r}, scale=0.5),')
            pd_ctrls.append(f'            PositionPD(group={gname!r}, kp=40.0, kd=2.5),')
        else:
            kp = _safe_float(g.get("kp"), 50.0)
            kd = _safe_float(g.get("kd"), 2.5)
            def_mappers.append(f'            PositionResidualMapper(group={gname!r}, scale=0.5),')
            def_ctrls.append(f'            PositionPD(group={gname!r}, kp={kp}, kd={kd}),')
            pd_mappers.append(f'            PositionResidualMapper(group={gname!r}, scale=0.5),')
            pd_ctrls.append(f'            PositionPD(group={gname!r}, kp={kp}, kd={kd}),')

    return f'''"""控制器与动作映射固定入口 — {robot_id} ({title})。

定义策略动作如何映射为底层关节力矩/位置/速度控制；
自研控制器（如 VMC / 闭链 IK / 特殊执行器模型）可直接写在本文件，或在 `workspace/` 中编写后 import。
"""

from __future__ import annotations

from typing import Any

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
from core.robot_spec import RobotSpec


def build_control_pipeline(
    cfg: Any,
    spec: RobotSpec,
    *,
    control_mode: str = "default",
) -> ControlPipeline:
    """构建 {robot_id} 的控制管道（支持按课程 `control_mode` 切换 default / position_pd / direct_torque）。"""
    mode = str(control_mode or getattr(cfg, "control_mode", "default") or "default").lower()
    if mode == "direct_torque":
        mappers = [
{chr(10).join(torq_mappers)}
        ]
        controllers = [
{chr(10).join(torq_ctrls)}
        ]
    elif mode == "position_pd":
        mappers = [
{chr(10).join(pd_mappers)}
        ]
        controllers = [
{chr(10).join(pd_ctrls)}
        ]
    else:
        mappers = [
{chr(10).join(def_mappers)}
        ]
        controllers = [
{chr(10).join(def_ctrls)}
        ]

    return ControlPipeline(
        mapper=CompositeActionMapper(mappers),
        controller=CompositeController(controllers=controllers),
        compile_fast=bool(getattr(cfg, "compile_control", False)),
    )
'''


def _render_dr_py(
    *,
    robot_id: str,
    title: str,
    fix_root_link: bool,
    base_body_name: str,
) -> str:
    if fix_root_link:
        extra_terms = f"""            MassPayloadDR(
                body_pattern=".*",
                mass_delta_range=(-0.1 * scale, 0.1 * scale),
                min_mass=0.05,
                apply_once_at_init=True,
            ),"""
        extra_imports = "ControlGainDR, DRPipeline, MassPayloadDR"
    else:
        bpat = base_body_name or "base.*"
        extra_terms = f"""            PushVelocityDR(
                interval_s=5.0,
                max_vel_xy=0.25 * scale,
                scale_with_difficulty=True,
            ),
            MassPayloadDR(
                body_pattern={bpat!r},
                mass_delta_range=(-0.35 * scale, 0.35 * scale),
                min_mass=0.1,
                apply_once_at_init=True,
            ),
            FrictionDR(
                static_range=(0.5, 1.2),
                dynamic_range=(0.4, 1.0),
                apply_once_at_init=True,
            ),"""
        extra_imports = "ControlGainDR, DRPipeline, FrictionDR, MassPayloadDR, PushVelocityDR"

    return f'''"""域随机化（DR）固定入口 — {robot_id} ({title})。

物理随机化机制集中在此定义，具体是否开启及整体强度由每门课程 `config.py` 的 `enable_dr` 与 `dr_scale` 驱动。
"""

from __future__ import annotations

from typing import Any

from core.dr_pipeline import {extra_imports}
from core.robot_spec import RobotSpec


def build_dr_pipeline(cfg: Any, spec: RobotSpec) -> DRPipeline | None:
    """当课程启用 `enable_dr=True` 时构建 DRPipeline；关闭时返回 None（零开销）。"""
    if not bool(getattr(cfg, "enable_dr", False)):
        return None
    scale = max(0.0, float(getattr(cfg, "dr_scale", 1.0)))
    if scale <= 0.0:
        return None

    gain_span = min(0.45, 0.15 * scale)
    return DRPipeline(
        terms=[
            ControlGainDR(
                kp_range=(max(0.2, 1.0 - gain_span), 1.0 + gain_span),
                kd_range=(max(0.2, 1.0 - gain_span), 1.0 + gain_span),
                strength_range=(max(0.3, 1.0 - 0.12 * scale), 1.0 + 0.12 * scale),
                delay_prob=min(0.7, 0.3 * scale),
                scale_with_difficulty=True,
            ),
{extra_terms}
        ],
        enabled=True,
        difficulty=min(1.0, scale),
    )
'''


def _render_baseline_course_package(
    *,
    robot_id: str,
    title: str,
    spawn_z: float,
    fix_root_link: bool,
    joint_groups: list[dict[str, Any]],
    support_links: list[str],
    illegal_links: list[str],
    sensors_cfg: dict[str, bool],
) -> dict[str, str]:
    """Render initial baseline course as a 5-file course package `experiments/<robot_id>_baseline/`."""
    exp_id = f"{robot_id}_baseline"
    cls_name = "".join(part.capitalize() for part in robot_id.split("_")) + "BaselineCfg"
    use_contact = bool(sensors_cfg.get("contact", not fix_root_link)) and bool(support_links or illegal_links)

    passive_groups = [g for g in joint_groups if g.get("control_mode") == "passive"]
    actuated_groups = [g for g in joint_groups if g.get("control_mode") != "passive"]

    min_h = round(max(0.10, spawn_z * 0.35), 3)
    max_h = round(max(1.50, spawn_z * 2.60), 3)
    h_lo = round(max(0.15, spawn_z * 0.85), 3)
    h_hi = round(max(h_lo + 0.05, spawn_z * 1.05), 3)

    if fix_root_link:
        passive_names = [g["name"] for g in passive_groups]
        cart_grp_obj = next((g for g in actuated_groups if g["name"] in ("cart", "slider")), None)
        if passive_names:
            pg0 = passive_names[0]
            default_rewards_block = """{
    "upright": 2.0,
    "alive": 1.0,
    "action_rate": -0.02,
    "action_smoothness": -0.01,
    "torque_l2": -1e-4,
    "joint_vel_l2": -5e-4,
}"""
            extra_reward_def = f'        "upright": lambda s: torch.cos(s.joint_pos({pg0!r})).mean(dim=-1),'
            term_entries = [
                f'        "passive_limit": lambda s: s.joint_pos({pg0!r}).abs().max(dim=-1).values > 0.8,',
            ]
            if cart_grp_obj is not None:
                cart_group = cart_grp_obj["name"]
                finite_bounds = []
                for cj in cart_grp_obj.get("joints", []):
                    lo = abs(_safe_float(cj.get("lower"), 1e6))
                    hi = abs(_safe_float(cj.get("upper"), 1e6))
                    b = min(lo, hi)
                    if 0.05 < b < 1e4:
                        finite_bounds.append(b)
                cart_lim = round(0.95 * min(finite_bounds), 4) if finite_bounds else 2.0
                term_entries.append(
                    f'        "cart_limit": lambda s: s.joint_pos({cart_group!r}).abs().max(dim=-1).values > {cart_lim},'
                )
            eval_suites_literal = '["cartpole_hold"]'
        else:
            default_rewards_block = """{
    "alive": 1.0,
    "action_rate": -0.02,
    "action_smoothness": -0.01,
    "torque_l2": -1e-4,
    "joint_vel_l2": -5e-4,
}"""
            extra_reward_def = ""
            term_entries = []
            eval_suites_literal = '["balance"]'
        if use_contact and illegal_links:
            term_entries.append('        "contact": illegal_contact,')
        cmd_sampler_expr = "CartpoleCommandSampler()"
    else:
        default_rewards_block = """{
    "track_lin_vel": 2.0,
    "track_ang_vel": 0.8,
    "track_height": 1.2,
    "track_roll_pitch": 0.8,
    "orientation": -2.5,
    "action_rate": -0.02,
    "action_smoothness": -0.01,
    "torque_l2": -1e-4,
    "joint_vel_l2": -5e-4,
    "alive": 1.0,
}"""
        extra_reward_def = ""
        term_entries = [
            '        "tilt": tilt_limit,',
            f'        "height": make_height_bounds(min_height={min_h}, max_height={max_h}),',
        ]
        if use_contact and illegal_links:
            term_entries.append('        "contact": illegal_contact,')
        eval_suites_literal = '["balance", "vel_track"]'
        cmd_sampler_expr = f"PlanarVel6DCommandSampler(height_range=({h_lo}, {h_hi}))"

    rewards_py = f'''"""课程奖励入口 — {exp_id}（默认权重表 + 奖励公式合一）。

增删奖励项、调整公式或修改默认权重只需改本文件；
`config.py` 直接读取 `DEFAULT_REWARD_WEIGHTS` 并自动同步到 Web 表单与扫参。
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from core.robot_spec import RobotSpec
from tasks.rewards import (
    action_rate,
    action_smoothness,
    alive,
    joint_vel_l2,
    orientation_flat,
    torque_l2,
    track_ang_vel,
    track_height,
    track_lin_vel,
    track_roll_pitch,
)

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {default_rewards_block}


def build_rewards(cfg: Any, spec: RobotSpec) -> dict[str, Callable]:
    """返回本课程启用的全部奖励计算函数。"""
    all_reward_fns = {{
        "track_lin_vel": track_lin_vel,
        "track_ang_vel": track_ang_vel,
        "track_height": track_height,
        "track_roll_pitch": track_roll_pitch,
        "orientation": orientation_flat,
        "action_rate": action_rate,
        "action_smoothness": action_smoothness,
        "torque_l2": torque_l2,
        "joint_vel_l2": joint_vel_l2,
        "alive": alive,
{extra_reward_def}
    }}
    return {{k: all_reward_fns[k] for k in cfg.rewards if k in all_reward_fns}}
'''

    terminations_py = f'''"""课程终止条件入口 — {exp_id}。

定义摔倒、高度越界、滑轨限位或非法接触等提前终止判据；仅影响本课程。
"""

from __future__ import annotations

from typing import Any, Callable

from core.robot_spec import RobotSpec
from tasks.terminations import illegal_contact, make_height_bounds, tilt_limit


def build_terminations(cfg: Any, spec: RobotSpec) -> dict[str, Callable]:
    """返回本课程的提前终止条件映射。"""
    return {{
{chr(10).join(term_entries)}
    }}
'''

    scene_py = f'''"""课程场景入口 — {exp_id}。

统一管理本课程的地形、目标指令采样，以及进阶场景交互（动态物体/铰链/弹簧/牵引绳/风场）。
"""

from __future__ import annotations

from typing import Any

from core.robot_spec import RobotSpec
from core.task_env import SceneHooks
from tasks.commands import CartpoleCommandSampler, PlanarVel6DCommandSampler
from tasks.terrains import BaseTerrain, FlatTerrain


def build_terrain(cfg: Any) -> BaseTerrain:
    """返回本课程的仿真地面（默认标准平地）。"""
    return FlatTerrain()


def build_command_sampler(cfg: Any, spec: RobotSpec):
    """返回本课程的目标指令采样器。"""
    return {cmd_sampler_expr}


def build_scene_hooks(cfg: Any, spec: RobotSpec) -> SceneHooks | None:
    """可选进阶场景钩子（默认 None 零开销；可接入风场、动态刚体、铰链、弹簧/牵引绳）。"""
    return None
'''

    config_py = f'''"""课程核心参数 — {exp_id} ({title})。

修改本文件中的 @dataclass 字段会自动同步到 Web 启动表单与扫参界面。
奖励项与默认权重统一在同目录 `rewards.py` 中维护。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from core.config import AlgoCfg, BaseExperimentCfg, cfg_field, register_experiment

from .rewards import DEFAULT_REWARD_WEIGHTS


@register_experiment
@dataclass
class {cls_name}(BaseExperimentCfg):
    id: str = cfg_field({exp_id!r}, group="meta", readonly=True)
    title: str = cfg_field({f"{title} Baseline PPO"!r}, group="meta", readonly=True)
    description: str = cfg_field(
        {f"Auto-generated baseline PPO course package for {robot_id}."!r},
        group="meta",
        readonly=True,
    )
    robot: str = cfg_field({robot_id!r}, group="meta", readonly=True)
    num_envs: int = cfg_field(256, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(50, group="training", min_val=1, max_val=5000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    enable_dr: bool = cfg_field(False, group="dr", description="启用域随机化（由 robots/{robot_id}/dr.py 定义）")
    dr_scale: float = cfg_field(1.0, group="dr", min_val=0.0, max_val=2.0, description="域随机化整体强度系数")
    algo: AlgoCfg = field(default_factory=lambda: AlgoCfg(hidden_dims=[256, 128, 64], lr=3e-4))
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: dict(DEFAULT_REWARD_WEIGHTS),
        group="rewards",
    )
    eval_suites: list[str] = cfg_field(default_factory=lambda: {eval_suites_literal}, group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: [{robot_id!r}, "baseline", "onboarded"], group="meta")
'''

    env_py = f'''"""课程环境总装入口 — {exp_id}。

串联机器人 5 个固定入口（spec / sensors / observations / control / dr）
与本课程的 scene / rewards / terminations。
"""

from __future__ import annotations

from core.task_env import TaskEnv
from experiments._common import build_ppo_for_env
from robots.{robot_id}.control import build_control_pipeline
from robots.{robot_id}.dr import build_dr_pipeline
from robots.{robot_id}.observations import build_obs_pipeline
from robots.{robot_id}.sensors import build_sensors
from robots.{robot_id}.spec import build_robot_spec

from .config import {cls_name}
from .rewards import build_rewards
from .scene import build_command_sampler, build_scene_hooks, build_terrain
from .terminations import build_terminations


def build_env(cfg: {cls_name}, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
    spec = build_robot_spec()
    return TaskEnv(
        robot_spec=spec,
        sensors=build_sensors(cfg, spec),
        obs_pipeline=build_obs_pipeline(cfg, spec),
        control_pipeline=build_control_pipeline(cfg, spec),
        rewards=build_rewards(cfg, spec),
        reward_weights=cfg.rewards,
        terminations=build_terminations(cfg, spec),
        command_sampler=build_command_sampler(cfg, spec),
        terrain=build_terrain(cfg),
        dr_pipeline=build_dr_pipeline(cfg, spec),
        scene_hooks=build_scene_hooks(cfg, spec),
        num_envs=cfg.num_envs,
        episode_length_s=15.0,
        device=device,
        sim_backend=sim_backend,
        gui=cfg.gui,
        seed=cfg.seed,
    )


def build_algo(cfg: {cls_name}, env: TaskEnv):
    return build_ppo_for_env(cfg, env)
'''

    init_py = f'''# template: flat_standard
"""Course package: {exp_id} ({title})."""

from .config import {cls_name}
from .env import build_algo, build_env
from .rewards import DEFAULT_REWARD_WEIGHTS, build_rewards
from .scene import build_command_sampler, build_scene_hooks, build_terrain
from .terminations import build_terminations

__all__ = [
    "{cls_name}",
    "DEFAULT_REWARD_WEIGHTS",
    "build_terrain",
    "build_command_sampler",
    "build_scene_hooks",
    "build_rewards",
    "build_terminations",
    "build_env",
    "build_algo",
]
'''

    return {
        "__init__.py": init_py,
        "config.py": config_py,
        "scene.py": scene_py,
        "rewards.py": rewards_py,
        "terminations.py": terminations_py,
        "env.py": env_py,
    }


def generate_robot_scaffold(spec_payload: dict[str, Any]) -> dict[str, Any]:
    """Copy/convert model asset, write robots/<id>/spec.py + experiments/<id>_baseline.py, optionally activate."""
    robot_id = str(spec_payload.get("robot_id", "")).strip()
    if not ROBOT_ID_RE.match(robot_id) or keyword.iskeyword(robot_id):
        raise ValueError(
            f"Invalid robot_id '{robot_id}': must match ^[a-z][a-z0-9_]{{1,31}}$ and not be a Python keyword."
        )

    asset_raw = str(spec_payload.get("asset_path", "")).strip()
    if not asset_raw:
        raise ValueError("Missing required field 'asset_path'")
    src_asset = Path(asset_raw).resolve()
    if not src_asset.exists():
        raise FileNotFoundError(f"Asset file not found: {src_asset}")

    # If user passed a zip directly into generate, unpack/inspect first
    inspected: dict[str, Any] = {}
    if src_asset.suffix.lower() == ".zip":
        inspected = inspect_asset(src_asset)
        src_asset = Path(inspected["asset_path"]).resolve()
    else:
        try:
            inspected = inspect_asset(src_asset)
        except Exception:
            inspected = {}

    if src_asset.suffix.lower() == ".xml" and _detect_xml_kind(src_asset) == "mjcf":
        raise ValueError("MJCF (.xml) alone cannot be converted directly; provide a .urdf, .usd/.usda/.usdc, or .zip.")

    raw_groups = spec_payload.get("joint_groups") or []
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("At least one non-empty joint_group is required")

    cleaned_groups: list[dict[str, Any]] = []
    seen_joints: set[str] = set()
    seen_groups: set[str] = set()
    for g in raw_groups:
        gname = str(g.get("name", "")).strip()
        if not GROUP_NAME_RE.match(gname) or keyword.iskeyword(gname):
            raise ValueError(f"Invalid joint group name '{gname}'")
        if gname in seen_groups:
            raise ValueError(f"Duplicate joint group name '{gname}'")
        gjoints = [j for j in (g.get("joints") or []) if isinstance(j, dict) and str(j.get("name", "")).strip()]
        if not gjoints:
            continue
        for j in gjoints:
            jn = str(j["name"]).strip()
            if jn in seen_joints:
                raise ValueError(f"Duplicate joint '{jn}' across joint groups")
            seen_joints.add(jn)
            j["name"] = jn
        cmode = str(g.get("control_mode", "position_pd")).strip().lower()
        if cmode not in ("position_pd", "velocity_pi", "direct_torque", "passive"):
            raise ValueError(f"Unsupported control_mode '{cmode}' in group '{gname}'")
        cleaned_groups.append(
            {
                "name": gname,
                "control_mode": cmode,
                "kp": _safe_float(g.get("kp"), 65.0 if gname == "legs" else 40.0),
                "kd": _safe_float(g.get("kd"), 3.5 if gname == "legs" else 2.0),
                "kv": _safe_float(g.get("kv"), 1.8),
                "ki": _safe_float(g.get("ki"), 0.05),
                "joints": gjoints,
            }
        )
        seen_groups.add(gname)

    if not cleaned_groups:
        raise ValueError("No valid joints found in joint_groups")
    if not any(g["control_mode"] != "passive" for g in cleaned_groups):
        raise ValueError("At least one actuated joint group is required (cannot mark all groups 'passive').")

    # Contact groups
    cg_raw = spec_payload.get("contact_groups") or {}
    if isinstance(cg_raw, dict):
        support_links = [str(x).strip() for x in (cg_raw.get("support") or []) if str(x).strip()]
        illegal_links = [str(x).strip() for x in (cg_raw.get("illegal") or []) if str(x).strip()]
    else:
        support_links, illegal_links = [], []

    fix_root_link = bool(
        spec_payload["fix_root_link"]
        if "fix_root_link" in spec_payload
        else inspected.get("suggested_fix_root_link", False)
    )
    sensors_raw = spec_payload.get("sensors") or {}
    sensors_cfg = {
        "imu": bool(sensors_raw.get("imu", not fix_root_link)),
        "encoder": bool(sensors_raw.get("encoder", True)),
        "contact": bool(sensors_raw.get("contact", bool(support_links or illegal_links))),
        "raycaster": bool(sensors_raw.get("raycaster", False)),
    }

    sim_dt = _safe_float(spec_payload.get("sim_dt"), 0.002)
    decimation = max(1, int(spec_payload.get("decimation", 10)))
    spawn_z = _safe_float(spec_payload.get("spawn_z"), _safe_float(inspected.get("suggested_spawn_z"), 0.56))
    base_body = str(
        spec_payload.get("base_body_name") or inspected.get("base_body_name") or "base_link"
    ).strip()
    total_dof = sum(len(g["joints"]) for g in cleaned_groups)
    title = str(spec_payload.get("title") or f"{robot_id} ({total_dof}-DOF)").strip()
    description = str(
        spec_payload.get("description") or f"{total_dof}-DOF imported robot ({', '.join(g['name'] for g in cleaned_groups)})"
    ).strip()

    # Copy / convert assets into robots/<robot_id>/assets/
    robot_dir = ROBOTS_DIR / robot_id
    assets_dir = robot_dir / "assets"
    copied_asset = _copy_asset_tree(src_asset, assets_dir)

    converted_from_urdf = False
    if copied_asset.suffix.lower() == ".urdf" or (
        copied_asset.suffix.lower() == ".xml" and _detect_xml_kind(copied_asset) == "urdf"
    ):
        usd_out = assets_dir / f"{robot_id}.usd"
        convert_urdf_to_usd(copied_asset, usd_out, fix_base=fix_root_link)
        usd_final = usd_out
        converted_from_urdf = True
    elif copied_asset.suffix.lower() in USD_EXTS:
        usd_final = copied_asset
    else:
        raise ValueError(f"Unsupported asset format for scaffold generation: {copied_asset.name}")

    mjcf_rel = ""
    mjcf_src_raw = spec_payload.get("mjcf_path") or inspected.get("mjcf_path")
    if mjcf_src_raw:
        mp = Path(str(mjcf_src_raw)).resolve()
        if mp.exists():
            dst_mjcf = assets_dir / f"{robot_id}.xml"
            if mp != dst_mjcf.resolve():
                shutil.copy2(mp, dst_mjcf)
            mjcf_rel = f"assets/{dst_mjcf.name}"
    if not mjcf_rel and converted_from_urdf:
        auto_mjcf = generate_mjcf_from_urdf(
            copied_asset,
            assets_dir / f"{robot_id}.xml",
            robot_id=robot_id,
            sim_dt=sim_dt,
            spawn_z=spawn_z,
            fix_root_link=fix_root_link,
            joint_groups=cleaned_groups,
        )
        if auto_mjcf is not None and auto_mjcf.exists():
            mjcf_rel = f"assets/{auto_mjcf.name}"

    usd_rel = str(usd_final.relative_to(robot_dir)).replace("\\", "/")

    # Generate 5 fixed robot entry files + package __init__.py
    init_code = f'''"""Imported robot package: {robot_id} (5 fixed entry modules)."""

from .control import build_control_pipeline
from .dr import build_dr_pipeline
from .observations import build_obs_pipeline
from .sensors import build_sensors
from .spec import ROBOT_DESCRIPTION, ROBOT_SPEC, ROBOT_TITLE, build_robot_spec

__all__ = [
    "ROBOT_TITLE",
    "ROBOT_DESCRIPTION",
    "ROBOT_SPEC",
    "build_robot_spec",
    "build_sensors",
    "build_obs_pipeline",
    "build_control_pipeline",
    "build_dr_pipeline",
]
'''
    raw_fp = spec_payload.get("support_footprint_xy")
    if raw_fp is None:
        raw_fp = inspected.get("suggested_support_footprint_xy") or []
    support_fp = [
        (float(pt[0]), float(pt[1]))
        for pt in raw_fp
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    nominal_h = _safe_float(
        spec_payload.get("nominal_height"),
        _safe_float(inspected.get("suggested_nominal_height"), spawn_z),
    )
    spec_code = _render_spec_py(
        robot_id=robot_id,
        title=title,
        description=description,
        usd_rel=usd_rel,
        mjcf_rel=mjcf_rel,
        sim_dt=sim_dt,
        decimation=decimation,
        spawn_z=spawn_z,
        base_body_name=base_body,
        fix_root_link=fix_root_link,
        joint_groups=cleaned_groups,
        support_links=support_links,
        illegal_links=illegal_links,
        support_footprint_xy=support_fp,
        nominal_height=nominal_h,
    )
    sensors_code = _render_sensors_py(
        robot_id=robot_id,
        title=title,
        fix_root_link=fix_root_link,
        support_links=support_links,
        illegal_links=illegal_links,
        sensors_cfg=sensors_cfg,
    )
    obs_code = _render_observations_py(
        robot_id=robot_id,
        title=title,
        fix_root_link=fix_root_link,
        joint_groups=cleaned_groups,
        support_links=support_links,
        illegal_links=illegal_links,
        sensors_cfg=sensors_cfg,
    )
    control_code = _render_control_py(
        robot_id=robot_id,
        title=title,
        joint_groups=cleaned_groups,
    )
    dr_code = _render_dr_py(
        robot_id=robot_id,
        title=title,
        fix_root_link=fix_root_link,
        base_body_name=base_body,
    )
    course_pkg_files = _render_baseline_course_package(
        robot_id=robot_id,
        title=title,
        spawn_z=spawn_z,
        fix_root_link=fix_root_link,
        joint_groups=cleaned_groups,
        support_links=support_links,
        illegal_links=illegal_links,
        sensors_cfg=sensors_cfg,
    )

    robot_writes: list[tuple[Path, str]] = [
        (robot_dir / "__init__.py", init_code),
        (robot_dir / "spec.py", spec_code),
        (robot_dir / "sensors.py", sensors_code),
        (robot_dir / "observations.py", obs_code),
        (robot_dir / "control.py", control_code),
        (robot_dir / "dr.py", dr_code),
    ]
    exp_id = f"{robot_id}_baseline"
    course_dir = EXPERIMENTS_DIR / exp_id
    course_writes: list[tuple[Path, str]] = [
        (course_dir / fname, code) for fname, code in course_pkg_files.items()
    ]

    # Syntax-validate ALL generated Python BEFORE touching disk
    for fpath, code in (*robot_writes, *course_writes):
        compile(code, str(fpath), "exec")

    # Remove legacy single-file baseline if re-importing same robot_id
    legacy_single = EXPERIMENTS_DIR / f"{exp_id}.py"
    if legacy_single.is_file():
        legacy_single.unlink()

    for fpath, code in (*robot_writes, *course_writes):
        _atomic_write_text(fpath, code)

    # Validate import of generated spec.py
    importlib.invalidate_caches()
    from active_robot import load_robot_spec

    built_spec = load_robot_spec(robot_id)

    activate = bool(spec_payload.get("activate", True))
    activated = False
    if activate:
        activate_robot(robot_id)
        activated = True

    spec_path = robot_dir / "spec.py"
    exp_config_path = course_dir / "config.py"
    return {
        "ok": True,
        "robot_id": robot_id,
        "title": title,
        "description": description,
        "dof": int(built_spec.num_joints),
        "spec_path": str(spec_path),
        "robot_files": {
            "spec": str(robot_dir / "spec.py"),
            "sensors": str(robot_dir / "sensors.py"),
            "observations": str(robot_dir / "observations.py"),
            "control": str(robot_dir / "control.py"),
            "dr": str(robot_dir / "dr.py"),
        },
        "experiment_id": exp_id,
        "experiment_path": str(exp_config_path),
        "course_dir": str(course_dir),
        "course_files": {
            "config": f"experiments/{exp_id}/config.py",
            "scene": f"experiments/{exp_id}/scene.py",
            "rewards": f"experiments/{exp_id}/rewards.py",
            "terminations": f"experiments/{exp_id}/terminations.py",
            "env": f"experiments/{exp_id}/env.py",
        },
        "usd_path": str(usd_final),
        "mjcf_path": str(robot_dir / mjcf_rel) if mjcf_rel else "",
        "converted_from_urdf": converted_from_urdf,
        "activated": activated,
    }


def activate_robot(robot_id: str) -> dict[str, Any]:
    """Bind active_robot.py to an existing robot under robots/<robot_id>/spec.py."""
    rid = str(robot_id or "").strip()
    if not ROBOT_ID_RE.match(rid):
        raise ValueError(f"Invalid robot_id '{rid}'")
    spec_file = ROBOTS_DIR / rid / "spec.py"
    if not spec_file.exists():
        raise FileNotFoundError(f"Robot '{rid}' not found at {spec_file}")

    importlib.invalidate_caches()
    from active_robot import load_robot_spec, load_robot_spec_module

    mod = load_robot_spec_module(rid)
    spec = load_robot_spec(rid)
    title = str(getattr(mod, "ROBOT_TITLE", f"{rid} ({spec.num_joints}-DOF)"))
    desc = str(getattr(mod, "ROBOT_DESCRIPTION", f"{spec.num_joints}-DOF robot ({rid})"))

    src = ACTIVE_ROBOT_FILE.read_text(encoding="utf-8")
    src = re.sub(
        r'^ACTIVE_ROBOT\s*(?::[^=]+)?=.*$',
        f"ACTIVE_ROBOT: str | None = {rid!r}",
        src,
        flags=re.MULTILINE,
    )
    src = re.sub(
        r'^ACTIVE_ROBOT_TITLE\s*(?::[^=]+)?=.*$',
        f"ACTIVE_ROBOT_TITLE: str = {title!r}",
        src,
        flags=re.MULTILINE,
    )
    src = re.sub(
        r'^ACTIVE_ROBOT_DESCRIPTION\s*(?::[^=]+)?=.*$',
        f"ACTIVE_ROBOT_DESCRIPTION: str = {desc!r}",
        src,
        flags=re.MULTILINE,
    )
    _atomic_write_text(ACTIVE_ROBOT_FILE, src)

    import active_robot as active_mod

    importlib.reload(active_mod)
    info = active_mod.get_active_robot_info()
    return {
        "ok": True,
        "active_robot": rid,
        "robot": info,
    }


def onboarding_status() -> dict[str, Any]:
    """Return platform initialization state, current active robot, and all available robots."""
    importlib.invalidate_caches()
    import active_robot as active_mod

    importlib.reload(active_mod)
    active_id = str(getattr(active_mod, "ACTIVE_ROBOT", "") or "").strip()

    available: list[dict[str, Any]] = []
    for child in sorted(ROBOTS_DIR.iterdir()):
        if not child.is_dir() or child.name.startswith(("_", ".")):
            continue
        sp = child / "spec.py"
        if not sp.exists():
            continue
        rid = child.name
        try:
            mod = active_mod.load_robot_spec_module(rid)
            spec = active_mod.load_robot_spec(rid)
            available.append(
                {
                    "id": rid,
                    "title": str(getattr(mod, "ROBOT_TITLE", f"{rid} ({spec.num_joints}-DOF)")),
                    "description": str(getattr(mod, "ROBOT_DESCRIPTION", "")),
                    "dof": int(spec.num_joints),
                    "spec_path": str(sp),
                    "usd_path": spec.usd_path,
                    "mjcf_path": spec.mjcf_path,
                    "control_hz": round(1.0 / max(float(spec.step_dt), 1e-6), 2),
                    "active": rid == active_id,
                }
            )
        except Exception as exc:
            available.append(
                {
                    "id": rid,
                    "title": rid,
                    "description": f"Failed to load spec: {exc}",
                    "dof": 0,
                    "spec_path": str(sp),
                    "usd_path": "",
                    "mjcf_path": "",
                    "active": rid == active_id,
                    "error": str(exc),
                }
            )

    active_info: dict[str, Any] | None = None
    initialized = False
    if active_id and (ROBOTS_DIR / active_id / "spec.py").exists():
        try:
            active_info = active_mod.get_active_robot_info()
            initialized = bool(active_info.get("usd_path") and Path(active_info["usd_path"]).exists())
        except Exception:
            initialized = False

    return {
        "ok": True,
        "initialized": initialized,
        "active_robot": active_id or None,
        "robot": active_info,
        "available_robots": available,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Internal onboarding URDF->USD converter helper")
    parser.add_argument("--_convert-urdf", required=True)
    parser.add_argument("--_out-usd", required=True)
    parser.add_argument("--_fix-base", action="store_true")
    args = parser.parse_args()
    _convert_urdf_inprocess(Path(args._convert_urdf), Path(args._out_usd), fix_base=args._fix_base)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
