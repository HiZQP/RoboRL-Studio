"""Course Package Development & Management Engine for RL-Lab v3 (1 Docker = 1 Robot).

Every newly created course is a self-contained Python package under `experiments/<course_id>/`:
  - `__init__.py`     — package exports & platform auto-discovery entry
  - `config.py`       — `@register_experiment @dataclass` core params (reads `DEFAULT_REWARD_WEIGHTS` from `rewards.py`)
  - `scene.py`        — `build_terrain`, `build_command_sampler`, `build_scene_hooks` (terrain/objects/hinges/springs/wind)
  - `rewards.py`      — `DEFAULT_REWARD_WEIGHTS` + `build_rewards` (weights & formulas in one file)
  - `terminations.py` — `build_terminations` (fall / bounds / illegal contact)
  - `env.py`          — `build_env` assembling robot 5 fixed entries + scene/rewards/terminations + `build_algo`
  - `train.py`        — (optional, for `custom_loop` courses) explicit `def train(s: LabSession, cfg)` loop
"""

from __future__ import annotations

import importlib
import keyword
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

RESEARCH_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = RESEARCH_DIR / "experiments"
ROBOTS_DIR = RESEARCH_DIR / "robots"

COURSE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
RESERVED_IDS = {"_common", "__init__", "common", "base", "template"}
COURSE_FILE_KEYS = ("config", "scene", "rewards", "terminations", "env", "train", "terrain")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _active_robot_context() -> tuple[str, Any]:
    import active_robot as active_mod

    importlib.reload(active_mod)
    active_id = str(getattr(active_mod, "ACTIVE_ROBOT", "") or "").strip()
    if not active_id:
        raise RuntimeError("No active robot is configured yet. Import or activate a robot first.")
    spec = active_mod.get_active_robot_spec()
    return active_id, spec


def _robot_has_fixed_entries(robot_id: str) -> bool:
    rdir = ROBOTS_DIR / robot_id
    return all((rdir / f).is_file() for f in ("spec.py", "sensors.py", "observations.py", "control.py", "dr.py"))


def _collect_course_files(pkg_dir: Path, pkg_rel: str) -> dict[str, str]:
    cfiles: dict[str, str] = {}
    for key in COURSE_FILE_KEYS:
        if key == "terrain" and "scene" in cfiles:
            continue
        if (pkg_dir / f"{key}.py").is_file():
            cfiles[key] = f"{pkg_rel}/{key}.py"
    return cfiles


def _infer_template_kind(entry: Any) -> str:
    if entry.train_fn is not None:
        return "custom_loop"
    candidates: list[Path] = []
    pkg_dir = entry.metadata.get("package_dir") if getattr(entry, "metadata", None) else None
    if pkg_dir:
        candidates.append(Path(pkg_dir) / "__init__.py")
        candidates.append(Path(pkg_dir) / "config.py")
    if entry.file_path:
        candidates.append(Path(entry.file_path))
    for fpath in candidates:
        if fpath and fpath.is_file():
            try:
                head = fpath.read_text(encoding="utf-8", errors="ignore")[:1200]
                if "# template: derive" in head or ("from experiments." in head and "as _base" in head):
                    return "derive"
                if "# template: custom_loop" in head:
                    return "custom_loop"
            except Exception:
                pass
    return "flat_standard"


def list_courses() -> dict[str, Any]:
    """List all courses (packages and legacy single-file) registered for ACTIVE_ROBOT."""
    from core.config import discover_experiments

    active_id, _ = _active_robot_context()
    entries = discover_experiments(EXPERIMENTS_DIR, reload=True)

    raw_items: list[dict[str, Any]] = []
    for eid, entry in sorted(entries.items()):
        cfg = entry.make_cfg()
        robot = str(entry.robot or getattr(cfg, "robot", ""))
        if robot != active_id:
            continue

        is_pkg = bool(entry.metadata.get("is_package"))
        pkg_dir = Path(entry.metadata["package_dir"]).resolve() if is_pkg and entry.metadata.get("package_dir") else None
        fpath = Path(entry.file_path).resolve() if entry.file_path else (EXPERIMENTS_DIR / f"{eid}.py").resolve()
        try:
            rel_path = str(fpath.relative_to(RESEARCH_DIR)).replace("\\", "/")
        except Exception:
            rel_path = f"experiments/{fpath.name}"

        pkg_rel = ""
        course_files: dict[str, str] = {}
        if is_pkg and pkg_dir is not None:
            try:
                pkg_rel = str(pkg_dir.relative_to(RESEARCH_DIR)).replace("\\", "/")
            except Exception:
                pkg_rel = f"experiments/{pkg_dir.name}"
            course_files = _collect_course_files(pkg_dir, pkg_rel)

        rewards = getattr(cfg, "rewards", {}) or {}
        raw_items.append(
            {
                "id": eid,
                "title": str(entry.title or getattr(cfg, "title", "") or eid),
                "description": str(entry.description or getattr(cfg, "description", "")),
                "robot": active_id,
                "is_package": is_pkg,
                "package_dir": str(pkg_dir) if pkg_dir else "",
                "package_rel": pkg_rel,
                "course_files": course_files,
                "file_path": str(fpath),
                "rel_path": rel_path,
                "has_custom_loop": bool(entry.train_fn is not None),
                "template_kind": _infer_template_kind(entry),
                "num_envs": int(getattr(cfg, "num_envs", 256)),
                "total_iters": int(getattr(cfg, "total_iters", 100)),
                "steps_per_env": int(getattr(cfg, "steps_per_env", 24)),
                "rewards_count": len(rewards),
                "tags": list(getattr(cfg, "tags", []) or []),
            }
        )

    can_delete_any = len(raw_items) > 1
    for item in raw_items:
        exact_pkg = (EXPERIMENTS_DIR / item["id"]).resolve()
        exact_file = (EXPERIMENTS_DIR / f"{item['id']}.py").resolve()
        if item["is_package"]:
            item["deletable"] = bool(
                can_delete_any and item["package_dir"] and Path(item["package_dir"]).resolve() == exact_pkg
            )
        else:
            item["deletable"] = bool(can_delete_any and Path(item["file_path"]).resolve() == exact_file)

    return {
        "ok": True,
        "robot": active_id,
        "courses": raw_items,
    }


def _class_name_for(course_id: str) -> str:
    return "".join(part.capitalize() for part in course_id.split("_") if part) + "Cfg"


def _classify_spec_groups(spec: Any, control_mode_override: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split RobotSpec.joint_groups into (actuated_specs, passive_specs) with control settings."""
    actuated: list[dict[str, Any]] = []
    passive: list[dict[str, Any]] = []
    cm_ovr = (control_mode_override or "default").lower()

    for g in spec.joint_groups:
        max_torques = g.max_torque_tuple()
        is_passive = (max(max_torques) <= 0.0) or (g.name.lower() in ("pole", "poles", "passive"))
        if is_passive:
            passive.append({"name": g.name, "joint_names": list(g.joint_names), "limits": g.limits_tuple()})
            continue

        g_lower = g.name.lower()
        is_wheel = "wheel" in g_lower or all("wheel" in jn.lower() for jn in g.joint_names)
        is_cart = g_lower in ("cart", "slider") or all(
            "slider" in jn.lower() or "cart" in jn.lower() for jn in g.joint_names
        )

        if cm_ovr == "direct_torque":
            cmode = "direct_torque"
        elif cm_ovr == "position_pd":
            cmode = "velocity_pi" if is_wheel else "position_pd"
        else:
            if is_wheel:
                cmode = "velocity_pi"
            elif is_cart:
                cmode = "direct_torque"
            else:
                cmode = "position_pd"

        actuated.append(
            {
                "name": g.name,
                "joint_names": list(g.joint_names),
                "limits": g.limits_tuple(),
                "control_mode": cmode,
                "is_wheel": is_wheel,
                "is_cart": is_cart,
            }
        )
    if not actuated and spec.joint_groups:
        g0 = spec.joint_groups[0]
        actuated.append(
            {
                "name": g0.name,
                "joint_names": list(g0.joint_names),
                "limits": g0.limits_tuple(),
                "control_mode": "direct_torque" if cm_ovr == "direct_torque" else "position_pd",
                "is_wheel": False,
                "is_cart": False,
            }
        )
    return actuated, passive


def _render_derive_package_from_package(
    *,
    course_id: str,
    title: str,
    description: str,
    source_entry: Any,
    active_robot: str,
) -> dict[str, str]:
    """Deep-copy an entire source course package and rewrite course id/title/class cleanly."""
    src_pkg_dir = Path(source_entry.metadata["package_dir"]).resolve()
    src_cfg = source_entry.make_cfg()
    src_cls = type(src_cfg).__name__
    dst_cls = _class_name_for(course_id)
    src_id = source_entry.id

    out: dict[str, str] = {}
    for fpath in sorted(src_pkg_dir.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(src_pkg_dir).as_posix()
        if any(part == "__pycache__" or part.startswith(".") for part in Path(rel).parts):
            continue
        if fpath.suffix.lower() in (".pyc", ".pyo"):
            continue
        text = fpath.read_text(encoding="utf-8")

        if rel == "config.py":
            text = re.sub(r"\bclass\s+" + re.escape(src_cls) + r"\b", f"class {dst_cls}", text)
            for fname, fval in (("id", course_id), ("title", title), ("description", description)):
                pat = re.compile(
                    r"(" + fname + r"\s*:\s*str\s*=\s*cfg_field\(\s*)([\x22\x27])(?:[^\x22\x27]*)\2"
                )
                text = pat.sub(lambda m, v=fval: m.group(1) + repr(v), text, count=1)
            if '"derived"' not in text and "'derived'" not in text:
                tag_pat = re.compile(
                    r"(tags\s*:\s*list\[str\]\s*=\s*cfg_field\(\s*default_factory=lambda:\s*\[)([^\]]*)(\])"
                )
                text = tag_pat.sub(
                    lambda m: m.group(1) + m.group(2) + (", " if m.group(2).strip() else "") + "'derived'" + m.group(3),
                    text,
                    count=1,
                )
        elif rel == "__init__.py":
            text = re.sub(r"\b" + re.escape(src_cls) + r"\b", dst_cls, text)
            text = re.sub(r"^#\s*template:.*\n?", "", text, count=1)
            text = f"# template: derive\n# derived_from: {src_id}\n" + text
        elif rel.endswith(".py"):
            text = re.sub(r"\b" + re.escape(src_cls) + r"\b", dst_cls, text)

        out[rel] = text
    return out


def _render_derive_package_from_legacy(
    *,
    course_id: str,
    title: str,
    description: str,
    source_entry: Any,
    active_robot: str,
) -> dict[str, str]:
    """Create a standalone 5-file course package delegating to a legacy single-file experiment."""
    src_cfg = source_entry.make_cfg()
    src_cls_name = type(src_cfg).__name__
    src_stem = Path(source_entry.file_path).stem
    cls_name = _class_name_for(course_id)
    has_train = source_entry.train_fn is not None

    rewards_py = f'''"""课程奖励入口 — {course_id}（派生自 {source_entry.id}）。"""

from __future__ import annotations

import experiments.{src_stem} as _base

DEFAULT_REWARD_WEIGHTS: dict[str, float] = dict(_base.{src_cls_name}().rewards)
'''

    terminations_py = f'''"""课程终止条件入口 — {course_id}（派生自 {source_entry.id}）。"""

from __future__ import annotations

from typing import Any, Callable

from core.robot_spec import RobotSpec


def build_terminations(cfg: Any, spec: RobotSpec) -> dict[str, Callable]:
    """默认沿用源课程终止条件；如需在本派生课程中覆写可在此定义并在 env.py 中替换。"""
    return {{}}
'''

    scene_py = f'''"""课程场景入口 — {course_id}（派生自 {source_entry.id}）。"""

from __future__ import annotations

from typing import Any

from core.task_env import SceneHooks
from tasks.terrains import BaseTerrain, FlatTerrain


def build_terrain(cfg: Any) -> BaseTerrain:
    return FlatTerrain()


def build_scene_hooks(cfg: Any, spec: Any) -> SceneHooks | None:
    return None
'''

    config_py = f'''"""课程核心参数 — {course_id}（派生自 {source_entry.id}）。"""

from __future__ import annotations

from dataclasses import dataclass

from core.config import cfg_field, register_experiment
import experiments.{src_stem} as _base

from .rewards import DEFAULT_REWARD_WEIGHTS


@register_experiment
@dataclass
class {cls_name}(_base.{src_cls_name}):
    id: str = cfg_field({course_id!r}, group="meta", readonly=True)
    title: str = cfg_field({title!r}, group="meta", readonly=True)
    description: str = cfg_field({description!r}, group="meta", readonly=True)
    robot: str = cfg_field({active_robot!r}, group="meta", readonly=True)
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: dict(DEFAULT_REWARD_WEIGHTS),
        group="rewards",
    )
    tags: list[str] = cfg_field(
        default_factory=lambda: list(dict.fromkeys([*_base.{src_cls_name}().tags, "derived"])),
        group="meta",
    )
'''

    env_py = f'''"""课程环境总装入口 — {course_id}（派生自 {source_entry.id}）。"""

from __future__ import annotations

from core.task_env import TaskEnv
import experiments.{src_stem} as _base

from .config import {cls_name}


def build_env(cfg: {cls_name}, *, sim_backend: str = "isaac", device: str = "cuda:0") -> TaskEnv:
    env = _base.build_env(cfg, sim_backend=sim_backend, device=device)
    return env


def build_algo(cfg: {cls_name}, env: TaskEnv):
    return _base.build_algo(cfg, env)
'''

    files: dict[str, str] = {
        "config.py": config_py,
        "scene.py": scene_py,
        "rewards.py": rewards_py,
        "terminations.py": terminations_py,
        "env.py": env_py,
    }
    train_import = ""
    train_export_item = ""
    if has_train:
        files["train.py"] = f'''"""课程自定义训练循环 — {course_id}（派生自 {source_entry.id}）。"""

from __future__ import annotations

import experiments.{src_stem} as _base

from .config import {cls_name}


def train(
    s,
    cfg: {cls_name},
    *,
    from_ckpt: str | None = None,
    transfer_mode: str = "auto",
):
    return _base.train(s, cfg, from_ckpt=from_ckpt, transfer_mode=transfer_mode)
'''
        train_import = "from .train import train\n"
        train_export_item = '    "train",\n'

    files["__init__.py"] = f'''# template: derive
# derived_from: {source_entry.id}
"""Derived course package `{course_id}` based on `{source_entry.id}` ({active_robot})."""

from .config import {cls_name}
from .env import build_algo, build_env
from .rewards import DEFAULT_REWARD_WEIGHTS
from .scene import build_scene_hooks, build_terrain
from .terminations import build_terminations
{train_import}
__all__ = [
    "{cls_name}",
    "DEFAULT_REWARD_WEIGHTS",
    "build_terrain",
    "build_scene_hooks",
    "build_terminations",
    "build_env",
    "build_algo",
{train_export_item}]
'''
    return files


def _render_flat_course_package(
    *,
    mode: str,
    course_id: str,
    title: str,
    description: str,
    spec: Any,
    enable_dr: bool,
    enable_curriculum: bool,
    control_mode: str,
) -> dict[str, str]:
    """Render a clean 5-file (+ optional train.py) FlatTerrain course package wired to robot 5 fixed entries."""
    robot_id = spec.name
    cls_name = _class_name_for(course_id)
    fix_root = bool(spec.fix_root_link)
    nom_h = float(getattr(spec, "effective_nominal_height", spec.spawn_pos[2]))
    min_h = round(float(getattr(spec, "effective_min_eval_height", 0.45 * nom_h)), 4)
    max_h = round(max(1.5, nom_h * 2.6), 4)
    h_lo = round(max(0.12, nom_h * 0.85), 4)
    h_hi = round(max(h_lo + 0.04, nom_h * 1.08), 4)

    actuated, passive = _classify_spec_groups(spec, control_mode)
    contact_names = [cg.name for cg in spec.contact_groups]
    has_illegal = any(cg.illegal for cg in spec.contact_groups)
    use_contact = (not fix_root) and bool(contact_names)

    if fix_root:
        cart_g = next((g for g in actuated if g["is_cart"]), None)
        if passive:
            pg = passive[0]["name"]
            rewards_dict_lit = """{
    "upright": 2.5,
    "alive": 1.0,
    "action_rate": -0.02,
    "action_smoothness": -0.01,
    "torque_l2": -1e-4,
    "joint_vel_l2": -5e-4,
}"""
            extra_rew_line = f'        "upright": lambda s: torch.cos(s.joint_pos({pg!r})).mean(dim=-1),'
            term_entries = [f'        "passive_limit": lambda s: s.joint_pos({pg!r}).abs().max(dim=-1).values > 0.8,']
            if cart_g is not None:
                bounds = [min(abs(lo), abs(hi)) for lo, hi in cart_g["limits"] if 0.05 < min(abs(lo), abs(hi)) < 1e4]
                clim = round(0.95 * min(bounds), 4) if bounds else 2.0
                term_entries.append(
                    f'        "cart_limit": lambda s: s.joint_pos({cart_g["name"]!r}).abs().max(dim=-1).values > {clim},'
                )
            eval_suites_lit = '["cartpole_hold"]'
        else:
            rewards_dict_lit = """{
    "alive": 1.0,
    "action_rate": -0.02,
    "action_smoothness": -0.01,
    "torque_l2": -1e-4,
    "joint_vel_l2": -5e-4,
}"""
            extra_rew_line = ""
            term_entries = []
            eval_suites_lit = '["balance"]'
        if use_contact and has_illegal:
            term_entries.append('        "contact": illegal_contact,')
        cmd_expr = "CartpoleCommandSampler()"
    else:
        rewards_dict_lit = """{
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
        extra_rew_line = ""
        term_entries = [
            '        "tilt": tilt_limit,',
            f'        "height": make_height_bounds(min_height={min_h}, max_height={max_h}),',
        ]
        if use_contact and has_illegal:
            term_entries.append('        "contact": illegal_contact,')
        eval_suites_lit = '["balance", "vel_track"]'
        cmd_expr = f"PlanarVel6DCommandSampler(height_range=({h_lo}, {h_hi}))"

    tags = [robot_id, "flat", mode]
    if enable_dr:
        tags.append("dr")
    if enable_curriculum:
        tags.append("curriculum")

    extra_cfg_fields = ""
    if mode == "custom_loop":
        extra_cfg_fields = """    eval_interval: int = cfg_field(20, group="training", min_val=0, max_val=500)
    rollback_drop_ratio: float = cfg_field(0.35, group="loop", min_val=0.05, max_val=0.95)
"""

    rewards_py = f'''"""课程奖励入口 — {course_id}（默认权重表 + 奖励公式合一）。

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

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {rewards_dict_lit}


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
{extra_rew_line}
    }}
    return {{k: all_reward_fns[k] for k in cfg.rewards if k in all_reward_fns}}
'''

    terminations_py = f'''"""课程终止条件入口 — {course_id}。

定义摔倒倾角、高度越界、限位或非法接触等提前终止条件；仅影响本课程。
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

    scene_py = f'''"""课程场景入口 — {course_id}。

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
    return {cmd_expr}


def build_scene_hooks(cfg: Any, spec: RobotSpec) -> SceneHooks | None:
    """可选进阶场景钩子（默认 None 零开销；可接入风场、动态刚体、铰链、弹簧/牵引绳）。"""
    return None
'''

    config_py = f'''"""课程核心参数 — {course_id} ({robot_id})。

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
    id: str = cfg_field({course_id!r}, group="meta", readonly=True)
    title: str = cfg_field({title!r}, group="meta", readonly=True)
    description: str = cfg_field({description!r}, group="meta", readonly=True)
    robot: str = cfg_field({robot_id!r}, group="meta", readonly=True)
    num_envs: int = cfg_field(256, group="training", min_val=1, max_val=4096)
    total_iters: int = cfg_field(60, group="training", min_val=1, max_val=5000)
    steps_per_env: int = cfg_field(24, group="training", min_val=4, max_val=256)
    control_mode: str = cfg_field({control_mode!r}, group="control", description="控制器模式 (default / position_pd / direct_torque)")
    enable_dr: bool = cfg_field({bool(enable_dr)!r}, group="dr", description="启用域随机化（由 robots/{robot_id}/dr.py 定义）")
    dr_scale: float = cfg_field(1.0, group="dr", min_val=0.0, max_val=2.0, description="域随机化整体强度系数")
{extra_cfg_fields}    algo: AlgoCfg = field(default_factory=lambda: AlgoCfg(hidden_dims=[256, 128, 64], lr=3e-4))
    rewards: dict[str, float] = cfg_field(
        default_factory=lambda: dict(DEFAULT_REWARD_WEIGHTS),
        group="rewards",
    )
    eval_suites: list[str] = cfg_field(default_factory=lambda: {eval_suites_lit}, group="eval")
    tags: list[str] = cfg_field(default_factory=lambda: {tags!r}, group="meta")
'''

    curr_import = "from core.curriculum import CurriculumManager, CurriculumStage\n" if enable_curriculum else ""
    if enable_curriculum:
        if fix_root:
            curr_block = """    curriculum = CurriculumManager(
        [
            CurriculumStage(name="s0_easy", difficulty=0.3, min_stage_s=5.0, min_episodes=16, min_survival=0.75, params={"reward.action_rate": -0.01}),
            CurriculumStage(name="s1_target", difficulty=1.0, min_stage_s=10.0, min_episodes=32, min_survival=0.85, params={"reward.action_rate": -0.02}),
        ]
    )"""
        else:
            curr_block = """    curriculum = CurriculumManager(
        [
            CurriculumStage(name="s0_easy", difficulty=0.3, min_stage_s=5.0, min_episodes=16, min_survival=0.75, params={"command.vx_range": (-0.3, 0.4)}),
            CurriculumStage(name="s1_target", difficulty=1.0, min_stage_s=10.0, min_episodes=32, min_survival=0.85, params={"command.vx_range": (-0.6, 1.0)}),
        ]
    )"""
    else:
        curr_block = "    curriculum = None"

    env_py = f'''"""课程环境总装入口 — {course_id} ({robot_id})。

串联机器人 5 个固定入口（spec / sensors / observations / control / dr）
与本课程的 scene / rewards / terminations 及可选课程推进。
"""

from __future__ import annotations

{curr_import}from core.task_env import TaskEnv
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
{curr_block}
    return TaskEnv(
        robot_spec=spec,
        sensors=build_sensors(cfg, spec),
        obs_pipeline=build_obs_pipeline(cfg, spec),
        control_pipeline=build_control_pipeline(cfg, spec, control_mode=getattr(cfg, "control_mode", "default")),
        rewards=build_rewards(cfg, spec),
        reward_weights=cfg.rewards,
        terminations=build_terminations(cfg, spec),
        command_sampler=build_command_sampler(cfg, spec),
        terrain=build_terrain(cfg),
        dr_pipeline=build_dr_pipeline(cfg, spec),
        curriculum=curriculum,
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

    files: dict[str, str] = {
        "config.py": config_py,
        "scene.py": scene_py,
        "rewards.py": rewards_py,
        "terminations.py": terminations_py,
        "env.py": env_py,
    }
    train_import = ""
    train_all_entry = ""
    if mode == "custom_loop":
        files["train.py"] = f'''"""课程自定义训练循环 — {course_id} ({robot_id})。

显式研究训练循环：支持动态学习率/权重调度、定期物理评估、最佳权重保存与退化自动回滚。
"""

from __future__ import annotations

import copy
from typing import Any

from core.session import LabSession
from eval.suite import evaluate_policy

from .config import {cls_name}
from .env import build_algo, build_env


def train(
    s: LabSession,
    cfg: {cls_name},
    *,
    from_ckpt: str | None = None,
    transfer_mode: str = "auto",
) -> dict[str, Any]:
    """显式研究训练循环。"""
    env = build_env(cfg, sim_backend="isaac", device=s.device)
    algo = build_algo(cfg, env)
    s.write_json("interface_schema.json", env.get_interface_schema())

    if from_ckpt:
        s.load_checkpoint(from_ckpt, model=algo.policy, algo=algo, env=env, transfer_mode=transfer_mode)

    best_ret = -1e9
    best_snapshot: dict[str, Any] | None = None
    rollback_count = 0
    mid_iter = max(1, cfg.total_iters // 2)

    try:
        for it in s.iterations(cfg.total_iters):
            if it == mid_iter:
                algo.scale_lr(0.75)

            rollout = algo.collect_rollout(env, cfg.steps_per_env)
            stats = algo.update(rollout)
            ep_ret = float(stats.get("rollout/ep_return", stats.get("rollout/mean_reward", 0.0)))
            rolled_back = 0.0

            if best_snapshot is None or ep_ret >= best_ret:
                best_ret = ep_ret
                best_snapshot = copy.deepcopy(algo.state_dict())
                s.save_checkpoint(algo, name="model_best.pt", env=env, is_best=True)
            elif best_ret > 1.0 and ep_ret < best_ret * (1.0 - cfg.rollback_drop_ratio):
                algo.load_state_dict(best_snapshot, load_optimizer=False)
                algo.scale_lr(0.5)
                rollback_count += 1
                rolled_back = 1.0

            if cfg.eval_interval > 0 and (it + 1) % cfg.eval_interval == 0:
                ev = evaluate_policy(env, algo.policy, suites=cfg.eval_suites, steps_per_suite=60, out_dir=s.run_dir)
                stats["eval_score"] = float(ev["score"])
                stats["eval/score"] = float(ev["score"])
                stats["eval/survival_rate"] = float(ev["survival_rate"])

            stats["loop/rollback_triggered"] = rolled_back
            stats["loop/rollback_count"] = float(rollback_count)
            s.log(it, stats)

            if cfg.save_interval > 0 and (it + 1) % cfg.save_interval == 0:
                s.save_checkpoint(algo, name=f"iter_{{it + 1}}.pt", env=env)

        ckpt_name = "model_stopped.pt" if getattr(s, "should_stop", False) else "model_final.pt"
        final_ckpt = s.save_checkpoint(algo, name=ckpt_name, env=env)
        return {{"final_ckpt": str(final_ckpt), "best_return": best_ret, "rollback_count": rollback_count}}
    finally:
        env.close()
'''
        train_import = "from .train import train\n"
        train_all_entry = '    "train",\n'

    files["__init__.py"] = f'''# template: {mode}
"""Course package `{course_id}` for `{robot_id}`."""

from .config import {cls_name}
from .env import build_algo, build_env
from .rewards import DEFAULT_REWARD_WEIGHTS, build_rewards
from .scene import build_command_sampler, build_scene_hooks, build_terrain
from .terminations import build_terminations
{train_import}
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
{train_all_entry}]
'''
    return files


def create_course(payload: dict[str, Any]) -> dict[str, Any]:
    """Create a validated 5-file (+ optional train.py) Course Package `experiments/<course_id>/`."""
    from core.config import discover_experiments

    mode = str(payload.get("mode", "flat_standard")).strip().lower()
    if mode not in ("derive", "flat_standard", "custom_loop"):
        raise ValueError(f"Unsupported mode '{mode}': expected 'derive', 'flat_standard', or 'custom_loop'.")

    course_id = str(payload.get("course_id", "")).strip()
    if not COURSE_ID_RE.match(course_id) or course_id in RESERVED_IDS or keyword.iskeyword(course_id):
        raise ValueError(
            f"Invalid course_id '{course_id}': must match ^[a-z][a-z0-9_]{{2,40}}$ and not be a reserved name."
        )

    active_id, spec = _active_robot_context()
    existing = discover_experiments(EXPERIMENTS_DIR, reload=True)
    target_pkg_dir = (EXPERIMENTS_DIR / course_id).resolve()
    target_single = (EXPERIMENTS_DIR / f"{course_id}.py").resolve()
    if course_id in existing or target_pkg_dir.exists() or target_single.exists():
        raise ValueError(f"Course '{course_id}' already exists.")

    title = str(payload.get("title") or f"{course_id} ({active_id})").strip()
    description = str(payload.get("description") or f"{mode} course package for {active_id}").strip()

    if mode == "derive":
        source_id = str(payload.get("source_id", "")).strip()
        if not source_id or source_id not in existing:
            raise ValueError(f"Unknown source_id '{source_id}' for derive mode.")
        src_entry = existing[source_id]
        src_robot = str(src_entry.robot or getattr(src_entry.make_cfg(), "robot", ""))
        if src_robot != active_id:
            raise ValueError(f"Source course '{source_id}' belongs to '{src_robot}', not active robot '{active_id}'.")
        if src_entry.metadata.get("is_package") and src_entry.metadata.get("package_dir"):
            files_map = _render_derive_package_from_package(
                course_id=course_id,
                title=title,
                description=description,
                source_entry=src_entry,
                active_robot=active_id,
            )
        else:
            files_map = _render_derive_package_from_legacy(
                course_id=course_id,
                title=title,
                description=description,
                source_entry=src_entry,
                active_robot=active_id,
            )
    else:
        enable_dr = bool(payload.get("enable_dr", False))
        enable_curriculum = bool(payload.get("enable_curriculum", False))
        control_mode = str(payload.get("control_mode", "default")).strip().lower()
        if control_mode not in ("default", "position_pd", "direct_torque"):
            raise ValueError(f"Unsupported control_mode '{control_mode}'.")
        if not _robot_has_fixed_entries(active_id):
            raise RuntimeError(
                f"Active robot '{active_id}' is missing one of the 5 fixed entry files "
                f"(spec/sensors/observations/control/dr.py) under robots/{active_id}/."
            )
        files_map = _render_flat_course_package(
            mode=mode,
            course_id=course_id,
            title=title,
            description=description,
            spec=spec,
            enable_dr=enable_dr,
            enable_curriculum=enable_curriculum,
            control_mode=control_mode,
        )

    for rel_name, code in files_map.items():
        if rel_name.endswith(".py"):
            compile(code, str(target_pkg_dir / rel_name), "exec")

    target_pkg_dir.mkdir(parents=True, exist_ok=False)
    mod_name = f"experiments.{course_id}"
    try:
        for rel_name, code in files_map.items():
            _atomic_write_text(target_pkg_dir / rel_name, code)

        if str(RESEARCH_DIR) not in sys.path or sys.path[0] != str(RESEARCH_DIR):
            sys.path.insert(0, str(RESEARCH_DIR))
        importlib.invalidate_caches()
        prefix = f"{mod_name}."
        for k in [m for m in list(sys.modules.keys()) if m == mod_name or m.startswith(prefix)]:
            sys.modules.pop(k, None)
        importlib.import_module(mod_name)
        refreshed = discover_experiments(EXPERIMENTS_DIR, reload=True, strict=False)
        if course_id not in refreshed:
            raise RuntimeError(f"Generated course package {target_pkg_dir.name}/ did not register experiment '{course_id}'.")
        entry = refreshed[course_id]
        summary = entry.to_summary()
    except Exception:
        prefix = f"{mod_name}."
        for k in [m for m in list(sys.modules.keys()) if m == mod_name or m.startswith(prefix)]:
            sys.modules.pop(k, None)
        if target_pkg_dir.exists():
            shutil.rmtree(target_pkg_dir, ignore_errors=True)
        raise

    cfg_path = target_pkg_dir / "config.py"
    pkg_rel = f"experiments/{course_id}"
    return {
        "ok": True,
        "id": course_id,
        "title": title,
        "description": description,
        "robot": active_id,
        "mode": mode,
        "is_package": True,
        "package_dir": str(target_pkg_dir),
        "package_rel": pkg_rel,
        "course_files": _collect_course_files(target_pkg_dir, pkg_rel),
        "file_path": str(cfg_path),
        "rel_path": f"{pkg_rel}/config.py",
        "experiment": summary,
    }


def delete_course(course_id: str) -> dict[str, Any]:
    """Delete course package `experiments/<cid>/` or legacy `experiments/<cid>.py` (never deletes last course or data/runs/)."""
    cid = str(course_id or "").strip()
    if not re.match(r"^[a-z][a-z0-9_]{1,40}$", cid) or cid in RESERVED_IDS:
        raise ValueError(f"Invalid course_id '{cid}'")

    listing = list_courses()
    courses = listing["courses"]
    active_ids = {c["id"]: c for c in courses}
    if cid not in active_ids:
        raise ValueError(f"Course '{cid}' does not belong to active robot '{listing['robot']}'.")
    if len(courses) <= 1:
        raise ValueError("至少保留 1 个课程，无法删除最后一个课程。")

    info = active_ids[cid]
    if info.get("is_package"):
        target_dir = (EXPERIMENTS_DIR / cid).resolve()
        actual_dir = Path(info["package_dir"]).resolve()
        if actual_dir != target_dir or not target_dir.is_dir():
            raise ValueError(f"Refusing to delete non-standard course package: {actual_dir}")
        shutil.rmtree(target_dir)
    else:
        target_path = (EXPERIMENTS_DIR / f"{cid}.py").resolve()
        actual_path = Path(info["file_path"]).resolve()
        if actual_path != target_path or not target_path.exists():
            raise ValueError(f"Refusing to delete non-standard course file: {actual_path}")
        target_path.unlink()

    mod_name = f"experiments.{cid}"
    prefix = f"{mod_name}."
    for k in [m for m in list(sys.modules.keys()) if m == mod_name or m.startswith(prefix)]:
        sys.modules.pop(k, None)
    try:
        from core.config import EXPERIMENT_REGISTRY

        EXPERIMENT_REGISTRY.pop(cid, None)
    except Exception:
        pass
    return {
        "ok": True,
        "deleted": cid,
        "robot": listing["robot"],
        "remaining": len(courses) - 1,
    }


__all__ = ["list_courses", "create_course", "delete_course"]
