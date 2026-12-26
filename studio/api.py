"""HTTP REST API & Static Web Cockpit server for RL-Lab v3 Studio (stdlib only).

Serves /workspace/v3/studio/web/ static assets AND complete JSON REST API including:
- Dynamic @dataclass experiment schemas via subprocess `research/cli.py list-experiments --json`
- Column-name transfer preview via `research/cli.py preview-transfer`
- Smoke / Run / Sweep enqueueing & live pause/resume/save_stop/stop/cancel control
- Multi-run comparison with standardized physical metrics, overlaid curves, Config Diff & Git Diff
- HTTP 206 Partial Content byte-range MP4 video streaming for synchronized multi-run playback
- Model starring/labeling, interface_schema inspection, ONNX/TorchScript/Bundle export & download
- Independent VNC 3D viewer control & 1/2-way GPU concurrency toggle
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import difflib
from email.parser import BytesParser
from email.policy import default as email_default_policy
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from . import (
    CLI_SCRIPT,
    CODE_SERVER_BIN,
    CODE_SERVER_DATA_DIR,
    CODE_SERVER_URL,
    CODE_WORKSPACE_FILE,
    CODE_WORKSPACE_PREFS_FILE,
    DATA_DIR,
    EXPORTS_DIR,
    PIDS_DIR,
    PYTHON_BIN,
    RESEARCH_DIR,
    RUNS_DIR,
    TENSORBOARD_URL,
    V3_ROOT,
    VNC_URL,
    WEB_DIR,
    ensure_dirs,
    extract_json_payload,
    read_json,
    read_text_tail,
    safe_child,
    safe_id,
    write_json_atomic,
)
from .queue_worker import STANDARD_CKPT_NAMES, discover_checkpoints, extract_eval_score
from .store import StudioStore
from .telemetry import (
    collect_telemetry,
    get_worker_config,
    get_worker_status,
    save_worker_config,
)
from .viewer_ctl import manage_viewer, resolve_checkpoint, viewer_status, vnc_listening

_EXP_CACHE_LOCK = threading.Lock()
_EXP_CACHE: dict[str, Any] = {"data": None, "ts": 0.0}
_EXP_CACHE_TTL = 15.0

_COURSE_CACHE_LOCK = threading.Lock()
_COURSE_CACHE: dict[str, Any] = {"data": None, "ts": 0.0}
_COURSE_CACHE_TTL = 30.0

# Single-robot-per-platform: the active robot is discovered from research/cli.py
# (`list-experiments --json` top-level `robot`, or `robot-info --json`) and cached.
_ROBOT_LOCK = threading.Lock()
_ROBOT_CACHE: dict[str, Any] = {"data": None, "ts": 0.0, "refreshing": False}
_ROBOT_STALE_SEC = 120.0

_GIT_LOCK = threading.Lock()
_GIT_CACHE: dict[str, Any] = {"data": None, "ts": 0.0}
_GIT_TTL = 5.0

CODE_SERVER_REMOTE_CLI = (
    CODE_SERVER_BIN.parent.parent / "lib" / "vscode" / "bin" / "remote-cli" / "code-server"
)
_CODE_OPEN_LOCK = threading.Lock()
_CODE_OPEN_SEQ = 0
_WORKSPACE_LOCK = threading.Lock()


def _read_active_robot_fast() -> str | None:
    """Resolve active robot name cleanly without spawning a subprocess (cached or AST parse)."""
    cached = _ROBOT_CACHE.get("data")
    if isinstance(cached, dict) and cached.get("name"):
        return str(cached["name"])
    ar_file = RESEARCH_DIR / "active_robot.py"
    if ar_file.is_file():
        try:
            tree = ast.parse(ar_file.read_text(encoding="utf-8", errors="replace"))
            for node in tree.body:
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if node.target.id == "ACTIVE_ROBOT" and isinstance(node.value, ast.Constant):
                        val = node.value.value
                        if isinstance(val, str) and val.strip():
                            return val.strip()
                        return None
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "ACTIVE_ROBOT":
                            if isinstance(node.value, ast.Constant):
                                val = node.value.value
                                if isinstance(val, str) and val.strip():
                                    return val.strip()
                                return None
        except (OSError, SyntaxError):
            pass
    return None


def _load_workspace_prefs() -> dict[str, Any]:
    raw = read_json(CODE_WORKSPACE_PREFS_FILE)
    if isinstance(raw, dict):
        return {"show_core": bool(raw.get("show_core", False))}
    return {"show_core": False}


def _save_workspace_prefs(prefs: dict[str, Any]) -> None:
    CODE_SERVER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(CODE_WORKSPACE_PREFS_FILE, {"show_core": bool(prefs.get("show_core", False))})


def _script_belongs_to_active_robot(py_path: Path, active_robot: str, active_exp_names: set[str]) -> bool:
    name = py_path.name
    if name in ("_common.py", "__init__.py"):
        return True
    if name in active_exp_names or name.startswith(active_robot):
        return True
    try:
        head = py_path.read_text(encoding="utf-8", errors="replace")[:4000]
    except OSError:
        return False
    if f'"{active_robot}"' in head or f"'{active_robot}'" in head or "ACTIVE_ROBOT" in head:
        other_robots = set()
        robots_dir = RESEARCH_DIR / "robots"
        if robots_dir.is_dir():
            for sub in robots_dir.iterdir():
                if sub.is_dir() and sub.name != active_robot and not sub.name.startswith((".", "__")):
                    other_robots.add(sub.name)
        for other in other_robots:
            if (
                f'robot: str = "{other}"' in head
                or f"robot: str = '{other}'" in head
                or f'robot="{other}"' in head
                or f"robot='{other}'" in head
            ):
                return False
        return True
    return False


def _package_belongs_to_active_robot(pkg_dir: Path, active_robot: str, active_exp_ids: set[str]) -> bool:
    if pkg_dir.name in active_exp_ids or pkg_dir.name.startswith(active_robot):
        return True
    cfg_py = pkg_dir / "config.py"
    if cfg_py.is_file():
        return _script_belongs_to_active_robot(cfg_py, active_robot, {f"{x}.py" for x in active_exp_ids})
    init_py = pkg_dir / "__init__.py"
    if init_py.is_file():
        return _script_belongs_to_active_robot(init_py, active_robot, {f"{x}.py" for x in active_exp_ids})
    return False


_ROBOT_FIXED_ENTRIES: list[tuple[str, str, str]] = [
    ("spec", "构型", "spec.py"),
    ("sensors", "传感器", "sensors.py"),
    ("observations", "观测", "observations.py"),
    ("control", "控制器", "control.py"),
    ("dr", "DR", "dr.py"),
]

_BUILTIN_CORE_REFS: list[dict[str, str]] = [
    {"path": "core/obs_pipeline.py", "name": "obs_pipeline.py", "label": "观测管道", "category": "core"},
    {"path": "core/control_pipeline.py", "name": "control_pipeline.py", "label": "控制器与映射", "category": "core"},
    {"path": "core/sensors.py", "name": "sensors.py", "label": "内置传感器", "category": "core"},
    {"path": "core/dr_pipeline.py", "name": "dr_pipeline.py", "label": "域随机化", "category": "core"},
    {"path": "core/curriculum.py", "name": "curriculum.py", "label": "课程学习", "category": "core"},
    {"path": "core/task_env.py", "name": "task_env.py", "label": "环境与场景钩子", "category": "core"},
    {"path": "tasks/rewards.py", "name": "rewards.py", "label": "内置奖励积木", "category": "tasks"},
    {"path": "tasks/terminations.py", "name": "terminations.py", "label": "内置终止积木", "category": "tasks"},
    {"path": "tasks/commands.py", "name": "commands.py", "label": "内置指令采样", "category": "tasks"},
    {"path": "tasks/terrains.py", "name": "terrains.py", "label": "内置地形基类", "category": "tasks"},
    {"path": "eval/suite.py", "name": "suite.py", "label": "统一评估", "category": "eval"},
    {"path": "eval/sim2sim.py", "name": "sim2sim.py", "label": "MuJoCo Sim2Sim", "category": "eval"},
]


def _available_core_refs() -> list[dict[str, str]]:
    return [dict(item) for item in _BUILTIN_CORE_REFS if (RESEARCH_DIR / item["path"]).is_file()]


def _ensure_user_workspace_dir(r_dir: Path) -> Path:
    ws_dir = r_dir / "workspace"
    if not ws_dir.exists():
        try:
            (ws_dir / "configs").mkdir(parents=True, exist_ok=True)
            (ws_dir / "resources").mkdir(parents=True, exist_ok=True)
            init_f = ws_dir / "__init__.py"
            if not init_f.exists():
                init_f.write_text('"""用户自由工作区（跨课程复用的自研代码、配置与资源）。"""\n', encoding="utf-8")
        except OSError:
            pass
    return ws_dir


def _list_workspace_quick_files(r_dir: Path, limit: int = 12) -> list[dict[str, str]]:
    ws_dir = r_dir / "workspace"
    if not ws_dir.is_dir():
        return []
    out: list[dict[str, str]] = []
    for p in sorted(ws_dir.rglob("*"), key=lambda x: x.as_posix()):
        if not p.is_file() or p.is_symlink():
            continue
        rel_parts = p.relative_to(ws_dir).parts
        if any(pt.startswith(".") or pt == "__pycache__" for pt in rel_parts):
            continue
        if p.name == "__init__.py" or p.suffix.lower() not in (".py", ".yaml", ".yml", ".json", ".toml", ".md", ".txt"):
            continue
        out.append({"name": "/".join(rel_parts), "path": p.relative_to(r_dir).as_posix()})
        if len(out) >= limit:
            break
    return out


def sync_code_workspace(show_core: bool | None = None) -> dict[str, Any]:
    """Generate/update /workspace/v3/data/code-server-data/research.code-workspace outside Git."""
    with _WORKSPACE_LOCK:
        prefs = _load_workspace_prefs()
        if show_core is not None:
            prefs["show_core"] = bool(show_core)
            _save_workspace_prefs(prefs)
        show_core_val = bool(prefs.get("show_core", False))

        active_robot = _read_active_robot_fast()
        r_dir = RESEARCH_DIR.resolve() if RESEARCH_DIR.exists() else RESEARCH_DIR
        r_posix = r_dir.as_posix().rstrip("/")
        ws_dir = _ensure_user_workspace_dir(r_dir)
        robot_dir = r_dir / "robots" / active_robot if active_robot else None
        has_active_robot = bool(active_robot and robot_dir is not None and robot_dir.is_dir())

        if has_active_robot and robot_dir is not None:
            folders: list[dict[str, str]] = [
                {"name": f"当前机器人 ({active_robot})", "path": robot_dir.as_posix()},
                {"name": "课程包", "path": (r_dir / "experiments").as_posix()},
                {"name": "我的工作区 (workspace)", "path": ws_dir.as_posix()},
                {"name": "RL 算法", "path": (r_dir / "algos").as_posix()},
            ]
            if show_core_val:
                folders.extend(
                    [
                        {"name": "观测与控制引擎 (core)", "path": (r_dir / "core").as_posix()},
                        {"name": "内置任务积木 (tasks)", "path": (r_dir / "tasks").as_posix()},
                        {"name": "评估与 Sim2Sim (eval)", "path": (r_dir / "eval").as_posix()},
                    ]
                )
        else:
            folders = [{"name": "research", "path": r_posix}]

        files_exclude: dict[str, bool] = {
            "**/__pycache__": True,
            "**/*.pyc": True,
            "**/.pytest_cache": True,
            "**/__init__.py": True,
            "**/.gitkeep": True,
        }
        excluded_exps: list[str] = []
        if has_active_robot and active_robot:
            active_exp_names: set[str] = set()
            active_exp_ids: set[str] = set()
            exp_cache = _EXP_CACHE.get("data")
            if isinstance(exp_cache, dict):
                for e in exp_cache.get("experiments") or []:
                    if not isinstance(e, dict):
                        continue
                    fp = e.get("file")
                    if fp:
                        active_exp_names.add(Path(str(fp)).name)
                    if e.get("id"):
                        active_exp_ids.add(str(e["id"]))
                        active_exp_names.add(f"{e['id']}.py")
            exp_dir = r_dir / "experiments"
            if exp_dir.is_dir():
                for pyf in sorted(exp_dir.glob("*.py")):
                    if pyf.name == "__init__.py":
                        continue
                    if not _script_belongs_to_active_robot(pyf, active_robot, active_exp_names):
                        files_exclude[pyf.name] = True
                        excluded_exps.append(pyf.name)
                for sub in sorted(exp_dir.iterdir(), key=lambda p: p.name):
                    if not sub.is_dir() or sub.name.startswith((".", "_")):
                        continue
                    if not _package_belongs_to_active_robot(sub, active_robot, active_exp_ids):
                        files_exclude[sub.name] = True
                        excluded_exps.append(f"{sub.name}/")

        if show_core_val:
            readonly_include: dict[str, bool] = {}
        else:
            readonly_include = {
                f"{r_posix}/core/**": True,
                f"{r_posix}/tasks/**": True,
                f"{r_posix}/eval/**": True,
                f"{r_posix}/cli.py": True,
                f"{r_posix}/course_manager.py": True,
                f"{r_posix}/onboarding.py": True,
                f"{r_posix}/robot_visual_config.py": True,
                f"{r_posix}/active_robot.py": True,
                "**/research/core/**": True,
                "**/research/tasks/**": True,
                "**/research/eval/**": True,
                "**/research/cli.py": True,
                "**/research/course_manager.py": True,
                "**/research/onboarding.py": True,
                "**/research/robot_visual_config.py": True,
                "**/research/active_robot.py": True,
            }

        workspace_doc: dict[str, Any] = {
            "folders": folders,
            "settings": {
                "files.exclude": files_exclude,
                "files.readonlyInclude": readonly_include,
                "python.defaultInterpreterPath": PYTHON_BIN,
                "python.analysis.extraPaths": [r_posix],
                "git.enabled": True,
                "git.path": "/usr/bin/git",
                "git.autorefresh": True,
                "git.openRepositoryInParentFolders": "always",
            },
        }

        CODE_SERVER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        new_text = json.dumps(workspace_doc, ensure_ascii=False, indent=2) + "\n"
        old_text = ""
        try:
            if CODE_WORKSPACE_FILE.is_file():
                old_text = CODE_WORKSPACE_FILE.read_text(encoding="utf-8", errors="replace")
        except OSError:
            old_text = ""
        changed = old_text != new_text
        if changed:
            tmp = CODE_WORKSPACE_FILE.with_name(
                f".{CODE_WORKSPACE_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(new_text, encoding="utf-8")
            os.replace(tmp, CODE_WORKSPACE_FILE)

        robot_files = []
        if has_active_robot and robot_dir is not None:
            for key, label, fname in _ROBOT_FIXED_ENTRIES:
                p = robot_dir / fname
                robot_files.append(
                    {
                        "key": key,
                        "label": label,
                        "name": fname,
                        "path": f"robots/{active_robot}/{fname}",
                        "exists": p.is_file(),
                    }
                )

        return {
            "ok": True,
            "workspace_path": CODE_WORKSPACE_FILE.as_posix(),
            "workspace_url": f"/code/?workspace={CODE_WORKSPACE_FILE.as_posix()}",
            "show_core": show_core_val,
            "readonly_core": not show_core_val,
            "robot": active_robot,
            "robot_files": robot_files,
            "workspace_dir": "workspace",
            "workspace_files": _list_workspace_quick_files(r_dir),
            "core_refs": _available_core_refs(),
            "folders": folders,
            "excluded_experiments": excluded_exps,
            "changed": changed,
        }


def _v3_code_server_port() -> int:
    try:
        return int(os.environ.get("RL_CODE_SERVER_PORT", "8085"))
    except ValueError:
        return 8085


def _v3_code_server_pids() -> set[int]:
    """Return PIDs strictly within this instance's code-server process tree."""
    if os.name != "posix":
        return set()
    procs: dict[int, tuple[int, str]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_txt = (entry / "stat").read_text(encoding="ascii", errors="replace")
            ppid = int(stat_txt.rsplit(")", 1)[1].split()[1])
            cmd = (
                (entry / "cmdline")
                .read_bytes()
                .replace(b"\x00", b" ")
                .decode("utf-8", errors="replace")
                .strip()
            )
            procs[pid] = (ppid, cmd)
        except (OSError, IndexError, ValueError):
            continue

    roots: set[int] = set()
    svc = read_json(PIDS_DIR / "studio_service.json")
    if isinstance(svc, dict):
        cs_info = (svc.get("children") or {}).get("code_server")
        if isinstance(cs_info, dict) and isinstance(cs_info.get("pid"), int):
            cpid = cs_info["pid"]
            if cpid in procs and "code-server" in procs[cpid][1]:
                roots.add(cpid)

    data_marker = str(CODE_SERVER_DATA_DIR)
    port_marker = f":{_v3_code_server_port()}"
    for pid, (_ppid, cmd) in procs.items():
        if "code-server" in cmd and (data_marker in cmd or port_marker in cmd):
            roots.add(pid)

    if not roots:
        return set()

    tree = set(roots)
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _cmd) in procs.items():
            if ppid in tree and pid not in tree:
                tree.add(pid)
                changed = True
    return tree


def _v3_code_server_ipc_sockets() -> list[Path]:
    """Return live listening /tmp/vscode-ipc-*.sock owned strictly by v3's code-server tree.

    Prioritizes active `extensionHost` sockets first (newest first), followed by
    main `code-server` sockets (newest first), so stale terminal/closed-tab sockets
    never crowd out a live workbench window.
    """
    if os.name != "posix":
        return []
    pids = _v3_code_server_pids()
    if not pids:
        return []

    inode_to_sock: dict[str, Path] = {}
    try:
        unix_lines = Path("/proc/net/unix").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in unix_lines[1:]:
        parts = line.split()
        if len(parts) >= 8 and parts[5] == "01" and parts[3] == "00010000":
            spath = parts[7]
            if spath.startswith("/tmp/vscode-ipc-") and spath.endswith(".sock"):
                inode_to_sock[parts[6]] = Path(spath)

    if not inode_to_sock:
        return []

    ext_host_pids: set[int] = set()
    for pid in pids:
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
            if "--type=extensionHost" in cmd:
                ext_host_pids.add(pid)
        except OSError:
            continue

    owned: dict[str, tuple[bool, Path]] = {}
    for pid in pids:
        is_ext = pid in ext_host_pids
        fd_dir = Path(f"/proc/{pid}/fd")
        try:
            for fd in fd_dir.iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target.startswith("socket:[") and target.endswith("]"):
                    ino = target[8:-1]
                    sock_p = inode_to_sock.get(ino)
                    if sock_p is not None:
                        key = str(sock_p)
                        prev = owned.get(key)
                        owned[key] = ((prev[0] if prev else False) or is_ext, sock_p)
        except OSError:
            continue

    def _sort_key(item: tuple[bool, Path]) -> tuple[int, float]:
        is_ext, p = item
        try:
            mt = p.stat().st_mtime
        except OSError:
            mt = 0.0
        return (1 if is_ext else 0, mt)

    candidates = [p for _is_ext, p in sorted(owned.values(), key=_sort_key, reverse=True)]
    live: list[Path] = []
    for sock_p in candidates[:32]:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(0.15)
                s.connect(str(sock_p))
            live.append(sock_p)
        except OSError:
            continue
    return live


def _dispatch_code_goto(goto_target: str, sockets: list[Path]) -> list[str]:
    """Broadcast `--reuse-window --goto` across all live IPC sockets in parallel.

    code-server often retains multiple live IPC sockets (stale closed tabs, PTY
    hooks, or multiple open browser tabs) that all return exit code 0 even when
    only one of them maps to the user's active workbench iframe. Broadcasting in
    parallel ensures every live workbench receives the jump in ~150-250ms.
    """
    if not sockets:
        return []
    cli_bin = (
        CODE_SERVER_REMOTE_CLI
        if (CODE_SERVER_REMOTE_CLI.is_file() and os.access(CODE_SERVER_REMOTE_CLI, os.X_OK))
        else CODE_SERVER_BIN
    )
    if not (cli_bin.is_file() and os.access(cli_bin, os.X_OK)):
        return []

    def _send_one(sock_p: Path) -> str | None:
        env = dict(os.environ, VSCODE_IPC_HOOK_CLI=str(sock_p))
        try:
            res = subprocess.run(
                [str(cli_bin), "--reuse-window", "--goto", goto_target],
                env=env,
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            if res.returncode == 0:
                return str(sock_p)
        except (OSError, subprocess.SubprocessError):
            pass
        return None

    targets = list(sockets[:24])
    if len(targets) == 1:
        hit = _send_one(targets[0])
        return [hit] if hit else []

    succeeded: list[str] = []
    with ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
        for res in pool.map(_send_one, targets):
            if res:
                succeeded.append(res)
    return succeeded

# Single-flight deduplication & ckpt SHA-256 caching for export / sim2sim
_CKPT_SHA_LOCK = threading.Lock()
_CKPT_SHA_CACHE: dict[tuple[str, int, int], str] = {}
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_OPS: dict[tuple[Any, ...], dict[str, Any]] = {}


def _file_sha256(path: Path) -> str:
    st = path.stat()
    ckey = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _CKPT_SHA_LOCK:
        hit = _CKPT_SHA_CACHE.get(ckey)
        if hit is not None:
            return hit
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _CKPT_SHA_LOCK:
        if len(_CKPT_SHA_CACHE) > 256:
            _CKPT_SHA_CACHE.clear()
        _CKPT_SHA_CACHE[ckey] = digest
    return digest


def _run_single_flight(
    key: tuple[Any, ...], fn: Callable[[], dict[str, Any]], timeout: float = 185.0
) -> tuple[dict[str, Any], bool]:
    """Deduplicate concurrent identical export/sim2sim calls; waiters share leader result."""
    with _INFLIGHT_LOCK:
        slot = _INFLIGHT_OPS.get(key)
        if slot is None:
            slot = {"event": threading.Event(), "result": None, "error": None}
            _INFLIGHT_OPS[key] = slot
            leader = True
        else:
            leader = False

    if not leader:
        done = slot["event"].wait(timeout=timeout)
        if not done:
            raise ValueError("等待并发任务超时，请稍后重试")
        if slot["error"] is not None:
            raise slot["error"]
        if slot["result"] is None:
            raise ValueError("并发任务未返回结果")
        return dict(slot["result"]), True

    try:
        res = fn()
        slot["result"] = res
        return dict(res), False
    except Exception as exc:
        slot["error"] = exc
        raise
    finally:
        slot["event"].set()
        with _INFLIGHT_LOCK:
            if _INFLIGHT_OPS.get(key) is slot:
                _INFLIGHT_OPS.pop(key, None)


def _wait_if_inflight(key: tuple[Any, ...], timeout: float = 180.0) -> None:
    with _INFLIGHT_LOCK:
        slot = _INFLIGHT_OPS.get(key)
    if slot is not None:
        slot["event"].wait(timeout=timeout)


def _run_exports_root(run_id: str) -> Path:
    return safe_child(RUNS_DIR, safe_id(run_id, "run_id"), "exports")


def _export_cache_dir(run_id: str, ckpt_stem: str, fmt: str) -> Path:
    return safe_child(_run_exports_root(run_id), safe_id(f"export_{ckpt_stem}_{fmt}", "export_dir"))


def _sim2sim_cache_dir(run_id: str, ckpt_stem: str) -> Path:
    return safe_child(_run_exports_root(run_id), safe_id(f"sim2sim_{ckpt_stem}", "sim2sim_dir"))


REQUIRED_BUNDLE_SDK_VERSION = 2
_EXPORT_PREVIEW_EXTS = {
    ".py",
    ".hpp",
    ".h",
    ".cpp",
    ".cc",
    ".cxx",
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".cmake",
}


def _list_dir_export_files(run_id: str, dir_name: str, out_dir: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    if not out_dir.is_dir():
        return files
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name not in ("export_meta.json", "cache_meta.json", "bundle_meta.json"):
            files.append(
                {
                    "name": p.name,
                    "size_bytes": p.stat().st_size,
                    "url": f"/api/runs/{run_id}/exports/{dir_name}/{p.name}",
                }
            )
    return files


def _list_dir_sdk_files(
    run_id: str,
    dir_name: str,
    out_dir: Path,
    report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not out_dir.is_dir():
        return []
    raw_paths: list[str] = []
    if isinstance(report, dict) and isinstance(report.get("sdk_files"), list):
        raw_paths = [str(x) for x in report["sdk_files"] if x]
    sdk_files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rel in raw_paths:
        segs = [s for s in rel.replace("\\", "/").strip("/").split("/") if s]
        if not segs:
            continue
        norm_rel = "/".join(segs)
        if norm_rel in seen:
            continue
        try:
            target = safe_child(out_dir, *segs)
        except ValueError:
            continue
        if not target.is_file():
            continue
        seen.add(norm_rel)
        previewable = target.suffix.lower() in _EXPORT_PREVIEW_EXTS
        url = f"/api/runs/{run_id}/exports/{dir_name}/{norm_rel}"
        sdk_files.append(
            {
                "path": norm_rel,
                "name": target.name,
                "size_bytes": target.stat().st_size,
                "previewable": previewable,
                "url": url,
                "preview_url": f"{url}?inline=1" if previewable else None,
            }
        )
    return sdk_files


def _read_valid_export_cache(
    run_id: str, ckpt: Path, fmt: str, ckpt_sha: str
) -> dict[str, Any] | None:
    out_dir = _export_cache_dir(run_id, ckpt.stem, fmt)
    meta = read_json(out_dir / "cache_meta.json")
    if not isinstance(meta, dict):
        return None
    if meta.get("ckpt_sha256") != ckpt_sha or meta.get("format") != fmt:
        return None
    files = meta.get("files")
    if not isinstance(files, list) or not files:
        return None
    for f in files:
        fname = f.get("name") if isinstance(f, dict) else None
        if not fname or not (out_dir / str(fname)).is_file():
            return None
    if fmt == "bundle":
        rep = meta.get("report") if isinstance(meta.get("report"), dict) else {}
        bmeta = read_json(out_dir / "bundle_meta.json")
        bmeta_ver = bmeta.get("sdk_version") if isinstance(bmeta, dict) else 0
        sdk_ver = int(meta.get("sdk_version") or rep.get("sdk_version") or bmeta_ver or 0)
        if sdk_ver < REQUIRED_BUNDLE_SDK_VERSION:
            return None
        sdk_files = meta.get("sdk_files")
        if not isinstance(sdk_files, list) or not sdk_files:
            sdk_files = _list_dir_sdk_files(run_id, out_dir.name, out_dir, rep)
            if not sdk_files:
                return None
            meta = {**meta, "sdk_version": sdk_ver, "sdk_files": sdk_files}
        else:
            for sf in sdk_files:
                spath = sf.get("path") if isinstance(sf, dict) else str(sf)
                segs = [s for s in str(spath).replace("\\", "/").strip("/").split("/") if s]
                try:
                    if not segs or not safe_child(out_dir, *segs).is_file():
                        return None
                except ValueError:
                    return None
    return dict(meta)


def _read_valid_sim2sim_cache(
    run_id: str, ckpt: Path, ckpt_sha: str, duration: float | None = None
) -> dict[str, Any] | None:
    out_dir = _sim2sim_cache_dir(run_id, ckpt.stem)
    meta = read_json(out_dir / "cache_meta.json")
    if not isinstance(meta, dict):
        return None
    if meta.get("ckpt_sha256") != ckpt_sha or not meta.get("ok"):
        return None
    if duration is not None and isinstance(meta.get("requested_duration"), (int, float)):
        if abs(float(meta["requested_duration"]) - float(duration)) > 1e-3:
            return None
    vrel = meta.get("video_rel") or meta.get("video_name")
    if vrel and not (out_dir / str(vrel)).is_file():
        return None
    return dict(meta)


def _collect_model_artifacts(run_id: str, ckpt_name: str | None) -> dict[str, Any]:
    rid = safe_id(run_id, "run_id")
    ckpt = resolve_checkpoint(rid, ckpt_name)
    if ckpt is None:
        raise FileNotFoundError(f"Checkpoint not found in run {rid}")
    ckpt_sha = _file_sha256(ckpt)
    sim = _read_valid_sim2sim_cache(rid, ckpt, ckpt_sha, duration=None)
    exports: dict[str, Any] = {}
    for fmt in ("bundle", "onnx", "torchscript"):
        c = _read_valid_export_cache(rid, ckpt, fmt, ckpt_sha)
        if c is not None:
            exports[fmt] = c
    return {
        "ok": True,
        "run_id": rid,
        "ckpt_name": ckpt.name,
        "ckpt_sha256": ckpt_sha,
        "sim2sim": sim,
        "exports": exports,
    }

# Read-only source preview (Home tab spec.py overview); text files under research/ only.
_SOURCE_EXTS = {".py", ".yaml", ".yml", ".json", ".md", ".txt", ".toml", ".xml", ".urdf", ".usda", ".cfg"}
_SOURCE_MAX_BYTES = 256 * 1024
_SOURCE_SAVE_MAX_BYTES = 512 * 1024

# Robot Onboarding & Asset Upload (100 MiB max)
UPLOADS_DIR = DATA_DIR / "uploads"
_UPLOAD_EXTS = {".urdf", ".usd", ".usda", ".usdc", ".zip", ".xml"}
_UPLOAD_MAX_BYTES = 100 * 1024 * 1024
_FILENAME_CLEAN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _invalidate_robot_caches() -> None:
    with _EXP_CACHE_LOCK:
        _EXP_CACHE["data"] = None
        _EXP_CACHE["ts"] = 0.0
    with _COURSE_CACHE_LOCK:
        _COURSE_CACHE["data"] = None
        _COURSE_CACHE["ts"] = 0.0
    with _ROBOT_LOCK:
        _ROBOT_CACHE["data"] = None
        _ROBOT_CACHE["ts"] = 0.0
    with _GIT_LOCK:
        _GIT_CACHE["ts"] = 0.0


def _sanitize_upload_filename(raw_name: str) -> str:
    base = Path((raw_name or "").replace("\\", "/")).name.strip()
    cleaned = _FILENAME_CLEAN_RE.sub("_", base).strip("._")
    if not cleaned:
        raise ValueError("Missing or invalid upload filename")
    ext = Path(cleaned).suffix.lower()
    if ext not in _UPLOAD_EXTS:
        raise ValueError(f"Unsupported asset format {ext!r}; allowed: {', '.join(sorted(_UPLOAD_EXTS))}")
    return cleaned


def _parse_multipart_upload(raw_body: bytes, content_type: str) -> tuple[str, bytes]:
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header + raw_body)
    if not msg.is_multipart():
        raise ValueError("Invalid multipart/form-data payload")
    for part in msg.iter_parts():
        fname = part.get_filename()
        if fname:
            payload = part.get_payload(decode=True)
            if payload is None:
                raise ValueError("Empty uploaded file part")
            return fname, payload
    raise ValueError("No file part found in multipart upload")


def _resolve_inspectable_asset(raw_path: str) -> Path:
    raw = (raw_path or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise ValueError("Invalid asset path")
    p = Path(raw)
    if not p.is_absolute():
        p = RESEARCH_DIR / raw.lstrip("/")
    if ".." in p.parts:
        raise ValueError("Path traversal is not allowed")
    resolved = p.resolve()
    allowed_roots = (V3_ROOT.resolve(), Path("/workspace/robots").resolve())
    if not any(resolved == r or r in resolved.parents for r in allowed_roots):
        raise ValueError("Asset path must reside inside /workspace/v3/ or /workspace/robots/")
    if not resolved.is_file():
        raise FileNotFoundError(str(resolved))
    if resolved.suffix.lower() not in _UPLOAD_EXTS:
        raise ValueError(f"Unsupported asset extension {resolved.suffix!r}")
    return resolved


def _run_onboard_cli(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
    rc, out, err = _run_research_cli(["onboard", *args], timeout=timeout)
    if rc != 0:
        # Try to parse structured JSON error if CLI returned one
        try:
            parsed = extract_json_payload(out)
            if isinstance(parsed, dict) and parsed.get("error"):
                raise ValueError(str(parsed["error"]))
        except ValueError as inner:
            if "Could not extract JSON" not in str(inner) and "Empty stdout" not in str(inner):
                raise
        raise ValueError((err or out or f"onboard command failed (rc={rc})").strip()[-1200:])
    data = extract_json_payload(out)
    if not isinstance(data, dict):
        raise ValueError("Unexpected non-object JSON from cli.py onboard")
    if data.get("ok") is False and data.get("error"):
        raise ValueError(str(data["error"]))
    return data


def _run_course_cli(args: list[str], timeout: float = 45.0) -> dict[str, Any]:
    rc, out, err = _run_research_cli(["course", *args], timeout=timeout)
    if rc != 0:
        try:
            parsed = extract_json_payload(out)
            if isinstance(parsed, dict) and parsed.get("error"):
                raise ValueError(str(parsed["error"]))
        except ValueError as inner:
            if "Could not extract JSON" not in str(inner) and "Empty stdout" not in str(inner):
                raise
        raise ValueError((err or out or f"course command failed (rc={rc})").strip()[-1200:])
    data = extract_json_payload(out)
    if not isinstance(data, dict):
        raise ValueError("Unexpected non-object JSON from cli.py course")
    if data.get("ok") is False and data.get("error"):
        raise ValueError(str(data["error"]))
    return data


def _run_robot_config_cli(args: list[str], timeout: float = 45.0) -> dict[str, Any]:
    rc, out, err = _run_research_cli(["robot-config", *args], timeout=timeout)
    if rc != 0:
        try:
            parsed = extract_json_payload(out)
            if isinstance(parsed, dict) and parsed.get("error"):
                raise ValueError(str(parsed["error"]))
        except ValueError as inner:
            if "Could not extract JSON" not in str(inner) and "Empty stdout" not in str(inner):
                raise
        raise ValueError((err or out or f"robot-config command failed (rc={rc})").strip()[-1200:])
    data = extract_json_payload(out)
    if not isinstance(data, dict):
        raise ValueError("Unexpected non-object JSON from cli.py robot-config")
    if data.get("ok") is False and data.get("error"):
        raise ValueError(str(data["error"]))
    return data


def _resolve_research_file(rel_path: str, *, allow_new: bool = False) -> tuple[Path, str]:
    """Strictly resolve a text file inside RESEARCH_DIR, rejecting traversal, hidden/git paths, and symlinks."""
    raw = (rel_path or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise ValueError("Invalid source path")
    root = RESEARCH_DIR.resolve()
    root_prefix = root.as_posix().rstrip("/") + "/"
    if raw.startswith(root_prefix):
        rel = raw[len(root_prefix):]
    elif raw.startswith("/workspace/v3/research/"):
        rel = raw[len("/workspace/v3/research/"):]
    else:
        rel = raw.lstrip("/")
    segs = [s for s in rel.split("/") if s]
    if not segs:
        raise ValueError("Empty source path")
    for seg in segs:
        if seg in (".", "..") or seg.startswith(".") or seg == "__pycache__":
            raise ValueError(f"Forbidden path segment: {seg!r}")
    # Check symlink along every segment BEFORE resolve()
    cur = root
    for seg in segs:
        cur = cur / seg
        if cur.is_symlink():
            raise ValueError(f"Symlink access forbidden: {seg!r}")
    target = safe_child(root, *segs)
    if target.suffix.lower() not in _SOURCE_EXTS:
        raise ValueError(f"Unsupported file type: {target.suffix!r}")
    if not allow_new and not target.is_file():
        raise FileNotFoundError(rel)
    if target.exists() and (target.is_dir() or target.is_symlink()):
        raise ValueError("Target is not a regular file")
    return target, target.relative_to(root).as_posix()


def list_research_tree() -> dict[str, Any]:
    """Return editable files under /workspace/v3/research/ grouped by RL research concept.

    Active robot spec and experiments stay highlighted on top; other robots' files are
    folded under a collapsed `other_robots` group (`其他机器人脚本`).
    """
    root = RESEARCH_DIR.resolve()
    git = fetch_git_status(refresh=False)
    modified_set = (
        set(git.get("modified_files") or [])
        | set(git.get("untracked_files") or [])
        | set(git.get("changed_files") or [])
        | set(git.get("added_files") or [])
    )
    active_robot = active_robot_name() or "wheel_biped_ref"
    active_exp_names = {
        Path(str(e["file"])).name
        for e in (fetch_experiments(refresh=False).get("experiments") or [])
        if e.get("file")
    }

    def _entry(p: Path, group_id: str) -> dict[str, Any]:
        rel = p.relative_to(root).as_posix()
        st = p.stat()
        return {
            "rel_path": rel,
            "path": str(p),
            "name": p.name,
            "group": group_id,
            "size_bytes": st.st_size,
            "mtime": st.st_mtime,
            "modified": rel in modified_set,
        }

    def _is_boilerplate_init_py(p: Path) -> bool:
        if p.name != "__init__.py":
            return False
        try:
            st = p.stat()
            if st.st_size <= 256:
                return True
            src = p.read_text(encoding="utf-8", errors="replace").strip()
            if not src:
                return True
            tree = ast.parse(src)
            has_defs = any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                for node in tree.body
            )
            return not has_defs
        except Exception:
            return True

    def _scan_dir(sub: Path, group_id: str, *, recursive: bool = False) -> list[dict[str, Any]]:
        if not sub.is_dir() or sub.is_symlink():
            return []
        it = sub.rglob("*") if recursive else sub.iterdir()
        items: list[dict[str, Any]] = []
        for p in sorted(it, key=lambda x: x.as_posix()):
            if p.is_symlink() or not p.is_file():
                continue
            parts = p.relative_to(root).parts
            if any(pt.startswith(".") or pt == "__pycache__" for pt in parts):
                continue
            if p.suffix.lower() not in _SOURCE_EXTS:
                continue
            if _is_boilerplate_init_py(p):
                continue
            items.append(_entry(p, group_id))
        return items

    spec_files: list[dict[str, Any]] = []
    robot_dir = root / "robots" / active_robot
    for _k, _lbl, fname in _ROBOT_FIXED_ENTRIES:
        fp = robot_dir / fname
        if fp.is_file() and not fp.is_symlink():
            spec_files.append(_entry(fp, "spec"))
    for f in _scan_dir(robot_dir, "spec", recursive=False):
        if f["rel_path"] not in {x["rel_path"] for x in spec_files}:
            spec_files.append(f)

    active_exp_ids = {
        str(e["id"])
        for e in (fetch_experiments(refresh=False).get("experiments") or [])
        if e.get("id")
    }
    exp_root = root / "experiments"
    exp_files: list[dict[str, Any]] = []
    other_files: list[dict[str, Any]] = []
    if exp_root.is_dir():
        # Course packages (`experiments/<course_id>/`)
        for sub in sorted(exp_root.iterdir(), key=lambda x: x.name):
            if not sub.is_dir() or sub.is_symlink() or sub.name.startswith((".", "_")):
                continue
            is_act_pkg = _package_belongs_to_active_robot(sub, active_robot, active_exp_ids)
            pkg_items = _scan_dir(sub, "experiments" if is_act_pkg else "other_robots", recursive=True)
            order_rank = {"config.py": 0, "scene.py": 1, "rewards.py": 2, "terminations.py": 3, "env.py": 4, "train.py": 5, "terrain.py": 6}
            pkg_items.sort(key=lambda item: (order_rank.get(item["name"], 9), item["rel_path"]))
            for item in pkg_items:
                item["name"] = f"{sub.name}/{Path(item['rel_path']).relative_to(Path('experiments') / sub.name).as_posix()}"
            if is_act_pkg:
                exp_files.extend(pkg_items)
            else:
                other_files.extend(pkg_items)

        # Single-file experiments & `_common.py`
        for f in _scan_dir(exp_root, "experiments", recursive=False):
            name = f["name"]
            is_active = (
                name in active_exp_names
                or name.startswith(active_robot)
                or name in ("_common.py", "__init__.py")
            )
            if is_active:
                exp_files.append(f)
            else:
                other_files.append({**f, "group": "other_robots"})

    # Also fold other robots' spec/scripts under collapsed `other_robots`
    robots_root = root / "robots"
    if robots_root.is_dir():
        for sub in sorted(robots_root.iterdir(), key=lambda x: x.name):
            if sub.is_dir() and not sub.is_symlink() and sub.name != active_robot and not sub.name.startswith((".", "__")):
                for f in _scan_dir(sub, "other_robots", recursive=False):
                    other_files.append(f)

    ws_files = _scan_dir(root / "workspace", "workspace", recursive=True)
    for item in ws_files:
        rel_ws = Path(item["rel_path"]).relative_to("workspace").as_posix()
        item["name"] = rel_ws

    task_files = _scan_dir(root / "tasks", "tasks")
    eval_files = _scan_dir(root / "eval", "eval")
    core_files = _scan_dir(root / "core", "core")
    algo_files = _scan_dir(root / "algos", "algos")

    groups: list[dict[str, Any]] = [
        {"id": "spec", "label": f"机器人固定入口 ({active_robot})", "files": spec_files, "collapsed": False},
        {"id": "experiments", "label": "课程包", "files": exp_files, "collapsed": False},
        {"id": "workspace", "label": "我的工作区 (workspace)", "files": ws_files, "collapsed": False},
        {"id": "algos", "label": "RL 算法", "files": algo_files, "collapsed": False},
        {"id": "core", "label": "观测与控制引擎", "files": core_files, "collapsed": True},
        {"id": "tasks", "label": "内置任务积木 (tasks)", "files": task_files, "collapsed": True},
        {"id": "eval", "label": "评估与仿真", "files": eval_files, "collapsed": True},
    ]
    if other_files:
        groups.append({"id": "other_robots", "label": "其他机器人脚本", "files": other_files, "collapsed": True})
    return {
        "ok": True,
        "root": str(root),
        "robot": active_robot,
        "groups": groups,
        "git": git,
    }


_READONLY_CORE_PREFIXES: tuple[str, ...] = ("core/", "tasks/", "eval/")
_READONLY_CORE_FILES: frozenset[str] = frozenset(
    {"cli.py", "course_manager.py", "onboarding.py", "robot_visual_config.py", "active_robot.py"}
)


def _is_core_protected_path(clean_rel: str) -> bool:
    rel = clean_rel.strip().lstrip("/")
    return rel in _READONLY_CORE_FILES or any(rel.startswith(p) for p in _READONLY_CORE_PREFIXES)


def save_research_source(rel_path: str, content: Any) -> dict[str, Any]:
    """Validate and atomically save an edited text file inside /workspace/v3/research/."""
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    if "\x00" in content:
        raise ValueError("Binary content is not allowed")
    normalized = content.replace("\r\n", "\n")
    raw_bytes = normalized.encode("utf-8")
    if len(raw_bytes) > _SOURCE_SAVE_MAX_BYTES:
        raise ValueError(f"File too large ({len(raw_bytes)} > {_SOURCE_SAVE_MAX_BYTES} bytes)")

    target, clean_rel = _resolve_research_file(rel_path, allow_new=False)
    if _is_core_protected_path(clean_rel) and not bool(_load_workspace_prefs().get("show_core", False)):
        raise ValueError(
            f"文件 {clean_rel} 属于平台只读内核，当前已启用只读保护；请先在顶部「🔒 内核」解锁后再保存。"
        )

    # Validate Python syntax strictly BEFORE touching disk
    if target.suffix.lower() == ".py":
        try:
            compile(normalized, clean_rel, "exec")
        except SyntaxError as exc:
            lineno = exc.lineno or "?"
            col = exc.offset or "?"
            raise ValueError(f"Python 语法错误 ({clean_rel}:{lineno}:{col}): {exc.msg}") from None

    mode = target.stat().st_mode & 0o777
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(raw_bytes)
    try:
        os.chmod(tmp, mode)
    except OSError:
        pass
    os.replace(tmp, target)

    # Invalidate experiment & git caches so updated @dataclass params and dirty status show up immediately
    with _EXP_CACHE_LOCK:
        _EXP_CACHE["data"] = None
        _EXP_CACHE["ts"] = 0.0
    with _COURSE_CACHE_LOCK:
        _COURSE_CACHE["data"] = None
        _COURSE_CACHE["ts"] = 0.0
    with _GIT_LOCK:
        _GIT_CACHE["ts"] = 0.0
    git = fetch_git_status(refresh=True)
    return {
        "ok": True,
        "path": clean_rel,
        "abs_path": str(target),
        "bytes": len(raw_bytes),
        "git": git,
    }

_LOWER_IS_BETTER_TOKENS = (
    "rmse",
    "error",
    "err",
    "tilt",
    "disp",
    "drift",
    "torque",
    "loss",
    "energy",
    "cost",
    "sat",
    "term",
    "slip",
    "fall",
    "pen",
    "violation",
)

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _port_listening(port: int, host: str = "127.0.0.1") -> bool:
    if os.name != "posix":
        return False
    try:
        with socket.create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


def _research_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(RESEARCH_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["RL_DATA_DIR"] = str(DATA_DIR)
    return env


def _run_research_cli(args: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    if not CLI_SCRIPT.is_file():
        return 127, "", f"research CLI not found at {CLI_SCRIPT}"
    cmd = [PYTHON_BIN, "-u", str(CLI_SCRIPT), *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(RESEARCH_DIR if RESEARCH_DIR.is_dir() else DATA_DIR),
            env=_research_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"CLI timed out after {timeout}s"
    except OSError as exc:
        return 127, "", str(exc)


def _course_files_mtime_sig() -> tuple[tuple[str, int, int], ...]:
    """Fast (<1ms) filesystem fingerprint over active_robot.py, experiments/, and active robot files."""
    items: list[tuple[str, int, int]] = []
    r_dir = RESEARCH_DIR
    try:
        ar = r_dir / "active_robot.py"
        if ar.is_file():
            st = ar.stat()
            items.append(("active_robot.py", st.st_mtime_ns, st.st_size))
        exp_dir = r_dir / "experiments"
        if exp_dir.is_dir():
            for p in sorted(exp_dir.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                st = p.stat()
                items.append((p.relative_to(r_dir).as_posix(), st.st_mtime_ns, st.st_size))
        active_r = _read_active_robot_fast()
        if active_r:
            rob_dir = r_dir / "robots" / active_r
            if rob_dir.is_dir():
                for p in sorted(rob_dir.glob("*.py")):
                    st = p.stat()
                    items.append((p.relative_to(r_dir).as_posix(), st.st_mtime_ns, st.st_size))
    except OSError:
        pass
    return tuple(items)


def fetch_experiments(refresh: bool = False) -> dict[str, Any]:
    sig = _course_files_mtime_sig()
    with _EXP_CACHE_LOCK:
        now = time.time()
        if (
            not refresh
            and _EXP_CACHE["data"] is not None
            and _EXP_CACHE.get("sig") == sig
            and (now - _EXP_CACHE["ts"]) < _EXP_CACHE_TTL
        ):
            return _EXP_CACHE["data"]

    rc, out, err = _run_research_cli(["list-experiments", "--json"], timeout=25.0)
    if rc != 0:
        fallback = {
            "experiments": [],
            "robot": _ROBOT_CACHE["data"],
            "cached_at": time.time(),
            "error": (err or out or f"exit code {rc}").strip()[-600:],
        }
        return fallback

    try:
        parsed = extract_json_payload(out)
    except ValueError as exc:
        return {
            "experiments": [],
            "robot": _ROBOT_CACHE["data"],
            "cached_at": time.time(),
            "error": str(exc),
        }

    robot_info = parsed.get("robot") if isinstance(parsed, dict) else None
    if isinstance(robot_info, dict) and robot_info.get("name"):
        with _ROBOT_LOCK:
            _ROBOT_CACHE["data"] = robot_info
            _ROBOT_CACHE["ts"] = time.time()
    else:
        robot_info = None

    if isinstance(parsed, dict):
        exps = parsed.get("experiments")
        if exps is None and all(isinstance(v, dict) for v in parsed.values()):
            exps = [dict(v, id=v.get("id", k)) for k, v in parsed.items()]
        elif not isinstance(exps, list):
            exps = []
    elif isinstance(parsed, list):
        exps = parsed
    else:
        exps = []

    active_name = robot_info.get("name") if robot_info else None
    normalized: list[dict[str, Any]] = []
    for item in exps:
        if not isinstance(item, dict):
            continue
        eid = item.get("id") or item.get("exp_id") or item.get("name")
        if not eid:
            continue
        robot = str(item.get("robot") or item.get("defaults", {}).get("robot") or active_name or "unknown")
        # Single-robot platform: only expose experiments bound to the active robot
        if active_name and robot != active_name:
            continue
        norm = dict(item)
        norm["id"] = str(eid)
        norm["robot"] = robot
        norm.setdefault("title", norm["id"])
        norm.setdefault("description", "")
        norm.setdefault("schema", item.get("fields") or item.get("json_schema") or [])
        normalized.append(norm)

    result = {
        "experiments": normalized,
        "robot": robot_info or _ROBOT_CACHE["data"],
        "cached_at": time.time(),
        "error": None,
    }
    with _EXP_CACHE_LOCK:
        _EXP_CACHE["data"] = result
        _EXP_CACHE["ts"] = result["cached_at"]
        _EXP_CACHE["sig"] = sig
    try:
        sync_code_workspace()
    except Exception:
        pass
    return result


def _fetch_robot_info_sync() -> dict[str, Any] | None:
    """Resolve active robot via list-experiments (preferred, also warms experiments) or robot-info."""
    data = fetch_experiments(refresh=True)
    if isinstance(data.get("robot"), dict) and data["robot"].get("name"):
        return data["robot"]
    rc, out, _err = _run_research_cli(["robot-info", "--json"], timeout=25.0)
    if rc == 0:
        try:
            info = extract_json_payload(out)
            if isinstance(info, dict) and info.get("name"):
                with _ROBOT_LOCK:
                    _ROBOT_CACHE["data"] = info
                    _ROBOT_CACHE["ts"] = time.time()
                return info
        except ValueError:
            pass
    return None


def _refresh_robot_background() -> None:
    try:
        _fetch_robot_info_sync()
    finally:
        with _ROBOT_LOCK:
            _ROBOT_CACHE["refreshing"] = False


def get_active_robot(refresh: bool = False) -> dict[str, Any] | None:
    """Return cached active robot info; never blocks /api/state polling once warmed."""
    if refresh:
        return _fetch_robot_info_sync()
    with _ROBOT_LOCK:
        data = _ROBOT_CACHE["data"]
        age = time.time() - float(_ROBOT_CACHE["ts"] or 0.0)
        need_bg = data is not None and age > _ROBOT_STALE_SEC and not _ROBOT_CACHE["refreshing"]
        if need_bg:
            _ROBOT_CACHE["refreshing"] = True
    if data is None:
        return _fetch_robot_info_sync()
    if need_bg:
        threading.Thread(target=_refresh_robot_background, daemon=True).start()
    return data


def active_robot_name() -> str | None:
    info = get_active_robot()
    return str(info["name"]) if info and info.get("name") else None


def _lookup_exp_robot(exp_id: str, fallback: str | None = None) -> str:
    name = active_robot_name()
    if name:
        return name
    if fallback and fallback != "unknown":
        return str(fallback)
    data = fetch_experiments(refresh=False)
    for exp in data.get("experiments", []):
        if exp.get("id") == exp_id and exp.get("robot"):
            return str(exp["robot"])
    return "unknown"


def fetch_git_status(refresh: bool = False) -> dict[str, Any]:
    """Research repo Git commit/branch/dirty + working-tree diff.

    Runs the pure-stdlib `core.provenance.get_git_info` in an isolated child interpreter
    (never imported into the studio process; container has no `git` binary).
    """
    with _GIT_LOCK:
        now = time.time()
        if not refresh and _GIT_CACHE["data"] is not None and (now - _GIT_CACHE["ts"]) < _GIT_TTL:
            return _GIT_CACHE["data"]
    code = (
        "import json,sys\n"
        "from core.provenance import get_git_info\n"
        "print(json.dumps(get_git_info(sys.argv[1]), default=str))\n"
    )
    result: dict[str, Any]
    try:
        proc = subprocess.run(
            [PYTHON_BIN, "-B", "-c", code, str(RESEARCH_DIR)],
            cwd=str(RESEARCH_DIR if RESEARCH_DIR.is_dir() else DATA_DIR),
            env=_research_env(),
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or "git info failed").strip()[-400:])
        info = extract_json_payload(proc.stdout)
        if not isinstance(info, dict):
            raise RuntimeError("unexpected git info payload")
        diff = str(info.get("diff") or "")
        modified_files = list(info.get("modified_files") if info.get("modified_files") is not None else (info.get("changed_files") or []))
        untracked_files = list(info.get("untracked_files") if info.get("untracked_files") is not None else (info.get("added_files") or []))
        deleted_files = list(info.get("deleted_files") or [])
        result = {
            "ok": True,
            "repo": str(RESEARCH_DIR),
            "commit": info.get("commit"),
            "branch": info.get("branch"),
            "dirty": bool(info.get("dirty")),
            "source": info.get("source"),
            "modified_files": modified_files[:50],
            "untracked_files": untracked_files[:50],
            "changed_files": list(info.get("changed_files") or modified_files)[:50],
            "added_files": list(info.get("added_files") or untracked_files)[:50],
            "deleted_files": deleted_files[:50],
            "dirty_count": int(info["dirty_count"]) if isinstance(info.get("dirty_count"), int) else len(set(modified_files) | set(untracked_files) | set(deleted_files)),
            "changed_count": int(info["dirty_count"]) if isinstance(info.get("dirty_count"), int) else len(set(modified_files) | set(untracked_files) | set(deleted_files)),
            "diff": diff[:200_000],
            "diff_truncated": len(diff) > 200_000,
            "checked_at": time.time(),
        }
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        result = {"ok": False, "repo": str(RESEARCH_DIR), "error": str(exc), "checked_at": time.time()}
    with _GIT_LOCK:
        _GIT_CACHE["data"] = result
        _GIT_CACHE["ts"] = time.time()
    return result


def read_research_source(rel_path: str) -> dict[str, Any]:
    target, clean_rel = _resolve_research_file(rel_path, allow_new=False)
    size = target.stat().st_size
    with target.open("rb") as f:
        raw = f.read(_SOURCE_MAX_BYTES)
    return {
        "path": str(target),
        "rel_path": clean_rel,
        "size_bytes": size,
        "truncated": size > _SOURCE_MAX_BYTES,
        "text": raw.decode("utf-8", errors="replace"),
    }


def _read_history(run_dir: Path, max_points: int = 400) -> list[dict[str, Any]]:
    path = run_dir / "history.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except ValueError:
                    continue
    except OSError:
        return []
    if len(rows) <= max_points:
        return rows
    step = len(rows) / float(max_points)
    sampled = [rows[int(i * step)] for i in range(max_points - 1)]
    sampled.append(rows[-1])
    return sampled


def _list_run_videos(run_id: str, run_dir: Path) -> list[dict[str, Any]]:
    vids: list[dict[str, Any]] = []
    seen: set[str] = set()
    for base in (run_dir / "videos", run_dir):
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*.mp4")):
            if not p.is_file() or p.name in seen:
                continue
            seen.add(p.name)
            st = p.stat()
            vids.append(
                {
                    "name": p.name,
                    "size_bytes": st.st_size,
                    "mtime": st.st_mtime,
                    "url": f"/api/runs/{run_id}/video/{p.name}",
                }
            )
    return vids


def _list_run_checkpoints(run_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in discover_checkpoints(run_dir):
        try:
            st = p.stat()
            items.append(
                {
                    "name": p.name,
                    "size_bytes": st.st_size,
                    "mtime": st.st_mtime,
                    "rel_path": p.relative_to(run_dir).as_posix(),
                }
            )
        except OSError:
            continue
    return items


def _read_git_commit(run_dir: Path) -> dict[str, Any] | None:
    p = run_dir / "git_commit.txt"
    if not p.is_file():
        return None
    raw = p.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    return {"commit": raw, "branch": "", "dirty": False}


def _read_last_history_row(run_dir: Path) -> dict[str, Any] | None:
    """Fast O(1)-tail read of the final JSON row in history.jsonl."""
    path = run_dir / "history.jsonl"
    if not path.is_file():
        return None
    try:
        size = path.stat().st_size
        if size <= 0:
            return None
        with path.open("rb") as f:
            if size > 16384:
                f.seek(size - 16384)
            tail = f.read().decode("utf-8", errors="replace")
        for line in reversed(tail.splitlines()):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    except OSError:
        return None
    return None


def _enrich_run_summary(run: dict[str, Any]) -> dict[str, Any]:
    out = dict(run)
    run_dir = RUNS_DIR / run["id"]
    status = read_json(run_dir / "status.json", {}) or {}
    has_status = isinstance(status, dict) and bool(status)
    sm = status.get("metrics") if (has_status and isinstance(status.get("metrics"), dict)) else {}

    def _first(*vals: Any) -> Any:
        for v in vals:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return v
        return None

    it = _first(status.get("iteration"), status.get("iter")) if has_status else None
    tot = _first(status.get("total_iters"), status.get("max_iters")) if has_status else None
    prog = _first(status.get("progress")) if has_status else None
    mean_ret = _first(status.get("mean_return"), sm.get("ep_return_mean"), sm.get("rollout/ep_return")) if has_status else None
    mean_rew = _first(sm.get("mean_reward"), sm.get("rollout/mean_reward"), status.get("reward")) if has_status else None
    fps = _first(status.get("fps"), status.get("transitions_per_s"), sm.get("rollout/fps")) if has_status else None
    elapsed_s = _first(status.get("elapsed_s")) if has_status else None

    # Fallback to last history.jsonl entry if status.json was overwritten by post-eval
    # or lacks final training metrics for a train run.
    status_is_eval_overwrite = (
        has_status
        and run.get("mode") == "run"
        and str(status.get("mode") or "").lower() == "eval"
    )
    need_hist = (
        status_is_eval_overwrite
        or mean_ret is None
        or fps is None
        or (run.get("mode") == "run" and (it is None or (it == 0 and run.get("phase") in ("completed", "stopped"))))
    )
    last_hist = _read_last_history_row(run_dir) if need_hist else None
    if isinstance(last_hist, dict):
        h_iter = _first(last_hist.get("iteration"), last_hist.get("iter"))
        if h_iter is not None and (status_is_eval_overwrite or it is None or (it == 0 and h_iter >= 0)):
            it = int(h_iter) + 1
        if tot is None:
            cfg_res = read_json(run_dir / "config_resolved.json", {}) or {}
            if isinstance(cfg_res, dict):
                tot = _first(cfg_res.get("total_iters"), cfg_res.get("max_iters"))
        if it is not None and tot and (status_is_eval_overwrite or prog is None or (prog == 0.0 and it > 0)):
            prog = min(1.0, float(it) / float(tot))
        if status_is_eval_overwrite or mean_ret is None:
            mean_ret = _first(last_hist.get("ep_return_mean"), last_hist.get("rollout/ep_return"), last_hist.get("mean_return"), mean_ret)
        if status_is_eval_overwrite or mean_rew is None:
            mean_rew = _first(last_hist.get("mean_reward"), last_hist.get("rollout/mean_reward"), mean_rew)
        if status_is_eval_overwrite or fps is None:
            fps = _first(last_hist.get("rollout/fps"), last_hist.get("fps"), last_hist.get("transitions_per_s"), fps)
        if status_is_eval_overwrite or elapsed_s is None:
            elapsed_s = _first(last_hist.get("elapsed_s"), elapsed_s)

    if prog is None and it is not None and tot:
        prog = min(1.0, float(it) / float(tot))

    if has_status or last_hist is not None:
        out["live"] = {
            "iteration": it,
            "total_iters": tot,
            "progress": prog,
            "mean_return": mean_ret,
            "mean_reward": mean_rew,
            "fps": fps,
            "phase": run.get("phase") if status_is_eval_overwrite else (status.get("phase", status.get("state")) if has_status else run.get("phase")),
            "paused": bool(status.get("paused")) if has_status else False,
            "stop_reason": status.get("stop_reason") if has_status else None,
            "best_metric": _first(status.get("best_metric")) if has_status else None,
            "elapsed_s": elapsed_s,
            "eta_s": _first(status.get("eta_s")) if (has_status and not status_is_eval_overwrite) else None,
            "updated_at": status.get("updated_at", status.get("ts")) if has_status else None,
        }
    else:
        out["live"] = None
    out["has_video"] = bool(_list_run_videos(run["id"], run_dir))
    out["has_smoke"] = (run_dir / "smoke_report.json").is_file()
    out["has_eval"] = (run_dir / "eval.json").is_file()
    return out


def _build_run_detail(store: StudioStore, run_id: str, log_tail: int = 16384) -> dict[str, Any] | None:
    rid = safe_id(run_id, "run_id")
    run = store.get_run(rid)
    run_dir = safe_child(RUNS_DIR, rid)
    if run is None and not run_dir.is_dir():
        return None
    if run is None:
        cfg = read_json(run_dir / "config_resolved.json", {}) or {}
        run = {
            "id": rid,
            "sweep_id": None,
            "exp_id": cfg.get("id", "external"),
            "robot": cfg.get("robot", "unknown"),
            "mode": "run",
            "phase": "completed",
            "overrides": {},
            "meta": {},
            "created_at": run_dir.stat().st_mtime,
            "updated_at": run_dir.stat().st_mtime,
            "eval_score": extract_eval_score(read_json(run_dir / "eval.json")),
            "tag": "",
            "error": "",
        }
    status = read_json(run_dir / "status.json")
    eval_data = read_json(run_dir / "eval.json")
    smoke_report = read_json(run_dir / "smoke_report.json")
    transfer_report = read_json(run_dir / "transfer_report.json")
    sim2sim_report = read_json(run_dir / "sim2sim_report.json")
    interface_schema = read_json(run_dir / "interface_schema.json")
    config_resolved = read_json(run_dir / "config_resolved.json")
    config_yaml = (
        (run_dir / "config_resolved.yaml").read_text(encoding="utf-8", errors="replace")
        if (run_dir / "config_resolved.yaml").is_file()
        else ""
    )
    git_diff = (
        (run_dir / "git_diff.patch").read_text(encoding="utf-8", errors="replace")
        if (run_dir / "git_diff.patch").is_file()
        else ""
    )
    git_commit = _read_git_commit(run_dir)

    return {
        "run": _enrich_run_summary(run),
        "status": status,
        "history": _read_history(run_dir),
        "console_tail": read_text_tail(run_dir / "console.log", max_bytes=max(1024, min(262144, log_tail))),
        "smoke_report": smoke_report,
        "transfer_report": transfer_report,
        "eval": eval_data,
        "sim2sim": sim2sim_report,
        "interface_schema": interface_schema,
        "git_commit": git_commit,
        "git_diff": git_diff,
        "config_resolved": config_resolved,
        "config_resolved_yaml": config_yaml,
        "checkpoints": _list_run_checkpoints(run_dir),
        "videos": _list_run_videos(rid, run_dir),
    }


def _flatten_dict(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                out.update(_flatten_dict(v, key))
            else:
                out[key] = v
    return out


def _extract_flat_metrics(
    eval_data: Any,
    status_data: Any,
    run: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    score = extract_eval_score(eval_data, status_data)
    if score is not None:
        metrics["score"] = score
    elif isinstance(run.get("eval_score"), (int, float)):
        metrics["score"] = round(float(run["eval_score"]), 4)

    if isinstance(eval_data, dict):
        # Top-level numeric keys
        for k, v in eval_data.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics[k] = round(float(v), 5)
        # Nested summary / metrics dicts
        for bucket in ("metrics", "summary", "overall"):
            sub = eval_data.get(bucket)
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        metrics[k] = round(float(v), 5)
        # Per-suite metrics
        suites = eval_data.get("suites")
        if isinstance(suites, dict):
            for sname, svals in suites.items():
                if not isinstance(svals, dict):
                    continue
                for k, v in svals.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        metrics[f"{sname}.{k}"] = round(float(v), 5)
                        # Promote common physical metrics to top-level if not yet present
                        if k not in metrics and k in (
                            "survival_rate",
                            "vel_rmse",
                            "tilt_rms_rad",
                            "max_disp_m",
                            "torque_rms",
                            "cart_pos_rmse_m",
                            "pole_tilt_rms_rad",
                        ):
                            metrics[k] = round(float(v), 5)
    if isinstance(status_data, dict):
        for k in ("mean_return", "fps", "transitions_per_s"):
            v = status_data.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics.setdefault(k, round(float(v), 4))
        sm = status_data.get("metrics") if isinstance(status_data.get("metrics"), dict) else {}
        for src, dst in (
            ("ep_return_mean", "train_ep_return"),
            ("ep_len_mean", "train_ep_len"),
            ("rollout/fps", "train_fps"),
        ):
            v = sm.get(src)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics.setdefault(dst, round(float(v), 4))
    if history and isinstance(history[-1], dict):
        lh = history[-1]
        for srcs, dst in (
            (("ep_return_mean", "rollout/ep_return", "mean_return"), "train_ep_return"),
            (("ep_len_mean", "rollout/ep_len"), "train_ep_len"),
            (("rollout/fps", "fps", "transitions_per_s"), "train_fps"),
        ):
            if dst not in metrics:
                for sk in srcs:
                    v = lh.get(sk)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        metrics[dst] = round(float(v), 4)
                        break
    metrics.pop("elapsed_s", None)
    return metrics


def _extract_curves(history: list[dict[str, Any]]) -> dict[str, Any]:
    iters: list[float] = []
    series: dict[str, list[float | None]] = {}
    keys_seen: list[str] = []

    # Discover numeric keys
    for row in history:
        for k, v in row.items():
            if k in ("iteration", "iter", "step", "ts", "time", "elapsed_s"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if k not in series:
                    series[k] = []
                    keys_seen.append(k)
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                        full = f"{k}.{sk}"
                        if full not in series:
                            series[full] = []
                            keys_seen.append(full)

    for idx, row in enumerate(history):
        it = row.get("iteration", row.get("iter", row.get("step", idx)))
        iters.append(float(it) if isinstance(it, (int, float)) else float(idx))
        for k in keys_seen:
            if "." in k:
                head, tail = k.split(".", 1)
                val = row.get(head, {}).get(tail) if isinstance(row.get(head), dict) else None
            else:
                val = row.get(k)
            series[k].append(round(float(val), 6) if isinstance(val, (int, float)) and not isinstance(val, bool) else None)

    return {"iterations": iters, "series": series}


def _is_lower_better(metric_name: str) -> bool:
    low = metric_name.lower()
    return any(tok in low for tok in _LOWER_IS_BETTER_TOKENS)


def _compute_config_and_git_diff(run_entries: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    # Config diff: flattened keys that differ across runs + unified YAML diff
    flat_by_id: dict[str, dict[str, Any]] = {}
    all_keys: set[str] = set()
    for entry in run_entries:
        cfg = entry.get("config_resolved") or entry.get("overrides") or {}
        flat = _flatten_dict(cfg)
        flat_by_id[entry["id"]] = flat
        all_keys.update(flat.keys())

    changed_keys: list[dict[str, Any]] = []
    for k in sorted(all_keys):
        vals = {e["id"]: flat_by_id[e["id"]].get(k) for e in run_entries}
        serialized = {json.dumps(v, sort_keys=True, default=str) for v in vals.values()}
        if len(serialized) > 1:
            changed_keys.append({"path": k, "values": vals})

    yaml_texts: dict[str, str] = {}
    for entry in run_entries:
        y = entry.get("config_resolved_yaml") or ""
        if not y:
            cfg = entry.get("config_resolved") or entry.get("overrides") or {}
            y = json.dumps(cfg, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"
        yaml_texts[entry["id"]] = y

    pairwise_config_diffs: list[dict[str, str]] = []
    unified_config_diff = ""
    if len(run_entries) >= 2:
        base_id = run_entries[0]["id"]
        base_lines = yaml_texts[base_id].splitlines(keepends=True)
        for other in run_entries[1:]:
            oid = other["id"]
            diff_text = "".join(
                difflib.unified_diff(
                    base_lines,
                    yaml_texts[oid].splitlines(keepends=True),
                    fromfile=f"{base_id}/config_resolved.yaml",
                    tofile=f"{oid}/config_resolved.yaml",
                )
            )
            pairwise_config_diffs.append({"from": base_id, "to": oid, "diff": diff_text})
        unified_config_diff = "\n".join(d["diff"] for d in pairwise_config_diffs if d["diff"])

    config_changes = []
    if len(run_entries) >= 2:
        id_a, id_b = run_entries[0]["id"], run_entries[1]["id"]
        for item in changed_keys:
            config_changes.append(
                {"path": item["path"], "a": item["values"].get(id_a), "b": item["values"].get(id_b)}
            )

    config_diff = {
        "changed_keys": changed_keys,
        "config_changes": config_changes,
        "unified_diff": unified_config_diff,
        "unified": unified_config_diff,
        "pairwise": pairwise_config_diffs,
    }

    # Git diff
    commits = {e["id"]: e.get("git_commit") for e in run_entries}
    patches = {e["id"]: e.get("git_diff_patch", "") for e in run_entries}
    commit_shas = {
        (c.get("commit") if isinstance(c, dict) else str(c))
        for c in commits.values()
        if c
    }
    pairwise_patch_diffs: list[dict[str, str]] = []
    patch_diff = ""
    if len(run_entries) >= 2:
        base_id = run_entries[0]["id"]
        base_p = (patches[base_id] or "").splitlines(keepends=True)
        for other in run_entries[1:]:
            oid = other["id"]
            diff_text = "".join(
                difflib.unified_diff(
                    base_p,
                    (patches[oid] or "").splitlines(keepends=True),
                    fromfile=f"{base_id}/git_diff.patch",
                    tofile=f"{oid}/git_diff.patch",
                )
            )
            pairwise_patch_diffs.append({"from": base_id, "to": oid, "diff": diff_text})
        patch_diff = "\n".join(d["diff"] for d in pairwise_patch_diffs if d["diff"])

    summary_parts = []
    for e in run_entries:
        c = commits.get(e["id"])
        sha = (c.get("commit")[:8] if isinstance(c, dict) and c.get("commit") else "unknown")
        dirty = " (dirty)" if isinstance(c, dict) and c.get("dirty") else ""
        summary_parts.append(f"{e['id'][:12]}@{sha}{dirty}")
    git_summary = " vs ".join(summary_parts)

    git_diff = {
        "commits": commits,
        "patches": patches,
        "same_commit": len(commit_shas) <= 1,
        "patch_diff": patch_diff,
        "git_patch_diff": patch_diff,
        "git_diff_b": patches[run_entries[1]["id"]] if len(run_entries) >= 2 else "",
        "git_summary": git_summary,
        "pairwise": pairwise_patch_diffs,
    }
    return config_diff, git_diff


def fetch_run_file_diff(run_a_id: str, run_b_id: str) -> dict[str, Any]:
    """Compute exact per-file diff between two runs via isolated provenance subprocess."""
    dir_a = safe_child(RUNS_DIR, safe_id(run_a_id, "run_id"))
    dir_b = safe_child(RUNS_DIR, safe_id(run_b_id, "run_id"))
    code = (
        "import json, sys\n"
        "from core.provenance import compute_run_diff\n"
        "res = compute_run_diff(sys.argv[1], sys.argv[2], repo_dir=sys.argv[3])\n"
        "print(json.dumps(res, ensure_ascii=False, default=str))\n"
    )
    empty_summary = {
        "total_files": 0,
        "added": 0,
        "modified": 0,
        "deleted": 0,
        "total_additions": 0,
        "total_deletions": 0,
    }
    try:
        proc = subprocess.run(
            [PYTHON_BIN, "-B", "-c", code, str(dir_a), str(dir_b), str(RESEARCH_DIR)],
            cwd=str(RESEARCH_DIR if RESEARCH_DIR.is_dir() else DATA_DIR),
            env=_research_env(),
            capture_output=True,
            text=True,
            timeout=25.0,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-400:])
        raw = extract_json_payload(proc.stdout)
        if not isinstance(raw, dict):
            raise RuntimeError("Unexpected compute_run_diff payload")
        files = list(raw.get("files") or [])
        summary = raw.get("file_summary")
        if not isinstance(summary, dict):
            summary = {
                "total_files": len(files),
                "added": sum(1 for f in files if f.get("status") == "added"),
                "modified": sum(1 for f in files if f.get("status") == "modified"),
                "deleted": sum(1 for f in files if f.get("status") == "deleted"),
                "total_additions": sum(int(f.get("additions") or 0) for f in files),
                "total_deletions": sum(int(f.get("deletions") or 0) for f in files),
            }
        return {
            "files": files,
            "file_summary": summary,
            "git_a": raw.get("git_a"),
            "git_b": raw.get("git_b"),
            "same_commit": bool(raw.get("same_commit", True)),
            "error": None,
        }
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        return {
            "files": [],
            "file_summary": empty_summary,
            "git_a": None,
            "git_b": None,
            "same_commit": True,
            "error": str(exc),
        }


def _build_compare(
    store: StudioStore,
    run_ids: list[str],
    *,
    diff_a: str | None = None,
    diff_b: str | None = None,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    all_metric_keys: list[str] = []

    for raw_id in run_ids[:6]:
        rid = safe_id(raw_id.strip(), "run_id")
        detail = _build_run_detail(store, rid, log_tail=2048)
        if detail is None:
            continue
        run = detail["run"]
        metrics = _extract_flat_metrics(detail["eval"], detail["status"], run, detail.get("history"))
        for mk in metrics:
            if mk not in all_metric_keys:
                all_metric_keys.append(mk)
        entries.append(
            {
                "id": rid,
                "exp_id": run["exp_id"],
                "robot": run["robot"],
                "mode": run["mode"],
                "phase": run["phase"],
                "tag": run.get("tag", ""),
                "sweep_id": run.get("sweep_id"),
                "created_at": run.get("created_at"),
                "eval_score": metrics.get("score", run.get("eval_score")),
                "metrics": metrics,
                "eval": detail["eval"],
                "curves": _extract_curves(detail["history"]),
                "videos": detail["videos"],
                "checkpoints": detail["checkpoints"],
                "git_commit": detail["git_commit"],
                "git_diff_patch": detail["git_diff"],
                "config_resolved": detail["config_resolved"],
                "config_resolved_yaml": detail["config_resolved_yaml"],
                "overrides": run.get("overrides", {}),
            }
        )

    # Order priority metrics first
    priority = [
        "score",
        "survival_rate",
        "cart_pos_rmse_m",
        "pole_tilt_rms_rad",
        "vel_rmse",
        "tilt_rms_rad",
        "max_disp_m",
        "torque_rms",
        "train_ep_return",
        "train_ep_len",
        "train_fps",
        "mean_return",
        "fps",
    ]
    ordered_keys = [k for k in priority if k in all_metric_keys] + [
        k for k in all_metric_keys if k not in priority
    ]

    best_by_metric: dict[str, dict[str, Any]] = {}
    for mk in ordered_keys:
        vals = [
            (e["id"], e["metrics"][mk])
            for e in entries
            if mk in e["metrics"] and isinstance(e["metrics"][mk], (int, float))
        ]
        if not vals:
            continue
        lower = _is_lower_better(mk)
        best_id, best_val = (min(vals, key=lambda x: x[1]) if lower else max(vals, key=lambda x: x[1]))
        best_by_metric[mk] = {
            "run_id": best_id,
            "value": best_val,
            "direction": "lower" if lower else "higher",
        }

    config_diff, git_diff = _compute_config_and_git_diff(entries)
    diff_pair: dict[str, str] | None = None
    file_diff: dict[str, Any] | None = None
    if len(entries) >= 2:
        valid_ids = [e["id"] for e in entries]
        id_a = safe_id(diff_a.strip(), "run_id") if (diff_a and diff_a.strip()) else valid_ids[0]
        id_b = safe_id(diff_b.strip(), "run_id") if (diff_b and diff_b.strip()) else valid_ids[1]
        if id_a == id_b and len(valid_ids) >= 2:
            id_b = next((x for x in valid_ids if x != id_a), valid_ids[1])
        diff_pair = {"a": id_a, "b": id_b}
        file_diff = fetch_run_file_diff(id_a, id_b)

    return {
        "runs": entries,
        "metric_keys": ordered_keys,
        "best_by_metric": best_by_metric,
        "config_diff": config_diff,
        "git_diff": git_diff,
        "diff_pair": diff_pair,
        "file_diff": file_diff,
    }


def _list_recent_exports(limit: int = 30) -> list[dict[str, Any]]:
    if not EXPORTS_DIR.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for d in sorted(EXPORTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if d.is_dir():
            meta = read_json(d / "export_meta.json")
            if isinstance(meta, dict):
                items.append(meta)
                if len(items) >= limit:
                    break
    return items


def _enrich_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for m in models:
        item = dict(m)
        run_dir = RUNS_DIR / m["run_id"]
        ckpt = resolve_checkpoint(m["run_id"], m["ckpt_name"])
        item["exists"] = ckpt is not None
        item["size_bytes"] = ckpt.stat().st_size if ckpt is not None else 0
        schema = read_json(run_dir / "interface_schema.json")
        item["has_schema"] = isinstance(schema, dict)
        if isinstance(schema, dict):
            groups = schema.get("obs_groups") if isinstance(schema.get("obs_groups"), dict) else {}
            pol = groups.get("policy") if isinstance(groups.get("policy"), dict) else None
            obs = pol or schema.get("obs") or schema.get("policy_obs") or schema.get("observations")
            act = schema.get("action") or schema.get("actions")
            item["obs_dim"] = (
                obs.get("dim")
                if isinstance(obs, dict)
                else (len(obs) if isinstance(obs, list) else schema.get("obs_dim"))
            )
            item["action_dim"] = (
                act.get("dim")
                if isinstance(act, dict)
                else (len(act) if isinstance(act, list) else schema.get("action_dim"))
            )
            if isinstance(act, dict):
                item["controller"] = act.get("controller")
                item["mapper"] = act.get("mapper")
        if ckpt is not None:
            try:
                ckpt_sha = _file_sha256(ckpt)
                sim_c = _read_valid_sim2sim_cache(m["run_id"], ckpt, ckpt_sha, duration=None)
                if sim_c is not None:
                    rep = sim_c.get("report") if isinstance(sim_c.get("report"), dict) else sim_c
                    item["cached_sim2sim"] = {
                        "ok": True,
                        "parity_max_abs_err": rep.get("parity_max_abs_err"),
                        "survival_rate": rep.get("survival_rate"),
                        "mean_tilt_rad": rep.get("mean_tilt_rad"),
                        "steps": rep.get("steps"),
                        "duration_s": rep.get("duration_s"),
                        "video_url": sim_c.get("video_url"),
                        "video_name": sim_c.get("video_name"),
                        "reused_bundle": bool(sim_c.get("reused_bundle")),
                        "created_at": sim_c.get("created_at"),
                    }
                else:
                    item["cached_sim2sim"] = None
                exp_map: dict[str, Any] = {}
                for fmt in ("bundle", "onnx", "torchscript"):
                    ec = _read_valid_export_cache(m["run_id"], ckpt, fmt, ckpt_sha)
                    if ec is not None:
                        ver = (ec.get("report") or {}).get("verification") or {}
                        exp_map[fmt] = {
                            "format": fmt,
                            "sdk_version": ec.get("sdk_version"),
                            "primary_file": ec.get("primary_file"),
                            "download_url": ec.get("download_url"),
                            "files": ec.get("files") or [],
                            "sdk_files": ec.get("sdk_files") or [],
                            "verified": ver.get("verified", True),
                            "created_at": ec.get("created_at"),
                        }
                item["cached_exports"] = exp_map
            except OSError:
                item["cached_sim2sim"] = None
                item["cached_exports"] = {}
        else:
            item["cached_sim2sim"] = None
            item["cached_exports"] = {}
        enriched.append(item)
    return enriched


class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        server_address: tuple[str, int],
        store: StudioStore | None = None,
        warm_caches: bool = True,
    ):
        ensure_dirs()
        self.store = store or StudioStore()
        super().__init__(server_address, StudioHandler)
        if warm_caches:
            # Warm active-robot + experiment schema cache so /api/state never blocks on CLI
            threading.Thread(target=_fetch_robot_info_sync, daemon=True).start()


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: StudioServer

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress noisy per-poll logs; errors go through send_error / stdout if needed
        return

    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Range, X-Filename")

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = 400) -> None:
        self._send_json({"ok": False, "error": message}, status=status)

    def _read_json_body(self, max_bytes: int = 2 * 1024 * 1024) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length < 0 or length > max_bytes:
            raise ValueError("Request body too large")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_file_with_ranges(
        self,
        file_path: Path,
        *,
        content_type: str | None = None,
        download_name: str | None = None,
        cache_control: str = "no-cache",
    ) -> None:
        if not file_path.is_file():
            self._send_error_json("File not found", 404)
            return
        size = file_path.stat().st_size
        ctype = content_type or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"

        range_header = self.headers.get("Range")
        start = 0
        end = size - 1
        status = HTTPStatus.OK

        if range_header and size > 0:
            m = _RANGE_RE.match(range_header.strip())
            if not m:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            r_start, r_end = m.groups()
            if r_start == "" and r_end == "":
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if r_start == "":
                suffix = int(r_end)
                start = max(0, size - suffix)
                end = size - 1
            else:
                start = int(r_start)
                end = int(r_end) if r_end else size - 1
            if start >= size or end < start:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT

        length = max(0, (end - start + 1) if size > 0 else 0)
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache_control)
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()

        if self.command == "HEAD" or length == 0:
            return

        chunk_size = 65536
        remaining = length
        with file_path.open("rb") as f:
            f.seek(start)
            while remaining > 0:
                chunk = f.read(min(chunk_size, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        try:
            if path == "/api/health":
                return self._send_json(
                    {"ok": True, "service": "rl-lab-v3-studio", "time": time.time()}
                )

            if path == "/api/state":
                return self._handle_state(qs)

            if path == "/api/experiments":
                return self._handle_experiments(qs)

            if path == "/api/runs":
                return self._handle_list_runs(qs)

            if path == "/api/compare":
                return self._handle_compare(qs)

            if path == "/api/models":
                starred = (qs.get("starred") or ["0"])[0] in ("1", "true", "yes")
                models = _enrich_models(
                    self.server.store.list_models(robot=active_robot_name(), starred_only=starred)
                )
                return self._send_json({"robot": active_robot_name(), "models": models})

            if path == "/api/models/artifacts":
                rid = (qs.get("run_id") or [""])[0]
                cname = (qs.get("ckpt_name") or qs.get("ckpt") or [""])[0] or None
                try:
                    return self._send_json(_collect_model_artifacts(rid, cname))
                except FileNotFoundError as exc:
                    return self._send_error_json(str(exc), 404)

            if path == "/api/robot":
                refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
                info = get_active_robot(refresh=refresh)
                if info is None:
                    return self._send_error_json("Active robot info unavailable (research/cli.py robot-info failed)", 503)
                return self._send_json({"robot": info})

            if path == "/api/robot/visual_config":
                robot_arg = (qs.get("robot") or [""])[0].strip()
                args = ["read", "--json"]
                if robot_arg:
                    args.extend(["--robot", safe_id(robot_arg, "robot")])
                return self._send_json(_run_robot_config_cli(args, timeout=45.0))

            if path == "/api/git":
                refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
                return self._send_json(fetch_git_status(refresh=refresh))

            if path == "/api/tree":
                return self._send_json(list_research_tree())

            if path == "/api/code/workspace":
                return self._send_json(sync_code_workspace(show_core=None))

            if path == "/api/onboard/status":
                return self._send_json(_run_onboard_cli(["status", "--json"], timeout=30.0))

            if path == "/api/courses":
                refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
                return self._handle_list_courses(refresh=refresh)

            if path == "/api/source":
                rel = (qs.get("path") or [""])[0]
                try:
                    return self._send_json(read_research_source(rel))
                except FileNotFoundError:
                    return self._send_error_json("Source file not found", 404)

            if path.startswith("/api/runs/"):
                rest = path[len("/api/runs/"):].strip("/")
                parts = rest.split("/")
                if len(parts) == 1 and parts[0]:
                    tail_bytes = int((qs.get("log_tail") or ["16384"])[0])
                    detail = _build_run_detail(self.server.store, parts[0], log_tail=tail_bytes)
                    if detail is None:
                        return self._send_error_json("Run not found", 404)
                    return self._send_json(detail)
                if len(parts) == 2 and parts[1] == "diff":
                    return self._handle_run_diff(parts[0], qs)
                if len(parts) == 3 and parts[1] == "video":
                    return self._handle_run_video(parts[0], parts[2])
                if len(parts) >= 3 and parts[1] == "exports":
                    rid = safe_id(parts[0], "run_id")
                    segs = [s for s in parts[2:] if s]
                    if not segs:
                        return self._send_error_json("Export artifact not found", 404)
                    target = safe_child(_run_exports_root(rid), *segs)
                    if not target.is_file():
                        return self._send_error_json("Export artifact not found", 404)
                    is_video = target.suffix.lower() == ".mp4"
                    inline = is_video or (qs.get("inline") or ["0"])[0] in ("1", "true", "yes")
                    ctype = (
                        "video/mp4"
                        if is_video
                        else ("text/plain" if (inline and target.suffix.lower() in _EXPORT_PREVIEW_EXTS) else None)
                    )
                    return self._serve_file_with_ranges(
                        target,
                        content_type=ctype,
                        download_name=None if inline else target.name,
                        cache_control="no-cache" if is_video else "no-store",
                    )
                return self._send_error_json("Not found", 404)

            if path.startswith("/api/exports/"):
                rel = path[len("/api/exports/"):].strip("/")
                if not rel:
                    return self._send_json({"exports": _list_recent_exports()})
                segs = [s for s in rel.split("/") if s]
                target = safe_child(EXPORTS_DIR, *segs)
                if not target.is_file():
                    return self._send_error_json("Export artifact not found", 404)
                is_video = target.suffix.lower() == ".mp4"
                inline = is_video or (qs.get("inline") or ["0"])[0] in ("1", "true", "yes")
                return self._serve_file_with_ranges(
                    target,
                    content_type="video/mp4" if is_video else None,
                    download_name=None if inline else target.name,
                    cache_control="public, max-age=30" if is_video else "no-store",
                )

            if path.startswith("/api/"):
                return self._send_error_json("Unknown API endpoint", 404)

            # Static Web Cockpit assets
            return self._handle_static(path)

        except ValueError as exc:
            return self._send_error_json(str(exc), 400)
        except Exception as exc:
            return self._send_error_json(f"Internal error: {exc}", 500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        try:
            # Binary / multipart upload handled before JSON body parsing
            if path == "/api/onboard/upload":
                return self._handle_onboard_upload(qs)

            body = self._read_json_body()

            if path == "/api/onboard/inspect_path":
                return self._handle_onboard_inspect_path(body)
            if path == "/api/onboard/generate":
                return self._handle_onboard_generate(body)
            if path == "/api/onboard/activate":
                return self._handle_onboard_activate(body)
            if path == "/api/courses/create":
                return self._handle_create_course(body)
            if path == "/api/courses/delete":
                return self._handle_delete_course(body)
            if path == "/api/robot/visual_config":
                return self._handle_save_robot_visual_config(body)
            if path == "/api/source/save":
                try:
                    res = save_research_source(str(body.get("path") or ""), body.get("content"))
                except FileNotFoundError as exc:
                    return self._send_error_json(f"Source file not found: {exc}", 404)
                return self._send_json(res)
            if path == "/api/code/open":
                try:
                    return self._handle_code_open(body)
                except FileNotFoundError as exc:
                    return self._send_error_json(f"Source file not found: {exc}", 404)
            if path == "/api/code/workspace":
                show_core_arg = body.get("show_core")
                if show_core_arg is not None and not isinstance(show_core_arg, bool):
                    show_core_arg = str(show_core_arg).lower() in ("1", "true", "yes")
                return self._send_json(sync_code_workspace(show_core=show_core_arg))
            if path == "/api/transfer_preview":
                return self._handle_transfer_preview(body)
            if path == "/api/smoke":
                return self._handle_enqueue(body, mode="smoke")
            if path == "/api/run":
                return self._handle_enqueue(body, mode="run")
            if path == "/api/sweep":
                return self._handle_sweep(body)
            if path == "/api/models/star":
                return self._handle_star_model(body)
            if path == "/api/models/rename":
                return self._handle_rename_model(body)
            if path == "/api/models/delete":
                return self._handle_delete_model(
                    str(body.get("run_id") or ""),
                    str(body.get("ckpt_name") or body.get("ckpt") or ""),
                )
            if path == "/api/export":
                return self._handle_export(body)
            if path == "/api/sim2sim":
                return self._handle_sim2sim(body)
            if path == "/api/viewer":
                res = manage_viewer(self.server.store, body)
                return self._send_json({"ok": True, "viewer": res})
            if path == "/api/worker_config":
                cfg = save_worker_config(body)
                return self._send_json(
                    {"ok": True, "worker_config": cfg, "worker": get_worker_status()}
                )

            if path.startswith("/api/runs/"):
                rest = path[len("/api/runs/"):].strip("/")
                parts = rest.split("/")
                if len(parts) == 2 and parts[1] == "control":
                    return self._handle_run_control(parts[0], body)
                if len(parts) == 2 and parts[1] == "eval":
                    return self._handle_run_eval(parts[0], body)
                if len(parts) == 2 and parts[1] == "delete":
                    return self._handle_delete_run(parts[0])

            return self._send_error_json("Unknown POST endpoint", 404)

        except ValueError as exc:
            return self._send_error_json(str(exc), 400)
        except Exception as exc:
            return self._send_error_json(f"Internal error: {exc}", 500)

    # -------------------------------------------------------------- GET handlers
    def _handle_state(self, qs: dict[str, list[str]]) -> None:
        store = self.server.store
        robot_info = get_active_robot()
        robot = robot_info.get("name") if robot_info else None
        tel = collect_telemetry()
        worker = get_worker_status()
        vstat = viewer_status(store)
        runs = [_enrich_run_summary(r) for r in store.list_runs(robot=robot, limit=80)]
        sweeps = store.list_sweeps(robot=robot, limit=30)
        models = _enrich_models(store.list_models(robot=robot, limit=150))
        exp_cache = _EXP_CACHE["data"] or {}
        experiments_brief = [
            {
                "id": e.get("id"),
                "title": e.get("title"),
                "description": e.get("description", ""),
                "file": e.get("file"),
                "tags": e.get("tags", []),
                "has_custom_train": bool(e.get("has_custom_train")),
            }
            for e in exp_cache.get("experiments", [])
        ]

        tb_up = _port_listening(6009)
        cs_up = _port_listening(8085)
        vnc_up = vnc_listening()
        services = {
            "tensorboard": {"up": tb_up, "url": TENSORBOARD_URL},
            "code_server": {"up": cs_up, "url": CODE_SERVER_URL},
            "vnc": {"up": vnc_up, "url": VNC_URL},
        }
        git_full = fetch_git_status(refresh=False)
        mod_f = list(git_full.get("modified_files") or git_full.get("changed_files") or [])
        unt_f = list(git_full.get("untracked_files") or git_full.get("added_files") or [])
        del_f = list(git_full.get("deleted_files") or [])
        dirty_cnt = (
            int(git_full["dirty_count"])
            if isinstance(git_full.get("dirty_count"), int)
            else len(set(mod_f) | set(unt_f) | set(del_f))
        )
        git_brief = {
            "ok": bool(git_full.get("ok")),
            "commit": git_full.get("commit"),
            "branch": git_full.get("branch"),
            "dirty": bool(git_full.get("dirty")),
            "dirty_count": dirty_cnt,
            "changed_count": dirty_cnt,
            "modified_files": mod_f,
            "untracked_files": unt_f,
            "changed_files": mod_f,
            "added_files": unt_f,
            "deleted_files": del_f,
        }
        instance = {
            "container": os.environ.get("RL_CONTAINER", "urdt"),
            "ssh_host": os.environ.get("RL_SSH_HOST", "user@your-server"),
            "host_research_dir": os.environ.get(
                "RL_HOST_RESEARCH_DIR", str(RESEARCH_DIR)
            ),
            "container_research_dir": str(RESEARCH_DIR),
            "workspace_file": CODE_WORKSPACE_FILE.as_posix(),
            "panel_port": os.environ.get("RL_PANEL_PORT", "18092"),
        }
        ws_prefs = _load_workspace_prefs()
        code_workspace = {
            "show_core": bool(ws_prefs.get("show_core", False)),
            "readonly_core": not bool(ws_prefs.get("show_core", False)),
            "workspace_path": CODE_WORKSPACE_FILE.as_posix(),
            "workspace_url": f"/code/?workspace={CODE_WORKSPACE_FILE.as_posix()}",
        }
        return self._send_json(
            {
                "time": time.time(),
                "instance": instance,
                "code_workspace": code_workspace,
                "robot": robot_info,
                "git": git_brief,
                "experiments": experiments_brief,
                "telemetry": tel,
                "worker": worker,
                "viewer": vstat,
                "services": services,
                "runs": runs,
                "sweeps": sweeps,
                "models": models,
                "exports": _list_recent_exports(20),
            }
        )

    def _handle_experiments(self, qs: dict[str, list[str]]) -> None:
        refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
        data = fetch_experiments(refresh=refresh)
        return self._send_json(
            {
                "robot": data.get("robot") or get_active_robot(),
                "experiments": data["experiments"],
                "cached_at": data["cached_at"],
                "error": data["error"],
            }
        )

    def _handle_list_runs(self, qs: dict[str, list[str]]) -> None:
        robot = active_robot_name()
        phase = (qs.get("phase") or [None])[0]
        mode = (qs.get("mode") or [None])[0]
        sweep_id = (qs.get("sweep_id") or [None])[0]
        limit = int((qs.get("limit") or ["100"])[0])
        runs = [
            _enrich_run_summary(r)
            for r in self.server.store.list_runs(
                robot=robot, phase=phase, mode=mode, sweep_id=sweep_id, limit=limit
            )
        ]
        return self._send_json({"runs": runs})

    def _handle_compare(self, qs: dict[str, list[str]]) -> None:
        raw = (qs.get("runs") or [""])[0]
        run_ids = [r.strip() for r in raw.split(",") if r.strip()]
        if not run_ids:
            return self._send_error_json("Missing ?runs=id1,id2,... parameter", 400)
        diff_a = (qs.get("diff_a") or [None])[0]
        diff_b = (qs.get("diff_b") or [None])[0]
        return self._send_json(_build_compare(self.server.store, run_ids, diff_a=diff_a, diff_b=diff_b))

    def _handle_run_video(self, run_id: str, name: str) -> None:
        rid = safe_id(run_id, "run_id")
        vname = safe_id(name, "video_name")
        run_dir = safe_child(RUNS_DIR, rid)
        for cand in (run_dir / "videos" / vname, run_dir / vname):
            if cand.is_file():
                return self._serve_file_with_ranges(
                    cand, content_type="video/mp4", cache_control="public, max-age=30"
                )
        return self._send_error_json("Video not found", 404)

    def _handle_run_diff(self, run_id: str, qs: dict[str, list[str]]) -> None:
        rid = safe_id(run_id, "run_id")
        detail = _build_run_detail(self.server.store, rid, log_tail=1024)
        if detail is None:
            return self._send_error_json("Run not found", 404)
        payload: dict[str, Any] = {
            "run_id": rid,
            "git_commit": detail["git_commit"],
            "git_diff_patch": detail["git_diff"],
            "config_resolved_yaml": detail["config_resolved_yaml"],
            "config_resolved": detail["config_resolved"],
        }
        other = (qs.get("other") or [None])[0]
        if other:
            other_id = safe_id(other.strip(), "run_id")
            cmp_data = _build_compare(self.server.store, [rid, other_id], diff_a=rid, diff_b=other_id)
            payload["config_diff"] = cmp_data["config_diff"]
            payload["git_diff"] = cmp_data["git_diff"]
            payload["diff_pair"] = cmp_data["diff_pair"]
            payload["file_diff"] = cmp_data["file_diff"]
        return self._send_json(payload)

    def _handle_static(self, path: str) -> None:
        rel = path.lstrip("/")
        if not rel or rel == "/":
            rel = "index.html"
        segs = [s for s in rel.split("/") if s]
        try:
            target = safe_child(WEB_DIR, *segs)
        except ValueError:
            return self._send_error_json("Not found", 404)
        if not target.is_file():
            # SPA fallback for unknown non-file routes without extension
            if "." not in segs[-1]:
                target = WEB_DIR / "index.html"
            else:
                return self._send_error_json("Not found", 404)
        return self._serve_file_with_ranges(target, cache_control="no-cache")

    # ------------------------------------------------------------- POST handlers
    def _handle_transfer_preview(self, body: dict[str, Any]) -> None:
        exp_id = str(body.get("exp_id") or body.get("exp") or "").strip()
        if not exp_id:
            raise ValueError("Missing exp_id")
        ckpt_path: Path | None = None
        if body.get("from_ckpt"):
            p = Path(str(body["from_ckpt"]))
            if p.is_file():
                ckpt_path = p
        elif body.get("from_run"):
            ckpt_path = resolve_checkpoint(
                str(body["from_run"]), body.get("ckpt") or body.get("ckpt_name")
            )
        if ckpt_path is None:
            raise ValueError("未找到可用于热启动预览的源模型 checkpoint")

        args = ["preview-transfer", "--exp", exp_id, "--from-ckpt", str(ckpt_path)]
        overrides = body.get("overrides")
        if isinstance(overrides, dict) and overrides:
            args.extend(["--overrides-json", json.dumps(overrides, ensure_ascii=False)])

        rc, out, err = _run_research_cli(args, timeout=30.0)
        if rc != 0:
            raise ValueError((err or out or f"preview-transfer exited with {rc}").strip()[-800:])
        report = extract_json_payload(out)
        return self._send_json({"ok": True, "from_ckpt": str(ckpt_path), "report": report})

    def _handle_enqueue(self, body: dict[str, Any], *, mode: str) -> None:
        exp_id = str(body.get("exp_id") or body.get("exp") or "").strip()
        if not exp_id:
            raise ValueError("Missing exp_id")
        robot = _lookup_exp_robot(exp_id, body.get("robot"))
        overrides = body.get("overrides") or {}
        if not isinstance(overrides, dict):
            raise ValueError("overrides must be a JSON object")
        from_run = body.get("from_run") or body.get("from") or None
        transfer_mode = str(body.get("transfer_mode") or body.get("transfer") or ("auto" if from_run else "none"))
        tag = str(body.get("tag") or "")
        meta = {
            "gui": bool(body.get("gui", False)),
            "eval_after": bool(body.get("eval_after", mode == "run")),
            "record_video": bool(body.get("record_video", mode == "run")),
            "ckpt_name": body.get("ckpt") or body.get("ckpt_name") or None,
            "from_ckpt": body.get("from_ckpt") or None,
        }
        run = self.server.store.create_run(
            exp_id=exp_id,
            robot=robot,
            mode=mode,
            overrides=overrides,
            from_run=str(from_run) if from_run else None,
            transfer_mode=transfer_mode,
            tag=tag,
            meta=meta,
        )
        return self._send_json({"ok": True, "run_id": run["id"], "run": run}, status=201)

    def _handle_sweep(self, body: dict[str, Any]) -> None:
        exp_id = str(body.get("exp_id") or body.get("exp") or "").strip()
        if not exp_id:
            raise ValueError("Missing exp_id")
        axes = body.get("axes")
        if not isinstance(axes, dict) or not axes:
            raise ValueError("Sweep requires non-empty axes object")
        robot = _lookup_exp_robot(exp_id, body.get("robot"))
        overrides = body.get("overrides") or {}
        from_run = body.get("from_run") or body.get("from") or None
        transfer_mode = str(body.get("transfer_mode") or body.get("transfer") or ("auto" if from_run else "none"))
        meta = {
            "gui": False,
            "eval_after": bool(body.get("eval_after", True)),
            "record_video": bool(body.get("record_video", True)),
            "ckpt_name": body.get("ckpt") or body.get("ckpt_name") or None,
            "from_ckpt": body.get("from_ckpt") or None,
        }
        sweep, runs = self.server.store.create_sweep(
            exp_id=exp_id,
            robot=robot,
            base_overrides=overrides,
            axes=axes,
            from_run=str(from_run) if from_run else None,
            transfer_mode=transfer_mode,
            tag=str(body.get("tag") or ""),
            note=str(body.get("note") or ""),
            meta=meta,
        )
        return self._send_json(
            {
                "ok": True,
                "sweep_id": sweep["id"],
                "sweep": sweep,
                "run_ids": [r["id"] for r in runs],
                "runs": runs,
            },
            status=201,
        )

    def _handle_run_control(self, run_id: str, body: dict[str, Any]) -> None:
        rid = safe_id(run_id, "run_id")
        action = str(body.get("action") or body.get("command") or "").strip().lower()
        if action not in ("pause", "resume", "save_stop", "stop", "cancel"):
            raise ValueError(f"Unsupported control action: {action!r}")
        run = self.server.store.get_run(rid)
        if not run:
            return self._send_error_json("Run not found", 404)

        if run["phase"] == "queued" and action in ("cancel", "stop", "save_stop"):
            updated = self.server.store.update_run(rid, phase="cancelled", error="Cancelled by user")
            return self._send_json({"ok": True, "run_id": rid, "action": action, "phase": updated["phase"]})

        if run["phase"] not in ("running", "paused"):
            return self._send_json(
                {
                    "ok": True,
                    "run_id": rid,
                    "action": action,
                    "phase": run["phase"],
                    "note": "Run is not active",
                }
            )

        run_dir = safe_child(RUNS_DIR, rid)
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            run_dir / "control.json",
            {
                "command": "stop" if action == "cancel" else action,
                "action": "stop" if action == "cancel" else action,
                "ts": time.time(),
            },
        )
        new_phase = run["phase"]
        if action == "pause":
            new_phase = "paused"
            self.server.store.update_run(rid, phase="paused")
        elif action == "resume":
            new_phase = "running"
            self.server.store.update_run(rid, phase="running")

        return self._send_json({"ok": True, "run_id": rid, "action": action, "phase": new_phase})

    def _handle_run_eval(self, run_id: str, body: dict[str, Any]) -> None:
        rid = safe_id(run_id, "run_id")
        target = self.server.store.get_run(rid)
        if not target:
            return self._send_error_json("Run not found", 404)
        ckpt_name = body.get("ckpt") or body.get("ckpt_name")
        ckpt = resolve_checkpoint(rid, ckpt_name)
        if ckpt is None:
            raise ValueError(f"运行 {rid} 中尚无可用的 .pt checkpoint")
        exp_id = str(body.get("exp_id") or target["exp_id"])
        eval_run = self.server.store.create_run(
            exp_id=exp_id,
            robot=target["robot"],
            mode="eval",
            overrides={},
            from_run=rid,
            transfer_mode="none",
            tag=f"eval:{rid}",
            meta={
                "ckpt_name": ckpt.name,
                "record_video": bool(body.get("record_video", True)),
                "sim2sim": bool(body.get("sim2sim", False)),
                "gui": False,
            },
        )
        return self._send_json(
            {"ok": True, "run_id": eval_run["id"], "target_run_id": rid, "run": eval_run},
            status=201,
        )

    def _handle_star_model(self, body: dict[str, Any]) -> None:
        run_id = safe_id(str(body.get("run_id") or ""), "run_id")
        ckpt_name = safe_id(str(body.get("ckpt_name") or body.get("ckpt") or "model_best.pt"), "ckpt_name")
        starred = body.get("starred")
        if starred is not None:
            starred = bool(starred)
        label = body.get("label")
        model = self.server.store.star_model(
            run_id=run_id,
            ckpt_name=ckpt_name,
            starred=starred,
            label=str(label) if label is not None else None,
        )
        return self._send_json({"ok": True, "model": model})

    def _handle_export(self, body: dict[str, Any]) -> None:
        run_id = safe_id(str(body.get("run_id") or ""), "run_id")
        ckpt_name = body.get("ckpt_name") or body.get("ckpt")
        fmt = str(body.get("format") or "bundle").strip().lower()
        if fmt not in ("bundle", "onnx", "torchscript"):
            raise ValueError("format 必须为 bundle | onnx | torchscript")
        verify = bool(body.get("verify", True))
        force = bool(body.get("force", False))

        ckpt = resolve_checkpoint(run_id, ckpt_name)
        if ckpt is None:
            raise ValueError(f"运行 {run_id} 中未找到 checkpoint ({ckpt_name or 'auto'})")
        ckpt_sha = _file_sha256(ckpt)

        def _do_export() -> dict[str, Any]:
            if not force:
                cached = _read_valid_export_cache(run_id, ckpt, fmt, ckpt_sha)
                if cached is not None:
                    return {**cached, "ok": True, "cached": True}

            out_dir = _export_cache_dir(run_id, ckpt.stem, fmt)
            out_dir.mkdir(parents=True, exist_ok=True)
            dir_name = out_dir.name

            args = ["export", str(ckpt), "--format", fmt, "--out", str(out_dir)]
            if verify:
                args.append("--verify")
            if force:
                args.append("--force")

            rc, out, err = _run_research_cli(args, timeout=180.0)
            if rc != 0:
                raise ValueError((err or out or f"export failed (rc={rc})").strip()[-1000:])

            report = read_json(out_dir / "export_report.json")
            if report is None:
                try:
                    report = extract_json_payload(out)
                except ValueError:
                    report = {"raw_output": out.strip()[-1000:]}

            files = _list_dir_export_files(run_id, dir_name, out_dir)
            bmeta = read_json(out_dir / "bundle_meta.json")
            bmeta_ver = bmeta.get("sdk_version") if isinstance(bmeta, dict) else 0
            sdk_version = int(
                (report.get("sdk_version") if isinstance(report, dict) else 0)
                or bmeta_ver
                or 0
            )
            sdk_files = _list_dir_sdk_files(
                run_id, dir_name, out_dir, report if isinstance(report, dict) else None
            )
            preferred = (
                ("bundle.zip", "policy.onnx", "policy.ts")
                if fmt == "bundle"
                else ("policy.onnx", "policy.ts", "bundle.zip")
            )
            primary = None
            for pname in preferred:
                for f in files:
                    if f["name"] == pname or f["name"].endswith(pname):
                        primary = f
                        break
                if primary:
                    break
            if primary is None and files:
                primary = max(files, key=lambda x: x["size_bytes"])

            meta = {
                "export_id": f"{run_id}/{dir_name}",
                "run_id": run_id,
                "ckpt_name": ckpt.name,
                "ckpt_sha256": ckpt_sha,
                "format": fmt,
                "sdk_version": sdk_version,
                "created_at": time.time(),
                "report": report,
                "files": files,
                "sdk_files": sdk_files,
                "download_url": primary["url"] if primary else None,
                "primary_file": primary["name"] if primary else None,
            }
            write_json_atomic(out_dir / "cache_meta.json", meta)
            write_json_atomic(out_dir / "export_meta.json", meta)
            return {"ok": True, "cached": False, **meta}

        res, coalesced = _run_single_flight(("export", run_id, ckpt.name, fmt), _do_export)
        res["coalesced"] = coalesced
        return self._send_json(res)

    def _handle_sim2sim(self, body: dict[str, Any]) -> None:
        run_id = safe_id(str(body.get("run_id") or ""), "run_id")
        ckpt_name = body.get("ckpt_name") or body.get("ckpt")
        duration = max(0.5, min(30.0, float(body.get("duration", 4.0))))
        force = bool(body.get("force", False))
        force_export = bool(body.get("force_export", False))

        ckpt = resolve_checkpoint(run_id, ckpt_name)
        if ckpt is None:
            raise ValueError(f"运行 {run_id} 中未找到 checkpoint ({ckpt_name or 'auto'})")
        ckpt_sha = _file_sha256(ckpt)

        def _do_sim2sim() -> dict[str, Any]:
            if not force:
                cached = _read_valid_sim2sim_cache(run_id, ckpt, ckpt_sha, duration=duration)
                if cached is not None:
                    return {**cached, "ok": True, "cached": True}

            # Avoid racing with an active bundle export for the same checkpoint
            _wait_if_inflight(("export", run_id, ckpt.name, "bundle"), timeout=180.0)

            out_dir = _sim2sim_cache_dir(run_id, ckpt.stem)
            bundle_dir = _export_cache_dir(run_id, ckpt.stem, "bundle")
            out_dir.mkdir(parents=True, exist_ok=True)
            bundle_dir.mkdir(parents=True, exist_ok=True)

            args = [
                "sim2sim",
                str(ckpt),
                "--out",
                str(out_dir),
                "--bundle-dir",
                str(bundle_dir),
                "--duration",
                str(duration),
                "--record-video",
            ]
            if force_export:
                args.append("--force")

            rc, out, err = _run_research_cli(args, timeout=120.0)
            if rc != 0:
                try:
                    parsed_err = extract_json_payload(out)
                    if isinstance(parsed_err, dict) and parsed_err.get("error"):
                        raise ValueError(str(parsed_err["error"]))
                except ValueError as inner:
                    if "Could not extract JSON" not in str(inner) and "Empty stdout" not in str(inner):
                        raise
                raise ValueError((err or out or f"sim2sim failed (rc={rc})").strip()[-1000:])

            report = read_json(out_dir / "sim2sim_report.json")
            if report is None:
                report = extract_json_payload(out)
            if not isinstance(report, dict):
                raise ValueError("Unexpected sim2sim report payload")

            video_url = None
            video_name = None
            video_rel = None
            vpath = report.get("video_path")
            if vpath and Path(str(vpath)).is_file():
                vp = Path(str(vpath)).resolve()
                if out_dir.resolve() in vp.parents:
                    video_rel = vp.relative_to(out_dir.resolve()).as_posix()
                    video_name = vp.name
                    video_url = f"/api/runs/{run_id}/exports/{out_dir.name}/{video_rel}"
            if video_url is None:
                mp4s = sorted(out_dir.rglob("*.mp4"))
                if mp4s:
                    video_rel = mp4s[0].relative_to(out_dir).as_posix()
                    video_name = mp4s[0].name
                    video_url = f"/api/runs/{run_id}/exports/{out_dir.name}/{video_rel}"

            # Mirror report into run_dir/sim2sim_report.json for run detail inspection
            run_dir = RUNS_DIR / run_id
            if run_dir.is_dir():
                try:
                    write_json_atomic(run_dir / "sim2sim_report.json", report)
                except OSError:
                    pass

            ok_flag = bool(report.get("ok", True))
            meta = {
                **report,
                "ok": ok_flag,
                "export_id": f"{run_id}/{out_dir.name}",
                "run_id": run_id,
                "ckpt_name": ckpt.name,
                "ckpt_sha256": ckpt_sha,
                "requested_duration": duration,
                "created_at": time.time(),
                "video_rel": video_rel,
                "video_name": video_name,
                "video_url": video_url,
                "bundle_dir": str(bundle_dir),
                "reused_bundle": bool(report.get("reused_bundle", False)),
                "report": report,
            }
            if ok_flag:
                write_json_atomic(out_dir / "cache_meta.json", meta)
            return {**meta, "cached": False}

        res, coalesced = _run_single_flight(
            ("sim2sim", run_id, ckpt.name, round(duration, 2)), _do_sim2sim
        )
        res["coalesced"] = coalesced
        return self._send_json(res)

    # ------------------------------------------------------ Onboarding handlers
    def _handle_onboard_upload(self, qs: dict[str, list[str]]) -> None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Missing Content-Length header")
        length = int(raw_len)
        if length <= 0:
            raise ValueError("Uploaded file is empty")
        if length > _UPLOAD_MAX_BYTES:
            raise ValueError(f"Upload exceeds 100 MiB limit ({length} bytes)")
        raw_body = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")

        if "multipart/form-data" in ctype.lower():
            raw_fname, file_bytes = _parse_multipart_upload(raw_body, ctype)
        else:
            raw_fname = (
                unquote(self.headers.get("X-Filename") or "")
                or (qs.get("filename") or [""])[0]
            )
            file_bytes = raw_body

        clean_name = _sanitize_upload_filename(raw_fname)
        uid = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime())}_{secrets.token_hex(3)}"
        upload_dir = safe_child(UPLOADS_DIR, uid)
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = safe_child(upload_dir, clean_name)
        dest.write_bytes(file_bytes)

        inspected = _run_onboard_cli(["inspect", str(dest), "--json"], timeout=60.0)
        inspected.setdefault("ok", True)
        inspected["uploaded_path"] = str(dest)
        inspected["filename"] = clean_name
        inspected["size_bytes"] = len(file_bytes)
        return self._send_json(inspected)

    def _handle_onboard_inspect_path(self, body: dict[str, Any]) -> None:
        raw_path = str(body.get("path") or "").strip()
        try:
            target = _resolve_inspectable_asset(raw_path)
        except FileNotFoundError as exc:
            return self._send_error_json(f"File not found: {exc}", 404)
        inspected = _run_onboard_cli(["inspect", str(target), "--json"], timeout=60.0)
        inspected.setdefault("ok", True)
        inspected["inspected_path"] = str(target)
        return self._send_json(inspected)

    def _handle_onboard_generate(self, body: dict[str, Any]) -> None:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_spec = UPLOADS_DIR / f"spec_{os.getpid()}_{secrets.token_hex(4)}.json"
        write_json_atomic(tmp_spec, body)
        try:
            res = _run_onboard_cli(
                ["generate", "--spec-json", str(tmp_spec), "--json"],
                timeout=180.0,
            )
        finally:
            try:
                tmp_spec.unlink(missing_ok=True)
            except OSError:
                pass
        _invalidate_robot_caches()
        if res.get("activated"):
            get_active_robot(refresh=True)
        try:
            sync_code_workspace()
        except Exception:
            pass
        return self._send_json(res)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path.startswith("/api/runs/"):
                rest = path[len("/api/runs/"):].strip("/")
                parts = rest.split("/")
                if len(parts) == 1 and parts[0]:
                    return self._handle_delete_run(parts[0])
            if path.startswith("/api/models/"):
                rest = path[len("/api/models/"):].strip("/")
                parts = rest.split("/")
                if len(parts) == 2 and parts[0] and parts[1]:
                    return self._handle_delete_model(parts[0], parts[1])
            return self._send_error_json("Unknown API endpoint", 404)
        except ValueError as exc:
            return self._send_error_json(str(exc), 400)
        except Exception as exc:
            return self._send_error_json(f"Internal error: {exc}", 500)

    def _handle_delete_model(self, run_id: str, ckpt_name: str) -> None:
        rid = safe_id(run_id.strip(), "run_id")
        cname = safe_id(ckpt_name.strip(), "ckpt_name")
        if not cname.endswith(".pt"):
            raise ValueError(f"仅支持删除 .pt 模型文件，收到：{cname!r}")

        run = self.server.store.get_run(rid)
        if run is not None and run.get("phase") in ("running", "paused", "queued"):
            return self._send_error_json(
                f"运行 {rid} 当前处于 {run.get('phase')} 状态，请先停止或取消后再删除模型。", 400
            )

        deleted_row = self.server.store.delete_model(rid, cname)
        removed_files: list[str] = []
        runs_root = RUNS_DIR.resolve()
        run_dir = safe_child(RUNS_DIR, rid)
        for cand in (run_dir / "checkpoints" / cname, run_dir / cname):
            try:
                resolved = cand.resolve()
                if cand.is_file() and not cand.is_symlink() and runs_root in resolved.parents:
                    cand.unlink()
                    removed_files.append(str(cand.relative_to(RUNS_DIR)))
            except OSError:
                pass

        if deleted_row is None and not removed_files:
            return self._send_error_json(f"未找到模型 {rid}/{cname}", 404)

        # Clean up cached export / sim2sim folders specific to this checkpoint
        stem = Path(cname).stem
        cache_dirs = [_sim2sim_cache_dir(rid, stem)] + [
            _export_cache_dir(rid, stem, fmt) for fmt in ("bundle", "onnx", "torchscript")
        ]
        for cdir in cache_dirs:
            try:
                if cdir.is_dir() and not cdir.is_symlink() and runs_root in cdir.resolve().parents:
                    shutil.rmtree(cdir, ignore_errors=True)
            except OSError:
                pass

        return self._send_json(
            {
                "ok": True,
                "deleted": {"run_id": rid, "ckpt_name": cname},
                "removed_files": removed_files,
            }
        )

    def _handle_rename_model(self, body: dict[str, Any]) -> None:
        rid = safe_id(str(body.get("run_id") or "").strip(), "run_id")
        old_name = safe_id(str(body.get("ckpt_name") or body.get("old_name") or "").strip(), "ckpt_name")
        raw_new = str(body.get("new_name") or body.get("new_ckpt_name") or "").strip()
        if not raw_new:
            raise ValueError("新模型名称不能为空")
        if not raw_new.lower().endswith(".pt"):
            raw_new = f"{raw_new}.pt"
        new_name = safe_id(raw_new, "new_name")
        if not old_name.endswith(".pt") or not new_name.endswith(".pt"):
            raise ValueError("模型名称必须为 .pt 文件名（支持字母、数字、下划线、短横线与点）")

        run = self.server.store.get_run(rid)
        if run is not None and run.get("phase") in ("running", "paused", "queued"):
            return self._send_error_json(
                f"运行 {rid} 当前处于 {run.get('phase')} 状态，请先停止或取消后再重命名模型。", 400
            )

        if old_name == new_name:
            model = self.server.store.rename_model(rid, old_name, new_name)
            return self._send_json({"ok": True, "model": model, "old_ckpt_name": old_name, "new_ckpt_name": new_name})

        runs_root = RUNS_DIR.resolve()
        src_ckpt = resolve_checkpoint(rid, old_name)
        if src_ckpt is None or not src_ckpt.is_file():
            return self._send_error_json(f"未找到模型权重文件 {rid}/{old_name}", 404)
        dst_ckpt = safe_child(src_ckpt.parent, new_name)
        if dst_ckpt.exists():
            raise ValueError(f"目标文件 {new_name} 已存在，请换一个名称")
        if runs_root not in src_ckpt.resolve().parents or runs_root not in dst_ckpt.resolve().parents:
            raise ValueError("非法模型路径")

        # Update DB first (verifies no duplicate row), then rename disk file cleanly (rollback DB on OSError)
        model = self.server.store.rename_model(rid, old_name, new_name)
        try:
            src_ckpt.rename(dst_ckpt)
        except OSError as exc:
            try:
                self.server.store.rename_model(rid, new_name, old_name)
            except Exception:
                pass
            raise ValueError(f"重命名磁盘文件失败：{exc}") from None

        # Migrate per-checkpoint export & sim2sim cache folders so cached videos & bundles keep working immediately
        old_stem = Path(old_name).stem
        new_stem = Path(new_name).stem
        pairs: list[tuple[Path, Path]] = [
            (_sim2sim_cache_dir(rid, old_stem), _sim2sim_cache_dir(rid, new_stem))
        ] + [
            (_export_cache_dir(rid, old_stem, fmt), _export_cache_dir(rid, new_stem, fmt))
            for fmt in ("bundle", "onnx", "torchscript")
        ]
        for old_dir, new_dir in pairs:
            try:
                if (
                    old_dir.is_dir()
                    and not old_dir.is_symlink()
                    and not new_dir.exists()
                    and runs_root in old_dir.resolve().parents
                ):
                    old_dir.rename(new_dir)
                    meta_p = new_dir / "cache_meta.json"
                    if meta_p.is_file():
                        raw_meta = meta_p.read_text(encoding="utf-8", errors="replace")
                        updated_meta = raw_meta.replace(
                            f"/exports/{old_dir.name}/", f"/exports/{new_dir.name}/"
                        )
                        try:
                            meta_obj = json.loads(updated_meta)
                            if isinstance(meta_obj, dict):
                                if meta_obj.get("ckpt_name") == old_name:
                                    meta_obj["ckpt_name"] = new_name
                                if isinstance(meta_obj.get("dir_name"), str) and meta_obj["dir_name"] == old_dir.name:
                                    meta_obj["dir_name"] = new_dir.name
                                write_json_atomic(meta_p, meta_obj)
                            else:
                                meta_p.write_text(updated_meta, encoding="utf-8")
                        except ValueError:
                            meta_p.write_text(updated_meta, encoding="utf-8")
            except OSError:
                pass

        return self._send_json(
            {
                "ok": True,
                "model": model,
                "old_ckpt_name": old_name,
                "new_ckpt_name": new_name,
            }
        )

    def _handle_delete_run(self, run_id: str) -> None:
        rid = safe_id(run_id, "run_id")
        run = self.server.store.get_run(rid)
        if run is None:
            return self._send_error_json("Run not found", 404)
        if run.get("phase") in ("running", "paused", "queued"):
            return self._send_error_json(
                f"运行 {rid} 当前处于 {run.get('phase')} 状态，请先停止或取消后再删除。", 400
            )
        self.server.store.delete_run(rid)
        run_dir = safe_child(RUNS_DIR, rid)
        runs_root = RUNS_DIR.resolve()
        if run_dir.exists() and not run_dir.is_symlink() and runs_root in run_dir.resolve().parents:
            shutil.rmtree(run_dir, ignore_errors=False)
        return self._send_json({"ok": True, "deleted": rid})

    def _handle_onboard_activate(self, body: dict[str, Any]) -> None:
        robot_id = safe_id(str(body.get("robot_id") or "").strip(), "robot_id")
        res = _run_onboard_cli(["activate", robot_id, "--json"], timeout=40.0)
        _invalidate_robot_caches()
        robot_info = get_active_robot(refresh=True)
        fetch_experiments(refresh=True)
        try:
            sync_code_workspace()
        except Exception:
            pass
        return self._send_json({"ok": True, **res, "robot": robot_info})

    def _handle_list_courses(self, refresh: bool = False) -> None:
        now = time.time()
        sig = _course_files_mtime_sig()
        res: dict[str, Any] | None = None
        if not refresh:
            with _COURSE_CACHE_LOCK:
                if (
                    _COURSE_CACHE["data"] is not None
                    and _COURSE_CACHE.get("sig") == sig
                    and (now - _COURSE_CACHE["ts"]) < _COURSE_CACHE_TTL
                ):
                    res = _COURSE_CACHE["data"]
        if res is None:
            res = _run_course_cli(["list", "--json"], timeout=30.0)
            with _COURSE_CACHE_LOCK:
                _COURSE_CACHE["data"] = res
                _COURSE_CACHE["ts"] = time.time()
                _COURSE_CACHE["sig"] = sig
        robot = res.get("robot") or active_robot_name()
        runs = self.server.store.list_runs(robot=robot, limit=500)
        stats: dict[str, dict[str, Any]] = {}
        for r in runs:
            eid = str(r.get("exp_id") or "")
            if not eid:
                continue
            st = stats.setdefault(
                eid,
                {"run_count": 0, "best_score": None, "last_run_at": None, "last_run_id": None},
            )
            st["run_count"] += 1
            sc = r.get("eval_score")
            if isinstance(sc, (int, float)) and not isinstance(sc, bool):
                if st["best_score"] is None or float(sc) > float(st["best_score"]):
                    st["best_score"] = float(sc)
            ca = r.get("created_at")
            if isinstance(ca, (int, float)) and (st["last_run_at"] is None or float(ca) > float(st["last_run_at"])):
                st["last_run_at"] = float(ca)
                st["last_run_id"] = r.get("id")
        enriched: list[dict[str, Any]] = []
        for c in res.get("courses") or []:
            if not isinstance(c, dict):
                continue
            st = stats.get(str(c.get("id") or ""), {})
            enriched.append(
                {
                    **c,
                    "run_count": int(st.get("run_count") or 0),
                    "best_score": st.get("best_score"),
                    "last_run_at": st.get("last_run_at"),
                    "last_run_id": st.get("last_run_id"),
                }
            )
        return self._send_json({"ok": True, "robot": robot, "courses": enriched})

    def _handle_create_course(self, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            raise ValueError("Invalid JSON object")
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_spec = UPLOADS_DIR / f"course_{os.getpid()}_{secrets.token_hex(4)}.json"
        write_json_atomic(tmp_spec, body)
        try:
            res = _run_course_cli(
                ["create", "--spec-json", str(tmp_spec), "--json"],
                timeout=45.0,
            )
        finally:
            try:
                tmp_spec.unlink(missing_ok=True)
            except OSError:
                pass
        _invalidate_robot_caches()
        try:
            fetch_experiments(refresh=True)
        except Exception:
            pass
        try:
            sync_code_workspace()
        except Exception:
            pass
        return self._send_json(res)

    def _handle_code_open(self, body: dict[str, Any]) -> None:
        global _CODE_OPEN_SEQ
        raw_path = str(body.get("path") or body.get("file") or "").strip()
        if not raw_path:
            raise ValueError("Missing path")
        target, rel = _resolve_research_file(raw_path, allow_new=False)
        line = max(1, int(body.get("line", 1)))
        col = max(1, int(body.get("col", 1)))
        wait_fresh = bool(body.get("wait_fresh", False))
        cs_port = _v3_code_server_port()
        url = f"/code/?workspace={CODE_WORKSPACE_FILE.as_posix()}"

        if not _port_listening(cs_port):
            return self._send_json(
                {
                    "ok": False,
                    "opened": "unavailable",
                    "reason": "code_server_offline",
                    "path": rel,
                    "line": line,
                    "url": url,
                }
            )

        goto_str = f"{target.as_posix()}:{line}:{col}"
        with _CODE_OPEN_LOCK:
            _CODE_OPEN_SEQ += 1
            my_seq = _CODE_OPEN_SEQ

        existing = _v3_code_server_ipc_sockets()
        if not wait_fresh and existing:
            used = _dispatch_code_goto(goto_str, existing)
            if used:
                return self._send_json(
                    {
                        "ok": True,
                        "opened": "ipc",
                        "dispatched": len(used),
                        "path": rel,
                        "line": line,
                        "col": col,
                        "url": url,
                    }
                )

        known = {str(p) for p in existing}

        def _wait_and_open() -> None:
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                time.sleep(0.35)
                if _CODE_OPEN_SEQ != my_seq:
                    return
                current = _v3_code_server_ipc_sockets()
                fresh = [p for p in current if str(p) not in known]
                if fresh:
                    time.sleep(0.8)
                    if _CODE_OPEN_SEQ != my_seq:
                        return
                    if _dispatch_code_goto(goto_str, fresh):
                        return
            if _CODE_OPEN_SEQ == my_seq:
                current = _v3_code_server_ipc_sockets()
                if current:
                    _dispatch_code_goto(goto_str, current)

        threading.Thread(target=_wait_and_open, daemon=True).start()
        return self._send_json(
            {
                "ok": True,
                "opened": "queued_ipc",
                "path": rel,
                "line": line,
                "col": col,
                "url": url,
            }
        )

    def _handle_delete_course(self, body: dict[str, Any]) -> None:
        course_id = str(body.get("course_id") or body.get("id") or "").strip()
        if not course_id:
            raise ValueError("缺少 course_id")
        res = _run_course_cli(["delete", course_id, "--json"], timeout=30.0)
        _invalidate_robot_caches()
        try:
            fetch_experiments(refresh=True)
        except Exception:
            pass
        try:
            sync_code_workspace()
        except Exception:
            pass
        return self._send_json(res)

    def _handle_save_robot_visual_config(self, body: dict[str, Any]) -> None:
        if not isinstance(body, dict):
            raise ValueError("Invalid JSON object")
        section = str(body.get("section") or "").strip().lower()
        if section not in ("spec", "sensors", "observations", "control", "dr"):
            raise ValueError(f"不支持的配置分区：{section!r}")
        data = body.get("data")
        if not isinstance(data, dict):
            raise ValueError("缺少 data 配置对象")
        robot_arg = str(body.get("robot") or "").strip()

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_spec = UPLOADS_DIR / f"visual_cfg_{section}_{os.getpid()}_{secrets.token_hex(4)}.json"
        write_json_atomic(tmp_spec, data)
        try:
            cli_args = ["write", "--section", section, "--spec-json", str(tmp_spec), "--json"]
            if robot_arg:
                cli_args.extend(["--robot", safe_id(robot_arg, "robot")])
            res = _run_robot_config_cli(cli_args, timeout=45.0)
        finally:
            try:
                tmp_spec.unlink(missing_ok=True)
            except OSError:
                pass
        _invalidate_robot_caches()
        try:
            fetch_experiments(refresh=True)
        except Exception:
            pass
        try:
            sync_code_workspace()
        except Exception:
            pass
        git = fetch_git_status(refresh=True)
        return self._send_json({**res, "git": git})


def serve(host: str = "0.0.0.0", port: int = 8192) -> None:
    try:
        sync_code_workspace()
    except Exception:
        pass
    httpd = StudioServer((host, int(port)))
    print(f"[studio-api] serving RL-Lab v3 Studio on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
