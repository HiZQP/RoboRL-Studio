"""RL-Lab v3 Studio Control Plane (strictly Python standard library only).

NEVER import torch, isaaclab, or research modules inside the studio control plane.
All communication with /workspace/v3/research happens via subprocess + run-dir JSON/YAML/MP4 files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
from typing import Any

__version__ = "3.0.0"

V3_ROOT = Path(os.environ.get("RL_V3_ROOT", "/workspace/v3"))
STUDIO_DIR = Path(__file__).resolve().parent
WEB_DIR = STUDIO_DIR / "web"
RESEARCH_DIR = Path(os.environ.get("RL_RESEARCH_DIR", str(V3_ROOT / "research")))
DATA_DIR = Path(os.environ.get("RL_DATA_DIR", str(V3_ROOT / "data")))
RUNS_DIR = DATA_DIR / "runs"
EXPORTS_DIR = DATA_DIR / "exports"
LOGS_DIR = DATA_DIR / "logs"
PIDS_DIR = DATA_DIR / "pids"
DB_PATH = Path(os.environ.get("RL_STUDIO_DB", str(DATA_DIR / "studio.db")))

_DEFAULT_PY = "/isaac_env/bin/python"
PYTHON_BIN = os.environ.get(
    "RL_PYTHON_BIN",
    _DEFAULT_PY if Path(_DEFAULT_PY).is_file() else sys.executable,
)
CLI_SCRIPT = RESEARCH_DIR / "cli.py"
_CODE_SERVER_DEFAULT = "/workspace/data/tools/code-server/bin/code-server"
_CODE_SERVER_RESOLVED = os.environ.get("RL_CODE_SERVER_BIN") or (
    _CODE_SERVER_DEFAULT
    if Path(_CODE_SERVER_DEFAULT).is_file()
    else (shutil.which("code-server") or _CODE_SERVER_DEFAULT)
)
CODE_SERVER_BIN = Path(_CODE_SERVER_RESOLVED)
CODE_SERVER_DATA_DIR = DATA_DIR / "code-server-data"
CODE_SERVER_EXT_DIR = Path("/home/isaac/.local/share/code-server/extensions")
CODE_WORKSPACE_FILE = CODE_SERVER_DATA_DIR / "research.code-workspace"
CODE_WORKSPACE_PREFS_FILE = CODE_SERVER_DATA_DIR / "workspace_prefs.json"

VNC_URL = "/vnc/vnc.html?autoconnect=1&resize=scale&path=vnc/websockify"
TENSORBOARD_URL = "/tensorboard/"
CODE_SERVER_URL = f"/code/?workspace={CODE_WORKSPACE_FILE.as_posix()}"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def ensure_dirs() -> None:
    for d in (DATA_DIR, RUNS_DIR, EXPORTS_DIR, LOGS_DIR, PIDS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def safe_id(value: str, label: str = "id") -> str:
    if not isinstance(value, str) or not value or ".." in value or "/" in value or "\\" in value:
        raise ValueError(f"Invalid {label}: {value!r}")
    if not _SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def safe_child(base: Path, *parts: str) -> Path:
    base_resolved = base.resolve()
    target = base_resolved
    for part in parts:
        if not part or part in (".", "..") or "/" in part or "\\" in part:
            raise ValueError(f"Unsafe path segment: {part!r}")
        target = target / part
    resolved = target.resolve()
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise ValueError(f"Path traversal blocked: {parts!r}")
    return resolved


def read_json(path: Path, default: Any = None) -> Any:
    try:
        if not path.is_file():
            return default
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return default
        return json.loads(raw)
    except (OSError, ValueError):
        return default


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    tmp.write_text(data + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_text_tail(path: Path, max_bytes: int = 16384) -> str:
    try:
        if not path.is_file():
            return ""
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            raw = f.read()
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""


def proc_start_time(pid: int) -> str | None:
    if os.name != "posix" or not pid or pid <= 0:
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
        after_comm = stat_text.rsplit(")", 1)[1].split()
        # Field 22 (1-indexed) is starttime -> index 19 after comm (field 2)
        return after_comm[19]
    except (OSError, IndexError, ValueError):
        return None


def pid_alive(pid: int | None, expected_start: str | None = None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "posix":
        st = proc_start_time(pid)
        if st is None:
            return False
        if expected_start is not None and st != expected_start:
            return False
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def extract_json_payload(text: str) -> Any:
    """Parse JSON from CLI stdout even if stray warning lines precede/follow it."""
    stripped = (text or "").strip()
    if not stripped:
        raise ValueError("Empty stdout")
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    # Try parsing from every '{' or '[' position, preferring the last valid full object/array
    candidates: list[Any] = []
    idx = 0
    length = len(stripped)
    while idx < length:
        ch = stripped[idx]
        if ch in "{[":
            try:
                obj, end_idx = decoder.raw_decode(stripped, idx)
                candidates.append(obj)
                idx = end_idx
                continue
            except ValueError:
                pass
        idx += 1
    if candidates:
        return candidates[-1]
    raise ValueError(f"Could not extract JSON payload from output: {stripped[-400:]!r}")
