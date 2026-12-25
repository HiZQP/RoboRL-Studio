#!/usr/bin/env bash
# One-command "1 Docker = 1 Robot" spawner for RL-Lab v3.
# Usage:
#   ./spawn_robot_docker.sh <robot_name> <panel_port> \
#       [--dir <host_dir>] [--image <image>] [--gpu <all|0>] \
#       [--mem 24g] [--cpus 40] [--ssh-host <user@ip>] \
#       [--install-systemd] [--dry-run] [--no-start]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "${SCRIPT_DIR}/studio" ]; then
    TEMPLATE_V3_DIR="${SCRIPT_DIR}"
else
    TEMPLATE_V3_DIR="$(dirname "${SCRIPT_DIR}")"
fi
PARENT_ROOT="$(dirname "${TEMPLATE_V3_DIR}")"
DEFAULT_IMAGE="${RL_DOCKER_IMAGE:-robot-training:lab2.0.2-ppo-native}"
DEFAULT_GPU="all"
DEFAULT_MEM="24g"
DEFAULT_CPUS="40"
STUDIO_PORT=8192
TB_PORT=6009
VNC_PORT=8082
CODE_PORT=8085

usage() {
    cat <<'EOF'
Usage:
  ./spawn_robot_docker.sh <robot_name> <panel_port> [options]

Positional arguments:
  robot_name          Lowercase identifier matching ^[a-z][a-z0-9_-]{1,31}$
  panel_port          Free host TCP port (1024-65535), e.g. 18094

Options:
  --dir <host_dir>    Standalone host workspace directory (default: ~/rl_<robot_name>)
  --image <image>     Docker image (default: $RL_DOCKER_IMAGE or robot-training:lab2.0.2-ppo-native)
  --gpu <all|0|...>   GPU allocation (default: all)
  --mem <limit>       Container memory limit (default: 24g)
  --cpus <count>      Container CPU limit (default: 40)
  --ssh-host <u@ip>   SSH host for git clone & VS Code Remote (default: auto-detected or RL_SSH_HOST)
  --install-systemd   Install & enable systemd --user unit for host gateway auto-start
  --dry-run           Validate inputs & port availability, print plan without writing files
  --no-start          Scaffold directory & Git repo without starting Docker or gateway
  -h, --help          Show this help
EOF
}

if [ $# -lt 1 ]; then
    usage >&2
    exit 1
fi
if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    usage
    exit 0
fi
if [ $# -lt 2 ]; then
    echo "[error] Missing <robot_name> or <panel_port>." >&2
    usage >&2
    exit 1
fi

ROBOT_NAME="$1"
PANEL_PORT="$2"
shift 2

HOST_DIR=""
IMAGE="${DEFAULT_IMAGE}"
GPU_SPEC="${DEFAULT_GPU}"
MEM_LIMIT="${DEFAULT_MEM}"
CPUS_LIMIT="${DEFAULT_CPUS}"
SSH_HOST="${RL_SSH_HOST:-}"
INSTALL_SYSTEMD=0
DRY_RUN=0
NO_START=0

while [ $# -gt 0 ]; do
    case "$1" in
        --dir)
            [ $# -ge 2 ] || { echo "[error] --dir requires a value" >&2; exit 1; }
            HOST_DIR="$2"; shift 2 ;;
        --image)
            [ $# -ge 2 ] || { echo "[error] --image requires a value" >&2; exit 1; }
            IMAGE="$2"; shift 2 ;;
        --gpu)
            [ $# -ge 2 ] || { echo "[error] --gpu requires a value" >&2; exit 1; }
            GPU_SPEC="$2"; shift 2 ;;
        --mem)
            [ $# -ge 2 ] || { echo "[error] --mem requires a value" >&2; exit 1; }
            MEM_LIMIT="$2"; shift 2 ;;
        --cpus)
            [ $# -ge 2 ] || { echo "[error] --cpus requires a value" >&2; exit 1; }
            CPUS_LIMIT="$2"; shift 2 ;;
        --ssh-host)
            [ $# -ge 2 ] || { echo "[error] --ssh-host requires a value" >&2; exit 1; }
            SSH_HOST="$2"; shift 2 ;;
        --install-systemd)
            INSTALL_SYSTEMD=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        --no-start)
            NO_START=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "[error] Unknown argument: $1" >&2
            usage >&2
            exit 1 ;;
    esac
done

# 1. Validate robot_name
if [[ ! "${ROBOT_NAME}" =~ ^[a-z][a-z0-9_-]{1,31}$ ]]; then
    echo "[error] Invalid robot_name '${ROBOT_NAME}': must match ^[a-z][a-z0-9_-]{1,31}$" >&2
    exit 1
fi

# 2. Validate panel_port
if [[ ! "${PANEL_PORT}" =~ ^[0-9]+$ ]] || [ "${PANEL_PORT}" -lt 1024 ] || [ "${PANEL_PORT}" -gt 65535 ]; then
    echo "[error] Invalid panel_port '${PANEL_PORT}': must be an integer between 1024 and 65535" >&2
    exit 1
fi

CONTAINER_NAME="rl-${ROBOT_NAME}"
if [ -z "${HOST_DIR}" ]; then
    HOST_DIR="${HOME}/rl_${ROBOT_NAME}"
fi
HOST_DIR="$(python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${HOST_DIR}")"
HOST_RESEARCH_DIR="${HOST_DIR}/research"
SYSTEMD_UNIT="rl-gateway-${ROBOT_NAME}.service"

if [ -z "${SSH_HOST}" ]; then
    _DETECTED_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
    SSH_HOST="$(whoami)@${_DETECTED_IP:-localhost}"
fi
DISPLAY_HOST="${SSH_HOST#*@}"

# 3. Verify host port availability (socket bind + ss/netstat)
python3 - "${PANEL_PORT}" <<'PY'
import socket, subprocess, sys

port = int(sys.argv[1])

def port_busy_bind(host: str, p: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, p))
        return False
    except OSError:
        return True
    finally:
        s.close()

if port_busy_bind("0.0.0.0", port) or port_busy_bind("127.0.0.1", port):
    print(f"[error] Host port {port} is already in use by another process or gateway.", file=sys.stderr)
    sys.exit(1)

for cmd in (["ss", "-tln"], ["netstat", "-tln"]):
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if f":{port} " in line or line.rstrip().endswith(f":{port}"):
                print(f"[error] Host port {port} is already listening ({cmd[0]}).", file=sys.stderr)
                sys.exit(1)
        break
    except (OSError, subprocess.SubprocessError):
        continue
PY

# 4. Check Docker container name collision & target directory
CONTAINER_EXISTS=0
if command -v docker >/dev/null 2>&1; then
    if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -Fxq "${CONTAINER_NAME}"; then
        CONTAINER_EXISTS=1
    fi
fi

if [ "${CONTAINER_EXISTS}" -eq 1 ]; then
    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "[warn] Docker container '${CONTAINER_NAME}' already exists."
    else
        echo "[error] Docker container '${CONTAINER_NAME}' already exists. Remove it first or choose a different robot_name." >&2
        exit 1
    fi
fi

if [ -d "${HOST_DIR}" ] && [ -n "$(ls -A "${HOST_DIR}" 2>/dev/null || true)" ]; then
    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "[warn] Target directory '${HOST_DIR}' already exists and is non-empty."
    else
        echo "[error] Target directory '${HOST_DIR}' already exists and is non-empty." >&2
        exit 1
    fi
fi

CODE_SERVER_HOST_DIR="${RL_CODE_SERVER_HOST_DIR:-${PARENT_ROOT}/data/tools/code-server}"
HAS_CODE_SERVER=0
if [ -x "${CODE_SERVER_HOST_DIR}/bin/code-server" ]; then
    HAS_CODE_SERVER=1
fi

XORG_SRC_CONF="${RL_XORG_CONF:-${PARENT_ROOT}/deploy/xorg/xorg.conf}"

# 5. Dry-run summary
if [ "${DRY_RUN}" -eq 1 ]; then
    cat <<EOF
=== RL-Lab v3 Spawn Plan (DRY-RUN) ===
  robot_name     : ${ROBOT_NAME}
  container_name : ${CONTAINER_NAME}
  panel_port     : ${PANEL_PORT} (verified free)
  host_dir       : ${HOST_DIR}
  ssh_host       : ${SSH_HOST}
  host_research  : ${HOST_RESEARCH_DIR}
  image          : ${IMAGE}
  gpu            : ${GPU_SPEC}
  mem_limit      : ${MEM_LIMIT}
  cpus           : ${CPUS_LIMIT}
  systemd unit   : ${SYSTEMD_UNIT} (install now: $([ "${INSTALL_SYSTEMD}" -eq 1 ] && echo "yes" || echo "no, via ./install_systemd.sh"))
  code-server    : $([ "${HAS_CODE_SERVER}" -eq 1 ] && echo "mount ${CODE_SERVER_HOST_DIR}:/opt/code-server:ro" || echo "not present on host (optional)")
  internal ports : studio=${STUDIO_PORT}, tensorboard=${TB_PORT}, vnc=${VNC_PORT}, code=${CODE_PORT}
  initial state  : active_robot.py -> ACTIVE_ROBOT = None (auto-opens 4-Step Onboarding Wizard)
  planned files  :
    - ${HOST_DIR}/compose.yaml
    - ${HOST_DIR}/gateway.py
    - ${HOST_DIR}/${SYSTEMD_UNIT}, install_systemd.sh
    - ${HOST_DIR}/start.sh, stop.sh, status.sh, README.md
    - ${HOST_DIR}/scripts/container_entrypoint.sh
    - ${HOST_DIR}/deploy/xorg/xorg.conf
    - ${HOST_DIR}/studio/   (copied from ${TEMPLATE_V3_DIR}/studio)
    - ${HOST_DIR}/research/ (clean Git repo on branch 'main', ACTIVE_ROBOT=None)
    - ${HOST_DIR}/data/{runs,exports,logs,pids,uploads,cache}
EOF
    exit 0
fi

echo "[spawn] Scaffolding standalone RL-Lab v3 workspace for '${ROBOT_NAME}' at ${HOST_DIR} (port ${PANEL_PORT})..."

mkdir -p \
    "${HOST_DIR}/data/runs" \
    "${HOST_DIR}/data/exports" \
    "${HOST_DIR}/data/logs" \
    "${HOST_DIR}/data/pids" \
    "${HOST_DIR}/data/uploads" \
    "${HOST_DIR}/data/cache/.cache/kit/data" \
    "${HOST_DIR}/data/cache/.cache/kit/cache" \
    "${HOST_DIR}/data/cache/.cache/kit/logs" \
    "${HOST_DIR}/data/cache/.cache/kit/rendering-data/runtime" \
    "${HOST_DIR}/data/cache/.cache/nv_shader_cache" \
    "${HOST_DIR}/deploy/xorg" \
    "${HOST_DIR}/scripts"

# 6. Copy Xorg config
if [ -f "${XORG_SRC_CONF}" ]; then
    cp "${XORG_SRC_CONF}" "${HOST_DIR}/deploy/xorg/xorg.conf"
else
    cat <<'EOF' > "${HOST_DIR}/deploy/xorg/xorg.conf"
Section "ServerLayout"
    Identifier "RobotTraining"
    Screen 0 "Screen0"
EndSection
Section "Device"
    Identifier "GPU0"
    Driver "nvidia"
    Option "AllowEmptyInitialConfiguration" "True"
    Option "ConstrainCursor" "False"
EndSection
Section "Screen"
    Identifier "Screen0"
    Device "GPU0"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
        Modes "1280x720"
        Virtual 1280 720
    EndSubSection
EndSection
EOF
fi

# 7. Copy studio/, gateway.py, and clean research/
python3 - "${TEMPLATE_V3_DIR}" "${HOST_DIR}" <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys

src_v3 = Path(sys.argv[1]).resolve()
dst_root = Path(sys.argv[2]).resolve()

IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
IGNORE_EXTS = {".pyc", ".pyo", ".pt", ".onnx", ".ts", ".mp4", ".zip"}
IGNORE_NAMES = {".DS_Store", ".asset_hash"}

def copy_filtered(src_dir: Path, dst_dir: Path, *, skip_rel_prefixes: set[str] | None = None) -> None:
    skip_rel_prefixes = skip_rel_prefixes or set()
    for root, dirs, files in os.walk(src_dir):
        rpath = Path(root)
        rel_root = rpath.relative_to(src_dir).as_posix()
        rel_prefix = "" if rel_root == "." else rel_root

        kept = []
        for d in sorted(dirs):
            if d in IGNORE_DIRS:
                continue
            rel_d = f"{rel_prefix}/{d}" if rel_prefix else d
            if rel_d in skip_rel_prefixes:
                continue
            kept.append(d)
        dirs[:] = kept

        target_dir = dst_dir / rel_prefix if rel_prefix else dst_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        for fn in sorted(files):
            if fn in IGNORE_NAMES or Path(fn).suffix.lower() in IGNORE_EXTS:
                continue
            rel_f = f"{rel_prefix}/{fn}" if rel_prefix else fn
            if rel_f in skip_rel_prefixes:
                continue
            src_file = rpath / fn
            if src_file.is_symlink():
                continue
            shutil.copy2(src_file, target_dir / fn)

# Copy studio/
copy_filtered(src_v3 / "studio", dst_root / "studio")

# Detect untracked instance-specific robots/experiments in source research/ so they aren't copied into fresh boxes
src_research = src_v3 / "research"
skip_research: set[str] = set()
git_bin = shutil.which("git")
if git_bin and (src_research / ".git").exists():
    try:
        tracked_out = subprocess.check_output(
            [git_bin, "ls-files"],
            cwd=str(src_research),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        tracked_robot_dirs = {
            p.split("/")[1] for p in tracked_out.splitlines()
            if p.startswith("robots/") and len(p.split("/")) >= 3
        }
        tracked_exp_entries = {
            p.split("/")[1] for p in tracked_out.splitlines()
            if p.startswith("experiments/") and len(p.split("/")) >= 2
        }
        untracked = subprocess.check_output(
            [git_bin, "ls-files", "--others", "--exclude-standard"],
            cwd=str(src_research),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in untracked.splitlines():
            rel = line.strip()
            if not rel:
                continue
            parts = rel.split("/")
            # Exclude purely untracked user-imported robots & course packages/scripts (keep tracked template robots!)
            if len(parts) >= 2 and parts[0] == "robots" and parts[1] not in tracked_robot_dirs:
                skip_research.add(f"robots/{parts[1]}")
            elif len(parts) >= 2 and parts[0] == "experiments" and parts[1] not in tracked_exp_entries:
                skip_research.add(f"experiments/{parts[1]}")
            elif parts[0] == "workspace":
                skip_research.add("workspace")
    except Exception:
        pass
skip_research.add("workspace")

copy_filtered(src_research, dst_root / "research", skip_rel_prefixes=skip_research)

# Initialize a fresh, clean user workspace/ inside the spawned container
dst_ws = dst_root / "research" / "workspace"
(dst_ws / "configs").mkdir(parents=True, exist_ok=True)
(dst_ws / "resources").mkdir(parents=True, exist_ok=True)
(dst_ws / "__init__.py").write_text(
    '"""用户自由工作区（跨课程复用的自研代码、配置与资源，平台永不自动覆盖）。\n'
    '\n'
    '在任意机器人入口（spec/sensors/observations/control/dr）或课程包内可直接：\n'
    '    from workspace.my_module import MyClass\n'
    '"""\n',
    encoding="utf-8",
)
(dst_ws / "configs" / ".gitkeep").write_text("", encoding="utf-8")
(dst_ws / "resources" / ".gitkeep").write_text("", encoding="utf-8")
(dst_ws / "README.md").write_text(
    "# 我的工作区 (workspace)\n\n"
    "这里是用户专属的自由存放区，平台升级或重置底座时不会自动覆盖或删除本目录内容。\n\n"
    "- **自研 Python 代码**：直接放在 `workspace/` 或自建子目录，通过 `from workspace.xxx import ...` 调用。\n"
    "- **`configs/`**：存放自己的参数表、硬件标定 JSON / YAML、实车配置等。\n"
    "- **`resources/`**：存放参考轨迹、数据表、额外网格或实验素材。\n",
    encoding="utf-8",
)

# Copy parameterized gateway.py (supports both scripts/gateway.py repo layout and flat instance layout)
gateway_src = src_v3 / "scripts" / "gateway.py"
if not gateway_src.is_file():
    gateway_src = src_v3 / "gateway.py"
shutil.copy2(gateway_src, dst_root / "gateway.py")
os.chmod(dst_root / "gateway.py", 0o755)
PY

# 8. Reset active_robot.py to ACTIVE_ROBOT = None so Onboarding Wizard opens on first visit
cat <<'EOF' > "${HOST_DIR}/research/active_robot.py"
"""Single-robot platform binding (1 Docker = 1 Robot) for RL-Lab v3.

Initialized with `ACTIVE_ROBOT = None` so opening the Web Cockpit launches the
4-Step Robot Import & Onboarding Wizard immediately. Updated atomically by
`onboarding.activate_robot()`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from core.robot_spec import RobotSpec

ACTIVE_ROBOT: str | None = None
ACTIVE_ROBOT_TITLE: str = ""
ACTIVE_ROBOT_DESCRIPTION: str = ""


def load_robot_spec_module(robot_id: str) -> Any:
    """Import (or reload) robots.<robot_id>.spec dynamically."""
    mod_name = f"robots.{robot_id}.spec"
    mod = importlib.import_module(mod_name)
    return importlib.reload(mod)


def load_robot_spec(robot_id: str) -> RobotSpec:
    """Construct a fresh RobotSpec for any robot under robots/<robot_id>/spec.py."""
    mod = load_robot_spec_module(robot_id)
    for fn_name in ("build_robot_spec", f"make_{robot_id}_spec", "make_wheel_biped_spec", "build_spec"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn()
    for attr_name in ("ROBOT_SPEC", "WHEEL_BIPED_SPEC", "SPEC"):
        obj = getattr(mod, attr_name, None)
        if isinstance(obj, RobotSpec):
            return obj
    raise AttributeError(f"robots.{robot_id}.spec does not expose build_robot_spec() or ROBOT_SPEC")


def get_active_robot_spec() -> RobotSpec:
    """Return a fresh RobotSpec instance for the single active robot of this platform."""
    if not ACTIVE_ROBOT:
        raise RuntimeError("No active robot configured yet. Open the Onboarding Wizard to import or activate a robot.")
    return load_robot_spec(ACTIVE_ROBOT)


def get_active_robot_info() -> dict[str, Any]:
    """Return structured metadata describing the single active robot."""
    spec = get_active_robot_spec()
    research_dir = Path(__file__).resolve().parent
    spec_path = research_dir / "robots" / spec.name / "spec.py"
    return {
        "name": spec.name,
        "title": ACTIVE_ROBOT_TITLE or spec.name,
        "description": ACTIVE_ROBOT_DESCRIPTION,
        "dof": int(spec.num_joints),
        "joint_names": list(spec.all_joint_names()),
        "joint_groups": [g.to_dict() for g in spec.joint_groups],
        "contact_groups": [c.to_dict() for c in spec.contact_groups],
        "usd_path": spec.usd_path,
        "mjcf_path": spec.mjcf_path,
        "spec_path": str(spec_path),
        "sim_dt": float(spec.sim_dt),
        "decimation": int(spec.decimation),
        "control_hz": round(1.0 / max(float(spec.step_dt), 1e-6), 2),
        "spawn_pos": [float(v) for v in spec.spawn_pos],
    }


__all__ = [
    "ACTIVE_ROBOT",
    "ACTIVE_ROBOT_TITLE",
    "ACTIVE_ROBOT_DESCRIPTION",
    "load_robot_spec_module",
    "load_robot_spec",
    "get_active_robot_spec",
    "get_active_robot_info",
]
EOF

# 9. Initialize brand-new Git repository in <host_dir>/research
(
    cd "${HOST_DIR}/research"
    GIT_BIN="$(command -v git)"
    "${GIT_BIN}" init -b main >/dev/null
    "${GIT_BIN}" config receive.denyCurrentBranch updateInstead
    "${GIT_BIN}" config core.sharedRepository group
    "${GIT_BIN}" config user.name "RoboRL-Studio"
    "${GIT_BIN}" config user.email "roborl-studio@local"
    "${GIT_BIN}" add -A
    "${GIT_BIN}" commit -m "chore: initialize standalone RoboRL-Studio workspace for ${ROBOT_NAME}" >/dev/null
    find .git -type d -exec chmod g+rws {} + 2>/dev/null || true
)

# 10. Generate container entrypoint (Git setup + Xorg :99 + x11vnc + noVNC + studio service as UID 1000)
cat <<'EOF' > "${HOST_DIR}/scripts/container_entrypoint.sh"
#!/usr/bin/env bash
set -euo pipefail

V3_DIR="${RL_V3_ROOT:-/workspace/v3}"
STUDIO_PORT="${RL_STUDIO_PORT:-8192}"
TB_PORT="${RL_TB_PORT:-6009}"
CODE_PORT="${RL_CODE_PORT:-8085}"
VNC_PORT="${RL_VNC_PORT:-8082}"
LOG_DIR="${V3_DIR}/data/logs"

mkdir -p \
    /home/isaac/.cache/kit/data \
    /home/isaac/.cache/kit/cache \
    /home/isaac/.cache/kit/logs \
    /home/isaac/.cache/kit/rendering-data/runtime \
    /home/isaac/.cache/nv_shader_cache \
    "${LOG_DIR}" \
    "${V3_DIR}/data/pids" \
    "${V3_DIR}/data/runs" \
    "${V3_DIR}/data/exports" \
    "${V3_DIR}/data/uploads" \
    "${V3_DIR}/data/code-server-data/User"

configure_git_and_vscode() {
    local git_bin
    git_bin="$(command -v git 2>/dev/null || true)"
    if [ -z "${git_bin}" ]; then
        echo "[entrypoint] WARNING: git not installed in container; VS Code Source Control requires git." >&2
        return 0
    fi
    if [ "$(id -u)" -eq 0 ]; then
        "${git_bin}" config --system --replace-all safe.directory "${V3_DIR}/research" 2>/dev/null || true
        "${git_bin}" config --system --add safe.directory "*" 2>/dev/null || true
        "${git_bin}" config --system user.name >/dev/null 2>&1 || "${git_bin}" config --system user.name "RL-Lab v3" 2>/dev/null || true
        "${git_bin}" config --system user.email >/dev/null 2>&1 || "${git_bin}" config --system user.email "rl-lab-v3@local" 2>/dev/null || true
        "${git_bin}" config --system init.defaultBranch main 2>/dev/null || true
    else
        "${git_bin}" config --global --get-all safe.directory 2>/dev/null | grep -Fxq "${V3_DIR}/research" || "${git_bin}" config --global --add safe.directory "${V3_DIR}/research" 2>/dev/null || true
        "${git_bin}" config --global --get-all safe.directory 2>/dev/null | grep -Fxq "*" || "${git_bin}" config --global --add safe.directory "*" 2>/dev/null || true
        "${git_bin}" config --global user.name >/dev/null 2>&1 || "${git_bin}" config --global user.name "RL-Lab v3" 2>/dev/null || true
        "${git_bin}" config --global user.email >/dev/null 2>&1 || "${git_bin}" config --global user.email "rl-lab-v3@local" 2>/dev/null || true
    fi
    /usr/bin/python3 - "${V3_DIR}/data/code-server-data/User/settings.json" "${git_bin}" <<'PY' 2>/dev/null || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
git_bin = sys.argv[2]
p.parent.mkdir(parents=True, exist_ok=True)
try:
    cfg = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
except Exception:
    cfg = {}
if not isinstance(cfg, dict):
    cfg = {}
cfg.pop("git.ignoreMissingGitWarning", None)
cfg.setdefault("git.enabled", True)
cfg.setdefault("git.path", git_bin)
cfg.setdefault("git.autorefresh", True)
cfg.setdefault("git.openRepositoryInParentFolders", "always")
p.write_text(json.dumps(cfg, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
PY
}

if [ "$(id -u)" -eq 0 ]; then
    if ! command -v git >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
        echo "[entrypoint] git missing in base image; installing minimal git package..."
        timeout 120 bash -lc 'DEBIAN_FRONTEND=noninteractive apt-get update -qq && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*' \
            >>"${LOG_DIR}/git-install.log" 2>&1 || \
            echo "[entrypoint] WARNING: auto-install git failed (offline or apt error); see ${LOG_DIR}/git-install.log" >&2
    fi
    configure_git_and_vscode
    chown -R 1000:1000 /home/isaac "${V3_DIR}/data" 2>/dev/null || true

    # Start virtual Xorg :99 + x11vnc + noVNC (best-effort; never blocks Studio API startup)
    if command -v Xorg >/dev/null 2>&1 && [ -f "${V3_DIR}/deploy/xorg/xorg.conf" ]; then
        if ! DISPLAY=:99 xdpyinfo >/dev/null 2>&1; then
            rm -f -- /tmp/.X99-lock /tmp/.X11-unix/X99 2>/dev/null || true
            MODULE_PATH="/usr/lib/xorg/modules"
            [ -d /nvidia-xorg ] && MODULE_PATH="/nvidia-xorg,${MODULE_PATH}"
            Xorg :99 -config "${V3_DIR}/deploy/xorg/xorg.conf" \
                -modulepath "${MODULE_PATH}" \
                -noreset -nolisten tcp -ac -novtswitch -sharevts \
                -logfile "${LOG_DIR}/Xorg.log" >"${LOG_DIR}/xorg-console.log" 2>&1 &
            for _ in $(seq 1 15); do
                DISPLAY=:99 xdpyinfo >/dev/null 2>&1 && break
                sleep 1
            done
        fi
        if DISPLAY=:99 xdpyinfo >/dev/null 2>&1; then
            if command -v openbox >/dev/null 2>&1; then
                DISPLAY=:99 openbox --sm-disable >"${LOG_DIR}/openbox.log" 2>&1 &
            fi
            if command -v x11vnc >/dev/null 2>&1; then
                x11vnc -display :99 -forever -shared -nopw -localhost -rfbport 5900 \
                    -noxdamage -noshm -quiet >"${LOG_DIR}/vnc.log" 2>&1 &
            fi
            if [ -d /usr/share/novnc ]; then
                /usr/bin/python3 -m websockify --web=/usr/share/novnc \
                    "0.0.0.0:${VNC_PORT}" 127.0.0.1:5900 >"${LOG_DIR}/novnc.log" 2>&1 &
            fi
        fi
    fi

    export HOME=/home/isaac
    export XDG_CACHE_HOME=/home/isaac/.cache
    export PYTHONPATH="${V3_DIR}"
    exec setpriv --reuid=1000 --regid=1000 --init-groups \
        /isaac_env/bin/python -u -m studio service \
        --host 0.0.0.0 \
        --port "${STUDIO_PORT}" \
        --tb-port "${TB_PORT}" \
        --code-port "${CODE_PORT}"
else
    configure_git_and_vscode
    export PYTHONPATH="${V3_DIR}"
    exec /isaac_env/bin/python -u -m studio service \
        --host 0.0.0.0 \
        --port "${STUDIO_PORT}" \
        --tb-port "${TB_PORT}" \
        --code-port "${CODE_PORT}"
fi
EOF
chmod +x "${HOST_DIR}/scripts/container_entrypoint.sh"

# 11. Generate compose.yaml
GPU_BLOCK=""
if [ "${GPU_SPEC}" = "all" ]; then
    GPU_BLOCK="    gpus: all"
else
    GPU_BLOCK="$(cat <<EOF
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["${GPU_SPEC}"]
              capabilities: [gpu]
EOF
)"
fi

CODE_MOUNT_LINE=""
CODE_ENV_LINE=""
if [ "${HAS_CODE_SERVER}" -eq 1 ]; then
    CODE_MOUNT_LINE="      - ${CODE_SERVER_HOST_DIR}:/opt/code-server:ro"
    CODE_ENV_LINE="      RL_CODE_SERVER_BIN: /opt/code-server/bin/code-server"
fi

cat <<EOF > "${HOST_DIR}/compose.yaml"
name: ${CONTAINER_NAME}
services:
  platform:
    container_name: ${CONTAINER_NAME}
    image: ${IMAGE}
    init: true
    restart: unless-stopped
${GPU_BLOCK}
    working_dir: /workspace/v3
    shm_size: 4gb
    mem_limit: ${MEM_LIMIT}
    cpus: ${CPUS_LIMIT}
    environment:
      PYTHONPATH: /workspace/v3
      RL_V3_ROOT: /workspace/v3
      RL_RESEARCH_DIR: /workspace/v3/research
      RL_DATA_DIR: /workspace/v3/data
      RL_CONTAINER: "${CONTAINER_NAME}"
      RL_SSH_HOST: "${SSH_HOST}"
      RL_HOST_RESEARCH_DIR: "${HOST_RESEARCH_DIR}"
      RL_PANEL_PORT: "${PANEL_PORT}"
      RL_STUDIO_PORT: "${STUDIO_PORT}"
      RL_TB_PORT: "${TB_PORT}"
      RL_CODE_PORT: "${CODE_PORT}"
      RL_VNC_PORT: "${VNC_PORT}"
${CODE_ENV_LINE}
      HOME: /home/isaac
      XDG_CACHE_HOME: /home/isaac/.cache
      DISPLAY: ":99"
      OMP_NUM_THREADS: "1"
      OPENBLAS_NUM_THREADS: "1"
      MKL_NUM_THREADS: "1"
      GIT_PYTHON_REFRESH: "quiet"
      PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"
      OMNI_KIT_ACCEPT_EULA: "YES"
      ACCEPT_EULA: "Y"
    volumes:
      - .:/workspace/v3
      - ./data/cache:/home/isaac
${CODE_MOUNT_LINE}
    entrypoint: ["/bin/bash", "/workspace/v3/scripts/container_entrypoint.sh"]
    ulimits:
      core: {soft: 0, hard: 0}
    logging:
      driver: json-file
      options: {max-size: 20m, max-file: "3"}
EOF

# Strip any blank lines left inside compose.yaml if optional code-server lines were empty
python3 - "${HOST_DIR}/compose.yaml" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() != ""]
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

# 12. Generate start.sh, stop.sh, status.sh, systemd user unit & installer
cat <<EOF > "${HOST_DIR}/${SYSTEMD_UNIT}"
[Unit]
Description=RL-Lab v3 Host Gateway (${ROBOT_NAME} on :${PANEL_PORT})
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${HOST_DIR}
Environment=RL_CONTAINER=${CONTAINER_NAME}
Environment=RL_SSH_HOST=${SSH_HOST}
Environment=RL_HOST_RESEARCH_DIR=${HOST_RESEARCH_DIR}
Environment=RL_PANEL_PORT=${PANEL_PORT}
ExecStart=/usr/bin/python3 -u ${HOST_DIR}/gateway.py --bind 0.0.0.0 --panel-port ${PANEL_PORT} --container ${CONTAINER_NAME} --studio-port ${STUDIO_PORT} --tb-port ${TB_PORT} --vnc-port ${VNC_PORT} --code-port ${CODE_PORT}
Restart=always
RestartSec=3
StandardOutput=append:${HOST_DIR}/data/logs/gateway_${PANEL_PORT}.log
StandardError=append:${HOST_DIR}/data/logs/gateway_${PANEL_PORT}.log

[Install]
WantedBy=default.target
EOF

cat <<EOF > "${HOST_DIR}/install_systemd.sh"
#!/usr/bin/env bash
set -euo pipefail

DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
UNIT_NAME="${SYSTEMD_UNIT}"
UNIT_SRC="\${DIR}/\${UNIT_NAME}"
UNIT_DST_DIR="\${HOME}/.config/systemd/user"
UNIT_DST="\${UNIT_DST_DIR}/\${UNIT_NAME}"
PANEL_PORT="${PANEL_PORT}"
PID_FILE="\${DIR}/data/pids/gateway_\${PANEL_PORT}.pid"

mkdir -p "\${UNIT_DST_DIR}" "\${DIR}/data/logs"

# Stop manual nohup gateway for this port first so systemd takes clean ownership
if [ -f "\${PID_FILE}" ]; then
    OLD_PID="\$(cat "\${PID_FILE}" 2>/dev/null || true)"
    if [ -n "\${OLD_PID}" ] && kill -0 "\${OLD_PID}" 2>/dev/null; then
        echo "[systemd] Stopping manual gateway PID \${OLD_PID} on port \${PANEL_PORT}..."
        kill "\${OLD_PID}" 2>/dev/null || true
        sleep 0.5
        kill -9 "\${OLD_PID}" 2>/dev/null || true
    fi
    rm -f "\${PID_FILE}"
fi
pkill -f "\${DIR}/gateway\.py.*--panel-port \${PANEL_PORT}" 2>/dev/null || true

cp "\${UNIT_SRC}" "\${UNIT_DST}"
echo "[systemd] Installed \${UNIT_DST}"

systemctl --user daemon-reload
systemctl --user enable --now "\${UNIT_NAME}"
systemctl --user status --no-pager "\${UNIT_NAME}" || true

if command -v loginctl >/dev/null 2>&1; then
    LINGER="\$(loginctl show-user "\${USER}" -p Linger --value 2>/dev/null || echo 'no')"
    if [ "\${LINGER}" != "yes" ]; then
        echo ""
        echo "[hint] User lingering is currently '\${LINGER}'."
        echo "       To keep \${UNIT_NAME} auto-started across reboots without SSH login, run:"
        echo "         sudo loginctl enable-linger \${USER}"
    else
        echo "[systemd] User lingering is enabled (gateway survives logout & reboot)."
    fi
fi
EOF
chmod +x "${HOST_DIR}/install_systemd.sh"

cat <<EOF > "${HOST_DIR}/start.sh"
#!/usr/bin/env bash
set -euo pipefail

DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
export RL_CONTAINER="${CONTAINER_NAME}"
export RL_SSH_HOST="${SSH_HOST}"
export RL_HOST_RESEARCH_DIR="${HOST_RESEARCH_DIR}"
export RL_PANEL_PORT="${PANEL_PORT}"
CONTAINER="\${RL_CONTAINER}"
PANEL_PORT="\${RL_PANEL_PORT}"
STUDIO_PORT="${STUDIO_PORT}"
TB_PORT="${TB_PORT}"
VNC_PORT="${VNC_PORT}"
CODE_PORT="${CODE_PORT}"
PID_FILE="\${DIR}/data/pids/gateway_\${PANEL_PORT}.pid"
LOG_FILE="\${DIR}/data/logs/gateway_\${PANEL_PORT}.log"

mkdir -p "\${DIR}/data/pids" "\${DIR}/data/logs"

echo "[\${CONTAINER}] Starting Docker container via docker compose..."
(cd "\${DIR}" && docker compose up -d)

if [ -f "\${PID_FILE}" ] && kill -0 "\$(cat "\${PID_FILE}" 2>/dev/null || true)" 2>/dev/null; then
    echo "[\${CONTAINER}] Host gateway already running (PID \$(cat "\${PID_FILE}"), port \${PANEL_PORT})"
else
    echo "[\${CONTAINER}] Starting host gateway on 0.0.0.0:\${PANEL_PORT}..."
    nohup /usr/bin/python3 -u "\${DIR}/gateway.py" \\
        --bind 0.0.0.0 \\
        --panel-port "\${PANEL_PORT}" \\
        --container "\${CONTAINER}" \\
        --studio-port "\${STUDIO_PORT}" \\
        --tb-port "\${TB_PORT}" \\
        --vnc-port "\${VNC_PORT}" \\
        --code-port "\${CODE_PORT}" \\
        >> "\${LOG_FILE}" 2>&1 < /dev/null &
    echo \$! > "\${PID_FILE}"
fi

for _ in \$(seq 1 15); do
    if curl -fsS --max-time 2 "http://127.0.0.1:\${PANEL_PORT}/api/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

"\${DIR}/status.sh"
EOF

cat <<EOF > "${HOST_DIR}/stop.sh"
#!/usr/bin/env bash
set -euo pipefail

DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
CONTAINER="${CONTAINER_NAME}"
PANEL_PORT="${PANEL_PORT}"
PID_FILE="\${DIR}/data/pids/gateway_\${PANEL_PORT}.pid"

if [ -f "\${PID_FILE}" ]; then
    PID="\$(cat "\${PID_FILE}" 2>/dev/null || true)"
    if [ -n "\${PID}" ] && kill -0 "\${PID}" 2>/dev/null; then
        echo "[\${CONTAINER}] Stopping host gateway (PID \${PID}, port \${PANEL_PORT})..."
        kill "\${PID}" 2>/dev/null || true
        for _ in 1 2 3 4 5; do
            kill -0 "\${PID}" 2>/dev/null || break
            sleep 0.3
        done
        kill -9 "\${PID}" 2>/dev/null || true
    fi
    rm -f "\${PID_FILE}"
fi
pkill -f "\${DIR}/gateway\.py.*--panel-port \${PANEL_PORT}" 2>/dev/null || true

echo "[\${CONTAINER}] Stopping Docker container..."
(cd "\${DIR}" && docker compose stop)
echo "[\${CONTAINER}] Stopped."
EOF

cat <<EOF > "${HOST_DIR}/status.sh"
#!/usr/bin/env bash
set -euo pipefail

DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
CONTAINER="${CONTAINER_NAME}"
PANEL_PORT="${PANEL_PORT}"
PID_FILE="\${DIR}/data/pids/gateway_\${PANEL_PORT}.pid"

echo "=== RL-Lab v3 Instance: \${CONTAINER} (port \${PANEL_PORT}) ==="
if command -v docker >/dev/null 2>&1; then
    STATE="\$(docker inspect -f '{{.State.Status}} (IP={{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}})' "\${CONTAINER}" 2>/dev/null || echo 'not created')"
    echo "  container : \${STATE}"
fi
if [ -f "\${PID_FILE}" ] && kill -0 "\$(cat "\${PID_FILE}" 2>/dev/null || true)" 2>/dev/null; then
    echo "  gateway   : RUNNING (PID \$(cat "\${PID_FILE}")) -> http://0.0.0.0:\${PANEL_PORT}/"
else
    echo "  gateway   : STOPPED"
fi
echo "  health    : \$(curl -sS --max-time 2 "http://127.0.0.1:\${PANEL_PORT}/api/health" 2>&1 || echo 'unreachable')"
EOF

chmod +x "${HOST_DIR}/start.sh" "${HOST_DIR}/stop.sh" "${HOST_DIR}/status.sh"

# 13. Generate README.md
cat <<EOF > "${HOST_DIR}/README.md"
# RL-Lab v3 — \`${ROBOT_NAME}\` Standalone Platform

- **Container**: \`${CONTAINER_NAME}\` (\`${IMAGE}\`)
- **Host Workspace**: \`${HOST_DIR}\` (mounted at \`/workspace/v3\` inside container)
- **Web Cockpit**: \`http://<host>:${PANEL_PORT}/\`
- **TensorBoard**: \`http://<host>:${PANEL_PORT}/tensorboard/\`
- **3D noVNC**: \`http://<host>:${PANEL_PORT}/vnc/\`
- **VS Code IDE**: \`http://<host>:${PANEL_PORT}/code/?workspace=/workspace/v3/data/code-server-data/research.code-workspace\`

## Quick Start

\`\`\`bash
./start.sh           # Start Docker container + host gateway on :${PANEL_PORT}
./status.sh          # Inspect container, gateway, and /api/health
./stop.sh            # Stop host gateway and container cleanly
./install_systemd.sh # Install & enable ${SYSTEMD_UNIT} for gateway auto-start on boot
\`\`\`

### Persistent Auto-Start (systemd --user)

The Docker container already uses \`restart: unless-stopped\`. To also keep the host HTTP/WebSocket gateway (\`:${PANEL_PORT}\`) automatically running and restarted across reboots, run:

\`\`\`bash
./install_systemd.sh
sudo loginctl enable-linger "\$USER"   # one-time host setting if lingering is off
\`\`\`

Unit file: \`${HOST_DIR}/${SYSTEMD_UNIT}\`

### Local Development

\`\`\`bash
git clone ${SSH_HOST}:${HOST_RESEARCH_DIR}
\`\`\`

Opening \`http://${DISPLAY_HOST}:${PANEL_PORT}/\` for the first time automatically launches the **4-Step Robot Onboarding Wizard** (\`ACTIVE_ROBOT = None\`) so you can upload a \`.urdf\` / \`.zip\` / \`.usd\`, configure joint groups & control laws, and run your first 30-second GPU smoke check.

## Remote CLI (Windows / Local)

\`\`\`bash
python rl_v3.py --url http://${DISPLAY_HOST}:${PANEL_PORT} status
python rl_v3.py --url http://${DISPLAY_HOST}:${PANEL_PORT} list
\`\`\`
EOF

echo "[spawn] Workspace created cleanly at ${HOST_DIR}"
echo "[spawn]   Git HEAD : $(cd "${HOST_DIR}/research" && /usr/bin/git rev-parse --short HEAD) (branch main, ACTIVE_ROBOT=None)"
echo "[spawn]   Web URL  : http://${DISPLAY_HOST}:${PANEL_PORT}/"

if [ "${NO_START}" -eq 1 ]; then
    echo "[spawn] --no-start specified; run '${HOST_DIR}/start.sh' (or '${HOST_DIR}/install_systemd.sh') whenever ready."
    exit 0
fi

"${HOST_DIR}/start.sh"
if [ "${INSTALL_SYSTEMD}" -eq 1 ]; then
    "${HOST_DIR}/install_systemd.sh"
fi
