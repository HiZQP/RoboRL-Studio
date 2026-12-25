#!/usr/bin/env bash
# Portable Docker Compose entrypoint for RoboRL-Studio (GPU Isaac Lab & CPU Mock images).
set -euo pipefail

V3_DIR="${RL_V3_ROOT:-/workspace/v3}"
STUDIO_PORT="${RL_STUDIO_PORT:-8192}"
TB_PORT="${RL_TB_PORT:-6009}"
CODE_PORT="${RL_CODE_PORT:-8085}"
VNC_PORT="${RL_VNC_PORT:-8082}"
EMBEDDED_GATEWAY="${RL_EMBEDDED_GATEWAY:-1}"
EMBEDDED_GATEWAY_PORT="${RL_EMBEDDED_GATEWAY_PORT:-18092}"
LOG_DIR="${V3_DIR}/data/logs"

# Resolve Python interpreter cleanly (supports Isaac Lab /isaac_env or standard python3)
if [ -n "${RL_PYTHON_BIN:-}" ] && [ -x "${RL_PYTHON_BIN}" ]; then
    PY_BIN="${RL_PYTHON_BIN}"
elif [ -x "/isaac_env/bin/python" ]; then
    PY_BIN="/isaac_env/bin/python"
else
    PY_BIN="$(command -v python3 || command -v python)"
fi
SYS_PY="$(command -v python3 || echo "${PY_BIN}")"

mkdir -p \
    "${LOG_DIR}" \
    "${V3_DIR}/data/pids" \
    "${V3_DIR}/data/runs" \
    "${V3_DIR}/data/exports" \
    "${V3_DIR}/data/uploads" \
    "${V3_DIR}/data/code-server-data/User"

if [ -d "/home/isaac" ] || [ "${HOME:-}" = "/home/isaac" ]; then
    mkdir -p \
        /home/isaac/.cache/kit/data \
        /home/isaac/.cache/kit/cache \
        /home/isaac/.cache/kit/logs \
        /home/isaac/.cache/kit/rendering-data/runtime \
        /home/isaac/.cache/nv_shader_cache 2>/dev/null || true
fi

configure_git_and_vscode() {
    local git_bin
    git_bin="$(command -v git 2>/dev/null || true)"
    if [ -z "${git_bin}" ]; then
        echo "[entrypoint] WARNING: git not installed in container; VS Code Source Control requires git." >&2
        return 0
    fi
    if [ "$(id -u)" -eq 0 ]; then
        "${git_bin}" config --system --replace-all safe.directory "${V3_DIR}" 2>/dev/null || true
        "${git_bin}" config --system --add safe.directory "${V3_DIR}/research" 2>/dev/null || true
        "${git_bin}" config --system --add safe.directory "*" 2>/dev/null || true
        "${git_bin}" config --system user.name >/dev/null 2>&1 || "${git_bin}" config --system user.name "RoboRL-Studio" 2>/dev/null || true
        "${git_bin}" config --system user.email >/dev/null 2>&1 || "${git_bin}" config --system user.email "roborl-studio@local" 2>/dev/null || true
        "${git_bin}" config --system init.defaultBranch main 2>/dev/null || true
    else
        "${git_bin}" config --global --get-all safe.directory 2>/dev/null | grep -Fxq "${V3_DIR}/research" || "${git_bin}" config --global --add safe.directory "${V3_DIR}/research" 2>/dev/null || true
        "${git_bin}" config --global --get-all safe.directory 2>/dev/null | grep -Fxq "*" || "${git_bin}" config --global --add safe.directory "*" 2>/dev/null || true
        "${git_bin}" config --global user.name >/dev/null 2>&1 || "${git_bin}" config --global user.name "RoboRL-Studio" 2>/dev/null || true
        "${git_bin}" config --global user.email >/dev/null 2>&1 || "${git_bin}" config --global user.email "roborl-studio@local" 2>/dev/null || true
    fi
    "${SYS_PY}" - "${V3_DIR}/data/code-server-data/User/settings.json" "${git_bin}" <<'PY' 2>/dev/null || true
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

start_virtual_display() {
    # Best-effort virtual Xorg :99 + openbox + x11vnc + noVNC (skipped cleanly in CPU/minimal images)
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
                "${SYS_PY}" -m websockify --web=/usr/share/novnc \
                    "0.0.0.0:${VNC_PORT}" 127.0.0.1:5900 >"${LOG_DIR}/novnc.log" 2>&1 &
            fi
        fi
    fi
}

SVC_ARGS=(
    -u -m studio service
    --host 0.0.0.0
    --port "${STUDIO_PORT}"
    --tb-port "${TB_PORT}"
    --code-port "${CODE_PORT}"
    --vnc-port "${VNC_PORT}"
)
if [ "${EMBEDDED_GATEWAY}" = "1" ] || [ "${EMBEDDED_GATEWAY}" = "true" ]; then
    SVC_ARGS+=(--gateway-port "${EMBEDDED_GATEWAY_PORT}")
fi

if [ "$(id -u)" -eq 0 ]; then
    configure_git_and_vscode
    start_virtual_display
    export PYTHONPATH="${V3_DIR}"
    export RL_PYTHON_BIN="${PY_BIN}"
    if id -u isaac >/dev/null 2>&1 && command -v setpriv >/dev/null 2>&1; then
        chown -R 1000:1000 /home/isaac "${V3_DIR}/data" 2>/dev/null || true
        export HOME=/home/isaac
        export XDG_CACHE_HOME=/home/isaac/.cache
        exec setpriv --reuid=1000 --regid=1000 --init-groups "${PY_BIN}" "${SVC_ARGS[@]}"
    else
        exec "${PY_BIN}" "${SVC_ARGS[@]}"
    fi
else
    configure_git_and_vscode
    export PYTHONPATH="${V3_DIR}"
    export RL_PYTHON_BIN="${PY_BIN}"
    exec "${PY_BIN}" "${SVC_ARGS[@]}"
fi
