#!/usr/bin/env bash
# Parameterized start/stop/status manager for URDT (Universal Robot Development & Training Platform).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "${SCRIPT_DIR}/studio" ]; then
    _DEFAULT_HOST_DIR="${SCRIPT_DIR}"
else
    _DEFAULT_HOST_DIR="$(dirname "${SCRIPT_DIR}")"
fi

RL_V3_HOST_DIR="${RL_V3_HOST_DIR:-${_DEFAULT_HOST_DIR}}"
RL_V3_CONTAINER_DIR="${RL_V3_CONTAINER_DIR:-/workspace/v3}"
RL_CONTAINER="${RL_CONTAINER:-urdt}"
RL_HOST_RESEARCH_DIR="${RL_HOST_RESEARCH_DIR:-${RL_V3_HOST_DIR}/research}"
if [ -z "${RL_SSH_HOST:-}" ]; then
    _DETECTED_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
    RL_SSH_HOST="$(whoami)@${_DETECTED_IP:-localhost}"
fi
RL_BIND="${RL_BIND:-0.0.0.0}"
RL_PANEL_PORT="${RL_PANEL_PORT:-18092}"
RL_STUDIO_PORT="${RL_STUDIO_PORT:-8192}"
RL_TB_PORT="${RL_TB_PORT:-6009}"
RL_CODE_PORT="${RL_CODE_PORT:-8085}"
RL_VNC_PORT="${RL_VNC_PORT:-8082}"

PID_DIR="${RL_V3_HOST_DIR}/data/pids"
LOG_DIR="${RL_V3_HOST_DIR}/data/logs"

if [ -f "${SCRIPT_DIR}/gateway.py" ]; then
    GATEWAY_SCRIPT="${SCRIPT_DIR}/gateway.py"
elif [ -f "${RL_V3_HOST_DIR}/scripts/gateway.py" ]; then
    GATEWAY_SCRIPT="${RL_V3_HOST_DIR}/scripts/gateway.py"
else
    GATEWAY_SCRIPT="${RL_V3_HOST_DIR}/gateway.py"
fi

GATEWAY_PID="${PID_DIR}/gateway_${RL_PANEL_PORT}.pid"
GATEWAY_LOG="${LOG_DIR}/gateway_${RL_PANEL_PORT}.log"
STUDIO_PID_CONT="${RL_V3_CONTAINER_DIR}/data/pids/studio_service.pid"
STUDIO_PID_HOST="${PID_DIR}/studio_service.pid"
STUDIO_LOG_CONT="${RL_V3_CONTAINER_DIR}/data/logs/studio_service.log"
STUDIO_LOG_HOST="${LOG_DIR}/studio_service.log"

mkdir -p "${PID_DIR}" "${LOG_DIR}" "${RL_V3_HOST_DIR}/data/runs" "${RL_V3_HOST_DIR}/data/exports"

is_host_pid_alive() {
    local pid_file="$1"
    [ -f "$pid_file" ] || return 1
    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

is_cont_pid_alive() {
    [ -f "$STUDIO_PID_HOST" ] || return 1
    local pid
    pid="$(cat "$STUDIO_PID_HOST" 2>/dev/null || true)"
    [ -n "$pid" ] || return 1
    docker exec "$RL_CONTAINER" bash -lc "kill -0 ${pid} 2>/dev/null"
}

ensure_container_git() {
    if docker exec "$RL_CONTAINER" bash -lc "command -v git >/dev/null 2>&1"; then
        docker exec "$RL_CONTAINER" bash -lc "
            git config --global --get-all safe.directory 2>/dev/null | grep -Fxq '${RL_V3_CONTAINER_DIR}/research' || git config --global --add safe.directory '${RL_V3_CONTAINER_DIR}/research'
            git config --global --get-all safe.directory 2>/dev/null | grep -Fxq '*' || git config --global --add safe.directory '*'
            git config --global user.name >/dev/null 2>&1 || git config --global user.name 'RL-Lab v3'
            git config --global user.email >/dev/null 2>&1 || git config --global user.email 'rl-lab-v3@local'
        " >/dev/null 2>&1 || true
    else
        echo "[v3] WARNING: git not found in ${RL_CONTAINER}; VS Code Source Control requires git."
        echo "[v3]          Install via: docker exec -u 0 ${RL_CONTAINER} bash -lc 'apt-get update && apt-get install -y --no-install-recommends git'"
    fi
}

start_studio() {
    ensure_container_git
    if is_cont_pid_alive; then
        echo "[v3] studio.service already running in ${RL_CONTAINER} (PID $(cat "$STUDIO_PID_HOST"))"
        return 0
    fi
    echo "[v3] Starting studio.service inside ${RL_CONTAINER} (${RL_STUDIO_PORT} / ${RL_TB_PORT} / ${RL_CODE_PORT} / worker)..."
    docker exec -d "$RL_CONTAINER" bash -lc \
        "mkdir -p ${RL_V3_CONTAINER_DIR}/data/pids ${RL_V3_CONTAINER_DIR}/data/logs && \
         export PYTHONPATH=${RL_V3_CONTAINER_DIR} RL_V3_ROOT=${RL_V3_CONTAINER_DIR} \
                RL_CONTAINER='${RL_CONTAINER}' RL_SSH_HOST='${RL_SSH_HOST}' \
                RL_HOST_RESEARCH_DIR='${RL_HOST_RESEARCH_DIR}' RL_PANEL_PORT='${RL_PANEL_PORT}' && \
         nohup /isaac_env/bin/python -u -m studio service \
           --host 0.0.0.0 --port ${RL_STUDIO_PORT} --tb-port ${RL_TB_PORT} --code-port ${RL_CODE_PORT} \
           >> ${STUDIO_LOG_CONT} 2>&1 < /dev/null & \
         echo \$! > ${STUDIO_PID_CONT}"
    sleep 1.5
    if is_cont_pid_alive; then
        echo "[v3] studio.service started (container PID $(cat "$STUDIO_PID_HOST"))"
    else
        echo "[v3] WARNING: studio.service exited early; check ${STUDIO_LOG_HOST}"
    fi
}

start_gateway() {
    if is_host_pid_alive "$GATEWAY_PID"; then
        echo "[v3] gateway already running on host (PID $(cat "$GATEWAY_PID"), port ${RL_PANEL_PORT})"
        return 0
    fi
    echo "[v3] Starting host gateway on ${RL_BIND}:${RL_PANEL_PORT} -> ${RL_CONTAINER}..."
    nohup /usr/bin/python3 -u "${GATEWAY_SCRIPT}" \
        --bind "${RL_BIND}" \
        --panel-port "${RL_PANEL_PORT}" \
        --container "${RL_CONTAINER}" \
        --studio-port "${RL_STUDIO_PORT}" \
        --tb-port "${RL_TB_PORT}" \
        --vnc-port "${RL_VNC_PORT}" \
        --code-port "${RL_CODE_PORT}" \
        >> "${GATEWAY_LOG}" 2>&1 < /dev/null &
    echo $! > "${GATEWAY_PID}"
    sleep 1.0
    if is_host_pid_alive "$GATEWAY_PID"; then
        echo "[v3] gateway started (host PID $(cat "$GATEWAY_PID"), port ${RL_PANEL_PORT})"
    else
        echo "[v3] ERROR: gateway failed to start; check ${GATEWAY_LOG}"
        return 1
    fi
}

stop_gateway() {
    if [ -f "$GATEWAY_PID" ]; then
        local pid
        pid="$(cat "$GATEWAY_PID" 2>/dev/null || true)"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            echo "[v3] Stopping host gateway (PID ${pid}, port ${RL_PANEL_PORT})..."
            kill "$pid" 2>/dev/null || true
            for _ in 1 2 3 4 5; do
                kill -0 "$pid" 2>/dev/null || break
                sleep 0.3
            done
            kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$GATEWAY_PID"
    fi
    # Clean only this instance's gateway process (matches exact panel port)
    pkill -f "gateway\.py.*--panel-port ${RL_PANEL_PORT}" 2>/dev/null || true
}

stop_studio() {
    if [ -f "$STUDIO_PID_HOST" ]; then
        local pid
        pid="$(cat "$STUDIO_PID_HOST" 2>/dev/null || true)"
        if [ -n "$pid" ]; then
            echo "[v3] Stopping container studio.service in ${RL_CONTAINER} (PID ${pid})..."
            docker exec "$RL_CONTAINER" bash -lc "
                kill -TERM ${pid} 2>/dev/null || true
                sleep 1
                kill -9 ${pid} 2>/dev/null || true
            " 2>/dev/null || true
        fi
        rm -f "$STUDIO_PID_HOST"
    fi
    # Clean only this instance's child services inside RL_CONTAINER
    docker exec "$RL_CONTAINER" bash -lc "
        pkill -f 'python.*-m studio' 2>/dev/null || true
        pkill -f 'tensorboard.*--port ${RL_TB_PORT}' 2>/dev/null || true
        pkill -f 'code-server.*${RL_CODE_PORT}' 2>/dev/null || true
    " 2>/dev/null || true
}

show_status() {
    echo "=== RL-Lab v3 Services Status (${RL_CONTAINER} / :${RL_PANEL_PORT}) ==="
    if is_host_pid_alive "$GATEWAY_PID"; then
        echo "  gateway_${RL_PANEL_PORT} : RUNNING (host PID $(cat "$GATEWAY_PID")) -> http://127.0.0.1:${RL_PANEL_PORT}/"
    else
        echo "  gateway_${RL_PANEL_PORT} : STOPPED"
    fi
    if is_cont_pid_alive; then
        echo "  studio.service: RUNNING (container PID $(cat "$STUDIO_PID_HOST"))"
    else
        echo "  studio.service: STOPPED"
    fi
    echo "  health check  : $(curl -sS --max-time 3 "http://127.0.0.1:${RL_PANEL_PORT}/api/health" 2>&1 || echo 'unreachable')"
}

cmd="${1:-start}"
case "$cmd" in
    start)
        start_studio
        start_gateway
        sleep 1
        show_status
        ;;
    start-gateway)
        start_gateway
        show_status
        ;;
    start-studio)
        start_studio
        show_status
        ;;
    stop)
        stop_gateway
        stop_studio
        echo "[v3] Stopped."
        ;;
    restart)
        stop_gateway
        stop_studio
        sleep 0.5
        start_studio
        start_gateway
        sleep 1
        show_status
        ;;
    status)
        show_status
        ;;
    logs)
        echo "=== gateway_${RL_PANEL_PORT}.log (last 40 lines) ==="
        tail -n 40 "${GATEWAY_LOG}" 2>/dev/null || true
        echo "=== studio_service.log (last 60 lines) ==="
        tail -n 60 "${STUDIO_LOG_HOST}" 2>/dev/null || true
        ;;
    *)
        echo "Usage: $0 {start|start-gateway|start-studio|stop|restart|status|logs}" >&2
        exit 1
        ;;
esac
