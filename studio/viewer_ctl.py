"""Independent VNC 3D simulation viewer controller (stdlib only).

Reuses container DISPLAY=:99 and noVNC (:8082). Automatically yields GPU whenever
the queue worker starts a training/smoke/eval job.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from typing import Any

from . import (
    DATA_DIR,
    LOGS_DIR,
    PYTHON_BIN,
    RESEARCH_DIR,
    RUNS_DIR,
    STUDIO_DIR,
    VNC_URL,
    pid_alive,
    proc_start_time,
    read_json,
    read_text_tail,
    safe_child,
    safe_id,
    write_json_atomic,
)
from .store import StudioStore

VIEWER_STATE_FILE = DATA_DIR / "viewer_state.json"
VIEWER_TELEMETRY_FILE = DATA_DIR / "viewer_telemetry.json"
VIEWER_REQUEST_FILE = DATA_DIR / "viewer_request.json"
VIEWER_LOG_FILE = LOGS_DIR / "viewer.log"
VIEWER_RUNNER_SCRIPT = STUDIO_DIR / "viewer_runner.py"


def vnc_listening() -> bool:
    if os.name != "posix":
        return False
    try:
        with socket.create_connection(("127.0.0.1", 8082), timeout=0.25):
            return True
    except OSError:
        return False


def _viewer_alive(rec: dict[str, Any] | None) -> bool:
    if not rec or not rec.get("pid"):
        return False
    return pid_alive(int(rec["pid"]), rec.get("proc_start"))


def resolve_checkpoint(run_id: str, ckpt_name: str | None = None) -> Path | None:
    rid = safe_id(run_id, "run_id")
    run_dir = safe_child(RUNS_DIR, rid)
    if not run_dir.is_dir():
        return None
    candidates: list[str] = []
    if ckpt_name:
        candidates.append(safe_id(ckpt_name, "ckpt_name"))
    candidates.extend(["model_best.pt", "model_final.pt", "model_stopped.pt"])
    seen: set[str] = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        for p in (run_dir / "checkpoints" / name, run_dir / name):
            if p.is_file():
                return p
    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.is_dir():
        pts = sorted(ckpt_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
        if pts:
            return pts[0]
    return None


_BENIGN_VIEWER_LOG_PATTERNS = (
    "No module named 'gym'",
    'No module named "gym"',
    "[Warning]",
    "omni.kit.app",
    "carb.windowing",
)

_FATAL_VIEWER_LOG_PATTERNS = (
    "Traceback (most recent call last)",
    "ERROR_DEVICE_LOST",
    "RuntimeError:",
    "ValueError:",
    "FileNotFoundError:",
    "KeyError:",
    "TypeError:",
    "AssertionError:",
    "OutOfMemoryError",
    "CUDA error",
    "Segmentation fault",
    "Fatal Python error",
)


def _extract_viewer_error(log_path: Path) -> str | None:
    if not log_path.is_file():
        return None
    tail = read_text_tail(log_path, 4096)
    lines = [
        ln
        for ln in tail.splitlines()
        if ln.strip() and not any(b in ln for b in _BENIGN_VIEWER_LOG_PATTERNS)
    ]
    cleaned = "\n".join(lines)
    if any(k in cleaned for k in _FATAL_VIEWER_LOG_PATTERNS):
        return cleaned[-700:]
    return None


def viewer_status(store: StudioStore | None = None) -> dict[str, Any]:
    vnc_ok = vnc_listening()
    rec = read_json(VIEWER_STATE_FILE, {}) or {}
    running = _viewer_alive(rec)
    rep = read_json(VIEWER_TELEMETRY_FILE, {}) if running else {}
    if not isinstance(rep, dict) or rep.get("pid") != rec.get("pid"):
        rep = {}

    job_gui = None
    if store is not None:
        for run in store.list_active_runs():
            if run.get("meta", {}).get("gui"):
                job_gui = {"id": run["id"], "exp_id": run["exp_id"], "robot": run["robot"]}
                break

    if job_gui:
        vstate = "job_gui"
    elif not running:
        vstate = "off"
    elif (rep.get("valid_frames") or 0) >= 2:
        vstate = "ready"
    else:
        vstate = "starting"

    last_error = None
    if rec.get("enabled") and not running:
        last_error = _extract_viewer_error(VIEWER_LOG_FILE)
        # Clear enabled flag on unexpected exit so stale log is not re-flagged indefinitely
        try:
            write_json_atomic(
                VIEWER_STATE_FILE,
                {
                    "enabled": False,
                    "exited_at": time.time(),
                    "last_error": last_error,
                },
            )
        except OSError:
            pass
    elif not running and isinstance(rec.get("last_error"), str) and rec.get("last_error"):
        # Only surface a recorded real crash for 10 minutes after exit
        exited_at = float(rec.get("exited_at") or 0.0)
        if exited_at and (time.time() - exited_at) < 600.0:
            last_error = rec["last_error"]

    return {
        "vnc_ready": vnc_ok,
        "vnc_url": VNC_URL,
        "active": bool(running or job_gui),
        "state": vstate,
        "mode": rec.get("mode") if running else ("job_gui" if job_gui else None),
        "exp_id": rec.get("exp_id") if running else (job_gui["exp_id"] if job_gui else None),
        "run_id": rec.get("run_id") if running else (job_gui["id"] if job_gui else None),
        "ckpt_name": rec.get("ckpt_name") if running else None,
        "fps": round(float(rep["fps"]), 1) if isinstance(rep.get("fps"), (int, float)) else None,
        "step": rep.get("step"),
        "started_at": rec.get("started_at") if running else None,
        "last_error": last_error,
    }


def stop_viewer() -> dict[str, Any]:
    rec = read_json(VIEWER_STATE_FILE, {}) or {}
    was_alive = _viewer_alive(rec)
    if was_alive:
        pid = int(rec["pid"])
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not _viewer_alive(rec):
                break
            try:
                os.killpg(pid, sig)
            except OSError:
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
            deadline = time.monotonic() + (8.0 if sig == signal.SIGTERM else 3.0)
            while _viewer_alive(rec) and time.monotonic() < deadline:
                time.sleep(0.1)
    try:
        VIEWER_TELEMETRY_FILE.unlink(missing_ok=True)
    except OSError:
        pass
    write_json_atomic(VIEWER_STATE_FILE, {"enabled": False, "stopped_at": time.time()})
    return {"stopped": was_alive}


def start_viewer(
    store: StudioStore,
    *,
    mode: str = "pose",
    exp_id: str | None = None,
    run_id: str | None = None,
    ckpt_name: str | None = None,
    num_envs: int = 2,
) -> dict[str, Any]:
    if not vnc_listening():
        raise ValueError("容器内 VNC/noVNC (:8082) 未就绪，请稍候检查。")
    if mode not in ("pose", "policy"):
        raise ValueError("mode 必须为 'pose' 或 'policy'")

    active = store.list_active_runs()
    queued = store.list_queued_runs()
    if active or queued:
        raise ValueError("当前队列中有训练或评估任务占用 V100，请等待任务完成或先暂停/取消。")

    stop_viewer()

    num_envs = max(1, min(16, int(num_envs)))
    payload: dict[str, Any] = {
        "mode": mode,
        "num_envs": num_envs,
        "telemetry_file": str(VIEWER_TELEMETRY_FILE),
        "research_dir": str(RESEARCH_DIR),
    }

    resolved_exp = exp_id
    resolved_ckpt = None
    if mode == "policy":
        if not run_id:
            raise ValueError("policy 模式需要指定 run_id")
        run = store.get_run(run_id)
        if not run:
            raise ValueError(f"找不到训练记录: {run_id}")
        ckpt_path = resolve_checkpoint(run_id, ckpt_name)
        if ckpt_path is None:
            raise ValueError(f"运行 {run_id} 中未找到可用的 .pt 模型文件")
        resolved_exp = resolved_exp or run["exp_id"]
        resolved_ckpt = ckpt_path.name
        payload.update(
            exp_id=resolved_exp,
            run_id=run_id,
            checkpoint=str(ckpt_path),
        )
    else:
        if not resolved_exp:
            raise ValueError("pose 模式需要指定 exp_id")
        payload.update(exp_id=resolved_exp)

    write_json_atomic(VIEWER_REQUEST_FILE, payload)
    try:
        VIEWER_TELEMETRY_FILE.unlink(missing_ok=True)
    except OSError:
        pass

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("__GL_SHADER") and k != "PYTORCH_CUDA_ALLOC_CONF"
    }
    env.update(
        DISPLAY=":99",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(RESEARCH_DIR),
        RL_DATA_DIR=str(DATA_DIR),
    )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with VIEWER_LOG_FILE.open("wb") as log_f:
        proc = subprocess.Popen(
            [PYTHON_BIN, "-B", "-u", str(VIEWER_RUNNER_SCRIPT), str(VIEWER_REQUEST_FILE)],
            cwd=str(RESEARCH_DIR if RESEARCH_DIR.is_dir() else DATA_DIR),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    time.sleep(0.15)
    rec = {
        "enabled": True,
        "pid": proc.pid,
        "proc_start": proc_start_time(proc.pid),
        "mode": mode,
        "exp_id": resolved_exp,
        "run_id": run_id,
        "ckpt_name": resolved_ckpt,
        "started_at": time.time(),
    }
    write_json_atomic(VIEWER_STATE_FILE, rec)
    return viewer_status(store)


def manage_viewer(store: StudioStore, body: dict[str, Any]) -> dict[str, Any]:
    action = str(body.get("action", "status")).strip().lower()
    if action == "status":
        return viewer_status(store)
    if action == "stop":
        stop_viewer()
        return viewer_status(store)
    if action == "start":
        return start_viewer(
            store,
            mode=str(body.get("mode", "pose")),
            exp_id=body.get("exp_id") or body.get("experiment"),
            run_id=body.get("run_id") or body.get("run"),
            ckpt_name=body.get("ckpt_name") or body.get("ckpt"),
            num_envs=int(body.get("num_envs", 2)),
        )
    raise ValueError(f"未知 viewer action: {action!r}")
