"""Process supervisor for RL-Lab v3 Studio (stdlib only).

Supervises:
- Studio HTTP server (0.0.0.0:8192)
- TensorBoard (0.0.0.0:6009, --logdir /workspace/v3/data/runs --path_prefix /tensorboard)
- GPU Queue Worker (`python -m studio worker`)
- Dedicated code-server (0.0.0.0:8085 pointing to /workspace/v3/research with isolated user-data-dir)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any

from . import (
    CODE_SERVER_BIN,
    CODE_SERVER_DATA_DIR,
    CODE_SERVER_EXT_DIR,
    CODE_WORKSPACE_FILE,
    DATA_DIR,
    LOGS_DIR,
    PIDS_DIR,
    PYTHON_BIN,
    RESEARCH_DIR,
    RUNS_DIR,
    V3_ROOT,
    ensure_dirs,
    write_json_atomic,
)


@dataclass
class ManagedChild:
    name: str
    cmd: list[str]
    cwd: Path
    env: dict[str, str]
    log_path: Path
    proc: subprocess.Popen[bytes] | None = None
    log_handle: Any = None
    started_at: float = 0.0
    next_restart_at: float = 0.0
    backoff_sec: float = 1.0
    restarts: int = 0

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("ab")
        banner = (
            f"\n--- [studio-service] starting {self.name} at "
            f"{time.strftime('%Y-%m-%d %H:%M:%S')} ---\n"
            f"cmd: {' '.join(self.cmd)}\n"
        ).encode("utf-8")
        self.log_handle.write(banner)
        self.log_handle.flush()
        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.started_at = time.monotonic()

    def close_log(self) -> None:
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except OSError:
                pass
            self.log_handle = None

    def terminate(self, sig: int = signal.SIGTERM) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, sig)
            except OSError:
                try:
                    self.proc.send_signal(sig)
                except OSError:
                    pass


def _build_children(
    *,
    host: str,
    port: int,
    tb_port: int,
    code_host: str,
    code_port: int,
    vnc_port: int = 8082,
    gateway_port: int = 0,
    enable_tensorboard: bool = True,
    enable_code_server: bool = True,
    enable_worker: bool = True,
) -> list[ManagedChild]:
    base_env = dict(os.environ)
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env["RL_V3_ROOT"] = str(V3_ROOT)
    base_env["RL_DATA_DIR"] = str(DATA_DIR)
    base_env["RL_RESEARCH_DIR"] = str(RESEARCH_DIR)

    studio_env = dict(base_env)
    studio_env["PYTHONPATH"] = str(V3_ROOT)

    children: list[ManagedChild] = [
        ManagedChild(
            name="studio_api",
            cmd=[PYTHON_BIN, "-B", "-u", "-m", "studio", "serve", "--host", host, "--port", str(port)],
            cwd=V3_ROOT,
            env=studio_env,
            log_path=LOGS_DIR / "studio_api.log",
        )
    ]

    if enable_worker:
        children.append(
            ManagedChild(
                name="queue_worker",
                cmd=[PYTHON_BIN, "-B", "-u", "-m", "studio", "worker"],
                cwd=V3_ROOT,
                env=studio_env,
                log_path=LOGS_DIR / "queue_worker.log",
            )
        )

    has_tb = bool(
        enable_tensorboard
        and os.environ.get("RL_DISABLE_TENSORBOARD", "0").lower() not in ("1", "true", "yes")
        and importlib.util.find_spec("tensorboard") is not None
    )
    if has_tb:
        tb_env = dict(base_env)
        tb_env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        children.append(
            ManagedChild(
                name="tensorboard",
                cmd=[
                    PYTHON_BIN,
                    "-B",
                    "-u",
                    "-m",
                    "tensorboard.main",
                    "--logdir",
                    str(RUNS_DIR),
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(tb_port),
                    "--path_prefix",
                    "/tensorboard",
                    "--samples_per_plugin",
                    "scalars=1000",
                ],
                cwd=V3_ROOT,
                env=tb_env,
                log_path=LOGS_DIR / "tensorboard.log",
            )
        )

    if enable_code_server and CODE_SERVER_BIN.is_file() and os.access(CODE_SERVER_BIN, os.X_OK):
        CODE_SERVER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        try:
            from .api import sync_code_workspace

            sync_code_workspace()
        except Exception:
            pass
        cs_cmd = [
            str(CODE_SERVER_BIN),
            "--bind-addr",
            f"{code_host}:{code_port}",
            "--auth",
            "none",
            "--locale",
            "zh-cn",
            "--trusted-origins",
            "*",
            "--disable-telemetry",
            "--disable-update-check",
            "--disable-workspace-trust",
            "--disable-getting-started-override",
            "--user-data-dir",
            str(CODE_SERVER_DATA_DIR),
        ]
        if CODE_SERVER_EXT_DIR.is_dir():
            cs_cmd.extend(["--extensions-dir", str(CODE_SERVER_EXT_DIR)])
        target_dir = RESEARCH_DIR if RESEARCH_DIR.is_dir() else V3_ROOT
        target_arg = CODE_WORKSPACE_FILE if CODE_WORKSPACE_FILE.is_file() else target_dir
        cs_cmd.append(str(target_arg))
        children.append(
            ManagedChild(
                name="code_server",
                cmd=cs_cmd,
                cwd=target_dir,
                env=base_env,
                log_path=LOGS_DIR / "code_server.log",
            )
        )

    gw_port = int(gateway_port or 0)
    if gw_port <= 0 and os.environ.get("RL_EMBEDDED_GATEWAY", "0").lower() in ("1", "true", "yes"):
        try:
            gw_port = int(os.environ.get("RL_EMBEDDED_GATEWAY_PORT", os.environ.get("RL_PANEL_PORT", "18092")))
        except ValueError:
            gw_port = 18092
    if gw_port > 0:
        gw_script = V3_ROOT / "scripts" / "gateway.py"
        if not gw_script.is_file():
            gw_script = V3_ROOT / "gateway.py"
        if gw_script.is_file():
            children.append(
                ManagedChild(
                    name="embedded_gateway",
                    cmd=[
                        PYTHON_BIN,
                        "-B",
                        "-u",
                        str(gw_script),
                        "--bind",
                        host,
                        "--panel-port",
                        str(gw_port),
                        "--upstream-host",
                        "127.0.0.1",
                        "--studio-port",
                        str(port),
                        "--tb-port",
                        str(tb_port),
                        "--vnc-port",
                        str(vnc_port),
                        "--code-port",
                        str(code_port),
                    ],
                    cwd=V3_ROOT,
                    env=base_env,
                    log_path=LOGS_DIR / f"gateway_{gw_port}.log",
                )
            )

    return children


def run_service(
    *,
    host: str = "0.0.0.0",
    port: int = 8192,
    tb_port: int = 6009,
    code_host: str = "0.0.0.0",
    code_port: int = 8085,
    vnc_port: int = 8082,
    gateway_port: int = 0,
    enable_tensorboard: bool = True,
    enable_code_server: bool = True,
    enable_worker: bool = True,
) -> int:
    ensure_dirs()
    stop_flag = False

    def _on_signal(signum: int, frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    children = _build_children(
        host=host,
        port=port,
        tb_port=tb_port,
        code_host=code_host,
        code_port=code_port,
        vnc_port=vnc_port,
        gateway_port=gateway_port,
        enable_tensorboard=enable_tensorboard,
        enable_code_server=enable_code_server,
        enable_worker=enable_worker,
    )

    state_file = PIDS_DIR / "studio_service.json"
    for child in children:
        child.start()

    def _dump_state() -> None:
        write_json_atomic(
            state_file,
            {
                "supervisor_pid": os.getpid(),
                "updated_at": time.time(),
                "children": {
                    c.name: {
                        "pid": c.proc.pid if c.proc and c.proc.poll() is None else None,
                        "alive": bool(c.proc and c.proc.poll() is None),
                        "restarts": c.restarts,
                        "log": str(c.log_path),
                    }
                    for c in children
                },
            },
        )

    _dump_state()

    while not stop_flag:
        now = time.monotonic()
        changed = False
        for child in children:
            if child.proc is None:
                if now >= child.next_restart_at:
                    child.start()
                    changed = True
                continue
            rc = child.proc.poll()
            if rc is not None:
                uptime = now - child.started_at
                child.close_log()
                child.proc = None
                child.restarts += 1
                if uptime > 60.0:
                    child.backoff_sec = 1.0
                else:
                    child.backoff_sec = min(15.0, child.backoff_sec * 2.0)
                child.next_restart_at = now + child.backoff_sec
                changed = True
        if changed:
            _dump_state()
        time.sleep(1.0)

    # Graceful shutdown of all children
    for child in children:
        child.terminate(signal.SIGTERM)
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if all(c.proc is None or c.proc.poll() is not None for c in children):
            break
        time.sleep(0.2)
    for child in children:
        if child.proc is not None and child.proc.poll() is None:
            child.terminate(signal.SIGKILL)
        child.close_log()
    _dump_state()
    return 0
