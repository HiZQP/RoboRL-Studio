"""GPU Queue Worker daemon for RL-Lab v3 Studio (stdlib only).

Polls studio.db for queued jobs (smoke / run / eval), enforces 1- or 2-way GPU concurrency
gated by free VRAM (default >= 5500 MiB, configurable via RL_MIN_VRAM_MIB), free cgroup RAM
(default >= 4500 MiB, configurable via RL_MIN_RAM_MIB), launch stagger (20s),
and exclusive GUI/VNC lock. Automatically stops the v3 VNC viewer before launching a GPU job.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Any

from . import (
    CLI_SCRIPT,
    DATA_DIR,
    PYTHON_BIN,
    RESEARCH_DIR,
    RUNS_DIR,
    ensure_dirs,
    pid_alive,
    proc_start_time,
    read_json,
    read_text_tail,
    write_json_atomic,
)
from .store import StudioStore
from .telemetry import WORKER_STATE_PATH, collect_telemetry, get_worker_config
from .viewer_ctl import resolve_checkpoint, stop_viewer, viewer_status

STANDARD_CKPT_NAMES = ("model_best.pt", "model_final.pt", "model_stopped.pt")


def format_override_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"))
    return str(val)


def extract_eval_score(eval_data: Any, status_data: Any = None) -> float | None:
    if isinstance(eval_data, dict):
        for key in ("score", "overall_score", "total_score"):
            v = eval_data.get(key)
            if isinstance(v, (int, float)):
                return round(float(v), 4)
        for nested in ("summary", "metrics", "overall"):
            sub = eval_data.get(nested)
            if isinstance(sub, dict):
                for key in ("score", "overall_score", "total_score"):
                    v = sub.get(key)
                    if isinstance(v, (int, float)):
                        return round(float(v), 4)
        suites = eval_data.get("suites")
        if isinstance(suites, dict) and suites:
            scores = [
                float(s["score"])
                for s in suites.values()
                if isinstance(s, dict) and isinstance(s.get("score"), (int, float))
            ]
            if scores:
                return round(sum(scores) / len(scores), 4)
    if isinstance(status_data, dict):
        for key in ("eval_score", "best_eval_score"):
            v = status_data.get(key)
            if isinstance(v, (int, float)):
                return round(float(v), 4)
    return None


def discover_checkpoints(run_dir: Path) -> list[Path]:
    found: dict[str, Path] = {}
    for base in (run_dir / "checkpoints", run_dir):
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*.pt")):
            if p.is_file() and p.name not in found:
                found[p.name] = p
    ordered: list[Path] = []
    for std in STANDARD_CKPT_NAMES:
        if std in found:
            ordered.append(found.pop(std))
    for name in sorted(found):
        ordered.append(found[name])
    return ordered


def _extract_error_summary(status_data: Any, console_path: Path, returncode: int | None) -> str:
    if isinstance(status_data, dict) and status_data.get("error"):
        return str(status_data["error"])[:800]
    tail = read_text_tail(console_path, 8192)
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    for ln in reversed(lines[-40:]):
        if any(k in ln for k in ("Error:", "Exception:", "RuntimeError", "ValueError", "AssertionError", "KeyError")):
            return ln[:800]
    if lines:
        return lines[-1][:800]
    if returncode is not None:
        return f"Process exited with code {returncode}"
    return "Process terminated unexpectedly"


def reconcile_run(
    store: StudioStore,
    run_id: str,
    returncode: int | None = None,
) -> dict[str, Any] | None:
    run = store.get_run(run_id)
    if not run:
        return None
    run_dir = RUNS_DIR / run_id
    status_data = read_json(run_dir / "status.json", {}) or {}
    eval_data = read_json(run_dir / "eval.json")
    ctrl_data = read_json(run_dir / "control.json", {}) or {}
    cfg_data = read_json(run_dir / "config_resolved.json", {}) or {}

    target_run_id = run.get("from_run") if run.get("mode") == "eval" else None
    target_dir = (RUNS_DIR / target_run_id) if target_run_id else None
    if eval_data is None and target_dir is not None and (target_dir / "eval.json").is_file():
        eval_data = read_json(target_dir / "eval.json")
        if eval_data is not None:
            try:
                write_json_atomic(run_dir / "eval.json", eval_data)
            except OSError:
                pass

    robot = run.get("robot") or "unknown"
    if robot == "unknown" and isinstance(cfg_data, dict) and cfg_data.get("robot"):
        robot = str(cfg_data["robot"])

    eval_score = extract_eval_score(eval_data, status_data)
    ctrl_cmd = str(ctrl_data.get("command") or ctrl_data.get("action") or "").lower()
    st_phase = str(status_data.get("phase") or status_data.get("state") or "").lower()

    error = ""
    if returncode is None:
        if st_phase in ("completed", "done", "finished"):
            phase = "completed"
        elif st_phase in ("stopped", "saved") or ctrl_cmd in ("stop", "save_stop"):
            phase = "stopped"
        else:
            phase = "failed"
            error = _extract_error_summary(status_data, run_dir / "console.log", None)
    elif returncode == 0:
        if st_phase in ("stopped", "saved") or ctrl_cmd in ("stop", "save_stop"):
            phase = "stopped"
        else:
            phase = "completed"
    else:
        if ctrl_cmd in ("stop", "save_stop"):
            phase = "stopped"
        else:
            phase = "failed"
            error = _extract_error_summary(status_data, run_dir / "console.log", returncode)

    updated = store.update_run(
        run_id,
        robot=robot,
        phase=phase,
        pid=None,
        eval_score=eval_score if eval_score is not None else run.get("eval_score"),
        error=error,
    )

    # Register standard checkpoints (model_best.pt / model_final.pt / model_stopped.pt)
    ckpts = discover_checkpoints(run_dir)
    registered_any = False
    for p in ckpts:
        if p.name in STANDARD_CKPT_NAMES:
            store.register_model(
                run_id=run_id,
                ckpt_name=p.name,
                robot=robot,
                exp_id=run["exp_id"],
                eval_score=eval_score,
            )
            registered_any = True
    if not registered_any and ckpts:
        store.register_model(
            run_id=run_id,
            ckpt_name=ckpts[0].name,
            robot=robot,
            exp_id=run["exp_id"],
            eval_score=eval_score,
        )

    # Sync ONLY eval.json + videos/* + eval_score back to evaluated target run
    # (NEVER overwrite target run's config_resolved.*, git_commit.txt, git_diff.patch, or status.json!)
    if target_run_id:
        if target_dir is not None and target_dir.is_dir():
            src_eval = run_dir / "eval.json"
            if src_eval.is_file():
                try:
                    ev_obj = read_json(src_eval)
                    if ev_obj is not None:
                        write_json_atomic(target_dir / "eval.json", ev_obj)
                    else:
                        shutil.copy2(src_eval, target_dir / "eval.json")
                except OSError:
                    pass
            src_vids = run_dir / "videos"
            if src_vids.is_dir():
                dst_vids = target_dir / "videos"
                try:
                    dst_vids.mkdir(parents=True, exist_ok=True)
                    for vp in sorted(src_vids.iterdir()):
                        if vp.is_file() and vp.suffix.lower() in (".mp4", ".webm", ".gif"):
                            shutil.copy2(vp, dst_vids / vp.name)
                except OSError:
                    pass
        if eval_score is not None:
            target_run = store.get_run(target_run_id)
            if target_run:
                store.update_run(target_run_id, eval_score=eval_score)
                store.update_model_score(target_run_id, eval_score)
                if target_dir is not None:
                    for p in discover_checkpoints(target_dir):
                        if p.name in STANDARD_CKPT_NAMES:
                            store.register_model(
                                run_id=target_run_id,
                                ckpt_name=p.name,
                                robot=target_run.get("robot") or robot,
                                exp_id=target_run["exp_id"],
                                eval_score=eval_score,
                            )

    return updated


@dataclass
class ActiveJob:
    run_id: str
    proc: subprocess.Popen[bytes]
    log_file: Any
    run_dir: Path
    gui: bool
    started_mono: float
    sigterm_sent_at: float | None = None
    sigkill_sent_at: float | None = None


class QueueWorker:
    def __init__(self, store: StudioStore | None = None, poll_interval: float = 1.0):
        ensure_dirs()
        self.store = store or StudioStore()
        self.poll_interval = max(0.25, float(poll_interval))
        self.active: dict[str, ActiveJob] = {}
        self.last_launch_mono: float = 0.0
        self.stop_requested = False
        self._proc_start = proc_start_time(os.getpid())

    def request_stop(self, signum: int | None = None, frame: Any = None) -> None:
        self.stop_requested = True

    def _write_state(self, gate_reason: str, cfg: dict[str, Any]) -> None:
        write_json_atomic(
            WORKER_STATE_PATH,
            {
                "pid": os.getpid(),
                "proc_start": self._proc_start,
                "active_slots": len(self.active),
                "active_run_ids": list(self.active.keys()),
                "max_concurrency": cfg["max_concurrency"],
                "gate_reason": gate_reason,
                "updated_at": time.time(),
            },
        )

    def _reconcile_orphans(self) -> None:
        for run in self.store.list_active_runs():
            pid = run.get("pid")
            if pid and pid_alive(int(pid)):
                continue
            reconcile_run(self.store, run["id"], returncode=None)

    def _resolve_from_ckpt(self, run: dict[str, Any]) -> Path | None:
        meta = run.get("meta") or {}
        explicit = meta.get("from_ckpt")
        if explicit:
            p = Path(str(explicit))
            if p.is_file():
                return p
        from_run = run.get("from_run")
        if not from_run:
            return None
        p_direct = Path(str(from_run))
        if p_direct.is_file():
            return p_direct
        return resolve_checkpoint(str(from_run), meta.get("ckpt_name") or meta.get("ckpt"))

    def _build_cli_command(self, run: dict[str, Any], run_dir: Path) -> tuple[list[str], Path]:
        mode = run["mode"]
        exp_id = run["exp_id"]
        overrides = run.get("overrides") or {}
        meta = run.get("meta") or {}
        effective_run_dir = run_dir

        cmd = [PYTHON_BIN, "-u", str(CLI_SCRIPT)]

        if mode == "eval":
            ckpt_path = self._resolve_from_ckpt(run)
            if ckpt_path is None:
                raise FileNotFoundError(
                    f"Checkpoint not found for eval (from_run={run.get('from_run')!r})"
                )
            # Always run eval inside its own dedicated eval run_dir so target run provenance/status is never clobbered
            cmd.extend(["eval", str(ckpt_path), "--exp", exp_id, "--run-dir", str(run_dir)])
            if meta.get("record_video", True):
                cmd.append("--record-video")
            if meta.get("sim2sim"):
                cmd.append("--sim2sim")
            return cmd, run_dir

        if mode == "smoke":
            cmd.extend(["smoke", exp_id, "--run-dir", str(run_dir)])
        else:
            cmd.extend(["run", exp_id, "--run-dir", str(run_dir)])
            if run.get("tag"):
                cmd.extend(["--tag", str(run["tag"])])
            if meta.get("gui"):
                cmd.append("--gui")
            if meta.get("eval_after", True):
                cmd.append("--eval-after")
            if meta.get("record_video", True):
                cmd.append("--record-video")

        for k, v in overrides.items():
            cmd.extend(["--set", f"{k}={format_override_value(v)}"])

        ckpt_path = self._resolve_from_ckpt(run)
        if ckpt_path is not None:
            cmd.extend(["--from", str(ckpt_path)])
            tmode = run.get("transfer_mode") or "auto"
            cmd.extend(["--transfer", str(tmode)])

        return cmd, effective_run_dir

    def _launch_run(self, run: dict[str, Any]) -> None:
        run_id = run["id"]
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = run.get("meta") or {}
        use_gui = bool(meta.get("gui"))

        try:
            cmd, effective_run_dir = self._build_cli_command(run, run_dir)
        except Exception as exc:
            self.store.update_run(run_id, phase="failed", error=str(exc))
            return

        env = dict(os.environ)
        env["PYTHONPATH"] = str(RESEARCH_DIR)
        env["PYTHONUNBUFFERED"] = "1"
        env["RL_RUN_DIR"] = str(effective_run_dir)
        env["RL_DATA_DIR"] = str(DATA_DIR)
        env["RL_RUN_ID"] = run_id
        env["RL_CONTROL_FILE"] = str(run_dir / "control.json")
        if use_gui:
            env["DISPLAY"] = ":99"
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        else:
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        console_path = run_dir / "console.log"
        log_f = console_path.open("wb")
        header = (
            f"[studio-worker] run_id={run_id} mode={run['mode']} exp={run['exp_id']} "
            f"ts={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"[studio-worker] cmd={' '.join(cmd)}\n\n"
        ).encode("utf-8")
        log_f.write(header)
        log_f.flush()

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(RESEARCH_DIR if RESEARCH_DIR.is_dir() else DATA_DIR),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception as exc:
            log_f.write(f"[studio-worker] Failed to spawn: {exc}\n".encode("utf-8"))
            log_f.close()
            self.store.update_run(run_id, phase="failed", error=f"Spawn failed: {exc}")
            return

        self.active[run_id] = ActiveJob(
            run_id=run_id,
            proc=proc,
            log_file=log_f,
            run_dir=run_dir,
            gui=use_gui,
            started_mono=time.monotonic(),
        )
        self.last_launch_mono = time.monotonic()
        self.store.update_run(run_id, phase="running", pid=proc.pid, error="")

    def _poll_active(self) -> None:
        now = time.time()
        for run_id in list(self.active.keys()):
            job = self.active[run_id]
            rc = job.proc.poll()
            if rc is not None:
                try:
                    job.log_file.write(
                        f"\n[studio-worker] exited with code {rc} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode(
                            "utf-8"
                        )
                    )
                    job.log_file.flush()
                except OSError:
                    pass
                try:
                    job.log_file.close()
                except OSError:
                    pass
                del self.active[run_id]
                reconcile_run(self.store, run_id, returncode=rc)
                continue

            # Sync live status.json paused/running state & backfill robot name if resolved
            status = read_json(job.run_dir / "status.json", {}) or {}
            st_phase = str(status.get("phase") or status.get("state") or "").lower()
            run = self.store.get_run(run_id)
            if run:
                updates: dict[str, Any] = {}
                if st_phase == "paused" and run["phase"] != "paused":
                    updates["phase"] = "paused"
                elif st_phase in ("running", "training", "smoke", "eval") and run["phase"] == "paused":
                    updates["phase"] = "running"
                if run.get("robot") == "unknown":
                    cfg = read_json(job.run_dir / "config_resolved.json", {}) or {}
                    if isinstance(cfg, dict) and cfg.get("robot"):
                        updates["robot"] = str(cfg["robot"])
                if updates:
                    self.store.update_run(run_id, **updates)

            # Enforce hard stop / save_stop timeout escalation if process does not exit gracefully
            ctrl = read_json(job.run_dir / "control.json", {}) or {}
            ctrl_cmd = str(ctrl.get("command") or ctrl.get("action") or "").lower()
            ctrl_ts = float(ctrl.get("ts") or 0.0)
            if ctrl_cmd in ("stop", "save_stop") and ctrl_ts > 0:
                grace = 6.0 if ctrl_cmd == "stop" else 45.0
                if (now - ctrl_ts) >= grace and job.sigterm_sent_at is None:
                    job.sigterm_sent_at = now
                    try:
                        os.killpg(job.proc.pid, signal.SIGTERM)
                    except OSError:
                        try:
                            job.proc.terminate()
                        except OSError:
                            pass
                elif job.sigterm_sent_at is not None and (now - job.sigterm_sent_at) >= 6.0 and job.sigkill_sent_at is None:
                    job.sigkill_sent_at = now
                    try:
                        os.killpg(job.proc.pid, signal.SIGKILL)
                    except OSError:
                        try:
                            job.proc.kill()
                        except OSError:
                            pass

    def _try_dispatch(self, cfg: dict[str, Any]) -> str:
        queued = self.store.list_queued_runs()
        if not queued:
            return "running" if self.active else "idle"

        max_conc = int(cfg["max_concurrency"])
        if len(self.active) >= max_conc:
            return f"slots_full ({len(self.active)}/{max_conc})"

        if any(j.gui for j in self.active.values()):
            return "gui_exclusive_active"

        candidate = queued[0]
        cand_gui = bool((candidate.get("meta") or {}).get("gui"))
        if cand_gui and len(self.active) > 0:
            return "waiting_for_gui_exclusive"

        stagger = float(cfg["stagger_sec"])
        if len(self.active) > 0 and stagger > 0:
            elapsed = time.monotonic() - self.last_launch_mono
            if elapsed < stagger:
                return f"stagger_cooldown ({int(stagger - elapsed) + 1}s)"

        # Automatically yield v3 VNC viewer before launching any GPU job
        vstat = viewer_status(self.store)
        if vstat.get("state") in ("starting", "ready"):
            stop_viewer()
            time.sleep(1.5)

        tel = collect_telemetry(fresh=True)
        gpu = tel["gpu"]
        ram = tel["ram"]
        min_vram = int(cfg["min_vram_mib"])
        min_ram = int(cfg["min_ram_mib"])

        if gpu.get("available") and int(gpu.get("vram_free_mib", 0)) < min_vram:
            return f"low_vram ({gpu['vram_free_mib']} < {min_vram} MiB)"
        if int(ram.get("total_mib", 0)) > 0 and int(ram.get("free_mib", 0)) < min_ram:
            return f"low_ram ({ram['free_mib']} < {min_ram} MiB)"

        self._launch_run(candidate)
        return "running"

    def run_forever(self) -> None:
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        self._reconcile_orphans()

        while not self.stop_requested:
            cfg = get_worker_config()
            self._poll_active()
            gate = self._try_dispatch(cfg)
            self._write_state(gate, cfg)
            time.sleep(self.poll_interval)

        # Graceful shutdown: terminate active jobs if supervisor stopped worker
        for run_id, job in list(self.active.items()):
            try:
                os.killpg(job.proc.pid, signal.SIGTERM)
            except OSError:
                pass
        deadline = time.monotonic() + 5.0
        while self.active and time.monotonic() < deadline:
            self._poll_active()
            time.sleep(0.2)
        for run_id, job in list(self.active.items()):
            try:
                os.killpg(job.proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                job.log_file.close()
            except OSError:
                pass
            reconcile_run(self.store, run_id, returncode=-9)
        self.active.clear()
        self._write_state("stopped", get_worker_config())


def run_worker(poll_interval: float = 1.0) -> None:
    worker = QueueWorker(poll_interval=poll_interval)
    worker.run_forever()
