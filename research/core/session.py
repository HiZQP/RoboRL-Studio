"""LabSession: lifecycle context manager for RL-Lab v3 training, smoke, and eval runs.

Encapsulates:
- Singleton Isaac Kit AppLauncher (headless or VNC GUI on DISPLAY=:99)
- Reproducible seeding across Python, NumPy, PyTorch CPU & CUDA
- Git + Config provenance capture (`core.provenance.capture_provenance`)
- TensorBoard SummaryWriter (`<run_dir>/tb/`)
- Atomic `status.json` & append-only `history.jsonl`
- Live `control.json` polling (`pause`, `resume`, `save_stop`, `stop`)
- Atomic checkpoint save/load (`model_best.pt`, `model_final.pt`, `model_stopped.pt`, `iter_<N>.pt`)
  embedding `interface_schema`, `config`, `policy_cfg`/`model_meta`, and `git_commit`
- `s.iterations(total)` generator, `s.log(it, stats)`, `s.save_checkpoint(...)`, `s.load_checkpoint(...)`
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from core.config import to_dict
from core.obs_pipeline import transfer_weights_by_name
from core.provenance import capture_provenance


# Process-wide singleton guard so Isaac Kit AppLauncher is never instantiated twice
_GLOBAL_APP_LAUNCHER: Any = None
_GLOBAL_SIMULATION_APP: Any = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _default_repo_dir() -> Path:
    # core/session.py -> parents[1] == /workspace/v3/research
    return Path(__file__).resolve().parents[1]


def ensure_isaac_app(gui: bool = False, enable_cameras: bool = False) -> Any:
    """Start Isaac Kit AppLauncher once per process if not already running."""
    global _GLOBAL_APP_LAUNCHER, _GLOBAL_SIMULATION_APP
    if _GLOBAL_SIMULATION_APP is not None:
        return _GLOBAL_SIMULATION_APP

    if gui and not os.environ.get("DISPLAY"):
        os.environ["DISPLAY"] = ":99"

    from isaaclab.app import AppLauncher

    launch_kwargs: dict[str, Any] = {
        "headless": not bool(gui),
        "enable_cameras": bool(enable_cameras),
    }
    _GLOBAL_APP_LAUNCHER = AppLauncher(launch_kwargs)
    _GLOBAL_SIMULATION_APP = _GLOBAL_APP_LAUNCHER.app
    return _GLOBAL_SIMULATION_APP


def close_isaac_app() -> None:
    global _GLOBAL_APP_LAUNCHER, _GLOBAL_SIMULATION_APP
    if _GLOBAL_SIMULATION_APP is not None:
        try:
            _GLOBAL_SIMULATION_APP.close()
        except Exception:
            pass
        _GLOBAL_SIMULATION_APP = None
        _GLOBAL_APP_LAUNCHER = None


class LabSession:
    """Context manager managing a single RL-Lab v3 run lifecycle."""

    def __init__(
        self,
        cfg: Any,
        *,
        run_dir: str | Path | None = None,
        run_id: str | None = None,
        mode: str = "train",
        gui: bool | None = None,
        enable_cameras: bool = False,
        launch_sim: bool = True,
        close_sim_on_exit: bool = False,
        repo_dir: str | Path | None = None,
        control_file: str | Path | None = None,
        device: str | None = None,
        write_provenance: bool = True,
        write_status: bool = True,
    ) -> None:
        self.cfg = cfg
        self.cfg_dict: dict[str, Any] = to_dict(cfg) if not isinstance(cfg, dict) else dict(cfg)
        self.mode = str(mode)
        self.exp_id = str(self.cfg_dict.get("id", "unknown"))
        self.robot = str(self.cfg_dict.get("robot", "unknown"))
        self.seed = int(self.cfg_dict.get("seed", 42))
        self.total_iters = int(self.cfg_dict.get("total_iters", 0))
        self.gui = bool(self.cfg_dict.get("gui", False) if gui is None else gui)
        self.enable_cameras = bool(enable_cameras)
        self.launch_sim = bool(launch_sim)
        self.close_sim_on_exit = bool(close_sim_on_exit)
        self.write_provenance = bool(write_provenance)
        self.write_status = bool(write_status)
        self.repo_dir = Path(repo_dir) if repo_dir is not None else _default_repo_dir()

        # Resolve run_dir & run_id (honoring Studio worker env vars!)
        env_run_dir = os.environ.get("RL_RUN_DIR")
        env_run_id = os.environ.get("RL_RUN_ID")
        if run_dir is not None:
            self.run_dir = Path(run_dir)
        elif env_run_dir:
            self.run_dir = Path(env_run_dir)
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            data_dir = Path(os.environ.get("RL_DATA_DIR", "/workspace/v3/data"))
            self.run_dir = data_dir / "runs" / f"{self.exp_id}_{ts}"

        self.run_id = str(run_id or env_run_id or self.run_dir.name)
        self.tb_dir = self.run_dir / "tb"
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.video_dir = self.run_dir / "videos"

        env_ctl = os.environ.get("RL_CONTROL_FILE")
        self.control_file = (
            Path(control_file)
            if control_file is not None
            else (Path(env_ctl) if env_ctl else self.run_dir / "control.json")
        )

        self.device = torch.device(
            device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )

        # Runtime state
        self.app: Any = None
        self.writer: Any = None
        self.provenance: dict[str, Any] = {}
        self.git_commit: dict[str, Any] = {}
        self.current_iter: int = 0
        self.best_metric: float | None = None
        self.latest_metrics: dict[str, Any] = {}
        self.phase: str = "initializing"
        self.paused: bool = False
        self.should_stop: bool = False
        self.stop_reason: str | None = None
        self._last_control_mtime: float = -1.0
        self._start_time: float = 0.0
        self._last_step_time: float = 0.0
        self._entered: bool = False

    def __enter__(self) -> "LabSession":
        self._start_time = time.perf_counter()
        self._last_step_time = self._start_time
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tb_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)

        # 1. Seed RNGs
        _seed_everything(self.seed)

        # 2. Capture Git + resolved config provenance (unless disabled, e.g. re-eval on existing training run_dir)
        if self.write_provenance:
            try:
                self.provenance = capture_provenance(self.repo_dir, self.run_dir, self.cfg_dict)
                self.git_commit = {
                    "commit": self.provenance.get("commit"),
                    "branch": self.provenance.get("branch"),
                    "dirty": bool(self.provenance.get("dirty", False)),
                    "source": self.provenance.get("source"),
                }
            except Exception as exc:
                print(f"[WARN] LabSession provenance capture failed: {exc}")
                self.git_commit = {"commit": None, "branch": None, "dirty": False, "source": "error"}
        else:
            existing_git = self.run_dir / "git_commit.txt"
            if existing_git.is_file():
                try:
                    self.git_commit = json.loads(existing_git.read_text(encoding="utf-8"))
                except Exception:
                    self.git_commit = {}

        # 3. Mark running immediately in status.json (unless write_status=False)
        self.phase = "running"
        self._write_status()

        # 4. Launch Isaac Kit AppLauncher if requested
        if self.launch_sim:
            self.app = ensure_isaac_app(gui=self.gui, enable_cameras=self.enable_cameras)

        # 5. TensorBoard SummaryWriter (skip creating empty event file when attaching read-only to existing run)
        if self.write_status or self.mode != "eval":
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=str(self.tb_dir))
            except Exception as exc:
                print(f"[WARN] TensorBoard SummaryWriter unavailable: {exc}")
                self.writer = None

        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None:
            if exc_type is KeyboardInterrupt:
                self.phase = "stopped"
                self.stop_reason = self.stop_reason or "keyboard_interrupt"
                self._write_status()
            else:
                self.phase = "failed"
                self._write_status(error=f"{exc_type.__name__}: {exc_val}")
        else:
            if self.should_stop:
                self.phase = "stopped"
            elif self.phase in ("initializing", "running", "paused"):
                self.phase = "completed"
            self._write_status()

        if self.writer is not None:
            try:
                self.writer.flush()
                self.writer.close()
            except Exception:
                pass
            self.writer = None

        if self.close_sim_on_exit:
            close_isaac_app()

        return False

    # ------------------------------------------------------------------
    # Status, Logging & Control Polling
    # ------------------------------------------------------------------

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.perf_counter() - self._start_time) if self._start_time else 0.0

    def _write_status(self, *, error: str | None = None) -> None:
        if not self.write_status:
            return
        progress = (
            min(1.0, float(self.current_iter) / float(self.total_iters))
            if self.total_iters > 0
            else (1.0 if self.phase == "completed" else 0.0)
        )
        payload = {
            "run_id": self.run_id,
            "exp_id": self.exp_id,
            "robot": self.robot,
            "mode": self.mode,
            "phase": self.phase,
            "iter": int(self.current_iter),
            "total_iters": int(self.total_iters),
            "progress": round(progress, 4),
            "paused": bool(self.paused),
            "stop_reason": self.stop_reason,
            "best_metric": self.best_metric,
            "metrics": self.latest_metrics,
            "elapsed_s": round(self.elapsed_s, 3),
            "pid": os.getpid(),
            "updated_at": _utc_now_iso(),
            "error": error,
        }
        _atomic_write_json(self.run_dir / "status.json", payload)

    def _read_control_command(self) -> str | None:
        if not self.control_file.exists():
            return None
        try:
            st = self.control_file.stat()
            if st.st_mtime <= self._last_control_mtime:
                return None
            raw = self.control_file.read_text(encoding="utf-8", errors="ignore").strip()
            self._last_control_mtime = st.st_mtime
            if not raw:
                return None
            if raw.startswith("{"):
                data = json.loads(raw)
                cmd = data.get("action") or data.get("command") or data.get("cmd")
                return str(cmd).strip().lower() if cmd else None
            return raw.lower()
        except Exception:
            return None

    def poll_control(self) -> str | None:
        """Poll `control.json` for pause / resume / save_stop / stop commands."""
        cmd = self._read_control_command()
        if cmd is None:
            return None

        if cmd == "pause":
            self.paused = True
            self.phase = "paused"
            self._write_status()
            print(f"[LabSession] Paused at iter {self.current_iter}; waiting for resume/stop...")
            while self.paused:
                time.sleep(0.25)
                next_cmd = self._read_control_command()
                if next_cmd == "resume":
                    self.paused = False
                    self.phase = "running"
                    self._write_status()
                    print(f"[LabSession] Resumed at iter {self.current_iter}")
                    return "resume"
                if next_cmd in ("save_stop", "stop", "cancel"):
                    self.paused = False
                    self.should_stop = True
                    self.stop_reason = next_cmd
                    self.phase = "stopping"
                    self._write_status()
                    print(f"[LabSession] Received '{next_cmd}' while paused at iter {self.current_iter}")
                    return next_cmd
            return "pause"

        if cmd == "resume":
            self.paused = False
            self.phase = "running"
            self._write_status()
            return "resume"

        if cmd in ("save_stop", "stop", "cancel"):
            self.should_stop = True
            self.stop_reason = cmd
            self.phase = "stopping"
            self._write_status()
            print(f"[LabSession] Control '{cmd}' received at iter {self.current_iter}")
            return cmd

        return cmd

    def iterations(self, total: int | None = None, *, start: int = 0) -> Iterator[int]:
        """Generator yielding iteration index [start, total) with built-in control polling."""
        n_total = int(self.total_iters if total is None else total)
        self.total_iters = n_total
        for it in range(int(start), n_total):
            self.current_iter = it
            self.poll_control()
            if self.should_stop:
                break
            yield it
            self.current_iter = it + 1
            self.poll_control()
            if self.should_stop:
                break

    def log(
        self,
        it: int,
        stats: dict[str, Any],
        *,
        print_console: bool = True,
    ) -> None:
        """Record iteration metrics to TensorBoard, history.jsonl, status.json, and console."""
        self.current_iter = int(it)
        flat: dict[str, Any] = {}

        for k, v in stats.items():
            if isinstance(v, torch.Tensor):
                v = float(v.detach().mean().item()) if v.numel() > 0 else 0.0
            elif isinstance(v, (np.floating, np.integer)):
                v = float(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if np.isfinite(fv):
                    flat[str(k)] = fv
                    if self.writer is not None:
                        self.writer.add_scalar(str(k), fv, int(it))
            elif isinstance(v, (str, bool)):
                flat[str(k)] = v

        self.latest_metrics = flat
        for key in ("eval_score", "ep_return_mean", "mean_reward", "reward_mean", "return"):
            if key in flat and isinstance(flat[key], (int, float)):
                val = float(flat[key])
                if self.best_metric is None or val > self.best_metric:
                    self.best_metric = val
                break

        record = {"iter": int(it), "elapsed_s": round(self.elapsed_s, 3), **flat}
        hist_path = self.run_dir / "history.jsonl"
        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._write_status()

        if print_console:
            keys_pref = [
                "ep_return_mean",
                "mean_reward",
                "reward_mean",
                "policy_loss",
                "value_loss",
                "kl",
                "fps",
                "eval_score",
            ]
            shown = [
                f"{k}={flat[k]:.4g}" for k in keys_pref if k in flat and isinstance(flat[k], (int, float))
            ]
            if not shown:
                shown = [
                    f"{k}={v:.4g}"
                    for k, v in list(flat.items())[:6]
                    if isinstance(v, (int, float))
                ]
            tot_str = f"/{self.total_iters}" if self.total_iters > 0 else ""
            print(f"[iter {it}{tot_str} | {self.elapsed_s:6.1f}s] " + "  ".join(shown), flush=True)

    # ------------------------------------------------------------------
    # Atomic JSON & Checkpoint Save / Load
    # ------------------------------------------------------------------

    def write_json(self, rel_path: str | Path, data: Any) -> Path:
        p = Path(rel_path)
        if not p.is_absolute():
            p = self.run_dir / p
        _atomic_write_json(p, data)
        return p

    def save_checkpoint(
        self,
        model_or_algo: Any,
        name: str = "model_final.pt",
        *,
        algo: Any = None,
        env: Any = None,
        interface_schema: dict[str, Any] | None = None,
        model_meta: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        is_best: bool = False,
    ) -> Path:
        """Atomically save a self-describing checkpoint embedding schema, config, and git commit."""
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        policy_obj: Any = None
        algo_obj: Any = algo
        model_sd: dict[str, Any] = {}
        algo_sd: dict[str, Any] = {}
        policy_cfg: dict[str, Any] = dict(model_meta or {})

        if isinstance(model_or_algo, dict):
            if "policy_state_dict" in model_or_algo:
                model_sd = model_or_algo["policy_state_dict"]
                algo_sd = model_or_algo
                if not policy_cfg and isinstance(model_or_algo.get("policy_cfg"), dict):
                    policy_cfg = dict(model_or_algo["policy_cfg"])
            elif "model_state_dict" in model_or_algo:
                model_sd = model_or_algo["model_state_dict"]
                algo_sd = model_or_algo.get("algo_state_dict", {})
            else:
                model_sd = model_or_algo
        elif hasattr(model_or_algo, "policy") and hasattr(model_or_algo, "state_dict"):
            # PPO / Distiller object passed directly
            algo_obj = model_or_algo
            policy_obj = model_or_algo.policy
            algo_sd = model_or_algo.state_dict()
            model_sd = algo_sd.get("policy_state_dict", policy_obj.state_dict())
            if not policy_cfg and hasattr(policy_obj, "config_dict"):
                policy_cfg = dict(policy_obj.config_dict())
            elif not policy_cfg and isinstance(algo_sd.get("policy_cfg"), dict):
                policy_cfg = dict(algo_sd["policy_cfg"])
        elif hasattr(model_or_algo, "state_dict"):
            policy_obj = model_or_algo
            model_sd = model_or_algo.state_dict()
            if not policy_cfg and hasattr(policy_obj, "config_dict"):
                policy_cfg = dict(policy_obj.config_dict())

        if algo_obj is not None and not algo_sd and hasattr(algo_obj, "state_dict"):
            algo_sd = algo_obj.state_dict()

        if interface_schema is None and env is not None and hasattr(env, "get_interface_schema"):
            interface_schema = env.get_interface_schema()

        if interface_schema is not None:
            _atomic_write_json(self.run_dir / "interface_schema.json", interface_schema)

        # Move tensors to CPU for portable checkpoint files
        def _cpuize(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.detach().cpu()
            if isinstance(obj, dict):
                return {k: _cpuize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_cpuize(v) for v in obj]
            return obj

        cpu_model_sd = _cpuize(model_sd)
        curriculum_sd = (
            env.curriculum.state_dict()
            if (env is not None and getattr(env, "curriculum", None) is not None)
            else None
        )
        dr_sd = (
            env.dr_pipeline.state_dict()
            if (env is not None and getattr(env, "dr_pipeline", None) is not None)
            else None
        )
        payload = {
            "format_version": "v3.1",
            "run_id": self.run_id,
            "exp_id": self.exp_id,
            "robot": self.robot,
            "iter": int(self.current_iter),
            "saved_at": _utc_now_iso(),
            "model_state_dict": cpu_model_sd,
            "policy_state_dict": cpu_model_sd,
            "policy_cfg": policy_cfg,
            "model_meta": policy_cfg,
            "algo_state_dict": _cpuize(algo_sd),
            "interface_schema": interface_schema or {},
            "config": self.cfg_dict,
            "git_commit": self.git_commit,
            "curriculum_state_dict": curriculum_sd,
            "dr_state_dict": dr_sd,
            "extra": dict(extra or {}),
        }

        out_path = self.ckpt_dir / name
        tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
        torch.save(payload, str(tmp_path))
        os.replace(tmp_path, out_path)

        if is_best and name != "model_best.pt":
            best_path = self.ckpt_dir / "model_best.pt"
            tmp_best = best_path.with_suffix(f".tmp.{os.getpid()}")
            shutil.copy2(out_path, tmp_best)
            os.replace(tmp_best, best_path)

        return out_path

    def load_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        model: Any = None,
        algo: Any = None,
        dst_schema: dict[str, Any] | None = None,
        env: Any = None,
        transfer_mode: str = "auto",
        device: str | torch.device | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Load checkpoint, optionally applying name-based weight transfer and saving transfer_report.json."""
        p = Path(ckpt_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        map_loc = str(device or self.device)
        ckpt = torch.load(str(p), map_location=map_loc, weights_only=False)

        target_model = model
        if target_model is None and algo is not None and hasattr(algo, "policy"):
            target_model = algo.policy

        if dst_schema is None and env is not None and hasattr(env, "get_interface_schema"):
            dst_schema = env.get_interface_schema()

        transfer_report: dict[str, Any] | None = None
        if target_model is not None and transfer_mode != "none":
            src_schema = ckpt.get("interface_schema") or {}
            src_sd = ckpt.get("policy_state_dict") or ckpt.get("model_state_dict") or ckpt
            if dst_schema and src_schema:
                transfer_report = transfer_weights_by_name(
                    src_sd,
                    target_model,
                    src_schema,
                    dst_schema,
                    mode=transfer_mode,
                )
                transfer_report["src_ckpt"] = str(p)
                _atomic_write_json(self.run_dir / "transfer_report.json", transfer_report)
                # Load optimizer/scalar algo metadata only when strict compatible
                if (
                    algo is not None
                    and transfer_report.get("compatible_strict", False)
                    and isinstance(ckpt.get("algo_state_dict"), dict)
                    and hasattr(algo, "load_state_dict")
                ):
                    try:
                        algo.load_state_dict(ckpt["algo_state_dict"], load_optimizer=True)
                    except Exception:
                        pass
            else:
                if transfer_mode == "strict":
                    target_model.load_state_dict(src_sd, strict=True)
                else:
                    target_model.load_state_dict(src_sd, strict=False)

        if env is not None:
            if getattr(env, "curriculum", None) is not None and isinstance(ckpt.get("curriculum_state_dict"), dict):
                env.curriculum.load_state_dict(ckpt["curriculum_state_dict"], env=env)
            if getattr(env, "dr_pipeline", None) is not None and isinstance(ckpt.get("dr_state_dict"), dict):
                env.dr_pipeline.load_state_dict(ckpt["dr_state_dict"])

        return ckpt, transfer_report
