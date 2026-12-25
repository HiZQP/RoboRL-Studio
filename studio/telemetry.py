"""Hardware & worker telemetry (stdlib only: nvidia-smi, cgroup v2/v1 RAM, disk, worker state)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

from . import DATA_DIR, pid_alive, read_json, write_json_atomic

WORKER_CONFIG_PATH = DATA_DIR / "worker_config.json"
WORKER_STATE_PATH = DATA_DIR / "worker_state.json"

DEFAULT_WORKER_CONFIG: dict[str, Any] = {
    "max_concurrency": int(os.environ.get("RL_MAX_CONCURRENCY", "1")),
    "min_vram_mib": int(os.environ.get("RL_MIN_VRAM_MIB", "5500")),
    "min_ram_mib": int(os.environ.get("RL_MIN_RAM_MIB", "4500")),
    "stagger_sec": int(os.environ.get("RL_STAGGER_SEC", "20")),
}

_cache_lock = threading.Lock()
_cached_telemetry: dict[str, Any] | None = None
_cached_at: float = 0.0
_CACHE_TTL_SEC = 2.0


def _read_cgroup_memory() -> tuple[int | None, int | None]:
    """Return (limit_bytes, working_set_bytes) inside cgroup v2 or v1, else (None, None)."""
    v2_max = Path("/sys/fs/cgroup/memory.max")
    v2_cur = Path("/sys/fs/cgroup/memory.current")
    if v2_max.is_file() and v2_cur.is_file():
        try:
            raw_max = v2_max.read_text(encoding="ascii").strip()
            cur = int(v2_cur.read_text(encoding="ascii").strip())
            inactive_file = 0
            stat_path = Path("/sys/fs/cgroup/memory.stat")
            if stat_path.is_file():
                for line in stat_path.read_text(encoding="ascii").splitlines():
                    if line.startswith("inactive_file "):
                        inactive_file = int(line.split()[1])
                        break
            used = max(0, cur - inactive_file)
            limit = None if raw_max == "max" else int(raw_max)
            return limit, used
        except (OSError, ValueError):
            pass

    v1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if v1_max.is_file() and v1_cur.is_file():
        try:
            limit = int(v1_max.read_text(encoding="ascii").strip())
            used = int(v1_cur.read_text(encoding="ascii").strip())
            if limit >= (1 << 60):
                limit = None
            return limit, used
        except (OSError, ValueError):
            pass
    return None, None


def get_ram_stats() -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_mib": 0,
        "used_mib": 0,
        "free_mib": 0,
        "cgroup_limited": False,
    }
    if os.name != "posix":
        return out
    try:
        lines = Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
        info = {
            line.split(":")[0]: int(line.split()[1])
            for line in lines
            if line.endswith(" kB")
        }
        host_total = info["MemTotal"] // 1024
        host_avail = info.get("MemAvailable", info.get("MemFree", 0)) // 1024
        cg_limit, cg_used = _read_cgroup_memory()
        if cg_limit and (cg_limit // 1048576) < host_total:
            limit_mib = cg_limit // 1048576
            used_mib = (cg_used or 0) // 1048576
            free_mib = min(host_avail, max(0, limit_mib - used_mib))
            out.update(
                total_mib=limit_mib,
                used_mib=used_mib,
                free_mib=free_mib,
                host_total_mib=host_total,
                host_free_mib=host_avail,
                cgroup_limited=True,
            )
        else:
            out.update(
                total_mib=host_total,
                used_mib=max(0, host_total - host_avail),
                free_mib=host_avail,
                host_total_mib=host_total,
                host_free_mib=host_avail,
                cgroup_limited=False,
            )
    except (OSError, ValueError, KeyError):
        pass
    return out


def get_gpu_stats() -> dict[str, Any]:
    out: dict[str, Any] = {
        "available": False,
        "name": "Unavailable",
        "util": 0,
        "vram_used_mib": 0,
        "vram_total_mib": 0,
        "vram_free_mib": 0,
        "temp_c": None,
        "power_w": None,
        "power_limit_w": None,
        "pstate": None,
    }
    cmd = shutil.which("nvidia-smi")
    if not cmd:
        return out
    try:
        proc = subprocess.run(
            [
                cmd,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pstate",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=True,
        )
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        used = int(float(parts[2]))
        total = int(float(parts[3]))
        out.update(
            available=True,
            name=parts[0],
            util=int(float(parts[1])),
            vram_used_mib=used,
            vram_total_mib=total,
            vram_free_mib=max(0, total - used),
        )
        if len(parts) >= 8:
            try:
                out["temp_c"] = int(float(parts[4]))
            except ValueError:
                pass
            try:
                out["power_w"] = round(float(parts[5]), 1)
            except ValueError:
                pass
            try:
                out["power_limit_w"] = round(float(parts[6]), 1)
            except ValueError:
                pass
            out["pstate"] = parts[7]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return out


def get_disk_stats(path: Path | None = None) -> dict[str, Any]:
    target = path or DATA_DIR
    try:
        if not target.exists():
            target = target.parent
        usage = shutil.disk_usage(str(target))
        gib = 1024 ** 3
        total_gb = round(usage.total / gib, 1)
        used_gb = round(usage.used / gib, 1)
        free_gb = round(usage.free / gib, 1)
        free_pct = round(100.0 * usage.free / usage.total, 1) if usage.total else 0.0
        return {
            "path": str(target),
            "total_gb": total_gb,
            "used_gb": used_gb,
            "free_gb": free_gb,
            "free_pct": free_pct,
        }
    except OSError:
        return {"path": str(target), "total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "free_pct": 0.0}


def get_worker_config() -> dict[str, Any]:
    cfg = dict(DEFAULT_WORKER_CONFIG)
    raw = read_json(WORKER_CONFIG_PATH, {})
    if isinstance(raw, dict):
        if "max_concurrency" in raw:
            try:
                cfg["max_concurrency"] = max(1, min(2, int(raw["max_concurrency"])))
            except (TypeError, ValueError):
                pass
        for key, lo, hi in (
            ("min_vram_mib", 1024, 15000),
            ("min_ram_mib", 1024, 22000),
            ("stagger_sec", 0, 120),
        ):
            if key in raw:
                try:
                    cfg[key] = max(lo, min(hi, int(raw[key])))
                except (TypeError, ValueError):
                    pass
    return cfg


def save_worker_config(patch: dict[str, Any]) -> dict[str, Any]:
    cfg = get_worker_config()
    if "max_concurrency" in patch:
        cfg["max_concurrency"] = max(1, min(2, int(patch["max_concurrency"])))
    if "min_vram_mib" in patch:
        cfg["min_vram_mib"] = max(1024, min(15000, int(patch["min_vram_mib"])))
    if "min_ram_mib" in patch:
        cfg["min_ram_mib"] = max(1024, min(22000, int(patch["min_ram_mib"])))
    if "stagger_sec" in patch:
        cfg["stagger_sec"] = max(0, min(120, int(patch["stagger_sec"])))
    write_json_atomic(WORKER_CONFIG_PATH, cfg)
    return cfg


def get_worker_status() -> dict[str, Any]:
    cfg = get_worker_config()
    st = read_json(WORKER_STATE_PATH, {})
    if not isinstance(st, dict):
        st = {}
    pid = st.get("pid")
    start_ts = st.get("proc_start")
    alive = pid_alive(pid, start_ts) if pid else False
    updated_at = st.get("updated_at")
    if alive and updated_at and (time.time() - float(updated_at)) > 30.0:
        alive = False
    return {
        "alive": alive,
        "pid": pid if alive else None,
        "max_concurrency": cfg["max_concurrency"],
        "min_vram_mib": cfg["min_vram_mib"],
        "min_ram_mib": cfg["min_ram_mib"],
        "stagger_sec": cfg["stagger_sec"],
        "active_slots": int(st.get("active_slots", 0)) if alive else 0,
        "active_run_ids": list(st.get("active_run_ids", [])) if alive else [],
        "gate_reason": st.get("gate_reason", "idle") if alive else "worker_offline",
        "updated_at": updated_at,
    }


def collect_telemetry(fresh: bool = False) -> dict[str, Any]:
    global _cached_telemetry, _cached_at
    with _cache_lock:
        now = time.time()
        if not fresh and _cached_telemetry is not None and (now - _cached_at) < _CACHE_TTL_SEC:
            return _cached_telemetry
        gpu = get_gpu_stats()
        ram = get_ram_stats()
        disk = get_disk_stats()
        data = {
            "time": now,
            "gpu": gpu,
            "ram": ram,
            "disk": disk,
            # Flat convenience aliases for CLI / compact consumers
            "gpu_name": gpu["name"],
            "gpu_util": gpu["util"],
            "vram_used_mb": gpu["vram_used_mib"],
            "vram_total_mb": gpu["vram_total_mib"],
            "vram_free_mb": gpu["vram_free_mib"],
            "gpu_temp": gpu["temp_c"],
            "gpu_power_w": gpu["power_w"],
            "gpu_power_limit_w": gpu["power_limit_w"],
            "ram_used_mb": ram["used_mib"],
            "ram_total_mb": ram["total_mib"],
            "ram_free_mb": ram["free_mib"],
            "disk_free_gb": disk["free_gb"],
            "disk_total_gb": disk["total_gb"],
        }
        _cached_telemetry = data
        _cached_at = now
        return data
