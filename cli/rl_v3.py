#!/usr/bin/env python3
"""URDT (Universal Robot Development & Training Platform) Local CLI client (zero third-party dependencies).

Talks directly over HTTP to the URDT host gateway (default http://localhost:18092/api/..., override via RL_V3_URL or --url).
Examples:
  python rl_v3.py status
  python rl_v3.py list
  python rl_v3.py courses list
  python rl_v3.py courses create my_course --mode derive --source wheel_biped_pd
  python rl_v3.py smoke wheel_biped_pd
  python rl_v3.py run wheel_biped_pd --set num_envs=256 --set algo.lr=2e-4 --tag exp1
  python rl_v3.py sweep wheel_biped_pd --axis algo.lr=1e-4,3e-4
  python rl_v3.py jobs
  python rl_v3.py logs <run> -f
  python rl_v3.py control <run> pause
  python rl_v3.py delete-run <run> --yes
  python rl_v3.py eval <run>
  python rl_v3.py sim2sim <run> --duration 4.0
  python rl_v3.py export <run> --format bundle --out outputs/
  python rl_v3.py diff <runA> <runB> [--file config_resolved.yaml] [--raw]
  python rl_v3.py viewer --start --mode policy --run <run>
  python rl_v3.py open panel
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_URL = os.environ.get("RL_V3_URL", "http://localhost:18092").rstrip("/")
WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = WORKSPACE_ROOT / "outputs"

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?((\d+\.\d*|\.\d+)([eE][+-]?\d+)?|\d+[eE][+-]?\d+)$")


# ---------------------------------------------------------------------------
# HTTP & parsing helpers
# ---------------------------------------------------------------------------

def _parse_scalar(raw: str):
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def _parse_overrides(pairs: list[str] | None) -> dict:
    out: dict = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"Expected --set key=value, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty key in {item!r}")
        out[k] = _parse_scalar(v)
    return out


def _parse_axes(specs: list[str] | None) -> dict[str, list]:
    axes: dict[str, list] = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"Expected --axis key=v1,v2,..., got {spec!r}")
        k, raw = spec.split("=", 1)
        k = k.strip()
        raw = raw.strip()
        if not k:
            raise ValueError(f"Empty axis key in {spec!r}")
        if raw.startswith("[") and raw.endswith("]"):
            vals = json.loads(raw)
            if not isinstance(vals, list) or not vals:
                raise ValueError(f"Axis {k!r} must be a non-empty JSON list")
            axes[k] = vals
        else:
            vals = [_parse_scalar(x) for x in raw.split(",") if x.strip() != ""]
            if not vals:
                raise ValueError(f"Axis {k!r} has no values")
            axes[k] = vals
    return axes


class StudioClient:
    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        payload: dict | None = None,
        timeout: float | None = None,
    ) -> dict:
        url = f"{self.base_url}{path}"
        if params:
            clean = {k: v for k, v in params.items() if v is not None and v != ""}
            if clean:
                url = f"{url}?{urllib.parse.urlencode(clean)}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(body)
                msg = detail.get("error") or detail.get("message") or body
            except Exception:
                msg = body
            raise RuntimeError(f"HTTP {exc.code} {method} {path}: {msg}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach URDT server at {self.base_url} ({exc.reason}). "
                f"Ensure gateway.py and studio.service are running."
            ) from None

    def download_bytes(self, path_or_url: str, timeout: float = 180.0) -> tuple[bytes, str]:
        url = path_or_url if path_or_url.startswith(("http://", "https://")) else f"{self.base_url}{path_or_url}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                cd = resp.headers.get("Content-Disposition", "")
                fname = ""
                if "filename=" in cd:
                    fname = cd.split("filename=", 1)[1].strip().strip('"')
                if not fname:
                    fname = Path(urllib.parse.urlparse(url).path).name or "export_artifact"
                return resp.read(), fname
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} downloading {url}: {body}") from None

    def resolve_run_id(self, prefix: str | None, *, prefer_active: bool = False) -> str:
        res = self.request_json("GET", "/api/runs", params={"limit": 200})
        runs = res.get("runs") if isinstance(res, dict) else res
        runs = runs or []
        if not runs:
            raise RuntimeError("No runs found on server.")
        if not prefix:
            if prefer_active:
                for r in runs:
                    if r.get("phase") in ("running", "queued"):
                        return r["id"]
            return runs[0]["id"]
        q = prefix.strip().lower()
        exact = [r["id"] for r in runs if str(r.get("id", "")).lower() == q]
        if exact:
            return exact[0]
        matches = [r["id"] for r in runs if str(r.get("id", "")).lower().startswith(q)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise RuntimeError(f"Ambiguous run prefix {prefix!r}; matches: {', '.join(matches[:5])}")
        # Also allow matching by tag
        tag_matches = [r["id"] for r in runs if str(r.get("tag") or "").lower() == q]
        if len(tag_matches) == 1:
            return tag_matches[0]
        raise RuntimeError(f"Run not found: {prefix!r}")


def _fmt_ts(ts) -> str:
    if not ts:
        return "-"
    try:
        return time.strftime("%m-%d %H:%M:%S", time.localtime(float(ts)))
    except Exception:
        return str(ts)


def _dump_json(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def _format_robot_summary(robot: dict | None) -> str:
    if not isinstance(robot, dict) or not robot:
        return ""
    name = robot.get("name") or "unknown"
    title = robot.get("title") or ""
    dof = robot.get("dof")
    groups = robot.get("joint_groups") or []
    grp_str = ", ".join(f"{g.get('name')}:{len(g.get('joint_names') or [])}" for g in groups if isinstance(g, dict))
    hz = robot.get("control_hz")
    parts = [name]
    if title and title != name:
        parts.append(title)
    if dof is not None:
        parts.append(f"{dof}-DOF" + (f" ({grp_str})" if grp_str else ""))
    if hz:
        parts.append(f"{hz:g} Hz")
    return " | ".join(parts)


def cmd_status(client: StudioClient, args: argparse.Namespace) -> None:
    st = client.request_json("GET", "/api/state")
    if args.json:
        _dump_json(st)
        return

    robot = st.get("robot") or {}
    tel = st.get("telemetry") or {}
    worker = st.get("worker") or {}
    viewer = st.get("viewer") or {}
    services = st.get("services") or {}
    exps = st.get("experiments") or []
    runs = st.get("runs") or []
    models = st.get("models") or []

    print(f"=== RL-Lab v3 Studio ({client.base_url}) ===")
    robot_line = _format_robot_summary(robot)
    if robot_line:
        print(f"Robot     : {robot_line}")
    gpu_name = tel.get("gpu_name") or "GPU"
    if tel.get("vram_total_mb") is not None or tel.get("vram_total") is not None:
        v_used = tel.get("vram_used_mb", tel.get("vram_used", tel.get("vram", "?")))
        v_tot = tel.get("vram_total_mb", tel.get("vram_total", "?"))
        g_util = tel.get("gpu_util", tel.get("gpu", "?"))
        g_temp = tel.get("gpu_temp", tel.get("temp_c"))
        g_pwr = tel.get("gpu_power_w", tel.get("power_w"))
        g_plim = tel.get("gpu_power_limit_w", tel.get("power_limit_w"))
        extras = []
        if g_temp is not None:
            extras.append(f"{g_temp}°C")
        if g_pwr is not None:
            extras.append(f"{g_pwr}/{g_plim}W" if g_plim else f"{g_pwr}W")
        extra_s = (" | " + " | ".join(extras)) if extras else ""
        print(f"GPU       : {gpu_name} | Util {g_util}% | VRAM {v_used}/{v_tot} MiB{extra_s}")

    ram_used = tel.get("ram_used_mb", tel.get("memory_used_mb"))
    ram_tot = tel.get("ram_total_mb", tel.get("memory_total_mb"))
    if ram_tot:
        print(f"RAM       : {float(ram_used or 0) / 1024:.2f} / {float(ram_tot) / 1024:.1f} GiB")

    disk_gb = tel.get("disk_free_gb")
    if disk_gb is not None:
        print(f"Disk Free : {float(disk_gb):.1f} GiB")

    print(
        f"Worker    : active={worker.get('active_slots', 0)}/{worker.get('max_concurrency', 1)}"
        + (f" | gate={worker.get('gate_reason')}" if worker.get("gate_reason") else "")
    )
    vnc_tag = f" | vnc_ready={viewer.get('vnc_ready')}" if "vnc_ready" in viewer else ""
    print(
        f"Viewer    : {viewer.get('state', 'off')}{vnc_tag}"
        + (f" ({viewer.get('mode')} / {viewer.get('exp_id')})" if viewer.get("active") else "")
    )
    if services:
        svc_str = ", ".join(
            f"{k}={'up' if (v is True or (isinstance(v, dict) and v.get('up'))) else 'down'}"
            for k, v in services.items()
        )
        print(f"Services  : {svc_str}")
    print(f"Web UI    : {client.base_url}/")

    if exps:
        print(f"\n--- Courses ({len(exps)}) ---")
        for e in exps:
            custom = " [custom-loop]" if e.get("has_custom_train") else ""
            print(f"  {str(e.get('id', '')):<32}  {e.get('title', '')}{custom}")

    print(f"\n--- Recent Runs ({len(runs)}) ---")
    if not runs:
        print("  (none)")
    for r in runs[:8]:
        score = f"score={r['eval_score']:.1f}" if r.get("eval_score") is not None else ""
        tag = f"[{r['tag']}]" if r.get("tag") else ""
        print(
            f"  {str(r.get('id', '')):<34}  {str(r.get('phase', '')):<10}  "
            f"{str(r.get('mode', '')):<6}  {str(r.get('exp_id', '')):<30}  {score:<11} {tag}"
        )

    print(f"\n--- Models ({len(models)}) ---")
    if not models:
        print("  (none)")
    for m in models[:8]:
        star = "*" if m.get("starred") else " "
        lbl = f"({m['label']}) " if m.get("label") else ""
        score = f"score={m['eval_score']:.1f}" if m.get("eval_score") is not None else ""
        print(
            f"  {star} {str(m.get('run_id', '')):<32} / {str(m.get('ckpt_name', '')):<16}  "
            f"{str(m.get('exp_id', '')):<28}  {lbl}{score}"
        )


def cmd_list(client: StudioClient, args: argparse.Namespace) -> None:
    params = {}
    if args.refresh:
        params["refresh"] = "1"
    res = client.request_json("GET", "/api/experiments", params=params)
    if args.json:
        _dump_json(res)
        return
    robot = res.get("robot") or {}
    exps = res.get("experiments") or []
    if args.schema:
        match = next((e for e in exps if e.get("id") == args.schema), None)
        if not match:
            raise RuntimeError(f"Experiment not found: {args.schema!r}")
        print(f"=== Schema: {match['id']} ({robot.get('name') or match.get('robot') or 'active'}) ===")
        for f in match.get("schema") or []:
            choices = f" choices={f['choices']}" if f.get("choices") else ""
            print(
                f"  [{f.get('group', 'general'):<10}] {f.get('path', ''):<30} "
                f"{f.get('type', ''):<12} default={f.get('default')!r}{choices}"
            )
        return

    robot_line = _format_robot_summary(robot)
    if robot_line:
        print(f"=== Active Robot: {robot_line} ===")
        if robot.get("spec_path"):
            print(f"Spec : {robot['spec_path']}")
        print()
    print(f"--- Courses ({len(exps)}) ---")
    for e in exps:
        custom = " [custom-loop]" if e.get("has_custom_train") else ""
        print(f"  {e.get('id', ''):<32}  {e.get('title', '')}{custom}")
        if e.get("description"):
            print(f"      {e['description']}")


def _confirm_action(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        raise RuntimeError(f"Confirmation required ({prompt}). Re-run with --yes.")
    ans = input(f"{prompt} [y/N]: ").strip().lower()
    return ans in ("y", "yes")


def cmd_courses(client: StudioClient, args: argparse.Namespace) -> None:
    sub = args.courses_cmd
    if sub == "list":
        res = client.request_json("GET", "/api/courses")
        if args.json:
            _dump_json(res)
            return
        robot = res.get("robot") or "active"
        courses = res.get("courses") or []
        print(f"=== Courses ({len(courses)}) | robot={robot} ===")
        if not courses:
            print("  (none)")
            return
        print(f"  {'COURSE_ID':<32} {'TEMPLATE':<14} {'ENVS/ITERS':<12} {'RUNS':<5} {'BEST':<7} {'DEL':<4} TITLE")
        for c in courses:
            tpl = c.get("template_kind") or ("custom_loop" if c.get("has_custom_loop") else "standard")
            ei = f"{c.get('num_envs', '-')}/{c.get('total_iters', '-')}"
            best = f"{float(c['best_score']):.1f}" if c.get("best_score") is not None else "-"
            can_del = "yes" if c.get("deletable") else "no"
            print(
                f"  {str(c.get('id', '')):<32} {str(tpl):<14} {ei:<12} "
                f"{str(c.get('run_count', 0)):<5} {best:<7} {can_del:<4} {c.get('title') or ''}"
            )
        return

    if sub == "create":
        if args.mode == "derive" and not args.source:
            raise RuntimeError("--source <course_id> is required when --mode derive")
        payload: dict = {
            "course_id": args.course_id,
            "mode": args.mode,
            "enable_dr": bool(args.dr),
            "enable_curriculum": bool(args.curriculum),
            "control_mode": args.control,
        }
        if args.source:
            payload["source_id"] = args.source
        if args.title:
            payload["title"] = args.title
        if args.description:
            payload["description"] = args.description
        res = client.request_json("POST", "/api/courses/create", payload=payload, timeout=60.0)
        if args.json:
            _dump_json(res)
            return
        cid = res.get("course_id") or res.get("id") or args.course_id
        rel = res.get("rel_path") or res.get("file_path") or f"experiments/{cid}.py"
        print(f"Course created: {cid} ({args.mode}) -> {rel}")
        return

    if sub == "delete":
        if not _confirm_action(f"Delete course '{args.course_id}'?", args.yes):
            print("Aborted.")
            return
        res = client.request_json("POST", "/api/courses/delete", payload={"course_id": args.course_id})
        if args.json:
            _dump_json(res)
            return
        print(f"Course deleted: {args.course_id}")
        return

    raise RuntimeError(f"Unknown courses subcommand: {sub!r}")


def _resolve_from_run(client: StudioClient, from_arg: str | None) -> str | None:
    if not from_arg:
        return None
    # Allow passing a full checkpoint path directly, otherwise resolve run ID prefix
    if "/" in from_arg or from_arg.endswith(".pt"):
        return from_arg
    return client.resolve_run_id(from_arg)


def cmd_smoke(client: StudioClient, args: argparse.Namespace) -> None:
    overrides = _parse_overrides(args.set)
    payload: dict = {"exp_id": args.exp, "overrides": overrides}
    if args.from_run:
        from_val = _resolve_from_run(client, args.from_run)
        if from_val and ("/" in from_val or from_val.endswith(".pt")):
            payload["from_ckpt"] = from_val
        else:
            payload["from_run"] = from_val
    if args.ckpt:
        payload["ckpt"] = args.ckpt
    if args.transfer:
        payload["transfer_mode"] = args.transfer
    if args.tag:
        payload["tag"] = args.tag

    res = client.request_json("POST", "/api/smoke", payload=payload)
    if args.json and not args.wait:
        _dump_json(res)
        return
    run_id = res.get("run_id") or (res.get("run") or {}).get("id")
    print(f"Smoke queued: run_id={run_id} | exp={args.exp}")
    if args.wait and run_id:
        _follow_run(client, run_id, show_smoke=True)


def cmd_run(client: StudioClient, args: argparse.Namespace) -> None:
    overrides = _parse_overrides(args.set)
    payload: dict = {
        "exp_id": args.exp,
        "overrides": overrides,
        "transfer_mode": args.transfer,
        "gui": bool(args.gui),
        "eval_after": bool(args.eval_after),
        "record_video": bool(args.record_video),
    }
    if args.from_run:
        from_val = _resolve_from_run(client, args.from_run)
        if from_val and ("/" in from_val or from_val.endswith(".pt")):
            payload["from_ckpt"] = from_val
        else:
            payload["from_run"] = from_val
    if args.ckpt:
        payload["ckpt"] = args.ckpt
    if args.tag:
        payload["tag"] = args.tag

    if args.preview_transfer:
        prev = client.request_json("POST", "/api/transfer_preview", payload=payload)
        _dump_json(prev)
        return

    res = client.request_json("POST", "/api/run", payload=payload)
    if args.json:
        _dump_json(res)
        return
    run_id = res.get("run_id") or (res.get("run") or {}).get("id")
    print(f"Run queued: run_id={run_id} | exp={args.exp} | transfer={args.transfer}")
    if args.wait and run_id:
        _follow_run(client, run_id)


def cmd_sweep(client: StudioClient, args: argparse.Namespace) -> None:
    overrides = _parse_overrides(args.set)
    axes = _parse_axes(args.axis)
    if not axes:
        raise RuntimeError("Sweep requires at least one --axis key=v1,v2,...")

    keys = list(axes.keys())
    total = 1
    for vals in axes.values():
        total *= len(vals)

    if args.dry_run:
        print(f"Dry-run sweep for {args.exp}: {total} cases")
        for idx, combo in enumerate(itertools.product(*(axes[k] for k in keys)), 1):
            case = dict(overrides)
            case.update(zip(keys, combo))
            print(f"  [{idx}] {json.dumps(case, ensure_ascii=False)}")
        return

    payload: dict = {
        "exp_id": args.exp,
        "overrides": overrides,
        "axes": axes,
        "transfer_mode": args.transfer,
        "eval_after": bool(args.eval_after),
        "record_video": bool(args.record_video),
    }
    if args.from_run:
        from_val = _resolve_from_run(client, args.from_run)
        if from_val and ("/" in from_val or from_val.endswith(".pt")):
            payload["from_ckpt"] = from_val
        else:
            payload["from_run"] = from_val
    if args.ckpt:
        payload["ckpt"] = args.ckpt
    if args.tag:
        payload["tag"] = args.tag
    if args.note:
        payload["note"] = args.note

    res = client.request_json("POST", "/api/sweep", payload=payload)
    if args.json:
        _dump_json(res)
        return
    sweep_id = res.get("sweep_id")
    run_ids = res.get("run_ids") or [r.get("id") for r in (res.get("runs") or [])]
    print(f"Sweep queued: sweep_id={sweep_id} | exp={args.exp} | cases={len(run_ids)}")
    for rid in run_ids:
        print(f"  - {rid}")


def cmd_jobs(client: StudioClient, args: argparse.Namespace) -> None:
    res = client.request_json(
        "GET",
        "/api/runs",
        params={
            "phase": args.phase,
            "mode": args.mode,
            "sweep_id": args.sweep,
            "limit": args.limit,
        },
    )
    if args.json:
        _dump_json(res)
        return
    runs = res.get("runs") if isinstance(res, dict) else res
    runs = runs or []
    print(f"=== Jobs ({len(runs)}) ===")
    print(f"  {'RUN_ID':<34} {'PHASE':<10} {'MODE':<6} {'EXPERIMENT':<30} {'SCORE':<8} {'UPDATED':<14} TAG")
    for r in runs:
        score = f"{r['eval_score']:.1f}" if r.get("eval_score") is not None else "-"
        print(
            f"  {str(r.get('id', '')):<34} {str(r.get('phase', '')):<10} "
            f"{str(r.get('mode', '')):<6} {str(r.get('exp_id', '')):<30} "
            f"{score:<8} {_fmt_ts(r.get('updated_at')):<14} {r.get('tag') or ''}"
        )


def _follow_run(client: StudioClient, run_id: str, *, show_smoke: bool = False, tail: int = 32000) -> None:
    last_printed = ""
    terminal = {"completed", "succeeded", "done", "failed", "stopped", "canceled", "cancelled", "error"}
    while True:
        detail = client.request_json("GET", f"/api/runs/{run_id}", params={"log_tail": tail})
        run = detail.get("run") or {}
        phase = str(run.get("phase") or detail.get("phase") or "unknown").lower()
        console = detail.get("console_tail") or ""
        if console:
            if last_printed and console.startswith(last_printed):
                delta = console[len(last_printed):]
            elif last_printed and last_printed in console:
                idx = console.rfind(last_printed)
                delta = console[idx + len(last_printed):]
            else:
                delta = console if console != last_printed else ""
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
            last_printed = console

        if phase in terminal:
            print(f"\n[run {run_id} finished: phase={phase}]")
            if show_smoke and detail.get("smoke_report"):
                print("=== Smoke Report ===")
                _dump_json(detail["smoke_report"])
            if detail.get("eval"):
                print("=== Eval Summary ===")
                _dump_json(detail["eval"])
            return
        time.sleep(2.0)


def cmd_logs(client: StudioClient, args: argparse.Namespace) -> None:
    run_id = client.resolve_run_id(args.run, prefer_active=True)
    if args.follow:
        _follow_run(client, run_id, tail=args.tail)
        return
    detail = client.request_json("GET", f"/api/runs/{run_id}", params={"log_tail": args.tail})
    if args.json:
        _dump_json(detail)
        return
    run = detail.get("run") or {}
    st = detail.get("status") or {}
    print(f"=== {run_id} | {run.get('exp_id')} | phase={run.get('phase')} | mode={run.get('mode')} ===")
    if st:
        it = st.get("iter", st.get("iteration"))
        tot = st.get("total_iters", st.get("total_iterations"))
        ret = st.get("mean_return", st.get("mean_reward"))
        fps = st.get("fps", st.get("steps_per_sec"))
        print(f"Progress: iter={it}/{tot} | mean_return={ret} | fps={fps}")
    console = detail.get("console_tail") or ""
    print(console if console else "(no console output yet)")


def cmd_control(client: StudioClient, args: argparse.Namespace) -> None:
    valid_actions = {"pause", "resume", "save_stop", "stop", "cancel"}
    run_arg = args.run
    action = args.action
    # Allow shorthand `rl_v3.py control pause` (acts on active run)
    if action is None and run_arg in valid_actions:
        action = run_arg
        run_arg = None
    if action not in valid_actions:
        raise RuntimeError(f"Invalid control action {action!r}; choose from {sorted(valid_actions)}")
    run_id = client.resolve_run_id(run_arg, prefer_active=True)
    res = client.request_json("POST", f"/api/runs/{run_id}/control", payload={"action": action})
    if args.json:
        _dump_json(res)
        return
    print(f"Control [{action}] sent to {run_id}: {json.dumps(res, ensure_ascii=False)}")


def cmd_eval(client: StudioClient, args: argparse.Namespace) -> None:
    run_id = client.resolve_run_id(args.run)
    payload: dict = {
        "record_video": not args.no_video,
        "sim2sim": bool(args.sim2sim),
    }
    if args.ckpt:
        payload["ckpt"] = args.ckpt
    if args.exp:
        payload["exp_id"] = args.exp
    res = client.request_json("POST", f"/api/runs/{run_id}/eval", payload=payload)
    if args.json:
        _dump_json(res)
        return
    print(f"Eval queued for {run_id}: {json.dumps(res, ensure_ascii=False)}")


def cmd_delete_run(client: StudioClient, args: argparse.Namespace) -> None:
    run_id = client.resolve_run_id(args.run)
    if not _confirm_action(f"Delete run '{run_id}' and its artifacts?", args.yes):
        print("Aborted.")
        return
    try:
        res = client.request_json("DELETE", f"/api/runs/{run_id}")
    except RuntimeError as exc:
        if "HTTP 405" in str(exc):
            res = client.request_json("POST", f"/api/runs/{run_id}/delete", payload={})
        else:
            raise
    if args.json:
        _dump_json(res)
        return
    print(f"Deleted run: {res.get('deleted') or run_id}")


def cmd_sim2sim(client: StudioClient, args: argparse.Namespace) -> None:
    run_id = client.resolve_run_id(args.run)
    payload: dict = {
        "run_id": run_id,
        "duration": float(args.duration),
        "force": bool(args.force),
    }
    if args.ckpt:
        payload["ckpt_name"] = args.ckpt
    if not args.json:
        print(f"Running MuJoCo Sim2Sim for {run_id} (duration={args.duration}s)...")
    res = client.request_json("POST", "/api/sim2sim", payload=payload, timeout=180.0)
    if args.json:
        _dump_json(res)
        return

    rep = res.get("report") if isinstance(res.get("report"), dict) else res
    parity_err = rep.get("parity_max_abs_err")
    if parity_err is None and isinstance(rep.get("parity"), dict):
        parity_err = rep["parity"].get("max_abs_err")
    surv = rep.get("survival_rate")
    tilt = rep.get("mean_tilt_rad")
    steps = rep.get("steps", rep.get("steps_completed"))
    dur = rep.get("duration_s", rep.get("sim_duration_s", args.duration))
    cached = bool(res.get("cached"))
    reused = bool(res.get("reused_bundle") or rep.get("reused_bundle"))
    status_tags = []
    if cached:
        status_tags.append("cached")
    if reused:
        status_tags.append("reused_bundle")
    tag_s = ", ".join(status_tags) if status_tags else "fresh"

    print(f"=== MuJoCo Sim2Sim: {run_id} ({res.get('ckpt_name') or args.ckpt or 'auto'}) ===")
    if rep.get("engine") or rep.get("robot"):
        print(f"Engine      : {rep.get('engine', 'mujoco')} | robot={rep.get('robot', '-')}")
    print(f"ONNX Parity : max_abs_err={parity_err:.3e}" if isinstance(parity_err, (int, float)) else f"ONNX Parity : {parity_err}")
    print(f"Survival    : {float(surv) * 100:.1f}%" if isinstance(surv, (int, float)) else f"Survival    : {surv}")
    if isinstance(tilt, (int, float)):
        print(f"Mean Tilt   : {tilt:.4f} rad")
    print(f"Rollout     : {steps} steps / {dur} s")
    print(f"Cache       : {tag_s}")
    vurl = res.get("video_url")
    if vurl:
        full_vurl = vurl if vurl.startswith(("http://", "https://")) else f"{client.base_url}{vurl}"
        print(f"Video URL   : {full_vurl}")
    elif isinstance(rep.get("video"), dict) and rep["video"].get("path"):
        print(f"Video Path  : {rep['video']['path']}")


def _extract_sdk_paths(res: dict, report: dict) -> list[str]:
    names: list[str] = []
    raw = report.get("sdk_files") or res.get("sdk_files") or []
    for item in raw:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            n = item.get("rel_path") or item.get("path") or item.get("name")
            if n:
                names.append(str(n))
    return names


def cmd_export(client: StudioClient, args: argparse.Namespace) -> None:
    run_id = client.resolve_run_id(args.run)
    payload: dict = {
        "run_id": run_id,
        "format": args.format,
        "verify": not args.no_verify,
        "force": bool(args.force),
    }
    if args.ckpt:
        payload["ckpt_name"] = args.ckpt
    if not args.json:
        print(f"Exporting {run_id} ({args.format}) on server...")
    res = client.request_json("POST", "/api/export", payload=payload, timeout=180.0)
    if args.json:
        _dump_json(res)
        return

    report = res.get("report") if isinstance(res.get("report"), dict) else {}
    verif = report.get("verification") if isinstance(report.get("verification"), dict) else {}
    sdk_ver = res.get("sdk_version") or report.get("sdk_version")
    onnx_err = verif.get("onnx_max_abs_err", report.get("onnx_max_abs_err", report.get("max_abs_err")))
    ts_err = verif.get("torchscript_max_abs_err", report.get("ts_max_abs_err"))
    sdk_paths = _extract_sdk_paths(res, report)
    py_cnt = sum(1 for p in sdk_paths if p.startswith("python/"))
    cpp_cnt = sum(1 for p in sdk_paths if p.startswith("cpp/"))
    cached = bool(res.get("cached"))

    print(f"=== Export Summary: {run_id} ({res.get('ckpt_name') or args.ckpt or 'auto'}, {args.format}) ===")
    if sdk_ver:
        print(f"SDK Version : v{sdk_ver}")
    parity_parts = []
    if isinstance(onnx_err, (int, float)):
        parity_parts.append(f"ONNX={onnx_err:.3e}")
    if isinstance(ts_err, (int, float)):
        parity_parts.append(f"TorchScript={ts_err:.3e}")
    if parity_parts:
        print(f"Parity Err  : {', '.join(parity_parts)}")
    if sdk_paths:
        print(f"SDK Files   : {len(sdk_paths)} total (python/: {py_cnt}, cpp/: {cpp_cnt})")
    print(f"Cache       : {'cached' if cached else 'fresh'}")

    dl_url = res.get("download_url")
    if dl_url and not args.no_download:
        data, fname = client.download_bytes(dl_url)
        out_dir = Path(args.out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / fname
        dest.write_bytes(data)
        print(f"Downloaded  : {dest} ({len(data) / 1024:.1f} KiB)")
    elif dl_url:
        full_url = dl_url if dl_url.startswith(("http://", "https://")) else f"{client.base_url}{dl_url}"
        print(f"Download URL: {full_url}")


_BINARY_NOISE_EXTS = (".usd", ".usdc", ".stl", ".obj", ".dae", ".png", ".jpg", ".jpeg", ".mp4", ".zip", ".pt", ".onnx", ".ts")
_STATUS_BADGE = {"added": "A", "modified": "M", "deleted": "D"}


def _match_diff_file(path: str, selector: str) -> bool:
    q = selector.strip().replace("\\", "/")
    p = path.replace("\\", "/")
    return p == q or p.endswith("/" + q) or q in p


def cmd_diff(client: StudioClient, args: argparse.Namespace) -> None:
    run_a = client.resolve_run_id(args.run_a)
    run_b = client.resolve_run_id(args.run_b)
    res = client.request_json("GET", f"/api/runs/{run_a}/diff", params={"other": run_b})
    if args.json:
        _dump_json(res)
        return

    fd = res.get("file_diff") if isinstance(res.get("file_diff"), dict) else None
    if fd is None and isinstance(res.get("files"), list):
        fd = res

    if fd is None:
        # Backwards fallback for older server without file_diff
        print(f"=== Diff: {run_a}  vs  {run_b} ===")
        print(res.get("config_diff") or "(no diff)")
        return

    raw_files = fd.get("files") or []
    files = [f for f in raw_files if not str(f.get("path", "")).lower().endswith(_BINARY_NOISE_EXTS)]
    summary = fd.get("file_summary") or {
        "total_files": len(files),
        "added": sum(1 for f in files if f.get("status") == "added"),
        "modified": sum(1 for f in files if f.get("status") == "modified"),
        "deleted": sum(1 for f in files if f.get("status") == "deleted"),
        "total_additions": sum(int(f.get("additions") or 0) for f in files),
        "total_deletions": sum(int(f.get("deletions") or 0) for f in files),
    }

    if args.file:
        selected = [f for f in files if _match_diff_file(str(f.get("path", "")), args.file)]
        if not selected:
            avail = ", ".join(str(f.get("path")) for f in files[:10]) or "(none)"
            raise RuntimeError(f"No differing file matching {args.file!r}. Differing files: {avail}")
    else:
        selected = files

    if args.raw:
        for f in selected:
            diff_txt = f.get("diff") or ""
            if diff_txt:
                sys.stdout.write(diff_txt)
                if not diff_txt.endswith("\n"):
                    sys.stdout.write("\n")
        return

    git_a = fd.get("git_a") or {}
    git_b = fd.get("git_b") or {}
    ca = str(git_a.get("commit") or "")[:8] or "none"
    cb = str(git_b.get("commit") or "")[:8] or "none"
    da = "dirty" if git_a.get("dirty") else "clean"
    db = "dirty" if git_b.get("dirty") else "clean"

    print(f"=== Diff: {run_a}  ->  {run_b} ===")
    print(f"Git     : A={ca} ({da})  |  B={cb} ({db})")
    print(
        f"Summary : {summary.get('total_files', len(files))} files "
        f"(A:{summary.get('added', 0)} M:{summary.get('modified', 0)} D:{summary.get('deleted', 0)}) "
        f"+{summary.get('total_additions', 0)} / -{summary.get('total_deletions', 0)}"
    )

    if not selected:
        print("\n(no differing files)")
        return

    print(f"\n  {'ST':<3} {'CATEGORY':<12} {'+ADD':>6} {'-DEL':>6}  PATH")
    for f in selected:
        badge = _STATUS_BADGE.get(str(f.get("status", "")), "?")
        cat = str(f.get("category") or "other")
        add = int(f.get("additions") or 0)
        rem = int(f.get("deletions") or 0)
        print(f"  {badge:<3} {cat:<12} {f'+{add}':>6} {f'-{rem}':>6}  {f.get('path')}")

    max_lines_per_file = None if args.file else 120
    for f in selected:
        badge = _STATUS_BADGE.get(str(f.get("status", "")), "?")
        add = int(f.get("additions") or 0)
        rem = int(f.get("deletions") or 0)
        print(f"\n--- [{badge}] {f.get('path')} (+{add}/-{rem}) ---")
        diff_txt = str(f.get("diff") or "")
        if not diff_txt.strip():
            print("  (empty diff)")
            continue
        dlines = diff_txt.splitlines()
        if max_lines_per_file is not None and len(dlines) > max_lines_per_file:
            print("\n".join(dlines[:max_lines_per_file]))
            print(
                f"... ({len(dlines) - max_lines_per_file} more lines omitted; "
                f"pass --file {f.get('path')} or --raw to view full diff)"
            )
        else:
            print(diff_txt.rstrip("\n"))


def cmd_viewer(client: StudioClient, args: argparse.Namespace) -> None:
    if args.stop:
        action = "stop"
    elif args.start:
        action = "start"
    else:
        action = "status"

    payload: dict = {"action": action}
    if action == "start":
        payload["mode"] = args.mode
        payload["num_envs"] = args.envs
        if args.exp:
            payload["exp_id"] = args.exp
        if args.run:
            payload["run_id"] = client.resolve_run_id(args.run)
        if args.ckpt:
            payload["ckpt_name"] = args.ckpt

    res = client.request_json("POST", "/api/viewer", payload=payload)
    if args.json:
        _dump_json(res)
        return
    print(f"Viewer ({action}): {json.dumps(res, ensure_ascii=False)}")
    if action == "start":
        vnc_url = f"{client.base_url}/vnc/vnc.html?autoconnect=true&resize=scale&path=vnc/websockify&reconnect=true"
        print(f"VNC URL: {vnc_url}")
        if args.open:
            webbrowser.open(vnc_url)


def cmd_open(client: StudioClient, args: argparse.Namespace) -> None:
    urls = {
        "panel": f"{client.base_url}/",
        "tb": f"{client.base_url}/tensorboard/",
        "vnc": f"{client.base_url}/vnc/vnc.html?autoconnect=true&resize=scale&path=vnc/websockify&reconnect=true",
        "code": f"{client.base_url}/code/?folder=/workspace/v3/research",
    }
    url = urls[args.target]
    print(f"Opening {url}")
    if not args.print_only:
        webbrowser.open(url)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RL-Lab v3 local Windows CLI client")
    p.add_argument("--url", default=DEFAULT_URL, help=f"RL-Lab v3 gateway URL (default {DEFAULT_URL})")
    p.add_argument("--json", action="store_true", help="Output raw JSON response")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Show active robot, GPU/RAM telemetry, worker, viewer, recent runs and models")
    p_st.set_defaults(func=cmd_status)

    p_ls = sub.add_parser("list", help="List active robot courses (and optionally inspect dataclass schema)")
    p_ls.add_argument("--refresh", action="store_true", help="Force re-discovery on server")
    p_ls.add_argument("--schema", metavar="COURSE_ID", help="Print full dynamic dataclass schema for a course")
    p_ls.set_defaults(func=cmd_list)

    p_cs = sub.add_parser("courses", help="Manage training courses (list | create | delete)")
    cs_sub = p_cs.add_subparsers(dest="courses_cmd", required=True)
    p_cs_ls = cs_sub.add_parser("list", help="List courses for active robot")
    p_cs_ls.set_defaults(func=cmd_courses)
    p_cs_cr = cs_sub.add_parser("create", help="Create a new course file under experiments/")
    p_cs_cr.add_argument("course_id", help="New course ID (lowercase snake_case)")
    p_cs_cr.add_argument("--mode", choices=["derive", "flat_standard", "custom_loop"], required=True)
    p_cs_cr.add_argument("--source", help="Source course ID (required when --mode derive)")
    p_cs_cr.add_argument("--title", default="", help="Human-readable course title")
    p_cs_cr.add_argument("--description", default="", help="Optional course description")
    p_cs_cr.add_argument("--dr", action="store_true", help="Enable declarative DRPipeline template")
    p_cs_cr.add_argument("--curriculum", action="store_true", help="Enable CurriculumManager template")
    p_cs_cr.add_argument("--control", choices=["default", "position_pd", "direct_torque"], default="default")
    p_cs_cr.set_defaults(func=cmd_courses)
    p_cs_dl = cs_sub.add_parser("delete", help="Delete a course file")
    p_cs_dl.add_argument("course_id", help="Course ID to delete")
    p_cs_dl.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    p_cs_dl.set_defaults(func=cmd_courses)

    p_sm = sub.add_parser("smoke", help="Submit a fast 30s smoke health check")
    p_sm.add_argument("exp", help="Experiment ID")
    p_sm.add_argument("--set", action="append", default=[], metavar="K=V", help="Dot-notation config override")
    p_sm.add_argument("--from", dest="from_run", help="Source run ID or checkpoint path")
    p_sm.add_argument("--ckpt", help="Checkpoint filename inside --from run")
    p_sm.add_argument("--transfer", choices=["auto", "strict", "none"], default="auto")
    p_sm.add_argument("--tag", default="")
    p_sm.add_argument("--wait", action="store_true", help="Follow logs until completion")
    p_sm.set_defaults(func=cmd_smoke)

    p_rn = sub.add_parser("run", help="Submit a training run")
    p_rn.add_argument("exp", help="Experiment ID")
    p_rn.add_argument("--set", action="append", default=[], metavar="K=V", help="Dot-notation config override")
    p_rn.add_argument("--from", dest="from_run", help="Source run ID or checkpoint path for hot-start/transfer")
    p_rn.add_argument("--ckpt", help="Checkpoint filename inside --from run")
    p_rn.add_argument("--transfer", choices=["auto", "strict", "none"], default="auto")
    p_rn.add_argument("--tag", default="")
    p_rn.add_argument("--gui", action="store_true", help="Enable VNC GUI")
    p_rn.add_argument("--eval-after", action="store_true", help="Run evaluation automatically after training")
    p_rn.add_argument("--record-video", action="store_true", help="Record MP4 eval video after training")
    p_rn.add_argument("--preview-transfer", action="store_true", help="Preview column-name transfer without submitting")
    p_rn.add_argument("--wait", action="store_true", help="Follow logs until completion")
    p_rn.set_defaults(func=cmd_run)

    p_sw = sub.add_parser("sweep", help="Submit a Cartesian-product hyperparameter sweep")
    p_sw.add_argument("exp", help="Experiment ID")
    p_sw.add_argument("--set", action="append", default=[], metavar="K=V", help="Base config override")
    p_sw.add_argument("--axis", action="append", default=[], metavar="K=V1,V2", help="Sweep axis values")
    p_sw.add_argument("--from", dest="from_run", help="Source run ID or checkpoint path")
    p_sw.add_argument("--ckpt", help="Checkpoint filename")
    p_sw.add_argument("--transfer", choices=["auto", "strict", "none"], default="auto")
    p_sw.add_argument("--tag", default="")
    p_sw.add_argument("--note", default="")
    p_sw.add_argument("--eval-after", action="store_true")
    p_sw.add_argument("--record-video", action="store_true")
    p_sw.add_argument("--dry-run", action="store_true", help="Print expanded sweep cases without submitting")
    p_sw.set_defaults(func=cmd_sweep)

    p_jb = sub.add_parser("jobs", help="List queued, running, and completed runs")
    p_jb.add_argument("--phase", help="Filter by phase")
    p_jb.add_argument("--mode", help="Filter by mode (smoke/run/eval)")
    p_jb.add_argument("--sweep", help="Filter by sweep ID")
    p_jb.add_argument("--limit", type=int, default=30)
    p_jb.set_defaults(func=cmd_jobs)

    p_lg = sub.add_parser("logs", help="View or stream console logs for a run")
    p_lg.add_argument("run", nargs="?", help="Run ID prefix (default active/latest)")
    p_lg.add_argument("-f", "--follow", action="store_true", help="Follow until completion")
    p_lg.add_argument("--tail", type=int, default=16000)
    p_lg.set_defaults(func=cmd_logs)

    p_ct = sub.add_parser("control", help="Send control command (pause|resume|save_stop|stop|cancel) to a run")
    p_ct.add_argument("run", help="Run ID prefix (or action directly for active run)")
    p_ct.add_argument("action", nargs="?", choices=["pause", "resume", "save_stop", "stop", "cancel"])
    p_ct.set_defaults(func=cmd_control)

    p_dr = sub.add_parser("delete-run", help="Delete a finished/stopped/failed run from DB and disk")
    p_dr.add_argument("run", help="Run ID prefix")
    p_dr.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    p_dr.set_defaults(func=cmd_delete_run)

    p_ev = sub.add_parser("eval", help="Trigger physical evaluation (+ MP4 video / optional MuJoCo sim2sim)")
    p_ev.add_argument("run", help="Run ID prefix")
    p_ev.add_argument("--ckpt", help="Checkpoint filename")
    p_ev.add_argument("--exp", help="Override course ID for evaluation")
    p_ev.add_argument("--no-video", action="store_true", help="Disable MP4 video recording")
    p_ev.add_argument("--sim2sim", action="store_true", help="Also run MuJoCo sim2sim verification")
    p_ev.set_defaults(func=cmd_eval)

    p_s2s = sub.add_parser("sim2sim", help="Run MuJoCo Sim2Sim verification (parity + survival + video)")
    p_s2s.add_argument("run", help="Run ID prefix")
    p_s2s.add_argument("--ckpt", help="Checkpoint filename")
    p_s2s.add_argument("--duration", type=float, default=4.0, help="Rollout duration in seconds (default 4.0)")
    p_s2s.add_argument("--force", action="store_true", help="Force fresh Sim2Sim run bypassing cache")
    p_s2s.set_defaults(func=cmd_sim2sim)

    p_ex = sub.add_parser("export", help="Export model (onnx|torchscript|bundle SDK v2) and download locally")
    p_ex.add_argument("run", help="Run ID prefix")
    p_ex.add_argument("--ckpt", help="Checkpoint filename")
    p_ex.add_argument("--format", choices=["onnx", "torchscript", "bundle"], default="bundle")
    p_ex.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="Local download directory")
    p_ex.add_argument("--no-verify", action="store_true", help="Skip server-side numerical verification")
    p_ex.add_argument("--no-download", action="store_true", help="Export on server without downloading")
    p_ex.add_argument("--force", action="store_true", help="Force fresh export bypassing cache")
    p_ex.set_defaults(func=cmd_export)

    p_df = sub.add_parser("diff", help="Show per-file A/M/D summary and unified diffs between two runs")
    p_df.add_argument("run_a", help="Baseline Run A ID prefix")
    p_df.add_argument("run_b", help="Compare Run B ID prefix")
    p_df.add_argument("--file", help="Filter to a specific file path (exact or substring match)")
    p_df.add_argument("--raw", action="store_true", help="Print full raw concatenated unified diffs")
    p_df.set_defaults(func=cmd_diff)

    p_vw = sub.add_parser("viewer", help="Control VNC 3D live viewer")
    grp = p_vw.add_mutually_exclusive_group()
    grp.add_argument("--start", action="store_true", help="Start VNC 3D viewer")
    grp.add_argument("--stop", action="store_true", help="Stop VNC 3D viewer")
    grp.add_argument("--status", action="store_true", help="Query VNC viewer status")
    p_vw.add_argument("--mode", choices=["pose", "policy"], default="policy")
    p_vw.add_argument("--exp", help="Experiment ID")
    p_vw.add_argument("--run", help="Run ID prefix (for policy mode)")
    p_vw.add_argument("--ckpt", help="Checkpoint filename")
    p_vw.add_argument("--envs", type=int, default=2)
    p_vw.add_argument("--open", action="store_true", help="Open VNC in browser after starting")
    p_vw.set_defaults(func=cmd_viewer)

    p_op = sub.add_parser("open", help="Open RL-Lab v3 Web cockpit / TensorBoard / VNC / code-server in browser")
    p_op.add_argument("target", nargs="?", choices=["panel", "tb", "vnc", "code"], default="panel")
    p_op.add_argument("--print-only", action="store_true", help="Print URL without launching browser")
    p_op.set_defaults(func=cmd_open)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    client = StudioClient(args.url)
    try:
        args.func(client, args)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
