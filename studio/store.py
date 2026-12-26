"""SQLite ledger for RL-Lab v3 Studio (/workspace/v3/data/studio.db).

Tables:
- sweeps(id, exp_id, robot, axes_json, created_at, note)
- runs(id, sweep_id, exp_id, robot, mode, phase, overrides_json, from_run,
       transfer_mode, tag, created_at, updated_at, pid, eval_score, error, meta_json)
- models(run_id, ckpt_name, robot, exp_id, eval_score, starred, label, updated_at)

Multi-robot native from day 1: every query supports filtering by robot or returning all.
"""

from __future__ import annotations

from contextlib import contextmanager
import itertools
import json
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Iterator

from . import DB_PATH, ensure_dirs

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sweeps (
    id TEXT PRIMARY KEY,
    exp_id TEXT NOT NULL,
    robot TEXT NOT NULL,
    axes_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    sweep_id TEXT,
    exp_id TEXT NOT NULL,
    robot TEXT NOT NULL,
    mode TEXT NOT NULL,
    phase TEXT NOT NULL,
    overrides_json TEXT NOT NULL DEFAULT '{}',
    from_run TEXT,
    transfer_mode TEXT NOT NULL DEFAULT 'none',
    tag TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    pid INTEGER,
    eval_score REAL,
    error TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS models (
    run_id TEXT NOT NULL,
    ckpt_name TEXT NOT NULL,
    robot TEXT NOT NULL,
    exp_id TEXT NOT NULL,
    eval_score REAL,
    starred INTEGER NOT NULL DEFAULT 0,
    label TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL,
    PRIMARY KEY (run_id, ckpt_name)
);

CREATE INDEX IF NOT EXISTS idx_runs_phase_created ON runs(phase, created_at);
CREATE INDEX IF NOT EXISTS idx_runs_robot_created ON runs(robot, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_sweep ON runs(sweep_id);
CREATE INDEX IF NOT EXISTS idx_models_robot_score ON models(robot, eval_score DESC);
"""

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _slug(text: str, max_len: int = 28) -> str:
    cleaned = _SLUG_RE.sub("_", (text or "exp").strip()).strip("_")
    return (cleaned or "exp")[:max_len]


def make_run_id(exp_id: str, mode: str = "run") -> str:
    ts = time.strftime("%d%H%M", time.localtime())
    tag = "" if mode == "run" else f"{_slug(mode, 6)}_"
    return f"{ts}_{secrets.token_hex(2)}_{tag}{_slug(exp_id, 22)}"


def make_sweep_id(exp_id: str) -> str:
    ts = time.strftime("%d%H%M", time.localtime())
    return f"swp_{ts}_{secrets.token_hex(2)}_{_slug(exp_id, 18)}"


def expand_sweep_axes(
    base_overrides: dict[str, Any] | None,
    axes: dict[str, list[Any]] | None,
    max_cases: int = 64,
) -> list[dict[str, Any]]:
    """Compute Cartesian product of sweep axes merged onto base_overrides."""
    base = dict(base_overrides or {})
    clean_axes: list[tuple[str, list[Any]]] = []
    for k, vals in (axes or {}).items():
        key = str(k).strip()
        if not key:
            continue
        if isinstance(vals, (list, tuple)):
            seq = list(vals)
        else:
            seq = [vals]
        if seq:
            clean_axes.append((key, seq))
    if not clean_axes:
        return [base]
    total = 1
    for _, seq in clean_axes:
        total *= len(seq)
        if total > max_cases:
            raise ValueError(f"Sweep expansion exceeds limit ({total} > {max_cases} runs)")
    keys = [k for k, _ in clean_axes]
    combos: list[dict[str, Any]] = []
    for prod in itertools.product(*(seq for _, seq in clean_axes)):
        merged = dict(base)
        for k, v in zip(keys, prod):
            merged[k] = v
        combos.append(merged)
    return combos


def _parse_json_col(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except ValueError:
        return fallback


def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["overrides"] = _parse_json_col(d.get("overrides_json"), {})
    d["meta"] = _parse_json_col(d.get("meta_json"), {})
    return d


def _row_to_sweep(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["axes"] = _parse_json_col(d.get("axes_json"), {})
    return d


def _row_to_model(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["starred"] = bool(d.get("starred"))
    return d


class StudioStore:
    """Thread-safe SQLite store for sweeps, runs, and models."""

    def __init__(self, db_path: Path | None = None):
        ensure_dirs()
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=15000")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(_SCHEMA_SQL)
            # Forward-compatible migration if an older runs table lacks meta_json
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(runs)").fetchall()}
            if "meta_json" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN meta_json TEXT NOT NULL DEFAULT '{}'")

    # ------------------------------------------------------------------ Runs
    def create_run(
        self,
        *,
        exp_id: str,
        robot: str = "unknown",
        mode: str = "run",
        overrides: dict[str, Any] | None = None,
        sweep_id: str | None = None,
        from_run: str | None = None,
        transfer_mode: str = "none",
        tag: str = "",
        meta: dict[str, Any] | None = None,
        run_id: str | None = None,
        phase: str = "queued",
    ) -> dict[str, Any]:
        now = time.time()
        rid = run_id or make_run_id(exp_id, mode=mode)
        ov_json = json.dumps(overrides or {}, ensure_ascii=False, sort_keys=True)
        meta_json = json.dumps(meta or {}, ensure_ascii=False, sort_keys=True)
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    id, sweep_id, exp_id, robot, mode, phase, overrides_json,
                    from_run, transfer_mode, tag, created_at, updated_at,
                    pid, eval_score, error, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, '', ?)
                """,
                (
                    rid,
                    sweep_id,
                    exp_id,
                    robot or "unknown",
                    mode,
                    phase,
                    ov_json,
                    from_run or None,
                    transfer_mode or "none",
                    tag or "",
                    now,
                    now,
                    meta_json,
                ),
            )
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (rid,)).fetchone()
        return _row_to_run(row)

    def create_sweep(
        self,
        *,
        exp_id: str,
        robot: str = "unknown",
        base_overrides: dict[str, Any] | None = None,
        axes: dict[str, list[Any]] | None = None,
        from_run: str | None = None,
        transfer_mode: str = "none",
        tag: str = "",
        note: str = "",
        meta: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        combos = expand_sweep_axes(base_overrides, axes)
        now = time.time()
        sid = make_sweep_id(exp_id)
        axes_json = json.dumps(axes or {}, ensure_ascii=False, sort_keys=True)
        created_runs: list[dict[str, Any]] = []
        with self._lock, self._conn() as conn:
            conn.execute("BEGIN")
            try:
                conn.execute(
                    """
                    INSERT INTO sweeps (id, exp_id, robot, axes_json, created_at, note)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (sid, exp_id, robot or "unknown", axes_json, now, note or ""),
                )
                for idx, combo in enumerate(combos, start=1):
                    rid = f"{make_run_id(exp_id, mode='run')}_s{idx}"
                    run_tag = f"{tag}#{idx}" if tag else f"{sid}#{idx}"
                    run_meta = dict(meta or {})
                    run_meta["sweep_index"] = idx
                    run_meta["sweep_total"] = len(combos)
                    ov_json = json.dumps(combo, ensure_ascii=False, sort_keys=True)
                    meta_json = json.dumps(run_meta, ensure_ascii=False, sort_keys=True)
                    ts = now + idx * 0.001
                    conn.execute(
                        """
                        INSERT INTO runs (
                            id, sweep_id, exp_id, robot, mode, phase, overrides_json,
                            from_run, transfer_mode, tag, created_at, updated_at,
                            pid, eval_score, error, meta_json
                        ) VALUES (?, ?, ?, ?, 'run', 'queued', ?, ?, ?, ?, ?, ?, NULL, NULL, '', ?)
                        """,
                        (
                            rid,
                            sid,
                            exp_id,
                            robot or "unknown",
                            ov_json,
                            from_run or None,
                            transfer_mode or "none",
                            run_tag,
                            ts,
                            ts,
                            meta_json,
                        ),
                    )
                    row = conn.execute("SELECT * FROM runs WHERE id = ?", (rid,)).fetchone()
                    created_runs.append(_row_to_run(row))
                srow = conn.execute("SELECT * FROM sweeps WHERE id = ?", (sid,)).fetchone()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        sweep = _row_to_sweep(srow)
        sweep["run_ids"] = [r["id"] for r in created_runs]
        sweep["run_count"] = len(created_runs)
        return sweep, created_runs

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row else None

    def list_runs(
        self,
        *,
        robot: str | None = None,
        phase: str | None = None,
        mode: str | None = None,
        sweep_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if robot and robot != "all":
            clauses.append("robot = ?")
            params.append(robot)
        if phase and phase != "all":
            if phase == "active":
                clauses.append("phase IN ('running', 'paused', 'queued')")
            else:
                clauses.append("phase = ?")
                params.append(phase)
        if mode and mode != "all":
            clauses.append("mode = ?")
            params.append(mode)
        if sweep_id:
            clauses.append("sweep_id = ?")
            params.append(sweep_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM runs {where} ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(1000, int(limit))))
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_run(r) for r in rows]

    def list_queued_runs(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE phase = 'queued' ORDER BY created_at ASC"
            ).fetchall()
        return [_row_to_run(r) for r in rows]

    def list_active_runs(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE phase IN ('running', 'paused') ORDER BY created_at ASC"
            ).fetchall()
        return [_row_to_run(r) for r in rows]

    def update_run(self, run_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "robot",
            "phase",
            "pid",
            "eval_score",
            "error",
            "tag",
            "updated_at",
            "meta_json",
            "overrides_json",
        }
        updates: dict[str, Any] = {}
        if "meta" in fields:
            updates["meta_json"] = json.dumps(fields.pop("meta") or {}, ensure_ascii=False, sort_keys=True)
        if "overrides" in fields:
            updates["overrides_json"] = json.dumps(
                fields.pop("overrides") or {}, ensure_ascii=False, sort_keys=True
            )
        for k, v in fields.items():
            if k in allowed:
                updates[k] = v
        if not updates:
            return self.get_run(run_id)
        updates.setdefault("updated_at", time.time())
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [run_id]
        with self._lock, self._conn() as conn:
            conn.execute(f"UPDATE runs SET {set_clause} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row else None

    def delete_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock, self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            run = _row_to_run(row)
            if run.get("phase") in ("running", "paused", "queued"):
                raise ValueError(f"运行 {run_id} 处于 {run['phase']} 状态，无法删除；请先停止或取消。")
            conn.execute("DELETE FROM models WHERE run_id = ?", (run_id,))
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return run

    # ------------------------------------------------------------------ Sweeps
    def list_sweeps(self, *, robot: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if robot and robot != "all":
            clauses.append("robot = ?")
            params.append(robot)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM sweeps {where} ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        with self._conn() as conn:
            srows = conn.execute(sql, params).fetchall()
            sweeps = [_row_to_sweep(r) for r in srows]
            for sw in sweeps:
                rrows = conn.execute(
                    "SELECT id, phase, eval_score FROM runs WHERE sweep_id = ? ORDER BY created_at ASC",
                    (sw["id"],),
                ).fetchall()
                sw["run_ids"] = [r["id"] for r in rrows]
                sw["run_count"] = len(rrows)
                sw["completed_count"] = sum(
                    1 for r in rrows if r["phase"] in ("completed", "stopped")
                )
                sw["running_count"] = sum(
                    1 for r in rrows if r["phase"] in ("running", "paused")
                )
                sw["failed_count"] = sum(1 for r in rrows if r["phase"] == "failed")
        return sweeps

    def get_sweep(self, sweep_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sweeps WHERE id = ?", (sweep_id,)).fetchone()
            if not row:
                return None
            sw = _row_to_sweep(row)
            rrows = conn.execute(
                "SELECT * FROM runs WHERE sweep_id = ? ORDER BY created_at ASC",
                (sweep_id,),
            ).fetchall()
            sw["runs"] = [_row_to_run(r) for r in rrows]
            sw["run_ids"] = [r["id"] for r in sw["runs"]]
        return sw

    # ------------------------------------------------------------------ Models
    def register_model(
        self,
        *,
        run_id: str,
        ckpt_name: str,
        robot: str,
        exp_id: str,
        eval_score: float | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO models (run_id, ckpt_name, robot, exp_id, eval_score, starred, label, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, '', ?)
                ON CONFLICT(run_id, ckpt_name) DO UPDATE SET
                    robot = excluded.robot,
                    exp_id = excluded.exp_id,
                    eval_score = COALESCE(excluded.eval_score, models.eval_score),
                    updated_at = excluded.updated_at
                """,
                (run_id, ckpt_name, robot or "unknown", exp_id, eval_score, now),
            )
            row = conn.execute(
                "SELECT * FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, ckpt_name),
            ).fetchone()
        return _row_to_model(row)

    def update_model_score(
        self, run_id: str, eval_score: float, ckpt_name: str | None = None
    ) -> None:
        now = time.time()
        with self._lock, self._conn() as conn:
            if ckpt_name:
                conn.execute(
                    "UPDATE models SET eval_score = ?, updated_at = ? WHERE run_id = ? AND ckpt_name = ?",
                    (eval_score, now, run_id, ckpt_name),
                )
            else:
                conn.execute(
                    "UPDATE models SET eval_score = ?, updated_at = ? WHERE run_id = ?",
                    (eval_score, now, run_id),
                )

    def star_model(
        self,
        *,
        run_id: str,
        ckpt_name: str,
        starred: bool | None = None,
        label: str | None = None,
        robot: str | None = None,
        exp_id: str | None = None,
        eval_score: float | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._conn() as conn:
            existing = conn.execute(
                "SELECT * FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, ckpt_name),
            ).fetchone()
            if existing is None:
                run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
                r_robot = robot or (run["robot"] if run else "unknown")
                r_exp = exp_id or (run["exp_id"] if run else "unknown")
                r_score = eval_score if eval_score is not None else (run["eval_score"] if run else None)
                conn.execute(
                    """
                    INSERT INTO models (run_id, ckpt_name, robot, exp_id, eval_score, starred, label, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        ckpt_name,
                        r_robot,
                        r_exp,
                        r_score,
                        1 if starred else 0,
                        label or "",
                        now,
                    ),
                )
            else:
                new_star = existing["starred"] if starred is None else (1 if starred else 0)
                new_label = existing["label"] if label is None else str(label)
                conn.execute(
                    "UPDATE models SET starred = ?, label = ?, updated_at = ? WHERE run_id = ? AND ckpt_name = ?",
                    (new_star, new_label, now, run_id, ckpt_name),
                )
            row = conn.execute(
                "SELECT * FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, ckpt_name),
            ).fetchone()
        return _row_to_model(row)

    def delete_model(self, run_id: str, ckpt_name: str) -> dict[str, Any] | None:
        with self._lock, self._conn() as conn:
            run_row = conn.execute("SELECT phase FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run_row is not None and run_row["phase"] in ("running", "paused", "queued"):
                raise ValueError(
                    f"运行 {run_id} 当前处于 {run_row['phase']} 状态，请先停止或取消后再删除模型。"
                )
            row = conn.execute(
                "SELECT * FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, ckpt_name),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "DELETE FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, ckpt_name),
            )
        return _row_to_model(row)

    def rename_model(
        self, run_id: str, old_ckpt_name: str, new_ckpt_name: str
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._conn() as conn:
            run_row = conn.execute("SELECT phase FROM runs WHERE id = ?", (run_id,)).fetchone()
            if run_row is not None and run_row["phase"] in ("running", "paused", "queued"):
                raise ValueError(
                    f"运行 {run_id} 当前处于 {run_row['phase']} 状态，请先停止或取消后再重命名模型。"
                )
            old_row = conn.execute(
                "SELECT * FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, old_ckpt_name),
            ).fetchone()
            if old_row is None:
                raise ValueError(f"未找到模型 {run_id}/{old_ckpt_name}")
            if old_ckpt_name == new_ckpt_name:
                return _row_to_model(old_row)
            clash = conn.execute(
                "SELECT 1 FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, new_ckpt_name),
            ).fetchone()
            if clash is not None:
                raise ValueError(f"同一次运行中已存在同名模型 {new_ckpt_name}")
            conn.execute(
                "UPDATE models SET ckpt_name = ?, updated_at = ? WHERE run_id = ? AND ckpt_name = ?",
                (new_ckpt_name, now, run_id, old_ckpt_name),
            )
            row = conn.execute(
                "SELECT * FROM models WHERE run_id = ? AND ckpt_name = ?",
                (run_id, new_ckpt_name),
            ).fetchone()
        return _row_to_model(row)

    def list_models(
        self,
        *,
        robot: str | None = None,
        starred_only: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if robot and robot != "all":
            clauses.append("robot = ?")
            params.append(robot)
        if starred_only:
            clauses.append("starred = 1")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT * FROM models {where} "
            "ORDER BY starred DESC, (eval_score IS NULL) ASC, eval_score DESC, updated_at DESC LIMIT ?"
        )
        params.append(max(1, min(1000, int(limit))))
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_model(r) for r in rows]

    def list_robots(self) -> list[str]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT robot FROM runs WHERE robot IS NOT NULL AND robot != '' AND robot != 'unknown'
                UNION
                SELECT DISTINCT robot FROM models WHERE robot IS NOT NULL AND robot != '' AND robot != 'unknown'
                UNION
                SELECT DISTINCT robot FROM sweeps WHERE robot IS NOT NULL AND robot != '' AND robot != 'unknown'
                ORDER BY robot ASC
                """
            ).fetchall()
        return [r[0] for r in rows]
