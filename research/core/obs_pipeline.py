"""Declarative Observation Pipeline, Auto Interface Schema, and Column-Name Weight Transfer.

Key capabilities:
- ObsTerm / ObsGroup / ObsPipeline with automatic GPU ring buffers ([N, history, dim]).
- Automatic dry-run dimension inference & interface_schema.json generation with exact semantic
  column names (e.g. `imu_rp.roll@t0`, `leg_q.leg_L_hip@t-1`, `cmd.vx`).
- `preview_transfer(src_schema, dst_schema)`: pure-Python column alignment preview (no GPU!).
- `transfer_weights_by_name(src_state_dict, dst_model, src_schema, dst_schema, mode="auto")`:
  aligns first-layer actor/critic input columns AND EmpiricalNormalizer mean/var/std stats by
  semantic column name, near-zero initializes newly added columns (0.01 scale), drops removed
  columns, preserves matched hidden/output layers, and resets mismatched heads cleanly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Default semantic component names for common physical vectors
# ---------------------------------------------------------------------------

_KNOWN_COMPONENT_NAMES: dict[str, tuple[str, ...]] = {
    "imu.rp": ("roll", "pitch"),
    "imu.true_rp": ("roll", "pitch"),
    "imu.rpy": ("roll", "pitch", "yaw"),
    "imu.true_rpy": ("roll", "pitch", "yaw"),
    "imu.projected_gravity": ("gx", "gy", "gz"),
    "imu.true_projected_gravity": ("gx", "gy", "gz"),
    "imu.ang_vel_b": ("wx", "wy", "wz"),
    "imu.true_ang_vel_b": ("wx", "wy", "wz"),
    "imu.lin_vel_b": ("vx", "vy", "vz"),
    "imu.lin_acc_b": ("ax", "ay", "az"),
    "imu.true_lin_acc_b": ("ax", "ay", "az"),
    "projected_gravity": ("gx", "gy", "gz"),
    "ang_vel_b": ("wx", "wy", "wz"),
    "ang_vel_w": ("wx", "wy", "wz"),
    "lin_vel_b": ("vx", "vy", "vz"),
    "lin_vel_w": ("vx", "vy", "vz"),
    "root_pos_w": ("x", "y", "z"),
    "root_quat_w": ("w", "x", "y", "z"),
}


def _resolve_source_tensor(
    fn_or_source: Callable[[Any], torch.Tensor] | str,
    state: Any,
    group: str | None = None,
) -> torch.Tensor:
    if callable(fn_or_source):
        val = fn_or_source(state)
    elif isinstance(fn_or_source, str):
        src = fn_or_source.strip()
        if src == "joint_pos":
            val = state.joint_pos(group)
        elif src == "joint_vel":
            val = state.joint_vel(group)
        elif src == "motor_torque":
            val = state.motor_torque_group(group) if hasattr(state, "motor_torque_group") else state.motor_torque
        elif src.startswith("joint_pos:"):
            val = state.joint_pos(src.split(":", 1)[1])
        elif src.startswith("joint_vel:"):
            val = state.joint_vel(src.split(":", 1)[1])
        elif src in ("last_action", "raw_action"):
            val = state.raw_action
        elif src == "prev_action":
            val = state.prev_action
        elif src in ("command", "cmd"):
            val = state.command
        elif src.startswith("sensor:"):
            rest = src.split(":", 1)[1]
            s_name, s_key = rest.split(".", 1)
            val = state.sensor(s_name, s_key)
        elif "." in src:
            s_name, s_key = src.split(".", 1)
            if hasattr(state, "sensors") and s_name in state.sensors:
                val = state.sensor(s_name, s_key)
            elif hasattr(state, s_name):
                obj = getattr(state, s_name)
                val = obj[s_key] if isinstance(obj, dict) else getattr(obj, s_key)
            else:
                raise KeyError(f"ObsTerm source '{src}' not found in RobotState or sensors")
        elif hasattr(state, src):
            attr = getattr(state, src)
            val = attr(group) if callable(attr) else attr
        else:
            raise KeyError(f"Unknown ObsTerm source '{src}'")
    else:
        raise TypeError(f"ObsTerm.fn_or_source must be callable or str, got {type(fn_or_source)}")

    if not isinstance(val, torch.Tensor):
        raise TypeError(f"ObsTerm source '{fn_or_source}' returned {type(val)}, expected torch.Tensor")
    if val.ndim == 1:
        val = val.unsqueeze(-1)
    elif val.ndim > 2:
        val = val.reshape(val.shape[0], -1)
    return val.to(dtype=torch.float32)


def _infer_component_names(
    term: "ObsTerm",
    dim: int,
    state: Any,
    robot_spec: Any = None,
    action_columns: list[str] | None = None,
) -> list[str]:
    if term.component_names is not None:
        names = [str(c) for c in term.component_names]
        if len(names) == dim:
            return names
    src = term.fn_or_source if isinstance(term.fn_or_source, str) else ""
    if src in _KNOWN_COMPONENT_NAMES and len(_KNOWN_COMPONENT_NAMES[src]) == dim:
        return list(_KNOWN_COMPONENT_NAMES[src])
    if robot_spec is not None:
        if src in ("joint_pos", "joint_vel", "motor_torque") or src.startswith(("joint_pos:", "joint_vel:")):
            grp = term.group
            if ":" in src:
                grp = src.split(":", 1)[1]
            if grp is not None:
                jnames = list(robot_spec.get_group(grp).joint_names)
                if len(jnames) == dim:
                    return jnames
            else:
                jnames = list(robot_spec.all_joint_names())
                if len(jnames) == dim:
                    return jnames
        if src in ("encoder.joint_pos", "encoder.joint_vel", "encoder.true_joint_pos", "encoder.true_joint_vel"):
            jnames = list(robot_spec.all_joint_names())
            if len(jnames) == dim:
                return jnames
        if src.startswith(("encoder.pos.", "encoder.vel.", "encoder.true_pos.", "encoder.true_vel.")):
            grp = src.rsplit(".", 1)[-1]
            jnames = list(robot_spec.get_group(grp).joint_names)
            if len(jnames) == dim:
                return jnames
    if src in ("last_action", "raw_action", "prev_action") and action_columns and len(action_columns) == dim:
        return list(action_columns)
    if src in ("command", "cmd"):
        cmd_names = getattr(state, "command_names", None)
        if cmd_names and len(cmd_names) == dim:
            return [str(c) for c in cmd_names]
    if "height_scan" in src or "height_scan" in term.name:
        return [f"pt{i}" for i in range(dim)]
    if dim == 1:
        return []
    return [str(i) for i in range(dim)]


@dataclass
class ObsTerm:
    """Single semantic observation term with optional scaling, clipping, noise, and history."""

    name: str
    fn_or_source: Callable[[Any], torch.Tensor] | str
    group: str | None = None
    scale: float | Sequence[float] = 1.0
    clip: tuple[float, float] | None = (-100.0, 100.0)
    noise_std: float = 0.0
    history: int = 1
    unit: str = ""
    description: str = ""
    component_names: list[str] | tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        self.history = int(self.history)
        if self.history < 1:
            raise ValueError(f"ObsTerm '{self.name}' history must be >= 1, got {self.history}")


@dataclass
class ObsGroup:
    """Named observation group (e.g. 'policy' or 'critic') concatenating ordered ObsTerms."""

    name: str
    terms: list[ObsTerm] = field(default_factory=list)
    enable_noise: bool | None = None

    def __post_init__(self) -> None:
        if self.enable_noise is None:
            # Critic defaults to noiseless observations; policy defaults to noise enabled.
            self.enable_noise = self.name != "critic"
        seen: set[str] = set()
        for t in self.terms:
            if t.name in seen:
                raise ValueError(f"Duplicate ObsTerm '{t.name}' in ObsGroup '{self.name}'")
            seen.add(t.name)


class ObsPipeline:
    """GPU observation pipeline with automatic history ring buffers and interface schema."""

    def __init__(self, groups: dict[str, ObsGroup] | Sequence[ObsGroup]) -> None:
        if isinstance(groups, dict):
            self.groups: dict[str, ObsGroup] = dict(groups)
        else:
            self.groups = {g.name: g for g in groups}
        if "policy" not in self.groups:
            raise ValueError("ObsPipeline requires at least a 'policy' ObsGroup")
        if "critic" not in self.groups:
            # Mirror policy terms into a noiseless critic group if omitted
            self.groups["critic"] = ObsGroup(
                name="critic",
                terms=list(self.groups["policy"].terms),
                enable_noise=False,
            )

        self._bound: bool = False
        self._num_envs: int = 0
        self._device: torch.device = torch.device("cpu")
        self._buffers: dict[tuple[str, str], torch.Tensor] = {}
        self._scales: dict[tuple[str, str], torch.Tensor | float] = {}
        self._needs_fill: torch.Tensor | None = None
        self._group_dims: dict[str, int] = {}
        self._schema: dict[str, Any] = {}

    @property
    def is_bound(self) -> bool:
        return self._bound

    @property
    def policy_dim(self) -> int:
        return self.group_dim("policy")

    @property
    def critic_dim(self) -> int:
        return self.group_dim("critic")

    def group_dim(self, name: str) -> int:
        if not self._bound:
            raise RuntimeError("ObsPipeline is not bound yet; call bind(state, ...) first")
        return self._group_dims[name]

    def bind(
        self,
        state: Any,
        num_envs: int,
        device: str | torch.device,
        robot_spec: Any = None,
        action_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dry-run all terms on `state`, allocate GPU history ring buffers, and build interface schema."""
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self._buffers.clear()
        self._scales.clear()
        self._group_dims.clear()
        self._needs_fill = torch.ones(self._num_envs, dtype=torch.bool, device=self._device)

        action_cols = list(action_schema.get("columns", [])) if action_schema else None
        obs_groups_schema: dict[str, Any] = {}

        with torch.no_grad():
            for g_name, group in self.groups.items():
                cursor = 0
                group_cols: list[str] = []
                terms_meta: list[dict[str, Any]] = []

                for term in group.terms:
                    sample = _resolve_source_tensor(term.fn_or_source, state, term.group)
                    if sample.shape[0] != self._num_envs:
                        raise ValueError(
                            f"ObsTerm '{g_name}.{term.name}' batch dim {sample.shape[0]} != num_envs {self._num_envs}"
                        )
                    frame_dim = int(sample.shape[1])
                    flat_dim = frame_dim * term.history

                    if isinstance(term.scale, (int, float)):
                        self._scales[(g_name, term.name)] = float(term.scale)
                    else:
                        sc = torch.tensor(list(term.scale), dtype=torch.float32, device=self._device)
                        if sc.numel() != frame_dim:
                            raise ValueError(
                                f"ObsTerm '{g_name}.{term.name}' scale length {sc.numel()} != dim {frame_dim}"
                            )
                        self._scales[(g_name, term.name)] = sc.unsqueeze(0)

                    if term.history > 1:
                        self._buffers[(g_name, term.name)] = torch.zeros(
                            (self._num_envs, term.history, frame_dim),
                            dtype=torch.float32,
                            device=self._device,
                        )

                    comp_names = _infer_component_names(term, frame_dim, state, robot_spec, action_cols)
                    base_cols = (
                        [f"{term.name}.{c}" for c in comp_names]
                        if comp_names
                        else [term.name]
                    )
                    if term.history > 1:
                        term_cols = [
                            f"{col}@t0" if h == 0 else f"{col}@t-{h}"
                            for h in range(term.history)
                            for col in base_cols
                        ]
                    else:
                        term_cols = list(base_cols)

                    terms_meta.append(
                        {
                            "name": term.name,
                            "start": cursor,
                            "stop": cursor + flat_dim,
                            "dim": flat_dim,
                            "frame_dim": frame_dim,
                            "history": term.history,
                            "scale": float(term.scale) if isinstance(term.scale, (int, float)) else list(term.scale),
                            "clip": list(term.clip) if term.clip is not None else None,
                            "noise_std": float(term.noise_std),
                            "unit": term.unit,
                            "description": term.description,
                            "columns": term_cols,
                        }
                    )
                    group_cols.extend(term_cols)
                    cursor += flat_dim

                self._group_dims[g_name] = cursor
                obs_groups_schema[g_name] = {
                    "dim": cursor,
                    "enable_noise": bool(group.enable_noise),
                    "columns": group_cols,
                    "terms": terms_meta,
                }

        self._schema = {
            "schema_version": "v3.1",
            "robot": getattr(robot_spec, "name", "unknown") if robot_spec is not None else "unknown",
            "obs_groups": obs_groups_schema,
            "action": action_schema or {"dim": 0, "columns": []},
        }
        self._bound = True
        return self._schema

    def reset(self, env_ids: torch.Tensor, state: Any = None) -> None:
        """Mark env_ids to fill their history buffers with the first post-reset frame."""
        if not self._bound or self._needs_fill is None:
            return
        if env_ids.numel() == 0:
            return
        self._needs_fill[env_ids] = True
        if state is not None:
            # Immediately populate buffers for reset env_ids if state is already updated
            self.compute(state, update_history=True, only_fill_pending=True)

    def compute(
        self,
        state: Any,
        *,
        update_history: bool = True,
        only_fill_pending: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compute observation tensors for all groups, updating GPU history ring buffers."""
        if not self._bound or self._needs_fill is None:
            raise RuntimeError("ObsPipeline.compute called before bind()")

        out: dict[str, torch.Tensor] = {}
        fill_mask = self._needs_fill
        has_fills = bool(fill_mask.any().item())
        fill_ids = fill_mask.nonzero(as_tuple=False).squeeze(-1) if has_fills else None

        for g_name, group in self.groups.items():
            parts: list[torch.Tensor] = []
            for term in group.terms:
                val = _resolve_source_tensor(term.fn_or_source, state, term.group)
                scale = self._scales[(g_name, term.name)]
                val = val * scale
                if group.enable_noise and term.noise_std > 0.0:
                    val = val + torch.randn_like(val) * float(term.noise_std)
                if term.clip is not None:
                    val = val.clamp(float(term.clip[0]), float(term.clip[1]))

                if term.history > 1:
                    buf = self._buffers[(g_name, term.name)]
                    if update_history:
                        if only_fill_pending:
                            if fill_ids is not None and fill_ids.numel() > 0:
                                buf[fill_ids] = val[fill_ids].unsqueeze(1).expand(-1, term.history, -1)
                        else:
                            # Shift ring buffer: t-(h-1) .. t-1 <- t-(h-2) .. t0
                            buf[:, 1:, :] = buf[:, :-1, :].clone()
                            buf[:, 0, :] = val
                            if fill_ids is not None and fill_ids.numel() > 0:
                                # Freshly reset envs fill entire history window with initial frame
                                buf[fill_ids] = val[fill_ids].unsqueeze(1).expand(-1, term.history, -1)
                    parts.append(buf.reshape(self._num_envs, -1))
                else:
                    parts.append(val)

            out[g_name] = (
                torch.cat(parts, dim=-1)
                if parts
                else torch.zeros((self._num_envs, 0), dtype=torch.float32, device=self._device)
            )

        if update_history and has_fills:
            self._needs_fill.zero_()

        return out

    def get_schema(self) -> dict[str, Any]:
        return self._schema

    def set_noise_enabled(self, enabled: bool) -> dict[str, bool]:
        """Toggle noise across all ObsGroups, returning previous flags for restoration."""
        saved = {name: bool(grp.enable_noise) for name, grp in self.groups.items()}
        for grp in self.groups.values():
            grp.enable_noise = bool(enabled)
        return saved

    def restore_noise_enabled(self, saved: dict[str, bool]) -> None:
        for name, grp in self.groups.items():
            if name in saved:
                grp.enable_noise = bool(saved[name])

    def save_schema(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self._schema, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        return p


# ---------------------------------------------------------------------------
# Pure-Python Transfer Preview & Semantic Column-Name Weight Transfer
# ---------------------------------------------------------------------------

def _extract_group_columns(schema: dict[str, Any], group: str) -> list[str]:
    if not schema:
        return []
    if "obs_groups" in schema and group in schema["obs_groups"]:
        return list(schema["obs_groups"][group].get("columns", []))
    if group in schema and isinstance(schema[group], dict) and "columns" in schema[group]:
        return list(schema[group]["columns"])
    if group in schema and isinstance(schema[group], list):
        return list(schema[group])
    return []


def _extract_action_columns(schema: dict[str, Any]) -> list[str]:
    if not schema:
        return []
    act = schema.get("action", {})
    if isinstance(act, dict):
        return list(act.get("columns", []))
    if isinstance(act, list):
        return list(act)
    return []


def _canonical_t0_alias(col: str) -> str:
    """Normalize `foo@t0` <-> `foo` so history=1 and history>1 match on current frame."""
    return col[:-3] if col.endswith("@t0") else col


def _match_columns(src_cols: list[str], dst_cols: list[str]) -> dict[str, Any]:
    src_exact: dict[str, int] = {}
    src_alias: dict[str, int] = {}
    for idx, col in enumerate(src_cols):
        src_exact.setdefault(col, idx)
        # Only expose @t0 or unsuffixed columns for alias matching (never @t-1!)
        if "@t-" not in col:
            src_alias.setdefault(_canonical_t0_alias(col), idx)

    used_src: set[int] = set()
    copied: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []

    # First pass: exact name matches
    dst_matched: dict[int, tuple[int, str]] = {}
    for j, dcol in enumerate(dst_cols):
        if dcol in src_exact and src_exact[dcol] not in used_src:
            si = src_exact[dcol]
            used_src.add(si)
            dst_matched[j] = (si, "exact")

    # Second pass: @t0 <-> unsuffixed alias matches
    for j, dcol in enumerate(dst_cols):
        if j in dst_matched or "@t-" in dcol:
            continue
        alias = _canonical_t0_alias(dcol)
        if alias in src_alias and src_alias[alias] not in used_src:
            si = src_alias[alias]
            used_src.add(si)
            dst_matched[j] = (si, "alias_t0")

    for j, dcol in enumerate(dst_cols):
        if j in dst_matched:
            si, mtype = dst_matched[j]
            copied.append(
                {
                    "dst_idx": j,
                    "src_idx": si,
                    "dst_col": dcol,
                    "src_col": src_cols[si],
                    "match_type": mtype,
                }
            )
        else:
            added.append({"dst_idx": j, "dst_col": dcol})

    dropped = [
        {"src_idx": i, "src_col": scol}
        for i, scol in enumerate(src_cols)
        if i not in used_src
    ]

    exact_order = (
        len(src_cols) == len(dst_cols)
        and all(src_cols[i] == dst_cols[i] for i in range(len(src_cols)))
    )

    return {
        "src_dim": len(src_cols),
        "dst_dim": len(dst_cols),
        "copied_dims": len(copied),
        "added_dims": len(added),
        "dropped_dims": len(dropped),
        "total_dims": len(dst_cols),
        "exact_order": exact_order,
        "copied": copied,
        "added": added,
        "dropped": dropped,
    }


def preview_transfer(
    src_schema: dict[str, Any],
    dst_schema: dict[str, Any],
    groups: Sequence[str] = ("policy", "critic"),
) -> dict[str, Any]:
    """Compute column-by-column transfer alignment purely from schemas (zero GPU/torch required)."""
    group_reports: dict[str, dict[str, Any]] = {}
    for g in groups:
        s_cols = _extract_group_columns(src_schema, g)
        d_cols = _extract_group_columns(dst_schema, g)
        if s_cols or d_cols:
            group_reports[g] = _match_columns(s_cols, d_cols)

    s_act = _extract_action_columns(src_schema)
    d_act = _extract_action_columns(dst_schema)
    act_report = _match_columns(s_act, d_act)
    act_report["same_dim"] = len(s_act) == len(d_act)

    pol = group_reports.get(
        "policy",
        {"copied": [], "added": [], "dropped": [], "copied_dims": 0, "total_dims": 0, "exact_order": True},
    )
    compatible_strict = all(r["exact_order"] for r in group_reports.values()) and act_report["exact_order"]

    return {
        "src_robot": src_schema.get("robot", "unknown"),
        "dst_robot": dst_schema.get("robot", "unknown"),
        "groups": group_reports,
        "action": act_report,
        # Top-level policy summary fields for convenience:
        "copied": [c["dst_col"] for c in pol["copied"]],
        "added": [a["dst_col"] for a in pol["added"]],
        "dropped": [d["src_col"] for d in pol["dropped"]],
        "copied_dims": pol["copied_dims"],
        "total_dims": pol["total_dims"],
        "compatible_strict": compatible_strict,
    }


def _unwrap_state_dict(src: dict[str, Any]) -> dict[str, torch.Tensor]:
    if not isinstance(src, dict):
        raise TypeError(f"Expected dict for src_state_dict, got {type(src)}")
    for key in ("model_state_dict", "policy_state_dict", "model", "policy", "state_dict"):
        if key in src and isinstance(src[key], dict):
            sub = src[key]
            if sub and all(isinstance(v, torch.Tensor) for v in sub.values()):
                return sub
    return src


def _infer_obs_group_for_key(key: str) -> str:
    k = key.lower()
    if "critic" in k or "value" in k:
        return "critic"
    return "policy"


def _is_normalizer_stat_key(key: str) -> str | None:
    """Return 'mean', 'var', 'std', or 'count' if key belongs to an EmpiricalNormalizer."""
    k = key.lower()
    if not any(tok in k for tok in ("norm", "normalizer", "obs_rms", "rms")):
        return None
    leaf = k.rsplit(".", 1)[-1]
    if "mean" in leaf:
        return "mean"
    if "var" in leaf:
        return "var"
    if "std" in leaf:
        return "std"
    if "count" in leaf:
        return "count"
    return None


def _is_input_layer_weight(key: str) -> bool:
    """Detect first-layer Linear/GRU/Conv input weight keys."""
    k = key.lower()
    if not k.endswith("weight") and "weight_ih_l0" not in k:
        return False
    # GRU first layer input-to-hidden weight
    if k.endswith("weight_ih_l0"):
        return True
    # First linear layer in Sequential (e.g. actor.0.weight, actor_mlp.0.weight, critic.0.weight, net.0.weight)
    if re.search(r"(^|\.)0\.weight$", k):
        return True
    if any(tok in k for tok in ("input_proj.weight", "in_proj.weight", "encoder.weight", "first.weight")):
        return True
    if k.endswith(("_in.weight", ".in.weight")):
        return True
    return False


def transfer_weights_by_name(
    src_state_dict: dict[str, Any],
    dst_model: nn.Module,
    src_schema: dict[str, Any],
    dst_schema: dict[str, Any],
    mode: str = "auto",
    new_col_init_scale: float = 0.01,
) -> dict[str, Any]:
    """Transfer weights from src_state_dict into dst_model by semantic obs column names.

    Modes:
    - "none": no weights transferred; returns preview + empty transfer summary.
    - "strict": requires identical tensor shapes (calls load_state_dict(strict=True)).
    - "auto": aligns first-layer input weights AND EmpiricalNormalizer stats by semantic column name,
      copies all shape-matching hidden/output layers, near-zero initializes newly added input columns,
      and leaves shape-mismatched output heads freshly initialized.
    """
    report = preview_transfer(src_schema, dst_schema)
    report["mode"] = mode

    if mode == "none":
        report.update(
            {
                "status": "skipped",
                "aligned_layers": [],
                "copied_layers": [],
                "reset_layers": [],
                "missing_in_src": [],
            }
        )
        return report

    src_sd = _unwrap_state_dict(src_state_dict)
    dst_sd = dst_model.state_dict()

    if mode == "strict":
        if not report["compatible_strict"]:
            raise ValueError(
                f"Strict transfer rejected schema mismatch: "
                f"copied={report['copied_dims']}/{report['total_dims']}, "
                f"added={report['added']}, dropped={report['dropped']}"
            )
        dst_model.load_state_dict(src_sd, strict=True)
        report.update(
            {
                "status": "strict_loaded",
                "aligned_layers": [],
                "copied_layers": list(dst_sd.keys()),
                "reset_layers": [],
                "missing_in_src": [],
            }
        )
        return report

    if mode != "auto":
        raise ValueError(f"Unsupported transfer mode '{mode}'. Expected 'auto', 'strict', or 'none'.")

    # Precompute index maps per obs group
    group_maps: dict[str, tuple[int, int, list[int], list[int], list[int]]] = {}
    for g_name, g_rep in report["groups"].items():
        s_idx = [c["src_idx"] for c in g_rep["copied"]]
        d_idx = [c["dst_idx"] for c in g_rep["copied"]]
        added_idx = [a["dst_idx"] for a in g_rep["added"]]
        group_maps[g_name] = (g_rep["src_dim"], g_rep["dst_dim"], s_idx, d_idx, added_idx)

    # Track whether we already aligned an input weight per branch to avoid accidentally slicing hidden layers
    aligned_branch_input: set[str] = set()
    new_sd: dict[str, torch.Tensor] = {}
    aligned_layers: list[str] = []
    copied_layers: list[str] = []
    reset_layers: list[str] = []
    missing_in_src: list[str] = []

    with torch.no_grad():
        for key, dst_t in dst_sd.items():
            if key not in src_sd:
                new_sd[key] = dst_t
                missing_in_src.append(key)
                continue

            src_t = src_sd[key].to(device=dst_t.device, dtype=dst_t.dtype)
            grp = _infer_obs_group_for_key(key)
            g_info = group_maps.get(grp)

            # Case 1: EmpiricalNormalizer 1D stat vector (mean / var / std)
            norm_kind = _is_normalizer_stat_key(key)
            if norm_kind in ("mean", "var", "std") and g_info is not None:
                s_dim, d_dim, s_idx, d_idx, added_idx = g_info
                if (
                    src_t.ndim in (1, 2)
                    and dst_t.ndim == src_t.ndim
                    and src_t.shape[-1] == s_dim
                    and dst_t.shape[-1] == d_dim
                ):
                    default_val = 0.0 if norm_kind == "mean" else 1.0
                    aligned = torch.full_like(dst_t, default_val)
                    if s_idx:
                        if dst_t.ndim == 1:
                            aligned[d_idx] = src_t[s_idx]
                        else:
                            aligned[..., d_idx] = src_t[..., s_idx]
                    new_sd[key] = aligned
                    aligned_layers.append(key)
                    continue

            # Case 2: First input layer 2D weight [out_features, in_features]
            if (
                g_info is not None
                and src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.shape[0] == dst_t.shape[0]
                and src_t.shape[1] == g_info[0]
                and dst_t.shape[1] == g_info[1]
                and (_is_input_layer_weight(key) or grp not in aligned_branch_input)
            ):
                s_dim, d_dim, s_idx, d_idx, added_idx = g_info
                # Near-zero init for newly added columns so initial policy balance is preserved
                aligned = torch.randn_like(dst_t) * float(new_col_init_scale)
                if s_idx:
                    aligned[:, d_idx] = src_t[:, s_idx]
                new_sd[key] = aligned
                aligned_layers.append(key)
                aligned_branch_input.add(grp)
                continue

            # Case 3: Exact shape match (hidden layers, GRU weight_hh, biases, normalizer count, matching heads)
            if src_t.shape == dst_t.shape:
                new_sd[key] = src_t.clone()
                copied_layers.append(key)
                continue

            # Case 4: Action output head partial alignment if action columns overlap and only out_dim changed
            act_rep = report["action"]
            if (
                act_rep["copied"]
                and src_t.ndim == 2
                and dst_t.ndim == 2
                and src_t.shape[1] == dst_t.shape[1]
                and src_t.shape[0] == act_rep["src_dim"]
                and dst_t.shape[0] == act_rep["dst_dim"]
                and grp == "policy"
            ):
                aligned = dst_t.clone()
                s_a = [c["src_idx"] for c in act_rep["copied"]]
                d_a = [c["dst_idx"] for c in act_rep["copied"]]
                aligned[d_a, :] = src_t[s_a, :]
                new_sd[key] = aligned
                aligned_layers.append(key)
                continue

            # Case 5: Mismatched shape (e.g. changed hidden size or head) -> keep fresh init
            new_sd[key] = dst_t
            reset_layers.append(key)

    dst_model.load_state_dict(new_sd, strict=True)

    report.update(
        {
            "status": "auto_transferred",
            "aligned_layers": aligned_layers,
            "copied_layers": copied_layers,
            "reset_layers": reset_layers,
            "missing_in_src": missing_in_src,
            "new_col_init_scale": float(new_col_init_scale),
        }
    )
    return report
