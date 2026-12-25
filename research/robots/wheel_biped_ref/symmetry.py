"""Schema-driven left-right mirror symmetry helper for wheel_biped_ref (zero hardcoded indices)."""

from __future__ import annotations

from typing import Any, Callable

import torch


def _extract_cols(schema: dict[str, Any], group: str) -> list[str]:
    if "obs_groups" in schema and group in schema["obs_groups"]:
        cols = schema["obs_groups"][group].get("columns", [])
        return [c["name"] if isinstance(c, dict) else str(c) for c in cols]
    if group in schema and isinstance(schema[group], dict):
        cols = schema[group].get("columns", [])
        return [c["name"] if isinstance(c, dict) else str(c) for c in cols]
    return []


def _extract_action_cols(schema: dict[str, Any]) -> list[str]:
    act = schema.get("action", {})
    if isinstance(act, dict) and "columns" in act:
        cols = act["columns"]
        return [c["name"] if isinstance(c, dict) else str(c) for c in cols]
    return list(schema.get("action_names", []))


def _mirror_col_name(col: str) -> tuple[str, float]:
    """Return (mirrored_column_name, sign_multiplier) under left-right X-Z plane reflection."""
    # Swap _L_ / _R_ or _L / _R suffixes
    if "_L_" in col:
        return col.replace("_L_", "_R_"), 1.0
    if "_R_" in col:
        return col.replace("_R_", "_L_"), 1.0
    if "_L@" in col:
        return col.replace("_L@", "_R@"), 1.0
    if "_R@" in col:
        return col.replace("_R@", "_L@"), 1.0
    if col.endswith("_L"):
        return col[:-2] + "_R", 1.0
    if col.endswith("_R"):
        return col[:-2] + "_L", 1.0

    # Sign-flipped lateral / roll / yaw terms
    base = col.split("@", 1)[0].lower()
    neg_tokens = (
        ".roll",
        ".yaw",
        ".vy",
        "ang_vel_b.x",
        "ang_vel_b.z",
        "ang_vel.x",
        "ang_vel.z",
        "lin_vel_b.y",
        "lin_vel.y",
        "projected_gravity.y",
        "gravity.y",
    )
    if any(tok in base for tok in neg_tokens) or base in ("roll", "yaw"):
        return col, -1.0
    return col, 1.0


def _build_perm_and_sign(cols: list[str]) -> tuple[list[int], list[float]]:
    col_to_idx = {c: i for i, c in enumerate(cols)}
    perm: list[int] = []
    sign: list[float] = []
    for i, c in enumerate(cols):
        m_name, sgn = _mirror_col_name(c)
        perm.append(col_to_idx.get(m_name, i))
        sign.append(sgn)
    return perm, sign


def build_wheel_biped_symmetry_fn(
    schema: dict[str, Any],
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build a GPU-fast (obs, critic_obs, actions) -> mirrored tuple function from interface_schema."""
    p_cols = _extract_cols(schema, "policy")
    c_cols = _extract_cols(schema, "critic") or p_cols
    a_cols = _extract_action_cols(schema)

    p_perm, p_sign = _build_perm_and_sign(p_cols)
    c_perm, c_sign = _build_perm_and_sign(c_cols)
    a_perm, a_sign = _build_perm_and_sign(a_cols)

    cache: dict[torch.device, tuple[torch.Tensor, ...]] = {}

    def _get_tensors(dev: torch.device) -> tuple[torch.Tensor, ...]:
        if dev not in cache:
            cache[dev] = (
                torch.tensor(p_perm, dtype=torch.long, device=dev),
                torch.tensor(p_sign, dtype=torch.float32, device=dev),
                torch.tensor(c_perm, dtype=torch.long, device=dev),
                torch.tensor(c_sign, dtype=torch.float32, device=dev),
                torch.tensor(a_perm, dtype=torch.long, device=dev),
                torch.tensor(a_sign, dtype=torch.float32, device=dev),
            )
        return cache[dev]

    def symmetry_fn(
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pp, ps, cp, cs, ap, a_s = _get_tensors(obs.device)
        m_obs = obs[..., pp] * ps if pp.numel() == obs.shape[-1] else obs
        m_cobs = critic_obs[..., cp] * cs if cp.numel() == critic_obs.shape[-1] else critic_obs
        m_act = actions[..., ap] * a_s if ap.numel() == actions.shape[-1] else actions
        return m_obs, m_cobs, m_act

    return symmetry_fn
