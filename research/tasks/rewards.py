"""Morphology-agnostic pure-function reward terms using semantic RobotState accessors."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch


def _cmd_val(state: Any, key: str, idx: int, default: float = 0.0) -> torch.Tensor:
    cmd = getattr(state, "command", None)
    n = state.root_pos_w.shape[0]
    dev = state.root_pos_w.device
    if cmd is None:
        return torch.full((n,), float(default), device=dev)
    if isinstance(cmd, dict):
        if key in cmd:
            v = cmd[key]
            return v.squeeze(-1) if v.dim() > 1 else v
        return torch.full((n,), float(default), device=dev)
    if isinstance(cmd, torch.Tensor):
        if cmd.dim() == 1:
            return cmd if idx == 0 else torch.full((n,), float(default), device=dev)
        if idx < cmd.shape[-1]:
            return cmd[:, idx]
    return torch.full((n,), float(default), device=dev)


def _base_height(state: Any) -> torch.Tensor:
    z = state.root_pos_w[:, 2]
    th = getattr(state, "terrain_height", None)
    if th is not None:
        return z - th.reshape(-1)
    return z


def track_lin_vel(state: Any, sigma: float = 0.25, track_y: bool = False) -> torch.Tensor:
    """Exponential linear velocity tracking in base frame (vx, optionally vy)."""
    cmd_vx = _cmd_val(state, "vx", 0, 0.0)
    err = (state.lin_vel_b[:, 0] - cmd_vx).pow(2)
    if track_y:
        cmd_vy = _cmd_val(state, "vy", 1, 0.0)
        err = err + (state.lin_vel_b[:, 1] - cmd_vy).pow(2)
    return torch.exp(-err / max(sigma * sigma, 1e-6))


def track_ang_vel(state: Any, sigma: float = 0.35) -> torch.Tensor:
    """Exponential yaw-rate tracking in base frame."""
    cmd_yaw = _cmd_val(state, "yaw", 4, 0.0)
    err = (state.ang_vel_b[:, 2] - cmd_yaw).pow(2)
    return torch.exp(-err / max(sigma * sigma, 1e-6))


def track_height(
    state: Any,
    target_height: float | None = None,
    sigma: float = 0.08,
) -> torch.Tensor:
    """Exponential base height tracking above local terrain."""
    h = _base_height(state)
    if target_height is not None:
        tgt = torch.full_like(h, float(target_height))
    else:
        tgt = _cmd_val(state, "height", 5, 0.54)
    return torch.exp(-(h - tgt).pow(2) / max(sigma * sigma, 1e-6))


def track_roll_pitch(state: Any, sigma: float = 0.18) -> torch.Tensor:
    """Exponential roll & pitch tracking against command (or upright 0)."""
    cmd_r = _cmd_val(state, "roll", 2, 0.0)
    cmd_p = _cmd_val(state, "pitch", 3, 0.0)
    err = (state.roll - cmd_r).pow(2) + (state.pitch - cmd_p).pow(2)
    return torch.exp(-err / max(sigma * sigma, 1e-6))


def orientation_flat(state: Any) -> torch.Tensor:
    """Quadratic upright penalty (negative reward when weight > 0 or positive cost when weight < 0)."""
    return state.roll.pow(2) + state.pitch.pow(2)


def pole_upright(
    state: Any,
    pole_group: str = "pole",
    cart_group: str = "cart",
    cart_penalty: float = 0.15,
) -> torch.Tensor:
    """Cartpole upright tracking reward using semantic joint groups."""
    pole_q = state.joint_pos(pole_group).squeeze(-1)
    pole_qd = state.joint_vel(pole_group).squeeze(-1)
    cart_x = state.joint_pos(cart_group).squeeze(-1)
    target_x = _cmd_val(state, "target_x", 0, 0.0)
    upright = torch.cos(pole_q)
    center = torch.exp(-(cart_x - target_x).pow(2) / 0.5)
    damp = -0.02 * pole_qd.pow(2)
    return upright + cart_penalty * center + damp


def action_rate(state: Any) -> torch.Tensor:
    """Squared L2 change between current and previous raw actions."""
    act = state.raw_action
    prev = getattr(state, "prev_action", None)
    if prev is None:
        return torch.zeros(act.shape[0], device=act.device)
    return (act - prev).pow(2).sum(dim=-1)


def action_smoothness(state: Any) -> torch.Tensor:
    """Second-order finite difference penalty ||a_t - 2 a_{t-1} + a_{t-2}||^2."""
    act = state.raw_action
    prev = getattr(state, "prev_action", None)
    prev2 = getattr(state, "prev_prev_action", None)
    if prev is None:
        return torch.zeros(act.shape[0], device=act.device)
    if prev2 is None:
        return (act - prev).pow(2).sum(dim=-1)
    return (act - 2.0 * prev + prev2).pow(2).sum(dim=-1)


def torque_l2(state: Any, group: str | None = None) -> torch.Tensor:
    """Squared motor torque regularization (whole robot or specific joint group)."""
    tau = state.motor_torque
    if group is not None and hasattr(state, "group_slice"):
        tau = tau[:, state.group_slice(group)]
    return tau.pow(2).sum(dim=-1)


def joint_vel_l2(state: Any, group: str | None = None) -> torch.Tensor:
    """Squared joint velocity regularization."""
    qd = state.joint_vel(group) if group is not None else state.joint_vel()
    return qd.pow(2).sum(dim=-1)


def alive(state: Any) -> torch.Tensor:
    """Constant survival bonus per step."""
    return torch.ones(state.root_pos_w.shape[0], device=state.root_pos_w.device)


def leg_symmetry(state: Any, legs_group: str = "legs") -> torch.Tensor:
    """Penalizes left-right leg asymmetry semantically by joint name or paired split."""
    q = state.joint_pos(legs_group)
    names: Sequence[str] | None = None
    if hasattr(state, "robot_spec") and state.robot_spec is not None:
        try:
            names = state.robot_spec.get_group(legs_group).joint_names
        except Exception:
            names = None
    elif hasattr(state, "joint_names"):
        try:
            names = state.joint_names(legs_group)
        except Exception:
            names = None
    if names is not None and len(names) == q.shape[-1]:
        name_to_idx = {n: i for i, n in enumerate(names)}
        diffs: list[torch.Tensor] = []
        for n, i in name_to_idx.items():
            if "_L_" in n:
                mirror = n.replace("_L_", "_R_")
                if mirror in name_to_idx:
                    diffs.append((q[:, i] - q[:, name_to_idx[mirror]]).pow(2))
        if diffs:
            return torch.stack(diffs, dim=-1).sum(dim=-1)
    half = q.shape[-1] // 2
    if half == 0:
        return torch.zeros(q.shape[0], device=q.device)
    return (q[:, :half] - q[:, half : 2 * half]).pow(2).sum(dim=-1)


def upper_hold(
    state: Any,
    group: str = "upper",
    target: Sequence[float] | None = None,
    sigma: float = 0.30,
) -> torch.Tensor:
    """Tracks/holds upper-body / turret-arm joints close to nominal pose."""
    q = state.joint_pos(group)
    if target is not None:
        tgt = torch.tensor(list(target), dtype=q.dtype, device=q.device).unsqueeze(0)
    elif hasattr(state, "robot_spec") and state.robot_spec is not None:
        try:
            def_pos = state.robot_spec.get_group(group).default_pos_tuple()
            tgt = torch.tensor(def_pos, dtype=q.dtype, device=q.device).unsqueeze(0)
        except Exception:
            tgt = torch.zeros_like(q)
    elif hasattr(state, "default_joint_pos"):
        tgt = state.default_joint_pos(group).unsqueeze(0)
    else:
        tgt = torch.zeros_like(q)
    err = (q - tgt).pow(2).sum(dim=-1)
    return torch.exp(-err / max(sigma * sigma, 1e-6))


# Clean composable factories for experiment configs
def make_track_lin_vel(sigma: float = 0.25, track_y: bool = False) -> Callable[[Any], torch.Tensor]:
    return lambda s: track_lin_vel(s, sigma=sigma, track_y=track_y)


def make_track_ang_vel(sigma: float = 0.35) -> Callable[[Any], torch.Tensor]:
    return lambda s: track_ang_vel(s, sigma=sigma)


def make_track_height(target_height: float | None = None, sigma: float = 0.08) -> Callable[[Any], torch.Tensor]:
    return lambda s: track_height(s, target_height=target_height, sigma=sigma)


def make_track_roll_pitch(sigma: float = 0.18) -> Callable[[Any], torch.Tensor]:
    return lambda s: track_roll_pitch(s, sigma=sigma)


def make_orientation_flat() -> Callable[[Any], torch.Tensor]:
    return orientation_flat


def make_pole_upright(
    pole_group: str = "pole", cart_group: str = "cart", cart_penalty: float = 0.15
) -> Callable[[Any], torch.Tensor]:
    return lambda s: pole_upright(s, pole_group=pole_group, cart_group=cart_group, cart_penalty=cart_penalty)


def make_action_rate() -> Callable[[Any], torch.Tensor]:
    return action_rate


def make_action_smoothness() -> Callable[[Any], torch.Tensor]:
    return action_smoothness


def make_torque_l2(group: str | None = None) -> Callable[[Any], torch.Tensor]:
    return lambda s: torque_l2(s, group=group)


def make_joint_vel_l2(group: str | None = None) -> Callable[[Any], torch.Tensor]:
    return lambda s: joint_vel_l2(s, group=group)


def make_alive() -> Callable[[Any], torch.Tensor]:
    return alive


def make_leg_symmetry(legs_group: str = "legs") -> Callable[[Any], torch.Tensor]:
    return lambda s: leg_symmetry(s, legs_group=legs_group)


def make_upper_hold(
    group: str = "upper", target: Sequence[float] | None = None, sigma: float = 0.30
) -> Callable[[Any], torch.Tensor]:
    return lambda s: upper_hold(s, group=group, target=target, sigma=sigma)
