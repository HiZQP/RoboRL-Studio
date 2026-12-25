"""Morphology-agnostic pure-function termination conditions."""

from __future__ import annotations

from typing import Any, Callable

import torch


def tilt_limit(state: Any, max_tilt_rad: float = 0.95) -> torch.Tensor:
    """Terminates when roll or pitch exceeds max_tilt_rad."""
    return (state.roll.abs() > max_tilt_rad) | (state.pitch.abs() > max_tilt_rad)


def height_bounds(state: Any, min_height: float = 0.22, max_height: float = 1.25) -> torch.Tensor:
    """Terminates when base height above terrain falls outside [min_height, max_height]."""
    z = state.root_pos_w[:, 2]
    th = getattr(state, "terrain_height", None)
    h = z - th.reshape(-1) if th is not None else z
    return (h < min_height) | (h > max_height)


def pole_angle_limit(
    state: Any,
    max_angle_rad: float = 0.45,
    max_cart_pos: float = 2.4,
    pole_group: str = "pole",
    cart_group: str = "cart",
) -> torch.Tensor:
    """Terminates cartpole when pole tips past max_angle_rad or cart exceeds rail bounds."""
    pole_q = state.joint_pos(pole_group).squeeze(-1)
    cart_x = state.joint_pos(cart_group).squeeze(-1)
    return (pole_q.abs() > max_angle_rad) | (cart_x.abs() > max_cart_pos)


def illegal_contact(state: Any, sensor_name: str = "contact", group: str = "illegal") -> torch.Tensor:
    """Terminates on illegal body contact reported by ContactSensor."""
    n = state.root_pos_w.shape[0]
    dev = state.root_pos_w.device
    try:
        cdata = state.sensor(sensor_name)
    except Exception:
        return torch.zeros(n, dtype=torch.bool, device=dev)
    if not isinstance(cdata, dict):
        return torch.zeros(n, dtype=torch.bool, device=dev)
    for key in (f"{group}_contact", f"{group}", "illegal_contact", "illegal"):
        if key in cdata:
            v = cdata[key]
            if isinstance(v, torch.Tensor):
                return (v.any(dim=-1) if v.dim() > 1 else v).to(dtype=torch.bool)
    return torch.zeros(n, dtype=torch.bool, device=dev)


def terrain_boundary_complete(state: Any, max_radius: float = 14.0) -> torch.Tensor:
    """Completion trigger (for truncation/reset) when robot leaves the local terrain patch."""
    origins = getattr(state, "env_origins", None)
    xy = state.root_pos_w[:, :2]
    if origins is not None:
        xy = xy - origins[:, :2]
    return torch.linalg.norm(xy, dim=-1) > max_radius


def make_tilt_limit(max_tilt_rad: float = 0.95) -> Callable[[Any], torch.Tensor]:
    return lambda s: tilt_limit(s, max_tilt_rad=max_tilt_rad)


def make_height_bounds(min_height: float = 0.22, max_height: float = 1.25) -> Callable[[Any], torch.Tensor]:
    return lambda s: height_bounds(s, min_height=min_height, max_height=max_height)


def make_pole_angle_limit(
    max_angle_rad: float = 0.45,
    max_cart_pos: float = 2.4,
    pole_group: str = "pole",
    cart_group: str = "cart",
) -> Callable[[Any], torch.Tensor]:
    return lambda s: pole_angle_limit(
        s, max_angle_rad=max_angle_rad, max_cart_pos=max_cart_pos, pole_group=pole_group, cart_group=cart_group
    )


def make_illegal_contact(sensor_name: str = "contact", group: str = "illegal") -> Callable[[Any], torch.Tensor]:
    return lambda s: illegal_contact(s, sensor_name=sensor_name, group=group)


def make_terrain_boundary_complete(max_radius: float = 14.0) -> Callable[[Any], torch.Tensor]:
    return lambda s: terrain_boundary_complete(s, max_radius=max_radius)
