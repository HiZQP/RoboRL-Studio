"""Terrain generators with fast GPU height_at(xy), multi-point spawn_height_at(), and Isaac Lab spawning."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch


class BaseTerrain:
    """Base terrain interface supporting analytic GPU height queries and Isaac Lab spawn."""

    name: str = "base"
    global_paths: tuple[str, ...] = ("/World/Ground",)

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def spawn_height_at(
        self,
        xy: torch.Tensor,
        footprint_xy: Sequence[tuple[float, float]] | torch.Tensor | None = None,
        yaw: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Compute safe ground elevation as the max of center + yaw-rotated support footprint points.

        Args:
            xy: World XY centers of shape ``[N, 2]`` (or ``[2]``).
            footprint_xy: Optional base-frame ``(dx, dy)`` offsets for wheels/feet ``[(x, y), ...]`` or ``[K, 2]``.
            yaw: Optional base yaw angle(s) in radians (scalar or ``[N]``).

        Returns:
            Tensor of shape ``[N]`` (or scalar matching ``xy.shape[:-1]``) giving the maximum terrain height
            across the center and every support contact point so no uphill wheel/foot spawns underground.
        """
        squeeze_1d = xy.dim() == 1
        centers = xy.unsqueeze(0) if squeeze_1d else xy  # [N, 2]
        center_h = self.height_at(centers)  # [N]

        if footprint_xy is None:
            return center_h.squeeze(0) if squeeze_1d else center_h

        fp = (
            footprint_xy.to(device=centers.device, dtype=centers.dtype)
            if isinstance(footprint_xy, torch.Tensor)
            else torch.as_tensor(list(footprint_xy), device=centers.device, dtype=centers.dtype)
        )
        if fp.numel() == 0:
            return center_h.squeeze(0) if squeeze_1d else center_h
        fp = fp.reshape(-1, 2)  # [K, 2]

        n = centers.shape[0]
        k = fp.shape[0]
        if yaw is not None:
            yaw_t = (
                yaw.to(device=centers.device, dtype=centers.dtype)
                if isinstance(yaw, torch.Tensor)
                else torch.full((n,), float(yaw), device=centers.device, dtype=centers.dtype)
            ).reshape(n, 1)
            cos_y = torch.cos(yaw_t)  # [N, 1]
            sin_y = torch.sin(yaw_t)  # [N, 1]
            dx = fp[:, 0].unsqueeze(0)  # [1, K]
            dy = fp[:, 1].unsqueeze(0)  # [1, K]
            rx = cos_y * dx - sin_y * dy
            ry = sin_y * dx + cos_y * dy
            offsets = torch.stack([rx, ry], dim=-1)  # [N, K, 2]
        else:
            offsets = fp.unsqueeze(0).expand(n, k, 2)  # [N, K, 2]

        world_pts = centers.unsqueeze(1) + offsets  # [N, K, 2]
        fp_h = self.height_at(world_pts)  # [N, K]
        all_h = torch.cat([center_h.unsqueeze(-1), fp_h], dim=-1)  # [N, K+1]
        max_h = all_h.amax(dim=-1)  # [N]
        return max_h.squeeze(0) if squeeze_1d else max_h

    def spawn(self, scene: Any = None, env: Any = None, *, prim_path: str = "/World/Ground") -> list[str]:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name}


class FlatTerrain(BaseTerrain):
    """Flat horizontal ground plane at z = 0."""

    name: str = "flat"

    def __init__(self, static_friction: float = 1.0, dynamic_friction: float = 1.0) -> None:
        self.static_friction = float(static_friction)
        self.dynamic_friction = float(dynamic_friction)

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.zeros(xy.shape[:-1], device=xy.device, dtype=xy.dtype)

    def spawn(self, scene: Any = None, env: Any = None, *, prim_path: str = "/World/Ground") -> list[str]:
        import isaaclab.sim as sim_utils

        cfg = sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=self.static_friction,
                dynamic_friction=self.dynamic_friction,
                restitution=0.0,
            )
        )
        cfg.func(prim_path, cfg)
        self.global_paths = (prim_path,)
        return [prim_path]


class MixedResearchTerrain(BaseTerrain):
    """Analytic mixed terrain (gentle slopes + cross-slope ridge + uneven bumps).

    Provides an exact GPU `height_at(xy)` query, multi-point `spawn_height_at()`, optional
    smooth flat origin pad (`spawn_flat_radius_m`), and spawns the matching triangle mesh in Isaac Lab.
    """

    name: str = "mixed_research"

    def __init__(
        self,
        size_x: float = 80.0,
        size_y: float = 80.0,
        resolution: float = 0.25,
        slope_amp: float = 0.12,
        slope_period: float = 12.0,
        ridge_amp: float = 0.06,
        ridge_period: float = 10.0,
        bump_amp: float = 0.025,
        spawn_flat_radius_m: float = 0.0,
        spawn_blend_m: float = 1.0,
        static_friction: float = 1.0,
        dynamic_friction: float = 1.0,
    ) -> None:
        self.size_x = float(size_x)
        self.size_y = float(size_y)
        self.resolution = float(resolution)
        self.slope_amp = float(slope_amp)
        self.slope_period = float(slope_period)
        self.ridge_amp = float(ridge_amp)
        self.ridge_period = float(ridge_period)
        self.bump_amp = float(bump_amp)
        self.spawn_flat_radius_m = float(max(0.0, spawn_flat_radius_m))
        self.spawn_blend_m = float(max(1e-3, spawn_blend_m))
        self.static_friction = float(static_friction)
        self.dynamic_friction = float(dynamic_friction)

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        x = xy[..., 0]
        y = xy[..., 1]
        kx = 2.0 * math.pi / max(self.slope_period, 1e-3)
        ky = 2.0 * math.pi / max(self.ridge_period, 1e-3)
        z_slope = self.slope_amp * torch.sin(kx * x)
        z_ridge = self.ridge_amp * torch.sin(ky * y) * torch.cos(0.5 * kx * x)
        z_bumps = self.bump_amp * (
            0.6 * torch.sin(1.3 * x) * torch.cos(1.1 * y)
            + 0.4 * torch.sin(2.1 * x + 1.5 * y)
        )
        z = z_slope + z_ridge + z_bumps
        if self.spawn_flat_radius_m > 0.0:
            r = torch.sqrt(x * x + y * y + 1e-12)
            t = torch.clamp((r - self.spawn_flat_radius_m) / self.spawn_blend_m, 0.0, 1.0)
            smooth = t * t * (3.0 - 2.0 * t)
            z = z * smooth
        return z

    def build_trimesh(self) -> Any:
        import trimesh

        nx = max(4, int(round(self.size_x / self.resolution)) + 1)
        ny = max(4, int(round(self.size_y / self.resolution)) + 1)
        xs = np.linspace(-0.5 * self.size_x, 0.5 * self.size_x, nx, dtype=np.float32)
        ys = np.linspace(-0.5 * self.size_y, 0.5 * self.size_y, ny, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        xy = torch.from_numpy(np.stack([gx, gy], axis=-1))
        gz = self.height_at(xy).numpy()

        verts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
        i_idx = np.arange(nx - 1)[:, None]
        j_idx = np.arange(ny - 1)[None, :]
        v00 = (i_idx * ny + j_idx).reshape(-1)
        v10 = ((i_idx + 1) * ny + j_idx).reshape(-1)
        v01 = (i_idx * ny + (j_idx + 1)).reshape(-1)
        v11 = ((i_idx + 1) * ny + (j_idx + 1)).reshape(-1)
        tri1 = np.stack([v00, v10, v11], axis=-1)
        tri2 = np.stack([v00, v11, v01], axis=-1)
        faces = np.concatenate([tri1, tri2], axis=0)
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def spawn(self, scene: Any = None, env: Any = None, *, prim_path: str = "/World/Ground") -> list[str]:
        import isaaclab.sim as sim_utils
        from isaaclab.terrains.utils import create_prim_from_mesh

        mesh = self.build_trimesh()
        phys_mat = sim_utils.RigidBodyMaterialCfg(
            static_friction=self.static_friction,
            dynamic_friction=self.dynamic_friction,
            restitution=0.0,
        )
        vis_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.17, 0.22), roughness=0.8)
        create_prim_from_mesh(
            prim_path,
            mesh,
            visual_material=vis_mat,
            physics_material=phys_mat,
        )
        self.global_paths = (prim_path,)
        return [prim_path]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size_x": self.size_x,
            "size_y": self.size_y,
            "resolution": self.resolution,
            "slope_amp": self.slope_amp,
            "ridge_amp": self.ridge_amp,
            "bump_amp": self.bump_amp,
            "spawn_flat_radius_m": self.spawn_flat_radius_m,
            "spawn_blend_m": self.spawn_blend_m,
        }
