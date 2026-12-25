"""域随机化（DR）固定入口 — wheel_biped_ref (6-DOF 轮足参考机器人)。

机制集中在此定义，开关与强度由每门课程 `config.py` 的 `enable_dr` 与 `dr_scale` 驱动。
"""

from __future__ import annotations

from typing import Any

from core.dr_pipeline import (
    ControlGainDR,
    DRPipeline,
    FrictionDR,
    MassPayloadDR,
    PushVelocityDR,
)
from core.robot_spec import RobotSpec


def build_dr_pipeline(cfg: Any, spec: RobotSpec) -> DRPipeline | None:
    """当课程启用 `enable_dr=True` 时构建轮足 DRPipeline；关闭时返回 None。"""
    if not bool(getattr(cfg, "enable_dr", False)):
        return None
    scale = max(0.0, float(getattr(cfg, "dr_scale", 1.0)))
    if scale <= 0.0:
        return None

    gain_span = min(0.45, 0.15 * scale)
    return DRPipeline(
        terms=[
            ControlGainDR(
                kp_range=(max(0.2, 1.0 - gain_span), 1.0 + gain_span),
                kd_range=(max(0.2, 1.0 - gain_span), 1.0 + gain_span),
                strength_range=(max(0.3, 1.0 - 0.12 * scale), 1.0 + 0.12 * scale),
                delay_prob=min(0.7, 0.35 * scale),
                scale_with_difficulty=True,
            ),
            PushVelocityDR(
                interval_s=5.0,
                max_vel_xy=0.25 * scale,
                scale_with_difficulty=True,
            ),
            MassPayloadDR(
                body_pattern="base_link",
                mass_delta_range=(-0.4 * scale, 0.4 * scale),
                min_mass=0.2,
                apply_once_at_init=True,
            ),
            FrictionDR(
                static_range=(0.5, 1.2),
                dynamic_range=(0.4, 1.0),
                apply_once_at_init=True,
            ),
        ],
        enabled=True,
        difficulty=min(1.0, scale),
    )
