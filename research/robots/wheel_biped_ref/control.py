"""控制器与动作映射固定入口 — wheel_biped_ref (6-DOF 轮足参考机器人)。"""

from __future__ import annotations

from typing import Any

from core.control_pipeline import (
    CompositeActionMapper,
    CompositeController,
    ControlPipeline,
    DirectTorqueMapper,
    PositionPD,
    PositionResidualMapper,
    TorquePassthrough,
    VelocityPI,
    VelocityTargetMapper,
)
from core.robot_spec import RobotSpec


def build_control_pipeline(
    cfg: Any,
    spec: RobotSpec,
    *,
    control_mode: str = "default",
) -> ControlPipeline:
    """构建轮足控制器（默认双腿 PositionPD + 双轮 VelocityPI；支持 direct_torque 模式）。"""
    mode = str(control_mode or getattr(cfg, "control_mode", "default") or "default").lower()
    if mode == "direct_torque":
        mapper = CompositeActionMapper(
            [
                DirectTorqueMapper(group="legs", scale=0.8),
                DirectTorqueMapper(group="wheels", scale=0.8),
            ]
        )
        controller = CompositeController(
            controllers=[
                TorquePassthrough(group="legs"),
                TorquePassthrough(group="wheels"),
            ]
        )
    else:
        kp = float(getattr(cfg, "leg_kp", 65.0))
        kd = float(getattr(cfg, "leg_kd", 3.5))
        kv = float(getattr(cfg, "wheel_kv", 1.8))
        ki = float(getattr(cfg, "wheel_ki", 0.05))
        mapper = CompositeActionMapper(
            [
                PositionResidualMapper(group="legs", scale=0.5),
                VelocityTargetMapper(group="wheels", scale=0.6),
            ]
        )
        controller = CompositeController(
            controllers=[
                PositionPD(group="legs", kp=kp, kd=kd),
                VelocityPI(group="wheels", kv=kv, ki=ki),
            ]
        )
    return ControlPipeline(
        mapper=mapper,
        controller=controller,
        compile_fast=bool(getattr(cfg, "compile_control", False)),
    )
