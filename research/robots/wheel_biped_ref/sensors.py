"""传感器固定入口 — wheel_biped_ref (6-DOF 轮足参考机器人)。"""

from __future__ import annotations

from typing import Any

from core.robot_spec import RobotSpec
from core.sensors import ContactSensorSpec, EncoderSensorSpec, IMUSensorSpec, SensorSpec


def build_sensors(cfg: Any, spec: RobotSpec) -> list[SensorSpec]:
    """返回 wheel_biped_ref 的 IMU / 编码器 / 接触传感器配置。"""
    return [
        IMUSensorSpec(name="imu", gyro_noise_std=0.02, attitude_noise_std=0.01),
        EncoderSensorSpec(name="encoder", pos_noise_std=0.005, vel_noise_std=0.05),
        ContactSensorSpec(name="contact"),
    ]
