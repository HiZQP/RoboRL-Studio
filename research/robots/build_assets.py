"""Programmatic generator for the 3 multi-morphology validation robots (URDF + MJCF + USD).

Generates geometrically and inertially identical URDF, MuJoCo MJCF (.xml), and Isaac Lab USD (.usd)
assets for:
  1. cartpole_demo   (2-DOF: cart_slider + pole_hinge, fixed rail)
  2. wheel_biped_ref (6-DOF: legs=[leg_L_hip, leg_L_knee, leg_R_hip, leg_R_knee], wheels=[wheel_L, wheel_R])
  3. arm_walker_8dof (8-DOF heterogeneous order: upper=[arm_yaw, arm_pitch], wheels=[wheel_R, wheel_L], legs=[leg_R_*, leg_L_*])

Run inside container with:
  PYTHONPATH=/workspace/v3/research /isaac_env/bin/python /workspace/v3/research/robots/build_assets.py [--skip-usd]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

ROBOTS_DIR = Path(__file__).resolve().parent


def _box_inertia(mass: float, sx: float, sy: float, sz: float) -> tuple[float, float, float]:
    ixx = mass * (sy * sy + sz * sz) / 12.0
    iyy = mass * (sx * sx + sz * sz) / 12.0
    izz = mass * (sx * sx + sy * sy) / 12.0
    return ixx, iyy, izz


def _cyl_inertia(mass: float, radius: float, length: float) -> tuple[float, float, float]:
    # Cylinder aligned with local Z axis
    ixx = mass * (3.0 * radius * radius + length * length) / 12.0
    iyy = ixx
    izz = 0.5 * mass * radius * radius
    return ixx, iyy, izz


def build_cartpole_files(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cart_m = 1.0
    cart_ixx, cart_iyy, cart_izz = _box_inertia(cart_m, 0.36, 0.24, 0.16)
    pole_m = 0.2
    pole_r, pole_l = 0.025, 0.80
    pole_ixx, pole_iyy, pole_izz = _cyl_inertia(pole_m, pole_r, pole_l)

    urdf = f"""<?xml version="1.0"?>
<robot name="cartpole_demo">
  <material name="rail_gray"><color rgba="0.35 0.38 0.42 1.0"/></material>
  <material name="cart_blue"><color rgba="0.18 0.52 0.86 1.0"/></material>
  <material name="pole_orange"><color rgba="0.95 0.45 0.15 1.0"/></material>

  <link name="rail_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="5.0"/>
      <inertia ixx="0.02" iyy="1.0" izz="1.0" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="6.4 0.05 0.05"/></geometry>
      <material name="rail_gray"/>
    </visual>
  </link>

  <link name="cart_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{cart_m}"/>
      <inertia ixx="{cart_ixx:.6f}" iyy="{cart_iyy:.6f}" izz="{cart_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.36 0.24 0.16"/></geometry>
      <material name="cart_blue"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.36 0.24 0.16"/></geometry>
    </collision>
  </link>

  <joint name="cart_slider" type="prismatic">
    <parent link="rail_link"/>
    <child link="cart_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-3.0" upper="3.0" effort="50.0" velocity="10.0"/>
    <dynamics damping="0.1" friction="0.0"/>
  </joint>

  <link name="pole_link">
    <inertial>
      <origin xyz="0 0 0.40" rpy="0 0 0"/>
      <mass value="{pole_m}"/>
      <inertia ixx="{pole_ixx:.6f}" iyy="{pole_iyy:.6f}" izz="{pole_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.40" rpy="0 0 0"/>
      <geometry><cylinder radius="{pole_r}" length="{pole_l}"/></geometry>
      <material name="pole_orange"/>
    </visual>
    <collision>
      <origin xyz="0 0 0.40" rpy="0 0 0"/>
      <geometry><cylinder radius="{pole_r}" length="{pole_l}"/></geometry>
    </collision>
  </link>

  <joint name="pole_hinge" type="revolute">
    <parent link="cart_link"/>
    <child link="pole_link"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.14159" upper="3.14159" effort="20.0" velocity="20.0"/>
    <dynamics damping="0.01" friction="0.0"/>
  </joint>
</robot>
"""

    mjcf = f"""<mujoco model="cartpole_demo">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
    <global offwidth="960" offheight="540"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.16 0.19 0.24" rgb2="0.22 0.26 0.32" width="512" height="512"/>
    <material name="floor_mat" texture="grid" texrepeat="16 16" reflectance="0.15"/>
    <material name="rail_mat" rgba="0.35 0.38 0.42 1"/>
    <material name="cart_mat" rgba="0.18 0.52 0.86 1"/>
    <material name="pole_mat" rgba="0.95 0.45 0.15 1"/>
  </asset>
  <worldbody>
    <light pos="0 -3 4" dir="0 0.6 -0.8" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="20 20 0.1" material="floor_mat"/>
    <body name="rail_link" pos="0 0 1.0">
      <geom name="rail_geom" type="box" size="3.2 0.025 0.025" material="rail_mat" contype="0" conaffinity="0"/>
      <body name="cart_link" pos="0 0 0">
        <joint name="cart_slider" type="slide" axis="1 0 0" limited="true" range="-3.0 3.0" damping="0.1"/>
        <inertial pos="0 0 0" mass="{cart_m}" diaginertia="{cart_ixx:.6f} {cart_iyy:.6f} {cart_izz:.6f}"/>
        <geom name="cart_geom" type="box" size="0.18 0.12 0.08" material="cart_mat"/>
        <body name="pole_link" pos="0 0 0.08">
          <joint name="pole_hinge" type="hinge" axis="0 1 0" limited="true" range="-3.14159 3.14159" damping="0.01"/>
          <inertial pos="0 0 0.40" mass="{pole_m}" diaginertia="{pole_ixx:.6f} {pole_iyy:.6f} {pole_izz:.6f}"/>
          <geom name="pole_geom" type="cylinder" fromto="0 0 0 0 0 0.80" size="{pole_r}" material="pole_mat"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="cart_slider_act" joint="cart_slider" ctrlrange="-50.0 50.0"/>
    <motor name="pole_hinge_act" joint="pole_hinge" ctrlrange="-20.0 20.0"/>
  </actuator>
</mujoco>
"""
    urdf_path = out_dir / "cartpole_demo.urdf"
    mjcf_path = out_dir / "cartpole_demo.xml"
    urdf_path.write_text(urdf, encoding="utf-8")
    mjcf_path.write_text(mjcf, encoding="utf-8")
    return urdf_path, mjcf_path


def _wheel_biped_links_urdf(include_upper_arm: bool = False) -> str:
    base_m = 8.0
    b_ixx, b_iyy, b_izz = _box_inertia(base_m, 0.32, 0.28, 0.16)
    thigh_m = 1.2
    t_ixx, t_iyy, t_izz = _box_inertia(thigh_m, 0.055, 0.055, 0.24)
    shin_m = 1.0
    s_ixx, s_iyy, s_izz = _box_inertia(shin_m, 0.045, 0.045, 0.24)
    wheel_m = 1.0
    w_r, w_w = 0.10, 0.048
    w_ixx, w_iyy, w_izz = _cyl_inertia(wheel_m, w_r, w_w)

    turret_m = 0.8
    tu_ixx, tu_iyy, tu_izz = _cyl_inertia(turret_m, 0.06, 0.06)
    arm_m = 0.7
    a_ixx, a_iyy, a_izz = _box_inertia(arm_m, 0.28, 0.05, 0.05)

    def leg_block(side: str, y_sign: float) -> str:
        hip_y = 0.175 * y_sign
        wheel_y = 0.045 * y_sign
        color = "leg_cyan" if side == "L" else "leg_teal"
        return f"""
  <link name="thigh_{side}">
    <inertial>
      <origin xyz="0 0 -0.12" rpy="0 0 0"/>
      <mass value="{thigh_m}"/>
      <inertia ixx="{t_ixx:.6f}" iyy="{t_iyy:.6f}" izz="{t_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 -0.12" rpy="0 0 0"/>
      <geometry><box size="0.055 0.055 0.24"/></geometry>
      <material name="{color}"/>
    </visual>
    <collision>
      <origin xyz="0 0 -0.12" rpy="0 0 0"/>
      <geometry><box size="0.055 0.055 0.24"/></geometry>
    </collision>
  </link>
  <joint name="leg_{side}_hip" type="revolute">
    <parent link="base_link"/>
    <child link="thigh_{side}"/>
    <origin xyz="0 {hip_y:.4f} -0.04" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.4" effort="60.0" velocity="15.0"/>
    <dynamics damping="0.05" friction="0.0"/>
  </joint>

  <link name="shin_{side}">
    <inertial>
      <origin xyz="0 0 -0.12" rpy="0 0 0"/>
      <mass value="{shin_m}"/>
      <inertia ixx="{s_ixx:.6f}" iyy="{s_iyy:.6f}" izz="{s_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 -0.12" rpy="0 0 0"/>
      <geometry><box size="0.045 0.045 0.24"/></geometry>
      <material name="shin_silver"/>
    </visual>
    <collision>
      <origin xyz="0 0 -0.12" rpy="0 0 0"/>
      <geometry><box size="0.045 0.045 0.24"/></geometry>
    </collision>
  </link>
  <joint name="leg_{side}_knee" type="revolute">
    <parent link="thigh_{side}"/>
    <child link="shin_{side}"/>
    <origin xyz="0 0 -0.24" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="-0.15" effort="60.0" velocity="15.0"/>
    <dynamics damping="0.05" friction="0.0"/>
  </joint>

  <link name="wheel_{side}_link">
    <inertial>
      <origin xyz="0 0 0" rpy="1.57079632679 0 0"/>
      <mass value="{wheel_m}"/>
      <inertia ixx="{w_ixx:.6f}" iyy="{w_iyy:.6f}" izz="{w_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="1.57079632679 0 0"/>
      <geometry><cylinder radius="{w_r}" length="{w_w}"/></geometry>
      <material name="wheel_dark"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.57079632679 0 0"/>
      <geometry><cylinder radius="{w_r}" length="{w_w}"/></geometry>
    </collision>
  </link>
  <joint name="wheel_{side}" type="continuous">
    <parent link="shin_{side}"/>
    <child link="wheel_{side}_link"/>
    <origin xyz="0 {wheel_y:.4f} -0.24" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit effort="25.0" velocity="30.0"/>
    <dynamics damping="0.02" friction="0.0"/>
  </joint>
"""

    upper_block = ""
    if include_upper_arm:
        upper_block = f"""
  <link name="turret_link">
    <inertial>
      <origin xyz="0 0 0.03" rpy="0 0 0"/>
      <mass value="{turret_m}"/>
      <inertia ixx="{tu_ixx:.6f}" iyy="{tu_iyy:.6f}" izz="{tu_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0.03" rpy="0 0 0"/>
      <geometry><cylinder radius="0.06" length="0.06"/></geometry>
      <material name="arm_gold"/>
    </visual>
    <collision>
      <origin xyz="0 0 0.03" rpy="0 0 0"/>
      <geometry><cylinder radius="0.06" length="0.06"/></geometry>
    </collision>
  </link>
  <joint name="arm_yaw" type="revolute">
    <parent link="base_link"/>
    <child link="turret_link"/>
    <origin xyz="0 0 0.08" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.57" upper="1.57" effort="20.0" velocity="10.0"/>
    <dynamics damping="0.05" friction="0.0"/>
  </joint>

  <link name="arm_link">
    <inertial>
      <origin xyz="0.14 0 0" rpy="0 0 0"/>
      <mass value="{arm_m}"/>
      <inertia ixx="{a_ixx:.6f}" iyy="{a_iyy:.6f}" izz="{a_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0.14 0 0" rpy="0 0 0"/>
      <geometry><box size="0.28 0.05 0.05"/></geometry>
      <material name="arm_red"/>
    </visual>
    <collision>
      <origin xyz="0.14 0 0" rpy="0 0 0"/>
      <geometry><box size="0.28 0.05 0.05"/></geometry>
    </collision>
  </link>
  <joint name="arm_pitch" type="revolute">
    <parent link="turret_link"/>
    <child link="arm_link"/>
    <origin xyz="0 0 0.06" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.2" effort="20.0" velocity="10.0"/>
    <dynamics damping="0.05" friction="0.0"/>
  </joint>
"""

    robot_name = "arm_walker_8dof" if include_upper_arm else "wheel_biped_ref"
    # Deliberately place upper arm first & right leg before left leg on arm_walker_8dof
    body_order = (
        upper_block + leg_block("R", -1.0) + leg_block("L", 1.0)
        if include_upper_arm
        else leg_block("L", 1.0) + leg_block("R", -1.0)
    )
    return f"""<?xml version="1.0"?>
<robot name="{robot_name}">
  <material name="chassis_slate"><color rgba="0.18 0.24 0.34 1.0"/></material>
  <material name="leg_cyan"><color rgba="0.15 0.68 0.85 1.0"/></material>
  <material name="leg_teal"><color rgba="0.12 0.56 0.72 1.0"/></material>
  <material name="shin_silver"><color rgba="0.72 0.76 0.82 1.0"/></material>
  <material name="wheel_dark"><color rgba="0.12 0.13 0.16 1.0"/></material>
  <material name="arm_gold"><color rgba="0.92 0.72 0.20 1.0"/></material>
  <material name="arm_red"><color rgba="0.88 0.28 0.22 1.0"/></material>

  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{base_m}"/>
      <inertia ixx="{b_ixx:.6f}" iyy="{b_iyy:.6f}" izz="{b_izz:.6f}" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.32 0.28 0.16"/></geometry>
      <material name="chassis_slate"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.32 0.28 0.16"/></geometry>
    </collision>
  </link>
{body_order}
</robot>
"""


def _wheel_biped_mjcf(include_upper_arm: bool = False) -> str:
    base_m = 8.0
    b_ixx, b_iyy, b_izz = _box_inertia(base_m, 0.32, 0.28, 0.16)
    thigh_m = 1.2
    t_ixx, t_iyy, t_izz = _box_inertia(thigh_m, 0.055, 0.055, 0.24)
    shin_m = 1.0
    s_ixx, s_iyy, s_izz = _box_inertia(shin_m, 0.045, 0.045, 0.24)
    wheel_m = 1.0
    w_r, w_w = 0.10, 0.048
    w_ixx, w_iyy, w_izz = _cyl_inertia(wheel_m, w_r, w_w)

    turret_m = 0.8
    tu_ixx, tu_iyy, tu_izz = _cyl_inertia(turret_m, 0.06, 0.06)
    arm_m = 0.7
    a_ixx, a_iyy, a_izz = _box_inertia(arm_m, 0.28, 0.05, 0.05)

    def leg_xml(side: str, y_sign: float) -> str:
        hip_y = 0.175 * y_sign
        wheel_y = 0.045 * y_sign
        mat = "leg_cyan" if side == "L" else "leg_teal"
        return f"""
      <body name="thigh_{side}" pos="0 {hip_y:.4f} -0.04">
        <joint name="leg_{side}_hip" type="hinge" axis="0 1 0" limited="true" range="-1.2 1.4" damping="0.05"/>
        <inertial pos="0 0 -0.12" mass="{thigh_m}" diaginertia="{t_ixx:.6f} {t_iyy:.6f} {t_izz:.6f}"/>
        <geom name="thigh_{side}_geom" type="box" pos="0 0 -0.12" size="0.0275 0.0275 0.12" material="{mat}"/>
        <body name="shin_{side}" pos="0 0 -0.24">
          <joint name="leg_{side}_knee" type="hinge" axis="0 1 0" limited="true" range="-2.2 -0.15" damping="0.05"/>
          <inertial pos="0 0 -0.12" mass="{shin_m}" diaginertia="{s_ixx:.6f} {s_iyy:.6f} {s_izz:.6f}"/>
          <geom name="shin_{side}_geom" type="box" pos="0 0 -0.12" size="0.0225 0.0225 0.12" material="shin_silver"/>
          <body name="wheel_{side}_link" pos="0 {wheel_y:.4f} -0.24">
            <joint name="wheel_{side}" type="hinge" axis="0 1 0" limited="false" damping="0.02"/>
            <inertial pos="0 0 0" mass="{wheel_m}" diaginertia="{w_ixx:.6f} {w_izz:.6f} {w_iyy:.6f}"/>
            <geom name="wheel_{side}_geom" type="cylinder" size="{w_r} {w_w/2:.4f}" quat="0.7071068 0.7071068 0 0" material="wheel_dark" friction="1.1 0.005 0.0001"/>
            <geom name="wheel_{side}_spoke" type="box" size="0.08 0.026 0.012" material="spoke_accent" contype="0" conaffinity="0"/>
          </body>
        </body>
      </body>"""

    upper_xml = ""
    upper_act = ""
    if include_upper_arm:
        upper_xml = f"""
      <body name="turret_link" pos="0 0 0.08">
        <joint name="arm_yaw" type="hinge" axis="0 0 1" limited="true" range="-1.57 1.57" damping="0.05"/>
        <inertial pos="0 0 0.03" mass="{turret_m}" diaginertia="{tu_ixx:.6f} {tu_iyy:.6f} {tu_izz:.6f}"/>
        <geom name="turret_geom" type="cylinder" pos="0 0 0.03" size="0.06 0.03" material="arm_gold"/>
        <body name="arm_link" pos="0 0 0.06">
          <joint name="arm_pitch" type="hinge" axis="0 1 0" limited="true" range="-1.2 1.2" damping="0.05"/>
          <inertial pos="0.14 0 0" mass="{arm_m}" diaginertia="{a_ixx:.6f} {a_iyy:.6f} {a_izz:.6f}"/>
          <geom name="arm_geom" type="box" pos="0.14 0 0" size="0.14 0.025 0.025" material="arm_red"/>
        </body>
      </body>"""
        upper_act = """
    <motor name="arm_yaw_act" joint="arm_yaw" ctrlrange="-20.0 20.0"/>
    <motor name="arm_pitch_act" joint="arm_pitch" ctrlrange="-20.0 20.0"/>"""

    robot_name = "arm_walker_8dof" if include_upper_arm else "wheel_biped_ref"
    bodies = (
        upper_xml + leg_xml("R", -1.0) + leg_xml("L", 1.0)
        if include_upper_arm
        else leg_xml("L", 1.0) + leg_xml("R", -1.0)
    )
    actuators = (
        upper_act
        + """
    <motor name="wheel_R_act" joint="wheel_R" ctrlrange="-25.0 25.0"/>
    <motor name="wheel_L_act" joint="wheel_L" ctrlrange="-25.0 25.0"/>
    <motor name="leg_R_hip_act" joint="leg_R_hip" ctrlrange="-60.0 60.0"/>
    <motor name="leg_R_knee_act" joint="leg_R_knee" ctrlrange="-60.0 60.0"/>
    <motor name="leg_L_hip_act" joint="leg_L_hip" ctrlrange="-60.0 60.0"/>
    <motor name="leg_L_knee_act" joint="leg_L_knee" ctrlrange="-60.0 60.0"/>"""
        if include_upper_arm
        else """
    <motor name="leg_L_hip_act" joint="leg_L_hip" ctrlrange="-60.0 60.0"/>
    <motor name="leg_L_knee_act" joint="leg_L_knee" ctrlrange="-60.0 60.0"/>
    <motor name="leg_R_hip_act" joint="leg_R_hip" ctrlrange="-60.0 60.0"/>
    <motor name="leg_R_knee_act" joint="leg_R_knee" ctrlrange="-60.0 60.0"/>
    <motor name="wheel_L_act" joint="wheel_L" ctrlrange="-25.0 25.0"/>
    <motor name="wheel_R_act" joint="wheel_R" ctrlrange="-25.0 25.0"/>"""
    )

    return f"""<mujoco model="{robot_name}">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.36 0.36 0.38" specular="0.25 0.25 0.25"/>
    <global offwidth="960" offheight="540"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.14 0.17 0.22" rgb2="0.20 0.24 0.30" width="512" height="512"/>
    <material name="floor_mat" texture="grid" texrepeat="24 24" reflectance="0.12"/>
    <material name="chassis_slate" rgba="0.18 0.26 0.38 1"/>
    <material name="front_led" rgba="0.20 0.92 0.65 1"/>
    <material name="leg_cyan" rgba="0.15 0.68 0.85 1"/>
    <material name="leg_teal" rgba="0.12 0.56 0.72 1"/>
    <material name="shin_silver" rgba="0.72 0.76 0.82 1"/>
    <material name="wheel_dark" rgba="0.11 0.12 0.15 1"/>
    <material name="spoke_accent" rgba="0.95 0.62 0.18 1"/>
    <material name="arm_gold" rgba="0.92 0.72 0.20 1"/>
    <material name="arm_red" rgba="0.88 0.28 0.22 1"/>
  </asset>
  <worldbody>
    <light pos="2 -3 5" dir="-0.3 0.5 -0.8" diffuse="0.9 0.9 0.9"/>
    <light pos="-2 3 4" dir="0.3 -0.5 -0.8" diffuse="0.4 0.45 0.5"/>
    <geom name="floor" type="plane" size="40 40 0.1" material="floor_mat" friction="1.1 0.005 0.0001"/>
    <body name="base_link" pos="0 0 0.56">
      <freejoint name="root_free"/>
      <inertial pos="0 0 0" mass="{base_m}" diaginertia="{b_ixx:.6f} {b_iyy:.6f} {b_izz:.6f}"/>
      <geom name="chassis_geom" type="box" size="0.16 0.14 0.08" material="chassis_slate"/>
      <geom name="front_marker" type="box" pos="0.165 0 0.02" size="0.01 0.08 0.018" material="front_led" contype="0" conaffinity="0"/>
{bodies}
    </body>
  </worldbody>
  <actuator>{actuators}
  </actuator>
</mujoco>
"""


def build_wheel_biped_files(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = out_dir / "wheel_biped_ref.urdf"
    mjcf_path = out_dir / "wheel_biped_ref.xml"
    urdf_path.write_text(_wheel_biped_links_urdf(include_upper_arm=False), encoding="utf-8")
    mjcf_path.write_text(_wheel_biped_mjcf(include_upper_arm=False), encoding="utf-8")
    return urdf_path, mjcf_path


def build_arm_walker_files(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = out_dir / "arm_walker_8dof.urdf"
    mjcf_path = out_dir / "arm_walker_8dof.xml"
    urdf_path.write_text(_wheel_biped_links_urdf(include_upper_arm=True), encoding="utf-8")
    mjcf_path.write_text(_wheel_biped_mjcf(include_upper_arm=True), encoding="utf-8")
    return urdf_path, mjcf_path


def convert_all_to_usd(specs: list[tuple[str, Path, bool]]) -> None:
    """Convert generated URDFs to PhysX-ready USD files using Isaac Lab's UrdfConverter."""
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher({"headless": True})
    sim_app = app_launcher.app
    try:
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

        for name, urdf_path, fix_base in specs:
            usd_dir = urdf_path.parent
            usd_name = f"{name}.usd"
            cfg = UrdfConverterCfg(
                asset_path=str(urdf_path),
                usd_dir=str(usd_dir),
                usd_file_name=usd_name,
                force_usd_conversion=True,
                make_instanceable=True,
                fix_base=fix_base,
                merge_fixed_joints=False,
                joint_drive=UrdfConverterCfg.JointDriveCfg(
                    drive_type="force",
                    target_type="none",
                    gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
                ),
            )
            converter = UrdfConverter(cfg)
            print(f"[build_assets] Converted {name} -> {converter.usd_path}")
    finally:
        sim_app.close()


def verify_mujoco_models(mjcf_paths: list[Path]) -> None:
    import mujoco

    for p in mjcf_paths:
        m = mujoco.MjModel.from_xml_path(str(p))
        d = mujoco.MjData(m)
        for _ in range(50):
            mujoco.mj_step(m, d)
        jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
        bnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        print(f"[mujoco OK] {p.name}: njnt={m.njnt} nu={m.nu} joints={jnames} bodies={bnames}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-usd", action="store_true")
    args = parser.parse_args()

    cp_urdf, cp_xml = build_cartpole_files(ROBOTS_DIR / "cartpole_demo")
    wb_urdf, wb_xml = build_wheel_biped_files(ROBOTS_DIR / "wheel_biped_ref")
    aw_urdf, aw_xml = build_arm_walker_files(ROBOTS_DIR / "arm_walker_8dof")
    print("[build_assets] Wrote URDF + MJCF files for all 3 robots.")

    verify_mujoco_models([cp_xml, wb_xml, aw_xml])

    if not args.skip_usd:
        convert_all_to_usd(
            [
                ("cartpole_demo", cp_urdf, True),
                ("wheel_biped_ref", wb_urdf, False),
                ("arm_walker_8dof", aw_urdf, False),
            ]
        )


if __name__ == "__main__":
    main()
