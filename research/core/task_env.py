"""Morphology-agnostic GPU VecEnv (`TaskEnv`) and clean `RobotState` namespace.

Composes:
  RobotSpec + SensorPipeline + ObsPipeline + ControlPipeline
  + functional rewards + terminations + truncations + command_sampler
  + terrain + disturbance hooks

Zero hardcoded joint counts, joint orders, or robot names!
All Isaac Lab imports are lazy so `core.task_env` imports cleanly without Kit.
Supports both `sim_backend="isaac"` (wrapping Isaac Lab DirectRLEnv) and
`sim_backend="mock"` (fast pure-PyTorch kinematics for unit tests).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import torch

from core.control_pipeline import ControlPipeline
from core.obs_pipeline import ObsPipeline
from core.robot_spec import RobotSpec
from core.sensors import (
    SensorPipeline,
    SensorSpec,
    quat_rotate_inverse,
    quat_to_euler_xyz,
)


# ---------------------------------------------------------------------------
# Clean RobotState namespace passed to ObsTerms, Rewards, Terminations, Commands
# ---------------------------------------------------------------------------

@dataclass
class RobotState:
    """Unified per-step physical & sensor snapshot exposed to all task functions."""

    num_envs: int
    device: torch.device
    dt: float
    sim_dt: float
    robot_spec: RobotSpec

    root_pos_w: torch.Tensor
    root_quat_w: torch.Tensor
    roll: torch.Tensor
    pitch: torch.Tensor
    yaw: torch.Tensor
    lin_vel_w: torch.Tensor
    lin_vel_b: torch.Tensor
    ang_vel_w: torch.Tensor
    ang_vel_b: torch.Tensor
    projected_gravity: torch.Tensor

    all_joint_pos: torch.Tensor
    all_joint_vel: torch.Tensor
    raw_joint_pos: torch.Tensor

    raw_action: torch.Tensor
    prev_action: torch.Tensor
    prev_prev_action: torch.Tensor
    applied_target: dict[str, torch.Tensor]
    motor_torque: torch.Tensor
    torque_rate: torch.Tensor

    command: torch.Tensor
    command_names: tuple[str, ...]
    terrain_height: torch.Tensor
    root_height: torch.Tensor
    episode_steps: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    env_origins: torch.Tensor

    sensors: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)
    scene_objects: dict[str, Any] = field(default_factory=dict)

    def joint_pos(self, group: str | None = None) -> torch.Tensor:
        if group is None:
            return self.all_joint_pos
        return self.all_joint_pos[:, self.robot_spec.group_slice(group)]

    def joint_vel(self, group: str | None = None) -> torch.Tensor:
        if group is None:
            return self.all_joint_vel
        return self.all_joint_vel[:, self.robot_spec.group_slice(group)]

    def motor_torque_group(self, group: str | None = None) -> torch.Tensor:
        if group is None:
            return self.motor_torque
        return self.motor_torque[:, self.robot_spec.group_slice(group)]

    def sensor(self, name: str, key: str | None = None) -> Any:
        if key is None and "." in name:
            s_name, s_key = name.split(".", 1)
            return self.sensors[s_name][s_key]
        data = self.sensors[name]
        return data if key is None else data[key]

    def contact_support(self, group: str, sensor_name: str = "contact") -> torch.Tensor:
        return self.sensors[sensor_name][f"support.{group}"]

    def illegal_contact(self, sensor_name: str = "contact") -> torch.Tensor:
        if sensor_name in self.sensors and "illegal_contact" in self.sensors[sensor_name]:
            return self.sensors[sensor_name]["illegal_contact"]
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)


# ---------------------------------------------------------------------------
# SceneHooks: Optional per-course scene customization (objects/hinges/springs/wind)
# ---------------------------------------------------------------------------

class SceneHooks:
    """Optional zero-overhead lifecycle hooks for advanced course scenes.

    Can be subclassed OR instantiated directly with callables:
      - `setup_before_clone(scene, env)`: register per-env dynamic RigidObject,
        hinged Articulation, or UsdPhysics joints/springs BEFORE `clone_environments`,
        storing handles in `env.scene_objects[name]`.
      - `setup_after_clone(scene, env) -> list[str]`: spawn global static obstacles
        AFTER `clone_environments` and return extra prim paths for collision filtering.
      - `on_reset(env, env_ids)`: reset/randomize scene objects, doors, wind vectors.
      - `on_step(env, state)`: per-control-step updates (wind gusts, moving targets).
      - `on_substep(env)`: per-physics-substep forces (spatial springs, unidirectional
        tethers/ropes, aerodynamic drag) via `env.add_scene_external_force(force_w)`.
    """

    def __init__(
        self,
        *,
        setup_before_clone: Callable[[Any, Any], None] | None = None,
        setup_after_clone: Callable[[Any, Any], list[str] | tuple[str, ...] | None] | None = None,
        on_reset: Callable[[Any, torch.Tensor], None] | None = None,
        on_step: Callable[[Any, RobotState], None] | None = None,
        on_substep: Callable[[Any], None] | None = None,
        disable_in_eval: bool = False,
    ) -> None:
        self._cb_before_clone = setup_before_clone
        self._cb_after_clone = setup_after_clone
        self._cb_on_reset = on_reset
        self._cb_on_step = on_step
        self._cb_on_substep = on_substep
        self.disable_in_eval: bool = bool(disable_in_eval)
        self.enabled: bool = True

    def setup_before_clone(self, scene: Any, env: Any) -> None:
        if self._cb_before_clone is not None:
            self._cb_before_clone(scene, env)

    def setup_after_clone(self, scene: Any, env: Any) -> list[str]:
        if self._cb_after_clone is not None:
            res = self._cb_after_clone(scene, env)
            if isinstance(res, (list, tuple)):
                return [str(p) for p in res]
        return []

    def on_reset(self, env: Any, env_ids: torch.Tensor) -> None:
        if self._cb_on_reset is not None:
            self._cb_on_reset(env, env_ids)

    def on_step(self, env: Any, state: RobotState) -> None:
        if self._cb_on_step is not None:
            self._cb_on_step(env, state)

    def on_substep(self, env: Any) -> None:
        if self._cb_on_substep is not None:
            self._cb_on_substep(env)


# ---------------------------------------------------------------------------
# Helper: Offline Ground Plane Spawner (zero Nucleus dependency)
# ---------------------------------------------------------------------------

def _spawn_default_ground_plane(
    prim_path: str = "/World/Ground",
    friction: float = 0.8,
    restitution: float = 0.0,
) -> list[str]:
    import isaaclab.sim as sim_utils
    import omni.usd
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    plane = UsdGeom.Plane.Define(stage, prim_path)
    plane.CreateAxisAttr("Z")
    plane.CreateWidthAttr(400.0)
    plane.CreateLengthAttr(400.0)
    plane.CreateExtentAttr([Gf.Vec3f(-200.0, -200.0, 0.0), Gf.Vec3f(200.0, 200.0, 0.0)])
    plane.CreateDisplayColorAttr([Gf.Vec3f(0.28, 0.33, 0.38)])
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

    mat_path = f"{prim_path}Material"
    mat = sim_utils.RigidBodyMaterialCfg(
        static_friction=float(friction),
        dynamic_friction=float(friction),
        restitution=float(restitution),
    )
    mat.func(mat_path, mat)
    sim_utils.bind_physics_material(prim_path, mat_path)
    return [prim_path]


# ---------------------------------------------------------------------------
# TaskEnv
# ---------------------------------------------------------------------------

class TaskEnv:
    """Morphology-agnostic GPU VecEnv wrapping Isaac Lab DirectRLEnv (or mock backend)."""

    def __init__(
        self,
        robot_spec: RobotSpec,
        sensors: Sequence[SensorSpec] | SensorPipeline,
        obs_pipeline: ObsPipeline,
        control_pipeline: ControlPipeline,
        rewards: dict[str, tuple[Callable[[RobotState], torch.Tensor], float] | Callable[[RobotState], torch.Tensor]],
        terminations: dict[str, Callable[[RobotState], torch.Tensor]],
        *,
        command_sampler: Any = None,
        terrain: Any = None,
        num_envs: int = 256,
        episode_length_s: float = 20.0,
        device: str | torch.device = "cuda:0",
        reward_weights: dict[str, float] | None = None,
        truncations: dict[str, Callable[[RobotState], torch.Tensor]] | None = None,
        disturbance: dict[str, Any] | Callable | None = None,
        reset_randomizer: Callable | None = None,
        dr_pipeline: Any = None,
        curriculum: Any = None,
        scene_hooks: SceneHooks | None = None,
        episode_metric_fns: dict[str, Callable[[RobotState], torch.Tensor]] | None = None,
        scale_rewards_by_dt: bool = False,
        sim_backend: str = "isaac",
        gui: bool = False,
        seed: int | None = None,
    ) -> None:
        self.robot_spec = robot_spec
        self.sensor_pipeline = (
            sensors if isinstance(sensors, SensorPipeline) else SensorPipeline(list(sensors))
        )
        self.obs_pipeline = obs_pipeline
        self.control_pipeline = control_pipeline
        self.command_sampler = command_sampler
        self.terrain = terrain
        self.reset_randomizer = reset_randomizer
        self.dr_pipeline = dr_pipeline
        self.curriculum = curriculum
        self.scene_hooks: SceneHooks | None = scene_hooks
        self.scene_objects: dict[str, Any] = {}
        self._episode_metric_fns: dict[str, Callable[[RobotState], torch.Tensor]] = dict(
            episode_metric_fns or {}
        )
        self._curriculum_paused: bool = False
        self._in_eval_mode: bool = False
        self.scale_rewards_by_dt = bool(scale_rewards_by_dt)
        self.sim_backend = str(sim_backend).lower()
        self.gui = bool(gui)

        self._num_envs = int(num_envs)
        self._episode_length_s = float(episode_length_s)
        self._device = torch.device(device)
        self._max_episode_length = max(
            1, int(math.ceil(self._episode_length_s / max(self.robot_spec.step_dt, 1e-6)))
        )

        # Parse rewards into fn dict + live mutable weights dict
        self._reward_fns: dict[str, Callable[[RobotState], torch.Tensor]] = {}
        self._reward_weights: dict[str, float] = {}
        for name, spec_val in rewards.items():
            if isinstance(spec_val, tuple) and len(spec_val) == 2:
                fn, w = spec_val
                self._reward_fns[name] = fn
                self._reward_weights[name] = float(w)
            elif callable(spec_val):
                self._reward_fns[name] = spec_val
                if reward_weights is not None:
                    if name in reward_weights:
                        self._reward_weights[name] = float(reward_weights[name])
                    else:
                        print(
                            f"[WARN] TaskEnv reward '{name}' is omitted from reward_weights; "
                            "defaulting weight to 0.0 (disabled)."
                        )
                        self._reward_weights[name] = 0.0
                else:
                    self._reward_weights[name] = 1.0
            else:
                raise TypeError(f"Reward '{name}' must be callable or (callable, weight)")
        if reward_weights is not None:
            for name, w in reward_weights.items():
                if name in self._reward_weights:
                    self._reward_weights[name] = float(w)
                else:
                    print(
                        f"[WARN] TaskEnv reward_weights key '{name}' does not match any registered reward fn."
                    )

        self._termination_fns: dict[str, Callable[[RobotState], torch.Tensor]] = dict(terminations)
        self._truncation_fns: dict[str, Callable[[RobotState], torch.Tensor]] = dict(truncations or {})

        # Disturbance state
        self._disturbance_fn: Callable | None = None
        self._disturbance_cfg: dict[str, Any] = {"enabled": False}
        self._manual_external_force_w: torch.Tensor | None = None
        self.set_disturbance(disturbance)

        # Backend handles
        self.has_isaac_scene: bool = False
        self._isaac_env: Any = None
        self._robot: Any = None
        self._joint_ids: list[int] | None = None
        self._base_body_ids: list[int] = [0]
        self._ready: bool = False

        # Mock backend tensors (unused when sim_backend == "isaac")
        self._mock_root_pos_w: torch.Tensor | None = None
        self._mock_root_quat_w: torch.Tensor | None = None
        self._mock_root_lin_vel_w: torch.Tensor | None = None
        self._mock_root_ang_vel_w: torch.Tensor | None = None
        self._mock_joint_pos: torch.Tensor | None = None
        self._mock_joint_vel: torch.Tensor | None = None
        self._mock_env_origins: torch.Tensor | None = None
        self._mock_episode_len: torch.Tensor | None = None
        self._mock_terminated: torch.Tensor | None = None
        self._mock_truncated: torch.Tensor | None = None

        # Runtime buffers
        self._offsets: torch.Tensor = torch.zeros(1)
        self._command: torch.Tensor = torch.zeros((self._num_envs, 0), device=self._device)
        self._command_names: tuple[str, ...] = ()
        self._external_force_w: torch.Tensor = torch.zeros((self._num_envs, 3), device=self._device)
        self._dr_external_force_w: torch.Tensor = torch.zeros((self._num_envs, 3), device=self._device)
        self._scene_step_force_w: torch.Tensor = torch.zeros((self._num_envs, 3), device=self._device)
        self._scene_substep_force_w: torch.Tensor = torch.zeros((self._num_envs, 3), device=self._device)
        self._in_substep: bool = False
        self._had_external_force: bool = False
        self._dist_timer: torch.Tensor = torch.zeros(self._num_envs, device=self._device)
        self._dist_remaining: torch.Tensor = torch.zeros(self._num_envs, device=self._device)
        self._gravity_unit: torch.Tensor = torch.tensor([0.0, 0.0, -1.0], device=self._device)
        self._latest_state: RobotState | None = None
        self._last_extras: dict[str, Any] = {}
        self._terminal_critic_obs: torch.Tensor | None = None

        if self.sim_backend == "isaac":
            self._init_isaac_backend(seed=seed)
        elif self.sim_backend == "mock":
            self._init_mock_backend(seed=seed)
        else:
            raise ValueError(f"Unsupported sim_backend '{sim_backend}'. Expected 'isaac' or 'mock'.")

        self._finalize_binding()
        self._ready = True
        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def physics_dt(self) -> float:
        return float(self.robot_spec.sim_dt)

    @property
    def step_dt(self) -> float:
        return float(self.robot_spec.step_dt)

    @property
    def max_episode_length(self) -> int:
        return self._max_episode_length

    @property
    def control(self) -> ControlPipeline:
        return self.control_pipeline

    @property
    def action_dim(self) -> int:
        return self.control_pipeline.action_dim

    @property
    def obs_dim(self) -> int:
        return self.obs_pipeline.policy_dim

    @property
    def critic_dim(self) -> int:
        return self.obs_pipeline.critic_dim

    @property
    def command_dim(self) -> int:
        return int(self._command.shape[-1])

    @property
    def state(self) -> RobotState:
        if self._latest_state is None:
            self._latest_state = self._collect_state()
        return self._latest_state

    @property
    def episode_length_buf(self) -> torch.Tensor:
        if self._isaac_env is not None:
            return self._isaac_env.episode_length_buf
        assert self._mock_episode_len is not None
        return self._mock_episode_len

    # ------------------------------------------------------------------
    # Dynamic Live Mutation API (for explicit iteration loops & eval)
    # ------------------------------------------------------------------

    def set_reward_weight(self, name: str, weight: float) -> None:
        if name not in self._reward_fns:
            raise KeyError(
                f"Reward term '{name}' not found. Available: {list(self._reward_fns.keys())}"
            )
        self._reward_weights[name] = float(weight)

    def get_reward_weights(self) -> dict[str, float]:
        return dict(self._reward_weights)

    def set_disturbance(self, disturbance: dict[str, Any] | Callable | None = None, **kwargs: Any) -> None:
        if callable(disturbance):
            self._disturbance_fn = disturbance
            self._disturbance_cfg = {"enabled": True, "custom_fn": True}
            return
        if isinstance(disturbance, dict):
            self._disturbance_fn = None
            self._disturbance_cfg = dict(disturbance)
            self._disturbance_cfg.setdefault("enabled", True)
        elif disturbance is None and not kwargs:
            self._disturbance_fn = None
            self._disturbance_cfg = {"enabled": False}
            return
        if kwargs:
            self._disturbance_cfg.update(kwargs)
            self._disturbance_cfg.setdefault("enabled", True)

    def set_external_force(self, force_w: torch.Tensor | Sequence[float] | None) -> None:
        """Directly apply/clear a deterministic world-frame force [3] or [N, 3] (e.g. push bench)."""
        if force_w is None:
            self._manual_external_force_w = None
            return
        t = torch.as_tensor(force_w, dtype=torch.float32, device=self._device)
        if t.ndim == 1:
            t = t.unsqueeze(0).expand(self._num_envs, 3).clone()
        self._manual_external_force_w = t

    def set_command_bounds(self, **kwargs: Any) -> None:
        if self.command_sampler is None:
            return
        if hasattr(self.command_sampler, "set_bounds"):
            self.command_sampler.set_bounds(**kwargs)
        elif hasattr(self.command_sampler, "bounds") and isinstance(self.command_sampler.bounds, dict):
            self.command_sampler.bounds.update(kwargs)
        else:
            for k, v in kwargs.items():
                if hasattr(self.command_sampler, k):
                    setattr(self.command_sampler, k, v)

    def set_command(self, cmd: torch.Tensor | Sequence[float]) -> None:
        """Override current command tensor for all envs, safely adapting width to `self.command_dim`."""
        target_dim = self.command_dim
        if target_dim == 0:
            return
        t = torch.as_tensor(cmd, dtype=torch.float32, device=self._device)
        if t.ndim == 1:
            t = t.unsqueeze(0).expand(self._num_envs, -1)
        src_dim = int(t.shape[-1])
        if src_dim == target_dim:
            self._command.copy_(t)
        elif src_dim > target_dim:
            self._command.copy_(t[:, :target_dim])
        else:
            self._command.zero_()
            self._command[:, :src_dim] = t

    def get_interface_schema(self) -> dict[str, Any]:
        schema = dict(self.obs_pipeline.get_schema())
        schema["control_spec"] = self.control_pipeline.describe_control(self.robot_spec)
        schema["robot_eval"] = self.robot_spec.eval_metadata()
        return schema

    @contextmanager
    def eval_mode(
        self,
        *,
        disable_noise: bool = True,
        disable_delay: bool = True,
        disable_disturbance: bool = True,
        disable_dr: bool = True,
    ) -> Iterator["TaskEnv"]:
        """Temporarily isolate evaluation from training sensor noise/bias, delay, DR, and disturbances."""
        prev_in_eval = self._in_eval_mode
        prev_curr_paused = self._curriculum_paused
        self._in_eval_mode = True
        self._curriculum_paused = True

        saved_sensors = self.sensor_pipeline.enter_eval_mode() if disable_noise else None
        saved_obs_noise = self.obs_pipeline.set_noise_enabled(False) if disable_noise else None

        saved_delay_prob = self.control_pipeline.delay_prob
        saved_delay_mask = (
            self.control_pipeline._delay_active_mask.clone()
            if self.control_pipeline._delay_active_mask is not None
            else None
        )
        saved_gain_scales = self.control_pipeline.get_gain_scales()

        saved_dist_cfg = dict(self._disturbance_cfg)
        saved_dist_fn = self._disturbance_fn
        saved_ext_force = self._external_force_w.clone()
        saved_dist_timer = self._dist_timer.clone()
        saved_dist_rem = self._dist_remaining.clone()
        saved_manual_force = (
            self._manual_external_force_w.clone()
            if self._manual_external_force_w is not None
            else None
        )
        saved_scene_step_force = self._scene_step_force_w.clone()
        saved_scene_substep_force = self._scene_substep_force_w.clone()

        saved_dr_enabled = self.dr_pipeline.enabled if self.dr_pipeline is not None else None
        saved_dr_force = self._dr_external_force_w.clone()

        try:
            if disable_dr and self.dr_pipeline is not None:
                self.dr_pipeline.set_enabled(False, env=self)
                self._dr_external_force_w.zero_()
                if not disable_delay:
                    self.control_pipeline.delay_prob = saved_delay_prob
            if disable_dr:
                self.control_pipeline.reset_gain_scales()
            if disable_delay:
                self.control_pipeline.delay_prob = 0.0
                if self.control_pipeline._delay_active_mask is not None:
                    self.control_pipeline._delay_active_mask.zero_()
                for k in ("pos_target", "vel_target", "torque_target"):
                    if k in self.control_pipeline.applied_targets and k in self.control_pipeline._prev_targets:
                        self.control_pipeline._prev_targets[k].copy_(self.control_pipeline.applied_targets[k])
            if disable_disturbance:
                self._disturbance_fn = None
                self._disturbance_cfg = {"enabled": False}
                self._external_force_w.zero_()
                self._manual_external_force_w = None
                self._scene_step_force_w.zero_()
                self._scene_substep_force_w.zero_()
                self._dist_timer.zero_()
                self._dist_remaining.zero_()
            yield self
        finally:
            if saved_sensors is not None:
                self.sensor_pipeline.exit_eval_mode(saved_sensors)
            if saved_obs_noise is not None:
                self.obs_pipeline.restore_noise_enabled(saved_obs_noise)

            # Re-enable DRPipeline BEFORE restoring saved_delay_prob & saved_gain_scales
            # so DRTerm.on_enable() never clobbers curriculum-scaled delay_prob or per-env scales!
            self._dr_external_force_w.copy_(saved_dr_force)
            if saved_dr_enabled is not None and self.dr_pipeline is not None:
                self.dr_pipeline.set_enabled(saved_dr_enabled, env=self)

            self.control_pipeline.delay_prob = saved_delay_prob
            if saved_delay_mask is not None and self.control_pipeline._delay_active_mask is not None:
                self.control_pipeline._delay_active_mask.copy_(saved_delay_mask)
            self.control_pipeline.set_gain_scales(
                None, kp=saved_gain_scales[0], kd=saved_gain_scales[1], strength=saved_gain_scales[2]
            )

            self._disturbance_cfg = saved_dist_cfg
            self._disturbance_fn = saved_dist_fn
            self._external_force_w.copy_(saved_ext_force)
            self._manual_external_force_w = saved_manual_force
            self._scene_step_force_w.copy_(saved_scene_step_force)
            self._scene_substep_force_w.copy_(saved_scene_substep_force)
            self._dist_timer.copy_(saved_dist_timer)
            self._dist_remaining.copy_(saved_dist_rem)

            self._curriculum_paused = prev_curr_paused
            self._in_eval_mode = prev_in_eval

    def apply_root_velocity_impulse(
        self,
        env_ids: torch.Tensor | Sequence[int] | None,
        delta_lin_vel_w: torch.Tensor | Sequence[float],
    ) -> None:
        """Apply a world-frame root linear velocity impulse ([2], [3], [M, 2], or [M, 3]) to `env_ids`."""
        if env_ids is None:
            ids = torch.arange(self._num_envs, dtype=torch.long, device=self._device)
        elif isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(device=self._device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._device)
        if ids.numel() == 0:
            return
        dv = torch.as_tensor(delta_lin_vel_w, dtype=torch.float32, device=self._device)
        if dv.ndim == 1:
            dv = dv.unsqueeze(0).expand(ids.numel(), -1)
        if dv.shape[-1] == 2:
            dv = torch.cat([dv, torch.zeros((dv.shape[0], 1), dtype=torch.float32, device=self._device)], dim=-1)
        elif dv.shape[-1] != 3:
            raise ValueError(f"Expected velocity impulse of width 2 or 3, got shape {tuple(dv.shape)}")
        if self._robot is not None:
            vel = self._robot.data.root_vel_w[ids].clone()
            vel[:, :3] = vel[:, :3] + dv
            self._robot.write_root_velocity_to_sim(vel, env_ids=ids)
        else:
            assert self._mock_root_lin_vel_w is not None
            self._mock_root_lin_vel_w[ids] = self._mock_root_lin_vel_w[ids] + dv

    def apply_push_velocity(
        self,
        env_ids: torch.Tensor | Sequence[int] | None,
        delta_vel_w: torch.Tensor | Sequence[float],
    ) -> None:
        """Alias for `apply_root_velocity_impulse` supporting both 2D (vx, vy) and 3D (vx, vy, vz) deltas."""
        self.apply_root_velocity_impulse(env_ids, delta_vel_w)

    def add_dr_external_force(self, force_w: torch.Tensor) -> None:
        """Accumulate a world-frame external force from DRPipeline for the current step."""
        self._dr_external_force_w.add_(force_w.to(device=self._device, dtype=torch.float32))

    def add_scene_external_force(self, force_w: torch.Tensor | Sequence[float]) -> None:
        """Accumulate a world-frame external force from SceneHooks (wind / spring / tether).

        If called inside `on_step`, persists for all substeps of the control step.
        If called inside `on_substep`, applies strictly to the current physics substep.
        """
        t = torch.as_tensor(force_w, dtype=torch.float32, device=self._device)
        if t.ndim == 1:
            t = t.view(1, 3).expand(self._num_envs, 3)
        if self._in_substep:
            self._scene_substep_force_w.add_(t)
        else:
            self._scene_step_force_w.add_(t)

    # ------------------------------------------------------------------
    # Terrain Query Helper
    # ------------------------------------------------------------------

    def terrain_height_at(self, xy: torch.Tensor) -> torch.Tensor:
        if self.terrain is None:
            return torch.zeros(xy.shape[:-1], dtype=torch.float32, device=xy.device)
        if hasattr(self.terrain, "height_at"):
            h = self.terrain.height_at(xy)
        elif hasattr(self.terrain, "height"):
            h = self.terrain.height(xy)
        else:
            h = torch.zeros(xy.shape[:-1], dtype=torch.float32, device=xy.device)
        return h.to(device=xy.device, dtype=torch.float32).reshape(xy.shape[:-1])

    def terrain_spawn_height_at(
        self,
        xy: torch.Tensor,
        footprint_xy: Sequence[tuple[float, float]] | None = None,
        yaw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute safe multi-point ground elevation across center + yaw-rotated support footprint."""
        fp = self.robot_spec.support_footprint_xy if footprint_xy is None else tuple(footprint_xy)
        if self.terrain is not None and hasattr(self.terrain, "spawn_height_at"):
            h = self.terrain.spawn_height_at(xy, footprint_xy=fp, yaw=yaw)
            return h.to(device=xy.device, dtype=torch.float32).reshape(xy.shape[:-1])

        heights = [self.terrain_height_at(xy)]
        if fp:
            if yaw is not None:
                c = torch.cos(yaw)
                s = torch.sin(yaw)
            else:
                c = None
                s = None
            for dx, dy in fp:
                if c is not None and s is not None:
                    rx = c * float(dx) - s * float(dy)
                    ry = s * float(dx) + c * float(dy)
                    pts = torch.stack([xy[:, 0] + rx, xy[:, 1] + ry], dim=-1)
                else:
                    pts = xy + xy.new_tensor([float(dx), float(dy)])
                heights.append(self.terrain_height_at(pts))
        return torch.stack(heights, dim=1).amax(dim=1)

    # ------------------------------------------------------------------
    # Backend Raw Accessors (used by sensors and _collect_state)
    # ------------------------------------------------------------------

    def _raw_root_pos_w(self) -> torch.Tensor:
        if self._robot is not None:
            return self._robot.data.root_pos_w
        assert self._mock_root_pos_w is not None
        return self._mock_root_pos_w

    def _raw_root_quat_w(self) -> torch.Tensor:
        if self._robot is not None:
            return self._robot.data.root_quat_w
        assert self._mock_root_quat_w is not None
        return self._mock_root_quat_w

    def _raw_root_lin_vel_w(self) -> torch.Tensor:
        if self._robot is not None:
            return self._robot.data.root_lin_vel_w
        assert self._mock_root_lin_vel_w is not None
        return self._mock_root_lin_vel_w

    def _raw_root_ang_vel_w(self) -> torch.Tensor:
        if self._robot is not None:
            return self._robot.data.root_ang_vel_w
        assert self._mock_root_ang_vel_w is not None
        return self._mock_root_ang_vel_w

    def _raw_canonical_joint_pos(self) -> torch.Tensor:
        if self._robot is not None:
            jp = self._robot.data.joint_pos
            return jp[:, self._joint_ids] if self._joint_ids is not None else jp
        assert self._mock_joint_pos is not None
        return self._mock_joint_pos

    def _raw_canonical_joint_vel(self) -> torch.Tensor:
        if self._robot is not None:
            jv = self._robot.data.joint_vel
            return jv[:, self._joint_ids] if self._joint_ids is not None else jv
        assert self._mock_joint_vel is not None
        return self._mock_joint_vel

    def _env_origins(self) -> torch.Tensor:
        if self._isaac_env is not None:
            return self._isaac_env.scene.env_origins
        assert self._mock_env_origins is not None
        return self._mock_env_origins

    # ------------------------------------------------------------------
    # Backend Initialization
    # ------------------------------------------------------------------

    def _init_isaac_backend(self, seed: int | None = None) -> None:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass

        owner = self
        robot_cfg = self.robot_spec.build_articulation_cfg("/World/envs/env_.*/Robot")
        act_dim = max(1, int(self.control_pipeline.mapper.action_dim(self.robot_spec)))

        @configclass
        class _DynamicEnvCfg(DirectRLEnvCfg):
            decimation = int(owner.robot_spec.decimation)
            episode_length_s = float(owner._episode_length_s)
            action_space = act_dim
            observation_space = 1
            state_space = 0
            sim = sim_utils.SimulationCfg(
                dt=float(owner.robot_spec.sim_dt),
                render_interval=int(owner.robot_spec.decimation),
                device=str(owner._device),
            )
            scene = InteractiveSceneCfg(
                num_envs=int(owner._num_envs),
                env_spacing=float(owner.robot_spec.default_env_spacing),
                replicate_physics=True,
            )

        class _IsaacBridgeEnv(DirectRLEnv):
            def _setup_scene(self) -> None:
                owner.has_isaac_scene = True
                owner._robot = Articulation(robot_cfg)
                self.scene.articulations["robot"] = owner._robot
                owner.sensor_pipeline.spawn(self.scene, owner)
                if owner.scene_hooks is not None:
                    owner.scene_hooks.setup_before_clone(self.scene, owner)
                self.scene.clone_environments(copy_from_source=False)

                global_paths: list[str] = []
                if owner.terrain is not None and hasattr(owner.terrain, "spawn"):
                    res = owner.terrain.spawn(self.scene, owner)
                    if isinstance(res, (list, tuple)):
                        global_paths.extend(str(p) for p in res)
                    elif hasattr(owner.terrain, "global_paths"):
                        global_paths.extend(str(p) for p in owner.terrain.global_paths)
                    else:
                        global_paths.append("/World/Ground")
                else:
                    global_paths = _spawn_default_ground_plane("/World/Ground")

                if owner.scene_hooks is not None:
                    extra_paths = owner.scene_hooks.setup_after_clone(self.scene, owner)
                    if extra_paths:
                        global_paths.extend(str(p) for p in extra_paths)

                self.scene.filter_collisions(global_prim_paths=global_paths)

                # Add clean dome lighting (fast, offline)
                try:
                    light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.9, 0.92, 0.96))
                    light_cfg.func("/World/Light", light_cfg)
                except Exception:
                    pass

            def _pre_physics_step(self, actions: torch.Tensor) -> None:
                owner._pre_physics_step_impl(actions)

            def _apply_action(self) -> None:
                owner._apply_action_impl()

            def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
                return owner._get_dones_impl()

            def _get_rewards(self) -> torch.Tensor:
                return owner._get_rewards_impl()

            def _get_observations(self) -> dict[str, torch.Tensor]:
                return owner._get_observations_impl()

            def _reset_idx(self, env_ids: Any) -> None:
                if env_ids is None:
                    env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
                elif not isinstance(env_ids, torch.Tensor):
                    env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
                super()._reset_idx(env_ids)
                if owner._ready:
                    owner._reset_idx_impl(env_ids)

        cfg = _DynamicEnvCfg()
        if seed is not None:
            cfg.seed = int(seed)
        self._isaac_env = _IsaacBridgeEnv(cfg)
        self._device = torch.device(self._isaac_env.device)

        # Resolve canonical joint ordering against USD articulation joint order!
        all_names = self.robot_spec.all_joint_names()
        if all_names:
            j_ids, matched_names = self._robot.find_joints(all_names, preserve_order=True)
            if len(j_ids) != len(all_names):
                raise RuntimeError(
                    f"RobotSpec '{self.robot_spec.name}' joints {all_names} matched only "
                    f"{matched_names} in USD articulation (available: {self._robot.joint_names})"
                )
            self._joint_ids = [int(i) for i in j_ids]
        else:
            self._joint_ids = []

        try:
            b_ids, _ = self._robot.find_bodies(self.robot_spec.base_body_name)
            self._base_body_ids = [int(b_ids[0])] if b_ids else [0]
        except Exception:
            self._base_body_ids = [0]

    def _init_mock_backend(self, seed: int | None = None) -> None:
        if seed is not None:
            torch.manual_seed(int(seed))
        n, dev = self._num_envs, self._device
        j = self.robot_spec.num_joints
        self._mock_env_origins = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        cols = max(1, int(math.ceil(math.sqrt(n))))
        sp = float(self.robot_spec.default_env_spacing)
        idx = torch.arange(n, device=dev, dtype=torch.float32)
        self._mock_env_origins[:, 0] = (idx % cols) * sp
        self._mock_env_origins[:, 1] = torch.floor(idx / cols) * sp

        spawn = torch.tensor(self.robot_spec.spawn_pos, dtype=torch.float32, device=dev)
        self._mock_root_pos_w = self._mock_env_origins + spawn.unsqueeze(0)
        self._mock_root_quat_w = torch.tensor(
            self.robot_spec.spawn_rot, dtype=torch.float32, device=dev
        ).unsqueeze(0).expand(n, 4).clone()
        self._mock_root_lin_vel_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._mock_root_ang_vel_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        init_q = self.robot_spec.default_joint_pos_tensor(dev) + self.robot_spec.offsets_tensor(dev)
        self._mock_joint_pos = init_q.unsqueeze(0).expand(n, j).clone()
        self._mock_joint_vel = torch.zeros((n, j), dtype=torch.float32, device=dev)
        self._mock_episode_len = torch.zeros(n, dtype=torch.long, device=dev)
        self._mock_terminated = torch.zeros(n, dtype=torch.bool, device=dev)
        self._mock_truncated = torch.zeros(n, dtype=torch.bool, device=dev)
        if self.scene_hooks is not None:
            self.scene_hooks.setup_before_clone(None, self)
            self.scene_hooks.setup_after_clone(None, self)

    def _finalize_binding(self) -> None:
        n, dev = self._num_envs, self._device
        self._offsets = self.robot_spec.offsets_tensor(dev)
        self._external_force_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._dr_external_force_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._scene_step_force_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._scene_substep_force_w = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self._dist_timer = torch.zeros(n, dtype=torch.float32, device=dev)
        self._dist_remaining = torch.zeros(n, dtype=torch.float32, device=dev)
        self._gravity_unit = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3)

        self.control_pipeline.bind(self.robot_spec, n, dev)
        self.sensor_pipeline.bind(self)
        if self.dr_pipeline is not None:
            self.dr_pipeline.bind(self)
        all_ids = torch.arange(n, dtype=torch.long, device=dev)
        self.sensor_pipeline.reset(all_ids)
        self.control_pipeline.reset(all_ids)

        # Probe command dimension & names
        self._init_command_buffer()

        if self.curriculum is not None:
            self.curriculum.bind(self)

        # Dry-run state collection and bind ObsPipeline (infers all dims & schema automatically!)
        init_state = self._collect_state()
        self._latest_state = init_state
        act_schema = self.control_pipeline.action_schema(self.robot_spec)
        schema = self.obs_pipeline.bind(
            init_state,
            num_envs=n,
            device=dev,
            robot_spec=self.robot_spec,
            action_schema=act_schema,
        )
        schema["control_spec"] = self.control_pipeline.describe_control(self.robot_spec)
        schema["robot_eval"] = self.robot_spec.eval_metadata()

        # Sync inferred observation dimensions into Isaac DirectRLEnv cfg if applicable
        if self._isaac_env is not None:
            self._isaac_env.cfg.observation_space = self.obs_pipeline.policy_dim
            self._isaac_env.cfg.state_space = self.obs_pipeline.critic_dim

    def _init_command_buffer(self) -> None:
        n, dev = self._num_envs, self._device
        sampler = self.command_sampler
        if sampler is None:
            self._command = torch.zeros((n, 0), dtype=torch.float32, device=dev)
            self._command_names = ()
            return
        names = getattr(sampler, "names", None) or getattr(sampler, "command_names", None)
        self._command_names = tuple(str(x) for x in names) if names else ()
        if hasattr(sampler, "dim"):
            dim = int(sampler.dim)
            self._command = torch.zeros((n, dim), dtype=torch.float32, device=dev)
        elif callable(sampler):
            sample = sampler(n, dev)
            self._command = sample.to(device=dev, dtype=torch.float32)
        else:
            self._command = torch.zeros((n, 0), dtype=torch.float32, device=dev)

    # ------------------------------------------------------------------
    # State Collection & Disturbance Updates
    # ------------------------------------------------------------------

    def _collect_state(
        self,
        terminated: torch.Tensor | None = None,
        truncated: torch.Tensor | None = None,
    ) -> RobotState:
        root_pos = self._raw_root_pos_w()
        root_quat = self._raw_root_quat_w()
        lin_vel_w = self._raw_root_lin_vel_w()
        ang_vel_w = self._raw_root_ang_vel_w()
        lin_vel_b = quat_rotate_inverse(root_quat, lin_vel_w)
        ang_vel_b = quat_rotate_inverse(root_quat, ang_vel_w)
        roll, pitch, yaw = quat_to_euler_xyz(root_quat)
        proj_g = quat_rotate_inverse(root_quat, self._gravity_unit)

        raw_q = self._raw_canonical_joint_pos()
        q = raw_q - self._offsets.unsqueeze(0)
        qd = self._raw_canonical_joint_vel()

        t_h = self.terrain_height_at(root_pos[:, :2])
        root_h = root_pos[:, 2] - t_h

        sensor_readings = self.sensor_pipeline.read_all(self)

        if terminated is None:
            terminated = (
                self._isaac_env.reset_terminated
                if self._isaac_env is not None
                else self._mock_terminated
            )
        if truncated is None:
            truncated = (
                self._isaac_env.reset_time_outs
                if self._isaac_env is not None
                else self._mock_truncated
            )
        assert terminated is not None and truncated is not None

        assert self.control_pipeline.raw_action is not None
        assert self.control_pipeline.prev_action is not None
        assert self.control_pipeline.prev_prev_action is not None
        assert self.control_pipeline.motor_torque is not None
        assert self.control_pipeline.torque_rate is not None

        return RobotState(
            num_envs=self._num_envs,
            device=self._device,
            dt=self.step_dt,
            sim_dt=self.physics_dt,
            robot_spec=self.robot_spec,
            root_pos_w=root_pos,
            root_quat_w=root_quat,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            lin_vel_w=lin_vel_w,
            lin_vel_b=lin_vel_b,
            ang_vel_w=ang_vel_w,
            ang_vel_b=ang_vel_b,
            projected_gravity=proj_g,
            all_joint_pos=q,
            all_joint_vel=qd,
            raw_joint_pos=raw_q,
            raw_action=self.control_pipeline.raw_action,
            prev_action=self.control_pipeline.prev_action,
            prev_prev_action=self.control_pipeline.prev_prev_action,
            applied_target=self.control_pipeline.applied_targets,
            motor_torque=self.control_pipeline.motor_torque,
            torque_rate=self.control_pipeline.torque_rate,
            command=self._command,
            command_names=self._command_names,
            terrain_height=t_h,
            root_height=root_h,
            episode_steps=self.episode_length_buf,
            terminated=terminated,
            truncated=truncated,
            env_origins=self._env_origins(),
            sensors=sensor_readings,
            scene_objects=self.scene_objects,
        )

    def _update_disturbance(self, state: RobotState) -> None:
        if self._manual_external_force_w is not None:
            self._external_force_w.copy_(self._manual_external_force_w)
            return

        if self._disturbance_fn is not None:
            res = self._disturbance_fn(self, state)
            if isinstance(res, torch.Tensor):
                self._external_force_w.copy_(res.to(self._device))
            else:
                self._external_force_w.zero_()
            return

        cfg = self._disturbance_cfg
        if not cfg.get("enabled", False):
            self._external_force_w.zero_()
            return

        dt = self.step_dt
        interval_s = max(float(cfg.get("interval_s", 4.0)), dt)
        duration_s = max(float(cfg.get("duration_s", 0.2)), dt)
        prob = float(cfg.get("prob", 1.0))

        self._dist_timer += dt
        self._dist_remaining = (self._dist_remaining - dt).clamp(min=0.0)
        active = self._dist_remaining > 0.0
        self._external_force_w = torch.where(
            active.unsqueeze(-1), self._external_force_w, torch.zeros_like(self._external_force_w)
        )

        trigger = self._dist_timer >= interval_s
        if bool(trigger.any().item()):
            trig_ids = trigger.nonzero(as_tuple=False).squeeze(-1)
            self._dist_timer[trig_ids] = 0.0
            if prob < 1.0:
                keep = torch.rand(trig_ids.numel(), device=self._device) < prob
                trig_ids = trig_ids[keep]
            if trig_ids.numel() > 0:
                m = trig_ids.numel()
                fxy = cfg.get("force_xy", 0.0)
                if isinstance(fxy, (tuple, list)):
                    fx_max, fy_max = float(fxy[0]), float(fxy[1])
                else:
                    fx_max = fy_max = float(fxy)
                fz_max = float(cfg.get("force_z", 0.0))
                fx = (torch.rand(m, device=self._device) * 2.0 - 1.0) * fx_max
                fy = (torch.rand(m, device=self._device) * 2.0 - 1.0) * fy_max
                fz = (torch.rand(m, device=self._device) * 2.0 - 1.0) * fz_max
                self._external_force_w[trig_ids] = torch.stack([fx, fy, fz], dim=-1)
                self._dist_remaining[trig_ids] = duration_s

    # ------------------------------------------------------------------
    # DirectRLEnv Lifecycle Hooks
    # ------------------------------------------------------------------

    def _pre_physics_step_impl(self, actions: torch.Tensor) -> None:
        self._terminal_critic_obs = None
        self._dr_external_force_w.zero_()
        self._scene_step_force_w.zero_()
        self._in_substep = False
        state = self._latest_state or self._collect_state()
        self.control_pipeline.prepare(actions, state)
        self._update_disturbance(state)
        if self.dr_pipeline is not None and self.dr_pipeline.enabled:
            diff = self.curriculum.difficulty if self.curriculum is not None else self.dr_pipeline.difficulty
            self.dr_pipeline.on_step(self, difficulty=diff)
        if self.scene_hooks is not None and self.scene_hooks.enabled:
            if not (self._in_eval_mode and self.scene_hooks.disable_in_eval):
                self.scene_hooks.on_step(self, state)
        if self.curriculum is not None and not self._curriculum_paused:
            self.curriculum.on_step(self.step_dt)
        if self.command_sampler is not None and hasattr(self.command_sampler, "step"):
            maybe_cmd = self.command_sampler.step(state)
            if isinstance(maybe_cmd, torch.Tensor):
                self._command.copy_(maybe_cmd.to(self._device))

    def _apply_action_impl(self) -> None:
        raw_q = self._raw_canonical_joint_pos()
        q = raw_q - self._offsets.unsqueeze(0)
        qd = self._raw_canonical_joint_vel()
        tau = self.control_pipeline.substep(q, qd, self.physics_dt)
        self._scene_substep_force_w.zero_()
        if self.scene_hooks is not None and self.scene_hooks.enabled:
            if not (self._in_eval_mode and self.scene_hooks.disable_in_eval):
                self._in_substep = True
                try:
                    self.scene_hooks.on_substep(self)
                finally:
                    self._in_substep = False
        total_force_w = (
            self._external_force_w
            + self._dr_external_force_w
            + self._scene_step_force_w
            + self._scene_substep_force_w
        )
        has_force = bool(total_force_w.abs().max().item() > 0.0)

        if self._robot is not None:
            if self._joint_ids:
                self._robot.set_joint_effort_target(tau, joint_ids=self._joint_ids)
            if has_force or self._had_external_force:
                force_b = quat_rotate_inverse(self._robot.data.root_quat_w, total_force_w)
                zeros = torch.zeros_like(force_b)
                self._robot.set_external_force_and_torque(
                    force_b.unsqueeze(1), zeros.unsqueeze(1), body_ids=self._base_body_ids
                )
                self._had_external_force = has_force
        else:
            # Lightweight mock kinematics integration for unit tests
            assert self._mock_joint_pos is not None and self._mock_joint_vel is not None
            assert self._mock_root_pos_w is not None and self._mock_root_lin_vel_w is not None
            lims = self.robot_spec.limits_tensor(self._device)
            acc = tau * 0.5 - 0.1 * self._mock_joint_vel
            self._mock_joint_vel = (self._mock_joint_vel + acc * self.physics_dt).clamp(-20.0, 20.0)
            self._mock_joint_pos = self._mock_joint_pos + self._mock_joint_vel * self.physics_dt
            if lims.shape[0] > 0:
                lo = lims[:, 0] + self._offsets
                hi = lims[:, 1] + self._offsets
                self._mock_joint_pos = torch.clamp(self._mock_joint_pos, lo, hi)
            self._mock_root_lin_vel_w = (
                self._mock_root_lin_vel_w + total_force_w * 0.05 * self.physics_dt
            )
            self._mock_root_pos_w = self._mock_root_pos_w + self._mock_root_lin_vel_w * self.physics_dt
            self._had_external_force = has_force

    def _get_dones_impl(self) -> tuple[torch.Tensor, torch.Tensor]:
        state = self._collect_state()
        finite_ok = (
            torch.isfinite(state.root_pos_w).all(dim=-1)
            & torch.isfinite(state.root_quat_w).all(dim=-1)
            & torch.isfinite(state.all_joint_pos).all(dim=-1)
            & torch.isfinite(state.all_joint_vel).all(dim=-1)
        )
        terminated = ~finite_ok
        reasons: dict[str, float] = {"non_finite": float((~finite_ok).float().mean().item())}

        for name, fn in self._termination_fns.items():
            cond = fn(state).to(device=self._device, dtype=torch.bool).reshape(self._num_envs)
            terminated = terminated | cond
            reasons[name] = float(cond.float().mean().item())

        truncated = self.episode_length_buf >= self._max_episode_length
        reasons["timeout"] = float(truncated.float().mean().item())
        for name, fn in self._truncation_fns.items():
            cond = fn(state).to(device=self._device, dtype=torch.bool).reshape(self._num_envs)
            truncated = truncated | cond
            reasons[name] = float(cond.float().mean().item())

        # Failure always dominates timeout/truncation
        truncated = truncated & (~terminated)

        state.terminated = terminated
        state.truncated = truncated
        self._latest_state = state

        # Capture pre-reset critic obs for accurate PPO time-out bootstrapping
        if bool(truncated.any().item()):
            pre_obs = self.obs_pipeline.compute(state, update_history=False)
            self._terminal_critic_obs = pre_obs["critic"].detach().clone()

        if self.curriculum is not None and not self._curriculum_paused:
            done_mask = terminated | truncated
            if bool(done_mask.any().item()):
                done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
                ep_metrics: dict[str, torch.Tensor] = {}
                for mname, mfn in self._episode_metric_fns.items():
                    ep_metrics[mname] = mfn(state)
                self.curriculum.on_episode_end(
                    self, done_ids, terminated, truncated, self.episode_length_buf, ep_metrics
                )

        self._last_extras = {
            "time_outs": truncated.clone(),
            "terminated": terminated.clone(),
            "termination_reasons": reasons,
            "state": state,
        }
        if self.curriculum is not None:
            self._last_extras["curriculum"] = self.curriculum.status_dict()
        if self._terminal_critic_obs is not None:
            self._last_extras["terminal_critic_obs"] = self._terminal_critic_obs
        if self._isaac_env is not None:
            self._isaac_env.extras.update(self._last_extras)

        return terminated, truncated

    def _get_rewards_impl(self) -> torch.Tensor:
        state = self._latest_state or self._collect_state()
        total = torch.zeros(self._num_envs, dtype=torch.float32, device=self._device)
        dt_scale = self.step_dt if self.scale_rewards_by_dt else 1.0
        reward_terms_mean: dict[str, float] = {}
        reward_terms_raw: dict[str, torch.Tensor] = {}

        for name, fn in self._reward_fns.items():
            w = self._reward_weights[name]
            raw_val = fn(state).to(device=self._device, dtype=torch.float32).reshape(self._num_envs)
            weighted = raw_val * (w * dt_scale)
            total = total + weighted
            reward_terms_raw[name] = weighted
            reward_terms_mean[name] = float(weighted.mean().item())

        self._last_extras["reward_terms"] = reward_terms_mean
        self._last_extras["reward_terms_raw"] = reward_terms_raw
        self._last_extras["log"] = {f"Reward/{k}": v for k, v in reward_terms_mean.items()}
        if self._isaac_env is not None:
            self._isaac_env.extras.update(self._last_extras)
        return total

    def _get_observations_impl(self) -> dict[str, torch.Tensor]:
        state = self._collect_state()
        self._latest_state = state
        return self.obs_pipeline.compute(state, update_history=True)

    def _reset_idx_impl(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        m = int(env_ids.numel())

        # Reset control, disturbance, and sensors
        self.control_pipeline.reset(env_ids)
        self.sensor_pipeline.reset(env_ids)
        self._external_force_w[env_ids] = 0.0
        self._dr_external_force_w[env_ids] = 0.0
        self._scene_step_force_w[env_ids] = 0.0
        self._scene_substep_force_w[env_ids] = 0.0
        self._dist_timer[env_ids] = 0.0
        self._dist_remaining[env_ids] = 0.0

        # Compute spawn root state & default joints using multi-point support footprint elevation
        origins = self._env_origins()[env_ids].clone()
        if self.terrain is not None and hasattr(self.terrain, "reset_origins"):
            origins = self.terrain.reset_origins(env_ids, origins)

        spawn_pos = torch.tensor(self.robot_spec.spawn_pos, dtype=torch.float32, device=self._device)
        spawn_rot = torch.tensor(self.robot_spec.spawn_rot, dtype=torch.float32, device=self._device)

        root_state = torch.zeros((m, 13), dtype=torch.float32, device=self._device)
        root_state[:, 0] = origins[:, 0] + spawn_pos[0]
        root_state[:, 1] = origins[:, 1] + spawn_pos[1]
        root_state[:, 3:7] = spawn_rot.unsqueeze(0)
        _, _, spawn_yaw = quat_to_euler_xyz(root_state[:, 3:7])

        clearance = float(self.robot_spec.spawn_clearance_m)
        ground_z = self.terrain_spawn_height_at(root_state[:, :2], yaw=spawn_yaw)
        root_state[:, 2] = ground_z + spawn_pos[2] + clearance

        # Canonical default joint pos + offsets (for raw USD coordinates)
        j = self.robot_spec.num_joints
        def_q_raw = (
            self.robot_spec.default_joint_pos_tensor(self._device) + self._offsets
        ).unsqueeze(0).expand(m, j).clone()
        def_qd = torch.zeros((m, j), dtype=torch.float32, device=self._device)

        if self.reset_randomizer is not None:
            pre_xy = root_state[:, :2].clone()
            pre_quat = root_state[:, 3:7].clone()
            self.reset_randomizer(self, env_ids, root_state, def_q_raw, def_qd)
            # Re-verify multi-point clearance if randomizer shifted XY or yaw on rough terrain
            if (
                not torch.equal(root_state[:, :2], pre_xy)
                or not torch.equal(root_state[:, 3:7], pre_quat)
            ):
                _, _, new_yaw = quat_to_euler_xyz(root_state[:, 3:7])
                new_ground_z = self.terrain_spawn_height_at(root_state[:, :2], yaw=new_yaw)
                min_safe_z = new_ground_z + spawn_pos[2] + clearance
                root_state[:, 2] = torch.maximum(root_state[:, 2], min_safe_z)

        if self.dr_pipeline is not None and self.dr_pipeline.enabled:
            self.dr_pipeline.on_reset(self, env_ids)

        if self._robot is not None:
            self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
            self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)
            if self._joint_ids:
                self._robot.write_joint_state_to_sim(
                    def_q_raw, def_qd, joint_ids=self._joint_ids, env_ids=env_ids
                )
            # Zero out any lingering external forces on reset envs
            zeros = torch.zeros((m, 1, 3), dtype=torch.float32, device=self._device)
            self._robot.set_external_force_and_torque(
                zeros, zeros, body_ids=self._base_body_ids, env_ids=env_ids
            )
        else:
            assert self._mock_root_pos_w is not None and self._mock_root_quat_w is not None
            assert self._mock_root_lin_vel_w is not None and self._mock_root_ang_vel_w is not None
            assert self._mock_joint_pos is not None and self._mock_joint_vel is not None
            assert self._mock_episode_len is not None
            assert self._mock_terminated is not None and self._mock_truncated is not None
            self._mock_root_pos_w[env_ids] = root_state[:, :3]
            self._mock_root_quat_w[env_ids] = root_state[:, 3:7]
            self._mock_root_lin_vel_w[env_ids] = root_state[:, 7:10]
            self._mock_root_ang_vel_w[env_ids] = root_state[:, 10:13]
            self._mock_joint_pos[env_ids] = def_q_raw
            self._mock_joint_vel[env_ids] = def_qd
            self._mock_episode_len[env_ids] = 0
            self._mock_terminated[env_ids] = False
            self._mock_truncated[env_ids] = False

        # Resample commands for reset envs
        if self.command_sampler is not None:
            tmp_state = self._collect_state()
            if hasattr(self.command_sampler, "sample"):
                sampled = self.command_sampler.sample(env_ids, tmp_state)
            elif hasattr(self.command_sampler, "reset"):
                sampled = self.command_sampler.reset(env_ids, tmp_state)
            elif callable(self.command_sampler):
                sampled = self.command_sampler(m, self._device)
            else:
                sampled = None
            if isinstance(sampled, torch.Tensor):
                sampled = sampled.to(device=self._device, dtype=torch.float32)
                if sampled.ndim == 1:
                    sampled = sampled.unsqueeze(-1)
                if self._command.shape[1] != sampled.shape[1]:
                    self._command = torch.zeros(
                        (self._num_envs, sampled.shape[1]), dtype=torch.float32, device=self._device
                    )
                self._command[env_ids] = sampled

        # Reset per-course scene objects / wind / custom states (honoring disable_in_eval)
        if (
            self.scene_hooks is not None
            and self.scene_hooks.enabled
            and not (self._in_eval_mode and self.scene_hooks.disable_in_eval)
        ):
            self.scene_hooks.on_reset(self, env_ids)

        # Mark history buffers to fill cleanly on next observation compute
        self.obs_pipeline.reset(env_ids)

    # ------------------------------------------------------------------
    # Public VecEnv API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        if self._isaac_env is not None:
            obs, extras = self._isaac_env.reset(seed=seed, options=options)
            return obs, dict(extras)

        if seed is not None:
            torch.manual_seed(int(seed))
        all_ids = torch.arange(self._num_envs, dtype=torch.long, device=self._device)
        self._reset_idx_impl(all_ids)
        obs = self._get_observations_impl()
        return obs, dict(self._last_extras)

    def step(
        self, action: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        action = action.to(device=self._device, dtype=torch.float32)
        if self._isaac_env is not None:
            obs, rew, terminated, truncated, extras = self._isaac_env.step(action)
            return obs, rew, terminated, truncated, dict(extras)

        # Mock backend step mirroring DirectRLEnv.step() exactly
        self._pre_physics_step_impl(action)
        for _ in range(int(self.robot_spec.decimation)):
            self._apply_action_impl()

        assert self._mock_episode_len is not None
        assert self._mock_terminated is not None and self._mock_truncated is not None
        self._mock_episode_len += 1

        terminated, truncated = self._get_dones_impl()
        self._mock_terminated.copy_(terminated)
        self._mock_truncated.copy_(truncated)
        reward = self._get_rewards_impl()

        reset_ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self._reset_idx_impl(reset_ids)

        obs = self._get_observations_impl()
        return obs, reward, terminated, truncated, dict(self._last_extras)

    def render(self) -> Any:
        if self._isaac_env is not None:
            return self._isaac_env.render()
        return None

    def close(self) -> None:
        if self._isaac_env is not None:
            try:
                self._isaac_env.close()
            except Exception:
                pass
            self._isaac_env = None
