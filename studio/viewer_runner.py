"""Standalone VNC 3D pose/policy viewer subprocess runner (OpenUSD Storm, Volta+ / RTX compatible).

IMPORTANT: This script is ONLY executed as an isolated child subprocess by viewer_ctl.py
with PYTHONPATH=/workspace/v3/research and DISPLAY=:99.
It is NEVER imported by the studio control plane process.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

os.environ.setdefault("DISPLAY", ":99")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

_STOP = False


def _on_signal(signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True


def _write_telemetry(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def _copy_display_geometry(source: Any, geometry: Any, stage: Any, target: Any) -> None:
    """Strip physics/collision APIs in a private scratch layer before copying pure display meshes."""
    from pxr import Sdf, Usd, UsdPhysics

    scratch = Usd.Stage.CreateInMemory()
    scratch_path = Sdf.Path("/Geometry")
    Sdf.CopySpec(
        source.GetRootLayer(), geometry.GetPath(), scratch.GetRootLayer(), scratch_path
    )
    for prim in list(Usd.PrimRange(scratch.GetPrimAtPath(scratch_path))):
        if not prim:
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.IsA(UsdPhysics.Joint):
            scratch.RemovePrim(prim.GetPath())
            continue
        prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit([]))
        for rel in prim.GetRelationships():
            prim.RemoveProperty(rel.GetName())
    Sdf.CopySpec(scratch.GetRootLayer(), scratch_path, stage.GetRootLayer(), target)


class _DirectStormViewport:
    """OpenUSD Storm -> owned OpenGL FBO -> CPU RGBA -> Kit Viewport ByteImageProvider.

    Bypasses Kit 106's GL/Vulkan render-product interop issue on non-RTX GPUs (e.g. Volta)
    while preserving native Kit viewport orbit/pan/zoom camera interaction across Volta/RTX GPUs.
    """

    def __init__(self, stage: Any) -> None:
        import glfw
        import numpy as np
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport_window
        from omni.kit.widget.viewport.display_delegate import ViewportDisplayDelegate
        from OpenGL import GL, GLX
        from pxr import Gf, Glf, UsdGeom, UsdImagingGL

        self._np = np
        self.Gf, self.Glf, self.UsdGeom, self.UsdImagingGL = Gf, Glf, UsdGeom, UsdImagingGL
        self.glfw, self.GL, self.GLX = glfw, GL, GLX
        self.stage = stage

        self.window = get_active_viewport_window()
        if self.window is None:
            raise RuntimeError("Isaac Kit active viewport window not available")
        self.viewport = self.window.viewport_api
        self.provider = ui.ByteImageProvider()
        self.render_scale = max(0.25, min(1.0, float(os.environ.get("RL_V3_RENDER_SCALE", "0.75"))))
        self.started_at = time.monotonic()
        self.provider.set_bytes_data([40, 48, 58, 255], [1, 1])
        provider = self.provider

        class _DirectDisplayDelegate(ViewportDisplayDelegate):
            def create(self, frame, previous, *args, **kwargs):
                stack = super().create(frame, None, *args, **kwargs)
                with stack:
                    self.image_provider = provider
                return stack

            def update(self, **kwargs):
                return self.size

        self.delegate = _DirectDisplayDelegate(self.viewport)
        self.window.viewport_widget.display_delegate = self.delegate
        self.window.viewport_widget.set_resolution((-1, -1))
        self.viewport.lock_to_render_result = False
        self.viewport.updates_enabled = True

        self.accepted = 0
        self.raw_black_frames = 0
        self.valid_at = 0.0
        self.render_seconds = 0.0
        self._fps_window_t = time.monotonic()
        self._fps_window_n = 0
        self._recent_fps = 0.0
        self.gpu = "unknown"
        self.fbo = 0
        self.color = 0
        self.depth = 0
        self.engine = None
        self._closed = False

        res = self.viewport.resolution
        self.width = max(64, int(res[0] * self.render_scale))
        self.height = max(64, int(res[1] * self.render_scale))

        if not glfw.init():
            raise RuntimeError("GLFW initialization failed for OpenUSD Storm viewport")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.gl_window = glfw.create_window(
            self.width, self.height, "RoboRL-Studio Storm FBO", None, None
        )
        if not self.gl_window:
            raise RuntimeError("OpenGL context creation failed for OpenUSD Storm viewport")

        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="RLv3-Storm")
        self.executor.submit(self._initialize_gl).result(timeout=60)

    def _enter(self):
        previous = (
            self.GLX.glXGetCurrentDisplay(),
            self.GLX.glXGetCurrentDrawable(),
            self.GLX.glXGetCurrentContext(),
        )
        self.glfw.make_context_current(self.gl_window)
        return previous

    def _leave(self, previous) -> None:
        display, drawable, context = previous
        if display and context:
            self.GLX.glXMakeCurrent(display, drawable, context)
        else:
            self.glfw.make_context_current(None)

    def _initialize_gl(self) -> None:
        GL = self.GL
        Gf, Glf, UsdImagingGL = self.Gf, self.Glf, self.UsdImagingGL
        previous = self._enter()
        try:
            raw_gpu = GL.glGetString(GL.GL_RENDERER)
            self.gpu = raw_gpu.decode("utf-8", "replace") if raw_gpu else "unknown"
            self.fbo = GL.glGenFramebuffers(1)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
            self.color = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.color)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, self.width, self.height,
                0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None,
            )
            GL.glFramebufferTexture2D(
                GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color, 0
            )
            self.depth = GL.glGenRenderbuffers(1)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth)
            GL.glRenderbufferStorage(
                GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, self.width, self.height
            )
            GL.glFramebufferRenderbuffer(
                GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.depth
            )
            if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError("Incomplete OpenGL FBO in Storm renderer")

            self.engine = UsdImagingGL.Engine()
            self.engine.SetRenderViewport(Gf.Vec4d(0, 0, self.width, self.height))
            self.params = UsdImagingGL.RenderParams()
            self.params.enableLighting = True
            self.params.enableSceneLights = False
            self.params.highlight = True
            self.params.clearColor = Gf.Vec4f(0.08, 0.10, 0.14, 1.0)

            self.material = Glf.SimpleMaterial()
            self.material.ambient = (0.42, 0.42, 0.42, 1.0)
            self.material.specular = (0.18, 0.18, 0.18, 1.0)

            self.light = Glf.SimpleLight()
            self.light.diffuse = (0.88, 0.88, 0.88, 1.0)
            self.light.ambient = (0.28, 0.28, 0.28, 1.0)
        finally:
            self._leave(previous)

    def _render(self, view, projection, eye, selected, width: int, height: int):
        GL = self.GL
        Gf = self.Gf
        previous = self._enter()
        try:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
            if width > 0 and height > 0 and (width, height) != (self.width, self.height):
                self.width, self.height = width, height
                GL.glBindTexture(GL.GL_TEXTURE_2D, self.color)
                GL.glTexImage2D(
                    GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, width, height,
                    0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None,
                )
                GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth)
                GL.glRenderbufferStorage(
                    GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, width, height
                )
                self.engine.SetRenderViewport(Gf.Vec4d(0, 0, width, height))

            GL.glDrawBuffer(GL.GL_COLOR_ATTACHMENT0)
            GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
            GL.glViewport(0, 0, self.width, self.height)
            GL.glClearColor(0.08, 0.10, 0.14, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            self.engine.SetSelected(selected)
            self.engine.SetCameraState(view, projection)
            self.light.position = (eye[0], eye[1], eye[2], 1.0)
            self.engine.SetLightingState([self.light], self.material, (0.18, 0.18, 0.18, 1.0))
            self.engine.Render(self.stage.GetPseudoRoot(), self.params)
            GL.glFinish()

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
            GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
            data = GL.glReadPixels(
                0, 0, self.width, self.height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE
            )
            pixels = (
                self._np.frombuffer(data, dtype=self._np.uint8)
                .reshape(self.height, self.width, 4)[::-1]
                .copy()
            )
        finally:
            self._leave(previous)
        return pixels

    def update(self) -> None:
        if self._closed:
            return
        import omni.usd

        start = time.monotonic()
        cam_prim = self.stage.GetPrimAtPath(self.viewport.camera_path)
        if not cam_prim or not cam_prim.IsValid():
            return
        frustum = self.UsdGeom.Camera(cam_prim).GetCamera().frustum
        selected = omni.usd.get_context().get_selection().get_selected_prim_paths()
        raw_w, raw_h = map(int, self.viewport.resolution)
        width = max(64, round(raw_w * self.render_scale))
        height = max(64, round(raw_h * self.render_scale))
        pixels = self.executor.submit(
            self._render,
            self.viewport.view,
            self.viewport.projection,
            frustum.position,
            selected,
            width,
            height,
        ).result(timeout=30)

        black_frame = int(pixels[::9, ::9, :3].max()) <= 1
        if black_frame:
            self.raw_black_frames += 1
        else:
            self.valid_at = time.time()
        self.provider.set_data_array(pixels.ravel(), [self.width, self.height])
        self.accepted += 1
        self._fps_window_n += 1
        now_m = time.monotonic()
        if self.accepted == 1:
            self.started_at = now_m
            self._fps_window_t = now_m
            self._fps_window_n = 0
        elif (now_m - self._fps_window_t) >= 0.8:
            self._recent_fps = self._fps_window_n / max(0.001, now_m - self._fps_window_t)
            self._fps_window_t = now_m
            self._fps_window_n = 0
        self.render_seconds = now_m - start

    def status(self) -> dict[str, Any]:
        fps_val = (
            self._recent_fps
            if self._recent_fps > 0.0
            else (self.accepted / max(0.001, time.monotonic() - self.started_at))
        )
        return {
            "gpu": self.gpu,
            "rendered_frames": self.accepted,
            "valid_frames": max(0, self.accepted - self.raw_black_frames),
            "resolution": [self.width, self.height],
            "average_render_fps": fps_val,
            "render_ms": round(self.render_seconds * 1000.0, 2),
        }

    def _release_gl(self) -> None:
        previous = self._enter()
        try:
            if self.engine is not None:
                self.engine = None
            if self.fbo:
                self.GL.glDeleteFramebuffers(1, [self.fbo])
                self.fbo = 0
            if self.color:
                self.GL.glDeleteTextures([self.color])
                self.color = 0
            if self.depth:
                self.GL.glDeleteRenderbuffers(1, [self.depth])
                self.depth = 0
        finally:
            self._leave(previous)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.executor.submit(self._release_gl).result(timeout=10)
        except Exception:
            pass
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        try:
            if self.gl_window:
                self.glfw.destroy_window(self.gl_window)
                self.gl_window = None
        except Exception:
            pass
        try:
            self.glfw.terminate()
        except Exception:
            pass


class _StormSceneWindow:
    """Morphology-agnostic Storm display bridge for TaskEnv (supports 1..8 visible envs)."""

    def __init__(self, env: Any, max_display_envs: int = 8) -> None:
        import omni.appwindow
        import omni.ui as ui
        import omni.usd
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

        self.Gf, self.Sdf, self.UsdGeom = Gf, Sdf, UsdGeom
        self.env = env
        self.robot = env._robot
        self.sim = env._isaac_env.sim
        self.stage = omni.usd.get_context().get_stage()
        self.display_envs = min(int(env.num_envs), max(1, int(max_display_envs)))
        self.follow_camera = not bool(getattr(env.robot_spec, "fix_root_link", False))
        self._last_focus = None

        # Open & flatten robot source USD in an anonymous layer so we never modify assets
        usd_path = str(env.robot_spec.usd_path)
        source = Usd.Stage.Open(Sdf.Layer.FindOrOpen(usd_path), Sdf.Layer.CreateAnonymous())
        source.SetEditTarget(source.GetSessionLayer())
        while True:
            instances = [p for p in source.Traverse() if p.IsInstance()]
            if not instances:
                break
            for p in instances:
                p.SetInstanceable(False)
        source = Usd.Stage.Open(source.Flatten())

        rb_bodies: dict[str, list[Any]] = {}
        all_named: dict[str, list[Any]] = {}
        root_prim = source.GetDefaultPrim() or source.GetPseudoRoot()
        for prim in Usd.PrimRange(root_prim):
            all_named.setdefault(prim.GetName(), []).append(prim)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rb_bodies.setdefault(prim.GetName(), []).append(prim)

        # Build stripped visual-only display trees for each displayed environment
        # self.env_transforms: list[list[tuple[int, translate_op, orient_op]]]
        self.env_transforms: list[list[tuple[int, Any, Any]]] = []
        body_names = list(self.robot.body_names)
        for e_idx in range(self.display_envs):
            per_env: list[tuple[int, Any, Any]] = []
            for b_idx, b_name in enumerate(body_names):
                cands = rb_bodies.get(b_name) or all_named.get(b_name) or []
                if not cands:
                    continue
                src_body = cands[0]
                dst_path = f"/World/DisplayRobots/env_{e_idx}/{b_name}"
                display_xform = UsdGeom.Xform.Define(self.stage, dst_path)
                for geom in src_body.GetChildren():
                    if geom.HasAPI(UsdPhysics.RigidBodyAPI) or geom.IsA(UsdPhysics.Joint):
                        continue
                    target = Sdf.Path(dst_path).AppendChild(geom.GetName())
                    _copy_display_geometry(source, geom, self.stage, target)
                per_env.append((b_idx, display_xform.AddTranslateOp(), display_xform.AddOrientOp()))
            self.env_transforms.append(per_env)

            # Hide original PhysX robot prim so it doesn't double-render frozen at origin
            orig_prim = self.stage.GetPrimAtPath(f"/World/envs/env_{e_idx}/Robot")
            if orig_prim and orig_prim.IsValid():
                UsdGeom.Imageable(orig_prim).MakeInvisible()

        # Crisp key light + silence textureless DomeLight Storm spam + 1280x720 window
        try:
            dome_prim = self.stage.GetPrimAtPath("/World/Light")
            if dome_prim and dome_prim.IsValid():
                UsdGeom.Imageable(dome_prim).MakeInvisible()
            UsdLux.DistantLight.Define(self.stage, "/World/ViewerLight").CreateIntensityAttr(3000.0)
        except Exception:
            pass
        try:
            omni.appwindow.get_default_app_window().resize(1280, 720)
        except Exception:
            pass

        # Morphology-aware initial camera framing across displayed envs
        roots = self.robot.data.root_pos_w[: self.display_envs].detach().cpu().numpy()
        center = roots.mean(axis=0)
        span = float(roots.ptp(axis=0).max()) if self.display_envs > 1 else 0.0
        if bool(getattr(env.robot_spec, "fix_root_link", False)):
            target = (float(center[0]), float(center[1]), float(center[2]) + 0.45)
            dist = 3.4 + 0.65 * span
            eye = (target[0] + 0.35 * dist, target[1] - dist, target[2] + 0.55)
        else:
            target = (float(center[0]), float(center[1]), float(center[2]) + 0.15)
            dist = 1.65 + 0.65 * span
            eye = (target[0] + 0.75 * dist, target[1] - 0.85 * dist, target[2] + 0.55)
        self.sim.set_camera_view(eye=eye, target=target)

        self.renderer = _DirectStormViewport(self.stage)
        try:
            console = ui.Workspace.get_window("Console")
            if console:
                console.visible = False
        except Exception:
            pass

    def update(self) -> None:
        all_pos = self.robot.data.body_pos_w[: self.display_envs].detach().cpu().numpy()
        all_rot = self.robot.data.body_quat_w[: self.display_envs].detach().cpu().numpy()
        with self.Sdf.ChangeBlock():
            for e_idx, per_env in enumerate(self.env_transforms):
                pos_e = all_pos[e_idx]
                rot_e = all_rot[e_idx]
                for b_idx, trans_op, orient_op in per_env:
                    p = pos_e[b_idx]
                    q = rot_e[b_idx]
                    trans_op.Set(self.Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                    orient_op.Set(
                        self.Gf.Quatf(
                            float(q[0]), self.Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))
                        )
                    )
        self._follow_robot(all_pos[0])
        self.renderer.update()

    def _follow_robot(self, env0_positions) -> None:
        if not self.follow_camera:
            return
        focus = self.Gf.Vec3d(
            float(env0_positions[0][0]),
            float(env0_positions[0][1]),
            float(env0_positions[0][2]),
        )
        prev = self._last_focus
        self._last_focus = focus
        if prev is None:
            return
        delta = focus - prev
        if delta.GetLength() < 1e-6:
            return
        cam_prim = self.stage.GetPrimAtPath(self.renderer.viewport.camera_path)
        if not cam_prim or not cam_prim.IsValid():
            return
        frustum = self.UsdGeom.Camera(cam_prim).GetCamera().frustum
        eye = frustum.position + delta
        self.sim.set_camera_view(
            eye=tuple(eye), target=tuple(eye + frustum.ComputeViewDirection())
        )

    def close(self) -> None:
        self.renderer.close()


def _load_inference_policy(ckpt_path: str, device: Any) -> Any:
    """Reconstruct MLP or GRU inference policy directly from checkpoint metadata."""
    import torch
    from algos.networks import build_policy_from_config

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    algo_sd = ckpt.get("algo_state_dict") or ckpt.get("algo") or {}
    policy_cfg = ckpt.get("policy_cfg") or ckpt.get("model_meta") or algo_sd.get("policy_cfg")
    sd = (
        ckpt.get("policy_state_dict")
        or ckpt.get("model_state_dict")
        or algo_sd.get("policy_state_dict")
        or ckpt
    )
    if policy_cfg is None:
        from core.export import _infer_meta_from_state_dict

        policy_cfg = _infer_meta_from_state_dict(sd)
        policy_cfg.setdefault("critic_dim", policy_cfg["actor_dim"])
    policy = build_policy_from_config(policy_cfg).to(device)
    policy.load_state_dict(sd, strict=False)
    policy.eval()
    return policy


def main() -> int:
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _on_signal)

    if len(sys.argv) < 2:
        print("Usage: viewer_runner.py <viewer_request.json>", file=sys.stderr)
        return 2

    req_path = Path(sys.argv[1])
    req = json.loads(req_path.read_text(encoding="utf-8"))
    mode = str(req.get("mode", "pose")).strip().lower()
    exp_id = str(req["exp_id"])
    num_envs = max(1, min(8, int(req.get("num_envs", 2))))
    ckpt_path = req.get("checkpoint")
    telemetry_file = Path(req["telemetry_file"])
    research_dir = Path(req.get("research_dir", "/workspace/v3/research"))

    if str(research_dir) not in sys.path:
        sys.path.insert(0, str(research_dir))

    _write_telemetry(
        telemetry_file,
        {"pid": os.getpid(), "step": 0, "valid_frames": 0, "fps": 0.0, "mode": mode, "exp_id": exp_id},
    )

    # 1. Boot OpenUSD Storm Isaac Kit app BEFORE importing torch/isaaclab/research
    kit_file = Path(__file__).resolve().parent / "gui.kit"
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=False,
        device="cuda:0",
        experience=str(kit_file) if kit_file.is_file() else "",
    )
    app = launcher.app

    # Re-install signal handlers (Kit init replaces Python signal handlers)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _on_signal)

    env = None
    window = None
    gui_sub = None
    try:
        import omni.kit.app
        import torch
        from core.config import discover_experiments
        import core.session as core_session

        # Register singleton app in core.session so nothing attempts a second AppLauncher
        core_session._GLOBAL_APP_LAUNCHER = launcher
        core_session._GLOBAL_SIMULATION_APP = app

        torch.set_num_threads(1)

        exps = discover_experiments(research_dir / "experiments")
        if exp_id not in exps:
            raise KeyError(f"Experiment not found: {exp_id} (available: {sorted(exps.keys())})")
        entry = exps[exp_id]
        if entry.build_env is None:
            raise RuntimeError(f"Experiment '{exp_id}' does not expose build_env()")

        cfg = entry.make_cfg()
        cfg.num_envs = num_envs
        cfg.gui = True
        cfg.compile_control = False

        env = entry.build_env(cfg, sim_backend="isaac", device="cuda:0")

        def _publish_telemetry(step_n: int) -> None:
            st = window.renderer.status() if window is not None else {}
            _write_telemetry(
                telemetry_file,
                {
                    "pid": os.getpid(),
                    "step": step_n,
                    "valid_frames": int(st.get("valid_frames", 0)),
                    "fps": round(float(st.get("average_render_fps", 0.0)), 1),
                    "resolution": st.get("resolution"),
                    "gpu": st.get("gpu"),
                    "mode": mode,
                    "exp_id": exp_id,
                    "ts": time.time(),
                },
            )

        if mode == "pose":
            env.reset()
            window = _StormSceneWindow(env, max_display_envs=num_envs)
            env._isaac_env.sim.pause()
            step_n = 0
            last_rep = 0.0
            while app.is_running() and not _STOP:
                t0 = time.monotonic()
                app.update()
                window.update()
                step_n += 1
                if step_n <= 3 or (t0 - last_rep) >= 0.6:
                    _publish_telemetry(step_n)
                    last_rep = t0
                sleep_s = (1.0 / 30.0) - (time.monotonic() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
            return 0

        # Policy rollout mode
        if not ckpt_path or not Path(str(ckpt_path)).is_file():
            raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")

        obs, _ = env.reset()
        window = _StormSceneWindow(env, max_display_envs=num_envs)
        gui_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            lambda _ev: window.update(),
            name="RL-Lab v3 Live Policy Storm Viewer",
        )

        policy = _load_inference_policy(str(ckpt_path), env.device)
        is_rec = bool(getattr(policy, "is_recurrent", False))
        hidden = policy.init_actor_hidden(num_envs, env.device) if is_rec else None
        dt = float(getattr(env, "step_dt", 0.02))
        step_n = 0
        last_rep = 0.0

        with torch.inference_mode():
            while app.is_running() and not _STOP:
                t0 = time.monotonic()
                policy_obs = obs["policy"] if isinstance(obs, dict) else obs
                if is_rec:
                    actions, hidden = policy.act_inference(policy_obs, hidden)
                else:
                    actions = policy.act_inference(policy_obs)
                obs, _rew, terminated, truncated, _extras = env.step(actions)
                if is_rec and hidden is not None:
                    dones = terminated | truncated
                    if bool(dones.any()):
                        hidden = policy.reset_hidden(hidden, dones)
                step_n += 1
                if step_n <= 3 or (t0 - last_rep) >= 0.6:
                    _publish_telemetry(step_n)
                    last_rep = t0
                sleep_s = dt - (time.monotonic() - t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        return 0
    finally:
        gui_sub = None
        if window is not None:
            try:
                window.close()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            app.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
