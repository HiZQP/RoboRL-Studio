"""Fast headless 3D MP4 video renderer (MuJoCo EGL/OSMesa -> H.264/MP4 with telemetry HUD)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import cv2
import imageio_ffmpeg
import numpy as np


def _draw_hud(
    frame_rgb: np.ndarray,
    *,
    robot: str,
    suite: str,
    step_idx: int,
    total_steps: int,
    time_s: float,
    vx: float = 0.0,
    cmd_vx: float = 0.0,
    tilt_deg: float = 0.0,
    height_m: float = 0.0,
    survived: bool = True,
) -> np.ndarray:
    img = np.ascontiguousarray(frame_rgb)
    h, w = img.shape[:2]
    # Top translucent HUD bar
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (15, 20, 28), -1)
    cv2.rectangle(overlay, (0, h - 30), (w, h), (15, 20, 28), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

    title = f"RL-Lab v3 | {robot} | {suite}"
    cv2.putText(img, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 245, 255), 1, cv2.LINE_AA)

    badge_txt = "ALIVE" if survived else "TERM"
    badge_col = (56, 210, 128) if survived else (240, 82, 82)
    cv2.putText(img, badge_txt, (w - 84, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, badge_col, 2, cv2.LINE_AA)

    metrics = (
        f"t={time_s:4.2f}s  vx={vx:+.2f}/{cmd_vx:+.2f} m/s  "
        f"tilt={tilt_deg:4.1f} deg  h={height_m:4.2f} m  step {step_idx}/{total_steps}"
    )
    cv2.putText(img, metrics, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (195, 215, 235), 1, cv2.LINE_AA)
    return img


def _encode_frames_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 30) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames to encode into MP4")
    h, w = frames[0].shape[:2]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_path = out_path.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    raw_bytes = b"".join(np.ascontiguousarray(fr, dtype=np.uint8).tobytes() for fr in frames)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, err = proc.communicate(input=raw_bytes, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encoding failed ({proc.returncode}): {err.decode('utf-8', 'ignore')[-600:]}")
    os.replace(tmp_path, out_path)
    return verify_mp4(out_path)


def _render_kinematic_fallback(
    traj: dict[str, Any], out_path: Path, width: int = 640, height: int = 360, fps: int = 30
) -> dict[str, Any]:
    """Pure OpenCV 3D projection fallback if headless OpenGL is unavailable."""
    root_pos = np.asarray(traj.get("root_pos", np.zeros((1, 3))), dtype=np.float32)
    root_rpy = np.asarray(traj.get("root_rpy", np.zeros((len(root_pos), 3))), dtype=np.float32)
    joint_pos = np.asarray(traj.get("joint_pos", np.zeros((len(root_pos), 1))), dtype=np.float32)
    vx_arr = np.asarray(traj.get("vx", np.zeros(len(root_pos))), dtype=np.float32)
    cmd_vx_arr = np.asarray(traj.get("cmd_vx", np.zeros(len(root_pos))), dtype=np.float32)
    times = np.asarray(traj.get("time_s", np.arange(len(root_pos)) / max(fps, 1)), dtype=np.float32)
    survived_arr = np.asarray(traj.get("survived", np.ones(len(root_pos))), dtype=bool)
    robot = str(traj.get("robot", "robot"))
    suite = str(traj.get("suite", "eval"))

    frames: list[np.ndarray] = []
    n = len(root_pos)
    for i in range(n):
        canvas = np.full((height, width, 3), (20, 26, 36), dtype=np.uint8)
        cx, cy = width // 2, int(height * 0.72)
        scale = 260.0
        # Draw ground grid
        cv2.line(canvas, (0, cy), (width, cy), (70, 95, 120), 2)
        for gx in range(-6, 7):
            px = int(cx + (gx * 0.4 - (root_pos[i, 0] % 0.4)) * scale)
            cv2.line(canvas, (px, cy), (px, cy + 14), (55, 72, 92), 1)

        is_fixed_chain = bool(traj.get("fix_root_link", False)) or any(
            k in robot.lower() for k in ("cartpole", "pendulum", "acrobot", "invpend")
        )
        if is_fixed_chain:
            cart_x = float(joint_pos[i, 0]) if joint_pos.shape[1] >= 1 else 0.0
            px = int(cx + cart_x * 110.0)
            py = int(height * 0.62)
            cv2.line(canvas, (40, py), (width - 40, py), (90, 100, 115), 4)
            cv2.rectangle(canvas, (px - 28, py - 14), (px + 28, py + 14), (46, 132, 220), -1)
            # Draw 1 or more chained poles cumulatively
            cur_x, cur_y = float(px), float(py - 10)
            cum_ang = 0.0
            max_ang = 0.0
            pole_colors = [(242, 115, 38), (64, 210, 155), (235, 195, 60)]
            seg_len = 135.0 if joint_pos.shape[1] <= 2 else 95.0
            for j_idx in range(1, joint_pos.shape[1]):
                ang = float(joint_pos[i, j_idx])
                cum_ang += ang
                max_ang = max(max_ang, abs(ang), abs(cum_ang))
                nx = cur_x + math.sin(cum_ang) * seg_len
                ny = cur_y - math.cos(cum_ang) * seg_len
                col = pole_colors[(j_idx - 1) % len(pole_colors)]
                cv2.line(canvas, (int(cur_x), int(cur_y)), (int(nx), int(ny)), col, 7)
                cv2.circle(canvas, (int(cur_x), int(cur_y)), 5, (235, 240, 245), -1)
                cur_x, cur_y = nx, ny
            tilt_deg = math.degrees(max_ang)
            h_m = float(root_pos[i, 2]) if root_pos.shape[1] >= 3 else 1.0
        else:
            h_m = float(root_pos[i, 2])
            pitch = float(root_rpy[i, 1])
            roll = float(root_rpy[i, 0])
            by = int(cy - h_m * scale)
            bx = cx
            # Wheels & legs schematic
            wy = cy - int(0.10 * scale)
            cv2.circle(canvas, (bx, wy), int(0.10 * scale), (50, 58, 70), -1)
            cv2.circle(canvas, (bx, wy), int(0.10 * scale), (220, 155, 50), 2)
            cv2.line(canvas, (bx, wy), (bx + 18, (wy + by) // 2), (185, 195, 210), 6)
            cv2.line(canvas, (bx + 18, (wy + by) // 2), (bx, by), (38, 175, 218), 7)
            dx = int(math.cos(pitch) * 42)
            dy = int(math.sin(pitch) * 42)
            cv2.line(canvas, (bx - dx, by - dy), (bx + dx, by + dy), (90, 165, 245), 16)
            tilt_deg = math.degrees(math.hypot(roll, pitch))

        frame = _draw_hud(
            canvas,
            robot=robot,
            suite=suite,
            step_idx=i + 1,
            total_steps=n,
            time_s=float(times[i]),
            vx=float(vx_arr[i]),
            cmd_vx=float(cmd_vx_arr[i]),
            tilt_deg=tilt_deg,
            height_m=h_m,
            survived=bool(survived_arr[i]),
        )
        frames.append(frame)
    return _encode_frames_mp4(frames, out_path, fps=fps)


def _find_free_joint(model: Any) -> tuple[bool, int]:
    """Dynamically locate the first mjJNT_FREE joint's qpos address (never assume index 0)."""
    import mujoco

    for jid in range(int(model.njnt)):
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return True, int(model.jnt_qposadr[jid])
    return False, -1


def _resolve_joint_offsets(
    joint_names: Sequence[str],
    *,
    joint_offsets: Any = None,
    control_spec: dict[str, Any] | None = None,
    robot_spec: Any = None,
    robot_name: str | None = None,
) -> np.ndarray:
    """Resolve canonical joint zero-offsets (q_mj = q_canonical + offset) aligned to `joint_names`."""
    names = [str(n) for n in joint_names]
    out = np.zeros(len(names), dtype=np.float64)
    if not names:
        return out

    # 1. Explicit offsets passed directly (dict[name -> float] or aligned sequence)
    if isinstance(joint_offsets, dict):
        for i, jn in enumerate(names):
            if jn in joint_offsets:
                out[i] = float(joint_offsets[jn])
        return out
    if joint_offsets is not None and isinstance(joint_offsets, (list, tuple, np.ndarray)):
        arr = np.asarray(joint_offsets, dtype=np.float64).reshape(-1)
        if arr.size >= len(names):
            out[:] = arr[: len(names)]
            return out

    # 2. control_spec groups (from interface_schema.json["control_spec"])
    off_map: dict[str, float] = {}
    if isinstance(control_spec, dict) and control_spec.get("groups"):
        for g in control_spec["groups"]:
            if not isinstance(g, dict):
                continue
            g_jns = list(g.get("joint_names") or [])
            g_offs = g.get("offsets")
            if isinstance(g_offs, (list, tuple)) and g_offs:
                for idx, jn in enumerate(g_jns):
                    off_map[str(jn)] = float(g_offs[idx % len(g_offs)])
            elif isinstance(g_offs, (int, float)):
                for jn in g_jns:
                    off_map[str(jn)] = float(g_offs)

    # 3. RobotSpec fallback (passed explicitly or loaded via active_robot.load_robot_spec)
    if not off_map:
        spec = robot_spec
        if spec is None and robot_name:
            try:
                from active_robot import load_robot_spec

                spec = load_robot_spec(str(robot_name))
            except Exception:
                spec = None
        if spec is not None and getattr(spec, "joint_groups", None):
            for g in spec.joint_groups:
                g_jns = list(g.joint_names)
                g_offs = list(g.offsets_tuple()) if hasattr(g, "offsets_tuple") else [0.0] * len(g_jns)
                for jn, ov in zip(g_jns, g_offs):
                    off_map[str(jn)] = float(ov)

    for i, jn in enumerate(names):
        if jn in off_map:
            out[i] = float(off_map[jn])
    return out


def _apply_frame_to_mujoco_data(
    model: Any,
    data: Any,
    *,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    joint_pos: np.ndarray,
    joint_names: Sequence[str],
    joint_offsets: Any = None,
    control_spec: dict[str, Any] | None = None,
    robot_spec: Any = None,
    robot_name: str | None = None,
    joint_pos_includes_offset: bool = False,
    forward: bool = True,
) -> tuple[bool, int]:
    """Write a single trajectory frame into MuJoCo `data.qpos`, reversing canonical joint offsets."""
    import mujoco

    has_free, free_adr = _find_free_joint(model)
    if has_free and free_adr >= 0 and free_adr + 7 <= int(model.nq):
        data.qpos[free_adr : free_adr + 3] = np.asarray(root_pos, dtype=np.float64)[:3]
        q = np.asarray(root_quat, dtype=np.float64)[:4]
        qn = float(np.linalg.norm(q))
        data.qpos[free_adr + 3 : free_adr + 7] = q / qn if qn > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])

    offsets = (
        np.zeros(len(joint_names), dtype=np.float64)
        if joint_pos_includes_offset
        else _resolve_joint_offsets(
            joint_names,
            joint_offsets=joint_offsets,
            control_spec=control_spec,
            robot_spec=robot_spec,
            robot_name=robot_name,
        )
    )
    jpos_arr = np.asarray(joint_pos, dtype=np.float64).reshape(-1)
    for src_i, jname in enumerate(joint_names):
        if src_i >= jpos_arr.size:
            break
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(jname)))
        if jid < 0 or int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        qadr = int(model.jnt_qposadr[jid])
        if qadr < int(model.nq):
            # Core sign parity (core/sensors.py:354 & eval/sim2sim.py:651,709):
            #   q_canonical = q_physical - offset  ==>  q_mj = q_canonical + offset
            data.qpos[qadr] = float(jpos_arr[src_i]) + float(offsets[src_i])

    if forward:
        mujoco.mj_forward(model, data)
    return has_free, free_adr


def _render_mujoco_inprocess(
    mjcf_path: Path,
    traj_npz: Path,
    out_mp4: Path,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
) -> dict[str, Any]:
    """Render trajectory directly with MuJoCo 3D Renderer (must be called in fresh proc with MUJOCO_GL set)."""
    import mujoco

    data_npz = np.load(str(traj_npz), allow_pickle=True)
    meta = json.loads(str(data_npz["meta_json"]))
    root_pos = data_npz["root_pos"]
    root_quat = data_npz["root_quat"]  # [T, 4] wxyz
    joint_pos = data_npz["joint_pos"]  # [T, J]
    joint_names: list[str] = list(meta.get("joint_names", []))
    joint_offsets = meta.get("joint_offsets")
    control_spec = meta.get("control_spec") if isinstance(meta.get("control_spec"), dict) else None
    joint_pos_includes_offset = bool(meta.get("joint_pos_includes_offset", False))
    vx_arr = data_npz["vx"]
    cmd_vx_arr = data_npz["cmd_vx"]
    root_rpy = data_npz["root_rpy"]
    times = data_npz["time_s"]
    survived_arr = data_npz["survived"]
    robot = str(meta.get("robot", mjcf_path.stem))
    suite = str(meta.get("suite", "eval"))

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    offsets = (
        np.zeros(len(joint_names), dtype=np.float64)
        if joint_pos_includes_offset
        else _resolve_joint_offsets(
            joint_names,
            joint_offsets=joint_offsets,
            control_spec=control_spec,
            robot_name=robot,
        )
    )
    has_free, _ = _find_free_joint(model)

    # Identify hinge vs slide joint indices for fixed-base camera & HUD telemetry
    slide_src_indices = [
        src_i
        for src_i, jname in enumerate(joint_names)
        if (jid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)) >= 0
        and model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE
    ]
    hinge_src_indices = [
        src_i
        for src_i, jname in enumerate(joint_names)
        if (jid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)) >= 0
        and model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE
    ]

    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    if not has_free:
        cam.distance = 3.4
        cam.elevation = -10.0
        cam.azimuth = 90.0
    else:
        cam.distance = 2.0
        cam.elevation = -18.0
        cam.azimuth = 130.0

    frames: list[np.ndarray] = []
    n = len(times)
    try:
        for i in range(n):
            _apply_frame_to_mujoco_data(
                model,
                data,
                root_pos=root_pos[i],
                root_quat=root_quat[i],
                joint_pos=joint_pos[i],
                joint_names=joint_names,
                joint_offsets=offsets,
                joint_pos_includes_offset=joint_pos_includes_offset,
                forward=True,
            )

            if has_free:
                cam.lookat[:] = [float(root_pos[i, 0]), float(root_pos[i, 1]), max(0.35, float(root_pos[i, 2]) * 0.75)]
            else:
                cx_val = float(joint_pos[i, slide_src_indices[0]]) if slide_src_indices else 0.0
                base_z = float(root_pos[i, 2]) if root_pos.shape[1] >= 3 and root_pos[i, 2] > 0.05 else 1.0
                cam.lookat[:] = [cx_val * 0.5, 0.0, base_z + 0.35]

            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()

            if not has_free and hinge_src_indices:
                tilt_deg = max(abs(math.degrees(float(joint_pos[i, hi]))) for hi in hinge_src_indices)
                h_m = float(root_pos[i, 2]) if root_pos.shape[1] >= 3 else 1.0
            else:
                tilt_deg = math.degrees(math.hypot(float(root_rpy[i, 0]), float(root_rpy[i, 1])))
                h_m = float(root_pos[i, 2])

            frame = _draw_hud(
                rgb,
                robot=robot,
                suite=suite,
                step_idx=i + 1,
                total_steps=n,
                time_s=float(times[i]),
                vx=float(vx_arr[i]),
                cmd_vx=float(cmd_vx_arr[i]),
                tilt_deg=tilt_deg,
                height_m=h_m,
                survived=bool(survived_arr[i]),
            )
            frames.append(frame)
    finally:
        renderer.close()

    return _encode_frames_mp4(frames, out_mp4, fps=fps)


def render_trajectory_mp4(
    traj: dict[str, Any],
    out_path: str | Path,
    mjcf_path: str | Path | None = None,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
    robot_spec: Any = None,
    control_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render a recorded simulation trajectory into a browser-playable H.264 MP4.

    Spawns a clean short subprocess for MuJoCo EGL/OSMesa 3D rendering so it never conflicts with
    an active Isaac Sim Vulkan context in the parent process; falls back to kinematic projection
    only if headless GL fails.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = int(len(traj.get("time_s", traj.get("root_pos", []))))
    if n == 0:
        raise ValueError("Empty trajectory cannot be rendered to MP4")

    if mjcf_path is not None and Path(mjcf_path).exists():
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "traj.npz"
            jnames = list(traj.get("joint_names", []))
            rname = str(traj.get("robot", Path(mjcf_path).stem))
            resolved_offs = _resolve_joint_offsets(
                jnames,
                joint_offsets=traj.get("joint_offsets"),
                control_spec=control_spec or traj.get("control_spec"),
                robot_spec=robot_spec,
                robot_name=rname,
            )
            meta: dict[str, Any] = {
                "robot": rname,
                "suite": str(traj.get("suite", "eval")),
                "joint_names": jnames,
                "joint_offsets": [float(v) for v in resolved_offs.tolist()],
                "joint_pos_includes_offset": bool(traj.get("joint_pos_includes_offset", False)),
            }
            cs_val = control_spec or traj.get("control_spec")
            if isinstance(cs_val, dict):
                meta["control_spec"] = cs_val
            np.savez_compressed(
                npz_path,
                meta_json=np.array(json.dumps(meta)),
                root_pos=np.asarray(traj.get("root_pos", np.zeros((n, 3))), dtype=np.float32),
                root_quat=np.asarray(
                    traj.get("root_quat", np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))),
                    dtype=np.float32,
                ),
                root_rpy=np.asarray(traj.get("root_rpy", np.zeros((n, 3))), dtype=np.float32),
                joint_pos=np.asarray(traj.get("joint_pos", np.zeros((n, 1))), dtype=np.float32),
                vx=np.asarray(traj.get("vx", np.zeros(n)), dtype=np.float32),
                cmd_vx=np.asarray(traj.get("cmd_vx", np.zeros(n)), dtype=np.float32),
                time_s=np.asarray(traj.get("time_s", np.arange(n) / max(fps, 1)), dtype=np.float32),
                survived=np.asarray(traj.get("survived", np.ones(n)), dtype=bool),
            )
            research_dir = str(Path(__file__).resolve().parents[1])
            for backend in ("egl", "osmesa"):
                env = os.environ.copy()
                env["MUJOCO_GL"] = backend
                prev_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{research_dir}{os.pathsep}{prev_pp}" if prev_pp else research_dir
                cmd = [
                    sys.executable,
                    "-m",
                    "eval.video",
                    "--mjcf",
                    str(mjcf_path),
                    "--traj",
                    str(npz_path),
                    "--out",
                    str(out),
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--fps",
                    str(fps),
                ]
                res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
                if res.returncode == 0 and out.exists() and out.stat().st_size > 1024:
                    info = verify_mp4(out)
                    info["renderer"] = f"mujoco_{backend}"
                    return info

    info = _render_kinematic_fallback(traj, out, width=width, height=height, fps=fps)
    info["renderer"] = "kinematic_fallback"
    return info


def verify_mp4(path: str | Path) -> dict[str, Any]:
    """Validate that an MP4 file exists, is non-empty, and decodes real non-black frames."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file missing: {p}")
    size_bytes = p.stat().st_size
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open MP4: {p}")
    frame_count = 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    mean_luma = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_count < 5:
                mean_luma += float(frame.mean())
            frame_count += 1
    finally:
        cap.release()
    avg_luma = mean_luma / max(1, min(frame_count, 5))
    return {
        "path": str(p),
        "size_bytes": int(size_bytes),
        "frames": int(frame_count),
        "width": int(w),
        "height": int(h),
        "fps": round(fps, 2),
        "mean_luma": round(avg_luma, 2),
        "valid": bool(size_bytes > 1024 and frame_count > 0 and avg_luma > 1.0),
    }


def _cli_main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mjcf", required=True)
    p.add_argument("--traj", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()
    info = _render_mujoco_inprocess(
        Path(args.mjcf), Path(args.traj), Path(args.out), args.width, args.height, args.fps
    )
    print(json.dumps(info))


if __name__ == "__main__":
    _cli_main()
