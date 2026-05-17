#!/usr/bin/env python3
"""Overlay websocket_pi pred/actual trajectories on recorded third-person video.

Inputs:
  1) websocket_pi trace file from ``mshab.evaluate``:
       .../websocket_pi_inference_trace.pt
  2) the corresponding eval video from ``RecordEpisode.flush_video``:
       .../eval_videos/<id>.mp4

Output:
  - an MP4 where each frame overlays the trajectory chunk issued at that step:
      - ``pred_traj`` (green)
      - ``actual_traj`` (red)
      - ``pred_traj_predictor`` (magenta)
      - on-screen MSE over xyz (aligned to min horizon): pred vs actual, pred_tp vs actual
        (full-horizon lines drop the last waypoint; also MSE@4 / MSE@8 over the first waypoints)

Camera source:
  ``mshab/mshab/envs/sequential_task.py``:
    _default_human_render_camera_configs (render_mode != "human")
      CameraConfig(
        "render_camera",
        sapien_utils.look_at([-0.2, 0.5, 1], [0.2, -0.2, 0]),
        512, 512, 1.75, 0.01, 10, mount=self.agent.torso_lift_link
      )

Important frame details:
  - ``pred_traj`` / ``actual_traj`` from trace are in the chunk-start **base** frame.
  - The third-person render camera is mounted on ``torso_lift_link``, and the ``look_at`` pose in
    ``SequentialTaskEnv`` is in the **torso frame**.
  - ``render_mode="all"`` tiles images; for this setup the MP4 is typically 640x512 where the
    left 512x512 panel is the third-person camera and the right 128x512 is sensor previews.

So projection must do:
  1) base -> torso (via torso_lift_joint origin + q)
  2) torso -> camera (look_at extrinsic)
  3) camera -> image (K on the left render panel, then add panel x-offset)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch


def _load_trace(path: Path) -> Dict[str, Any]:
    # Trace contains numpy arrays nested in lists/dicts.
    return torch.load(path, map_location="cpu", weights_only=False)


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return v / n


def _look_at_pose_matrix_sapien(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Reproduce ``mani_skill.utils.sapien_utils.look_at`` exactly (rotation columns [forward, left, up])."""
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.asarray(up, dtype=np.float64).reshape(3)

    forward = _normalize(target - eye)
    up_n = _normalize(up)
    left = _normalize(np.cross(up_n, forward))
    up_ortho = np.cross(forward, left)
    up_ortho = _normalize(up_ortho)

    r = np.stack([forward, left, up_ortho], axis=-1)
    t = eye.reshape(3, 1)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = r
    T[:3, 3:4] = t
    return T


def _sapien_pose_to_opencv_extrinsic(sapien_pose_matrix: np.ndarray) -> np.ndarray:
    """Mirror ``mani_skill.utils.sapien_utils.sapiens_pose_to_opencv_extrinsic``."""
    sapien2opencv = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return sapien2opencv @ np.linalg.inv(np.asarray(sapien_pose_matrix, dtype=np.float64))


def _torso_compensated_tvec(
    r_base_to_cam: np.ndarray,
    t_base_to_cam_ref: np.ndarray,
    q_torso: float,
    q_torso_ref: float,
) -> np.ndarray:
    """Adjust camera translation when torso_lift_joint changes.

    Same formula used in ``scripts/visualize_mshab_relative_traj.py``:
      t_new = t_ref - R @ [0, 0, q - q_ref]
    """
    delta = np.array([0.0, 0.0, float(q_torso) - float(q_torso_ref)], dtype=np.float64).reshape(3, 1)
    return np.asarray(t_base_to_cam_ref, dtype=np.float64).reshape(3, 1) - r_base_to_cam @ delta


def _base_to_torso_translation(q_torso: float) -> np.ndarray:
    """Fetch URDF: torso_lift_joint origin in base + prismatic z displacement.

    From ``mani_skill/assets/robots/fetch/fetch.urdf``:
      joint torso_lift_joint:
        origin xyz = [-0.086875, 0, 0.37743]
        axis = [0, 0, 1]
    """
    return np.array([-0.086875, 0.0, 0.37743 + float(q_torso)], dtype=np.float64).reshape(3, 1)


def _camera_extrinsic_for_base_points(
    *,
    eye_torso: np.ndarray,
    target_torso: np.ndarray,
    up_torso: np.ndarray,
    q_torso: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return OpenCV extrinsic (R, t) s.t. ``P_cam = R @ P_base + t``.

    Chain (all in SAPIEN convention first):
      T_base_cam = T_base_torso(q) @ T_torso_cam(look_at)
    then convert to OpenCV world->camera with sapien2opencv @ inv(T_base_cam).
    """
    t_base_torso = _base_to_torso_translation(float(q_torso))
    T_base_torso = np.eye(4, dtype=np.float64)
    T_base_torso[:3, 3:4] = t_base_torso

    T_torso_cam = _look_at_pose_matrix_sapien(eye_torso, target_torso, up_torso)
    T_base_cam = T_base_torso @ T_torso_cam
    ex = _sapien_pose_to_opencv_extrinsic(T_base_cam)
    r_base_to_cam = ex[:3, :3]
    t_base_to_cam = ex[:3, 3:4]
    return r_base_to_cam, t_base_to_cam


def _project_points_base_to_image(
    xyz_base: np.ndarray,
    r_base_to_cam: np.ndarray,
    t_base_to_cam: np.ndarray,
    k_mat: np.ndarray,
) -> np.ndarray:
    if xyz_base.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.asarray(xyz_base, dtype=np.float64).reshape(-1, 1, 3)
    rvec, _ = cv2.Rodrigues(np.asarray(r_base_to_cam, dtype=np.float64))
    tvec = np.asarray(t_base_to_cam, dtype=np.float64).reshape(3, 1)
    dist = np.zeros(4, dtype=np.float64)
    uv, _ = cv2.projectPoints(pts, rvec, tvec, np.asarray(k_mat, dtype=np.float64), dist)
    return uv.reshape(-1, 2)


def _load_head_camera_json(path: Path) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load base->camera OpenCV (R, t) and optional K for fetch_head camera."""
    with open(path, "r", encoding="utf-8") as f:
        root = json.load(f)

    # Preferred dump format from scripts/dump_mshab_fetch_camera.py
    if isinstance(root.get("for_visualize_mshab"), dict):
        cam = root["for_visualize_mshab"]
        r = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64).reshape(3, 1)
        k = np.asarray(cam["K"], dtype=np.float64) if cam.get("K") is not None else None
        return r, t, k

    # Fallback: sensors list with fetch_head entry
    for s in root.get("sensors", []):
        if isinstance(s, dict) and s.get("name") == "fetch_head" and "R" in s and "t" in s:
            r = np.asarray(s["R"], dtype=np.float64)
            t = np.asarray(s["t"], dtype=np.float64).reshape(3, 1)
            k = np.asarray(s["K"], dtype=np.float64) if s.get("K") is not None else None
            return r, t, k

    raise ValueError(f"Could not find fetch_head camera (R,t) in {path}")


def _rescale_uv_from_calib_to_tile(uv: np.ndarray, k_calib: np.ndarray, tile_w: int, tile_h: int) -> np.ndarray:
    """Rescale projected UV if K was calibrated at a different image size."""
    if uv.size == 0:
        return uv
    cx = float(k_calib[0, 2])
    cy = float(k_calib[1, 2])
    src_w = max(1.0, 2.0 * cx + 1.0)
    src_h = max(1.0, 2.0 * cy + 1.0)
    sx = float(tile_w) / src_w
    sy = float(tile_h) / src_h
    out = uv.copy()
    out[:, 0] *= sx
    out[:, 1] *= sy
    return out


def _draw_polyline(
    bgr: np.ndarray,
    uv: np.ndarray,
    *,
    color_bgr: Tuple[int, int, int],
    label: str,
) -> None:
    if uv.size == 0:
        return
    h, w = bgr.shape[:2]
    line_thick = max(1, w // 128)
    dot_r = max(1, w // 256)
    n = uv.shape[0]
    for i in range(1, n):
        p0 = (int(round(uv[i - 1, 0])), int(round(uv[i - 1, 1])))
        p1 = (int(round(uv[i, 0])), int(round(uv[i, 1])))
        cv2.line(bgr, p0, p1, color_bgr, line_thick, lineType=cv2.LINE_AA)
    for i in range(n):
        cx = int(round(uv[i, 0]))
        cy = int(round(uv[i, 1]))
        cv2.circle(bgr, (cx, cy), dot_r, color_bgr, -1, lineType=cv2.LINE_AA)
    # Mark trajectory start.
    cv2.circle(
        bgr,
        (int(round(uv[0, 0])), int(round(uv[0, 1]))),
        max(2, w // 128),
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        bgr,
        label,
        (int(round(uv[0, 0])) + 4, int(round(uv[0, 1])) - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        color_bgr,
        1,
        lineType=cv2.LINE_AA,
    )


def _traj_pair_mse(
    a_xyz: Optional[np.ndarray],
    b_xyz: Optional[np.ndarray],
    *,
    drop_last: int = 0,
    prefix: Optional[int] = None,
) -> Optional[float]:
    """Mean squared error over xyz after aligning to ``min(T_a, T_b)`` waypoints.

    If ``drop_last > 0``, removes that many trailing waypoints before averaging (for the
    main on-screen MSE we use ``drop_last=1``). If ``prefix`` is set, only the first
    ``prefix`` aligned points are used (requires at least that many points).
    """
    if a_xyz is None or b_xyz is None or a_xyz.size == 0 or b_xyz.size == 0:
        return None
    a = np.asarray(a_xyz, dtype=np.float64).reshape(-1, 3)[:, :3]
    b = np.asarray(b_xyz, dtype=np.float64).reshape(-1, 3)[:, :3]
    t = min(a.shape[0], b.shape[0])
    if t <= 0:
        return None
    a_s = a[:t]
    b_s = b[:t]
    if drop_last > 0:
        if t <= drop_last:
            return None
        a_s = a_s[:-drop_last]
        b_s = b_s[:-drop_last]
    if prefix is not None:
        if a_s.shape[0] < prefix:
            return None
        a_s = a_s[:prefix]
        b_s = b_s[:prefix]
    if a_s.shape[0] <= 0:
        return None
    diff = a_s - b_s
    return float(np.mean(diff * diff))


def _fmt_mse(v: Optional[float]) -> str:
    return f"{v:.6g}" if v is not None else "n/a"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True, help="Path to websocket_pi_inference_trace.pt")
    p.add_argument("--video", type=Path, required=True, help="Path to corresponding eval video (e.g., eval_videos/38.mp4)")
    p.add_argument("--out", type=Path, required=True, help="Output MP4 path")

    p.add_argument("--env-idx", type=int, default=0, help="Environment index to visualize from trace records")
    p.add_argument(
        "--fov-rad",
        type=float,
        default=1.75,
        help="Third-person camera FOV (radians), from SequentialTaskEnv CameraConfig",
    )
    p.add_argument(
        "--cam-eye",
        type=float,
        nargs=3,
        default=(-0.2, 0.5, 1.0),
        help="Camera eye in mounted-frame look_at config (default from SequentialTaskEnv).",
    )
    p.add_argument(
        "--cam-target",
        type=float,
        nargs=3,
        default=(0.2, -0.2, 0.0),
        help="Camera target in mounted-frame look_at config (default from SequentialTaskEnv).",
    )
    p.add_argument(
        "--cam-up",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 1.0),
        help="Camera up vector.",
    )

    p.add_argument("--torso-state-idx", type=int, default=0, help="Index of torso_lift_joint in record['state']")
    p.add_argument(
        "--torso-ref-q",
        type=float,
        default=None,
        help="Reference torso_lift_joint for camera t-ref. Default: first record's torso state.",
    )
    p.add_argument(
        "--no-torso-compensation",
        action="store_true",
        help="Disable torso compensation and use fixed camera translation.",
    )
    p.add_argument("--max-frames", type=int, default=None, help="Optionally cap number of output frames")
    p.add_argument(
        "--panel-x",
        type=int,
        default=None,
        help="Left x-offset of the third-person panel in input video. Default: auto detect.",
    )
    p.add_argument(
        "--panel-width",
        type=int,
        default=None,
        help="Width of the third-person panel. Default: auto detect (usually == frame height for render_mode=all).",
    )
    p.add_argument(
        "--draw-head-panel",
        action="store_true",
        help="Also overlay trajectories on fetch_head_rgb small panel on the right.",
    )
    p.add_argument(
        "--no-draw-predictor",
        action="store_true",
        help="Do not draw record['pred_traj_predictor'] even if present.",
    )
    p.add_argument(
        "--head-camera-json",
        type=Path,
        default=None,
        help="Camera JSON for fetch_head (from scripts/dump_mshab_fetch_camera.py). Required with --draw-head-panel.",
    )
    p.add_argument(
        "--head-tile-index",
        type=int,
        default=0,
        help="Index of fetch_head_rgb tile in right sensor column (top=0). Default 0.",
    )
    p.add_argument(
        "--head-tile-count",
        type=int,
        default=4,
        help="Number of stacked tiles in right sensor column. Default 4 for rgbd fetch_head/fetch_hand.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    trace = _load_trace(args.trace)
    records = trace.get("records", [])
    if not isinstance(records, list):
        raise SystemExit("Invalid trace: records must be a list")

    # Build step -> record mapping for the requested env.
    per_step: Dict[int, Dict[str, Any]] = {}
    for rec in records:
        if int(rec.get("env_idx", -1)) != int(args.env_idx):
            continue
        step = int(rec.get("step", -1))
        if step < 0:
            continue
        # Keep first record per step (buffered policy should yield one).
        per_step.setdefault(step, rec)
    if not per_step:
        raise SystemExit(f"No records found for env_idx={args.env_idx}")

    eye_torso = np.array(args.cam_eye, dtype=np.float64)
    target_torso = np.array(args.cam_target, dtype=np.float64)
    up_torso = np.array(args.cam_up, dtype=np.float64)

    torso_ref_q = args.torso_ref_q
    if torso_ref_q is None:
        first_rec = per_step[min(per_step.keys())]
        st = np.asarray(first_rec.get("state", []), dtype=np.float64).ravel()
        if st.size > args.torso_state_idx:
            torso_ref_q = float(st[args.torso_state_idx])

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # For render_mode="all", video is tiled (e.g., 640x512). The third-person render camera occupies
    # the left panel; compute K on that panel only.
    if args.panel_width is not None:
        panel_w = int(args.panel_width)
    elif width > height:
        panel_w = int(height)
    else:
        panel_w = int(width)
    panel_h = int(height)
    panel_x = int(args.panel_x) if args.panel_x is not None else 0
    sensor_col_w = max(0, width - (panel_x + panel_w))

    # Camera intrinsics from CameraConfig fov + render panel size.
    f = 0.5 * float(panel_w) / np.tan(0.5 * float(args.fov_rad))
    k_mat = np.array(
        [[f, 0.0, 0.5 * (panel_w - 1)], [0.0, f, 0.5 * (panel_h - 1)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # Optional fetch_head_rgb small-panel projection setup.
    head_r_ref = head_t_ref = head_k_calib = None
    head_k_tile = None
    head_x0 = head_y0 = head_w = head_h = None
    if args.draw_head_panel:
        if args.head_camera_json is None:
            raise SystemExit("--draw-head-panel requires --head-camera-json")
        head_r_ref, head_t_ref, head_k_calib = _load_head_camera_json(args.head_camera_json.expanduser().resolve())

        if sensor_col_w <= 0:
            raise SystemExit("No right sensor column detected in this video; cannot draw head panel overlay.")
        tile_count = max(1, int(args.head_tile_count))
        tile_idx = int(args.head_tile_index)
        if tile_idx < 0 or tile_idx >= tile_count:
            raise SystemExit(f"--head-tile-index must be in [0, {tile_count - 1}]")

        head_w = int(sensor_col_w)
        head_h = int(height // tile_count)
        head_x0 = int(panel_x + panel_w)
        head_y0 = int(tile_idx * head_h)

        if head_k_calib is None:
            # Fallback pinhole if JSON does not include K.
            f_head = 0.5 * float(head_w) / np.tan(0.5 * float(args.fov_rad))
            head_k_tile = np.array(
                [[f_head, 0.0, 0.5 * (head_w - 1)], [0.0, f_head, 0.5 * (head_h - 1)], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        else:
            head_k_tile = head_k_calib

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Failed to open output writer: {args.out}")

    frame_idx = 0
    n_written = 0
    draw_predictor = not args.no_draw_predictor
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames is not None and frame_idx >= int(args.max_frames):
            break

        rec = per_step.get(frame_idx)
        if rec is not None:
            pred = rec.get("pred_traj")
            actual = rec.get("actual_traj")
            pred_predictor = rec.get("pred_traj_predictor")
            pred_xyz = np.asarray(pred, dtype=np.float64)[:, :3] if isinstance(pred, np.ndarray) and pred.ndim == 2 else None
            actual_xyz = (
                np.asarray(actual, dtype=np.float64)[:, :3] if isinstance(actual, np.ndarray) and actual.ndim == 2 else None
            )
            pred_predictor_xyz = (
                np.asarray(pred_predictor, dtype=np.float64)[:, :3]
                if isinstance(pred_predictor, np.ndarray) and pred_predictor.ndim == 2
                else None
            )

            q_for_cam = torso_ref_q if torso_ref_q is not None else 0.0
            if not args.no_torso_compensation and torso_ref_q is not None:
                st = np.asarray(rec.get("state", []), dtype=np.float64).ravel()
                if st.size > args.torso_state_idx:
                    q_for_cam = float(st[args.torso_state_idx])

            r_base_to_cam, t_base_to_cam = _camera_extrinsic_for_base_points(
                eye_torso=eye_torso,
                target_torso=target_torso,
                up_torso=up_torso,
                q_torso=q_for_cam,
            )
            if args.draw_head_panel:
                head_r = np.asarray(head_r_ref, dtype=np.float64)
                # Head camera JSON was dumped at q_ref (typically reset). Compensate for torso shift.
                if torso_ref_q is not None:
                    head_t = _torso_compensated_tvec(head_r, head_t_ref, q_for_cam, torso_ref_q)
                else:
                    head_t = np.asarray(head_t_ref, dtype=np.float64).reshape(3, 1)

            if pred_xyz is not None and pred_xyz.size > 0:
                uv_pred = _project_points_base_to_image(pred_xyz, r_base_to_cam, t_base_to_cam, k_mat)
                uv_pred[:, 0] += float(panel_x)
                _draw_polyline(frame, uv_pred, color_bgr=(0, 255, 0), label="pred")
                if args.draw_head_panel:
                    uv_pred_head = _project_points_base_to_image(pred_xyz, head_r, head_t, head_k_tile)
                    if head_k_calib is not None:
                        uv_pred_head = _rescale_uv_from_calib_to_tile(uv_pred_head, head_k_calib, head_w, head_h)
                    uv_pred_head[:, 0] += float(head_x0)
                    uv_pred_head[:, 1] += float(head_y0)
                    _draw_polyline(frame, uv_pred_head, color_bgr=(0, 255, 0), label="pred")
            if actual_xyz is not None and actual_xyz.size > 0:
                uv_actual = _project_points_base_to_image(actual_xyz, r_base_to_cam, t_base_to_cam, k_mat)
                uv_actual[:, 0] += float(panel_x)
                _draw_polyline(frame, uv_actual, color_bgr=(0, 0, 255), label="actual")
                if args.draw_head_panel:
                    uv_actual_head = _project_points_base_to_image(actual_xyz, head_r, head_t, head_k_tile)
                    if head_k_calib is not None:
                        uv_actual_head = _rescale_uv_from_calib_to_tile(uv_actual_head, head_k_calib, head_w, head_h)
                    uv_actual_head[:, 0] += float(head_x0)
                    uv_actual_head[:, 1] += float(head_y0)
                    _draw_polyline(frame, uv_actual_head, color_bgr=(0, 0, 255), label="actual")
            if draw_predictor and pred_predictor_xyz is not None and pred_predictor_xyz.size > 0:
                uv_pred_predictor = _project_points_base_to_image(pred_predictor_xyz, r_base_to_cam, t_base_to_cam, k_mat)
                uv_pred_predictor[:, 0] += float(panel_x)
                _draw_polyline(frame, uv_pred_predictor, color_bgr=(255, 0, 255), label="pred_tp")
                if args.draw_head_panel:
                    uv_pred_predictor_head = _project_points_base_to_image(pred_predictor_xyz, head_r, head_t, head_k_tile)
                    if head_k_calib is not None:
                        uv_pred_predictor_head = _rescale_uv_from_calib_to_tile(
                            uv_pred_predictor_head, head_k_calib, head_w, head_h
                        )
                    uv_pred_predictor_head[:, 0] += float(head_x0)
                    uv_pred_predictor_head[:, 1] += float(head_y0)
                    _draw_polyline(frame, uv_pred_predictor_head, color_bgr=(255, 0, 255), label="pred_tp")

            cv2.putText(
                frame,
                (
                    f"step={frame_idx} H_pred={0 if pred_xyz is None else len(pred_xyz)} "
                    f"H_act={0 if actual_xyz is None else len(actual_xyz)} "
                    f"H_tp={0 if pred_predictor_xyz is None else len(pred_predictor_xyz)} "
                    f"panel=({panel_x},{panel_w}x{panel_h})"
                ),
                (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "pred(green) actual(red) pred_tp(magenta)",
                (6, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                lineType=cv2.LINE_AA,
            )
            mse_pred_actual = (
                _traj_pair_mse(pred_xyz, actual_xyz, drop_last=1)
                if pred_xyz is not None and actual_xyz is not None
                else None
            )
            mse_tp_actual = (
                _traj_pair_mse(pred_predictor_xyz, actual_xyz, drop_last=1)
                if pred_predictor_xyz is not None and actual_xyz is not None
                else None
            )
            mse4_pred_actual = (
                _traj_pair_mse(pred_xyz, actual_xyz, prefix=4)
                if pred_xyz is not None and actual_xyz is not None
                else None
            )
            mse8_pred_actual = (
                _traj_pair_mse(pred_xyz, actual_xyz, prefix=8)
                if pred_xyz is not None and actual_xyz is not None
                else None
            )
            mse4_tp_actual = (
                _traj_pair_mse(pred_predictor_xyz, actual_xyz, prefix=4)
                if pred_predictor_xyz is not None and actual_xyz is not None
                else None
            )
            mse8_tp_actual = (
                _traj_pair_mse(pred_predictor_xyz, actual_xyz, prefix=8)
                if pred_predictor_xyz is not None and actual_xyz is not None
                else None
            )
            mse_line = (
                f"MSE(pred,actual) no_last={mse_pred_actual:.6g}"
                if mse_pred_actual is not None
                else "MSE(pred,actual) no_last=n/a"
            )
            mse_line2 = (
                f"MSE(pred_tp,actual) no_last={mse_tp_actual:.6g}"
                if mse_tp_actual is not None
                else "MSE(pred_tp,actual) no_last=n/a"
            )
            mse_line3 = f"MSE@4 pred={_fmt_mse(mse4_pred_actual)} pred_tp={_fmt_mse(mse4_tp_actual)}"
            mse_line4 = f"MSE@8 pred={_fmt_mse(mse8_pred_actual)} pred_tp={_fmt_mse(mse8_tp_actual)}"
            cv2.putText(
                frame,
                mse_line,
                (6, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (200, 255, 200),
                1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                mse_line2,
                (6, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 200, 255),
                1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                mse_line3,
                (6, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (200, 220, 255),
                1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                mse_line4,
                (6, 96),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (200, 220, 255),
                1,
                lineType=cv2.LINE_AA,
            )
            if args.draw_head_panel:
                cv2.putText(
                    frame,
                    f"fetch_head_rgb tile={args.head_tile_index}/{args.head_tile_count}",
                    (int(head_x0) + 2, int(head_y0) + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                    lineType=cv2.LINE_AA,
                )

        writer.write(frame)
        n_written += 1
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Wrote {n_written} frames to {args.out}")


if __name__ == "__main__":
    main()

