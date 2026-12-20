"""Hybrid closed-loop VLM (~2 Hz async Florence-2 + >=12 Hz OpenCV/D405 tracker + URDF IK).

Architecture ("System 2 + System 1" closed-loop):
- Background thread (AsyncVlmTracker) runs Florence-2 (~2 Hz on MPS) with an
  exclusive inference lock so the fast control loop never blocks on VLM latency
  and MPS never experiences concurrent-call races.
- Fast control thread (>=12 Hz) tracks the latest VLM bounding box frame-to-frame
  with ``cv2.matchTemplate`` (~1.2 ms) + D405 depth and solves smooth warm-started
  URDF IK steps with workspace and joint-velocity safety clamps.
- Automatic grasp retry: if ``check_wrist_held_local`` reports an empty gripper
  after lifting, the controller opens cleanly, re-hovers, re-centers, and retries.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from so101.config import load_cameras, load_ports, project_root
from so101.hardware import action_dict_from_qpos, make_follower, read_follower_qpos
from so101.home import install_shutdown_interrupt, load_home_qpos, resolve_rest_qpos, safe_power_down
from so101.ik_pick import (
    CARRY_Z_MM,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    HOVER_Z_MM,
    LIFT_Z_MM,
    _finger_gap_x,
    _jaw_lateral_xy,
    pixel_to_xy,
    solve_to_target,
)
from so101.kinematics import ee_xyz_mm
from so101.local_pointer import (
    D405_FOCAL_PX_640,
    PointDetection,
    _bbox_area,
    _bbox_iou,
    _locate_all_with_fallback,
    _pick_best_detection,
    check_wrist_held_local,
    inspect_wrist_hover_local,
    is_wrist_gripper_finger,
)
from so101.sim.calibration import clamp_qpos, joint_limits_from_calibration, load_follower_calibration
from so101.sim.elevated_pnp import REST_Q
from so101.zmq_rgbd import apply_depth_unit_scale


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return 0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3]))


def clamp_workspace_xy_mm(x_mm: float, y_mm: float) -> tuple[float, float]:
    """Clamp real-robot EE XY (mm) inside the safe calibrated operation box."""
    x = float(np.clip(float(x_mm), 175.0, 410.0))
    y = float(np.clip(float(y_mm), -195.0, 195.0))
    r = math.hypot(x, y)
    if r > 430.0 and r > 1e-6:
        scale = 430.0 / r
        x *= scale
        y *= scale
    return float(x), float(y)


def step_towards_xyz(
    cur_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    max_xy_step_mm: float = 14.0,
    max_z_step_mm: float = 12.0,
) -> np.ndarray:
    """Rate-limit Cartesian EE target steps (mm) for smooth closed-loop motion."""
    cur = np.asarray(cur_xyz, dtype=np.float64).reshape(3)
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    dxy = tgt[:2] - cur[:2]
    dxy_norm = float(np.hypot(dxy[0], dxy[1]))
    if dxy_norm > float(max_xy_step_mm) and dxy_norm > 1e-6:
        next_xy = cur[:2] + dxy * (float(max_xy_step_mm) / dxy_norm)
    else:
        next_xy = tgt[:2]
    dz = float(np.clip(tgt[2] - cur[2], -float(max_z_step_mm), float(max_z_step_mm)))
    return np.array([next_xy[0], next_xy[1], cur[2] + dz], dtype=np.float64)


def clamp_joint_step(
    q_prev: np.ndarray,
    q_target: np.ndarray,
    *,
    max_arm_deg: float = 4.5,
    max_grip_deg: float = 10.0,
) -> np.ndarray:
    """Clamp per-tick joint delta (deg) across arm joints [:5] and gripper [5]."""
    prev = np.asarray(q_prev, dtype=np.float32).reshape(6)
    tgt = np.asarray(q_target, dtype=np.float32).reshape(6)
    out = prev.copy()
    arm_delta = np.clip(tgt[:5] - prev[:5], -float(max_arm_deg), float(max_arm_deg))
    out[:5] = prev[:5] + arm_delta
    grip_delta = float(np.clip(tgt[5] - prev[5], -float(max_grip_deg), float(max_grip_deg)))
    out[5] = prev[5] + grip_delta
    return out.astype(np.float32)


def _jaw_forward_xy(qpos: np.ndarray) -> np.ndarray:
    """Return unit 2D radial forward vector orthogonal to ``_jaw_lateral_xy(qpos)``."""
    lat = np.asarray(_jaw_lateral_xy(qpos), dtype=np.float64).reshape(2)
    nrm = float(np.linalg.norm(lat))
    if nrm < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float64)
    lat = lat / nrm
    # _jaw_lateral_xy(q) returns (-fy, fx), so (lat[1], -lat[0]) recovers +forward!
    fwd = np.array([lat[1], -lat[0]], dtype=np.float64)
    tip = np.asarray(ee_xyz_mm(qpos)[:2], dtype=np.float64)
    if float(np.dot(fwd, tip)) < 0.0:
        fwd = -fwd
    return fwd


def _bbox_median_depth_mm(
    bbox_xyxy: tuple[float, float, float, float],
    depth_mm: np.ndarray | None,
    *,
    min_mm: float = 50.0,
    max_mm: float = 800.0,
) -> float | None:
    """Return median valid depth (mm) inside the inner 50% crop of a bbox."""
    if depth_mm is None:
        return None
    depth = np.asarray(depth_mm, dtype=np.float32)
    dh, dw = depth.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(4.0, float(x2 - x1))
    bh = max(4.0, float(y2 - y1))
    ix1 = max(0, int(round(x1 + 0.25 * bw)))
    ix2 = min(dw, int(round(x2 - 0.25 * bw)))
    iy1 = max(0, int(round(y1 + 0.25 * bh)))
    iy2 = min(dh, int(round(y2 - 0.25 * bh)))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    crop = depth[iy1:iy2, ix1:ix2]
    vc = crop[(crop >= float(min_mm)) & (crop <= float(max_mm))]
    return float(np.median(vc)) if vc.size >= 16 else None


class MultiCamProjector:
    """Fast calibrated 3D projector mapping base D405 detections into overhead/URDF XY (mm)."""

    def __init__(
        self,
        *,
        base_pos: np.ndarray,
        base_rot: np.ndarray,
        base_fovy: float,
        over_pos: np.ndarray,
        over_rot: np.ndarray,
        over_fovy: float,
    ) -> None:
        self.base_pos = np.asarray(base_pos, dtype=np.float64).reshape(3)
        self.base_rot = np.asarray(base_rot, dtype=np.float64).reshape(3, 3)
        self.base_fovy = float(base_fovy)
        self.over_pos = np.asarray(over_pos, dtype=np.float64).reshape(3)
        self.over_rot = np.asarray(over_rot, dtype=np.float64).reshape(3, 3)
        self.over_fovy = float(over_fovy)

    @classmethod
    def from_calibrated_world(cls) -> MultiCamProjector | None:
        try:
            import mujoco

            from so101.agy_vlm_ik import build_calibrated_world

            world = build_calibrated_world(stand_h_m=0.0)
            try:
                mujoco.mj_forward(world.model, world.data)
                b_cid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "base"))
                o_cid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
                if b_cid < 0 or o_cid < 0:
                    return None
                return cls(
                    base_pos=world.data.cam_xpos[b_cid],
                    base_rot=world.data.cam_xmat[b_cid].reshape(3, 3),
                    base_fovy=float(world.model.cam_fovy[b_cid]),
                    over_pos=world.data.cam_xpos[o_cid],
                    over_rot=world.data.cam_xmat[o_cid].reshape(3, 3),
                    over_fovy=float(world.model.cam_fovy[o_cid]),
                )
            finally:
                world.close()
        except Exception:  # noqa: BLE001
            return None

    def base_bbox_to_urdf_xy_mm(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        base_depth_mm: np.ndarray | None,
        *,
        calib_coef: np.ndarray,
        obj_radius_mm: float = 15.0,
        width: int = 640,
        height: int = 480,
        min_z_mm: float = -20.0,
        max_z_mm: float = 130.0,
    ) -> tuple[float, float, float] | None:
        """Backproject a base D405 detection + depth into overhead-calibrated URDF XY (mm) and world Z."""
        d_mm = _bbox_median_depth_mm(bbox_xyxy, base_depth_mm, min_mm=130.0, max_mm=680.0)
        if d_mm is None:
            return None
        cx, cy = _bbox_center(bbox_xyxy)
        z_m = (float(d_mm) + float(obj_radius_mm)) / 1000.0
        f_b = 0.5 * float(height) / math.tan(0.5 * math.radians(self.base_fovy))
        p_cam = np.array(
            [
                (cx - 0.5 * float(width)) / f_b * z_m,
                -(cy - 0.5 * float(height)) / f_b * z_m,
                -z_m,
            ],
            dtype=np.float64,
        )
        p_world = self.base_pos + self.base_rot @ p_cam
        z_world_mm = float(p_world[2] * 1000.0)
        if not (float(min_z_mm) <= z_world_mm <= float(max_z_mm)):
            return None
        rel = self.over_rot.T @ (p_world - self.over_pos)
        if float(rel[2]) >= -0.05:
            return None
        f_o = 0.5 * float(height) / math.tan(0.5 * math.radians(self.over_fovy))
        u_o = 0.5 * float(width) + f_o * (float(rel[0]) / (-float(rel[2])))
        v_o = 0.5 * float(height) - f_o * (float(rel[1]) / (-float(rel[2])))
        x_mm, y_mm = clamp_workspace_xy_mm(*pixel_to_xy((u_o, v_o), calib_coef))
        return float(x_mm), float(y_mm), z_world_mm


class FastPatchTracker:
    """Lightweight (~1 ms) local-ROI template tracker anchored by periodic VLM detections."""

    def __init__(self, *, ema_alpha: float = 0.65) -> None:
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.bbox_xyxy: tuple[float, float, float, float] | None = None
        self.anchor_xyxy: tuple[float, float, float, float] | None = None
        self.last_vlm_ts: float = 0.0
        self.last_score: float = 0.0
        self._template: np.ndarray | None = None
        self._scale: float = 1.0
        self._box_wh: tuple[float, float] = (0.0, 0.0)

    def reset_from_vlm(
        self,
        frame_rgb: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        timestamp: float | None = None,
    ) -> None:
        arr = np.asarray(frame_rgb, dtype=np.uint8)
        h, w = arr.shape[:2]
        x1 = int(np.clip(round(bbox_xyxy[0]), 0, max(0, w - 4)))
        y1 = int(np.clip(round(bbox_xyxy[1]), 0, max(0, h - 4)))
        x2 = int(np.clip(round(bbox_xyxy[2]), x1 + 4, w))
        y2 = int(np.clip(round(bbox_xyxy[3]), y1 + 4, h))
        tpl = arr[y1:y2, x1:x2]
        if tpl.size == 0:
            self.bbox_xyxy = None
            self._template = None
            return
        max_dim = max(tpl.shape[0], tpl.shape[1])
        scale = 0.5 if max_dim > 96 else 1.0
        if scale < 1.0:
            nw = max(8, int(round(tpl.shape[1] * scale)))
            nh = max(8, int(round(tpl.shape[0] * scale)))
            tpl_scaled = cv2.resize(tpl, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            tpl_scaled = tpl.copy()
        self._template = tpl_scaled
        self._scale = float(scale)
        self._box_wh = (float(x2 - x1), float(y2 - y1))
        box = (float(x1), float(y1), float(x2), float(y2))
        self.bbox_xyxy = box
        self.anchor_xyxy = box
        self.last_vlm_ts = time.monotonic() if timestamp is None else float(timestamp)
        self.last_score = 1.0

    def track(
        self,
        frame_rgb: np.ndarray,
        *,
        search_margin_px: int = 90,
        min_score: float = 0.55,
        max_jump_px: float = 110.0,
        reject_left_arm: bool = False,
    ) -> tuple[tuple[float, float, float, float], float] | None:
        if self._template is None or self.bbox_xyxy is None or self.anchor_xyxy is None:
            return None
        arr = np.asarray(frame_rgb, dtype=np.uint8)
        h, w = arr.shape[:2]
        cx_cur, cy_cur = _bbox_center(self.bbox_xyxy)
        bw, bh = self._box_wh
        m = int(max(12, search_margin_px))
        rx1 = max(0, int(round(self.bbox_xyxy[0] - m)))
        ry1 = max(0, int(round(self.bbox_xyxy[1] - m)))
        rx2 = min(w, int(round(self.bbox_xyxy[2] + m)))
        ry2 = min(h, int(round(self.bbox_xyxy[3] + m)))
        roi = arr[ry1:ry2, rx1:rx2]
        tpl = self._template
        s = self._scale
        if s < 1.0:
            rw = max(tpl.shape[1] + 2, int(round(roi.shape[1] * s)))
            rh = max(tpl.shape[0] + 2, int(round(roi.shape[0] * s)))
            roi_s = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            roi_s = roi
        if roi_s.shape[0] <= tpl.shape[0] or roi_s.shape[1] <= tpl.shape[1]:
            return None
        res = cv2.matchTemplate(roi_s, tpl, cv2.TM_CCOEFF_NORMED)
        _min_v, max_val, _min_l, max_loc = cv2.minMaxLoc(res)
        if not np.isfinite(max_val) or float(max_val) < float(min_score):
            self.last_score = float(max_val) if np.isfinite(max_val) else 0.0
            return None

        nx1 = float(rx1) + float(max_loc[0]) / s
        ny1 = float(ry1) + float(max_loc[1]) / s
        nx2 = nx1 + bw
        ny2 = ny1 + bh
        ncx = 0.5 * (nx1 + nx2)
        ncy = 0.5 * (ny1 + ny2)
        acx, acy = _bbox_center(self.anchor_xyxy)
        if math.hypot(ncx - acx, ncy - acy) > float(max_jump_px):
            return None
        if reject_left_arm and (ncx < 120.0 or (nx1 < 110.0 and ncx < 175.0)):
            return None

        a = self.ema_alpha
        scx = a * ncx + (1.0 - a) * cx_cur
        scy = a * ncy + (1.0 - a) * cy_cur
        sx1 = float(np.clip(scx - 0.5 * bw, 0.0, float(w) - bw))
        sy1 = float(np.clip(scy - 0.5 * bh, 0.0, float(h) - bh))
        upd = (sx1, sy1, sx1 + bw, sy1 + bh)
        self.bbox_xyxy = upd
        self.last_score = float(max_val)
        return upd, float(max_val)

    def sync_from_vlm(
        self,
        vlm_frame_rgb: np.ndarray,
        vlm_bbox_xyxy: tuple[float, float, float, float],
        live_frame_rgb: np.ndarray | None,
        *,
        timestamp: float | None = None,
        search_margin_px: int = 135,
        min_score: float = 0.48,
        max_jump_px: float = 165.0,
        reject_left_arm: bool = False,
        fallback_to_vlm: bool = True,
    ) -> tuple[float, float, float, float] | None:
        """Reset from a lagged VLM frame/bbox and warp immediately onto ``live_frame_rgb``."""
        self.reset_from_vlm(vlm_frame_rgb, vlm_bbox_xyxy, timestamp=timestamp)
        if live_frame_rgb is None:
            return self.bbox_xyxy if fallback_to_vlm else None
        saved_alpha = self.ema_alpha
        try:
            self.ema_alpha = 1.0
            tr = self.track(
                live_frame_rgb,
                search_margin_px=search_margin_px,
                min_score=min_score,
                max_jump_px=max_jump_px,
                reject_left_arm=reject_left_arm,
            )
        finally:
            self.ema_alpha = saved_alpha
        if tr is not None:
            self.bbox_xyxy = tr[0]
            self.anchor_xyxy = tr[0]
            return tr[0]
        return self.bbox_xyxy if fallback_to_vlm else None


class AsyncVlmTracker:
    """Background daemon running Florence-2 (~2 Hz) with an exclusive MPS inference lock."""

    def __init__(
        self,
        rgbd: Any,
        pointer: Any,
        *,
        poll_sleep_s: float = 0.03,
    ) -> None:
        self._rgbd = rgbd
        self._pointer = pointer
        self._poll_sleep_s = float(poll_sleep_s)
        self._cfg_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._res_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._camera = "overhead"
        self._phrase = "cube"
        self._mode = "overhead_pick"
        self._exclude_bbox: tuple[float, float, float, float] | None = None
        self._gap_x_px = 352.0
        self._aux_specs: list[tuple[str, str, str]] = []
        self._cfg_gen = 0
        self._tick_idx = 0
        self._aux_cursor = 0
        self._primary_missed = False

        self._latest: tuple[tuple[float, float, float, float], np.ndarray, float, int] | None = None
        self._latest_by_cam: dict[str, tuple[tuple[float, float, float, float], np.ndarray, float, int]] = {}
        self._seq_id = 0
        self._calls = 0
        self._calls_by_cam: dict[str, int] = {"overhead": 0, "wrist": 0, "base": 0}
        self._total_ms = 0.0
        self._start_ts = 0.0

    def configure(
        self,
        camera: str,
        phrase: str,
        *,
        mode: str = "overhead_pick",
        exclude_bbox: tuple[float, float, float, float] | None = None,
        gap_x_px: float = 352.0,
        aux_cameras: tuple[tuple[str, str, str], ...] | list[tuple[str, str, str]] = (),
    ) -> None:
        with self._cfg_lock:
            self._camera = str(camera)
            self._phrase = str(phrase)
            self._mode = str(mode)
            self._exclude_bbox = exclude_bbox
            self._gap_x_px = float(gap_x_px)
            self._aux_specs = [(str(c), str(p), str(m)) for c, p, m in aux_cameras]
            self._cfg_gen += 1
            self._tick_idx = 0
            self._aux_cursor = 0
            self._primary_missed = False
        with self._res_lock:
            self._latest = None
            self._latest_by_cam.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._active_event.set()
        self._start_ts = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="AsyncVlmTracker", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        """Pause background inference and block until any in-flight VLM call releases MPS."""
        self._active_event.clear()
        with self._infer_lock:
            return

    def resume(self) -> None:
        self._active_event.set()

    def stop(self) -> None:
        self._active_event.clear()
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)

    def latest(self, camera: str | None = None) -> tuple[tuple[float, float, float, float], np.ndarray, float, int] | None:
        with self._res_lock:
            if camera is None:
                return self._latest
            return self._latest_by_cam.get(str(camera))

    def stats(self) -> dict[str, Any]:
        with self._res_lock:
            calls = int(self._calls)
            total_ms = float(self._total_ms)
            calls_by_cam = dict(self._calls_by_cam)
        elapsed = max(1e-6, time.monotonic() - self._start_ts) if self._start_ts > 0.0 else 0.0
        return {
            "calls": calls,
            "calls_by_cam": calls_by_cam,
            "mean_ms": round(total_ms / calls, 1) if calls > 0 else 0.0,
            "hz": round(calls / elapsed, 2) if elapsed > 0.0 and calls > 0 else 0.0,
        }

    def _select_candidate(
        self,
        rgb: np.ndarray,
        phrase: str,
        mode: str,
        exclude_bbox: tuple[float, float, float, float] | None,
        gap_x_px: float,
        depth_mm: np.ndarray | None = None,
    ) -> PointDetection | None:
        h, w = rgb.shape[:2]
        img_area = float(max(w, 1) * max(h, 1))
        dets = _locate_all_with_fallback(self._pointer, rgb, phrase)
        if not dets:
            return None

        if mode == "wrist_pick":
            pool = [
                d
                for d in dets
                if (0.002 * img_area <= _bbox_area(d.bbox_xyxy) <= 0.32 * img_area)
                and d.cy_px <= 0.96 * h
                and not is_wrist_gripper_finger(
                    d.bbox_xyxy,
                    gap_x_px=gap_x_px,
                    width=w,
                    height=h,
                    depth_mm=depth_mm,
                )
            ]
            if not pool:
                return None
            return min(pool, key=lambda d: math.hypot(d.cx_px - gap_x_px, d.cy_px - 0.78 * h))

        if mode == "overhead_place":
            return _pick_best_detection(
                dets,
                min_cx_px=120.0,
                max_area_frac=0.40,
                image_wh=(w, h),
                strict=True,
            )

        if mode in ("base_pick", "base_place"):
            min_frac = 0.0015 if mode == "base_pick" else 0.004
            max_frac = 0.25 if mode == "base_pick" else 0.55
            pool: list[PointDetection] = []
            for d in dets:
                area = _bbox_area(d.bbox_xyxy)
                if not (min_frac * img_area <= area <= max_frac * img_area):
                    continue
                if depth_mm is not None:
                    d_med = _bbox_median_depth_mm(d.bbox_xyxy, depth_mm, min_mm=50.0, max_mm=800.0)
                    if d_med is not None and not (120.0 <= d_med <= 680.0):
                        continue
                pool.append(d)
            if not pool:
                return None
            if mode == "base_pick":
                return min(pool, key=lambda d: _bbox_area(d.bbox_xyxy))
            return _pick_best_detection(
                pool,
                min_cx_px=0.0,
                max_area_frac=max_frac,
                image_wh=(w, h),
                strict=False,
            )

        # Default: overhead_pick
        candidates = list(dets)
        if exclude_bbox is not None and candidates:
            non_excl = [d for d in candidates if _bbox_iou(d.bbox_xyxy, exclude_bbox) < 0.45]
            if non_excl:
                candidates = non_excl
        valid_picks = [
            d
            for d in candidates
            if d.cx_px >= 120.0
            and not (d.bbox_xyxy[0] < 120.0 and d.cx_px < 185.0)
            and _bbox_area(d.bbox_xyxy) <= 0.08 * img_area
        ]
        if (
            phrase.strip().lower() == "cube"
            and len(valid_picks) >= 2
            and any(
                _bbox_iou(valid_picks[i].bbox_xyxy, valid_picks[j].bbox_xyxy) < 0.30
                for i in range(len(valid_picks))
                for j in range(i + 1, len(valid_picks))
            )
        ):
            pink_dets = _locate_all_with_fallback(self._pointer, rgb, "pink box")
            if pink_dets:
                non_pink = [
                    d
                    for d in valid_picks
                    if all(_bbox_iou(d.bbox_xyxy, pb.bbox_xyxy) < 0.45 for pb in pink_dets)
                ]
                if non_pink:
                    candidates = non_pink
                    valid_picks = non_pink
            if len(valid_picks) >= 2 and any(
                _bbox_iou(valid_picks[i].bbox_xyxy, valid_picks[j].bbox_xyxy) < 0.30
                for i in range(len(valid_picks))
                for j in range(i + 1, len(valid_picks))
            ):
                candidates = [min(valid_picks, key=lambda d: _bbox_area(d.bbox_xyxy))]

        best = _pick_best_detection(
            candidates,
            min_cx_px=120.0,
            max_area_frac=0.08,
            image_wh=(w, h),
            strict=True,
        )
        if best is not None:
            px1, py1, px2, py2 = best.bbox_xyxy
            p_area = max(_bbox_area(best.bbox_xyxy), 1.0)
            inner = [
                c
                for c in candidates
                if c is not best
                and c.bbox_xyxy[0] >= px1 - 4.0
                and c.bbox_xyxy[1] >= py1 - 4.0
                and c.bbox_xyxy[2] <= px2 + 4.0
                and c.bbox_xyxy[3] <= py2 + 4.0
                and (c.bbox_xyxy[2] - c.bbox_xyxy[0]) >= 16.0
                and (c.bbox_xyxy[3] - c.bbox_xyxy[1]) >= 16.0
                and 0.25 * p_area <= _bbox_area(c.bbox_xyxy) < 0.85 * p_area
            ]
            if inner:
                best = min(inner, key=lambda c: _bbox_area(c.bbox_xyxy))
        return best

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._active_event.is_set():
                time.sleep(self._poll_sleep_s)
                continue
            with self._cfg_lock:
                gen = self._cfg_gen
                primary_cam = self._camera
                if self._aux_specs and (self._primary_missed or (self._tick_idx % 3 == 2)):
                    cam, phrase, mode = self._aux_specs[self._aux_cursor % len(self._aux_specs)]
                    self._aux_cursor += 1
                    self._primary_missed = False
                else:
                    cam = self._camera
                    phrase = self._phrase
                    mode = self._mode
                self._tick_idx += 1
                exclude_bbox = self._exclude_bbox
                gap_x = self._gap_x_px

            rgb = self._rgbd.latest_rgb(cam)
            if rgb is None:
                if cam == primary_cam:
                    with self._cfg_lock:
                        if gen == self._cfg_gen:
                            self._primary_missed = True
                time.sleep(self._poll_sleep_s)
                continue
            capture_ts = time.monotonic()
            frame = rgb.copy()
            depth_mm: np.ndarray | None = None
            if cam in ("wrist", "base"):
                get_depth = getattr(self._rgbd, "latest_depth", None)
                if callable(get_depth):
                    d_raw = get_depth(cam)
                    if d_raw is not None:
                        depth_mm = apply_depth_unit_scale(d_raw)
            t0 = time.perf_counter()
            best: PointDetection | None = None
            with self._infer_lock:
                if self._stop_event.is_set() or not self._active_event.is_set():
                    continue
                best = self._select_candidate(frame, phrase, mode, exclude_bbox, gap_x, depth_mm=depth_mm)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._cfg_lock:
                cfg_unchanged = gen == self._cfg_gen
                if cfg_unchanged and cam == primary_cam:
                    self._primary_missed = best is None
            with self._res_lock:
                self._calls += 1
                self._calls_by_cam[cam] = int(self._calls_by_cam.get(cam, 0)) + 1
                self._total_ms += elapsed_ms
                if best is not None and cfg_unchanged and self._active_event.is_set():
                    self._seq_id += 1
                    pkt = (best.bbox_xyxy, frame, capture_ts, self._seq_id)
                    self._latest_by_cam[cam] = pkt
                    if cam == primary_cam:
                        self._latest = pkt
            time.sleep(self._poll_sleep_s)


def _save_closed_loop_trace_sheet(
    out_path: str | Path,
    *,
    control_hz: float,
    vlm_stats: dict[str, Any],
    grasp_attempts: int,
    lat_trace_mm: list[float],
    target_trace_xy: list[tuple[float, float]],
    stand_final: float,
    grasp_z: float,
    lift_z: float,
    place_z: float,
    carry_z: float,
    held: bool,
) -> Path:
    panel = np.full((360, 640, 3), 22, dtype=np.uint8)
    cv2.putText(
        panel,
        "HYBRID CLOSED-LOOP VLM TRACE",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
    )
    cbc = vlm_stats.get("calls_by_cam", {})
    cam_tag = f" | Cams O:{cbc.get('overhead', 0)} W:{cbc.get('wrist', 0)} B:{cbc.get('base', 0)}"
    cv2.putText(
        panel,
        f"Control: {control_hz:.1f}Hz | VLM: {vlm_stats.get('hz', 0.0):.2f}Hz ({vlm_stats.get('mean_ms', 0.0):.0f}ms, n={vlm_stats.get('calls', 0)}){cam_tag}",
        (16, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (220, 255, 220),
        1,
    )
    cv2.putText(
        panel,
        f"Attempts: {grasp_attempts} | stand={stand_final:.1f}mm grasp_z={grasp_z:.1f}mm lift_z={lift_z:.1f}mm place_z={place_z:.1f}mm carry_z={carry_z:.1f}mm held={held}",
        (16, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (220, 220, 220),
        1,
    )

    # Plot wrist lateral servo error convergence (mm) in lower box
    gx0, gy0, gw, gh = 40, 120, 560, 200
    cv2.rectangle(panel, (gx0, gy0), (gx0 + gw, gy0 + gh), (70, 70, 70), 1)
    ymid = gy0 + gh // 2
    cv2.line(panel, (gx0, ymid), (gx0 + gw, ymid), (90, 90, 90), 1)
    for dy_mm in (-40.0, -20.0, 20.0, 40.0):
        yy = int(round(ymid - dy_mm * 2.0))
        cv2.line(panel, (gx0, yy), (gx0 + gw, yy), (45, 45, 45), 1)
    cv2.putText(panel, "Wrist lateral error (mm vs tick)", (gx0 + 6, gy0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1)
    if len(lat_trace_mm) >= 2:
        pts: list[tuple[int, int]] = []
        n = len(lat_trace_mm)
        for i, val in enumerate(lat_trace_mm):
            px = gx0 + int(round(i / max(n - 1, 1) * (gw - 1)))
            py = int(np.clip(round(ymid - float(val) * 2.0), gy0 + 4, gy0 + gh - 4))
            pts.append((px, py))
        for i in range(1, len(pts)):
            cv2.line(panel, pts[i - 1], pts[i], (0, 255, 160), 2)
        cv2.putText(
            panel,
            f"start={lat_trace_mm[0]:+.1f}mm -> end={lat_trace_mm[-1]:+.1f}mm ({len(target_trace_xy)} XY updates)",
            (gx0 + 6, gy0 + gh - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (0, 255, 160),
            1,
        )
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), panel)
    return dst


def execute_closed_loop_vlm_pnp(
    *,
    gx_mm: float,
    gy_mm: float,
    bx_mm: float,
    by_mm: float,
    base_grasp_z_mm: float,
    place_z_mm: float,
    carry_z_mm: float | None = None,
    yaw_deg: float = 0.0,
    stand_mm_init: float = 0.0,
    auto_stand: bool = True,
    vlm_backend: str = "florence",
    pick_phrase: str = "cube",
    place_phrase: str = "bowl",
    florence_pointer: Any = None,
    base_est: Any = None,
    container_est: Any = None,
    fps: float = 12.0,
    overhead_overlay_bgr: np.ndarray | None = None,
    base_rgb_init: np.ndarray | None = None,
    base_v_table: float | None = None,
    debug_out_path: str | Path | None = "outputs/agy_vlm/latest_grasp_debug.jpg",
    multicam_out_path: str | Path | None = "outputs/agy_vlm/latest_multicam_vlm.jpg",
    trace_out_path: str | Path | None = "outputs/agy_vlm/latest_closed_loop_trace.jpg",
    episode_writer: Any = None,
    gripper_close_cmd: float = GRIPPER_CLOSE,
    hover_min_z_mm: float | None = None,
    lift_min_z_mm: float | None = None,
    max_grasp_retries: int = 2,
    calib: dict[str, np.ndarray] | None = None,
    is_table_place: bool = False,
    init_pick_bbox: tuple[float, float, float, float] | None = None,
    init_place_bbox: tuple[float, float, float, float] | None = None,
    on_before_move: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute URDF pick-and-place with continuous >=12 Hz visual tracking + ~2 Hz async Florence-2."""
    del on_before_move
    from so101.agy_vlm_ik import (
        _compensate_overhead_parallax_uv,
        _save_grasp_debug_sheet,
        _save_multicam_vlm_sheet,
        _solve_reachable_carry_z,
        load_urdf_fk_calibration,
    )
    from so101.zmq_rgbd import LatestZMQRGBD

    if vlm_backend != "florence" or florence_pointer is None:
        from so101.local_pointer import DEFAULT_FLORENCE_MODEL_ID, LocalFlorencePointer

        florence_pointer = florence_pointer or LocalFlorencePointer(model_id=DEFAULT_FLORENCE_MODEL_ID)

    calib_map = calib or load_urdf_fk_calibration()
    install_shutdown_interrupt()
    ports = load_ports()
    cams = load_cameras()
    over_cfg = next((c for c in cams if c.name == "overhead"), cams[0])
    rgbd = LatestZMQRGBD(over_cfg.zmq_host, over_cfg.zmq_port)
    follower = make_follower(ports, camera=None, with_cameras=False)

    loaded = load_home_qpos(project_root())
    home = (
        np.asarray(loaded, dtype=np.float32).reshape(6).copy()
        if loaded is not None
        else np.array([-2.725, -104.220, 13.978, 106.681, -4.703, GRIPPER_OPEN], dtype=np.float32)
    )
    home[5] = float(GRIPPER_OPEN)
    cal_limits = joint_limits_from_calibration(load_follower_calibration())
    roll = float(np.clip(-4.7 + float(yaw_deg), -40.0, 40.0))

    def _clamp(q: np.ndarray) -> np.ndarray:
        return clamp_qpos(q, cal_limits).astype(np.float32) if cal_limits is not None else q.astype(np.float32)

    gx, gy = clamp_workspace_xy_mm(float(gx_mm), float(gy_mm))
    bx, by = clamp_workspace_xy_mm(float(bx_mm), float(by_mm))
    close_cmd = float(gripper_close_cmd)
    hover_floor = 0.0 if hover_min_z_mm is None else float(hover_min_z_mm)
    lift_floor = 0.0 if lift_min_z_mm is None else float(lift_min_z_mm)
    stand_cur = max(0.0, float(stand_mm_init))
    hover_z_init = max(float(HOVER_Z_MM), float(base_grasp_z_mm) + stand_cur + 80.0, hover_floor)

    control_fps = max(float(fps), 12.0)
    dt = 1.0 / control_fps

    rec_imgs: dict[str, np.ndarray] = {}
    rec_depths: dict[str, np.ndarray] = {}
    rec_t0: float | None = None

    def _fit_rgb(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] == 480 and arr.shape[1] == 640:
            return np.asarray(arr, dtype=np.uint8)
        return cv2.resize(np.asarray(arr, dtype=np.uint8), (640, 480))

    def _fit_depth(arr: np.ndarray) -> np.ndarray:
        scaled = apply_depth_unit_scale(arr)
        if scaled.shape[0] == 480 and scaled.shape[1] == 640:
            return np.asarray(scaled, dtype=np.uint16)
        return cv2.resize(np.asarray(scaled, dtype=np.uint16), (640, 480), interpolation=cv2.INTER_NEAREST)

    def _record_step(cmd: np.ndarray) -> None:
        nonlocal rec_t0
        if episode_writer is None:
            return
        now = time.monotonic()
        if rec_t0 is None:
            rec_t0 = now
        q_state = read_follower_qpos(follower).astype(np.float32)
        for cname in ("wrist", "overhead", "base"):
            fr = rgbd.latest_rgb(cname)
            if fr is not None:
                rec_imgs[cname] = _fit_rgb(fr)
            elif cname not in rec_imgs:
                rec_imgs[cname] = np.zeros((480, 640, 3), dtype=np.uint8)
        for dname in ("wrist", "base"):
            dp = rgbd.latest_depth(dname)
            if dp is not None:
                rec_depths[dname] = _fit_depth(dp)
            elif dname not in rec_depths:
                rec_depths[dname] = np.zeros((480, 640), dtype=np.uint16)
        episode_writer.add_frame(
            state=q_state,
            action=np.asarray(cmd, dtype=np.float32),
            timestamp=now - rec_t0,
            images=rec_imgs,
            depths=rec_depths,
        )

    async_vlm = AsyncVlmTracker(rgbd, florence_pointer)
    multicam_proj = MultiCamProjector.from_calibrated_world()
    over_tracker = FastPatchTracker(ema_alpha=0.65)
    wrist_tracker = FastPatchTracker(ema_alpha=0.65)
    place_tracker = FastPatchTracker(ema_alpha=0.65)
    last_seq_over = -1
    last_seq_wrist = -1
    last_seq_base = -1

    wrist_hover_rgb: np.ndarray | None = None
    wrist_obs: Any = None
    wrist_lift_rgb: np.ndarray | None = None
    wrist_held: dict[str, Any] | None = None
    captures: list[tuple[str, np.ndarray | None, np.ndarray | None]] = []
    lat_trace_mm: list[float] = []
    target_trace_xy: list[tuple[float, float]] = [(gx, gy)]

    tick_count = 0
    loop_elapsed_s = 0.0
    grasp_attempts = 0
    stand_mm_final = stand_cur
    grasp_z = float(base_grasp_z_mm) + stand_cur
    resolved_lift_z = max(float(LIFT_Z_MM), grasp_z + 90.0, lift_floor)
    resolved_carry_z = max(float(CARRY_Z_MM), resolved_lift_z, float(place_z_mm) + 20.0)
    hover_z_final = hover_z_init
    ee_history: list[tuple[float, np.ndarray]] = []

    def _ee_moved_since(ts: float) -> float:
        if not ee_history:
            return 0.0
        _, ref_xyz = min(ee_history, key=lambda item: abs(item[0] - float(ts)))
        return float(math.hypot(float(ee_cmd[0]) - float(ref_xyz[0]), float(ee_cmd[1]) - float(ref_xyz[1])))

    def _send_tick(q_prev: np.ndarray, q_sol: np.ndarray) -> np.ndarray:
        nonlocal tick_count, loop_elapsed_s
        t0 = time.perf_counter()
        q_step = _clamp(clamp_joint_step(q_prev, q_sol, max_arm_deg=4.5, max_grip_deg=10.0))
        _record_step(q_step)
        follower.send_action(action_dict_from_qpos(q_step))
        ee_now = np.asarray(ee_xyz_mm(q_step), dtype=np.float64).reshape(3)
        ee_history.append((time.monotonic(), ee_now))
        if len(ee_history) > 40:
            del ee_history[:-40]
        elapsed = time.perf_counter() - t0
        rem = dt - elapsed
        if rem > 0.0:
            time.sleep(rem)
        tick_count += 1
        loop_elapsed_s += max(dt, elapsed)
        return q_step

    def _move_interp_cl(q_start: np.ndarray, q_end: np.ndarray, steps: int) -> np.ndarray:
        q_cur_local = q_start.copy()
        for i in range(1, steps + 1):
            a = i / float(max(steps, 1))
            q_des = ((1.0 - a) * q_start + a * q_end).astype(np.float32)
            q_cur_local = _send_tick(q_cur_local, q_des)
        return q_cur_local

    try:
        follower.connect(calibrate=False)
        if episode_writer is not None:
            seed_deadline = time.monotonic() + 1.5
            while time.monotonic() < seed_deadline:
                for cname in ("wrist", "overhead", "base"):
                    if cname not in rec_imgs:
                        fr = rgbd.latest_rgb(cname)
                        if fr is not None:
                            rec_imgs[cname] = _fit_rgb(fr)
                for dname in ("wrist", "base"):
                    if dname not in rec_depths:
                        dp = rgbd.latest_depth(dname)
                        if dp is not None:
                            rec_depths[dname] = _fit_depth(dp)
                if len(rec_imgs) == 3 and len(rec_depths) == 2:
                    break
                time.sleep(0.04)

        q_start = read_follower_qpos(follower).astype(np.float32)
        for i in range(1, 26):
            a = i / 25.0
            cmd = ((1.0 - a) * q_start + a * home).astype(np.float32)
            follower.send_action(action_dict_from_qpos(cmd))
            time.sleep(1.0 / 10.0)

        q_cmd = home.copy()
        ee_cmd = np.asarray(ee_xyz_mm(q_cmd), dtype=np.float64).reshape(3)
        async_vlm.start()

        # Seed overhead tracker if initial frame + pick bbox exist
        over_init = rgbd.latest_rgb("overhead")
        if over_init is not None and init_pick_bbox is not None:
            over_tracker.reset_from_vlm(over_init, init_pick_bbox, time.monotonic())

        for attempt in range(int(max_grasp_retries) + 1):
            grasp_attempts = attempt + 1
            captures.clear()

            # ---- STATE 1: APPROACH_HOVER (~12 Hz overhead CV tracker + fast overhead async VLM) ----
            async_vlm.configure(
                "overhead",
                pick_phrase,
                mode="overhead_pick",
                exclude_bbox=init_place_bbox,
                aux_cameras=(),
            )
            async_vlm.resume()
            last_over_seen_ts = time.monotonic()
            approach_deadline = time.monotonic() + 4.5
            while time.monotonic() < approach_deadline:
                o_rgb = rgbd.latest_rgb("overhead")
                vlm_pkt = async_vlm.latest("overhead")
                dist_to_target = math.hypot(ee_cmd[0] - gx, ee_cmd[1] - gy)
                bbox_over: tuple[float, float, float, float] | None = None
                from_vlm = False
                if vlm_pkt is not None and vlm_pkt[3] != last_seq_over:
                    vbox, vframe, vts, last_seq_over = vlm_pkt
                    bbox_over = over_tracker.sync_from_vlm(
                        vframe,
                        vbox,
                        o_rgb,
                        timestamp=vts,
                        search_margin_px=135,
                        min_score=0.48,
                        max_jump_px=165.0,
                        reject_left_arm=True,
                        fallback_to_vlm=True,
                    )
                    from_vlm = True
                elif o_rgb is not None and dist_to_target > 55.0:
                    tr = over_tracker.track(o_rgb, search_margin_px=95, min_score=0.55, max_jump_px=115.0, reject_left_arm=True)
                    if tr is not None:
                        bbox_over = tr[0]

                shifted_this_tick = False
                if bbox_over is not None and o_rgb is not None:
                    last_over_seen_ts = time.monotonic()
                    uv_raw = _bbox_center(bbox_over)
                    uv_comp = _compensate_overhead_parallax_uv(uv_raw, stand_cur, width=o_rgb.shape[1], height=o_rgb.shape[0])
                    cand_gx, cand_gy = clamp_workspace_xy_mm(*pixel_to_xy(uv_comp, calib_map["cube_coef"]))
                    dist_cand = math.hypot(cand_gx - gx, cand_gy - gy)
                    accept_update = False
                    if attempt == 0:
                        max_jump_mm = 180.0 if from_vlm else 100.0
                        accept_update = dist_cand <= max_jump_mm
                        alpha = 0.70 if from_vlm else 0.35
                    elif from_vlm and 28.0 <= dist_cand <= 220.0:
                        accept_update = True
                        alpha = 0.85
                    if accept_update:
                        new_gx = alpha * cand_gx + (1.0 - alpha) * gx
                        new_gy = alpha * cand_gy + (1.0 - alpha) * gy
                        shift_mm = math.hypot(new_gx - gx, new_gy - gy)
                        gx, gy = new_gx, new_gy
                        target_trace_xy.append((round(gx, 1), round(gy, 1)))
                        if shift_mm >= 10.0:
                            shifted_this_tick = True
                            print(
                                f"[closed_loop_vlm] approach target updated -> xy=({gx:.1f},{gy:.1f})mm (shift={shift_mm:.1f}mm, vlm={from_vlm})",
                                flush=True,
                            )
                elif (time.monotonic() - last_over_seen_ts) >= 0.90 and multicam_proj is not None:
                    base_pkt = async_vlm.latest("base")
                    if base_pkt is not None and base_pkt[3] != last_seq_base:
                        b_box, _bframe, _bts, last_seq_base = base_pkt
                        b_d_raw = rgbd.latest_depth("base")
                        b_d = None if b_d_raw is None else apply_depth_unit_scale(b_d_raw)
                        proj = multicam_proj.base_bbox_to_urdf_xy_mm(
                            b_box,
                            b_d,
                            calib_coef=calib_map["cube_coef"],
                            obj_radius_mm=15.0,
                        )
                        if proj is not None:
                            cand_gx, cand_gy, _ = proj
                            if math.hypot(cand_gx - gx, cand_gy - gy) <= 220.0:
                                new_gx = 0.70 * cand_gx + 0.30 * gx
                                new_gy = 0.70 * cand_gy + 0.30 * gy
                                shift_mm = math.hypot(new_gx - gx, new_gy - gy)
                                gx, gy = new_gx, new_gy
                                target_trace_xy.append((round(gx, 1), round(gy, 1)))
                                if shift_mm >= 10.0:
                                    shifted_this_tick = True
                                    print(
                                        f"[closed_loop_vlm] approach target updated (base_3d) -> xy=({gx:.1f},{gy:.1f})mm (shift={shift_mm:.1f}mm)",
                                        flush=True,
                                    )

                ee_cmd = step_towards_xyz(ee_cmd, np.array([gx, gy, hover_z_init]), max_xy_step_mm=15.0, max_z_step_mm=12.0)
                q_sol, err = solve_to_target((float(ee_cmd[0]), float(ee_cmd[1]), float(ee_cmd[2])), q_cmd, gripper=GRIPPER_OPEN, roll=roll)
                if float(err) <= 20.0:
                    q_cmd = _send_tick(q_cmd, q_sol)
                else:
                    q_cmd = _send_tick(q_cmd, q_cmd)

                if not shifted_this_tick and math.hypot(ee_cmd[0] - gx, ee_cmd[1] - gy) <= 14.0 and abs(ee_cmd[2] - hover_z_init) <= 14.0:
                    break

            time.sleep(0.18)

            # ---- STATE 2: WRIST_SERVO (~12 Hz wrist tracker + D405 depth + live 3-cam async handoff) ----
            w_init = rgbd.latest_rgb("wrist")
            gap_x = 352.0
            if w_init is not None:
                gap_x = float(_finger_gap_x(cv2.cvtColor(w_init, cv2.COLOR_RGB2BGR)))
            async_vlm.configure(
                "wrist",
                pick_phrase,
                mode="wrist_pick",
                gap_x_px=gap_x,
                exclude_bbox=init_place_bbox,
                aux_cameras=(("overhead", pick_phrase, "overhead_pick"),),
            )
            async_vlm.resume()
            wrist_tracker.bbox_xyxy = None
            wrist_tracker._template = None
            converged_ticks = 0
            rad_accum_mm = 0.0
            stand_samples: list[float] = []
            last_wrist_seen_ts = time.monotonic()
            last_over_handoff_ts = time.monotonic()
            servo_deadline = time.monotonic() + 5.5
            servo_max_deadline = time.monotonic() + 9.0
            while time.monotonic() < servo_deadline:
                w_rgb = rgbd.latest_rgb("wrist")
                w_d_raw = rgbd.latest_depth("wrist")
                w_d = None if w_d_raw is None else apply_depth_unit_scale(w_d_raw)
                if w_rgb is not None:
                    gap_x = float(_finger_gap_x(cv2.cvtColor(w_rgb, cv2.COLOR_RGB2BGR)))

                w_box: tuple[float, float, float, float] | None = None
                vlm_pkt = async_vlm.latest("wrist")
                if vlm_pkt is not None and vlm_pkt[3] != last_seq_wrist:
                    vbox, vframe, vts, last_seq_wrist = vlm_pkt
                    ee_moved = _ee_moved_since(vts)
                    w_box = wrist_tracker.sync_from_vlm(
                        vframe,
                        vbox,
                        w_rgb,
                        timestamp=vts,
                        search_margin_px=145,
                        min_score=0.45,
                        max_jump_px=175.0,
                        fallback_to_vlm=(ee_moved < 6.0),
                    )
                elif w_rgb is not None and wrist_tracker._template is not None:
                    tr = wrist_tracker.track(w_rgb, search_margin_px=85, min_score=0.52, max_jump_px=120.0)
                    if tr is not None:
                        w_box = tr[0]

                if (
                    w_box is not None
                    and w_rgb is not None
                    and is_wrist_gripper_finger(
                        w_box,
                        gap_x_px=gap_x,
                        width=w_rgb.shape[1],
                        height=w_rgb.shape[0],
                        depth_mm=w_d,
                    )
                ):
                    w_box = None
                    wrist_tracker._template = None

                if w_box is not None:
                    last_wrist_seen_ts = time.monotonic()
                    bx1, by1, bx2, by2 = w_box
                    bcx, bcy = _bbox_center(w_box)
                    cube_d: float | None = None
                    table_d: float | None = None
                    if w_d is not None:
                        dh, dw = w_d.shape[:2]
                        ix1 = max(0, int(round(bx1 + 0.2 * max(4.0, bx2 - bx1))))
                        ix2 = min(dw, int(round(bx2 - 0.2 * max(4.0, bx2 - bx1))))
                        iy1 = max(0, int(round(by1 + 0.2 * max(4.0, by2 - by1))))
                        iy2 = min(dh, int(round(by2 - 0.2 * max(4.0, by2 - by1))))
                        if ix2 > ix1 and iy2 > iy1:
                            crop = w_d[iy1:iy2, ix1:ix2]
                            vc = crop[(crop >= 50.0) & (crop <= 450.0)]
                            if vc.size >= 16:
                                cube_d = float(np.median(vc))
                        rx1 = max(0, int(round(bx1 - 110.0)))
                        rx2 = min(dw, int(round(bx2 + 110.0)))
                        ry1 = max(0, int(round(by1 - 20.0)))
                        ry2 = min(int(round(0.85 * dh)), int(round(by2 + 20.0)))
                        if rx2 > rx1 and ry2 > ry1:
                            rm = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
                            mx1 = max(0, int(round(bx1 - 35.0)) - rx1)
                            mx2 = min(rx2 - rx1, int(round(bx2 + 35.0)) - rx1)
                            my1 = max(0, int(round(by1 - 35.0)) - ry1)
                            my2 = min(ry2 - ry1, int(round(by2 + 35.0)) - ry1)
                            if mx2 > mx1 and my2 > my1:
                                rm[my1:my2, mx1:mx2] = False
                            rv = w_d[ry1:ry2, rx1:rx2][rm]
                            vr = rv[(rv >= 70.0) & (rv <= 500.0)]
                            if vr.size >= 25:
                                table_d = float(np.percentile(vr, 75))
                        if cube_d is not None and table_d is not None and table_d > cube_d:
                            sr = max(0.0, (table_d - cube_d) - 30.0)
                            stand_samples.append(0.0 if sr < 8.0 else float(np.clip(sr, 0.0, 65.0)))

                    mm_per_px = (
                        float(cube_d) / D405_FOCAL_PX_640
                        if (cube_d is not None and 80.0 <= cube_d <= 350.0)
                        else 30.0 / max(20.0, float(bx2 - bx1))
                    )
                    lat_err_mm = (bcx - gap_x) * mm_per_px
                    lat_trace_mm.append(round(lat_err_mm, 2))
                    rad_ok = (abs(400.0 - bcy) <= 14.0) or (abs(rad_accum_mm) >= 92.0)
                    if abs(lat_err_mm) <= 4.5 and rad_ok:
                        converged_ticks += 1
                    else:
                        converged_ticks = 0
                    if abs(lat_err_mm) > 4.5:
                        step_l = float(np.clip(-0.30 * lat_err_mm, -6.5, 6.5))
                        lat_xy = _jaw_lateral_xy(q_cmd)
                        gx, gy = clamp_workspace_xy_mm(gx + step_l * float(lat_xy[0]), gy + step_l * float(lat_xy[1]))

                    if abs(400.0 - bcy) > 12.0 and abs(rad_accum_mm) < 95.0:
                        rad_err = (400.0 - bcy) * mm_per_px
                        step_r = float(np.clip(0.30 * rad_err, -6.5, 6.5))
                        rad_accum_mm += step_r
                        fwd_xy = _jaw_forward_xy(q_cmd)
                        gx, gy = clamp_workspace_xy_mm(gx + step_r * float(fwd_xy[0]), gy + step_r * float(fwd_xy[1]))

                    if auto_stand and stand_samples:
                        w_med = float(np.median(stand_samples[-5:]))
                        if base_est is not None and getattr(base_est, "detected", False) and abs(w_med - float(base_est.stand_mm)) <= 15.0:
                            raw_s = 0.5 * (float(base_est.stand_mm) + w_med)
                            stand_mm_final = 0.0 if raw_s < 8.0 else float(raw_s)
                        else:
                            stand_mm_final = float(base_est.stand_mm) if (base_est is not None and getattr(base_est, "detected", False)) else w_med
                        hover_z_final = max(float(HOVER_Z_MM), float(base_grasp_z_mm) + stand_mm_final + 80.0, hover_floor)

                wrist_lost = (time.monotonic() - last_wrist_seen_ts) >= 0.70
                over_pkt = async_vlm.latest("overhead")
                if wrist_lost and over_pkt is not None and over_pkt[3] != last_seq_over:
                    obox_vlm, oframe, ots, last_seq_over = over_pkt
                    o_live = rgbd.latest_rgb("overhead")
                    obox = (
                        over_tracker.sync_from_vlm(
                            oframe,
                            obox_vlm,
                            o_live,
                            timestamp=ots,
                            search_margin_px=135,
                            min_score=0.48,
                            max_jump_px=165.0,
                            reject_left_arm=True,
                            fallback_to_vlm=True,
                        )
                        or obox_vlm
                    )
                    uv_raw = _bbox_center(obox)
                    last_over_handoff_ts = time.monotonic()
                    if uv_raw[0] >= 180.0:
                        o_ref = o_live if o_live is not None else oframe
                        uv_comp = _compensate_overhead_parallax_uv(uv_raw, stand_cur, width=o_ref.shape[1], height=o_ref.shape[0])
                        cand_gx, cand_gy = clamp_workspace_xy_mm(*pixel_to_xy(uv_comp, calib_map["cube_coef"]))
                        dist_cand = math.hypot(cand_gx - gx, cand_gy - gy)
                        if cand_gx >= 205.0 and 18.0 <= dist_cand <= 185.0:
                            gx = 0.80 * cand_gx + 0.20 * gx
                            gy = 0.80 * cand_gy + 0.20 * gy
                            converged_ticks = 0
                            rad_accum_mm = 0.0
                            wrist_tracker._template = None
                            servo_deadline = min(servo_max_deadline, time.monotonic() + 3.0)
                            target_trace_xy.append((round(gx, 1), round(gy, 1)))
                            print(
                                f"[closed_loop_vlm] multicam handoff(overhead->wrist) -> xy=({gx:.1f},{gy:.1f})mm (dist={dist_cand:.1f}mm, wrist_lost={wrist_lost})",
                                flush=True,
                            )

                ee_cmd = step_towards_xyz(ee_cmd, np.array([gx, gy, hover_z_final]), max_xy_step_mm=12.0, max_z_step_mm=8.0)
                q_sol, err = solve_to_target((float(ee_cmd[0]), float(ee_cmd[1]), float(ee_cmd[2])), q_cmd, gripper=GRIPPER_OPEN, roll=roll)
                if float(err) <= 18.0:
                    q_cmd = _send_tick(q_cmd, q_sol)
                else:
                    q_cmd = _send_tick(q_cmd, q_cmd)

                if converged_ticks >= 3 and len(lat_trace_mm) >= 3:
                    break

            # Capture hover snapshot for debug sheet + inspect_wrist_hover_local summary
            async_vlm.pause()
            time.sleep(0.20)
            w_rgb_snap = rgbd.latest_rgb("wrist")
            w_dep_snap_raw = rgbd.latest_depth("wrist")
            w_dep_snap = None if w_dep_snap_raw is None else apply_depth_unit_scale(w_dep_snap_raw)
            if w_rgb_snap is not None:
                wrist_hover_rgb = w_rgb_snap.copy()
                gap_snap = _finger_gap_x(cv2.cvtColor(wrist_hover_rgb, cv2.COLOR_RGB2BGR))
                wrist_obs = inspect_wrist_hover_local(
                    wrist_hover_rgb,
                    w_dep_snap,
                    pick_phrase=pick_phrase,
                    pointer=florence_pointer,
                    gap_x_px=gap_snap,
                )
                print(f"[closed_loop_vlm] wrist_hover(attempt={grasp_attempts}): {wrist_obs.reason}", flush=True)

            if auto_stand:
                if base_est is not None and getattr(base_est, "detected", False):
                    if (
                        wrist_obs is not None
                        and wrist_obs.stand_mm is not None
                        and abs(float(wrist_obs.stand_mm) - float(base_est.stand_mm)) <= 15.0
                    ):
                        raw_stand = 0.5 * (float(base_est.stand_mm) + float(wrist_obs.stand_mm))
                        stand_mm_final = 0.0 if raw_stand < 8.0 else float(raw_stand)
                    else:
                        stand_mm_final = float(base_est.stand_mm)
                elif wrist_obs is not None and wrist_obs.stand_mm is not None:
                    stand_mm_final = float(wrist_obs.stand_mm)
                else:
                    stand_mm_final = stand_cur
            else:
                stand_mm_final = stand_cur

            box_margin_mm = 2.0 if stand_mm_final >= 10.0 else 0.0
            grasp_z = float(base_grasp_z_mm) + stand_mm_final + box_margin_mm
            hover_z_final = max(float(HOVER_Z_MM), grasp_z + 80.0, hover_floor)
            base_lift_z = max(float(LIFT_Z_MM), grasp_z + 90.0, lift_floor)
            min_carry_z = max(float(CARRY_Z_MM), float(place_z_mm) + 20.0)
            desired_carry_z = (
                max(min_carry_z, base_lift_z, float(place_z_mm) + 50.0)
                if carry_z_mm is None
                else max(float(carry_z_mm), base_lift_z, float(place_z_mm) + 25.0)
            )

            if (wrist_obs is None or not wrist_obs.detected) and attempt < int(max_grasp_retries):
                print(
                    f"[closed_loop_vlm] wrist_hover lost target on attempt {grasp_attempts} -> retracting home for unobstructed 3-cam re-acquire...",
                    flush=True,
                )
                q_cmd = _move_interp_cl(q_cmd, home, 16)
                ee_cmd = np.asarray(ee_xyz_mm(q_cmd), dtype=np.float64).reshape(3)
                time.sleep(0.22)
                reacq_src: str | None = None
                o_re = rgbd.latest_rgb("overhead")
                b_re = rgbd.latest_rgb("base")
                b_dre_raw = rgbd.latest_depth("base")
                b_dre = None if b_dre_raw is None else apply_depth_unit_scale(b_dre_raw)
                if o_re is not None:
                    det_re = async_vlm._select_candidate(o_re, pick_phrase, "overhead_pick", init_place_bbox, gap_x)
                    if det_re is not None:
                        uv_comp = _compensate_overhead_parallax_uv(
                            _bbox_center(det_re.bbox_xyxy),
                            stand_cur,
                            width=o_re.shape[1],
                            height=o_re.shape[0],
                        )
                        cand_gx, cand_gy = clamp_workspace_xy_mm(*pixel_to_xy(uv_comp, calib_map["cube_coef"]))
                        if cand_gx >= 205.0:
                            gx, gy = cand_gx, cand_gy
                            over_tracker.reset_from_vlm(o_re, det_re.bbox_xyxy, time.monotonic())
                            reacq_src = "overhead"
                if reacq_src is None and b_re is not None and b_dre is not None and multicam_proj is not None:
                    det_b = async_vlm._select_candidate(b_re, pick_phrase, "base_pick", init_place_bbox, gap_x, depth_mm=b_dre)
                    if det_b is not None:
                        proj = multicam_proj.base_bbox_to_urdf_xy_mm(
                            det_b.bbox_xyxy,
                            b_dre,
                            calib_coef=calib_map["cube_coef"],
                            obj_radius_mm=15.0,
                        )
                        if proj is not None and proj[0] >= 205.0:
                            gx, gy = proj[0], proj[1]
                            reacq_src = "base_3d"
                if reacq_src is not None:
                    target_trace_xy.append((round(gx, 1), round(gy, 1)))
                    print(f"[closed_loop_vlm] 3-cam re-acquire({reacq_src}) -> xy=({gx:.1f},{gy:.1f})mm", flush=True)
                continue

            for micro_pass in range(2):
                if wrist_obs is None or not wrist_obs.detected:
                    break
                if (
                    wrist_obs.table_depth_mm is not None
                    and wrist_obs.cube_depth_mm is not None
                    and float(wrist_obs.table_depth_mm) + 15.0 < float(wrist_obs.cube_depth_mm)
                ):
                    break
                lat_mm = float(wrist_obs.lat_err_mm) if wrist_obs.lat_err_mm is not None else 0.0
                rad_mm = 0.0
                if wrist_obs.cy_px is not None:
                    if wrist_obs.cube_depth_mm is not None and 80.0 <= float(wrist_obs.cube_depth_mm) <= 350.0:
                        mm_px = float(wrist_obs.cube_depth_mm) / D405_FOCAL_PX_640
                    elif wrist_obs.bbox_xyxy is not None:
                        mm_px = 30.0 / max(20.0, float(wrist_obs.bbox_xyxy[2] - wrist_obs.bbox_xyxy[0]))
                    else:
                        mm_px = 0.5
                    rad_mm = (400.0 - float(wrist_obs.cy_px)) * mm_px
                need_lat = 3.5 <= abs(lat_mm) <= 120.0
                need_rad = 4.0 <= abs(rad_mm) <= 120.0
                if not (need_lat or need_rad):
                    break
                step_l = float(np.clip(-lat_mm, -95.0, 95.0)) if need_lat else 0.0
                step_r = float(np.clip(rad_mm, -95.0, 95.0)) if need_rad else 0.0
                lat_xy = _jaw_lateral_xy(q_cmd)
                fwd_xy = _jaw_forward_xy(q_cmd)
                cand_gx, cand_gy = clamp_workspace_xy_mm(
                    gx + step_l * float(lat_xy[0]) + step_r * float(fwd_xy[0]),
                    gy + step_l * float(lat_xy[1]) + step_r * float(fwd_xy[1]),
                )
                q_adj, e_adj = solve_to_target((cand_gx, cand_gy, hover_z_final), q_cmd, gripper=GRIPPER_OPEN, roll=roll)
                if float(e_adj) > 12.0:
                    break
                interp_steps = 14 if math.hypot(step_l, step_r) > 20.0 else 10
                q_cmd = _move_interp_cl(q_cmd, q_adj, interp_steps)
                ee_cmd = np.asarray(ee_xyz_mm(q_cmd), dtype=np.float64).reshape(3)
                gx, gy = cand_gx, cand_gy
                print(
                    f"[closed_loop_vlm] stationary wrist micro-center(pass={micro_pass + 1}) lat={step_l:+.1f}mm rad={step_r:+.1f}mm -> xy=({gx:.1f},{gy:.1f})mm",
                    flush=True,
                )
                if math.hypot(step_l, step_r) <= 15.0 or micro_pass >= 1:
                    break
                time.sleep(0.18)
                w_rgb_snap = rgbd.latest_rgb("wrist")
                w_dep_snap_raw = rgbd.latest_depth("wrist")
                w_dep_snap = None if w_dep_snap_raw is None else apply_depth_unit_scale(w_dep_snap_raw)
                if w_rgb_snap is None:
                    break
                wrist_hover_rgb = w_rgb_snap.copy()
                gap_snap = _finger_gap_x(cv2.cvtColor(wrist_hover_rgb, cv2.COLOR_RGB2BGR))
                gap_x = float(gap_snap)
                wrist_obs = inspect_wrist_hover_local(
                    wrist_hover_rgb,
                    w_dep_snap,
                    pick_phrase=pick_phrase,
                    pointer=florence_pointer,
                    gap_x_px=gap_snap,
                )
                print(f"[closed_loop_vlm] wrist_hover(micro_pass=2): {wrist_obs.reason}", flush=True)

            # ---- STATE 3: DESCEND_GRASP (12 Hz with active upper-half 2D wrist tracking) ----
            async_vlm.configure("wrist", pick_phrase, mode="wrist_pick", gap_x_px=gap_x)
            async_vlm.resume()
            z_upper_cutoff = grasp_z + 0.40 * max(10.0, ee_cmd[2] - grasp_z)
            while ee_cmd[2] > grasp_z + 1.5:
                if ee_cmd[2] > z_upper_cutoff:
                    w_rgb = rgbd.latest_rgb("wrist")
                    vlm_pkt = async_vlm.latest("wrist")
                    w_box = None
                    if vlm_pkt is not None and vlm_pkt[3] != last_seq_wrist:
                        vbox, vframe, vts, last_seq_wrist = vlm_pkt
                        w_box = wrist_tracker.sync_from_vlm(
                            vframe,
                            vbox,
                            w_rgb,
                            timestamp=vts,
                            search_margin_px=110,
                            min_score=0.48,
                            max_jump_px=120.0,
                            fallback_to_vlm=(_ee_moved_since(vts) < 5.0),
                        )
                    elif w_rgb is not None and wrist_tracker._template is not None:
                        tr = wrist_tracker.track(w_rgb, search_margin_px=65, min_score=0.58, max_jump_px=75.0)
                        if tr is not None:
                            w_box = tr[0]
                    if w_box is not None:
                        bcx, bcy = _bbox_center(w_box)
                        mm_per_px = 30.0 / max(24.0, float(w_box[2] - w_box[0]))
                        lat_e = (bcx - gap_x) * mm_per_px
                        rad_e = (400.0 - bcy) * mm_per_px
                        dx = 0.0
                        dy = 0.0
                        if abs(lat_e) <= 18.0:
                            step_l = float(np.clip(-0.18 * lat_e, -2.0, 2.0))
                            lat_xy = _jaw_lateral_xy(q_cmd)
                            dx += step_l * float(lat_xy[0])
                            dy += step_l * float(lat_xy[1])
                        if 4.0 <= abs(rad_e) <= 22.0:
                            step_r = float(np.clip(0.18 * rad_e, -2.5, 2.5))
                            fwd_xy = _jaw_forward_xy(q_cmd)
                            dx += step_r * float(fwd_xy[0])
                            dy += step_r * float(fwd_xy[1])
                        if dx != 0.0 or dy != 0.0:
                            gx, gy = clamp_workspace_xy_mm(gx + dx, gy + dy)

                ee_cmd = step_towards_xyz(ee_cmd, np.array([gx, gy, grasp_z]), max_xy_step_mm=6.0, max_z_step_mm=7.5)
                q_sol, err = solve_to_target((float(ee_cmd[0]), float(ee_cmd[1]), float(ee_cmd[2])), q_cmd, gripper=GRIPPER_OPEN, roll=roll)
                if float(err) <= 18.0:
                    q_cmd = _send_tick(q_cmd, q_sol)
                else:
                    q_cmd = _send_tick(q_cmd, q_cmd)

            async_vlm.pause()
            over_f = rgbd.latest_rgb("overhead")
            wrist_f = rgbd.latest_rgb("wrist")
            captures.append(("open_grasp", None if over_f is None else over_f.copy(), None if wrist_f is None else wrist_f.copy()))

            # Close gripper + hold + vertical lift to carry altitude
            q_close_tgt = q_cmd.copy()
            q_close_tgt[5] = close_cmd
            q_cmd = _move_interp_cl(q_cmd, q_close_tgt, 14)
            q_cmd = _move_interp_cl(q_cmd, q_close_tgt, 6)
            over_f = rgbd.latest_rgb("overhead")
            wrist_f = rgbd.latest_rgb("wrist")
            captures.append(("closed_grasp", None if over_f is None else over_f.copy(), None if wrist_f is None else wrist_f.copy()))

            q_lift, e_l, resolved_lift_z = _solve_reachable_carry_z(
                (gx, gy),
                desired_carry_z,
                base_lift_z,
                q_cmd,
                gripper=close_cmd,
                roll=roll,
            )
            if float(e_l) > 18.0:
                raise RuntimeError(f"Closed-loop URDF IK lift unreachable: err={e_l:.1f} mm")
            q_cmd = _move_interp_cl(q_cmd, q_lift, 20)
            ee_cmd = np.asarray(ee_xyz_mm(q_cmd), dtype=np.float64).reshape(3)
            time.sleep(0.08)
            over_f = rgbd.latest_rgb("overhead")
            wrist_f = rgbd.latest_rgb("wrist")
            captures.append(("lift", None if over_f is None else over_f.copy(), None if wrist_f is None else wrist_f.copy()))
            if wrist_f is not None:
                wrist_lift_rgb = wrist_f.copy()

            if wrist_lift_rgb is not None:
                gap_lift = _finger_gap_x(cv2.cvtColor(wrist_lift_rgb, cv2.COLOR_RGB2BGR))
                wrist_held = check_wrist_held_local(
                    wrist_lift_rgb,
                    pick_phrase=pick_phrase,
                    pointer=florence_pointer,
                    gap_x_px=gap_lift,
                )
                print(f"[closed_loop_vlm] wrist_held(attempt={grasp_attempts}): {wrist_held['reason']}", flush=True)
                if bool(wrist_held.get("held", False)) or attempt >= int(max_grasp_retries):
                    break
                # Retry: open gripper and re-hover above pick spot
                print(f"[closed_loop_vlm] Empty grasp on attempt {grasp_attempts} -> opening and retrying...", flush=True)
                q_open_retry = q_cmd.copy()
                q_open_retry[5] = float(GRIPPER_OPEN)
                q_cmd = _move_interp_cl(q_cmd, q_open_retry, 10)
            else:
                break

        # ---- STATE 4: CARRY_TRACK (12 Hz horizontal transit + ~2 Hz overhead VLM on destination) ----
        q_carry_seed, e_c, resolved_carry_z = _solve_reachable_carry_z(
            (bx, by),
            max(desired_carry_z, resolved_lift_z),
            min_carry_z,
            q_cmd,
            gripper=close_cmd,
            roll=-4.7,
        )
        if float(e_c) > 18.0:
            raise RuntimeError(f"Closed-loop URDF IK carry unreachable: err={e_c:.1f} mm")

        if not is_table_place:
            over_carry = rgbd.latest_rgb("overhead")
            if over_carry is not None and init_place_bbox is not None:
                place_tracker.reset_from_vlm(over_carry, init_place_bbox, time.monotonic())
            async_vlm.configure(
                "overhead",
                place_phrase,
                mode="overhead_place",
                aux_cameras=(("base", place_phrase, "base_place"),),
            )
            async_vlm.resume()

        last_over_carry_ts = time.monotonic()
        carry_deadline = time.monotonic() + 6.5
        carry_settled = 0
        while time.monotonic() < carry_deadline:
            if not is_table_place:
                o_rgb = rgbd.latest_rgb("overhead")
                vlm_pkt = async_vlm.latest("overhead")
                dist_b = math.hypot(ee_cmd[0] - bx, ee_cmd[1] - by)
                pbox: tuple[float, float, float, float] | None = None
                from_vlm = False
                if vlm_pkt is not None and vlm_pkt[3] != last_seq_over:
                    vbox, vframe, vts, last_seq_over = vlm_pkt
                    pbox = place_tracker.sync_from_vlm(
                        vframe,
                        vbox,
                        o_rgb,
                        timestamp=vts,
                        search_margin_px=135,
                        min_score=0.48,
                        max_jump_px=165.0,
                        reject_left_arm=True,
                        fallback_to_vlm=True,
                    )
                    from_vlm = True
                elif o_rgb is not None and dist_b > 65.0 and place_tracker._template is not None:
                    tr = place_tracker.track(o_rgb, search_margin_px=95, min_score=0.58, max_jump_px=115.0, reject_left_arm=True)
                    if tr is not None:
                        pbox = tr[0]
                if pbox is not None and o_rgb is not None:
                    last_over_carry_ts = time.monotonic()
                    uv_raw = _bbox_center(pbox)
                    extra_r = max(0.0, float(getattr(container_est, "rim_height_mm", 60.0)) - 60.0)
                    uv_comp = _compensate_overhead_parallax_uv(uv_raw, extra_r, width=o_rgb.shape[1], height=o_rgb.shape[0])
                    cand_bx, cand_by = clamp_workspace_xy_mm(*pixel_to_xy(uv_comp, calib_map["bowl_coef"]))
                    max_jump_mm = 120.0 if from_vlm else 90.0
                    if math.hypot(cand_bx - bx, cand_by - by) <= max_jump_mm:
                        alpha = 0.65 if from_vlm else 0.35
                        new_bx = alpha * cand_bx + (1.0 - alpha) * bx
                        new_by = alpha * cand_by + (1.0 - alpha) * by
                        shift_mm = math.hypot(new_bx - bx, new_by - by)
                        bx, by = new_bx, new_by
                        if shift_mm >= 6.0:
                            carry_settled = 0
                        if shift_mm >= 10.0:
                            print(
                                f"[closed_loop_vlm] carry target updated -> xy=({bx:.1f},{by:.1f})mm (shift={shift_mm:.1f}mm, vlm={from_vlm})",
                                flush=True,
                            )
                elif (time.monotonic() - last_over_carry_ts) >= 1.0 and multicam_proj is not None:
                    base_pkt = async_vlm.latest("base")
                    if base_pkt is not None and base_pkt[3] != last_seq_base:
                        b_box, _bframe, _bts, last_seq_base = base_pkt
                        b_d_raw = rgbd.latest_depth("base")
                        b_d = None if b_d_raw is None else apply_depth_unit_scale(b_d_raw)
                        proj = multicam_proj.base_bbox_to_urdf_xy_mm(
                            b_box,
                            b_d,
                            calib_coef=calib_map["bowl_coef"],
                            obj_radius_mm=45.0,
                            max_z_mm=220.0,
                        )
                        if proj is not None:
                            cand_bx, cand_by, _ = proj
                            if math.hypot(cand_bx - bx, cand_by - by) <= 120.0:
                                new_bx = 0.65 * cand_bx + 0.35 * bx
                                new_by = 0.65 * cand_by + 0.35 * by
                                shift_mm = math.hypot(new_bx - bx, new_by - by)
                                bx, by = new_bx, new_by
                                if shift_mm >= 6.0:
                                    carry_settled = 0
                                if shift_mm >= 10.0:
                                    print(
                                        f"[closed_loop_vlm] carry target updated (base_3d) -> xy=({bx:.1f},{by:.1f})mm (shift={shift_mm:.1f}mm)",
                                        flush=True,
                                    )

            ee_cmd = step_towards_xyz(ee_cmd, np.array([bx, by, resolved_carry_z]), max_xy_step_mm=14.0, max_z_step_mm=10.0)
            q_sol, err = solve_to_target((float(ee_cmd[0]), float(ee_cmd[1]), float(ee_cmd[2])), q_cmd, gripper=close_cmd, roll=-4.7)
            if float(err) <= 18.0:
                q_cmd = _send_tick(q_cmd, q_sol)
            else:
                q_cmd = _send_tick(q_cmd, q_cmd)

            if math.hypot(ee_cmd[0] - bx, ee_cmd[1] - by) <= 8.0 and abs(ee_cmd[2] - resolved_carry_z) <= 10.0:
                carry_settled += 1
                if carry_settled >= 3:
                    break
            else:
                carry_settled = 0

        async_vlm.pause()

        # ---- STATE 5: PLACE_RELEASE -> RETREAT -> HOME ----
        q_place, e_p = solve_to_target((bx, by, float(place_z_mm)), q_cmd, gripper=close_cmd, roll=-4.7)
        if float(e_p) > 18.0:
            raise RuntimeError(f"Closed-loop URDF IK place unreachable: err={e_p:.1f} mm")
        q_cmd = _move_interp_cl(q_cmd, q_place, 16)

        q_open = q_place.copy()
        q_open[5] = float(GRIPPER_OPEN)
        q_cmd = _move_interp_cl(q_cmd, q_open, 12)

        q_retreat, e_r = solve_to_target((bx, by, resolved_carry_z), q_open, gripper=GRIPPER_OPEN, roll=-4.7)
        if float(e_r) > 18.0:
            raise RuntimeError(f"Closed-loop URDF IK retreat unreachable: err={e_r:.1f} mm")
        q_cmd = _move_interp_cl(q_cmd, q_retreat, 16)
        q_cmd = _move_interp_cl(q_cmd, home, 22)

        vlm_stats = async_vlm.stats()
        cbc = vlm_stats.get("calls_by_cam", {})
        control_hz = round(tick_count / max(loop_elapsed_s, 1e-6), 2)
        print(
            f"[closed_loop_vlm] DONE attempts={grasp_attempts} control={control_hz:.1f}Hz "
            f"vlm={vlm_stats['hz']:.2f}Hz ({vlm_stats['mean_ms']:.0f}ms/call, calls={vlm_stats['calls']} "
            f"cams=O:{cbc.get('overhead', 0)}/W:{cbc.get('wrist', 0)}/B:{cbc.get('base', 0)}) "
            f"grasp_z={grasp_z:.1f}mm lift_z={resolved_lift_z:.1f}mm place_z={float(place_z_mm):.1f}mm carry_z={resolved_carry_z:.1f}mm",
            flush=True,
        )

        if captures and debug_out_path:
            saved_dbg = _save_grasp_debug_sheet(captures, debug_out_path)
            if saved_dbg is not None:
                print(f"[closed_loop_vlm] grasp debug sheet saved: {saved_dbg}", flush=True)
        if multicam_out_path and overhead_overlay_bgr is not None:
            saved_mc = _save_multicam_vlm_sheet(
                multicam_out_path,
                overhead_bgr=overhead_overlay_bgr,
                base_rgb=base_rgb_init,
                base_est=base_est,
                base_v_table=base_v_table,
                container_est=container_est,
                wrist_hover_rgb=wrist_hover_rgb,
                wrist_obs=wrist_obs,
                wrist_lift_rgb=wrist_lift_rgb,
                wrist_held=wrist_held,
            )
            print(f"[closed_loop_vlm] multicam VLM sheet saved: {saved_mc}", flush=True)
        saved_trace: Path | None = None
        if trace_out_path:
            saved_trace = _save_closed_loop_trace_sheet(
                trace_out_path,
                control_hz=control_hz,
                vlm_stats=vlm_stats,
                grasp_attempts=grasp_attempts,
                lat_trace_mm=lat_trace_mm,
                target_trace_xy=target_trace_xy,
                stand_final=stand_mm_final,
                grasp_z=grasp_z,
                lift_z=resolved_lift_z,
                place_z=float(place_z_mm),
                carry_z=resolved_carry_z,
                held=bool((wrist_held or {}).get("held", False)),
            )
            print(f"[closed_loop_vlm] trace saved: {saved_trace}", flush=True)

        return {
            "wrist_obs": wrist_obs,
            "wrist_held": wrist_held,
            "stand_mm_final": stand_mm_final,
            "grasp_z_mm": round(grasp_z, 1),
            "lift_z_mm": round(resolved_lift_z, 1),
            "recorded_frames": int(episode_writer.num_frames) if episode_writer is not None else 0,
            "grasp_attempts": grasp_attempts,
            "control_hz": control_hz,
            "vlm_stats": vlm_stats,
            "trace_path": None if saved_trace is None else str(saved_trace),
        }
    finally:
        async_vlm.stop()
        rgbd.close()
        try:
            safe_power_down(follower, resolve_rest_qpos(project_root(), REST_Q), sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[closed_loop_vlm] disconnect: {exc}", flush=True)
