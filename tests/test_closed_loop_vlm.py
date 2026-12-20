from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

from so101.closed_loop_vlm import (
    AsyncVlmTracker,
    FastPatchTracker,
    MultiCamProjector,
    _jaw_forward_xy,
    clamp_joint_step,
    clamp_workspace_xy_mm,
    step_towards_xyz,
)
from so101.ik_pick import _jaw_lateral_xy
from so101.local_pointer import PointDetection


def _make_textured_scene(h: int, w: int, cx: float, cy: float, size: int = 38) -> np.ndarray:
    rng = np.random.default_rng(7)
    bg = rng.integers(90, 130, size=(h, w, 3), dtype=np.uint8)
    half = size // 2
    x1, y1 = int(round(cx)) - half, int(round(cy)) - half
    x2, y2 = x1 + size, y1 + size
    # Draw high-contrast 3x3 Rubik's tile pattern so template matching is sharp.
    colors = [
        (220, 40, 40),
        (40, 190, 60),
        (40, 90, 230),
        (240, 210, 40),
        (245, 130, 30),
        (235, 235, 235),
    ]
    step = max(2, size // 3)
    k = 0
    for r in range(3):
        for c in range(3):
            yy1 = max(0, y1 + r * step)
            yy2 = min(h, y1 + (r + 1) * step if r < 2 else y2)
            xx1 = max(0, x1 + c * step)
            xx2 = min(w, x1 + (c + 1) * step if c < 2 else x2)
            if yy2 > yy1 and xx2 > xx1:
                bg[yy1:yy2, xx1:xx2] = colors[k % len(colors)]
            k += 1
    return bg


def test_fast_patch_tracker_tracks_moving_object_and_rejects_occlusion() -> None:
    tracker = FastPatchTracker(ema_alpha=1.0)
    f0 = _make_textured_scene(480, 640, 350.0, 220.0)
    tracker.reset_from_vlm(f0, (331.0, 201.0, 369.0, 239.0), timestamp=0.0)

    for step in range(1, 11):
        cx = 350.0 + 4.0 * step
        cy = 220.0 - 2.0 * step
        fi = _make_textured_scene(480, 640, cx, cy)
        out = tracker.track(fi, reject_left_arm=True)
        assert out is not None
        box, score = out
        assert score >= 0.80
        pred_cx = 0.5 * (box[0] + box[2])
        pred_cy = 0.5 * (box[1] + box[3])
        assert abs(pred_cx - cx) <= 2.5
        assert abs(pred_cy - cy) <= 2.5

    # Occluded scene (uniform grey slab over ROI) must reject tracking cleanly.
    occluded = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert tracker.track(occluded, reject_left_arm=True) is None

    # If the patch appears on the left robot-arm margin (x < 110), reject_left_arm=True rejects it.
    tracker_left = FastPatchTracker(ema_alpha=1.0)
    f_edge = _make_textured_scene(480, 640, 145.0, 220.0)
    tracker_left.reset_from_vlm(f_edge, (126.0, 201.0, 164.0, 239.0), timestamp=0.0)
    f_shifted_arm = _make_textured_scene(480, 640, 85.0, 220.0)
    assert tracker_left.track(f_shifted_arm, search_margin_px=90, reject_left_arm=True) is None


def test_async_vlm_tracker_background_updates_and_pause() -> None:
    class FakeRGBD:
        def __init__(self) -> None:
            self.over = np.full((480, 640, 3), 10, dtype=np.uint8)
            self.wrist = np.full((480, 640, 3), 20, dtype=np.uint8)
            self.wrist_depth = np.full((480, 640), 200, dtype=np.uint16)
            self.wrist_depth[355:479, 130:233] = 112

        def latest_rgb(self, name: str) -> np.ndarray | None:
            return self.over if name == "overhead" else self.wrist

        def latest_depth(self, name: str) -> np.ndarray | None:
            return self.wrist_depth if name == "wrist" else None

    class FakeConcurrentGuardPointer:
        def __init__(self) -> None:
            self._busy_lock = threading.Lock()
            self.concurrent_calls = 0

        def locate(self, rgb_uint8: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            if not self._busy_lock.acquire(blocking=False):
                self.concurrent_calls += 1
                return []
            try:
                time.sleep(0.02)
                tag = int(rgb_uint8[0, 0, 0])
                if tag == 10:
                    return [
                        PointDetection(phrase, 360.0, 140.0, 360.0 / 640.0, 140.0 / 480.0, (342.0, 122.0, 378.0, 158.0))
                    ]
                return [
                    PointDetection(phrase, 181.5, 417.0, 181.5 / 640.0, 417.0 / 480.0, (130.0, 355.0, 233.0, 479.0)),
                    PointDetection(phrase, 345.0, 410.0, 345.0 / 640.0, 410.0 / 480.0, (315.0, 380.0, 375.0, 440.0)),
                ]
            finally:
                self._busy_lock.release()

    ptr = FakeConcurrentGuardPointer()
    async_vlm = AsyncVlmTracker(FakeRGBD(), ptr, poll_sleep_s=0.01)
    async_vlm.configure("overhead", "cube", mode="overhead_pick")
    async_vlm.start()
    try:
        deadline = time.monotonic() + 2.0
        pkt = None
        while time.monotonic() < deadline:
            pkt = async_vlm.latest()
            if pkt is not None:
                break
            time.sleep(0.02)
        assert pkt is not None
        assert pkt[0] == (342.0, 122.0, 378.0, 158.0)

        # Switching to wrist mode should clear stale result and yield wrist coords.
        async_vlm.configure("wrist", "cube", mode="wrist_pick", gap_x_px=352.0)
        deadline = time.monotonic() + 2.0
        pkt2 = None
        while time.monotonic() < deadline:
            pkt2 = async_vlm.latest()
            if pkt2 is not None:
                break
            time.sleep(0.02)
        assert pkt2 is not None
        assert pkt2[0] == (315.0, 380.0, 375.0, 440.0)

        # Pausing acquires inference lock so main-thread calls never collide with worker.
        async_vlm.pause()
        ptr.locate(np.zeros((480, 640, 3), dtype=np.uint8), "cube")
        assert ptr.concurrent_calls == 0
        st = async_vlm.stats()
        assert st["calls"] >= 2
        assert st["hz"] > 0.0
    finally:
        async_vlm.stop()


def test_closed_loop_clamping_and_workspace_safety() -> None:
    x_lo, y_lo = clamp_workspace_xy_mm(50.0, -300.0)
    assert x_lo == pytest.approx(175.0)
    assert y_lo == pytest.approx(-195.0)

    x_hi, y_hi = clamp_workspace_xy_mm(460.0, 260.0)
    assert math.hypot(x_hi, y_hi) <= 430.1

    assert clamp_workspace_xy_mm(375.0, 182.0) == pytest.approx((375.0, 182.0))

    cur = np.array([200.0, 0.0, 120.0])
    tgt = np.array([300.0, 100.0, 40.0])
    nxt = step_towards_xyz(cur, tgt, max_xy_step_mm=14.0, max_z_step_mm=12.0)
    assert math.hypot(nxt[0] - cur[0], nxt[1] - cur[1]) == pytest.approx(14.0, abs=1e-4)
    assert nxt[2] == pytest.approx(108.0)

    q_prev = np.zeros(6, dtype=np.float32)
    q_tgt = np.array([20.0, -25.0, 15.0, -10.0, 8.0, 78.0], dtype=np.float32)
    q_step = clamp_joint_step(q_prev, q_tgt, max_arm_deg=4.5, max_grip_deg=10.0)
    assert np.max(np.abs(q_step[:5] - q_prev[:5])) <= 4.5 + 1e-5
    assert abs(float(q_step[5]) - float(q_prev[5])) <= 10.0 + 1e-5

    q_test = np.array([5.0, -20.0, 35.0, 70.0, -4.7, 10.0], dtype=np.float32)
    lat = _jaw_lateral_xy(q_test)
    fwd = _jaw_forward_xy(q_test)
    assert float(np.dot(lat, fwd)) == pytest.approx(0.0, abs=1e-5)
    assert float(np.linalg.norm(fwd)) == pytest.approx(1.0, abs=1e-5)


def test_async_vlm_wrist_pick_rejects_gripper_finger() -> None:
    class FakeFingerPtr:
        def locate(self, _rgb_uint8: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            return [
                PointDetection(phrase, 181.5, 417.0, 181.5 / 640.0, 417.0 / 480.0, (130.0, 355.0, 233.0, 479.0)),
                PointDetection(phrase, 582.0, 390.0, 582.0 / 640.0, 390.0 / 480.0, (535.0, 345.0, 629.0, 435.0)),
            ]

    tracker = AsyncVlmTracker(rgbd=object(), pointer=FakeFingerPtr())
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    depth = np.full((480, 640), 220, dtype=np.float32)
    depth[355:479, 130:233] = 112.0
    depth[345:435, 535:629] = 188.0

    best = tracker._select_candidate(
        rgb,
        "cube",
        mode="wrist_pick",
        exclude_bbox=None,
        gap_x_px=352.0,
        depth_mm=depth,
    )
    assert best is not None
    assert best.cx_px == pytest.approx(582.0)


def test_multicam_projector_base_depth_roundtrip() -> None:
    proj = MultiCamProjector.from_calibrated_world()
    assert proj is not None

    # Synthesize base-view projection & front-face depth for a cube at (300, 50, 15) mm.
    p_world = np.array([0.30, 0.05, 0.015], dtype=np.float64)
    rel_b = proj.base_rot.T @ (p_world - proj.base_pos)
    z_m = -float(rel_b[2])
    f_b = 0.5 * 480.0 / math.tan(0.5 * math.radians(proj.base_fovy))
    u_b = 320.0 + f_b * (float(rel_b[0]) / z_m)
    v_b = 240.0 - f_b * (float(rel_b[1]) / z_m)

    # Overhead pixel (u_o, v_o) -> pixel_to_xy uses [u, v, 1.0] @ coef.
    rel_o = proj.over_rot.T @ (p_world - proj.over_pos)
    f_o = 0.5 * 480.0 / math.tan(0.5 * math.radians(proj.over_fovy))
    u_o = 320.0 + f_o * (float(rel_o[0]) / (-float(rel_o[2])))
    v_o = 240.0 - f_o * (float(rel_o[1]) / (-float(rel_o[2])))

    calib_coef = np.array(
        [
            [0.9, 0.0],
            [0.0, -0.9],
            [300.0 - 0.9 * u_o, 50.0 + 0.9 * v_o],
        ],
        dtype=np.float64,
    )

    depth = np.full((480, 640), 400, dtype=np.uint16)
    x1, y1 = int(round(u_b - 18)), int(round(v_b - 18))
    x2, y2 = int(round(u_b + 18)), int(round(v_b + 18))
    depth[max(0, y1) : min(480, y2), max(0, x1) : min(640, x2)] = int(round(z_m * 1000.0 - 15.0))

    res = proj.base_bbox_to_urdf_xy_mm(
        (float(x1), float(y1), float(x2), float(y2)),
        depth,
        calib_coef=calib_coef,
        obj_radius_mm=15.0,
    )
    assert res is not None
    rx, ry, rz = res
    assert rx == pytest.approx(300.0, abs=3.0)
    assert ry == pytest.approx(50.0, abs=3.0)
    assert rz == pytest.approx(15.0, abs=3.0)


def test_async_vlm_multicam_fallback_to_overhead_and_base() -> None:
    class Fake3CamRGBD:
        def __init__(self) -> None:
            self.over = np.full((480, 640, 3), 10, dtype=np.uint8)
            self.wrist = np.full((480, 640, 3), 20, dtype=np.uint8)
            self.base = np.full((480, 640, 3), 30, dtype=np.uint8)
            self.wrist_depth = np.full((480, 640), 200, dtype=np.uint16)
            self.base_depth = np.full((480, 640), 300, dtype=np.uint16)

        def latest_rgb(self, name: str) -> np.ndarray | None:
            return {"overhead": self.over, "wrist": self.wrist, "base": self.base}.get(name)

        def latest_depth(self, name: str) -> np.ndarray | None:
            return {"wrist": self.wrist_depth, "base": self.base_depth}.get(name)

    class Fake3CamPtr:
        def locate(self, rgb_uint8: np.ndarray, phrase: str, **_kw: object) -> list[PointDetection]:
            tag = int(rgb_uint8[0, 0, 0])
            if tag == 20:
                return []  # wrist cannot see cube!
            if tag == 10:
                return [
                    PointDetection(phrase, 385.0, 145.0, 385.0 / 640.0, 145.0 / 480.0, (365.0, 125.0, 405.0, 165.0))
                ]
            return [
                PointDetection(phrase, 310.0, 265.0, 310.0 / 640.0, 265.0 / 480.0, (290.0, 245.0, 330.0, 285.0))
            ]

    tracker = AsyncVlmTracker(Fake3CamRGBD(), Fake3CamPtr(), poll_sleep_s=0.005)
    tracker.configure(
        "wrist",
        "cube",
        mode="wrist_pick",
        gap_x_px=352.0,
        aux_cameras=(("overhead", "cube", "overhead_pick"), ("base", "cube", "base_pick")),
    )
    tracker.start()
    try:
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            if tracker.latest("overhead") is not None and tracker.latest("base") is not None:
                break
            time.sleep(0.02)
        assert tracker.latest("wrist") is None
        assert tracker.latest("overhead") is not None
        assert tracker.latest("overhead")[0] == (365.0, 125.0, 405.0, 165.0)
        assert tracker.latest("base") is not None
        assert tracker.latest("base")[0] == (290.0, 245.0, 330.0, 285.0)
        st = tracker.stats()
        assert st["calls_by_cam"]["wrist"] >= 1
        assert st["calls_by_cam"]["overhead"] >= 1
        assert st["calls_by_cam"]["base"] >= 1
    finally:
        tracker.stop()


def test_fast_patch_tracker_sync_from_vlm_eliminates_vlm_lag() -> None:
    tracker = FastPatchTracker(ema_alpha=0.5)
    vlm_frame = _make_textured_scene(480, 640, 300.0, 220.0)
    live_frame = _make_textured_scene(480, 640, 370.0, 220.0)
    vlm_box = (281.0, 201.0, 319.0, 239.0)

    synced = tracker.sync_from_vlm(
        vlm_frame,
        vlm_box,
        live_frame,
        fallback_to_vlm=False,
    )
    assert synced is not None
    cx = 0.5 * (synced[0] + synced[2])
    cy = 0.5 * (synced[1] + synced[3])
    assert cx == pytest.approx(370.0, abs=2.5)
    assert cy == pytest.approx(220.0, abs=2.5)

    occluded = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert (
        tracker.sync_from_vlm(
            vlm_frame,
            vlm_box,
            occluded,
            fallback_to_vlm=False,
        )
        is None
    )
