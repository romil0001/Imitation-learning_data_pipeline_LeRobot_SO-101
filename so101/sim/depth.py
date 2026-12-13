"""Synthetic wrist depth (uint16 mm) from MuJoCo for dense residual rewards."""

from __future__ import annotations

from typing import Any

import numpy as np


class SimDepthSource:
    """``latest_depth(name)`` matching ``LatestZMQRGBD`` used by residual RL."""

    def __init__(
        self,
        follower: Any,
        *,
        height: int = 480,
        width: int = 640,
        max_mm: float = 2000.0,
        camera: str = "wrist_cam",
    ) -> None:
        self.follower = follower
        self.height = int(height)
        self.width = int(width)
        self.max_mm = float(max_mm)
        self.camera = str(camera)
        self._last: np.ndarray | None = None

    def close(self) -> None:
        self._last = None

    def wait_for_depth(self, _name: str = "wrist", timeout_s: float = 0.0) -> None:
        _ = timeout_s
        frame = self.latest_depth("wrist")
        if frame is None:
            raise RuntimeError("SimDepthSource could not render wrist depth")

    def latest_depth(self, name: str = "wrist") -> np.ndarray | None:
        _ = name
        frame = self._render_wrist_depth_mm()
        if frame is None:
            frame = self._fallback_roi_depth_mm()
        self._last = frame
        return frame

    def _render_wrist_depth_mm(self) -> np.ndarray | None:
        env = getattr(self.follower, "env", None)
        if env is None:
            return None
        world = getattr(env, "_ensure_world", lambda: None)()
        if world is None or not hasattr(world, "renderer"):
            return None
        try:
            renderer = world.renderer
            renderer.enable_depth_rendering()
            try:
                renderer.update_scene(world.data, camera=self.camera)
                depth_m = np.asarray(renderer.render(), dtype=np.float32)
            finally:
                renderer.disable_depth_rendering()
            if depth_m.ndim != 2:
                return None
            mm = np.clip(depth_m * 1000.0, 0.0, self.max_mm)
            # Treat far-plane / empty as invalid (0) so median ROI skips them.
            mm = np.where(depth_m > (self.max_mm / 1000.0) * 0.95, 0.0, mm)
            return mm.astype(np.uint16)
        except Exception:  # noqa: BLE001
            return None

    def _fallback_roi_depth_mm(self) -> np.ndarray:
        """Fill center ROI with EE→clip/cube distance when depth render fails."""
        h, w = self.height, self.width
        z = np.zeros((h, w), dtype=np.uint16)
        dist = None
        for attr in ("ee_to_clip_mm", "ee_to_nearest_cube_mm"):
            getter = getattr(self.follower, attr, None)
            if callable(getter):
                dist = getter()
                if dist is not None and np.isfinite(dist):
                    break
        if dist is None or not np.isfinite(dist):
            dist = 250.0
        dist_u16 = int(np.clip(dist, 1.0, self.max_mm))
        y0, y1 = h // 3, 2 * h // 3
        x0, x1 = w // 3, 2 * w // 3
        z[y0:y1, x0:x1] = dist_u16
        return z
