"""Joint-space scripted reach toward nearest cube (no vision policy)."""

from __future__ import annotations

from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES


class ScriptedCubeReachPolicy:
    """Heuristic base for residual SAC smoke runs in tabletop MuJoCo.

    Nudges pan/lift/elbow toward the nearest cube using privileged xpos, then
    closes the gripper when horizontally near. Not meant for real-robot use.
    """

    def __init__(
        self,
        follower: Any,
        *,
        pan_gain: float = 40.0,
        lift_gain: float = 80.0,
        max_step_deg: float = 4.0,
        close_xy_m: float = 0.04,
        # Match real demos / sim invert: low % = open, high % = closed.
        open_grip: float = 5.0,
        closed_grip: float = 85.0,
    ) -> None:
        self.follower = follower
        self.pan_gain = float(pan_gain)
        self.lift_gain = float(lift_gain)
        self.max_step_deg = float(max_step_deg)
        self.close_xy_m = float(close_xy_m)
        self.open_grip = float(open_grip)
        self.closed_grip = float(closed_grip)
        self.cfg = type("Cfg", (), {"use_depth": False, "depth_camera_name": "wrist"})()

    def reset(self) -> None:
        return None

    def select_action(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None,
        state: np.ndarray,
        depth_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        _ = image_rgb, depth_u16
        st = np.asarray(state, dtype=np.float32).reshape(-1).copy()
        if st.shape[0] < len(JOINT_NAMES):
            raise ValueError(f"state length {st.shape[0]} < {len(JOINT_NAMES)}")

        grip = self.follower.gripper_pos() if hasattr(self.follower, "gripper_pos") else None
        cube_xy = (
            self.follower.nearest_cube_xy()
            if hasattr(self.follower, "nearest_cube_xy")
            else None
        )
        out = st.copy()
        if grip is not None and cube_xy is not None:
            dxy = np.asarray(cube_xy, dtype=np.float64) - np.asarray(grip[:2], dtype=np.float64)
            dist_xy = float(np.linalg.norm(dxy))
            # Pan toward cube in the horizontal plane.
            yaw_err_deg = float(np.rad2deg(np.arctan2(dxy[1], dxy[0] + 1e-6)))
            # Relative to current bearing of the arm (approximate with pan joint).
            pan_delta = float(np.clip(0.25 * yaw_err_deg, -self.max_step_deg, self.max_step_deg))
            out[0] = st[0] + pan_delta

            # Lower when still far above / far away; lift slightly when too close in Z.
            z_err = float(0.03 - grip[2])  # hover ~3cm above table cubes
            lift_delta = float(
                np.clip(self.lift_gain * z_err * 0.05, -self.max_step_deg, self.max_step_deg)
            )
            # shoulder_lift more negative → arm down on SO-101 demos; invert sign carefully.
            out[1] = st[1] - lift_delta
            out[2] = st[2] + 0.5 * lift_delta

            if dist_xy > self.close_xy_m:
                out[5] = self.open_grip
            else:
                out[5] = self.closed_grip
                # Small extra push down when over the cube.
                out[1] = st[1] - 1.5
        else:
            out[5] = self.open_grip

        return out.astype(np.float32)


class ScriptedClipReachPolicy(ScriptedCubeReachPolicy):
    """Heuristic reach toward bag clip (privileged xpos); same joints as cube policy."""

    def select_action(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None,
        state: np.ndarray,
        depth_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        _ = image_rgb, depth_u16
        st = np.asarray(state, dtype=np.float32).reshape(-1).copy()
        if st.shape[0] < len(JOINT_NAMES):
            raise ValueError(f"state length {st.shape[0]} < {len(JOINT_NAMES)}")

        grip = self.follower.gripper_pos() if hasattr(self.follower, "gripper_pos") else None
        clip_xy = None
        if hasattr(self.follower, "nearest_clip_xy"):
            clip_xy = self.follower.nearest_clip_xy()
        if clip_xy is None and hasattr(self.follower, "nearest_cube_xy"):
            clip_xy = self.follower.nearest_cube_xy()

        out = st.copy()
        if grip is not None and clip_xy is not None:
            dxy = np.asarray(clip_xy, dtype=np.float64) - np.asarray(grip[:2], dtype=np.float64)
            dist_xy = float(np.linalg.norm(dxy))
            yaw_err_deg = float(np.rad2deg(np.arctan2(dxy[1], dxy[0] + 1e-6)))
            pan_delta = float(np.clip(0.25 * yaw_err_deg, -self.max_step_deg, self.max_step_deg))
            out[0] = st[0] + pan_delta

            z_err = float(0.04 - grip[2])  # hover ~4cm for clip height
            lift_delta = float(
                np.clip(self.lift_gain * z_err * 0.05, -self.max_step_deg, self.max_step_deg)
            )
            out[1] = st[1] - lift_delta
            out[2] = st[2] + 0.5 * lift_delta

            if dist_xy > self.close_xy_m:
                out[5] = self.open_grip
            else:
                out[5] = self.closed_grip
                out[1] = st[1] - 1.5
        else:
            out[5] = self.open_grip

        return out.astype(np.float32)
