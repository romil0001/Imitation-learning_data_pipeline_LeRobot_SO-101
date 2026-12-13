"""Demo-matched fixed cameras for the bag-clip scene (so101_bag_clip_bowl_trimmed).

Poses are tuned against real episode framing (wrist / overhead / base), not raw
tape-measure mounts. Base + overhead are world-fixed; wrist is on the arm
(see ``bag_clip_env`` WRIST_CAM_*).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Overhead: above workspace center, looking straight down.
# Image-x = −Y (clip/+Y → left, bowl/−Y → right), image-y = +X (robot → bottom).
OVERHEAD_POS = np.array([0.24, 0.0, 0.52], dtype=np.float64)
OVERHEAD_XYAXES = np.array([0.0, -1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
OVERHEAD_FOVY_DEG = 52.0

# Base / front: left of pedestal looking into workspace (demo-matched).
# Side mount clears the SO-101 base mesh; composition ≈ clip left, bowl mid/right.
BASE_POS = np.array([0.08, 0.18, 0.14], dtype=np.float64)
BASE_XYAXES = np.array(
    [-0.76194, -0.64765, 0.0, 0.23057, -0.27126, 0.93448],
    dtype=np.float64,
)
BASE_FOVY_DEG = 58.0
BASE_PITCH_DEG = 25.0  # informational; orientation from BASE_XYAXES

# Back-compat aliases used by older preview scripts.
BASE_FORWARD_M = float(BASE_POS[0])
BASE_HEIGHT_M = float(BASE_POS[2])
OVERHEAD_HEIGHT_M = float(OVERHEAD_POS[2])
OVERHEAD_FROM_RIGHT_EDGE_M = 0.30
OVERHEAD_X_M = float(OVERHEAD_POS[0])
TABLE_CENTER_X = 0.22
TABLE_HALF_Y = 0.32


def overhead_world_pos() -> np.ndarray:
    """World XYZ for the overhead camera."""
    return OVERHEAD_POS.copy()


def base_xyaxes() -> np.ndarray:
    """MuJoCo xyaxes for base cam (demo-matched side mount)."""
    return BASE_XYAXES.copy()


def apply_overhead_camera(model: Any) -> None:
    """Apply demo-matched overhead (+ top) pose on a compiled model."""
    _set_cam(model, ("overhead", "top"), OVERHEAD_POS, OVERHEAD_XYAXES, OVERHEAD_FOVY_DEG)
    pos = OVERHEAD_POS
    print(
        f"[sim] overhead camera at xyz=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
        f"fovy={OVERHEAD_FOVY_DEG} (demo-matched)",
        flush=True,
    )


def apply_base_camera(model: Any) -> None:
    """Apply demo-matched base (+ front) pose on a compiled model."""
    _set_cam(model, ("base", "front"), BASE_POS, base_xyaxes(), BASE_FOVY_DEG)
    pos = BASE_POS
    print(
        f"[sim] base camera at xyz=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
        f"pitch={BASE_PITCH_DEG}° fovy={BASE_FOVY_DEG} (demo-matched)",
        flush=True,
    )


def apply_demo_cameras(model: Any) -> None:
    """Apply overhead + base demo-matched poses."""
    apply_overhead_camera(model)
    apply_base_camera(model)


def attach_base_camera(arm_spec: Any) -> None:
    """No-op: base cam is world-fixed in the scene XML (demo-matched).

    Kept so older build hooks that call this still compile without attaching a
    near-field cam on the robot ``base`` body (that framing did not match demos).
    """
    _ = arm_spec


def _set_cam(
    model: Any,
    names: tuple[str, ...],
    pos: np.ndarray,
    xyaxes: np.ndarray,
    fovy: float,
) -> None:
    import mujoco

    quat = _mat_to_quat(_xyaxes_to_mat(xyaxes))
    for name in names:
        cid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name))
        if cid < 0:
            continue
        model.cam_pos[cid] = np.asarray(pos, dtype=np.float64)
        model.cam_quat[cid] = quat
        model.cam_fovy[cid] = float(fovy)


def _xyaxes_to_mat(xyaxes: np.ndarray) -> np.ndarray:
    x = xyaxes[:3].astype(np.float64)
    y = xyaxes[3:6].astype(np.float64)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    y = y - x * float(np.dot(y, x))
    y /= max(float(np.linalg.norm(y)), 1e-12)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """Rotation matrix (columns = body axes) → MuJoCo wxyz quat."""
    import mujoco

    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=np.float64).ravel())
    return quat
