"""Approximate SO-101 forward kinematics for dashboard EE trails (debug only)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# Link lengths in mm (approximate SO-ARM101 / SO-101 geometry).
L_SHOULDER_Z_MM = 55.0
L_UPPER_MM = 112.5
L_FOREARM_MM = 134.5
L_WRIST_MM = 55.0


def _deg_to_rad(q_deg: Sequence[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(q_deg, dtype=np.float64).reshape(-1)
    if q.size < 4:
        raise ValueError(f"need ≥4 joint angles, got {q.size}")
    return np.deg2rad(q[:6] if q.size >= 6 else np.pad(q, (0, 6 - q.size)))


def ee_xyz_mm(q_deg: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Return approximate gripper tip (x, y, z) in mm in the base frame.

    Convention (debug): +x forward, +y left, +z up. Joint signs follow typical
    LeRobot SO-101 degrees; trail shape is qualitative, not metrology-grade.
    """
    q = _deg_to_rad(q_deg)
    pan, lift, elbow, wrist = float(q[0]), float(q[1]), float(q[2]), float(q[3])

    # Sagittal pitch chain (lift → elbow → wrist_flex).
    a1 = lift
    a2 = lift + elbow
    a3 = lift + elbow + wrist

    # Horizontal reach and height in the arm plane.
    reach = (
        L_UPPER_MM * math.cos(a1)
        + L_FOREARM_MM * math.cos(a2)
        + L_WRIST_MM * math.cos(a3)
    )
    z = (
        L_SHOULDER_Z_MM
        + L_UPPER_MM * math.sin(a1)
        + L_FOREARM_MM * math.sin(a2)
        + L_WRIST_MM * math.sin(a3)
    )
    x = reach * math.cos(pan)
    y = reach * math.sin(pan)
    return (float(x), float(y), float(z))


def ee_xy_mm(q_deg: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Top-down (x, y) tip position in mm."""
    x, y, _z = ee_xyz_mm(q_deg)
    return (x, y)
