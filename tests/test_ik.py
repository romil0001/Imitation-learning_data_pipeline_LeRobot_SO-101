"""No-sim URDF IK for SO-101."""

from __future__ import annotations

import math

import numpy as np

from so101.ik import solve_ik_delta, solve_ik_position
from so101.kinematics import default_urdf_path, ee_xyz_mm


def test_urdf_asset_present() -> None:
    assert default_urdf_path().is_file()


def test_ee_xyz_from_urdf_finite() -> None:
    x, y, z = ee_xyz_mm([0.0, -45.0, 45.0, 0.0, 0.0, 0.0])
    assert all(math.isfinite(v) for v in (x, y, z))


def test_ik_delta_moves_tip_forward() -> None:
    q0 = np.array([-2.7, -104.2, 14.0, 106.7, -4.7, 6.9], dtype=np.float32)
    p0 = np.asarray(ee_xyz_mm(q0), dtype=np.float64)
    q1 = solve_ik_delta(q0, dx_mm=16.0, dy_mm=0.0, dz_mm=0.0, n_iter=12)
    p1 = np.asarray(ee_xyz_mm(q1), dtype=np.float64)
    # Tip should move mostly in +X (URDF base).
    assert float(p1[0] - p0[0]) > 2.0
    assert float(np.linalg.norm(p1 - p0)) > 2.0


def test_ik_position_reduces_error() -> None:
    q0 = np.array([0.0, -60.0, 40.0, 20.0, 0.0, 10.0], dtype=np.float32)
    p0 = np.asarray(ee_xyz_mm(q0), dtype=np.float64)
    target = p0 + np.array([10.0, -8.0, 5.0], dtype=np.float64)
    q1, err = solve_ik_position(target, q0, n_iter=20, max_step_deg=3.0)
    p1 = np.asarray(ee_xyz_mm(q1), dtype=np.float64)
    err0 = float(np.linalg.norm(target - p0))
    err1 = float(np.linalg.norm(target - p1))
    assert err1 < err0
    assert err <= err1 + 1e-3
