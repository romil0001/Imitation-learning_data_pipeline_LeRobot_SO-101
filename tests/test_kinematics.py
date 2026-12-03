"""Approximate SO-101 FK used for EE trail."""

from __future__ import annotations

import math

from so101.kinematics import ee_xy_mm, ee_xyz_mm


def test_ee_at_zero_is_finite() -> None:
    x, y, z = ee_xyz_mm([0, 0, 0, 0, 0, 0])
    assert math.isfinite(x) and math.isfinite(y) and math.isfinite(z)
    assert z > 0


def test_pan_moves_lateral() -> None:
    x0, y0 = ee_xy_mm([0, -45, 45, 0, 0, 0])
    x1, y1 = ee_xy_mm([30, -45, 45, 0, 0, 0])
    assert abs(y1 - y0) > 1.0 or abs(x1 - x0) > 1.0


def test_trail_segments_differ_by_step() -> None:
    p0 = ee_xy_mm([0.0, -20.0, 10.0, 0.0, 0.0, 0.0])
    p1 = ee_xy_mm([5.0, -25.0, 15.0, 0.0, 0.0, 0.0])
    assert p0 != p1
