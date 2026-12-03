"""Tests for ZMQ depth encode/decode."""

from __future__ import annotations

import numpy as np

from so101.zmq_rgbd import decode_depth_png_b64, depth_colormap_bgr, depth_png_b64


def test_depth_png_roundtrip() -> None:
    z = np.array([[0, 500], [1200, 2000]], dtype=np.uint16)
    out = decode_depth_png_b64(depth_png_b64(z))
    assert out.dtype == np.uint16
    assert out.shape == z.shape
    np.testing.assert_array_equal(out, z)


def test_depth_colormap_shape() -> None:
    z = np.zeros((24, 32), dtype=np.uint16)
    z[8:16, 10:20] = 800
    vis = depth_colormap_bgr(z)
    assert vis.shape == (24, 32, 3)
    assert vis.dtype == np.uint8


def test_depth_colormap_near_range_not_crushed() -> None:
    """Grasp-range depths (~120mm) must not map to near-black under auto scale."""
    z = np.full((32, 32), 150, dtype=np.uint16)
    z[10:20, 10:20] = 120
    vis = depth_colormap_bgr(z)  # auto max_mm
    # Center patch should be clearly brighter than a fixed 2000mm stretch would allow.
    center = float(vis[15, 15].mean())
    crushed = depth_colormap_bgr(z, max_mm=2000)
    crushed_center = float(crushed[15, 15].mean())
    assert center > crushed_center
    assert center > 40


def test_wait_for_depth_returns_when_present() -> None:
    from so101.zmq_rgbd import LatestZMQRGBD

    src = object.__new__(LatestZMQRGBD)
    src._lock = __import__("threading").Lock()
    src._depths = {"wrist": np.ones((4, 4), dtype=np.uint16)}
    got = LatestZMQRGBD.wait_for_depth(src, "wrist", timeout_s=0.5)
    assert got.shape == (4, 4)


def test_wait_for_depth_timeout_message() -> None:
    from so101.zmq_rgbd import LatestZMQRGBD
    import pytest

    src = object.__new__(LatestZMQRGBD)
    src._lock = __import__("threading").Lock()
    src._depths = {}
    with pytest.raises(RuntimeError, match="No depth frame"):
        LatestZMQRGBD.wait_for_depth(src, "wrist", timeout_s=0.15)
