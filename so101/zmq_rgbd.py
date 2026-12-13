"""Decode RGB + uint16 depth from the Omen ZMQ publisher."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
import zmq

_depth_scale_cache: float | None = None
_depth_scale_notice: str | None = None

# Wrist camera is mounted ~14–15 cm from the gripper tips, so those pixels
# (and nearby tabletop contact) land near 140–150 mm when depth is true millimeters.
GRIPPER_TIP_DEPTH_MM = (140.0, 150.0)


def depth_unit_scale() -> float:
    """Multiply raw Z16 by this to get millimeters (see CAMERA_DEPTH_SCALE)."""
    global _depth_scale_cache
    if _depth_scale_cache is not None:
        return _depth_scale_cache
    raw = os.environ.get("CAMERA_DEPTH_SCALE", "").strip()
    if not raw:
        try:
            from so101.config import load_env_file, project_root

            env = load_env_file(project_root() / "config" / "camera.env")
            raw = str(env.get("CAMERA_DEPTH_SCALE", "1.0")).strip()
        except Exception:
            raw = "1.0"
    try:
        _depth_scale_cache = float(raw or "1.0")
    except ValueError:
        _depth_scale_cache = 1.0
    return _depth_scale_cache


def resolve_depth_scale(depth_u16: np.ndarray, configured: float | None = None) -> float:
    """Pick the multiplier that puts wrist depth into millimeters.

    A stale ``CAMERA_DEPTH_SCALE=0.1`` shrinks an already-metric stream, so a
    14–15 cm gripper-tip reading (~140–150 mm) is stored as ~14–15 mm. Detect
    that from the tip band and from a 10× stream whose tip band sits near
    1400–1500.
    """
    cfg = float(depth_unit_scale() if configured is None else configured)
    z = np.asarray(depth_u16)
    valid = z[(z > 0) & (z < 20000)]
    if valid.size < 64:
        return cfg
    tip_lo, tip_hi = GRIPPER_TIP_DEPTH_MM
    # Include the finger surfaces just in front of the tips (~70–220 mm).
    tip_mm = int(np.count_nonzero((valid >= 70) & (valid <= 220)))
    tip_x10 = int(np.count_nonzero((valid >= tip_lo * 10) & (valid <= tip_hi * 10 + 700)))
    if tip_mm >= 200 and tip_mm >= tip_x10:
        return 1.0
    if tip_x10 >= 200 and tip_x10 > tip_mm * 2:
        return 0.1
    med = float(np.median(valid))
    # Configured 0.1 would turn a metric near-field median into a few centimetres.
    if cfg < 0.99 and med >= 50.0 and (med * cfg) < 40.0:
        return 1.0
    return cfg


def apply_depth_unit_scale(depth_u16: np.ndarray) -> np.ndarray:
    """Apply CAMERA_DEPTH_SCALE so grasp code and recordings see millimeters."""
    global _depth_scale_notice
    z = np.asarray(depth_u16, dtype=np.uint16)
    configured = depth_unit_scale()
    scale = resolve_depth_scale(z, configured)
    if abs(scale - configured) > 1e-9:
        msg = (
            f"Depth scale {configured:g} → {scale:g} so gripper-tip range "
            f"stays near {GRIPPER_TIP_DEPTH_MM[0]:.0f}–{GRIPPER_TIP_DEPTH_MM[1]:.0f} mm"
        )
        if _depth_scale_notice != msg:
            print(msg, flush=True)
            _depth_scale_notice = msg
    if abs(scale - 1.0) < 1e-12:
        return z
    return np.clip(z.astype(np.float32) * scale, 0, 65535).astype(np.uint16)


def depth_png_b64(depth_u16: np.ndarray) -> str:
    z = np.asarray(depth_u16, dtype=np.uint16)
    ok, buf = cv2.imencode(".png", z)
    if not ok:
        raise RuntimeError("depth PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_depth_png_b64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    z = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if z is None:
        raise ValueError("failed to decode depth PNG")
    # Raw Z16 from the wire; callers apply CAMERA_DEPTH_SCALE via apply_depth_unit_scale.
    return np.asarray(z, dtype=np.uint16)


def depth_colormap_bgr(depth_u16: np.ndarray, max_mm: int | None = None) -> np.ndarray:
    """Colorize depth for the dashboard.

    If ``max_mm`` is None, stretch to ~p95 of valid pixels (so a ~100–200 mm
    grasp view is not crushed into dark blue when the old default was 2000 mm).
    """
    z = np.asarray(depth_u16, dtype=np.float32)
    valid = z[(z > 0) & np.isfinite(z)]
    if max_mm is None:
        if valid.size:
            auto = float(np.percentile(valid, 95))
            # Keep some headroom; never go below 300 so noise doesn't dominate.
            max_mm = int(np.clip(auto * 1.15, 300.0, 2000.0))
        else:
            max_mm = 2000
    z = z.copy()
    z[z <= 0] = np.nan
    scaled = np.nan_to_num(z, nan=0.0)
    scaled = np.clip(scaled, 0, max_mm)
    gray = (scaled * (255.0 / max(max_mm, 1))).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def parse_zmq_payload(data: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return RGB uint8 HxWx3 and depth uint16 HxW dicts keyed by camera name."""
    rgb: dict[str, np.ndarray] = {}
    depth: dict[str, np.ndarray] = {}
    for name, b64 in (data.get("images") or {}).items():
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for name, b64 in (data.get("depths") or {}).items():
        depth[name] = decode_depth_png_b64(b64)
    return rgb, depth


class LatestZMQRGBD:
    """Background subscriber; keeps latest RGB JPEG bytes and depth uint16 per key."""

    def __init__(self, host: str, port: int = 5555) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._jpegs: dict[str, bytes] = {}
        self._depths: dict[str, np.ndarray] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.CONFLATE, True)
        sock.setsockopt(zmq.RCVTIMEO, 2000)
        sock.connect(f"tcp://{self.host}:{self.port}")
        while not self._stop.is_set():
            try:
                data = json.loads(sock.recv_string())
            except zmq.Again:
                continue
            except Exception:
                time.sleep(0.2)
                continue
            jpegs: dict[str, bytes] = {}
            for name, b64 in (data.get("images") or {}).items():
                try:
                    jpegs[name] = base64.b64decode(b64)
                except Exception:
                    continue
            depths: dict[str, np.ndarray] = {}
            for name, b64 in (data.get("depths") or {}).items():
                try:
                    depths[name] = apply_depth_unit_scale(decode_depth_png_b64(b64))
                except Exception:
                    continue
            if jpegs or depths:
                with self._lock:
                    self._jpegs.update(jpegs)
                    self._depths.update(depths)
        sock.close(0)

    def latest_depth(self, name: str) -> np.ndarray | None:
        with self._lock:
            z = self._depths.get(name)
            return None if z is None else z.copy()

    def latest_rgb(self, name: str) -> np.ndarray | None:
        """Decode latest JPEG for ``name`` to RGB uint8, or None."""
        with self._lock:
            jpeg = self._jpegs.get(name)
            if jpeg is None:
                return None
            raw = jpeg
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def latest_images(self) -> dict[str, np.ndarray]:
        with self._lock:
            names = list(self._jpegs.keys())
        out: dict[str, np.ndarray] = {}
        for name in names:
            rgb = self.latest_rgb(name)
            if rgb is not None:
                out[name] = rgb
        return out

    def wait_for_depth(self, name: str, timeout_s: float = 15.0) -> np.ndarray:
        """Block until a depth frame for ``name`` arrives (or raise)."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            z = self.latest_depth(name)
            if z is not None:
                return z
            time.sleep(0.05)
        with self._lock:
            keys = sorted(self._depths.keys())
        raise RuntimeError(
            f"No depth frame for {name!r} within {timeout_s:.0f}s "
            f"(seen depth keys={keys}). On the Omen, restart without --no-depth "
            f"(normal: omen\\run_publish.bat) and confirm the dashboard wrist_depth feed is live."
        )

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
