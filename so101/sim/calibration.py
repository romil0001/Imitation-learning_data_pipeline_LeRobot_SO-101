"""Follower motor calibration → soft joint clamps for sim commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES

# Feetech STS3215 resolution used by LeRobot MotorNormMode.DEGREES.
_STS3215_MAX_RES = 4095

DEFAULT_FOLLOWER_CAL_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "lerobot"
    / "calibration"
    / "robots"
    / "so_follower"
    / "my_follower_arm.json"
)


def default_follower_cal_path() -> Path:
    return DEFAULT_FOLLOWER_CAL_PATH


def load_follower_calibration(path: Path | str | None = None) -> dict[str, Any] | None:
    """Load follower motor calibration JSON (tick ranges / homing)."""
    p = Path(path) if path is not None else default_follower_cal_path()
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _ticks_to_degrees(tick: float, mid: float) -> float:
    return float((tick - mid) * 360.0 / _STS3215_MAX_RES)


def joint_limits_from_calibration(
    cal: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (lo, hi) arrays length 6 in sim units (deg for arm, 0–100 gripper).

    Arm joints use DEGREES normalization (mid-tick → 0°). Gripper uses 0–100.
    """
    if not cal:
        return None
    lo = np.full(len(JOINT_NAMES), -180.0, dtype=np.float32)
    hi = np.full(len(JOINT_NAMES), 180.0, dtype=np.float32)
    for i, name in enumerate(JOINT_NAMES):
        entry = cal.get(name)
        if not isinstance(entry, dict):
            continue
        try:
            rmin = float(entry["range_min"])
            rmax = float(entry["range_max"])
        except (KeyError, TypeError, ValueError):
            continue
        if name == "gripper":
            lo[i], hi[i] = 0.0, 100.0
            continue
        if rmax <= rmin:
            continue
        mid = 0.5 * (rmin + rmax)
        a = _ticks_to_degrees(rmin, mid)
        b = _ticks_to_degrees(rmax, mid)
        lo[i], hi[i] = (min(a, b), max(a, b))
    return lo, hi


def clamp_qpos(
    qpos: np.ndarray,
    limits: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Clamp a 6-dof command to calibration limits when available."""
    q = np.asarray(qpos, dtype=np.float32).reshape(-1).copy()
    if limits is None or q.shape[0] < len(JOINT_NAMES):
        return q
    lo, hi = limits
    q[: len(JOINT_NAMES)] = np.clip(q[: len(JOINT_NAMES)], lo, hi)
    return q
