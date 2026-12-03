"""Publish live joint angles for the operator dashboard (no Rerun)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from so101.config import project_root
from so101.dataset.schema import JOINT_NAMES

LIVE_JOINTS_PATH = project_root() / "outputs" / "live_joints.json"


def publish_live_joints(
    state: Sequence[float] | np.ndarray,
    action: Sequence[float] | np.ndarray,
    *,
    path: Path | None = None,
    step: int | None = None,
    skill: dict | None = None,
) -> None:
    """Atomically write latest follower state + leader action for the dashboard."""
    from so101.kinematics import ee_xy_mm, ee_xyz_mm

    out = path or LIVE_JOINTS_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    state_f = [float(x) for x in np.asarray(state, dtype=np.float64).reshape(-1)]
    action_f = [float(x) for x in np.asarray(action, dtype=np.float64).reshape(-1)]
    try:
        ex, ey = ee_xy_mm(state_f)
        _ex, _ey, ez = ee_xyz_mm(state_f)
        ee = {"x_mm": ex, "y_mm": ey, "z_mm": ez}
    except (ValueError, TypeError):
        ee = None
    payload = {
        "ts": time.time(),
        "names": list(JOINT_NAMES),
        "state": state_f,
        "action": action_f,
        "ee": ee,
        "step": step,
        "skill": skill,
    }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(out)


def read_live_joints(path: Path | None = None, max_age_s: float = 2.0) -> dict | None:
    p = path or LIVE_JOINTS_PATH
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    ts = float(data.get("ts") or 0.0)
    age = time.time() - ts
    data["age_s"] = round(age, 3)
    data["fresh"] = age <= max_age_s
    return data
