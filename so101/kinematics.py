"""SO-101 forward kinematics from the official URDF (no MuJoCo).

Default tip frame: ``gripper_frame_link`` in
``assets/so101/so101_new_calib.urdf`` (TheRobotStudio SO-ARM100).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from so101.config import project_root

# URDF-derived pitch-chain lengths (mm) — joint origin spacings in so101_new_calib.urdf.
# Kept for docs / dashboard scale; FK uses full URDF transforms.
L_SHOULDER_Z_MM = 62.4  # shoulder_pan origin z
L_UPPER_MM = 112.57  # elbow_flex origin |x| in upper_arm
L_FOREARM_MM = 134.9  # wrist_flex origin |x| in lower_arm
L_WRIST_MM = 61.1  # wrist_roll origin |y| toward gripper

_DEFAULT_URDF = "assets/so101/so101_new_calib.urdf"
_TIP_LINK = "gripper_frame_link"
# LeRobot order ↔ URDF revolute joints (gripper not used for tip FK).
_URDF_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)


def _deg_to_rad(q_deg: Sequence[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(q_deg, dtype=np.float64).reshape(-1)
    if q.size < 4:
        raise ValueError(f"need ≥4 joint angles, got {q.size}")
    return np.deg2rad(q[:6] if q.size >= 6 else np.pad(q, (0, 6 - q.size)))


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = a / n
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _T_from_origin(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = _rpy_matrix(rpy)
    t[:3, 3] = xyz
    return t


def default_urdf_path() -> Path:
    return project_root() / _DEFAULT_URDF


@lru_cache(maxsize=2)
def _load_urdf_chain(urdf_path: str) -> tuple[list[dict[str, object]], str]:
    """Return ordered joint dicts from base_link to tip + tip link name."""
    root = ET.parse(urdf_path).getroot()
    by_name: dict[str, dict[str, object]] = {}
    for j in root.findall("joint"):
        name = str(j.get("name") or "")
        origin = j.find("origin")
        xyz = np.zeros(3, dtype=np.float64)
        rpy = np.zeros(3, dtype=np.float64)
        if origin is not None:
            if origin.get("xyz"):
                xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()], dtype=np.float64)
            if origin.get("rpy"):
                rpy = np.array([float(v) for v in origin.get("rpy", "0 0 0").split()], dtype=np.float64)
        axis_el = j.find("axis")
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if axis_el is not None and axis_el.get("xyz"):
            axis = np.array([float(v) for v in axis_el.get("xyz", "0 0 1").split()], dtype=np.float64)
        parent = j.find("parent")
        child = j.find("child")
        by_name[name] = {
            "name": name,
            "type": str(j.get("type") or "fixed"),
            "xyz": xyz,
            "rpy": rpy,
            "axis": axis,
            "parent": str(parent.get("link") if parent is not None else ""),
            "child": str(child.get("link") if child is not None else ""),
        }

    # Walk base_link → … → gripper_frame_link using known joint names + fixed tip.
    ordered_names = list(_URDF_JOINTS) + ["gripper_frame_joint"]
    chain: list[dict[str, object]] = []
    for name in ordered_names:
        if name not in by_name:
            raise KeyError(f"joint {name!r} missing from URDF {urdf_path}")
        chain.append(by_name[name])
    tip = str(chain[-1]["child"])
    return chain, tip


def ee_xyz_mm(
    q_deg: Sequence[float] | np.ndarray,
    *,
    urdf_path: Path | str | None = None,
) -> tuple[float, float, float]:
    """Gripper tip (x, y, z) in mm in ``base_link`` (URDF frame).

    Convention: URDF base axes (meters→mm). Joint inputs are LeRobot degrees
    in order pan, lift, elbow, wrist_flex, wrist_roll, gripper.
    """
    path = Path(urdf_path) if urdf_path is not None else default_urdf_path()
    if not path.is_file():
        return _ee_xyz_mm_planar(q_deg)

    q = _deg_to_rad(q_deg)
    chain, _tip = _load_urdf_chain(str(path.resolve()))
    # Map: first 5 revolute joints get q[0:5]; fixed gripper_frame has no angle.
    q_revolute = {
        "shoulder_pan": float(q[0]),
        "shoulder_lift": float(q[1]),
        "elbow_flex": float(q[2]),
        "wrist_flex": float(q[3]),
        "wrist_roll": float(q[4]),
    }

    t = np.eye(4, dtype=np.float64)
    for joint in chain:
        t = t @ _T_from_origin(np.asarray(joint["xyz"]), np.asarray(joint["rpy"]))
        if str(joint["type"]) == "revolute":
            name = str(joint["name"])
            angle = float(q_revolute.get(name, 0.0))
            r = np.eye(4, dtype=np.float64)
            r[:3, :3] = _axis_angle_matrix(np.asarray(joint["axis"]), angle)
            t = t @ r

    p = t[:3, 3] * 1000.0  # m → mm
    return (float(p[0]), float(p[1]), float(p[2]))


def _ee_xyz_mm_planar(q_deg: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Fallback planar FK if URDF file is missing (URDF link lengths)."""
    q = _deg_to_rad(q_deg)
    pan, lift, elbow, wrist = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    a1 = lift
    a2 = lift + elbow
    a3 = lift + elbow + wrist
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
