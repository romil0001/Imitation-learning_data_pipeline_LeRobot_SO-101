"""No-sim inverse kinematics for SO-101 (URDF-based FK + damped least squares).

Does not use MuJoCo. Tip frame is ``gripper_frame_link`` from
``assets/so101/so101_new_calib.urdf``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from so101.kinematics import ee_xyz_mm

# Arm joints solved by IK (leave gripper alone).
_ARM_IDX = (0, 1, 2, 3)  # pan, lift, elbow, wrist_flex


def solve_ik_position(
    target_xyz_mm: Sequence[float] | np.ndarray,
    q_seed_deg: Sequence[float] | np.ndarray,
    *,
    n_iter: int = 8,
    damping: float = 1.5,
    max_step_deg: float = 2.0,
    pos_tol_mm: float = 1.5,
    eps_deg: float = 0.8,
) -> tuple[np.ndarray, float]:
    """Move tip toward ``target_xyz_mm``; returns ``(q_deg, final_err_mm)``.

    Solves pan/lift/elbow/wrist_flex. Wrist roll and gripper are kept from the seed.
    """
    q = np.asarray(q_seed_deg, dtype=np.float64).reshape(-1).copy()
    if q.size < 6:
        raise ValueError(f"need 6 joint angles, got {q.size}")
    q = q[:6].copy()
    target = np.asarray(target_xyz_mm, dtype=np.float64).reshape(3)
    damping = float(max(1e-6, damping))
    max_step = float(max(0.1, max_step_deg))
    eps = float(max(1e-3, eps_deg))
    err_norm = float("inf")

    for _ in range(max(1, int(n_iter))):
        cur = np.asarray(ee_xyz_mm(q), dtype=np.float64)
        err = target - cur
        err_norm = float(np.linalg.norm(err))
        if err_norm < float(pos_tol_mm):
            break
        j = np.zeros((3, 4), dtype=np.float64)
        for k, idx in enumerate(_ARM_IDX):
            q2 = q.copy()
            q2[idx] += eps
            p2 = np.asarray(ee_xyz_mm(q2), dtype=np.float64)
            j[:, k] = (p2 - cur) / eps
        jj = j @ j.T + (damping**2) * np.eye(3, dtype=np.float64)
        dq = j.T @ np.linalg.solve(jj, err)
        dq = np.clip(dq, -max_step, max_step)
        for k, idx in enumerate(_ARM_IDX):
            q[idx] += float(dq[k])

    return q.astype(np.float32), err_norm


def solve_ik_delta(
    q_deg: Sequence[float] | np.ndarray,
    dx_mm: float = 0.0,
    dy_mm: float = 0.0,
    dz_mm: float = 0.0,
    **kwargs: object,
) -> np.ndarray:
    """Cartesian step from current tip; returns full 6-DoF joint command."""
    q0 = np.asarray(q_deg, dtype=np.float64).reshape(-1)[:6]
    tip = np.asarray(ee_xyz_mm(q0), dtype=np.float64)
    target = tip + np.asarray([dx_mm, dy_mm, dz_mm], dtype=np.float64)
    q_new, _err = solve_ik_position(target, q0, **kwargs)  # type: ignore[arg-type]
    return q_new
