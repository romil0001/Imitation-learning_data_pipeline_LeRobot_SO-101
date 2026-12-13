"""Damped least-squares IK for the SO-101 arm in the bag-clip MuJoCo scene."""

from __future__ import annotations

from typing import Any

import numpy as np

# Position residual stop / max step (meters, radians).
_POS_TOL = 1.5e-4
_MAX_DQ = 0.12
_LAMBDA = 1e-3
_ARM_JOINTS = 5  # leave gripper free for demo open/close


def _arm_dof_indices(world: Any, n_arm: int = _ARM_JOINTS) -> np.ndarray:
    import mujoco

    from so101.dataset.schema import JOINT_NAMES

    dofs: list[int] = []
    for name in JOINT_NAMES[: int(n_arm)]:
        jid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if jid < 0:
            raise RuntimeError(f"joint {name!r} missing")
        dofs.append(int(world.model.jnt_dofadr[jid]))
    return np.asarray(dofs, dtype=np.int32)


def _ee_xpos(world: Any) -> np.ndarray:
    """Grasp point: midpoint between fixed gripper and moving jaw."""
    if hasattr(world, "jaw_midpoint"):
        return np.asarray(world.jaw_midpoint(), dtype=np.float64).reshape(3)
    return np.asarray(world.gripper_xpos(), dtype=np.float64).reshape(3)


def _ee_jacp(world: Any) -> np.ndarray:
    """Translational Jacobian (3, nv) of the jaw-midpoint grasp point."""
    import mujoco

    nv = int(world.model.nv)
    jac_g = np.zeros((3, nv), dtype=np.float64)
    jac_j = np.zeros((3, nv), dtype=np.float64)
    jacr = np.zeros((3, nv), dtype=np.float64)
    gid = int(world.gripper_body_id())
    jid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"))
    mujoco.mj_jacBody(world.model, world.data, jac_g, jacr, gid)
    if jid >= 0:
        mujoco.mj_jacBody(world.model, world.data, jac_j, jacr, jid)
        return 0.5 * (jac_g + jac_j)
    return jac_g


def fk_ee_trajectory(world: Any, joints: np.ndarray) -> np.ndarray:
    """FK each LeRobot joint row → jaw-mid XYZ ``(T, 3)``."""
    q = np.asarray(joints, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 6:
        raise ValueError(f"joints must be (T, 6+), got {q.shape}")
    out = np.zeros((q.shape[0], 3), dtype=np.float64)
    for i in range(q.shape[0]):
        world.set_arm_qpos(q[i, :6])
        out[i] = _ee_xpos(world)
    return out


def solve_ik_position(
    world: Any,
    target_xyz: np.ndarray,
    q_seed_lerobot: np.ndarray,
    *,
    n_iter: int = 40,
    pos_tol: float = _POS_TOL,
    damping: float = _LAMBDA,
) -> tuple[np.ndarray, float]:
    """IK arm joints so jaw-mid reaches ``target_xyz``; gripper held from seed.

    Returns ``(q_lerobot_deg_gripper%, final_pos_err)``.
    """
    import mujoco

    dof_ids = _arm_dof_indices(world)
    seed = np.asarray(q_seed_lerobot, dtype=np.float64).reshape(-1)[:6].copy()
    ctrl = np.asarray(world.to_ctrl(seed), dtype=np.float64).copy()
    lo = np.asarray(world.lo, dtype=np.float64)
    hi = np.asarray(world.hi, dtype=np.float64)
    target = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    err_norm = float("inf")

    for _ in range(max(1, int(n_iter))):
        world.data.qpos[world.qadr] = ctrl
        world.data.ctrl[world.actuators] = ctrl
        mujoco.mj_forward(world.model, world.data)
        cur = _ee_xpos(world)
        err = target - cur
        err_norm = float(np.linalg.norm(err))
        if err_norm < float(pos_tol):
            break
        J = _ee_jacp(world)[:, dof_ids]
        # Damped least squares: dq = J^T (J J^T + λI)^{-1} err
        jj = J @ J.T + float(damping) * np.eye(3)
        dq = J.T @ np.linalg.solve(jj, err)
        step = float(np.linalg.norm(dq))
        if step > _MAX_DQ:
            dq *= _MAX_DQ / step
        ctrl[:_ARM_JOINTS] = np.clip(
            ctrl[:_ARM_JOINTS] + dq,
            lo[:_ARM_JOINTS],
            hi[:_ARM_JOINTS],
        )

    world.data.qpos[world.qadr] = ctrl
    world.data.ctrl[world.actuators] = ctrl
    mujoco.mj_forward(world.model, world.data)
    q_out = np.asarray(world.joint_state(), dtype=np.float64).reshape(-1)[:6].copy()
    # Preserve demo gripper % exactly (joint_state may quantize via limits).
    q_out[5] = float(seed[5])
    return q_out.astype(np.float32), err_norm


def retarget_trajectory_ik(
    world: Any,
    joints: np.ndarray,
    clip_xyz: np.ndarray,
    grasp_i: int,
    *,
    n_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift EE so grasp sits on ``clip_xyz``, then IK every frame.

    Returns ``(q_ik (T,6), ee_targets (T,3))``.
    """
    q = np.asarray(joints, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 6:
        raise ValueError(f"joints must be (T, 6+), got {q.shape}")
    g = int(np.clip(grasp_i, 0, q.shape[0] - 1))
    ee = fk_ee_trajectory(world, q[:, :6])
    clip = np.asarray(clip_xyz, dtype=np.float64).reshape(3)
    # XY only: put the grasp over the clip. Keep the demo height profile so
    # IK does not collapse the wrist toward the table.
    offset = np.zeros(3, dtype=np.float64)
    offset[:2] = clip[:2] - ee[g, :2]
    targets = ee + offset

    shift = float(np.linalg.norm(offset[:2]))
    # Clip already under the demo grasp → keep joints; IK only when we shift XY.
    if shift < 1e-4:
        return q[:, :6].astype(np.float32).copy(), targets

    out = np.zeros_like(q[:, :6], dtype=np.float32)
    # Warm-start from the previous IK solution when retargeting a real XY shift.
    prev = q[0, :6].copy()
    for i in range(q.shape[0]):
        seed_i = q[i, :6].copy()
        seed_i[:_ARM_JOINTS] = prev[:_ARM_JOINTS]
        q_ik, _err = solve_ik_position(
            world,
            targets[i],
            seed_i,
            n_iter=n_iter,
        )
        out[i] = q_ik
        prev = q_ik.astype(np.float64)
    return out, targets
