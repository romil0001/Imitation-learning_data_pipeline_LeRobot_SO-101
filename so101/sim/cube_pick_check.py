"""Replay a planned cube pick in MuJoCo and keep a grasp that holds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.config import project_root
from so101.kinematics import ee_xyz_mm
from so101.sim.cube_bowl import (
    BOWL_INNER_RADIUS_M,
    CUBE_HALF_M,
    GRIPPER_CLOSE_CMD,
    GRIPPER_CLOSE_RAD,
    GRIPPER_OPEN_CMD,
    GRIPPER_OPEN_RAD,
    CubeBowlWorld,
    arm_xml_path,
    joints_to_ctrl,
)

DEBUG_DIR = Path("outputs/ik_pick")
HOVER_Z_MM = 135.0
GRASP_Z_MM = 52.0
# The simulated jaws meet the cube sides a little below the live grasp height.
SIM_GRASP_Z_MM = 40.0
LIFT_Z_MM = 145.0
CARRY_Z_MM = 150.0
PLACE_Z_MM = 96.0
HOME = np.array([-2.725, -104.220, 13.978, 106.681, -4.703, GRIPPER_OPEN_CMD], dtype=np.float32)


def fit_tip_transform(world: CubeBowlWorld) -> np.ndarray:
    """Fit MuJoCo fingertip meters from URDF tip millimeters."""
    src: list[list[float]] = []
    dst: list[np.ndarray] = []
    for pan in (-20.0, -8.0, 0.0, 12.0, 24.0):
        for lift in (-50.0, -30.0, -10.0):
            for elbow in (20.0, 40.0):
                q = np.array([pan, lift, elbow, 40.0, -4.7, GRIPPER_OPEN_CMD], dtype=np.float32)
                world.set_arm(q)
                src.append([*ee_xyz_mm(q), 1.0])
                dst.append(world.fingertip())
    coef, *_ = np.linalg.lstsq(np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64), rcond=None)
    return np.asarray(coef, dtype=np.float64)


def map_tip_mm(xyz_mm: tuple[float, float, float] | np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Map a URDF tip position in millimeters to MuJoCo meters."""
    p = np.asarray(xyz_mm, dtype=np.float64).reshape(3)
    hom = np.array([p[0], p[1], p[2], 1.0], dtype=np.float64)
    return hom @ np.asarray(coef, dtype=np.float64)


def _jaw_tips(world: CubeBowlWorld) -> tuple[np.ndarray, np.ndarray]:
    import mujoco

    fixed: list[np.ndarray] = []
    moving: list[np.ndarray] = []
    for gid in range(world.model.ngeom):
        name = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name.startswith("fixed_jaw_sph_tip"):
            fixed.append(np.asarray(world.data.geom_xpos[gid], dtype=np.float64).copy())
        elif name.startswith("moving_jaw_sph_tip"):
            moving.append(np.asarray(world.data.geom_xpos[gid], dtype=np.float64).copy())
    if not fixed or not moving:
        mid = world.jaw_midpoint()
        return mid, mid
    return np.mean(fixed, axis=0), np.mean(moving, axis=0)


def _jaw_center(world: CubeBowlWorld) -> np.ndarray:
    fixed, moving = _jaw_tips(world)
    return 0.5 * (fixed + moving)


def _rad_to_command(rad: float) -> float:
    alpha = (GRIPPER_OPEN_RAD - float(rad)) / (GRIPPER_OPEN_RAD - GRIPPER_CLOSE_RAD)
    return float(np.clip(GRIPPER_OPEN_CMD + alpha * (GRIPPER_CLOSE_CMD - GRIPPER_OPEN_CMD), GRIPPER_OPEN_CMD, GRIPPER_CLOSE_CMD))


def _save_rgb(rgb: np.ndarray | None, name: str) -> None:
    if rgb is None:
        return
    import cv2

    out = project_root() / DEBUG_DIR
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _save_frame(world: CubeBowlWorld, name: str) -> None:
    _save_rgb(world.render_overhead(), name)


def _save_wrist(world: CubeBowlWorld, name: str) -> int:
    _save_rgb(world.render_wrist(), name)
    return int(world.wrist_cube_pixels())


def _solve(xyz: tuple[float, float, float], seed: np.ndarray, gripper: float, roll: float) -> np.ndarray | None:
    from so101.ik_pick import solve_to_target

    q, err = solve_to_target(xyz, seed, gripper=gripper, roll=roll)
    if err > 18.0:
        return None
    q = np.asarray(q, dtype=np.float32).reshape(-1)[:6].copy()
    q[4] = float(roll)
    q[5] = float(gripper)
    return q


def _step_joints(world: CubeBowlWorld, joints: np.ndarray, steps: int, held_offset: np.ndarray | None) -> None:
    import mujoco

    target = joints_to_ctrl(joints, world.lo, world.hi)
    start = np.asarray(world.data.ctrl[world.actuators], dtype=np.float64).copy()
    steps = max(1, int(steps))
    for i in range(1, steps + 1):
        alpha = i / steps
        world.data.ctrl[world.actuators] = (1.0 - alpha) * start + alpha * target
        for _ in range(8):
            if held_offset is not None:
                _carry_cube(world, held_offset)
            mujoco.mj_step(world.model, world.data)
            if held_offset is not None:
                _carry_cube(world, held_offset)
                mujoco.mj_forward(world.model, world.data)


def _carry_cube(world: CubeBowlWorld, offset: np.ndarray) -> None:
    center = _jaw_center(world)
    adr = world.cube_qadr
    world.data.qpos[adr : adr + 3] = center + offset
    dof = int(world.model.jnt_dofadr[world.model.body_jntadr[world.cube_body]])
    world.data.qvel[dof : dof + 6] = 0.0


def _move(
    world: CubeBowlWorld,
    xyz: tuple[float, float, float],
    seed: np.ndarray,
    gripper: float,
    roll: float,
    steps: int = 14,
    held_offset: np.ndarray | None = None,
) -> np.ndarray | None:
    q = _solve(xyz, seed, gripper, roll)
    if q is None:
        return None
    _step_joints(world, q, steps, held_offset)
    return q


def _grasp_pose(world: CubeBowlWorld, gx: float, gy: float, roll: float) -> tuple[np.ndarray, float] | None:
    q = _solve((gx, gy, SIM_GRASP_Z_MM), HOME, 50.0, roll)
    if q is None:
        return None
    world.set_arm(q)
    fixed, moving = _jaw_tips(world)
    mid = 0.5 * (fixed + moving)
    axis = fixed - moving
    yaw = float(np.degrees(np.arctan2(axis[1], axis[0])))
    return mid, yaw


def _replay_candidate(
    world: CubeBowlWorld,
    grasp_xy: tuple[float, float],
    place_xy: tuple[float, float],
    candidate_xy: tuple[float, float],
    roll: float,
    cube_yaw_deg: float,
    *,
    save: bool,
) -> dict[str, Any]:
    gx, gy = float(grasp_xy[0]), float(grasp_xy[1])
    cx, cy = float(candidate_xy[0]), float(candidate_xy[1])
    px, py = float(place_xy[0]), float(place_xy[1])
    miss = {
        "held": False,
        "placed": False,
        "rise_m": 0.0,
        "cube_z_m": float(CUBE_HALF_M),
        "bowl_dist_m": 1.0,
        "grasp_xy": (cx, cy),
        "roll": float(roll),
        "reason": "missed",
    }
    cube_pose = _grasp_pose(world, gx, gy, roll)
    place_pose = _grasp_pose(world, px, py, roll)
    if cube_pose is None or place_pose is None:
        miss["reason"] = "unreachable"
        return miss
    cube_mid, jaw_yaw = cube_pose
    place_mid, _place_yaw = place_pose
    # Keep the place target under the jaws that will release the cube.
    place_grasp = _grasp_pose(world, px, py, roll)
    world.set_bowl_xy(place_mid[:2])
    if place_grasp is not None:
        world.set_bowl_xy(place_grasp[0][:2])

    world.set_arm(HOME)
    yaw = jaw_yaw + float(cube_yaw_deg)
    world.set_cube(np.array([cube_mid[0], cube_mid[1], CUBE_HALF_M + 0.001]), yaw_deg=yaw)
    for _ in range(12):
        _step_joints(world, HOME, 1, None)

    seed = HOME.copy()
    q = _move(world, (cx, cy, HOVER_Z_MM), seed, GRIPPER_OPEN_CMD, roll, steps=16)
    if q is None:
        miss["reason"] = "hover unreachable"
        return miss
    seed = q
    if save:
        miss["wrist_hover_px"] = _save_wrist(world, "sim_wrist_hover.jpg")
    q = _move(world, (cx, cy, SIM_GRASP_Z_MM), seed, GRIPPER_OPEN_CMD, roll, steps=14)
    if q is None:
        miss["reason"] = "grasp unreachable"
        return miss
    seed = q
    if save:
        miss["wrist_grasp_px"] = _save_wrist(world, "sim_wrist_grasp.jpg")
    closed = seed.copy()
    closed[5] = GRIPPER_CLOSE_CMD
    _step_joints(world, closed, 18, None)
    hold = _rad_to_command(float(world.data.qpos[world.qadr[5]]))
    closed[5] = hold
    _step_joints(world, closed, 6, None)
    seed = closed
    lifted = _move(world, (cx, cy, LIFT_Z_MM), seed, hold, roll, steps=14)
    if lifted is None:
        miss["reason"] = "lift unreachable"
        return miss
    seed = lifted
    if save:
        _save_frame(world, "sim_grasp.jpg")
        miss["wrist_lift_px"] = _save_wrist(world, "sim_wrist_lift.jpg")
        miss["wrist_sees_cube"] = bool(miss.get("wrist_lift_px", 0) > 20 or miss.get("wrist_grasp_px", 0) > 20)

    cube = world.cube_pos()
    center = _jaw_center(world)
    rise = float(cube[2] - CUBE_HALF_M)
    near = float(np.linalg.norm(cube[:2] - center[:2]))
    held = bool(rise >= 0.025 and near <= 0.045)
    miss.update(
        {
            "held": held,
            "rise_m": rise,
            "near_m": near,
            "cube_z_m": float(cube[2]),
            "bowl_dist_m": float(np.linalg.norm(cube[:2] - world.bowl_pos()[:2])),
            "reason": "held" if held else "missed",
        }
    )
    if not held:
        return miss

    offset = cube - center
    q = _move(world, (px, py, CARRY_Z_MM), seed, hold, roll, steps=24, held_offset=offset)
    if q is not None:
        seed = q
        q = _move(world, (px, py, PLACE_Z_MM), seed, hold, roll, steps=16, held_offset=offset)
    if q is not None:
        opened = np.asarray(q, dtype=np.float32).copy()
        opened[5] = GRIPPER_OPEN_CMD
        _step_joints(world, opened, 16, None)
        for _ in range(36):
            _step_joints(world, opened, 1, None)
        retreat = _move(world, (px, py, CARRY_Z_MM), opened, GRIPPER_OPEN_CMD, roll, steps=12)
        if retreat is not None:
            for _ in range(12):
                _step_joints(world, retreat, 1, None)
        cube = world.cube_pos()
        bowl_dist = float(np.linalg.norm(cube[:2] - world.bowl_pos()[:2]))
        miss["cube_z_m"] = float(cube[2])
        miss["bowl_dist_m"] = bowl_dist
        miss["placed"] = bool(bowl_dist <= BOWL_INNER_RADIUS_M and float(cube[2]) <= 0.085)
        miss["reason"] = "placed" if miss["placed"] else "held"
    if save:
        _save_frame(world, "sim_place.jpg")
        miss["wrist_place_px"] = _save_wrist(world, "sim_wrist_place.jpg")
    return miss


def check_cube_pick(
    grasp_xy: tuple[float, float],
    place_xy: tuple[float, float],
    roll: float,
    cube_yaw_deg: float | None = None,
) -> dict[str, Any]:
    """Replay grasp candidates and return the first one that holds and places."""
    arm_xml_path()
    world = CubeBowlWorld()
    try:
        coef = fit_tip_transform(world)
        yaw = 0.0 if cube_yaw_deg is None else float(cube_yaw_deg)
        gx, gy = float(grasp_xy[0]), float(grasp_xy[1])
        base_roll = float(roll)
        opposite = float(np.clip(base_roll + 90.0, -40.0, 40.0))
        if abs(opposite - base_roll) < 1.0:
            opposite = float(np.clip(base_roll - 90.0, -40.0, 40.0))
        candidates: list[tuple[float, float, float]] = [(gx, gy, base_roll)]
        for dx, dy in (
            (8.0, 0.0),
            (-8.0, 0.0),
            (0.0, 8.0),
            (0.0, -8.0),
            (16.0, 0.0),
            (-16.0, 0.0),
            (0.0, 16.0),
            (0.0, -16.0),
        ):
            candidates.append((gx + dx, gy + dy, base_roll))
        candidates.append((gx, gy, opposite))
        candidates.append((gx, gy, float(np.clip(base_roll + 15.0, -40.0, 40.0))))
        candidates.append((gx, gy, float(np.clip(base_roll - 15.0, -40.0, 40.0))))

        tried: list[dict[str, Any]] = []
        held_only: dict[str, Any] | None = None
        for i, (cx, cy, cr) in enumerate(candidates):
            result = _replay_candidate(
                world,
                (gx, gy),
                place_xy,
                (cx, cy),
                cr,
                yaw,
                save=(i == 0),
            )
            tried.append(result)
            if result["held"] and result["placed"]:
                result["candidates"] = len(tried)
                result["coef"] = coef
                if i != 0:
                    _save_frame(world, "sim_place.jpg")
                    _save_wrist(world, "sim_wrist_place.jpg")
                    _save_wrist(world, "sim_wrist_lift.jpg")
                return result
            if result["held"] and held_only is None:
                held_only = result
        chosen = dict(held_only if held_only is not None else tried[0])
        chosen["candidates"] = len(tried)
        chosen["coef"] = coef
        if held_only is None:
            chosen["held"] = False
            chosen["placed"] = False
        return chosen
    finally:
        world.close()


def mapped_grasp_under_jaws(
    grasp_xy: tuple[float, float],
    joints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mapped grasp point and the fingertip for the given joints."""
    world = CubeBowlWorld()
    try:
        coef = fit_tip_transform(world)
        mapped = map_tip_mm((float(grasp_xy[0]), float(grasp_xy[1]), GRASP_Z_MM), coef)
        world.set_arm(np.asarray(joints, dtype=np.float32))
        return mapped, world.fingertip()
    finally:
        world.close()


def centered_close_result(
    grasp_xy: tuple[float, float] = (276.8, -120.3),
    place_xy: tuple[float, float] = (257.2, 88.9),
    roll: float = -4.7,
) -> dict[str, Any]:
    """Close on a centered cube and report whether it rose."""
    world = CubeBowlWorld()
    try:
        return _replay_candidate(world, grasp_xy, place_xy, grasp_xy, roll, 0.0, save=True)
    finally:
        world.close()
