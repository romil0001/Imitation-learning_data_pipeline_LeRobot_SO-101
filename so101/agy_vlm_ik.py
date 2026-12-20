"""Zero-API-key ``agy`` CLI VLM localization + calibrated dexterous MuJoCo IK."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from so101.agy_vlm import VlmPickPlaceDetection, locate_pick_place, verify_task_done
from so101.config import load_cameras, load_ports, project_root
from so101.hardware import action_dict_from_qpos, make_follower, read_follower_qpos
from so101.home import install_shutdown_interrupt, load_home_qpos, resolve_rest_qpos, safe_power_down
from so101.ik_pick import (
    CARRY_Z_MM,
    DATASET,
    EXCLUDED_EPISODES,
    GRASP_Z_MM,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    HOVER_Z_MM,
    LIFT_Z_MM,
    PLACE_Z_MM,
    _finger_gap_x,
    _fit_affine,
    _jaw_lateral_xy,
    _read_first_bgr,
    detect_bowl,
    detect_cube_strict_only,
    load_calibration,
    pixel_to_xy,
    solve_to_target,
)
from so101.kinematics import ee_xyz_mm
from so101.sim.calibration import clamp_qpos, joint_limits_from_calibration, load_follower_calibration
from so101.sim.cube_bowl import CUBE_HALF_M, GRIPPER_OPEN_CMD, CubeBowlWorld
from so101.sim.cube_pick_check import _jaw_center, _jaw_tips

GRIPPER_GRASP_CMD = 82.0
from so101.sim.elevated_pnp import (
    BOWL_HEIGHT_M,
    OP_BOX_X,
    OP_BOX_Y,
    REST_Q,
    _align_wrist_roll_to_cube_yaw,
    _arm_joint_bounds_4,
    _audit_state_clearances,
    _geom_sets_for_audit,
    _interp_waypoints,
    _seg_dist_2d,
    _solve_dexterous_jaw_ik,
    _world_with_pedestal,
    in_robot_keepout,
    is_valid_bowl_xy,
)
from so101.sim.view_match import _project, apply_match


def pixel_uv_to_world_xyz(
    world: CubeBowlWorld,
    camera: str,
    u: float,
    v: float,
    target_z_m: float,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    """Invert MuJoCo pinhole projection onto horizontal plane ``z = target_z_m``."""
    import mujoco

    cid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, camera))
    if cid < 0:
        raise ValueError(f"Camera {camera!r} not found in MuJoCo model")
    mujoco.mj_forward(world.model, world.data)
    cam_pos = np.asarray(world.data.cam_xpos[cid], dtype=np.float64)
    rot = np.asarray(world.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    fovy = float(world.model.cam_fovy[cid])
    f = 0.5 * float(height) / np.tan(0.5 * np.deg2rad(fovy))
    d_cam = np.array(
        [(float(u) - 0.5 * float(width)) / f, -(float(v) - 0.5 * float(height)) / f, -1.0],
        dtype=np.float64,
    )
    d_world = rot @ d_cam
    if abs(float(d_world[2])) < 1e-8:
        raise ValueError("Camera ray is parallel to target plane")
    t = (float(target_z_m) - float(cam_pos[2])) / float(d_world[2])
    if t <= 0.0:
        raise ValueError("Target plane lies behind camera")
    return (cam_pos + t * d_world).astype(np.float64)


def build_calibrated_world(
    *,
    stand_h_m: float = 0.0,
    cx: float = 0.25,
    cy: float = 0.05,
) -> CubeBowlWorld:
    """Build PincOpen MuJoCo world with saved calibrated camera extrinsics applied."""
    world = _world_with_pedestal(cx, cy, stand_h_m)
    apply_match(world)
    return world


def _clamp_target_to_zone(x: float, y: float, *, label: str) -> tuple[float, float]:
    cx = float(np.clip(x, OP_BOX_X[0] + 0.015, OP_BOX_X[1] - 0.015))
    cy = float(np.clip(y, OP_BOX_Y[0] + 0.015, OP_BOX_Y[1] - 0.015))
    r = float(np.hypot(cx, cy))
    if r > 0.485:
        scale = 0.485 / r
        cx *= scale
        cy *= scale
    if in_robot_keepout(cx, cy, margin=0.0):
        # Push radially out of keepout only slightly if borderline; keep far objects untouched.
        if abs(cx - 0.13) < 0.04:
            cx = 0.14
        else:
            raise ValueError(f"{label} at ({x:.3f}, {y:.3f})m lies inside robot base keep-out zone")
    return cx, cy


def plan_dexterous_pnp_trajectory(
    world: CubeBowlWorld,
    cube_xy: tuple[float, float],
    bowl_xy: tuple[float, float],
    *,
    stand_h_m: float = 0.0,
    cube_half_m: float = CUBE_HALF_M,
    bowl_rim_h: float = BOWL_HEIGHT_M,
    yaw_deg: float = 0.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Plan a smooth, bowl-safe 3-tier dexterous MuJoCo IK pick-and-place trajectory."""
    import mujoco

    cx, cy = _clamp_target_to_zone(float(cube_xy[0]), float(cube_xy[1]), label="pick")
    bx, by = _clamp_target_to_zone(float(bowl_xy[0]), float(bowl_xy[1]), label="place")
    if not is_valid_bowl_xy(bx, by):
        bx = float(np.clip(bx, 0.16, 0.46))
        by = float(np.clip(by, -0.15, 0.18))

    cz = float(stand_h_m) + float(cube_half_m)
    lo4, hi4 = _arm_joint_bounds_4()
    cal_limits = joint_limits_from_calibration(load_follower_calibration())
    audit_ids = _geom_sets_for_audit(world)

    mujoco.mj_resetData(world.model, world.data)
    world.set_bowl_rim_height(bowl_rim_h)
    world.set_bowl_xy(np.array([bx, by], dtype=np.float64))
    world.set_cube(np.array([2.0, 2.0, 0.02], dtype=np.float64), yaw_deg=0.0)

    tiers = (
        (0.000, 0.000, 0.035),
        (0.015, 0.012, 0.060),
        (0.030, 0.022, 0.085),
    )

    best_traj: list[np.ndarray] | None = None
    best_score: tuple[int, int, float] | None = None
    best_metrics: dict[str, Any] = {}

    for tier_idx, (dz_safe, dz_place, w_pitch) in enumerate(tiers):
        safe_z = max(cz + 0.115, bowl_rim_h + 0.110, 0.170) + dz_safe
        place_z = max(0.094, bowl_rim_h + 0.036) + dz_place
        grasp_z = float(stand_h_m) + 0.0170
        close_z = float(stand_h_m) + 0.0155

        q_grasp_raw, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([cx, cy, grasp_z]),
            REST_Q,
            gripper=GRIPPER_OPEN_CMD,
            wrist_roll=-4.7,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        roll_pick = _align_wrist_roll_to_cube_yaw(world, q_grasp_raw, yaw_deg)
        q_grasp, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([cx, cy, grasp_z]),
            q_grasp_raw,
            gripper=GRIPPER_OPEN_CMD,
            wrist_roll=roll_pick,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        world.set_arm(q_grasp)
        l_pad, r_pad = _jaw_tips(world)
        min_pad_z = min(float(l_pad[2]), float(r_pad[2]))
        safe_pad_z = float(stand_h_m) + 0.0170
        if min_pad_z < safe_pad_z:
            lift_adj = min(0.008, safe_pad_z - min_pad_z)
            q_grasp, _ = _solve_dexterous_jaw_ik(
                world,
                np.array([cx, cy, grasp_z + lift_adj]),
                q_grasp,
                gripper=GRIPPER_OPEN_CMD,
                wrist_roll=roll_pick,
                lo4=lo4,
                hi4=hi4,
                w_pitch=w_pitch,
            )
        q_hover, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([cx, cy, cz + 0.075]),
            q_grasp,
            gripper=GRIPPER_OPEN_CMD,
            wrist_roll=roll_pick,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_pre_pick, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([cx, cy, safe_z]),
            q_hover,
            gripper=GRIPPER_OPEN_CMD,
            wrist_roll=roll_pick,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )

        pre_pick_wps: list[tuple[np.ndarray, int]] = [(REST_Q, 1)]
        seg_d, qx, qy = _seg_dist_2d(0.09, 0.0, cx, cy, bx, by)
        if seg_d < 0.145:
            vx, vy = qx - bx, qy - by
            vn = float(np.hypot(vx, vy))
            if vn < 1e-4:
                vx, vy = -(cy - 0.0), (cx - 0.09)
                vn = max(float(np.hypot(vx, vy)), 1e-4)
            mx = float(np.clip(0.5 * (0.09 + cx) + (vx / vn) * 0.06, OP_BOX_X[0], OP_BOX_X[1]))
            my = float(np.clip(0.5 * (0.0 + cy) + (vy / vn) * 0.06, OP_BOX_Y[0], OP_BOX_Y[1]))
            q_avoid, _ = _solve_dexterous_jaw_ik(
                world,
                np.array([mx, my, safe_z + 0.020]),
                REST_Q,
                gripper=GRIPPER_OPEN_CMD,
                wrist_roll=0.5 * (-4.7 + roll_pick),
                lo4=lo4,
                hi4=hi4,
                w_pitch=w_pitch,
            )
            pre_pick_wps.extend([(q_avoid, 18), (q_pre_pick, 16)])
        else:
            pre_pick_wps.append((q_pre_pick, 24))

        # Re-solve IK for the closed 4-bar linkage to compensate +6mm jaw retraction.
        q_close, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([cx, cy, close_z]),
            q_grasp,
            gripper=GRIPPER_GRASP_CMD,
            wrist_roll=roll_pick,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        world.set_arm(q_close)
        c_l_pad, c_r_pad = _jaw_tips(world)
        if min(float(c_l_pad[2]), float(c_r_pad[2])) < float(stand_h_m) + 0.0155:
            lift_c = min(0.005, (float(stand_h_m) + 0.0155) - min(float(c_l_pad[2]), float(c_r_pad[2])))
            q_close, _ = _solve_dexterous_jaw_ik(
                world,
                np.array([cx, cy, close_z + lift_c]),
                q_close,
                gripper=GRIPPER_GRASP_CMD,
                wrist_roll=roll_pick,
                lo4=lo4,
                hi4=hi4,
                w_pitch=w_pitch,
            )
            world.set_arm(q_close)
        closed_jaw_z_mm = float(_jaw_center(world)[2]) * 1000.0
        q_lift, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([cx, cy, safe_z]),
            q_close,
            gripper=GRIPPER_GRASP_CMD,
            wrist_roll=roll_pick,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_mid_carry, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([0.5 * (cx + bx), 0.5 * (cy + by), safe_z + 0.015]),
            q_lift,
            gripper=GRIPPER_GRASP_CMD,
            wrist_roll=0.5 * (roll_pick - 4.7),
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_carry, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([bx, by, safe_z]),
            q_mid_carry,
            gripper=GRIPPER_GRASP_CMD,
            wrist_roll=-4.7,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_place, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([bx, by, place_z]),
            q_carry,
            gripper=GRIPPER_GRASP_CMD,
            wrist_roll=-4.7,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_open = q_place.copy()
        q_open[5] = GRIPPER_OPEN_CMD
        q_retreat = q_carry.copy()
        q_retreat[5] = GRIPPER_OPEN_CMD

        retreat_wps: list[tuple[np.ndarray, int]] = [(q_open, 14), (q_retreat, 18), (REST_Q, 24)]
        wps: list[tuple[np.ndarray, int]] = [
            *pre_pick_wps,
            (q_hover, 16),
            (q_grasp, 20),
            (q_close, 14),
            (q_close, 8),
            (q_lift, 20),
            (q_mid_carry, 18),
            (q_carry, 16),
            (q_place, 18),
            *retreat_wps,
        ]
        pre_steps = sum(n for _, n in pre_pick_wps[1:])
        grasp_step_idx = pre_steps + 16 + 20 - 1
        close_step_idx = grasp_step_idx + 14 + 8
        raw_traj = _interp_waypoints(wps)
        traj = [
            clamp_qpos(cmd, cal_limits).astype(np.float32) if cal_limits is not None else cmd.astype(np.float32)
            for cmd in raw_traj
        ]

        bowl_hits = 0
        table_hits = 0
        min_clr = float("inf")
        for cmd in traj:
            world.set_arm(cmd)
            bh, th, clr = _audit_state_clearances(world, bx, by, bowl_rim_h, audit_ids)
            bowl_hits += bh
            table_hits += th
            min_clr = min(min_clr, clr)
        score = (bowl_hits, table_hits, -min_clr)
        arr = np.asarray(traj, dtype=np.float32)
        max_step = float(np.max(np.abs(np.diff(arr[:, :5], axis=0))))
        if best_score is None or score < best_score:
            best_score = score
            best_traj = traj
            best_metrics = {
                "tier": tier_idx,
                "bowl_contacts": int(bowl_hits),
                "table_contacts": int(table_hits),
                "min_d405_clear_mm": round(min_clr * 1000.0, 1),
                "closed_jaw_z_mm": round(closed_jaw_z_mm, 1),
                "grasp_step_idx": int(grasp_step_idx),
                "close_step_idx": int(close_step_idx),
                "n_steps": len(traj),
                "max_step_deg": round(max_step, 2),
                "cube_xyz_m": [round(cx, 4), round(cy, 4), round(cz, 4)],
                "bowl_xy_m": [round(bx, 4), round(by, 4)],
            }
        if bowl_hits == 0 and table_hits == 0 and min_clr >= 0.018:
            break

    assert best_traj is not None
    return best_traj, best_metrics


URDF_FK_CALIB_PATH = Path("outputs/agy_vlm/urdf_fk_calib.npz")
URDF_GRASP_Z_BOUNDS_MM = (34.0, 46.0)


def fit_urdf_fk_calibration(path: Path | None = None) -> dict[str, np.ndarray]:
    """Fit overhead pixel -> URDF FK (x, y, z) calibration from real teleop demonstrations."""
    episode_root = project_root() / "data" / "datasets" / DATASET / "episodes"
    episode_ids = sorted(int(p.name) for p in episode_root.iterdir() if p.is_dir() and p.name.isdigit())

    cube_px: list[list[float]] = []
    cube_fk: list[np.ndarray] = []
    bowl_px: list[list[float]] = []
    bowl_fk: list[np.ndarray] = []

    for i in episode_ids:
        frame = _read_first_bgr(i)
        st = np.load(episode_root / f"{i:06d}" / "state.npy")
        g = st[:, 5]

        cube = detect_cube_strict_only(frame)
        seen_open = False
        grasp = None
        for k, v in enumerate(g):
            if v < 25:
                seen_open = True
            if seen_open and v >= 65:
                grasp = k
                break
        if cube is not None and grasp is not None and i not in EXCLUDED_EPISODES:
            a, b = max(0, grasp - 12), min(len(st), grasp + 8)
            fks = np.asarray([ee_xyz_mm(st[j]) for j in range(a, b)], dtype=np.float64)
            kk = int(np.argmin(fks[:, 2]))
            cube_px.append([cube[0], cube[1]])
            cube_fk.append(fks[kk])

        bowl = detect_bowl(frame)
        held_at = None
        place = None
        for k in range(1, len(g)):
            if g[k] >= 60 and held_at is None:
                held_at = k
            if held_at is not None and k > held_at + 20 and g[k] < 45 and g[k - 1] >= 45:
                place = k
                break
        if bowl is not None and place is not None:
            fk_p = np.asarray(ee_xyz_mm(st[max(0, place - 3)]), dtype=np.float64)
            if 55.0 <= float(fk_p[2]) <= 155.0:
                bowl_px.append([bowl[0], bowl[1]])
                bowl_fk.append(fk_p)

    if len(cube_px) < 8 or len(bowl_px) < 8:
        raise RuntimeError(f"not enough URDF-FK calibration samples: cube={len(cube_px)} bowl={len(bowl_px)}")

    cube_px_arr = np.asarray(cube_px, dtype=np.float64)
    cube_fk_arr = np.asarray(cube_fk, dtype=np.float64)
    bowl_px_arr = np.asarray(bowl_px, dtype=np.float64)
    bowl_fk_arr = np.asarray(bowl_fk, dtype=np.float64)

    cube_coef = _fit_affine(cube_px_arr, cube_fk_arr[:, :2], 28.0)
    cube_z_coef = _fit_affine(cube_px_arr, cube_fk_arr[:, 2:3], 15.0)
    bowl_coef = _fit_affine(bowl_px_arr, bowl_fk_arr[:, :2], 35.0)
    place_z_mm = np.array([float(np.clip(np.median(bowl_fk_arr[:, 2]), 90.0, 110.0))], dtype=np.float64)

    out = path or (project_root() / URDF_FK_CALIB_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        cube_coef=cube_coef,
        cube_z_coef=cube_z_coef,
        bowl_coef=bowl_coef,
        place_z_mm=place_z_mm,
        n_cube=len(cube_px),
        n_bowl=len(bowl_px),
    )
    return {
        "cube_coef": cube_coef,
        "cube_z_coef": cube_z_coef,
        "bowl_coef": bowl_coef,
        "place_z_mm": place_z_mm,
    }


def load_urdf_fk_calibration(path: Path | None = None, *, refit: bool = False) -> dict[str, np.ndarray]:
    """Load URDF-FK pixel calibration from disk, fitting from teleop data if needed."""
    target = path or (project_root() / URDF_FK_CALIB_PATH)
    if not refit and target.is_file():
        with np.load(target) as data:
            keys = ("cube_coef", "cube_z_coef", "bowl_coef", "place_z_mm")
            if all(k in data for k in keys):
                return {k: np.asarray(data[k], dtype=np.float64) for k in keys}

    episode_root = project_root() / "data" / "datasets" / DATASET / "episodes"
    if episode_root.is_dir():
        return fit_urdf_fk_calibration(target)

    base = load_calibration()
    return {
        "cube_coef": np.asarray(base["cube_coef"], dtype=np.float64),
        "cube_z_coef": np.array([[0.0], [0.0], [float(GRASP_Z_MM)]], dtype=np.float64),
        "bowl_coef": np.asarray(base["bowl_coef"], dtype=np.float64),
        "place_z_mm": np.array([float(PLACE_Z_MM)], dtype=np.float64),
    }


def pixel_to_urdf_grasp_z_mm(uv: tuple[float, float], cube_z_coef: np.ndarray) -> float:
    """Predict clamped URDF FK grasp height (mm) for an overhead pixel coordinate."""
    cz = np.asarray(cube_z_coef, dtype=np.float64).reshape(-1)
    raw_z = float(uv[0]) * float(cz[0]) + float(uv[1]) * float(cz[1]) + float(cz[2])
    return float(np.clip(raw_z, URDF_GRASP_Z_BOUNDS_MM[0], URDF_GRASP_Z_BOUNDS_MM[1]))


def _compute_container_place_heights(
    base_place_z_mm: float,
    rim_height_mm: float,
    overhead_diam_mm: float = 120.0,
) -> tuple[float, float]:
    """Scale URDF ``place_z_mm`` and minimum ``carry_z_mm`` for cups, bowls, mugs, and wine glasses."""
    delta_rim = max(0.0, float(rim_height_mm) - 60.0)
    if float(rim_height_mm) >= 120.0:
        extra_margin = 20.0
    elif float(rim_height_mm) > 80.0 or float(overhead_diam_mm) < 95.0:
        extra_margin = 10.0
    else:
        extra_margin = 0.0
    place_z_mm = float(np.clip(float(base_place_z_mm) + delta_rim + extra_margin, 90.0, 255.0))
    carry_z_min_mm = float(np.clip(max(float(CARRY_Z_MM), place_z_mm + 50.0), 150.0, 300.0))
    return place_z_mm, carry_z_min_mm


def _solve_reachable_carry_z(
    target_xy: tuple[float, float],
    desired_carry_z: float,
    min_carry_z: float,
    seed: np.ndarray,
    *,
    gripper: float,
    roll: float = -4.7,
) -> tuple[np.ndarray, float, float]:
    """Solve URDF IK at ``desired_carry_z``, stepping down toward ``min_carry_z`` if needed for reach."""
    bx, by = float(target_xy[0]), float(target_xy[1])
    z_hi = float(desired_carry_z)
    z_lo = min(z_hi, float(min_carry_z))
    n_steps = max(1, int(math.ceil((z_hi - z_lo) / 10.0)) + 1)
    zs = [max(z_lo, z_hi - 10.0 * k) for k in range(n_steps)]
    best: tuple[np.ndarray, float, float] | None = None
    for z in zs:
        q, err = solve_to_target((bx, by, z), seed, gripper=gripper, roll=roll)
        cand = (q, float(err), float(z))
        if best is None or cand[1] < best[1]:
            best = cand
        if float(err) <= 12.0:
            return cand
    assert best is not None
    return best


def plan_real_urdf_pnp_trajectory(
    cube_xy_mm: tuple[float, float],
    bowl_xy_mm: tuple[float, float],
    *,
    stand_h_mm: float = 0.0,
    yaw_deg: float = 0.0,
    home_qpos: np.ndarray | None = None,
    grasp_z_mm: float | None = None,
    place_z_mm: float | None = None,
    carry_z_mm: float | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Plan an elbow-up real-hardware trajectory using ``so101.ik_pick.solve_to_target``."""
    if home_qpos is not None:
        home = np.asarray(home_qpos, dtype=np.float32).reshape(6).copy()
    else:
        loaded = load_home_qpos(project_root())
        home = (
            np.asarray(loaded, dtype=np.float32).reshape(6).copy()
            if loaded is not None
            else np.array([-2.725, -104.220, 13.978, 106.681, -4.703, GRIPPER_OPEN], dtype=np.float32)
        )
    home[5] = float(GRIPPER_OPEN)

    gx, gy = float(cube_xy_mm[0]), float(cube_xy_mm[1])
    bx, by = float(bowl_xy_mm[0]), float(bowl_xy_mm[1])
    grasp_z = (float(GRASP_Z_MM) if grasp_z_mm is None else float(grasp_z_mm)) + max(0.0, float(stand_h_mm))
    hover_z = max(float(HOVER_Z_MM), grasp_z + 80.0)
    base_lift_z = max(float(LIFT_Z_MM), grasp_z + 90.0)
    place_z = float(PLACE_Z_MM) if place_z_mm is None else float(place_z_mm)
    desired_carry_z = (
        max(float(CARRY_Z_MM), base_lift_z, place_z + 50.0)
        if carry_z_mm is None
        else max(float(carry_z_mm), base_lift_z, place_z + 25.0)
    )
    min_carry_z = max(float(CARRY_Z_MM), place_z + 20.0)
    roll = float(np.clip(-4.7 + float(yaw_deg), -40.0, 40.0))

    solved: list[tuple[str, np.ndarray, float]] = []
    q_hover, e_hov = solve_to_target((gx, gy, hover_z), home, gripper=GRIPPER_OPEN, roll=roll)
    solved.append(("hover", q_hover, e_hov))
    q_grasp, e_grasp = solve_to_target((gx, gy, grasp_z), q_hover, gripper=GRIPPER_OPEN, roll=roll)
    solved.append(("grasp", q_grasp, e_grasp))
    q_close = q_grasp.copy()
    q_close[5] = float(GRIPPER_CLOSE)
    q_lift, e_lift, resolved_lift_z = _solve_reachable_carry_z(
        (gx, gy),
        desired_carry_z,
        base_lift_z,
        q_close,
        gripper=GRIPPER_CLOSE,
        roll=roll,
    )
    solved.append(("lift", q_lift, e_lift))
    q_carry, e_carry, resolved_carry_z = _solve_reachable_carry_z(
        (bx, by),
        max(desired_carry_z, resolved_lift_z),
        min_carry_z,
        q_lift,
        gripper=GRIPPER_CLOSE,
        roll=-4.7,
    )
    solved.append(("carry", q_carry, e_carry))
    q_place, e_place = solve_to_target((bx, by, place_z), q_carry, gripper=GRIPPER_CLOSE, roll=-4.7)
    solved.append(("place", q_place, e_place))
    q_open = q_place.copy()
    q_open[5] = float(GRIPPER_OPEN)
    q_retreat, e_ret = solve_to_target((bx, by, resolved_carry_z), q_open, gripper=GRIPPER_OPEN, roll=-4.7)
    solved.append(("retreat", q_retreat, e_ret))

    for lbl, _q, err in solved:
        if float(err) > 18.0:
            raise RuntimeError(f"URDF IK {lbl} unreachable: err={err:.1f} mm")

    wps: list[tuple[np.ndarray, int]] = [
        (home, 1),
        (q_hover, 28),
        (q_grasp, 22),
        (q_close, 16),
        (q_close, 8),
        (q_lift, 22),
        (q_carry, 28),
        (q_place, 18),
        (q_open, 14),
        (q_retreat, 18),
        (home, 26),
    ]
    raw_traj = _interp_waypoints(wps)
    cal_limits = joint_limits_from_calibration(load_follower_calibration())
    traj = [
        clamp_qpos(cmd, cal_limits).astype(np.float32) if cal_limits is not None else cmd.astype(np.float32)
        for cmd in raw_traj
    ]
    arr = np.asarray(traj, dtype=np.float32)
    max_step = float(np.max(np.abs(np.diff(arr[:, :5], axis=0))))
    grasp_step_idx = 28 + 22 - 1
    close_step_idx = grasp_step_idx + 16 + 8
    lift_step_idx = close_step_idx + 22
    metrics: dict[str, Any] = {
        "planner": "urdf",
        "grasp_z_mm": round(grasp_z, 1),
        "lift_z_mm": round(resolved_lift_z, 1),
        "place_z_mm": round(place_z, 1),
        "carry_z_mm": round(resolved_carry_z, 1),
        "max_ik_err_mm": round(float(max(e for _, _, e in solved)), 2),
        "n_steps": len(traj),
        "max_step_deg": round(max_step, 2),
        "grasp_step_idx": int(grasp_step_idx),
        "close_step_idx": int(close_step_idx),
        "lift_step_idx": int(lift_step_idx),
        "cube_xyz_m": [round(gx / 1000.0, 4), round(gy / 1000.0, 4), round(grasp_z / 1000.0, 4)],
        "bowl_xy_m": [round(bx / 1000.0, 4), round(by / 1000.0, 4)],
        "bowl_contacts": 0,
        "table_contacts": 0,
        "min_d405_clear_mm": None,
    }
    return traj, metrics


def save_detection_overlay(
    rgb: np.ndarray,
    det: VlmPickPlaceDetection,
    pick_xyz_m: np.ndarray,
    bowl_xyz_m: np.ndarray,
    out_path: str | Path,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save overhead RGB image annotated with VLM picks, 3D coords, and collision status."""
    bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    pu = (int(round(det.pick_uv[0])), int(round(det.pick_uv[1])))
    lu = (int(round(det.place_uv[0])), int(round(det.place_uv[1])))

    cv2.drawMarker(bgr, pu, (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=22, thickness=2)
    cv2.circle(bgr, pu, 14, (0, 255, 0), 2)
    cv2.putText(
        bgr,
        f"PICK {det.pick_label} ({pick_xyz_m[0]*100:.1f},{pick_xyz_m[1]*100:.1f})cm",
        (max(8, pu[0] - 80), max(46, pu[1] - 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2,
    )

    cv2.drawMarker(bgr, lu, (255, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=22, thickness=2)
    cv2.circle(bgr, lu, 28, (255, 255, 0), 2)
    cv2.putText(
        bgr,
        f"PLACE {det.place_label} ({bowl_xyz_m[0]*100:.1f},{bowl_xyz_m[1]*100:.1f})cm",
        (max(8, lu[0] - 85), max(46, lu[1] - 34)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 0),
        2,
    )

    banner = f"agy[{det.model}] {det.duration_s:.2f}s"
    if metrics:
        if metrics.get("planner") == "urdf":
            banner += (
                f" | urdf steps={metrics.get('n_steps')} "
                f"ik_err={metrics.get('max_ik_err_mm')}mm "
                f"max_step={metrics.get('max_step_deg')}deg"
            )
        else:
            banner += (
                f" | steps={metrics.get('n_steps')} bowl_hits={metrics.get('bowl_contacts')} "
                f"table_hits={metrics.get('table_contacts')} d405_clr={metrics.get('min_d405_clear_mm')}mm"
            )
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(bgr, banner, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 240, 240), 1)

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), bgr)
    return dst


def _capture_live_cameras(
    names: tuple[str, ...] = ("overhead", "base", "wrist"),
    timeout_s: float = 8.0,
) -> dict[str, dict[str, np.ndarray | None]]:
    """Capture latest RGB and scaled depth (if available) for live ZMQ cameras."""
    from so101.zmq_rgbd import LatestZMQRGBD, apply_depth_unit_scale

    cams = load_cameras()
    over_cfg = next((c for c in cams if c.name == "overhead"), cams[0])
    rgbd = LatestZMQRGBD(over_cfg.zmq_host, over_cfg.zmq_port)
    try:
        out: dict[str, dict[str, np.ndarray | None]] = {
            n: {"rgb": None, "depth": None} for n in names
        }
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            for n in names:
                if out[n]["rgb"] is None:
                    rgb = rgbd.latest_rgb(n)
                    if rgb is not None:
                        out[n]["rgb"] = rgb.copy()
                if out[n]["depth"] is None:
                    d = rgbd.latest_depth(n)
                    if d is not None:
                        out[n]["depth"] = apply_depth_unit_scale(d).copy()
            if out.get("overhead", {}).get("rgb") is not None and all(
                out[n]["rgb"] is not None for n in names
            ):
                break
            if out.get("overhead", {}).get("rgb") is not None and time.monotonic() > deadline - float(timeout_s) + 1.5:
                # Don't block forever if one auxiliary camera is offline.
                break
            time.sleep(0.05)
        if out.get("overhead", {}).get("rgb") is None:
            raise RuntimeError(f"Timed out waiting for overhead ZMQ frame on {over_cfg.zmq_host}:{over_cfg.zmq_port}")
        return out
    finally:
        rgbd.close()


def _capture_live_overhead() -> np.ndarray:
    cams = _capture_live_cameras(names=("overhead",))
    rgb = cams["overhead"]["rgb"]
    assert rgb is not None
    return rgb


def _estimate_multicam_projections(
    uv_map: dict[str, tuple[float, float]],
    width: int = 640,
    height: int = 480,
) -> dict[str, dict[str, Any]]:
    """Project overhead object pixels into ``base`` (with stereo z-table) and rest ``wrist_cam`` in one pass."""
    import mujoco

    if not uv_map:
        return {}
    z_grid = np.arange(0.0, 261.0, 10.0, dtype=np.float64)
    out: dict[str, dict[str, Any]] = {}
    world = build_calibrated_world(stand_h_m=0.0)
    try:
        world.set_arm(REST_Q)
        mujoco.mj_forward(world.model, world.data)
        w_cid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        w_pos = np.asarray(world.data.cam_xpos[w_cid], dtype=np.float64) if w_cid >= 0 else None
        w_mat = np.asarray(world.data.cam_xmat[w_cid], dtype=np.float64).reshape(3, 3) if w_cid >= 0 else None

        for key, uv in uv_map.items():
            u_in, v_in = float(uv[0]), float(uv[1])
            p0 = pixel_uv_to_world_xyz(world, "overhead", u_in, v_in, target_z_m=0.0, width=width, height=height)
            uv0 = _project(world, "base", p0, width, height)
            p50 = pixel_uv_to_world_xyz(world, "overhead", u_in, v_in, target_z_m=0.050, width=width, height=height)
            uv50 = _project(world, "base", p50, width, height)
            base_dv_dz: float | None = None
            if uv0 is not None and uv50 is not None:
                cand_dv = (float(uv0[1]) - float(uv50[1])) / 50.0
                if cand_dv > 0.1:
                    base_dv_dz = float(cand_dv)

            vs: list[float] = []
            zs: list[float] = []
            for z_mm in z_grid:
                pz = pixel_uv_to_world_xyz(
                    world, "overhead", u_in, v_in, target_z_m=float(z_mm) / 1000.0, width=width, height=height
                )
                uvb = _project(world, "base", pz, width, height)
                if uvb is not None:
                    vs.append(float(uvb[1]))
                    zs.append(float(z_mm))

            stereo_z_fn = None
            if len(vs) >= 2:
                v_arr = np.asarray(vs, dtype=np.float64)
                z_arr = np.asarray(zs, dtype=np.float64)
                # v decreases as z increases; negate v so -v increases strictly for np.interp.
                order = np.argsort(-v_arr)
                nv_sorted = -v_arr[order]
                z_sorted = z_arr[order]

                def _stereo_z(y1_px: float, _nv: np.ndarray = nv_sorted, _zs: np.ndarray = z_sorted) -> float:
                    return float(np.interp(-float(y1_px), _nv, _zs))

                stereo_z_fn = _stereo_z

            p40 = pixel_uv_to_world_xyz(world, "overhead", u_in, v_in, target_z_m=0.040, width=width, height=height)
            uvw = _project(world, "wrist_cam", p40, width, height) if w_cid >= 0 else None
            wrist_d_mm: float | None = None
            if w_pos is not None and w_mat is not None:
                wrist_d_mm = float(-np.dot(p40 - w_pos, w_mat[:, 2]) * 1000.0)

            out[key] = {
                "base_u": None if uv0 is None else float(uv0[0]),
                "base_v_table": None if uv0 is None else float(uv0[1]),
                "base_dv_dz": base_dv_dz,
                "wrist_u": None if uvw is None else float(uvw[0]),
                "wrist_v": None if uvw is None else float(uvw[1]),
                "wrist_d_mm": wrist_d_mm,
                "stereo_z_fn": stereo_z_fn,
            }
        return out
    finally:
        world.close()


def _estimate_base_projection_params(
    overhead_uv: tuple[float, float],
    width: int = 640,
    height: int = 480,
) -> tuple[float, float, float] | None:
    """Project an overhead table pixel into the calibrated ``base`` camera to get ``(u0, v0, dv_dz)``."""
    info = _estimate_multicam_projections({"pt": overhead_uv}, width=width, height=height).get("pt", {})
    u0 = info.get("base_u")
    v0 = info.get("base_v_table")
    dv = info.get("base_dv_dz")
    if u0 is None or v0 is None or dv is None:
        return None
    return float(u0), float(v0), float(dv)


def _compensate_overhead_parallax_uv(
    uv: tuple[float, float],
    stand_mm: float,
    width: int = 640,
    height: int = 480,
    cam_height_mm: float = 795.0,
) -> tuple[float, float]:
    """Scale overhead target pixel inward toward optical center for raised objects."""
    if float(stand_mm) <= 0.0:
        return float(uv[0]), float(uv[1])
    cx0 = 0.5 * float(width)
    cy0 = 0.5 * float(height)
    denom = max(100.0, float(cam_height_mm) - 15.0)
    scale = float(np.clip((denom - float(stand_mm)) / denom, 0.7, 1.0))
    return (
        cx0 + (float(uv[0]) - cx0) * scale,
        cy0 + (float(uv[1]) - cy0) * scale,
    )


def _save_multicam_vlm_sheet(
    out_path: str | Path,
    *,
    overhead_bgr: np.ndarray,
    base_rgb: np.ndarray | None = None,
    base_est: Any = None,
    base_v_table: float | None = None,
    container_est: Any = None,
    wrist_hover_rgb: np.ndarray | None = None,
    wrist_obs: Any = None,
    wrist_lift_rgb: np.ndarray | None = None,
    wrist_held: dict[str, Any] | None = None,
) -> Path:
    """Save a 2x2 debug sheet covering Overhead, Base elevation, Wrist hover, and Wrist lift."""
    def _rgb_panel(rgb: np.ndarray | None, fallback_text: str) -> np.ndarray:
        if rgb is None:
            pan = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(pan, fallback_text, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
            return pan
        return cv2.resize(cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR), (640, 480))

    p_over = cv2.resize(np.asarray(overhead_bgr, dtype=np.uint8), (640, 480))
    cv2.putText(p_over, "OVERHEAD VLM", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    p_base = _rgb_panel(base_rgb, "BASE (no frame)")
    if base_v_table is not None and base_rgb is not None:
        vy = int(round(base_v_table))
        if 0 <= vy < 480:
            cv2.line(p_base, (0, vy), (639, vy), (0, 255, 255), 1)
    if base_est is not None and getattr(base_est, "bbox_xyxy", None) is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in base_est.bbox_xyxy]
        cv2.rectangle(p_base, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if (
        container_est is not None
        and getattr(container_est, "bbox_xyxy", None) is not None
        and str(getattr(container_est, "source", "")).startswith("base")
    ):
        cx1, cy1, cx2, cy2 = [int(round(v)) for v in container_est.bbox_xyxy]
        cv2.rectangle(p_base, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)
    rim_tag = (
        f" rim={container_est.rim_height_mm:.0f}mm"
        if container_est is not None and getattr(container_est, "detected", False)
        else ""
    )
    if base_est is not None and getattr(base_est, "bbox_xyxy", None) is not None:
        cv2.putText(
            p_base,
            f"BASE stand={base_est.stand_mm:.1f}mm{rim_tag} ({base_est.duration_s:.2f}s)",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 0),
            2,
        )
    else:
        lbl = f"BASE stand={getattr(base_est, 'stand_mm', 0.0):.1f}mm{rim_tag}" if (base_est is not None or rim_tag) else "BASE VLM"
        cv2.putText(p_base, lbl, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 220, 255), 2)

    p_whov = _rgb_panel(wrist_hover_rgb, "WRIST HOVER (dry-run)")
    if wrist_obs is not None and getattr(wrist_obs, "bbox_xyxy", None) is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in wrist_obs.bbox_xyxy]
        cv2.rectangle(p_whov, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            p_whov,
            f"WRIST HOVER lat={wrist_obs.lat_err_mm:+.1f}mm stand={wrist_obs.stand_mm}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
    elif wrist_hover_rgb is not None:
        cv2.putText(p_whov, "WRIST HOVER", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    p_wlift = _rgb_panel(wrist_lift_rgb, "WRIST LIFT (dry-run)")
    if wrist_held is not None:
        if wrist_held.get("bbox_xyxy") is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in wrist_held["bbox_xyxy"]]
            cv2.rectangle(p_wlift, (x1, y1), (x2, y2), (0, 255, 0) if wrist_held.get("held") else (0, 0, 255), 2)
        cv2.putText(
            p_wlift,
            f"WRIST LIFT held={wrist_held.get('held')}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0) if wrist_held.get("held") else (0, 0, 255),
            2,
        )

    top = np.concatenate([p_over, p_base], axis=1)
    bot = np.concatenate([p_whov, p_wlift], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), grid)
    return dst


def _move_smooth(
    follower: Any,
    q_from: np.ndarray,
    q_to: np.ndarray,
    steps: int = 25,
    fps: float = 10.0,
    on_step: Callable[[np.ndarray], None] | None = None,
) -> None:
    dt = 1.0 / max(float(fps), 1.0)
    for i in range(1, steps + 1):
        t0 = time.perf_counter()
        a = i / float(steps)
        cmd = ((1.0 - a) * q_from + a * q_to).astype(np.float32)
        if on_step is not None:
            on_step(cmd)
        follower.send_action(action_dict_from_qpos(cmd))
        rem = dt - (time.perf_counter() - t0)
        if rem > 0:
            time.sleep(rem)


def _save_grasp_debug_sheet(
    captures: list[tuple[str, np.ndarray | None, np.ndarray | None]],
    out_path: str | Path,
) -> Path | None:
    """Save 2x2 contact sheet of live (overhead | wrist) at open_grasp and closed_grasp."""
    if not captures:
        return None
    rows: list[np.ndarray] = []
    for label, over_rgb, wrist_rgb in captures:
        o_bgr = (
            cv2.cvtColor(np.asarray(over_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            if over_rgb is not None
            else np.zeros((480, 640, 3), dtype=np.uint8)
        )
        w_bgr = (
            cv2.cvtColor(np.asarray(wrist_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            if wrist_rgb is not None
            else np.zeros((480, 640, 3), dtype=np.uint8)
        )
        o_bgr = cv2.resize(o_bgr, (640, 480))
        w_bgr = cv2.resize(w_bgr, (640, 480))
        cv2.putText(o_bgr, f"{label} OVERHEAD", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        cv2.putText(w_bgr, f"{label} WRIST", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        rows.append(np.concatenate([o_bgr, w_bgr], axis=1))
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), np.concatenate(rows, axis=0))
    return dst


def execute_trajectory_on_follower(
    traj: list[np.ndarray],
    *,
    fps: float = 10.0,
    capture_indices: dict[str, int] | None = None,
    debug_out_path: str | Path | None = None,
) -> None:
    """Connect to the follower arm and smoothly execute a planned trajectory at ``fps`` Hz."""
    install_shutdown_interrupt()
    ports = load_ports()
    follower = make_follower(ports, camera=None, with_cameras=False)
    try:
        follower.connect(calibrate=False)
    except TypeError:
        follower.connect()

    rgbd = None
    step_labels: dict[int, list[str]] = {}
    if capture_indices and debug_out_path:
        from so101.zmq_rgbd import LatestZMQRGBD

        cams = load_cameras()
        over_cfg = next((c for c in cams if c.name == "overhead"), cams[0])
        rgbd = LatestZMQRGBD(over_cfg.zmq_host, over_cfg.zmq_port)
        for lbl, idx in capture_indices.items():
            step_labels.setdefault(int(idx), []).append(str(lbl))

    dt = 1.0 / max(float(fps), 1.0)
    captures: list[tuple[str, np.ndarray | None, np.ndarray | None]] = []
    try:
        q_cur = read_follower_qpos(follower)
        _move_smooth(follower, q_cur, traj[0], steps=25, fps=fps)
        for step_i, cmd in enumerate(traj):
            t0 = time.perf_counter()
            follower.send_action(action_dict_from_qpos(cmd))
            if rgbd is not None and step_i in step_labels:
                time.sleep(0.25)
                over_f = rgbd.latest_rgb("overhead")
                wrist_f = rgbd.latest_rgb("wrist")
                for lbl in step_labels[step_i]:
                    captures.append(
                        (
                            lbl,
                            None if over_f is None else over_f.copy(),
                            None if wrist_f is None else wrist_f.copy(),
                        )
                    )
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        if captures and debug_out_path:
            saved_dbg = _save_grasp_debug_sheet(captures, debug_out_path)
            if saved_dbg is not None:
                print(f"[agy_vlm_ik] grasp debug sheet saved: {saved_dbg}", flush=True)
    finally:
        if rgbd is not None:
            rgbd.close()
        try:
            safe_power_down(follower, resolve_rest_qpos(project_root(), REST_Q), sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[agy_vlm_ik] disconnect: {exc}", flush=True)


def _open_or_create_vlm_dataset(
    dataset_dir: str | Path,
    *,
    fps: float = 10.0,
    task: str = "Place the Rubik's cube in the bowl",
) -> Any:
    """Load an existing multi-camera SO101Dataset or create a fresh one for autonomous VLM+IK recording."""
    from so101.dataset import DatasetMeta, JOINT_NAMES, SO101Dataset

    root = Path(dataset_dir)
    if (root / "meta.json").is_file():
        return SO101Dataset(root)
    meta = DatasetMeta(
        name=root.name,
        fps=max(1, int(round(float(fps)))),
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_width=640,
        camera_height=480,
        task=str(task),
        episode_count=0,
        camera_names=("wrist", "overhead", "base"),
        use_depth=True,
        depth_camera_name="wrist",
        depth_camera_names=("wrist", "base"),
    )
    return SO101Dataset.create(root, meta)


def _sample_free_table_xy_mm(
    obstacles_xy_mm: list[tuple[float, float, float]],
    *,
    seed: int | None = None,
) -> tuple[float, float]:
    """Sample a safe free table coordinate (mm) clearing the bowl and other tabletop props."""
    rng = np.random.default_rng(seed)
    x_lo, x_hi = 215.0, 310.0
    y_lo, y_hi = -105.0, 135.0
    for _ in range(60):
        cx = float(rng.uniform(x_lo, x_hi))
        cy = float(rng.uniform(y_lo, y_hi))
        if all(math.hypot(cx - ox, cy - oy) >= r for ox, oy, r in obstacles_xy_mm):
            return cx, cy
    best_xy = (260.0, 80.0)
    best_score = -1e9
    for gx in np.linspace(x_lo, x_hi, 12):
        for gy in np.linspace(y_lo, y_hi, 14):
            score = min((math.hypot(float(gx) - ox, float(gy) - oy) - r for ox, oy, r in obstacles_xy_mm), default=100.0)
            if score > best_score:
                best_score = score
                best_xy = (float(gx), float(gy))
    return best_xy


def execute_multicam_urdf_pnp(
    *,
    gx_mm: float,
    gy_mm: float,
    bx_mm: float,
    by_mm: float,
    base_grasp_z_mm: float,
    place_z_mm: float,
    carry_z_mm: float | None = None,
    yaw_deg: float,
    stand_mm_init: float,
    auto_stand: bool,
    vlm_backend: str,
    pick_phrase: str,
    florence_pointer: Any,
    base_est: Any = None,
    container_est: Any = None,
    fps: float = 10.0,
    overhead_overlay_bgr: np.ndarray | None = None,
    base_rgb_init: np.ndarray | None = None,
    base_v_table: float | None = None,
    debug_out_path: str | Path | None = "outputs/agy_vlm/latest_grasp_debug.jpg",
    multicam_out_path: str | Path | None = "outputs/agy_vlm/latest_multicam_vlm.jpg",
    episode_writer: Any = None,
    gripper_close_cmd: float = GRIPPER_CLOSE,
    hover_min_z_mm: float | None = None,
    lift_min_z_mm: float | None = None,
) -> dict[str, Any]:
    """Execute URDF pick-and-place with live wrist VLM+depth hover feedback, held check, and optional EpisodeWriter."""
    from so101.zmq_rgbd import LatestZMQRGBD, apply_depth_unit_scale

    install_shutdown_interrupt()
    ports = load_ports()
    cams = load_cameras()
    over_cfg = next((c for c in cams if c.name == "overhead"), cams[0])
    rgbd = LatestZMQRGBD(over_cfg.zmq_host, over_cfg.zmq_port)
    follower = make_follower(ports, camera=None, with_cameras=False)

    loaded = load_home_qpos(project_root())
    home = (
        np.asarray(loaded, dtype=np.float32).reshape(6).copy()
        if loaded is not None
        else np.array([-2.725, -104.220, 13.978, 106.681, -4.703, GRIPPER_OPEN], dtype=np.float32)
    )
    home[5] = float(GRIPPER_OPEN)
    cal_limits = joint_limits_from_calibration(load_follower_calibration())
    roll = float(np.clip(-4.7 + float(yaw_deg), -40.0, 40.0))

    def _clamp(q: np.ndarray) -> np.ndarray:
        return clamp_qpos(q, cal_limits).astype(np.float32) if cal_limits is not None else q.astype(np.float32)

    gx, gy = float(gx_mm), float(gy_mm)
    bx, by = float(bx_mm), float(by_mm)
    close_cmd = float(gripper_close_cmd)
    hover_floor = 0.0 if hover_min_z_mm is None else float(hover_min_z_mm)
    lift_floor = 0.0 if lift_min_z_mm is None else float(lift_min_z_mm)
    hover_z_init = max(float(HOVER_Z_MM), float(base_grasp_z_mm) + float(stand_mm_init) + 80.0, hover_floor)
    dt = 1.0 / max(float(fps), 1.0)

    wrist_hover_rgb: np.ndarray | None = None
    wrist_obs: Any = None
    wrist_lift_rgb: np.ndarray | None = None
    wrist_held: dict[str, Any] | None = None
    captures: list[tuple[str, np.ndarray | None, np.ndarray | None]] = []

    rec_imgs: dict[str, np.ndarray] = {}
    rec_depths: dict[str, np.ndarray] = {}
    rec_t0: float | None = None

    def _fit_rgb(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] == 480 and arr.shape[1] == 640:
            return np.asarray(arr, dtype=np.uint8)
        return cv2.resize(np.asarray(arr, dtype=np.uint8), (640, 480))

    def _fit_depth(arr: np.ndarray) -> np.ndarray:
        scaled = apply_depth_unit_scale(arr)
        if scaled.shape[0] == 480 and scaled.shape[1] == 640:
            return np.asarray(scaled, dtype=np.uint16)
        return cv2.resize(np.asarray(scaled, dtype=np.uint16), (640, 480), interpolation=cv2.INTER_NEAREST)

    def _record_step(cmd: np.ndarray) -> None:
        nonlocal rec_t0
        if episode_writer is None:
            return
        now = time.monotonic()
        if rec_t0 is None:
            rec_t0 = now
        q_state = read_follower_qpos(follower).astype(np.float32)
        for cname in ("wrist", "overhead", "base"):
            fr = rgbd.latest_rgb(cname)
            if fr is not None:
                rec_imgs[cname] = _fit_rgb(fr)
            elif cname not in rec_imgs:
                rec_imgs[cname] = np.zeros((480, 640, 3), dtype=np.uint8)
        for dname in ("wrist", "base"):
            dp = rgbd.latest_depth(dname)
            if dp is not None:
                rec_depths[dname] = _fit_depth(dp)
            elif dname not in rec_depths:
                rec_depths[dname] = np.zeros((480, 640), dtype=np.uint16)
        episode_writer.add_frame(
            state=q_state,
            action=np.asarray(cmd, dtype=np.float32),
            timestamp=now - rec_t0,
            images=rec_imgs,
            depths=rec_depths,
        )

    try:
        follower.connect(calibrate=False)
        if episode_writer is not None:
            seed_deadline = time.monotonic() + 1.5
            while time.monotonic() < seed_deadline:
                for cname in ("wrist", "overhead", "base"):
                    if cname not in rec_imgs:
                        fr = rgbd.latest_rgb(cname)
                        if fr is not None:
                            rec_imgs[cname] = _fit_rgb(fr)
                for dname in ("wrist", "base"):
                    if dname not in rec_depths:
                        dp = rgbd.latest_depth(dname)
                        if dp is not None:
                            rec_depths[dname] = _fit_depth(dp)
                if len(rec_imgs) == 3 and len(rec_depths) == 2:
                    break
                time.sleep(0.04)

        q_cur = read_follower_qpos(follower).astype(np.float32)
        _move_smooth(follower, q_cur, home, steps=25, fps=fps)

        q_hover, e_hov = solve_to_target((gx, gy, hover_z_init), home, gripper=GRIPPER_OPEN, roll=roll)
        if float(e_hov) > 18.0:
            raise RuntimeError(f"URDF IK hover unreachable: err={e_hov:.1f} mm")
        q_hover = _clamp(q_hover)
        _move_smooth(follower, home, q_hover, steps=28, fps=fps, on_step=_record_step)
        time.sleep(0.35)

        w_rgb = rgbd.latest_rgb("wrist")
        w_depth_raw = rgbd.latest_depth("wrist")
        w_depth = None if w_depth_raw is None else apply_depth_unit_scale(w_depth_raw)
        if w_rgb is not None:
            wrist_hover_rgb = w_rgb.copy()
            gap_x = _finger_gap_x(cv2.cvtColor(wrist_hover_rgb, cv2.COLOR_RGB2BGR))
            if vlm_backend == "florence":
                from so101.local_pointer import inspect_wrist_hover_local

                wrist_obs = inspect_wrist_hover_local(
                    wrist_hover_rgb,
                    w_depth,
                    pick_phrase=pick_phrase,
                    pointer=florence_pointer,
                    gap_x_px=gap_x,
                )
                print(f"[agy_vlm_ik] wrist_hover: {wrist_obs.reason}", flush=True)

        if auto_stand:
            if base_est is not None and getattr(base_est, "detected", False):
                if (
                    wrist_obs is not None
                    and wrist_obs.stand_mm is not None
                    and abs(float(wrist_obs.stand_mm) - float(base_est.stand_mm)) <= 15.0
                ):
                    raw_stand = 0.5 * (float(base_est.stand_mm) + float(wrist_obs.stand_mm))
                    stand_mm_final = 0.0 if raw_stand < 8.0 else float(raw_stand)
                else:
                    stand_mm_final = float(base_est.stand_mm)
            elif wrist_obs is not None and wrist_obs.stand_mm is not None:
                stand_mm_final = float(wrist_obs.stand_mm)
            else:
                stand_mm_final = float(stand_mm_init)
        else:
            stand_mm_final = float(stand_mm_init)

        box_margin_mm = 2.0 if stand_mm_final >= 10.0 else 0.0
        grasp_z = float(base_grasp_z_mm) + stand_mm_final + box_margin_mm
        hover_z_final = max(float(HOVER_Z_MM), grasp_z + 80.0, hover_floor)
        base_lift_z = max(float(LIFT_Z_MM), grasp_z + 90.0, lift_floor)
        min_carry_z = max(float(CARRY_Z_MM), float(place_z_mm) + 20.0)
        desired_carry_z = (
            max(min_carry_z, base_lift_z, float(place_z_mm) + 50.0)
            if carry_z_mm is None
            else max(float(carry_z_mm), base_lift_z, float(place_z_mm) + 25.0)
        )

        if wrist_obs is not None and wrist_obs.detected and 4.0 <= abs(float(wrist_obs.lat_err_mm)) <= 25.0:
            step_l = float(np.clip(-float(wrist_obs.lat_err_mm), -12.0, 12.0))
            lat_xy = _jaw_lateral_xy(q_hover)
            cand_gx = gx + step_l * float(lat_xy[0])
            cand_gy = gy + step_l * float(lat_xy[1])
            q_hover_adj, e_adj = solve_to_target((cand_gx, cand_gy, hover_z_final), q_hover, gripper=GRIPPER_OPEN, roll=roll)
            if float(e_adj) < 6.0:
                q_hover_adj = _clamp(q_hover_adj)
                _move_smooth(follower, q_hover, q_hover_adj, steps=12, fps=fps, on_step=_record_step)
                q_hover = q_hover_adj
                gx, gy = cand_gx, cand_gy
                print(
                    f"[agy_vlm_ik] wrist micro-center step={step_l:+.1f}mm -> xy=({gx:.1f},{gy:.1f})mm",
                    flush=True,
                )

        q_grasp, e_g = solve_to_target((gx, gy, grasp_z), q_hover, gripper=GRIPPER_OPEN, roll=roll)
        q_close = q_grasp.copy()
        q_close[5] = close_cmd
        q_lift, e_l, resolved_lift_z = _solve_reachable_carry_z(
            (gx, gy),
            desired_carry_z,
            base_lift_z,
            q_close,
            gripper=close_cmd,
            roll=roll,
        )
        q_carry, e_c, resolved_carry_z = _solve_reachable_carry_z(
            (bx, by),
            max(desired_carry_z, resolved_lift_z),
            min_carry_z,
            q_lift,
            gripper=close_cmd,
            roll=-4.7,
        )
        q_place, e_p = solve_to_target((bx, by, float(place_z_mm)), q_carry, gripper=close_cmd, roll=-4.7)
        q_open = q_place.copy()
        q_open[5] = float(GRIPPER_OPEN)
        q_retreat, e_r = solve_to_target((bx, by, resolved_carry_z), q_open, gripper=GRIPPER_OPEN, roll=-4.7)
        for lbl, err in (("grasp", e_g), ("lift", e_l), ("carry", e_c), ("place", e_p), ("retreat", e_r)):
            if float(err) > 18.0:
                raise RuntimeError(f"URDF IK {lbl} unreachable: err={err:.1f} mm")

        print(
            f"[agy_vlm_ik] multicam URDF: stand_init={stand_mm_init:.1f}mm -> stand_final={stand_mm_final:.1f}mm "
            f"grasp_z={grasp_z:.1f}mm lift_z={resolved_lift_z:.1f}mm place_z={float(place_z_mm):.1f}mm carry_z={resolved_carry_z:.1f}mm (margin={box_margin_mm:.1f}mm)",
            flush=True,
        )

        # Descend, close, lift
        pre_lift_traj = [_clamp(c) for c in _interp_waypoints([(q_hover, 1), (q_grasp, 22), (q_close, 16), (q_close, 8), (q_lift, 22)])]
        cap_map = {
            min(21, len(pre_lift_traj) - 1): "open_grasp",
            min(45, len(pre_lift_traj) - 1): "closed_grasp",
            len(pre_lift_traj) - 1: "lift",
        }
        for idx, cmd in enumerate(pre_lift_traj):
            t0 = time.perf_counter()
            _record_step(cmd)
            follower.send_action(action_dict_from_qpos(cmd))
            if idx in cap_map:
                time.sleep(0.06)
                over_f = rgbd.latest_rgb("overhead")
                wrist_f = rgbd.latest_rgb("wrist")
                captures.append(
                    (
                        cap_map[idx],
                        None if over_f is None else over_f.copy(),
                        None if wrist_f is None else wrist_f.copy(),
                    )
                )
                if cap_map[idx] == "lift" and wrist_f is not None:
                    wrist_lift_rgb = wrist_f.copy()
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

        if wrist_lift_rgb is not None and vlm_backend == "florence":
            from so101.local_pointer import check_wrist_held_local

            gap_x_lift = _finger_gap_x(cv2.cvtColor(wrist_lift_rgb, cv2.COLOR_RGB2BGR))
            wrist_held = check_wrist_held_local(
                wrist_lift_rgb,
                pick_phrase=pick_phrase,
                pointer=florence_pointer,
                gap_x_px=gap_x_lift,
            )
            print(f"[agy_vlm_ik] wrist_held: {wrist_held['reason']}", flush=True)

        # Carry, place, open, retreat, home
        post_lift_traj = [_clamp(c) for c in _interp_waypoints([(q_lift, 1), (q_carry, 28), (q_place, 18), (q_open, 14), (q_retreat, 18), (home, 26)])]
        for cmd in post_lift_traj:
            t0 = time.perf_counter()
            _record_step(cmd)
            follower.send_action(action_dict_from_qpos(cmd))
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)

        if captures and debug_out_path:
            saved_dbg = _save_grasp_debug_sheet(captures, debug_out_path)
            if saved_dbg is not None:
                print(f"[agy_vlm_ik] grasp debug sheet saved: {saved_dbg}", flush=True)
        if multicam_out_path and overhead_overlay_bgr is not None:
            saved_mc = _save_multicam_vlm_sheet(
                multicam_out_path,
                overhead_bgr=overhead_overlay_bgr,
                base_rgb=base_rgb_init,
                base_est=base_est,
                base_v_table=base_v_table,
                container_est=container_est,
                wrist_hover_rgb=wrist_hover_rgb,
                wrist_obs=wrist_obs,
                wrist_lift_rgb=wrist_lift_rgb,
                wrist_held=wrist_held,
            )
            print(f"[agy_vlm_ik] multicam VLM sheet saved: {saved_mc}", flush=True)
        return {
            "wrist_obs": wrist_obs,
            "wrist_held": wrist_held,
            "stand_mm_final": stand_mm_final,
            "grasp_z_mm": round(grasp_z, 1),
            "lift_z_mm": round(resolved_lift_z, 1),
            "recorded_frames": int(episode_writer.num_frames) if episode_writer is not None else 0,
        }
    finally:
        rgbd.close()
        try:
            safe_power_down(follower, resolve_rest_qpos(project_root(), REST_Q), sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[agy_vlm_ik] disconnect: {exc}", flush=True)


def run_once(
    *,
    task: str,
    model: str = "gemini-4-neon-low",
    verify_model: str = "hydrogen-l-tf-low",
    vlm: str = "agy",
    pick_phrase: str = "",
    place_phrase: str = "",
    florence_pointer: Any = None,
    planner: str = "urdf",
    timeout_s: float = 45.0,
    image_path: str = "",
    stand_mm: str = "auto",
    all_cameras: bool = True,
    fps: float = 10.0,
    execute: bool = False,
    verify: bool = False,
    out_overlay: str = "outputs/agy_vlm/latest_detect.jpg",
    agy_bin: str = "",
    record_dataset: str = "",
    record_all: bool = False,
    closed_loop: bool = False,
    max_grasp_retries: int = 2,
) -> dict[str, Any]:
    """Run one cycle of VLM localization (overhead + base + wrist), calibrated projection, IK planning, and optional execution/recording."""
    base_rgb: np.ndarray | None = None
    wrist_rgb_init: np.ndarray | None = None
    wrist_depth_init: np.ndarray | None = None
    if image_path:
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        src_path: str | Path | None = Path(image_path)
    elif all_cameras:
        cams_cap = _capture_live_cameras(("overhead", "base", "wrist"))
        rgb = cams_cap["overhead"]["rgb"]
        assert rgb is not None
        base_rgb = cams_cap["base"]["rgb"]
        wrist_rgb_init = cams_cap["wrist"]["rgb"]
        wrist_depth_init = cams_cap["wrist"]["depth"]
        src_path = None
    else:
        rgb = _capture_live_overhead()
        src_path = None

    vlm_backend = str(vlm or "agy").strip().lower()
    active_florence = florence_pointer
    base_est: Any = None
    container_est: Any = None
    base_v_table: float | None = None
    base_depth_init = cams_cap["base"]["depth"] if ("cams_cap" in locals() and "base" in cams_cap) else None
    eff_pick_phrase = pick_phrase.strip() or "cube"
    eff_place_phrase = place_phrase.strip() or "bowl"
    container_rim_mm = 60.0
    overhead_diam_mm = 120.0
    unbowl_match = re.search(
        r"\b(?:out\s+of|from)\s+(?:the\s+|a\s+|an\s+)?(bowl|cup|mug|wine\s*glass|glass)\b",
        task,
        flags=re.IGNORECASE,
    )
    is_unbowl = unbowl_match is not None
    source_container_phrase = (unbowl_match.group(1).strip() if unbowl_match else "bowl")
    is_table_place = False
    is_surface_place = False
    extra_table_obstacles_uv: list[tuple[float, float, float]] = []
    if vlm_backend == "florence":
        from so101.local_pointer import (
            DEFAULT_FLORENCE_MODEL_ID,
            LocalFlorencePointer,
            _locate_all_with_fallback,
            depth_to_height_map_mm,
            estimate_container_height_local,
            estimate_elevation_from_base_local,
            fit_table_plane_from_depth,
            locate_pick_place_local,
            parse_pick_place_phrases,
        )

        parsed_pick, parsed_place = parse_pick_place_phrases(task)
        eff_pick_phrase = pick_phrase.strip() or parsed_pick
        eff_place_phrase = place_phrase.strip() or parsed_place
        is_table_place = eff_place_phrase.strip().lower() in {"table", "desk", "surface", "tabletop", "mat"}
        _place_low = eff_place_phrase.strip().lower()
        is_surface_place = is_table_place or any(
            tok in _place_low for tok in ("box", "pedestal", "stand", "can", "lid")
        )

        florence_model = (
            DEFAULT_FLORENCE_MODEL_ID
            if (not model or model == "gemini-4-neon-low" or "/" not in model)
            else model
        )
        if active_florence is None:
            active_florence = LocalFlorencePointer(model_id=florence_model)
        locate_place_phrase = source_container_phrase if (is_unbowl and is_table_place) else eff_place_phrase
        det = locate_pick_place_local(
            rgb,
            task=task,
            pick_phrase=eff_pick_phrase,
            place_phrase=locate_place_phrase,
            pointer=active_florence,
            image_path=src_path,
            allow_pick_inside_place=(is_unbowl and is_table_place),
        )
        if det.place_bbox_xyxy is not None:
            px1, py1, px2, py2 = det.place_bbox_xyxy
            overhead_diam_mm = float(np.clip(0.5 * ((px2 - px1) + (py2 - py1)), 55.0, 180.0))
        if is_unbowl and is_table_place:
            for obs_phrase in ("pink box", "cube"):
                for od in _locate_all_with_fallback(active_florence, rgb, obs_phrase):
                    if od.cx_px >= 120.0 and ((od.bbox_xyxy[2] - od.bbox_xyxy[0]) * (od.bbox_xyxy[3] - od.bbox_xyxy[1])) <= 0.12 * rgb.shape[0] * rgb.shape[1]:
                        if math.hypot(od.cx_px - det.place_uv[0], od.cy_px - det.place_uv[1]) > 75.0:
                            extra_table_obstacles_uv.append((float(od.cx_px), float(od.cy_px), 85.0))
        if all_cameras and not (is_unbowl and is_table_place) and (
            base_rgb is not None or wrist_rgb_init is not None or base_depth_init is not None or wrist_depth_init is not None
        ):
            mproj = _estimate_multicam_projections(
                {"pick": det.pick_uv, "place": det.place_uv},
                width=rgb.shape[1],
                height=rgb.shape[0],
            )
            pproj = mproj.get("pick", {})
            cproj = mproj.get("place", {})
            base_v_table = pproj.get("base_v_table")
            base_plane = fit_table_plane_from_depth(base_depth_init, camera_role="base") if base_depth_init is not None else None
            base_hm = depth_to_height_map_mm(base_depth_init, base_plane) if (base_depth_init is not None and base_plane is not None) else None
            wrist_plane = fit_table_plane_from_depth(wrist_depth_init, camera_role="wrist") if wrist_depth_init is not None else None
            wrist_hm = depth_to_height_map_mm(wrist_depth_init, wrist_plane) if (wrist_depth_init is not None and wrist_plane is not None) else None

            if base_rgb is not None or wrist_rgb_init is not None:
                base_est = estimate_elevation_from_base_local(
                    base_rgb,
                    pick_phrase=eff_pick_phrase,
                    pointer=active_florence,
                    expected_u_px=pproj.get("base_u"),
                    v_table_px=pproj.get("base_v_table"),
                    dv_dz_px_per_mm=pproj.get("base_dv_dz"),
                    base_depth_mm=base_depth_init,
                    base_plane=base_plane,
                    base_height_map_mm=base_hm,
                    base_stereo_z_fn=pproj.get("stereo_z_fn"),
                    wrist_rgb=wrist_rgb_init,
                    wrist_depth_mm=wrist_depth_init,
                    wrist_plane=wrist_plane,
                    wrist_height_map_mm=wrist_hm,
                    wrist_expected_u_px=pproj.get("wrist_u"),
                )
                det = replace(
                    det,
                    elevated_est_mm=float(base_est.stand_mm),
                    reason=f"{det.reason} | {base_est.reason}",
                )
                print(f"[agy_vlm_ik] base_vlm: {base_est.reason}", flush=True)

            container_est = estimate_container_height_local(
                base_rgb,
                wrist_rgb=wrist_rgb_init,
                wrist_depth_mm=wrist_depth_init,
                base_depth_mm=base_depth_init,
                base_plane=base_plane,
                base_height_map_mm=base_hm,
                wrist_plane=wrist_plane,
                wrist_height_map_mm=wrist_hm,
                base_stereo_z_fn=cproj.get("stereo_z_fn"),
                wrist_expected_u_px=cproj.get("wrist_u"),
                place_phrase=eff_place_phrase,
                pointer=active_florence,
                expected_u_px=cproj.get("base_u"),
                v_table_px=cproj.get("base_v_table"),
                dv_dz_px_per_mm=cproj.get("base_dv_dz"),
                overhead_diam_mm=overhead_diam_mm,
            )
            container_rim_mm = float(container_est.rim_height_mm)
            print(f"[agy_vlm_ik] container_vlm: {container_est.reason}", flush=True)
    else:
        det = locate_pick_place(
            rgb,
            task=task,
            model=model,
            timeout_s=timeout_s,
            agy_bin=agy_bin,
            image_path=src_path,
            base_rgb=base_rgb,
            wrist_rgb=wrist_rgb_init,
        )
        if det.place_rim_est_mm is not None:
            container_rim_mm = float(det.place_rim_est_mm)

    auto_stand = (str(stand_mm).strip().lower() == "auto") and not (is_unbowl and is_table_place)
    if is_unbowl and is_table_place:
        stand_h_m = 0.006
    elif auto_stand:
        stand_h_m = max(0.0, det.elevated_est_mm / 1000.0)
    else:
        stand_h_m = max(0.0, float(stand_mm) / 1000.0)
    stand_h_mm = stand_h_m * 1000.0

    h, w = rgb.shape[:2]
    chosen_planner = (planner or "urdf").strip().lower()
    gx_mm = gy_mm = bx_mm = by_mm = 0.0
    base_grasp_z_mm = float(GRASP_Z_MM)
    place_z_mm = float(PLACE_Z_MM)
    carry_z_mm = float(CARRY_Z_MM)
    hover_min_z_mm: float | None = 165.0 if (is_unbowl and is_table_place) else None
    lift_min_z_mm: float | None = 175.0 if (is_unbowl and is_table_place) else None
    gripper_close_cmd = 66.0 if ("box" in eff_pick_phrase.lower()) else float(GRIPPER_CLOSE)
    source_bowl_uv = det.place_uv
    calib: dict[str, np.ndarray] | None = None

    if chosen_planner == "urdf":
        calib = load_urdf_fk_calibration()
        pick_uv_comp = _compensate_overhead_parallax_uv(det.pick_uv, stand_h_mm, width=w, height=h)
        gx_mm, gy_mm = pixel_to_xy(pick_uv_comp, calib["cube_coef"])
        base_grasp_z_mm = pixel_to_urdf_grasp_z_mm(pick_uv_comp, calib["cube_z_coef"])
        if is_unbowl and is_table_place:
            bowl_obs_x, bowl_obs_y = pixel_to_xy(det.place_uv, calib["bowl_coef"])
            obstacles = [(bowl_obs_x, bowl_obs_y, 115.0)]
            for ox_uv, oy_uv, r_mm in extra_table_obstacles_uv:
                ox_mm, oy_mm = pixel_to_xy((ox_uv, oy_uv), calib["cube_coef"])
                obstacles.append((ox_mm, oy_mm, r_mm))
            bx_mm, by_mm = _sample_free_table_xy_mm(obstacles)
            place_z_mm = float(base_grasp_z_mm + 6.0)
            carry_z_mm = 175.0
            det = replace(
                det,
                place_label="table",
                reason=f"{det.reason} -> free table spot ({bx_mm:.1f},{by_mm:.1f})mm",
            )
        elif is_surface_place:
            extra_rim_mm = max(0.0, container_rim_mm - 60.0)
            place_uv_comp = _compensate_overhead_parallax_uv(det.place_uv, extra_rim_mm, width=w, height=h)
            bx_mm, by_mm = pixel_to_xy(place_uv_comp, calib["bowl_coef"])
            place_z_mm = float(np.clip(base_grasp_z_mm + container_rim_mm + 4.0, 55.0, 210.0))
            carry_z_mm = max(150.0, place_z_mm + 55.0)
        else:
            extra_rim_mm = max(0.0, container_rim_mm - 60.0)
            place_uv_comp = _compensate_overhead_parallax_uv(det.place_uv, extra_rim_mm, width=w, height=h)
            bx_mm, by_mm = pixel_to_xy(place_uv_comp, calib["bowl_coef"])
            base_place_z_mm = float(np.clip(float(calib["place_z_mm"][0]), 90.0, 110.0))
            place_z_mm, carry_z_mm = _compute_container_place_heights(
                base_place_z_mm,
                container_rim_mm,
                overhead_diam_mm,
            )
        traj, metrics = plan_real_urdf_pnp_trajectory(
            (gx_mm, gy_mm),
            (bx_mm, by_mm),
            stand_h_mm=stand_h_mm + (2.0 if stand_h_mm >= 10.0 else 0.0),
            yaw_deg=det.pick_yaw_deg,
            grasp_z_mm=base_grasp_z_mm,
            place_z_mm=place_z_mm,
            carry_z_mm=carry_z_mm,
        )
        pick_xyz = np.array([gx_mm / 1000.0, gy_mm / 1000.0, (base_grasp_z_mm + stand_h_mm) / 1000.0])
        bowl_xyz = np.array([bx_mm / 1000.0, by_mm / 1000.0, place_z_mm / 1000.0])
    else:
        world = build_calibrated_world(stand_h_m=stand_h_m)
        try:
            pick_xyz = pixel_uv_to_world_xyz(
                world,
                "overhead",
                det.pick_uv[0],
                det.pick_uv[1],
                target_z_m=stand_h_m + 2.0 * CUBE_HALF_M,
                width=w,
                height=h,
            )
            bowl_xyz = pixel_uv_to_world_xyz(
                world,
                "overhead",
                det.place_uv[0],
                det.place_uv[1],
                target_z_m=0.5 * BOWL_HEIGHT_M,
                width=w,
                height=h,
            )
            traj, metrics = plan_dexterous_pnp_trajectory(
                world,
                (float(pick_xyz[0]), float(pick_xyz[1])),
                (float(bowl_xyz[0]), float(bowl_xyz[1])),
                stand_h_m=stand_h_m,
                yaw_deg=det.pick_yaw_deg,
            )
        finally:
            world.close()

    overlay = save_detection_overlay(rgb, det, pick_xyz, bowl_xyz, out_overlay, metrics=metrics)
    overlay_bgr = cv2.imread(str(overlay))
    multicam_path = Path(out_overlay).parent / "latest_multicam_vlm.jpg"
    if all_cameras and overlay_bgr is not None:
        _save_multicam_vlm_sheet(
            multicam_path,
            overhead_bgr=overlay_bgr,
            base_rgb=base_rgb,
            base_est=base_est,
            base_v_table=base_v_table,
            container_est=container_est,
            wrist_hover_rgb=wrist_rgb_init,
        )
    print(
        f"[agy_vlm_ik] model={det.model} ({det.duration_s:.2f}s) | "
        f"pick={det.pick_label!r} uv=({det.pick_uv[0]:.1f},{det.pick_uv[1]:.1f}) yaw={det.pick_yaw_deg:+.1f}deg stand={stand_h_mm:.1f}mm -> "
        f"xy=({metrics['cube_xyz_m'][0]:.3f},{metrics['cube_xyz_m'][1]:.3f})m | "
        f"place={det.place_label!r} uv=({det.place_uv[0]:.1f},{det.place_uv[1]:.1f}) rim={container_rim_mm:.1f}mm -> "
        f"xy=({metrics['bowl_xy_m'][0]:.3f},{metrics['bowl_xy_m'][1]:.3f})m",
        flush=True,
    )
    if metrics.get("planner") == "urdf":
        print(
            f"[agy_vlm_ik] plan: planner=urdf grasp_z={metrics.get('grasp_z_mm')}mm "
            f"lift_z={metrics.get('lift_z_mm')}mm place_z={metrics.get('place_z_mm')}mm carry_z={metrics.get('carry_z_mm')}mm "
            f"ik_err={metrics['max_ik_err_mm']}mm "
            f"steps={metrics['n_steps']} @ {fps:.1f}Hz ({metrics['n_steps']/max(fps,1.0):.1f}s) "
            f"max_step={metrics['max_step_deg']}deg overlay={overlay}",
            flush=True,
        )
    else:
        print(
            f"[agy_vlm_ik] plan: tier={metrics['tier']} steps={metrics['n_steps']} @ {fps:.1f}Hz "
            f"({metrics['n_steps']/max(fps,1.0):.1f}s) max_step={metrics['max_step_deg']}deg "
            f"closed_jaw_z={metrics['closed_jaw_z_mm']}mm bowl_contacts={metrics['bowl_contacts']} "
            f"table_contacts={metrics['table_contacts']} d405_clear={metrics['min_d405_clear_mm']}mm overlay={overlay}",
            flush=True,
        )

    verify_res: dict[str, Any] | None = None
    recorded_episode: str | None = None
    exec_res: dict[str, Any] = {}
    writer: Any = None
    if execute:
        if record_dataset and chosen_planner == "urdf" and all_cameras and not image_path:
            from so101.dataset import EpisodeWriter

            rec_fps = max(float(fps), 12.0) if closed_loop else float(fps)
            ds = _open_or_create_vlm_dataset(record_dataset, fps=rec_fps, task=task)
            writer = EpisodeWriter(
                ds,
                ds.next_episode_index(),
                source="vlm_ik_cl" if closed_loop else "vlm_ik",
                task=task,
                tags=("vlm_ik", "closed_loop" if closed_loop else "open_loop", str(vlm_backend), eff_pick_phrase, eff_place_phrase),
            )

        try:
            if chosen_planner == "urdf" and all_cameras and not image_path and closed_loop:
                from so101.closed_loop_vlm import execute_closed_loop_vlm_pnp

                exec_res = execute_closed_loop_vlm_pnp(
                    gx_mm=gx_mm,
                    gy_mm=gy_mm,
                    bx_mm=bx_mm,
                    by_mm=by_mm,
                    base_grasp_z_mm=base_grasp_z_mm,
                    place_z_mm=place_z_mm,
                    carry_z_mm=carry_z_mm,
                    yaw_deg=det.pick_yaw_deg,
                    stand_mm_init=stand_h_mm,
                    auto_stand=auto_stand,
                    vlm_backend=vlm_backend,
                    pick_phrase=eff_pick_phrase,
                    place_phrase=eff_place_phrase,
                    florence_pointer=active_florence,
                    base_est=base_est,
                    container_est=container_est,
                    fps=max(float(fps), 12.0),
                    overhead_overlay_bgr=overlay_bgr,
                    base_rgb_init=base_rgb,
                    base_v_table=base_v_table,
                    debug_out_path=Path(out_overlay).parent / "latest_grasp_debug.jpg",
                    multicam_out_path=multicam_path,
                    trace_out_path=Path(out_overlay).parent / "latest_closed_loop_trace.jpg",
                    episode_writer=writer,
                    gripper_close_cmd=gripper_close_cmd,
                    hover_min_z_mm=hover_min_z_mm,
                    lift_min_z_mm=lift_min_z_mm,
                    max_grasp_retries=int(max_grasp_retries),
                    calib=calib,
                    is_table_place=is_table_place,
                    init_pick_bbox=getattr(det, "pick_bbox_xyxy", None)
                    or (
                        float(det.pick_uv[0]) - 20.0,
                        float(det.pick_uv[1]) - 20.0,
                        float(det.pick_uv[0]) + 20.0,
                        float(det.pick_uv[1]) + 20.0,
                    ),
                    init_place_bbox=det.place_bbox_xyxy,
                )
            elif chosen_planner == "urdf" and all_cameras and not image_path:
                exec_res = execute_multicam_urdf_pnp(
                    gx_mm=gx_mm,
                    gy_mm=gy_mm,
                    bx_mm=bx_mm,
                    by_mm=by_mm,
                    base_grasp_z_mm=base_grasp_z_mm,
                    place_z_mm=place_z_mm,
                    carry_z_mm=carry_z_mm,
                    yaw_deg=det.pick_yaw_deg,
                    stand_mm_init=stand_h_mm,
                    auto_stand=auto_stand,
                    vlm_backend=vlm_backend,
                    pick_phrase=eff_pick_phrase,
                    florence_pointer=active_florence,
                    base_est=base_est,
                    container_est=container_est,
                    fps=fps,
                    overhead_overlay_bgr=overlay_bgr,
                    base_rgb_init=base_rgb,
                    base_v_table=base_v_table,
                    debug_out_path=Path(out_overlay).parent / "latest_grasp_debug.jpg",
                    multicam_out_path=multicam_path,
                    episode_writer=writer,
                    gripper_close_cmd=gripper_close_cmd,
                    hover_min_z_mm=hover_min_z_mm,
                    lift_min_z_mm=lift_min_z_mm,
                )
            else:
                cap_indices = {
                    "open_grasp": int(metrics["grasp_step_idx"]),
                    "closed_grasp": int(metrics["close_step_idx"]),
                }
                if "lift_step_idx" in metrics:
                    cap_indices["lift"] = int(metrics["lift_step_idx"])
                execute_trajectory_on_follower(
                    traj,
                    fps=fps,
                    capture_indices=cap_indices,
                    debug_out_path=Path(out_overlay).parent / "latest_grasp_debug.jpg",
                )
            if (verify or writer is not None) and not image_path:
                time.sleep(0.4)
                if all_cameras:
                    post_cams = _capture_live_cameras(("overhead", "base"))
                    post_rgb = post_cams["overhead"]["rgb"]
                    assert post_rgb is not None
                    post_base_rgb = post_cams["base"]["rgb"]
                else:
                    post_rgb = _capture_live_overhead()
                    post_base_rgb = None
                if vlm_backend == "florence":
                    from so101.local_pointer import verify_task_done_local

                    if is_unbowl and is_table_place:
                        bowl_check = verify_task_done_local(
                            post_rgb,
                            task=task,
                            pick_phrase=eff_pick_phrase,
                            place_phrase=source_container_phrase,
                            pointer=active_florence,
                            pre_rgb=None,
                            pre_place_uv=source_bowl_uv,
                        )
                        held_ok = bool((exec_res.get("wrist_held") or {}).get("held", True))
                        unbowl_ok = bool(bowl_check["bowl_empty"] and held_ok)
                        verify_res = {
                            "success": unbowl_ok,
                            "cube_in_bowl": bowl_check["cube_in_bowl"],
                            "bowl_empty": bowl_check["bowl_empty"],
                            "arm_clear": bowl_check["arm_clear"],
                            "reason": f"unbowl check (held={held_ok}): {bowl_check['reason']}",
                            "duration_s": bowl_check["duration_s"],
                            "image_path": bowl_check["image_path"],
                        }
                    else:
                        verify_res = verify_task_done_local(
                            post_rgb,
                            task=task,
                            pick_phrase=eff_pick_phrase,
                            place_phrase=eff_place_phrase,
                            pointer=active_florence,
                            pre_rgb=rgb,
                            pre_place_uv=det.place_uv,
                        )
                else:
                    verify_res = verify_task_done(
                        post_rgb,
                        task=task,
                        model=(verify_model or model),
                        timeout_s=timeout_s,
                        agy_bin=agy_bin,
                        base_rgb=post_base_rgb,
                    )
                print(
                    f"[agy_vlm_ik] verify ({verify_res['duration_s']:.2f}s): "
                    f"success={verify_res['success']} — {verify_res['reason']}",
                    flush=True,
                )

            if writer is not None:
                held_dict = exec_res.get("wrist_held")
                held_ok = True if held_dict is None else bool(held_dict.get("held", False))
                verify_ok = verify_res is not None and bool(verify_res.get("success", False))
                if (record_all or (held_ok and verify_ok)) and writer.num_frames > 0:
                    ep_dir = writer.save()
                    recorded_episode = str(ep_dir)
                    print(
                        f"[agy_vlm_ik] dataset SAVED ep {writer.index:06d} ({writer.num_frames} frames, task={task!r}) -> {ep_dir}",
                        flush=True,
                    )
                else:
                    n_f = writer.num_frames
                    writer.abort()
                    print(
                        f"[agy_vlm_ik] dataset DISCARDED ep ({n_f} frames; held={held_ok}, verify={verify_ok})",
                        flush=True,
                    )
        except Exception:
            if writer is not None and not writer.is_saved:
                writer.abort()
            raise

    return {
        "detection": det,
        "metrics": metrics,
        "overlay": str(overlay),
        "verify": verify_res,
        "recorded_episode": recorded_episode,
        "exec_res": exec_res,
    }


def _colorize_height_map(
    height_map_mm: np.ndarray | None,
    depth_mm: np.ndarray | None,
    *,
    title: str,
    bboxes: list[tuple[str, tuple[float, float, float, float] | None, tuple[int, int, int]]],
    max_mm: float = 200.0,
    min_depth_mm: float = 0.0,
    max_depth_mm: float = 0.0,
) -> np.ndarray:
    if height_map_mm is None:
        pan = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(pan, f"{title}: NO PLANE", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 2)
        return pan
    hm = np.asarray(height_map_mm, dtype=np.float32)
    clipped = np.clip(np.nan_to_num(hm, nan=0.0), 0.0, float(max_mm))
    norm = (clipped / max(float(max_mm), 1.0) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    invalid = ~np.isfinite(hm) | (hm < 8.0)
    if depth_mm is not None:
        d_arr = np.asarray(depth_mm, dtype=np.float32)
        if min_depth_mm > 0.0:
            invalid |= d_arr < float(min_depth_mm)
        if max_depth_mm > 0.0:
            invalid |= d_arr > float(max_depth_mm)
    bgr[invalid] = (20, 20, 20)
    bgr = cv2.resize(bgr, (640, 480))
    for lbl, box, col in bboxes:
        if box is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), col, 2)
        cv2.putText(bgr, lbl, (max(4, x1), max(24, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2)
    cv2.putText(bgr, f"{title} (0-{max_mm:.0f}mm)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    return bgr


def _save_heights_3cam_sheet(
    out_path: str | Path,
    *,
    over_rgb: np.ndarray,
    base_rgb: np.ndarray | None,
    base_depth: np.ndarray | None,
    base_hm: np.ndarray | None,
    base_plane: Any,
    wrist_rgb: np.ndarray | None,
    wrist_depth: np.ndarray | None,
    wrist_hm: np.ndarray | None,
    wrist_plane: Any,
    estimates: list[Any],
    base_v_tables: list[float] | None = None,
) -> Path:
    palette = [(0, 255, 0), (0, 255, 255), (255, 160, 0), (255, 100, 255)]
    p_over = cv2.resize(cv2.cvtColor(np.asarray(over_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR), (640, 480))
    p_base = (
        cv2.resize(cv2.cvtColor(np.asarray(base_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR), (640, 480))
        if base_rgb is not None
        else np.zeros((480, 640, 3), dtype=np.uint8)
    )
    p_wrist = (
        cv2.resize(cv2.cvtColor(np.asarray(wrist_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR), (640, 480))
        if wrist_rgb is not None
        else np.zeros((480, 640, 3), dtype=np.uint8)
    )

    if base_v_tables and base_rgb is not None:
        for vy in base_v_tables:
            yi = int(round(vy))
            if 0 <= yi < 480:
                cv2.line(p_base, (0, yi), (639, yi), (0, 180, 255), 1)

    base_boxes: list[tuple[str, tuple[float, float, float, float] | None, tuple[int, int, int]]] = []
    wrist_boxes: list[tuple[str, tuple[float, float, float, float] | None, tuple[int, int, int]]] = []
    for idx, est in enumerate(estimates):
        col = palette[idx % len(palette)]
        if est.overhead_bbox_xyxy is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in est.overhead_bbox_xyxy]
            cv2.rectangle(p_over, (x1, y1), (x2, y2), col, 2)
            cv2.putText(
                p_over,
                f"{est.label}: {est.height_mm:.1f}mm",
                (max(4, x1), max(24, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                col,
                2,
            )
        elif est.overhead_uv is not None:
            ux, uy = int(round(est.overhead_uv[0])), int(round(est.overhead_uv[1]))
            cv2.circle(p_over, (ux, uy), 6, col, -1)
            cv2.putText(
                p_over,
                f"{est.label}: {est.height_mm:.1f}mm",
                (max(4, ux + 8), max(24, uy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                col,
                2,
            )

        if est.base_bbox_xyxy is not None:
            b_vals = []
            if est.base_rgb_mm is not None:
                b_vals.append(f"rgb={est.base_rgb_mm:.0f}")
            if est.base_depth_mm is not None:
                b_vals.append(f"d={est.base_depth_mm:.0f}")
            bt = f"{est.label} " + (" ".join(b_vals) if b_vals else "") + (" [CLIP]" if est.base_clipped_top else "")
            x1, y1, x2, y2 = [int(round(v)) for v in est.base_bbox_xyxy]
            cv2.rectangle(p_base, (x1, y1), (x2, y2), col, 2)
            cv2.putText(p_base, bt, (max(4, x1), max(24, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)
            base_boxes.append((bt, est.base_bbox_xyxy, col))

        if est.wrist_bbox_xyxy is not None:
            wt = f"{est.label} wd={est.wrist_depth_mm:.0f}mm" if est.wrist_depth_mm is not None else est.label
            x1, y1, x2, y2 = [int(round(v)) for v in est.wrist_bbox_xyxy]
            cv2.rectangle(p_wrist, (x1, y1), (x2, y2), col, 2)
            cv2.putText(p_wrist, wt, (max(4, x1), max(24, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)
            wrist_boxes.append((wt, est.wrist_bbox_xyxy, col))

    cv2.putText(p_over, "1. OVERHEAD RGB (XY + FUSED Z)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(p_base, "2. BASE RGB + D405 SIDE VIEW", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(p_wrist, "3. WRIST RGB + D405 ANGLED VIEW", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    p_sum = np.full((480, 640, 3), 24, dtype=np.uint8)
    cv2.putText(p_sum, "3-CAMERA OBJECT HEIGHTS (mm above table)", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
    if base_plane is not None:
        cv2.putText(
            p_sum,
            f"Base plane: h={base_plane.cam_height_mm:.1f}mm res={base_plane.median_res_mm:.2f}mm ({base_plane.inliers}/{base_plane.total})",
            (14, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (180, 220, 255),
            1,
        )
    if wrist_plane is not None:
        cv2.putText(
            p_sum,
            f"Wrist plane: h={wrist_plane.cam_height_mm:.1f}mm res={wrist_plane.median_res_mm:.2f}mm ({wrist_plane.inliers}/{wrist_plane.total})",
            (14, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (180, 255, 220),
            1,
        )
    y_cursor = 128
    for idx, est in enumerate(estimates):
        col = palette[idx % len(palette)]
        line1 = f"{est.label}: FUSED = {est.height_mm:.1f} mm"
        br = f"{'>=' if est.base_clipped_top else ''}{est.base_rgb_mm:.1f}" if est.base_rgb_mm is not None else "-"
        bd = f"{'>=' if est.base_clipped_top else ''}{est.base_depth_mm:.1f}" if est.base_depth_mm is not None else "-"
        wd = f"{est.wrist_depth_mm:.1f}" if est.wrist_depth_mm is not None else "-"
        line2 = f"  base_rgb={br}  base_d={bd}  wrist_d={wd}"
        line3 = f"  sources: {'+'.join(est.sources_used) if est.sources_used else 'none'}"
        cv2.putText(p_sum, line1, (14, y_cursor), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2)
        cv2.putText(p_sum, line2, (14, y_cursor + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
        cv2.putText(p_sum, line3, (14, y_cursor + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 170, 170), 1)
        y_cursor += 76

    p_bhm = _colorize_height_map(base_hm, base_depth, title="BASE 3D HEIGHT", bboxes=base_boxes, max_mm=180.0, min_depth_mm=65.0, max_depth_mm=380.0)
    p_whm = _colorize_height_map(wrist_hm, wrist_depth, title="WRIST 3D HEIGHT", bboxes=wrist_boxes, max_mm=200.0, min_depth_mm=185.0, max_depth_mm=560.0)

    top = np.concatenate([p_over, p_base, p_wrist], axis=1)
    bot = np.concatenate([p_sum, p_bhm, p_whm], axis=1)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), np.concatenate([top, bot], axis=0))
    return dst


_BENCHMARK_CONTAINER_HINTS: tuple[str, ...] = (
    "bowl",
    "cup",
    "mug",
    "glass",
    "wine",
    "bottle",
    "jar",
    "vase",
    "tumbler",
    "pitcher",
    "can",
    "container",
    "pot",
    "plate",
    "box",
)
_BENCHMARK_SMALL_HINTS: tuple[str, ...] = (
    "cube",
    "block",
    "rubik",
    "dice",
    "ball",
    "lego",
    "eraser",
    "cap",
    "pen",
    "marker",
    "battery",
    "sponge",
)


def _is_small_benchmark_object(phrase: str) -> bool:
    """Return True only when an explicit height-benchmark phrase clearly names a small prop."""
    low = str(phrase or "").strip().lower()
    if any(tok in low for tok in _BENCHMARK_CONTAINER_HINTS):
        return False
    if any(tok in low for tok in _BENCHMARK_SMALL_HINTS):
        return True
    return False


def measure_scene_object_heights(
    *,
    task: str = "Place the Rubik's cube in the bowl",
    objects: Sequence[str] | None = None,
    florence_pointer: Any = None,
    model_id: str = "",
    out_path: str | Path = "outputs/agy_vlm/latest_heights_3cam.jpg",
) -> dict[str, Any]:
    """Capture overhead + base (RGB+D) + wrist (RGB+D) and measure every object's height above the table."""
    from so101.local_pointer import (
        DEFAULT_FLORENCE_MODEL_ID,
        LocalFlorencePointer,
        _bbox_iou,
        _locate_all_with_fallback,
        _locate_with_fallback,
        _pick_best_detection,
        depth_to_height_map_mm,
        estimate_object_height_multicam_local,
        fit_table_plane_from_depth,
        locate_pick_place_local,
        parse_pick_place_phrases,
    )

    ptr = florence_pointer or LocalFlorencePointer(
        model_id=(model_id if (model_id and "/" in model_id) else DEFAULT_FLORENCE_MODEL_ID)
    )
    cams = _capture_live_cameras(("overhead", "base", "wrist"))
    over_rgb = cams["overhead"]["rgb"]
    assert over_rgb is not None
    base_rgb = cams["base"]["rgb"]
    base_depth = cams["base"]["depth"]
    wrist_rgb = cams["wrist"]["rgb"]
    wrist_depth = cams["wrist"]["depth"]

    h, w = over_rgb.shape[:2]
    eff_pick, eff_place = parse_pick_place_phrases(task)
    explicit_objects = [p.strip() for p in (objects or ()) if p and p.strip()]
    phrases = explicit_objects or [eff_pick, eff_place]

    over_targets: list[tuple[str, tuple[float, float] | None, tuple[float, float, float, float] | None, bool, float]] = []
    if explicit_objects:
        for phrase in explicit_objects:
            prefer_small = _is_small_benchmark_object(phrase)
            best = _locate_with_fallback(
                ptr,
                over_rgb,
                phrase,
                min_cx_px=120.0,
                max_area_frac=(0.25 if prefer_small else 0.40),
            )
            uv = None if best is None else (float(best.cx_px), float(best.cy_px))
            bbox = None if best is None else best.bbox_xyxy
            diam = (
                100.0
                if bbox is None
                else float(np.clip(0.5 * ((bbox[2] - bbox[0]) + (bbox[3] - bbox[1])), 45.0, 180.0))
            )
            over_targets.append((phrase, uv, bbox, prefer_small, diam))
    else:
        det_pp = locate_pick_place_local(
            over_rgb,
            task=task,
            pick_phrase=phrases[0],
            place_phrase=phrases[1] if len(phrases) > 1 else eff_place,
            pointer=ptr,
        )
        for i, phrase in enumerate(phrases):
            if i == 0:
                odets = [
                    d
                    for d in _locate_all_with_fallback(ptr, over_rgb, phrase)
                    if det_pp.place_bbox_xyxy is None or _bbox_iou(d.bbox_xyxy, det_pp.place_bbox_xyxy) < 0.45
                ]
                best = _pick_best_detection(odets, min_cx_px=120.0, max_area_frac=0.25, image_wh=(w, h))
                uv = det_pp.pick_uv
                bbox = None if best is None else best.bbox_xyxy
                over_targets.append((phrase, uv, bbox, True, 120.0))
            elif i == 1:
                bbox = det_pp.place_bbox_xyxy
                diam = 120.0
                if bbox is not None:
                    diam = float(np.clip(0.5 * ((bbox[2] - bbox[0]) + (bbox[3] - bbox[1])), 55.0, 180.0))
                over_targets.append((phrase, det_pp.place_uv, bbox, False, diam))
            else:
                odets = _locate_all_with_fallback(ptr, over_rgb, phrase)
                best = _pick_best_detection(odets, min_cx_px=120.0, max_area_frac=0.35, image_wh=(w, h))
                uv = None if best is None else (float(best.cx_px), float(best.cy_px))
                bbox = None if best is None else best.bbox_xyxy
                over_targets.append((phrase, uv, bbox, False, 100.0))

    uv_map = {lbl: uv for lbl, uv, _bx, _pref, _d in over_targets if uv is not None}
    mproj = _estimate_multicam_projections(uv_map, width=w, height=h)

    base_plane = fit_table_plane_from_depth(base_depth, camera_role="base") if base_depth is not None else None
    base_hm = depth_to_height_map_mm(base_depth, base_plane) if (base_depth is not None and base_plane is not None) else None
    wrist_exclude = []
    if wrist_rgb is not None:
        for _ph, _uv, _bx, _pref, _d in over_targets:
            wd = _locate_all_with_fallback(ptr, wrist_rgb, _ph)
            for d in wd:
                if d.bbox_xyxy[3] - d.bbox_xyxy[1] < 0.75 * h and _bbox_iou(d.bbox_xyxy, (0, 0, w, h)) < 0.6:
                    wrist_exclude.append(d.bbox_xyxy)
    wrist_plane = fit_table_plane_from_depth(wrist_depth, camera_role="wrist", exclude_bboxes=wrist_exclude or None) if wrist_depth is not None else None
    wrist_hm = depth_to_height_map_mm(wrist_depth, wrist_plane) if (wrist_depth is not None and wrist_plane is not None) else None

    estimates: list[Any] = []
    v_tables: list[float] = []
    for phrase, uv, bbox, prefer_small, diam in over_targets:
        pr = mproj.get(phrase, {})
        if pr.get("base_v_table") is not None:
            v_tables.append(float(pr["base_v_table"]))
        est = estimate_object_height_multicam_local(
            phrase,
            overhead_uv=uv,
            overhead_bbox_xyxy=bbox,
            base_rgb=base_rgb,
            base_depth_mm=base_depth,
            base_plane=base_plane,
            base_height_map_mm=base_hm,
            base_expected_u_px=pr.get("base_u"),
            base_v_table_px=pr.get("base_v_table"),
            base_dv_dz_px_per_mm=pr.get("base_dv_dz"),
            base_stereo_z_fn=pr.get("stereo_z_fn"),
            wrist_rgb=wrist_rgb,
            wrist_depth_mm=wrist_depth,
            wrist_plane=wrist_plane,
            wrist_height_map_mm=wrist_hm,
            wrist_expected_u_px=pr.get("wrist_u"),
            pointer=ptr,
            overhead_diam_mm=diam,
            default_height_mm=30.0 if prefer_small else 60.0,
            min_height_mm=15.0,
            max_height_mm=360.0,
            prefer_top_small_box=prefer_small,
            pinhole_only_wrist_container=not prefer_small,
        )
        estimates.append(est)

    # Also check pedestal/stand height directly under elevated pick object when > 38 mm tall.
    if not objects and estimates and estimates[0].detected and estimates[0].height_mm >= 38.0:
        pr0 = mproj.get(estimates[0].label, {})
        box_est = estimate_object_height_multicam_local(
            "box",
            overhead_uv=estimates[0].overhead_uv,
            base_rgb=base_rgb,
            base_depth_mm=base_depth,
            base_plane=base_plane,
            base_height_map_mm=base_hm,
            base_expected_u_px=pr0.get("base_u"),
            base_v_table_px=pr0.get("base_v_table"),
            base_dv_dz_px_per_mm=pr0.get("base_dv_dz"),
            base_stereo_z_fn=pr0.get("stereo_z_fn"),
            wrist_rgb=wrist_rgb,
            wrist_depth_mm=wrist_depth,
            wrist_plane=wrist_plane,
            wrist_height_map_mm=wrist_hm,
            wrist_expected_u_px=pr0.get("wrist_u"),
            pointer=ptr,
            default_height_mm=25.0,
            min_height_mm=10.0,
            max_height_mm=120.0,
            prefer_top_small_box=False,
            prefer_bottom_box=True,
        )
        if box_est.detected:
            estimates.append(replace(box_est, label="pedestal box"))

    saved = _save_heights_3cam_sheet(
        out_path,
        over_rgb=over_rgb,
        base_rgb=base_rgb,
        base_depth=base_depth,
        base_hm=base_hm,
        base_plane=base_plane,
        wrist_rgb=wrist_rgb,
        wrist_depth=wrist_depth,
        wrist_hm=wrist_hm,
        wrist_plane=wrist_plane,
        estimates=estimates,
        base_v_tables=v_tables,
    )
    print(f"[agy_vlm_ik] 3-camera height sheet saved: {saved}", flush=True)
    for est in estimates:
        print(f"[agy_vlm_ik] {est.reason}", flush=True)
    return {
        "estimates": estimates,
        "base_plane": base_plane,
        "wrist_plane": wrist_plane,
        "image_path": str(saved),
    }


def run_auto_collect(
    *,
    num_episodes: int,
    record_dataset: str,
    vlm: str = "florence",
    model: str = "gemini-4-neon-low",
    verify_model: str = "hydrogen-l-tf-low",
    planner: str = "urdf",
    timeout_s: float = 45.0,
    fps: float = 10.0,
    florence_pointer: Any = None,
    record_all: bool = False,
    agy_bin: str = "",
    closed_loop: bool = False,
    max_grasp_retries: int = 2,
) -> dict[str, Any]:
    """Autonomously collect multi-prop VLM+IK episodes cycling Rubik's cube, pink box, and grey bowl."""
    # Each pair links a place-in-bowl step to its self-resetting un-bowl step.
    schedule: tuple[tuple[str, bool], ...] = (
        ("Place the Rubik's cube on the pink box", False),
        ("Place the Rubik's cube in the bowl", False),
        ("Take the Rubik's cube out of the bowl and place it on the table", True),
        ("Place the pink box in the bowl", False),
        ("Take the pink box out of the bowl and place it on the table", True),
    )
    attempted = 0
    saved = 0
    last_bowl_ok = False
    results: list[dict[str, Any]] = []
    idx = 0
    while attempted < int(num_episodes):
        task_str, needs_prev_bowl = schedule[idx % len(schedule)]
        idx += 1
        if needs_prev_bowl and not last_bowl_ok:
            print(f"[auto_collect] Skipping {task_str!r} because previous bowl placement was not verified.", flush=True)
            last_bowl_ok = False
            continue
        attempted += 1
        print(f"\n[auto_collect] === Episode attempt {attempted}/{num_episodes}: {task_str!r} ===", flush=True)
        try:
            res = run_once(
                task=task_str,
                model=model,
                verify_model=verify_model,
                vlm=vlm,
                florence_pointer=florence_pointer,
                planner=planner,
                timeout_s=timeout_s,
                stand_mm="auto",
                all_cameras=True,
                fps=fps,
                execute=True,
                verify=True,
                agy_bin=agy_bin,
                record_dataset=record_dataset,
                record_all=record_all,
                closed_loop=closed_loop,
                max_grasp_retries=max_grasp_retries,
            )
            ok = bool((res.get("verify") or {}).get("success", False))
            ep_saved = res.get("recorded_episode")
            if ep_saved:
                saved += 1
            last_bowl_ok = ok if ("in the bowl" in task_str.lower()) else False
            results.append({"attempt": attempted, "task": task_str, "success": ok, "recorded_episode": ep_saved})
        except Exception as exc:  # noqa: BLE001
            print(f"[auto_collect] Episode {attempted} failed with error: {exc}", flush=True)
            last_bowl_ok = False
            results.append({"attempt": attempted, "task": task_str, "success": False, "error": str(exc)})
        if attempted < int(num_episodes):
            time.sleep(1.0)
    print(f"\n[auto_collect] Done: saved {saved}/{attempted} episodes into {record_dataset}", flush=True)
    return {"attempted": attempted, "saved": saved, "dataset": record_dataset, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Antigravity CLI (`agy`) VLM + Calibrated Dexterous IK.")
    parser.add_argument("--task", default="Place the Rubik's cube in the bowl", help="Natural-language pick/place instruction")
    parser.add_argument(
        "--vlm",
        choices=("agy", "florence"),
        default="agy",
        help="VLM localization backend: 'agy' CLI or 100%% offline 'florence' on MPS (default: agy)",
    )
    parser.add_argument(
        "--pick-phrase",
        default="",
        help="Override Florence-2 pick phrase (default: auto-parsed from --task)",
    )
    parser.add_argument(
        "--place-phrase",
        default="",
        help="Override Florence-2 place/container phrase, e.g. 'cup', 'bowl', 'wine glass' (default: auto-parsed from --task)",
    )
    parser.add_argument("--model", default="gemini-4-neon-low", help="VLM model id (default: gemini-4-neon-low for agy; florence-community/Florence-2-base for florence)")
    parser.add_argument(
        "--verify-model",
        default="hydrogen-l-tf-low",
        help="agy model for post-action verification (default: hydrogen-l-tf-low)",
    )
    parser.add_argument(
        "--planner",
        choices=("urdf", "mujoco"),
        default="urdf",
        help="IK & pixel-calibration backend (default: urdf real-hardware calibration)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Print timeout in seconds for each agy VLM call (default: 45)",
    )
    parser.add_argument("--image", default="", help="Optional image file path (otherwise captures live overhead ZMQ frame)")
    parser.add_argument("--stand-mm", default="auto", help="Cube stand/box height in mm, or 'auto' (default: auto)")
    parser.add_argument(
        "--all-cameras",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use all 3 cameras (overhead + base elevation + wrist hover/held VLM) (default: True)",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Follower execution rate in Hz (default: 10.0)")
    parser.add_argument("--execute", action="store_true", help="Execute planned trajectory on live follower arm")
    parser.add_argument("--verify", action="store_true", help="After --execute, capture overhead frame and verify success")
    parser.add_argument(
        "--record-dataset",
        default="",
        help="Optional SO101Dataset path to record executed 3-camera RGB+D + joint trajectories",
    )
    parser.add_argument(
        "--record-all",
        action="store_true",
        help="Save recorded episodes even when verify=False (default: only save verified successes)",
    )
    parser.add_argument(
        "--auto-collect",
        type=int,
        default=0,
        help="Autonomously run and record N multi-prop episodes (cube, pink box, bowl)",
    )
    parser.add_argument(
        "--measure-heights",
        action="store_true",
        help="Capture all 3 cameras (RGB + D405 depth), fuse object heights above the table, and save outputs/agy_vlm/latest_heights_3cam.jpg without moving the arm",
    )
    parser.add_argument(
        "--objects",
        default="",
        help="Comma-separated object phrases for --measure-heights (default: auto-parsed from --task)",
    )
    parser.add_argument(
        "--closed-loop",
        action="store_true",
        help="Run hybrid ~2 Hz async Florence-2 + >=12 Hz OpenCV/D405 closed-loop visual servoing & auto-retry",
    )
    parser.add_argument(
        "--max-grasp-retries",
        type=int,
        default=2,
        help="Maximum automatic grasp retries when wrist_held=False in --closed-loop mode (default: 2)",
    )
    parser.add_argument("--loop", action="store_true", help="Prompt interactively for repeat runs or new tasks")
    parser.add_argument("--out-overlay", default="outputs/agy_vlm/latest_detect.jpg", help="Output visualization path")
    parser.add_argument("--agy-bin", default="", help="Optional explicit path to agy binary")
    args = parser.parse_args(argv)

    task = str(args.task)
    florence_pointer = None
    if str(args.vlm).lower() == "florence":
        from so101.local_pointer import DEFAULT_FLORENCE_MODEL_ID, LocalFlorencePointer

        florence_model = (
            DEFAULT_FLORENCE_MODEL_ID
            if (not args.model or args.model == "gemini-4-neon-low" or "/" not in str(args.model))
            else str(args.model)
        )
        florence_pointer = LocalFlorencePointer(model_id=florence_model)
        print(f"[agy-vlm] Loaded offline Florence-2 model={florence_model} on {florence_pointer.device}")

    if args.measure_heights:
        obj_list = [s.strip() for s in str(args.objects).split(",") if s.strip()] if str(args.objects).strip() else None
        measure_scene_object_heights(
            task=task,
            objects=obj_list,
            florence_pointer=florence_pointer,
            model_id=str(args.model),
        )
        return 0

    if int(args.auto_collect) > 0:
        rec_dir = str(args.record_dataset).strip() or "data/datasets/so101_vlm_ik_multiprop"
        run_auto_collect(
            num_episodes=int(args.auto_collect),
            record_dataset=rec_dir,
            vlm=str(args.vlm),
            model=str(args.model),
            verify_model=str(args.verify_model),
            planner=str(args.planner),
            timeout_s=float(args.timeout),
            fps=float(args.fps),
            florence_pointer=florence_pointer,
            record_all=bool(args.record_all),
            agy_bin=str(args.agy_bin),
            closed_loop=bool(args.closed_loop),
            max_grasp_retries=int(args.max_grasp_retries),
        )
        return 0

    while True:
        run_once(
            task=task,
            model=args.model,
            verify_model=args.verify_model,
            vlm=args.vlm,
            pick_phrase=args.pick_phrase,
            place_phrase=args.place_phrase,
            florence_pointer=florence_pointer,
            planner=args.planner,
            timeout_s=args.timeout,
            image_path=args.image,
            stand_mm=args.stand_mm,
            all_cameras=args.all_cameras,
            fps=args.fps,
            execute=args.execute,
            verify=args.verify,
            out_overlay=args.out_overlay,
            agy_bin=args.agy_bin,
            record_dataset=str(args.record_dataset),
            record_all=bool(args.record_all),
            closed_loop=bool(args.closed_loop),
            max_grasp_retries=int(args.max_grasp_retries),
        )
        if not args.loop:
            break
        reply = input("\nPress Enter to run again, type a new task, or 'q' to quit: ").strip()
        if reply.lower() in {"q", "quit", "exit"}:
            break
        if reply:
            task = reply
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
