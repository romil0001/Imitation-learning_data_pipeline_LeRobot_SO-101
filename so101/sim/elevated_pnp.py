"""Generate elevated-cube pick-and-place episodes at arbitrary 3D (x, y, z) in MuJoCo."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from so101.config import project_root
from so101.dataset import EpisodeWriter, SO101Dataset, compute_stats, write_stats
from so101.dataset.schema import JOINT_NAMES, DatasetMeta
from so101.ik_pick import solve_to_target
from so101.sim.calibration import joint_limits_from_calibration, load_follower_calibration
from so101.sim.cube_bowl import CUBE_HALF_M, GRIPPER_OPEN_CMD, CubeBowlWorld, scene_xml_path, sim_arm_to_live_deg
from so101.sim.cube_pick_check import _hold_command, _jaw_center, _jaw_tips, fit_tip_transform
from so101.sim.pinc_mujoco import build_model_with_pinc_mujoco
from so101.sim.view_match import _close_renderers, _render, apply_match

REST_Q = np.array([-3.8, -105.3, 15.7, 64.9, -4.2, GRIPPER_OPEN_CMD], dtype=np.float32)


PEDESTAL_MAX_H = 0.080
DEFAULT_BOX_SIZE_M = (0.04, 0.04, 0.025)
BOWL_RADIUS_M = 0.060
BOWL_HEIGHT_M = 0.060
OP_BOX_X = (0.05, 0.50)
OP_BOX_Y = (-0.20, 0.20)
OP_BOX_Z = (0.00, 0.09)
ROBOT_KEEPOUT_X = (0.00, 0.13)
ROBOT_KEEPOUT_Y = (-0.09, 0.09)


def in_robot_keepout(x: float, y: float, margin: float = 0.0) -> bool:
    """Return True when (x, y) lies inside the robot base/rest-arm crash keep-out box."""
    return (
        ROBOT_KEEPOUT_X[0] - margin <= float(x) <= ROBOT_KEEPOUT_X[1] + margin
        and ROBOT_KEEPOUT_Y[0] - margin <= float(y) <= ROBOT_KEEPOUT_Y[1] + margin
    )


def in_working_zone(x: float, y: float, margin: float = 0.0) -> bool:
    """Return True when (x, y) is inside OP_BOX_X/Y and outside the robot keep-out box."""
    return (
        OP_BOX_X[0] + margin <= float(x) <= OP_BOX_X[1] - margin
        and OP_BOX_Y[0] + margin <= float(y) <= OP_BOX_Y[1] - margin
        and not in_robot_keepout(x, y, margin=margin)
    )


def is_valid_bowl_xy(bx: float, by: float) -> bool:
    """Return True when a 12 cm bowl at (bx, by) clears the keep-out, stand base, and reach bounds."""
    return (
        in_working_zone(bx, by)
        and not in_robot_keepout(bx, by, margin=0.065)
        and not (0.18 <= float(bx) <= 0.38 and float(by) <= -0.17)
        and 0.14 <= float(np.hypot(bx, by)) <= 0.49
    )


def _arm_joint_bounds_4() -> tuple[np.ndarray, np.ndarray]:
    """Return lower/upper 4-DoF arm joint limits (deg) intersecting calibration and safe bounds."""
    cal_limits = joint_limits_from_calibration(load_follower_calibration())
    lo4 = np.array([-120.0, -125.0, -85.0, -40.0], dtype=np.float64)
    hi4 = np.array([120.0, 95.0, 120.0, 125.0], dtype=np.float64)
    if cal_limits is not None:
        lo4 = np.maximum(lo4, np.asarray(cal_limits[0][:4], dtype=np.float64))
        hi4 = np.minimum(hi4, np.asarray(cal_limits[1][:4], dtype=np.float64))
    return lo4, hi4


def _solve_dexterous_jaw_ik(
    world: CubeBowlWorld,
    target_jaw_m: np.ndarray,
    q_seed: np.ndarray,
    *,
    gripper: float,
    wrist_roll: float,
    lo4: np.ndarray,
    hi4: np.ndarray,
    w_pitch: float = 0.035,
) -> tuple[np.ndarray, float]:
    """Solve 4-DoF MuJoCo IK for jaw position plus near-vertical top-down approach pitch."""
    import mujoco

    target = np.asarray(target_jaw_m, dtype=np.float64).reshape(3)
    pinc_bid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "pinc_base"))
    pan_ang = float(np.rad2deg(np.arctan2(target[1], max(target[0], 1e-4))))
    seed4 = np.asarray(q_seed, dtype=np.float64).reshape(-1)[:4]
    seeds = [
        seed4,
        np.array([pan_ang, 25.0, -30.0, 45.0], dtype=np.float64),
        np.array([pan_ang, -10.0, 15.0, 20.0], dtype=np.float64),
        np.array([pan_ang, -50.0, 45.0, 55.0], dtype=np.float64),
        np.array([-pan_ang, 25.0, -30.0, 45.0], dtype=np.float64),
        np.array([-pan_ang, -50.0, 45.0, 55.0], dtype=np.float64),
    ]

    q_full = np.array([0.0, 0.0, 0.0, 0.0, float(wrist_roll), float(gripper)], dtype=np.float64)
    best_q = q_full.copy()
    best_q[:4] = np.clip(seed4, lo4, hi4)
    best_pos_err = float("inf")
    best_pitch_err = float("inf")
    eps = 0.5
    lam2 = 0.0025 ** 2
    w_pitch_eff = w_pitch * (0.30 if float(np.hypot(target[0], target[1])) > 0.40 else 1.0)

    def _residual() -> tuple[np.ndarray, float, float]:
        cur = _jaw_center(world)
        perr = target - cur
        rmat = world.data.xmat[pinc_bid].reshape(3, 3)
        pitch_err = -1.0 - float(rmat[2, 0])
        res = np.array([perr[0], perr[1], perr[2], w_pitch_eff * pitch_err], dtype=np.float64)
        return res, float(np.linalg.norm(perr)), abs(pitch_err)

    for s_idx, s4 in enumerate(seeds):
        q4 = np.clip(s4, lo4, hi4)
        prev_norm = float("inf")
        stall = 0
        for _ in range(35):
            q_full[:4] = q4
            world.set_arm(q_full.astype(np.float32))
            r, perr_norm, pitch_abs = _residual()
            r_norm = float(np.linalg.norm(r))
            if (perr_norm < best_pos_err - 1e-4) or (
                abs(perr_norm - best_pos_err) < 0.002 and pitch_abs < best_pitch_err
            ):
                best_pos_err = perr_norm
                best_pitch_err = pitch_abs
                best_q = q_full.copy()
            if perr_norm < 0.0025 and pitch_abs < 0.06:
                return best_q.astype(np.float32), best_pos_err
            if prev_norm - r_norm < 1e-4:
                stall += 1
                if stall >= 4:
                    break
            else:
                stall = 0
            prev_norm = r_norm

            j_mat = np.zeros((4, 4), dtype=np.float64)
            for k in range(4):
                qk = q4.copy()
                qk[k] += eps
                q_full[:4] = qk
                world.set_arm(q_full.astype(np.float32))
                r2, _, _ = _residual()
                j_mat[:, k] = (r - r2) / eps

            dq = np.linalg.solve(j_mat.T @ j_mat + lam2 * np.eye(4), j_mat.T @ r)
            q4 = np.clip(q4 + np.clip(dq, -12.0, 12.0), lo4, hi4)

        q_full[:4] = q4
        world.set_arm(q_full.astype(np.float32))
        _, perr_norm, pitch_abs = _residual()
        if (perr_norm < best_pos_err - 1e-4) or (
            abs(perr_norm - best_pos_err) < 0.002 and pitch_abs < best_pitch_err
        ):
            best_pos_err = perr_norm
            best_pitch_err = pitch_abs
            best_q = q_full.copy()
        if s_idx == 0 and best_pos_err < 0.004 and best_pitch_err < 0.12:
            break
        if best_pos_err < 0.003 and best_pitch_err < 0.10:
            break

    return best_q.astype(np.float32), best_pos_err


def _align_wrist_roll_to_cube_yaw(
    world: CubeBowlWorld,
    q_grasp: np.ndarray,
    cube_yaw_deg: float,
    roll_lo: float = -65.0,
    roll_hi: float = 65.0,
) -> float:
    """Pick a level-tapered wrist_roll (deg) aligning parallel pads to a cube face."""
    import mujoco

    q_probe = np.asarray(q_grasp, dtype=np.float32).copy()
    q_probe[4] = 0.0
    world.set_arm(q_probe)
    pinc_bid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "pinc_base"))
    vert = -float(world.data.xmat[pinc_bid].reshape(3, 3)[2, 0])
    eff_lim = min(abs(roll_lo), abs(roll_hi)) * float(np.clip((vert - 0.82) / 0.14, 0.0, 1.0))
    if eff_lim < 3.0:
        return 0.0

    r0 = 0.0
    left, right = _jaw_tips(world)
    sep = right - left
    sep_deg = float(np.rad2deg(np.arctan2(sep[1], sep[0])))
    delta = ((float(cube_yaw_deg) - sep_deg + 45.0) % 90.0) - 45.0
    cands = [r0, float(np.clip(r0 + delta, -eff_lim, eff_lim)), float(np.clip(r0 - delta, -eff_lim, eff_lim))]

    best_roll = r0
    best_score = float("inf")
    for cand in cands:
        q_probe[4] = cand
        world.set_arm(q_probe)
        l_pt, r_pt = _jaw_tips(world)
        s_vec = r_pt - l_pt
        cur_deg = float(np.rad2deg(np.arctan2(s_vec[1], s_vec[0])))
        align_err = abs(float(np.sin(2.0 * np.deg2rad(cur_deg - float(cube_yaw_deg)))))
        score = align_err + 1e-4 * abs(cand)
        if score < best_score:
            best_score = score
            best_roll = cand
    return best_roll


def _geom_sets_for_audit(world: CubeBowlWorld) -> tuple[set[int], set[int], set[int], set[int], int, int, int]:
    """Cache MuJoCo geom/body IDs for zero-contact bowl & table auditing."""
    import mujoco

    arm_geoms: set[int] = set()
    ee_table_geoms: set[int] = set()
    pad_geoms: set[int] = set()
    rigid_ee_bodies = {
        "lower_arm",
        "wrist",
        "pinc_base",
        "pinc_left_proximal",
        "pinc_right_proximal",
    }
    for g in range(world.model.ngeom):
        bname = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_BODY, int(world.model.geom_bodyid[g])) or ""
        gname = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if bname not in ("world", "cube", "bowl", "pedestal"):
            arm_geoms.add(int(g))
            if gname in ("pinc_left_pad", "pinc_right_pad"):
                pad_geoms.add(int(g))
            elif bname in rigid_ee_bodies:
                ee_table_geoms.add(int(g))
    bowl_geoms = set(range(world.bowl_geom_start, world.bowl_geom_start + world.bowl_geom_count))
    table_geom = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "table"))
    pinc_bid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "pinc_base"))
    wcam_id = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
    return arm_geoms, ee_table_geoms, pad_geoms, bowl_geoms, table_geom, pinc_bid, wcam_id


def _point_to_bowl_cyl_dist(
    pt_w: np.ndarray,
    bx: float,
    by: float,
    bowl_rim_h: float,
    r_bowl: float = BOWL_RADIUS_M,
) -> float:
    """Euclidean distance (m) from a 3D point to the finite cylinder enclosing the bowl."""
    dr = max(0.0, float(np.hypot(float(pt_w[0]) - bx, float(pt_w[1]) - by)) - r_bowl)
    dz = max(0.0, float(pt_w[2]) - float(bowl_rim_h), -float(pt_w[2]))
    return float(np.hypot(dr, dz))


def _audit_state_clearances(
    world: CubeBowlWorld,
    bx: float,
    by: float,
    bowl_rim_h: float,
    audit_ids: tuple[set[int], set[int], set[int], set[int], int, int, int],
) -> tuple[int, int, float]:
    """Count arm-to-bowl / EE-to-table contacts and return min D405/pinc_base bowl clearance (m)."""
    arm_geoms, ee_table_geoms, pad_geoms, bowl_geoms, table_geom, pinc_bid, wcam_id = audit_ids
    bowl_hits = 0
    table_hits = 0
    for ci in range(int(world.data.ncon)):
        c = world.data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in arm_geoms and g2 in bowl_geoms) or (g2 in arm_geoms and g1 in bowl_geoms):
            bowl_hits += 1
        if (g1 in ee_table_geoms and g2 == table_geom) or (g2 in ee_table_geoms and g1 == table_geom):
            table_hits += 1
        elif ((g1 in pad_geoms and g2 == table_geom) or (g2 in pad_geoms and g1 == table_geom)) and float(c.dist) < -0.0015:
            table_hits += 1
    d_pinc = _point_to_bowl_cyl_dist(world.data.xpos[pinc_bid], bx, by, bowl_rim_h)
    if wcam_id >= 0:
        d_cam = _point_to_bowl_cyl_dist(world.data.cam_xpos[wcam_id], bx, by, bowl_rim_h)
        min_clear = min(d_pinc, d_cam)
    else:
        min_clear = d_pinc
    return bowl_hits, table_hits, float(min_clear)


def _world_with_pedestal(
    cx: float = 0.0,
    cy: float = 0.0,
    stand_h: float = 0.0,
) -> CubeBowlWorld:
    """Build CubeBowlWorld from canonical XML with a reusable movable support pedestal."""
    import mujoco

    src_xml = scene_xml_path().read_text(encoding="utf-8")
    init_z = stand_h - PEDESTAL_MAX_H if stand_h > 0.0 else -1.0
    pedestal_xml = (
        f'    <body name="pedestal" pos="{cx:.5f} {cy:.5f} {init_z:.5f}">\n'
        f'      <geom name="pedestal_geom" type="box" size="0.0235 0.0235 {0.5 * PEDESTAL_MAX_H:.5f}" '
        f'pos="0 0 {0.5 * PEDESTAL_MAX_H:.5f}" rgba="0.35 0.35 0.38 1" condim="4" friction="1.2 0.02 0.002"/>\n'
        f"    </body>\n"
    )
    patched = src_xml.replace("  </worldbody>", pedestal_xml + "  </worldbody>")
    # Resolve relative asset paths against the original scene directory.
    scene_dir = scene_xml_path().parent
    patched = patched.replace('file="../bag_clip_bowl/', f'file="{(scene_dir.parent / "bag_clip_bowl").resolve()}/')
    patched = patched.replace('file="table_real_wood.png"', f'file="{(scene_dir / "table_real_wood.png").resolve()}"')
    patched = patched.replace('file="rubiks_cube.png"', f'file="{(scene_dir / "rubiks_cube.png").resolve()}"')
    patched = patched.replace('file="bowl_depth.stl"', f'file="{(scene_dir / "bowl_depth.stl").resolve()}"')
    patched = patched.replace('file="cube_depth.obj"', f'file="{(scene_dir / "cube_depth.obj").resolve()}"')

    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as tf:
        tf.write(patched)
        tmp_path = Path(tf.name)
    try:
        world = CubeBowlWorld.__new__(CubeBowlWorld)
        world.pinc_mujoco = True
        world.model = build_model_with_pinc_mujoco(tmp_path, project_root=project_root())
        for i in range(world.model.ngeom):
            name = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if "jaw" in name or ("pinc_" in name and ("pad" in name or "collision" in name)) or name == "cube_geom":
                world.model.geom_friction[i] = np.array([4.0, 0.25, 0.05], dtype=np.float64)
                world.model.geom_condim[i] = 6
        for i in range(world.model.nmat):
            mname = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
            if "so101" in mname and "sts3215" not in mname:
                world.model.mat_rgba[i] = np.array([0.92, 0.45, 0.22, 1.0], dtype=np.float32)
        world.data = mujoco.MjData(world.model)
        world.qadr = np.array([world.model.joint(name).qposadr[0] for name in JOINT_NAMES], dtype=np.int32)
        world._pinc_coupled_qadr = []
        for jname, sign in (("pinc_left_distal", -1.0), ("pinc_right_proximal", -1.0), ("pinc_right_distal", 1.0)):
            jid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_JOINT, jname))
            if jid >= 0:
                world._pinc_coupled_qadr.append((int(world.model.jnt_qposadr[jid]), sign))
        world.actuators = np.array([world.model.actuator(name).id for name in JOINT_NAMES], dtype=np.int32)
        world.lo, world.hi = world.model.actuator_ctrlrange[world.actuators].T.copy()
        world.cube_body = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "cube"))
        world.bowl_body = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "bowl"))
        world.cube_qadr = int(world.model.jnt_qposadr[world.model.body_jntadr[world.cube_body]])
        world.cube_geom = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"))
        world.bowl_geom_start = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "bowl"))
        world.bowl_geom_start = int(world.model.body_geomadr[world.bowl_body])
        world.bowl_geom_count = int(world.model.body_geomnum[world.bowl_body])
        world._bowl_geom_size0 = np.asarray(
            world.model.geom_size[world.bowl_geom_start : world.bowl_geom_start + world.bowl_geom_count],
            dtype=np.float64,
        ).copy()
        world._bowl_geom_pos0 = np.asarray(
            world.model.geom_pos[world.bowl_geom_start : world.bowl_geom_start + world.bowl_geom_count],
            dtype=np.float64,
        ).copy()
        world.bowl_rim_height_m = world._baseline_bowl_rim_height()
        world._renderer = None
        world._wrist_base_pos = None
        world._wrist_base_quat = None
        apply_match(world)
        return world
    finally:
        tmp_path.unlink(missing_ok=True)


def _world_m_to_urdf_mm(world_xyz_m: np.ndarray, coef_m: np.ndarray) -> np.ndarray:
    """Invert fit_tip_transform(world) affine map from MuJoCo meters to URDF mm."""
    A = np.asarray(coef_m[:3, :3], dtype=np.float64)
    b = np.asarray(coef_m[3, :3], dtype=np.float64)
    return np.linalg.solve(A.T, np.asarray(world_xyz_m, dtype=np.float64) - b)


def _solve_jaw_target(
    world: CubeBowlWorld,
    coef_m: np.ndarray,
    target_jaw_m: np.ndarray,
    seed_q: np.ndarray,
    *,
    gripper: float,
) -> np.ndarray:
    """Solve IK so MuJoCo _jaw_center lands near target_jaw_m (compensating pad offset)."""
    adj = np.asarray(target_jaw_m, dtype=np.float64).copy()
    q = seed_q.copy()
    for _ in range(8):
        urdf_mm = _world_m_to_urdf_mm(adj, coef_m)
        q, _ = solve_to_target(urdf_mm, q, gripper=gripper, roll=-4.7)
        world.set_arm(q)
        err_m = np.asarray(target_jaw_m, dtype=np.float64) - _jaw_center(world)
        if float(np.linalg.norm(err_m)) < 0.002:
            break
        adj += 0.75 * err_m
    return np.asarray(q, dtype=np.float32)


def _interp_waypoints(waypoints: list[tuple[np.ndarray, int]]) -> list[np.ndarray]:
    traj: list[np.ndarray] = []
    for (q0, _), (q1, n_steps) in zip(waypoints[:-1], waypoints[1:]):
        for k in range(1, n_steps + 1):
            a = k / float(n_steps)
            traj.append(((1.0 - a) * q0 + a * q1).astype(np.float32))
    return traj


def generate_elevated_pnp_dataset(
    dest: str = "so101_rubiks_cube_bowl_sim_elevated",
    n_episodes: int = 10,
    seed: int = 123,
) -> dict[str, Any]:
    """Generate elevated-cube PnP episodes and save a live example video."""
    import cv2

    root = project_root()
    dest_root = root / "data" / "datasets" / dest
    if dest_root.exists():
        shutil.rmtree(dest_root)

    h, w_px, fps = 480, 640, 15
    meta = DatasetMeta(
        name=dest,
        fps=fps,
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_names=["wrist", "overhead"],
        camera_width=w_px,
        camera_height=h,
        task="Place elevated Rubik's cube in a bowl",
        episode_count=0,
        use_depth=False,
    )
    out = SO101Dataset.create(dest_root, meta)
    rng = np.random.default_rng(seed)
    tags = ["method_elevated_pnp_ik", "framework_so101", "cube_bowl_sim", "elevated"]

    saved = 0
    results: list[dict[str, Any]] = []
    best_frames: list[np.ndarray] | None = None
    best_meta: dict[str, Any] | None = None

    for ep_i in range(n_episodes):
        cx = float(rng.uniform(0.20, 0.27))
        cy = float(rng.uniform(0.08, 0.17))
        stand_h = float(rng.uniform(0.025, 0.065))
        yaw = float(rng.uniform(-35.0, 35.0))
        bx = float(rng.uniform(0.24, 0.29))
        by = float(rng.uniform(-0.11, -0.06))
        cz = stand_h + CUBE_HALF_M

        world = _world_with_pedestal(cx, cy, stand_h)
        try:
            coef = fit_tip_transform(world)
            q_hover = _solve_jaw_target(world, coef, np.array([cx, cy, cz + 0.085]), REST_Q, gripper=GRIPPER_OPEN_CMD)
            q_grasp = _solve_jaw_target(world, coef, np.array([cx, cy, cz + 0.004]), q_hover, gripper=GRIPPER_OPEN_CMD)
            q_close = q_grasp.copy()
            q_close[5] = 94.0
            q_lift = _solve_jaw_target(world, coef, np.array([cx, cy, cz + 0.095]), q_close, gripper=94.0)
            q_carry = _solve_jaw_target(world, coef, np.array([bx, by, 0.145]), q_lift, gripper=94.0)
            q_place = _solve_jaw_target(world, coef, np.array([bx, by, 0.085]), q_carry, gripper=94.0)
            q_open = q_place.copy()
            q_open[5] = GRIPPER_OPEN_CMD
            q_retreat = q_carry.copy()
            q_retreat[5] = GRIPPER_OPEN_CMD

            traj = _interp_waypoints(
                [
                    (REST_Q, 1),
                    (q_hover, 35),
                    (q_grasp, 25),
                    (q_close, 16),
                    (q_close, 8),
                    (q_lift, 25),
                    (q_carry, 35),
                    (q_place, 22),
                    (q_open, 14),
                    (q_retreat, 20),
                    (REST_Q, 30),
                ]
            )

            world.set_bowl_xy(np.array([bx, by], dtype=np.float64))
            world.set_cube(np.array([cx, cy, cz], dtype=np.float64), yaw_deg=yaw)
            world.set_arm(REST_Q)

            frames: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
            vis_frames: list[np.ndarray] = []
            for step_i, cmd in enumerate(traj):
                world.step_toward(cmd, steps=6)
                q_deg = sim_arm_to_live_deg(np.rad2deg(world.data.qpos[world.qadr[:5]]))
                q_out = np.array([*q_deg, _hold_command(world)], dtype=np.float32)
                wrist_rgb = _render(world, "wrist_cam", h, w_px)
                over_rgb = _render(world, "overhead", h, w_px)
                if wrist_rgb is None or over_rgb is None:
                    raise RuntimeError("sim render failed")
                frames.append((q_out, cmd, float(step_i) / fps, wrist_rgb.copy(), over_rgb.copy()))
                o_bgr = cv2.resize(cv2.cvtColor(over_rgb, cv2.COLOR_RGB2BGR), (640, 480))
                w_bgr = cv2.resize(cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), (640, 480))
                pair = np.concatenate([o_bgr, w_bgr], axis=1)
                cv2.putText(
                    pair,
                    f"Elevated PnP #{ep_i} cube=({cx:.2f},{cy:.2f},{cz:.3f}) step={step_i}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                vis_frames.append(pair)

            dist_mm = float(np.linalg.norm(world.cube_pos()[:2] - world.bowl_pos()[:2]) * 1000.0)
            end_z_mm = float(world.cube_pos()[2] * 1000.0)
            placed = dist_mm <= 60.0 and end_z_mm >= 18.0
            rec = {
                "ep": ep_i,
                "cube_xyz": [round(cx, 3), round(cy, 3), round(cz, 3)],
                "stand_mm": round(stand_h * 1000.0, 1),
                "bowl_xy": [round(bx, 3), round(by, 3)],
                "placed": placed,
                "bowl_dist_mm": round(dist_mm, 1),
            }
            results.append(rec)
            print(f"ep{ep_i}: stand={rec['stand_mm']}mm placed={placed} dist={rec['bowl_dist_mm']}mm", flush=True)
            if placed:
                idx = out.next_episode_index()
                writer = EpisodeWriter(out, idx, source="elevated_pnp", tags=tags)
                for q_out, cmd, ts, wrist_rgb, over_rgb in frames:
                    writer.add_frame(state=q_out, action=cmd, timestamp=ts, images={"wrist": wrist_rgb, "overhead": over_rgb})
                writer.save()
                saved += 1
                if best_frames is None or dist_mm < float(best_meta["bowl_dist_mm"]):
                    best_frames = vis_frames
                    best_meta = rec
        finally:
            _close_renderers()
            world.close()

    if saved > 0:
        write_stats(out.root, compute_stats(out))

    out_dir = root / "outputs" / "ik_pick" / "episode_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    if best_frames:
        vid_path = out_dir / "elevated_pnp.mp4"
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (1280, 480))
        for f in best_frames:
            vw.write(f)
        vw.release()
        idxs = [0, len(best_frames) // 4, len(best_frames) // 2, (3 * len(best_frames)) // 4, len(best_frames) - 1]
        cv2.imwrite(str(out_dir / "elevated_pnp_sheet.jpg"), np.concatenate([best_frames[i] for i in idxs], axis=0))

    return {"dest": str(dest_root), "saved": saved, "total": n_episodes, "best": best_meta, "results": results}


def _set_pedestal(
    world: CubeBowlWorld,
    cx: float,
    cy: float,
    stand_h: float,
    ped_hx: float = 0.0235,
    ped_hy: float = 0.0235,
    rgba: tuple[float, float, float, float] = (0.35, 0.35, 0.38, 1.0),
) -> None:
    """Move, resize, and color the pedestal so its top sits at stand_h, or hide it."""
    import mujoco

    bid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "pedestal"))
    gid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "pedestal_geom"))
    if stand_h > 0.0:
        new_size = np.array([ped_hx, ped_hy, 0.5 * PEDESTAL_MAX_H], dtype=np.float64)
        world.model.geom_size[gid] = new_size
        world.model.geom_rbound[gid] = float(np.linalg.norm(new_size))
        world.model.geom_rgba[gid] = np.array(rgba, dtype=np.float32)
        world.model.body_pos[bid] = np.array([cx, cy, stand_h - PEDESTAL_MAX_H], dtype=np.float64)
    else:
        world.model.body_pos[bid] = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _randomize_scene_appearance(
    world: CubeBowlWorld,
    rng: np.random.Generator,
    base_over_pos: np.ndarray,
    base_over_fovy: float,
) -> None:
    """Randomize table wood tone, bowl shade, lighting, and slight overhead camera jitter."""
    import mujoco

    for i in range(world.model.nmat):
        mname = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if mname == "table":
            world.model.mat_rgba[i] = np.array(
                [
                    float(rng.uniform(0.42, 0.66)),
                    float(rng.uniform(0.32, 0.52)),
                    float(rng.uniform(0.22, 0.40)),
                    1.0,
                ],
                dtype=np.float32,
            )
        elif mname == "bowl":
            b = float(rng.uniform(0.56, 0.84))
            world.model.mat_rgba[i] = np.array(
                [b, float(np.clip(b + rng.uniform(-0.02, 0.02), 0.5, 0.9)), float(np.clip(b + rng.uniform(-0.04, 0.01), 0.48, 0.88)), 1.0],
                dtype=np.float32,
            )

    if world.model.nlight > 0:
        world.model.light_pos[0] = np.array(
            [0.2 + float(rng.uniform(-0.22, 0.22)), float(rng.uniform(-0.22, 0.22)), float(rng.uniform(0.95, 1.45))],
            dtype=np.float64,
        )
        d = float(rng.uniform(0.45, 0.82))
        world.model.light_diffuse[0] = np.array([d, d, d], dtype=np.float32)
    world.model.vis.headlight.ambient[:] = float(rng.uniform(0.22, 0.40))
    world.model.vis.headlight.diffuse[:] = float(rng.uniform(0.40, 0.62))

    oid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
    if oid >= 0:
        world.model.cam_pos[oid] = base_over_pos + rng.uniform(-0.015, 0.015, size=3)
        world.model.cam_fovy[oid] = base_over_fovy + float(rng.uniform(-2.0, 2.0))


def _seg_dist_2d(ax: float, ay: float, cx: float, cy: float, px: float, py: float) -> tuple[float, float, float]:
    """Return (dist, closest_x, closest_y) from (px, py) to segment (ax, ay)-(cx, cy)."""
    abx, aby = cx - ax, cy - ay
    denom = abx * abx + aby * aby
    t = float(np.clip(((px - ax) * abx + (py - ay) * aby) / max(denom, 1e-9), 0.0, 1.0))
    qx, qy = ax + t * abx, ay + t * aby
    return float(np.hypot(px - qx, py - qy)), qx, qy


def _run_pnp_episode(
    world: CubeBowlWorld,
    coef: np.ndarray,  # noqa: ARG001 (kept for caller compatibility)
    *,
    cx: float,
    cy: float,
    stand_h: float,
    cube_half_m: float,
    ped_hx: float,
    ped_hy: float,
    ped_rgba: tuple[float, float, float, float],
    bowl_rim_h: float,
    yaw: float,
    bx: float,
    by: float,
    h: int,
    w_px: int,
    fps: int,
    return_metrics: bool = False,
    include_base_cam: bool = False,
) -> tuple[Any, ...]:
    """Run one dexterous, bowl-safe IK pick-and-place episode on the reusable world."""
    import mujoco

    cz = stand_h + cube_half_m
    lo4, hi4 = _arm_joint_bounds_4()
    audit_ids = _geom_sets_for_audit(world)

    mujoco.mj_resetData(world.model, world.data)
    _set_pedestal(world, cx, cy, stand_h, ped_hx=ped_hx, ped_hy=ped_hy, rgba=ped_rgba)
    world.set_bowl_rim_height(bowl_rim_h)
    world.set_bowl_xy(np.array([bx, by], dtype=np.float64))
    world.set_cube(np.array([2.0, 2.0, 0.02], dtype=np.float64), yaw_deg=0.0)

    tiers = (
        (0.000, 0.000, 0.035),
        (0.015, 0.012, 0.060),
        (0.030, 0.022, 0.085),
    )

    best_traj: list[np.ndarray] | None = None
    best_pre_score: tuple[int, int, float] | None = None
    best_roll_pick = -4.7
    chosen_tier = 0

    for tier_idx, (dz_safe, dz_place, w_pitch) in enumerate(tiers):
        safe_z = max(cz + 0.115, bowl_rim_h + 0.110, 0.170) + dz_safe
        place_z = max(0.094, bowl_rim_h + 0.036) + dz_place
        grasp_z = cz + 0.003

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
        roll_pick = _align_wrist_roll_to_cube_yaw(world, q_grasp_raw, yaw)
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
        safe_pad_z = stand_h + 0.0185
        if min_pad_z < safe_pad_z:
            lift_adj = min(0.005, safe_pad_z - min_pad_z)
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

        # Avoid bowl on transit from REST_Q (~0.09, 0.0) to pick if bowl sits near path.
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
            q_avoid_pick, _ = _solve_dexterous_jaw_ik(
                world,
                np.array([mx, my, safe_z + 0.020]),
                REST_Q,
                gripper=GRIPPER_OPEN_CMD,
                wrist_roll=0.5 * (-4.7 + roll_pick),
                lo4=lo4,
                hi4=hi4,
                w_pitch=w_pitch,
            )
            pre_pick_wps.append((q_avoid_pick, 16))
            pre_pick_wps.append((q_pre_pick, 14))
        else:
            pre_pick_wps.append((q_pre_pick, 22))

        q_close = q_grasp.copy()
        q_close[5] = 94.0
        q_lift, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([cx, cy, safe_z]),
            q_close,
            gripper=94.0,
            wrist_roll=roll_pick,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_mid_carry, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([0.5 * (cx + bx), 0.5 * (cy + by), safe_z + 0.015]),
            q_lift,
            gripper=94.0,
            wrist_roll=0.5 * (roll_pick - 4.7),
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_carry, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([bx, by, safe_z]),
            q_mid_carry,
            gripper=94.0,
            wrist_roll=-4.7,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_place, _ = _solve_dexterous_jaw_ik(
            world,
            np.array([bx, by, place_z]),
            q_carry,
            gripper=94.0,
            wrist_roll=-4.7,
            lo4=lo4,
            hi4=hi4,
            w_pitch=w_pitch,
        )
        q_open = q_place.copy()
        q_open[5] = GRIPPER_OPEN_CMD
        q_retreat = q_carry.copy()
        q_retreat[5] = GRIPPER_OPEN_CMD

        retreat_wps: list[tuple[np.ndarray, int]] = [(q_open, 12), (q_retreat, 18)]
        if float(np.hypot(bx - 0.10, by)) > 0.16:
            q_return_mid, _ = _solve_dexterous_jaw_ik(
                world,
                np.array([0.5 * (bx + 0.10), 0.5 * by, safe_z]),
                q_retreat,
                gripper=GRIPPER_OPEN_CMD,
                wrist_roll=-4.7,
                lo4=lo4,
                hi4=hi4,
                w_pitch=w_pitch,
            )
            retreat_wps.append((q_return_mid, 14))
        retreat_wps.append((REST_Q, 22))

        wps: list[tuple[np.ndarray, int]] = [
            *pre_pick_wps,
            (q_hover, 14),
            (q_grasp, 20),
            (q_close, 14),
            (q_close, 8),
            (q_lift, 20),
            (q_mid_carry, 16),
            (q_carry, 16),
            (q_place, 18),
            *retreat_wps,
        ]
        traj = _interp_waypoints(wps)

        # Fast kinematic pre-screen for bowl/table collisions before physics/rendering.
        b_hits_tot = 0
        t_hits_tot = 0
        min_clr = float("inf")
        for cmd in traj[::2]:
            world.set_arm(cmd)
            bh, th, clr = _audit_state_clearances(world, bx, by, bowl_rim_h, audit_ids)
            b_hits_tot += bh
            t_hits_tot += th
            if clr < min_clr:
                min_clr = clr
        score = (b_hits_tot, t_hits_tot, -min_clr)
        if best_pre_score is None or score < best_pre_score:
            best_pre_score = score
            best_traj = traj
            best_roll_pick = roll_pick
            chosen_tier = tier_idx
        if b_hits_tot == 0 and t_hits_tot == 0 and min_clr >= 0.018:
            break

    assert best_traj is not None
    mujoco.mj_resetData(world.model, world.data)
    world.set_bowl_xy(np.array([bx, by], dtype=np.float64))
    world.set_cube(np.array([cx, cy, cz], dtype=np.float64), yaw_deg=yaw)
    world.set_arm(REST_Q)

    frames: list[tuple[Any, ...]] = []
    total_bowl_contacts = 0
    total_table_contacts = 0
    min_d405_clear_m = float("inf")
    for step_i, cmd in enumerate(best_traj):
        world.step_toward(cmd, steps=6)
        bh, th, clr = _audit_state_clearances(world, bx, by, bowl_rim_h, audit_ids)
        total_bowl_contacts += bh
        total_table_contacts += th
        if clr < min_d405_clear_m:
            min_d405_clear_m = clr

        q_deg = sim_arm_to_live_deg(np.rad2deg(world.data.qpos[world.qadr[:5]]))
        q_out = np.array([*q_deg, _hold_command(world)], dtype=np.float32)
        wrist_rgb = _render(world, "wrist_cam", h, w_px)
        over_rgb = _render(world, "overhead", h, w_px)
        if wrist_rgb is None or over_rgb is None:
            raise RuntimeError("sim render failed")
        if include_base_cam:
            base_rgb = _render(world, "base", h, w_px)
            if base_rgb is None:
                raise RuntimeError("sim base render failed")
            frames.append((q_out, cmd, float(step_i) / fps, wrist_rgb.copy(), over_rgb.copy(), base_rgb.copy()))
        else:
            frames.append((q_out, cmd, float(step_i) / fps, wrist_rgb.copy(), over_rgb.copy()))

    dist_mm = float(np.linalg.norm(world.cube_pos()[:2] - world.bowl_pos()[:2]) * 1000.0)
    end_z_mm = float(world.cube_pos()[2] * 1000.0)
    min_d405_clear_mm = float(min_d405_clear_m * 1000.0)
    placed = (
        dist_mm <= 48.0
        and 14.0 <= end_z_mm <= 55.0
        and total_bowl_contacts == 0
        and total_table_contacts == 0
        and min_d405_clear_mm >= 15.0
    )
    if return_metrics:
        metrics = {
            "bowl_contacts": total_bowl_contacts,
            "table_contacts": total_table_contacts,
            "min_d405_clear_mm": round(min_d405_clear_mm, 1),
            "end_z_mm": round(end_z_mm, 1),
            "roll_pick_deg": round(best_roll_pick, 1),
            "tier": chosen_tier,
        }
        return placed, dist_mm, frames, frames[0][4], frames[-1][4], metrics
    return placed, dist_mm, frames, frames[0][4], frames[-1][4]


def generate_mixed_pnp_dataset(
    dest: str = "so101_rubiks_cube_bowl_sim_200",
    n_elevated: int = 100,
    n_normal: int = 100,
    seed: int = 2026,
    real_setup: bool = True,
) -> dict[str, Any]:
    """Generate n_elevated + n_normal PnP episodes at random table spots and save head start/end image."""
    import cv2
    import mujoco

    root = project_root()
    dest_root = root / "data" / "datasets" / dest
    if dest_root.exists():
        shutil.rmtree(dest_root)

    h, w_px, fps = 480, 640, 15
    meta = DatasetMeta(
        name=dest,
        fps=fps,
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_names=["wrist", "overhead"],
        camera_width=w_px,
        camera_height=h,
        task="Place Rubik's cube in a bowl",
        episode_count=0,
        use_depth=False,
    )
    out = SO101Dataset.create(dest_root, meta)
    rng = np.random.default_rng(seed)

    schedule = [True] * n_elevated + [False] * n_normal
    rng.shuffle(schedule)

    cube_half_m = CUBE_HALF_M
    world = _world_with_pedestal(0.0, 0.0, 0.0)
    oid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
    base_over_pos = world.model.cam_pos[oid].copy() if oid >= 0 else np.array([0.25736, -0.0774, 0.795])
    base_over_fovy = float(world.model.cam_fovy[oid]) if oid >= 0 else 38.1
    coef = fit_tip_transform(world)

    saved_elevated = 0
    saved_normal = 0
    attempts = 0
    best_normal_pair: tuple[dict[str, Any], np.ndarray, np.ndarray] | None = None
    best_elevated_pair: tuple[dict[str, Any], np.ndarray, np.ndarray] | None = None
    sample_heads: list[tuple[int, str, np.ndarray]] = []

    try:
        for is_elevated in schedule:
            while True:
                attempts += 1
                cx = float(rng.uniform(0.15, 0.31))
                cy = float(rng.uniform(-0.16, 0.16))
                bx = float(rng.uniform(0.15, 0.31))
                by = float(rng.uniform(-0.16, 0.16))
                rc = float(np.hypot(cx, cy))
                rb = float(np.hypot(bx, by))
                if not (0.16 <= rc <= 0.33 and 0.16 <= rb <= 0.33):
                    continue
                if float(np.hypot(cx - bx, cy - by)) < 0.130:
                    continue

                stand_h = float(rng.uniform(0.015, 0.070)) if is_elevated else 0.0
                ped_hx = float(rng.uniform(0.018, 0.038))
                ped_hy = float(rng.uniform(0.018, 0.038))
                base_c = float(rng.uniform(0.22, 0.65))
                ped_rgba = (
                    float(np.clip(base_c + rng.uniform(-0.06, 0.06), 0.15, 0.75)),
                    float(np.clip(base_c + rng.uniform(-0.06, 0.06), 0.15, 0.75)),
                    float(np.clip(base_c + rng.uniform(-0.06, 0.06), 0.15, 0.75)),
                    1.0,
                )
                bowl_rim_h = 0.060
                yaw = float(rng.uniform(-90.0, 90.0))
                _randomize_scene_appearance(world, rng, base_over_pos, base_over_fovy)

                placed, dist_mm, frames, head_start, head_end = _run_pnp_episode(
                    world,
                    coef,
                    cx=cx,
                    cy=cy,
                    stand_h=stand_h,
                    cube_half_m=cube_half_m,
                    ped_hx=ped_hx,
                    ped_hy=ped_hy,
                    ped_rgba=ped_rgba,
                    bowl_rim_h=bowl_rim_h,
                    yaw=yaw,
                    bx=bx,
                    by=by,
                    h=h,
                    w_px=w_px,
                    fps=fps,
                )
                if not placed:
                    print(
                        f"retry ({'elevated' if is_elevated else 'normal'}): "
                        f"cube=({cx:.3f},{cy:.3f},{stand_h*1000:.1f}mm) bowl=({bx:.3f},{by:.3f}) dist={dist_mm:.1f}mm",
                        flush=True,
                    )
                    continue

                idx = out.next_episode_index()
                tags = [
                    "method_ik_pnp",
                    "framework_so101",
                    "cube_bowl_sim",
                    "elevated" if is_elevated else "normal",
                ]
                writer = EpisodeWriter(
                    out,
                    idx,
                    source="elevated_pnp" if is_elevated else "normal_pnp",
                    tags=tags,
                )
                for q_out, cmd, ts, wrist_rgb, over_rgb in frames:
                    writer.add_frame(
                        state=q_out,
                        action=cmd,
                        timestamp=ts,
                        images={"wrist": wrist_rgb, "overhead": over_rgb},
                    )
                writer.save()

                if is_elevated:
                    saved_elevated += 1
                else:
                    saved_normal += 1
                total_saved = saved_elevated + saved_normal

                rec = {
                    "ep": idx,
                    "kind": "elevated" if is_elevated else "normal",
                    "cube_xyz": [round(cx, 3), round(cy, 3), round(stand_h + cube_half_m, 3)],
                    "stand_mm": round(stand_h * 1000.0, 1),
                    "box_mm": [round(2 * ped_hx * 1000.0, 1), round(2 * ped_hy * 1000.0, 1)],
                    "bowl_rim_mm": round(bowl_rim_h * 1000.0, 1),
                    "bowl_xy": [round(bx, 3), round(by, 3)],
                    "bowl_dist_mm": round(dist_mm, 1),
                }
                if len(sample_heads) < 16 and (idx % max(1, (n_elevated + n_normal) // 16) == 0):
                    sample_heads.append((idx, rec["kind"], head_start.copy()))
                if is_elevated and (best_elevated_pair is None or dist_mm < float(best_elevated_pair[0]["bowl_dist_mm"])):
                    best_elevated_pair = (rec, head_start.copy(), head_end.copy())
                if (not is_elevated) and (best_normal_pair is None or dist_mm < float(best_normal_pair[0]["bowl_dist_mm"])):
                    best_normal_pair = (rec, head_start.copy(), head_end.copy())

                if total_saved % 10 == 0 or total_saved == 1:
                    print(
                        f"[{total_saved}/{n_elevated + n_normal}] ep={idx} {rec['kind']} "
                        f"cube=({cx:.2f},{cy:.2f}) bowl=({bx:.2f},{by:.2f}) "
                        f"stand={rec['stand_mm']}mm dist={rec['bowl_dist_mm']}mm (attempts={attempts})",
                        flush=True,
                    )
                break
    finally:
        _close_renderers()
        world.close()

    write_stats(out.root, compute_stats(out))

    out_dir = root / "outputs" / "ik_pick" / "episode_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[np.ndarray] = []
    for label, pair in (("Normal", best_normal_pair), ("Elevated", best_elevated_pair)):
        if pair is None:
            continue
        rec, s_rgb, e_rgb = pair
        s_bgr = cv2.cvtColor(s_rgb, cv2.COLOR_RGB2BGR)
        e_bgr = cv2.cvtColor(e_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(
            s_bgr,
            f"{label} ep{rec['ep']} START (stand={rec['stand_mm']}mm)",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            e_bgr,
            f"{label} ep{rec['ep']} COMPLETION (dist={rec['bowl_dist_mm']}mm)",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        rows.append(np.concatenate([s_bgr, e_bgr], axis=1))
    head_img_path = out_dir / "head_start_end_200.jpg"
    if rows:
        cv2.imwrite(str(head_img_path), np.concatenate(rows, axis=0))

    if len(sample_heads) == 16:
        tiles = []
        for ep_i, kind, rgb in sample_heads:
            tile = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (320, 240))
            cv2.putText(tile, f"ep{ep_i} ({kind[:4]})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tiles.append(tile)
        grid = np.concatenate([np.concatenate(tiles[r * 4 : (r + 1) * 4], axis=1) for r in range(4)], axis=0)
        cv2.imwrite(str(out_dir / "head_grid_16.jpg"), grid)

    return {
        "dest": str(dest_root),
        "saved_total": saved_elevated + saved_normal,
        "saved_elevated": saved_elevated,
        "saved_normal": saved_normal,
        "attempts": attempts,
        "head_start_end_img": str(head_img_path),
        "best_normal": best_normal_pair[0] if best_normal_pair else None,
        "best_elevated": best_elevated_pair[0] if best_elevated_pair else None,
    }


def _deranged_grid_pairs(
    pts: list[tuple[float, float]],
    rng: np.random.Generator,
    min_sep: float = 0.135,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Pair every grid point as a cube spot with a distinct valid bowl spot."""
    n = len(pts)
    for _ in range(200):
        perm = rng.permutation(n)
        ok = True
        for i in range(n):
            cx, cy = pts[i]
            bx, by = pts[int(perm[i])]
            if float(np.hypot(cx - bx, cy - by)) < min_sep:
                ok = False
                break
        if ok:
            return [(pts[i], pts[int(perm[i])]) for i in range(n)]
    # Greedy fallback with backtracking-free swap repair.
    order = list(rng.permutation(n))
    for i in range(n):
        cx, cy = pts[i]
        if float(np.hypot(cx - pts[order[i]][0], cy - pts[order[i]][1])) >= min_sep:
            continue
        for j in range(n):
            if j == i:
                continue
            cand_b = pts[order[j]]
            swap_b = pts[order[i]]
            if (
                float(np.hypot(cx - cand_b[0], cy - cand_b[1])) >= min_sep
                and float(np.hypot(pts[j][0] - swap_b[0], pts[j][1] - swap_b[1])) >= min_sep
            ):
                order[i], order[j] = order[j], order[i]
                break
    return [(pts[i], pts[order[i]]) for i in range(n)]


def _pair_cube_and_bowl_pts(
    cube_pts: list[tuple[float, float]],
    bowl_pts: list[tuple[float, float]],
    rng: np.random.Generator,
    min_sep: float = 0.145,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Pair each cube grid cell with a valid bowl grid cell (balanced, min_sep apart)."""
    n = len(cube_pts)
    pool: list[tuple[float, float]] = []
    while len(pool) < n:
        perm = rng.permutation(len(bowl_pts))
        pool.extend(bowl_pts[int(k)] for k in perm)
    pool = pool[:n]

    for i in range(n):
        cx, cy = cube_pts[i]
        bx, by = pool[i]
        if float(np.hypot(cx - bx, cy - by)) >= min_sep:
            continue
        swapped = False
        for j in range(n):
            if j == i:
                continue
            cand_b = pool[j]
            swap_b = pool[i]
            if (
                float(np.hypot(cx - cand_b[0], cy - cand_b[1])) >= min_sep
                and float(np.hypot(cube_pts[j][0] - swap_b[0], cube_pts[j][1] - swap_b[1])) >= min_sep
            ):
                pool[i], pool[j] = pool[j], pool[i]
                swapped = True
                break
        if not swapped:
            cands = [b for b in bowl_pts if float(np.hypot(cx - b[0], cy - b[1])) >= min_sep]
            pool[i] = cands[int(rng.integers(0, len(cands)))]
    return [(cube_pts[i], pool[i]) for i in range(n)]


def generate_grid_pnp_dataset(
    dest: str = "so101_rubiks_cube_bowl_sim_box4x4x25",
    z_levels_m: tuple[float, ...] = (0.0, 0.025),
    box_size_m: tuple[float, float, float] | None = DEFAULT_BOX_SIZE_M,
    grid_step_m: float = 0.05,
    include_base_cam: bool = False,
    seed: int = 2029,
    replay_every: int = 0,
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Generate episodes covering every reachable grid (x,y) working-zone cell at each Z level."""
    import time
    import cv2
    import mujoco
    from so101.sim.live_calibrate_scene import _draw_notched_3d_zone
    from so101.sim.view_match import _project

    root = project_root()
    dest_root = root / "data" / "datasets" / dest
    if dest_root.exists():
        shutil.rmtree(dest_root)

    grid_step_m = float(grid_step_m)
    nx = int(np.floor((OP_BOX_X[1] - OP_BOX_X[0] + 1e-9) / grid_step_m)) + 1
    xs = [round(OP_BOX_X[0] + grid_step_m * ix, 4) for ix in range(nx)]
    ny = int(np.floor((OP_BOX_Y[1] - OP_BOX_Y[0] + 1e-9) / grid_step_m)) + 1
    span_y = (ny - 1) * grid_step_m
    y_start = 0.5 * (OP_BOX_Y[0] + OP_BOX_Y[1] - span_y)
    ys = [round(y_start + grid_step_m * iy, 4) for iy in range(ny)]

    pts: list[tuple[float, float]] = []
    bowl_pts: list[tuple[float, float]] = []
    for wx in xs:
        for wy in ys:
            if in_working_zone(wx, wy) and 0.14 <= float(np.hypot(wx, wy)) <= 0.49:
                pts.append((wx, wy))
            if is_valid_bowl_xy(wx, wy):
                bowl_pts.append((wx, wy))

    rng = np.random.default_rng(seed)
    tasks: list[tuple[float, float, float, float, float]] = []
    for z in z_levels_m:
        for (cx, cy), (bx, by) in _pair_cube_and_bowl_pts(pts, bowl_pts, rng, min_sep=0.145):
            tasks.append((cx, cy, z, bx, by))
    rng.shuffle(tasks)
    if max_episodes is not None:
        tasks = tasks[: max(0, int(max_episodes))]

    h, w_px, fps = 480, 640, 15
    cam_names = ["wrist", "overhead", "base"] if include_base_cam else ["wrist", "overhead"]
    meta = DatasetMeta(
        name=dest,
        fps=fps,
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_names=cam_names,
        camera_width=w_px,
        camera_height=h,
        task="Place Rubik's cube in a bowl",
        episode_count=0,
        use_depth=False,
    )
    out = SO101Dataset.create(dest_root, meta)

    world = _world_with_pedestal(0.0, 0.0, 0.0)
    oid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
    base_over_pos = world.model.cam_pos[oid].copy() if oid >= 0 else np.array([0.25736, -0.0774, 0.795])
    base_over_fovy = float(world.model.cam_fovy[oid]) if oid >= 0 else 38.1
    coef = fit_tip_transform(world)

    saved = 0
    attempts = 0
    replayed = 0
    total_bowl_contacts = 0
    overall_min_d405_clear_mm = float("inf")
    saved_records: list[dict[str, Any]] = []
    best_normal_pair: tuple[dict[str, Any], np.ndarray, np.ndarray] | None = None
    best_elevated_pair: tuple[dict[str, Any], np.ndarray, np.ndarray] | None = None
    demo_frames: list[tuple[Any, ...]] | None = None
    demo_meta: dict[str, Any] | None = None
    sample_heads: list[tuple[int, str, np.ndarray]] = []
    coverage_bgr: np.ndarray | None = None
    step_cm = int(round(grid_step_m * 100.0))

    follower = None
    if replay_every > 0:
        from so101.config import load_ports
        from so101.hardware import make_follower
        from so101.home import install_shutdown_interrupt

        install_shutdown_interrupt()
        follower = make_follower(load_ports(), camera=None, with_cameras=False)
        follower.connect()
        print(f"[robot] Follower connected; will replay 1 in every {replay_every} episodes live.", flush=True)

    try:
        for cx, cy, stand_h, bx_init, by_init in tasks:
            bx, by = bx_init, by_init
            for retry_i in range(6):
                attempts += 1
                if retry_i > 0:
                    cands = [p for p in bowl_pts if float(np.hypot(cx - p[0], cy - p[1])) >= 0.145]
                    if cands:
                        bx, by = cands[int(rng.integers(0, len(cands)))]
                if box_size_m is not None:
                    ped_hx = 0.5 * float(box_size_m[0])
                    ped_hy = 0.5 * float(box_size_m[1])
                else:
                    ped_hx = float(rng.uniform(0.018, 0.038))
                    ped_hy = float(rng.uniform(0.018, 0.038))
                base_c = float(rng.uniform(0.22, 0.65))
                ped_rgba = (
                    float(np.clip(base_c + rng.uniform(-0.06, 0.06), 0.15, 0.75)),
                    float(np.clip(base_c + rng.uniform(-0.06, 0.06), 0.15, 0.75)),
                    float(np.clip(base_c + rng.uniform(-0.06, 0.06), 0.15, 0.75)),
                    1.0,
                )
                bowl_rim_h = BOWL_HEIGHT_M
                yaw = float(rng.uniform(-90.0, 90.0))
                _randomize_scene_appearance(world, rng, base_over_pos, base_over_fovy)

                placed, dist_mm, frames, head_start, head_end, ep_metrics = _run_pnp_episode(
                    world,
                    coef,
                    cx=cx,
                    cy=cy,
                    stand_h=stand_h,
                    cube_half_m=CUBE_HALF_M,
                    ped_hx=ped_hx,
                    ped_hy=ped_hy,
                    ped_rgba=ped_rgba,
                    bowl_rim_h=bowl_rim_h,
                    yaw=yaw,
                    bx=bx,
                    by=by,
                    h=h,
                    w_px=w_px,
                    fps=fps,
                    return_metrics=True,
                    include_base_cam=include_base_cam,
                )
                if not placed:
                    continue

                total_bowl_contacts += int(ep_metrics["bowl_contacts"])
                if float(ep_metrics["min_d405_clear_mm"]) < overall_min_d405_clear_mm:
                    overall_min_d405_clear_mm = float(ep_metrics["min_d405_clear_mm"])

                idx = out.next_episode_index()
                is_elevated = stand_h > 0.0
                kind = "box4x4x25" if is_elevated else "normal"
                writer = EpisodeWriter(
                    out,
                    idx,
                    source="grid_box4x4x25" if is_elevated else "grid_normal",
                    tags=["method_ik_pnp", "framework_so101", "cube_bowl_sim", f"grid_{step_cm}cm", "dexterous", kind],
                )
                for fr in frames:
                    q_out, cmd, ts, wrist_rgb, over_rgb = fr[0], fr[1], fr[2], fr[3], fr[4]
                    imgs = {"wrist": wrist_rgb, "overhead": over_rgb}
                    if include_base_cam:
                        imgs["base"] = fr[5]
                    writer.add_frame(state=q_out, action=cmd, timestamp=ts, images=imgs)
                writer.save()
                saved += 1

                rec = {
                    "ep": idx,
                    "kind": kind,
                    "cube_xyz": [round(cx, 3), round(cy, 3), round(stand_h + CUBE_HALF_M, 3)],
                    "stand_mm": round(stand_h * 1000.0, 1),
                    "box_mm": [round(2000.0 * ped_hx, 1), round(2000.0 * ped_hy, 1), round(stand_h * 1000.0, 1)],
                    "bowl_xy": [round(bx, 3), round(by, 3)],
                    "bowl_dist_mm": round(dist_mm, 1),
                    "bowl_contacts": ep_metrics["bowl_contacts"],
                    "min_d405_clear_mm": ep_metrics["min_d405_clear_mm"],
                    "roll_pick_deg": ep_metrics["roll_pick_deg"],
                }
                saved_records.append(rec)
                if len(sample_heads) < 16 and (saved == 1 or saved % max(1, len(tasks) // 16) == 0):
                    sample_heads.append((idx, kind, head_start.copy()))
                if is_elevated and (best_elevated_pair is None or dist_mm < float(best_elevated_pair[0]["bowl_dist_mm"])):
                    best_elevated_pair = (rec, head_start.copy(), head_end.copy())
                    demo_frames = frames
                    demo_meta = rec
                if (not is_elevated) and (best_normal_pair is None or dist_mm < float(best_normal_pair[0]["bowl_dist_mm"])):
                    best_normal_pair = (rec, head_start.copy(), head_end.copy())
                if demo_frames is None:
                    demo_frames = frames
                    demo_meta = rec
                if saved % 15 == 0 or saved == 1:
                    print(
                        f"[{saved}/{len(tasks)}] ep={idx} {kind} cube=({cx:.3f},{cy:.3f}) "
                        f"stand={rec['stand_mm']}mm bowl=({bx:.3f},{by:.3f}) dist={rec['bowl_dist_mm']}mm "
                        f"d405_clr={rec['min_d405_clear_mm']}mm contacts={rec['bowl_contacts']}",
                        flush=True,
                    )
                if follower is not None and replay_every > 0 and saved % replay_every == 0:
                    from so101.replay import replay_episode

                    print(f"[robot] Replaying ep={idx} ({kind}, cube=({cx:.3f},{cy:.3f}), stand={rec['stand_mm']}mm)...", flush=True)
                    replay_episode(follower, out.load_episode(idx), fps)
                    replayed += 1
                break

        # Render working-zone coverage overlay using clean calibrated overhead camera.
        if saved_records:
            if oid >= 0:
                world.model.cam_pos[oid] = base_over_pos
                world.model.cam_fovy[oid] = base_over_fovy
            _set_pedestal(world, 0.0, 0.0, 0.0)
            world.set_cube(np.array([2.0, 2.0, 0.02], dtype=np.float64), yaw_deg=0.0)
            world.set_bowl_xy(np.array([2.0, -2.0], dtype=np.float64))
            world.set_arm(REST_Q)
            cov_rgb = _render(world, "overhead", h, w_px)
            if cov_rgb is not None:
                coverage_bgr = cv2.cvtColor(cov_rgb, cv2.COLOR_RGB2BGR)
                cam_pos = world.data.cam_xpos[oid]
                cam_fwd = -world.data.cam_xmat[oid].reshape(3, 3)[:, 2]

                def _proj_cov(pt: np.ndarray) -> tuple[int, int] | None:
                    if float(np.dot(pt - cam_pos, cam_fwd)) <= 0.03:
                        return None
                    uv = _project(world, "overhead", pt, w_px, h)
                    return (int(round(uv[0])), int(round(uv[1])))

                _draw_notched_3d_zone(coverage_bgr, _proj_cov, draw_keepout=True)
                for r in saved_records:
                    uv_b = _proj_cov(np.array([r["bowl_xy"][0], r["bowl_xy"][1], 0.002]))
                    if uv_b is not None:
                        cv2.circle(coverage_bgr, uv_b, 6, (0, 140, 255), 1, cv2.LINE_AA)
                    uv_c = _proj_cov(np.array([r["cube_xyz"][0], r["cube_xyz"][1], 0.002]))
                    if uv_c is not None:
                        col = (255, 220, 0) if r["kind"] == "box4x4x25" else (0, 255, 100)
                        cv2.circle(coverage_bgr, uv_c, 3, col, -1, cv2.LINE_AA)
                cv2.rectangle(coverage_bgr, (0, 0), (w_px, 40), (15, 15, 15), -1)
                cv2.putText(
                    coverage_bgr,
                    f"{step_cm}cm Zone Coverage: {saved}/{len(tasks)} eps | Cams={','.join(cam_names)}",
                    (10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    coverage_bgr,
                    "Green=normal Cyan=4x4x2.5cm cube Orange=bowl",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (190, 240, 190),
                    1,
                    cv2.LINE_AA,
                )
    finally:
        if follower is not None:
            from so101.home import resolve_rest_qpos, safe_power_down

            try:
                safe_power_down(follower, resolve_rest_qpos(root, REST_Q), sleep=time.sleep)
            finally:
                try:
                    follower.disconnect()
                except Exception as exc:  # noqa: BLE001
                    print(f"[robot] disconnect: {exc}", flush=True)
        _close_renderers()
        world.close()

    if saved > 0:
        write_stats(out.root, compute_stats(out))

    out_dir = root / "outputs" / "ik_pick" / "episode_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"box4x4x25_{step_cm}cm" if box_size_m is not None else "grid"
    if tag == "box4x4x25_5cm":
        tag = "box4x4x25"

    rows: list[np.ndarray] = []
    for label, pair in (("Normal", best_normal_pair), ("Box 4x4x2.5cm", best_elevated_pair)):
        if pair is None:
            continue
        rec, s_rgb, e_rgb = pair
        s_bgr = cv2.cvtColor(s_rgb, cv2.COLOR_RGB2BGR)
        e_bgr = cv2.cvtColor(e_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(s_bgr, f"{label} ep{rec['ep']} START (stand={rec['stand_mm']}mm)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(e_bgr, f"{label} ep{rec['ep']} DONE (dist={rec['bowl_dist_mm']}mm clr={rec['min_d405_clear_mm']}mm)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        rows.append(np.concatenate([s_bgr, e_bgr], axis=1))
    head_img_path = out_dir / f"head_start_end_{tag}.jpg"
    if rows:
        cv2.imwrite(str(head_img_path), np.concatenate(rows, axis=0))

    grid_img_path = out_dir / f"head_grid_{tag}.jpg"
    if len(sample_heads) >= 4:
        n_tiles = 16 if len(sample_heads) >= 16 else len(sample_heads)
        n_cols = 4
        n_rows = n_tiles // n_cols
        tiles = []
        for ep_i, kind, rgb in sample_heads[: n_rows * n_cols]:
            tile = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (320, 240))
            cv2.putText(tile, f"ep{ep_i} ({kind})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            tiles.append(tile)
        grid = np.concatenate([np.concatenate(tiles[r * n_cols : (r + 1) * n_cols], axis=1) for r in range(n_rows)], axis=0)
        cv2.imwrite(str(grid_img_path), grid)

    cov_img_path = out_dir / f"working_zone_coverage_{tag}.jpg"
    if coverage_bgr is not None:
        cv2.imwrite(str(cov_img_path), coverage_bgr)

    sheet_path = out_dir / ("dexterous_pnp_3cam_sheet.jpg" if include_base_cam else "dexterous_pnp_sheet.jpg")
    demo_vid_path = out_dir / ("dexterous_pnp_3cam_demo.mp4" if include_base_cam else "dexterous_pnp_demo.mp4")
    if demo_frames and demo_meta is not None:
        n_panels = 3 if include_base_cam else 2
        vw = cv2.VideoWriter(str(demo_vid_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w_px * n_panels, h))
        vis_pairs: list[np.ndarray] = []
        for step_i, fr in enumerate(demo_frames):
            w_rgb, o_rgb = fr[3], fr[4]
            o_bgr = cv2.cvtColor(o_rgb, cv2.COLOR_RGB2BGR)
            w_bgr = cv2.cvtColor(w_rgb, cv2.COLOR_RGB2BGR)
            panels = [o_bgr, w_bgr]
            if include_base_cam:
                panels.append(cv2.cvtColor(fr[5], cv2.COLOR_RGB2BGR))
            pair = np.concatenate(panels, axis=1)
            cv2.putText(
                pair,
                f"Dexterous PnP ep{demo_meta['ep']} {demo_meta['kind']} step={step_i}/{len(demo_frames)-1} clr={demo_meta['min_d405_clear_mm']}mm",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            vw.write(pair)
            vis_pairs.append(pair)
        vw.release()
        k_idxs = [int(round(f * (len(vis_pairs) - 1))) for f in (0.0, 0.14, 0.28, 0.48, 0.72, 0.90)]
        cv2.imwrite(str(sheet_path), np.concatenate([vis_pairs[i] for i in k_idxs], axis=0))

    unique_cubes = len({(r["cube_xyz"][0], r["cube_xyz"][1]) for r in saved_records})
    unique_bowls = len({(r["bowl_xy"][0], r["bowl_xy"][1]) for r in saved_records})
    return {
        "dest": str(dest_root),
        "camera_names": cam_names,
        "grid_step_m": grid_step_m,
        "grid_points": len(pts),
        "bowl_grid_points": len(bowl_pts),
        "unique_cube_dots_saved": unique_cubes,
        "unique_bowl_dots_saved": unique_bowls,
        "z_levels_m": list(z_levels_m),
        "box_size_m": list(box_size_m) if box_size_m is not None else None,
        "cube_size_m": [2 * CUBE_HALF_M, 2 * CUBE_HALF_M, 2 * CUBE_HALF_M],
        "bowl_size_m": [2 * BOWL_RADIUS_M, 2 * BOWL_RADIUS_M, BOWL_HEIGHT_M],
        "target_total": len(tasks),
        "saved_total": saved,
        "attempts": attempts,
        "replayed": replayed,
        "total_bowl_contacts": total_bowl_contacts,
        "min_d405_clear_mm": round(overall_min_d405_clear_mm, 1) if saved > 0 else None,
        "head_start_end_img": str(head_img_path),
        "head_grid_img": str(grid_img_path),
        "coverage_img": str(cov_img_path),
        "dexterous_sheet_img": str(sheet_path),
        "dexterous_demo_mp4": str(demo_vid_path),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["elevated", "mixed", "grid291", "box4x4x25", "box4x4x25_3cm"], default="elevated")
    parser.add_argument("--dest", default=None)
    parser.add_argument("--n-elevated", type=int, default=100)
    parser.add_argument("--n-normal", type=int, default=100)
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--replay-every", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--grid-step-cm", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.mode in ("grid291", "box4x4x25", "box4x4x25_3cm"):
        is_3cm = args.mode == "box4x4x25_3cm"
        is_box = args.mode in ("box4x4x25", "box4x4x25_3cm")
        default_dest = (
            "so101_rubiks_cube_bowl_sim_box4x4x25_3cm_3cam"
            if is_3cm
            else ("so101_rubiks_cube_bowl_sim_box4x4x25" if is_box else "so101_rubiks_cube_bowl_sim_grid291")
        )
        step_m = (float(args.grid_step_cm) / 100.0) if args.grid_step_cm is not None else (0.03 if is_3cm else 0.05)
        res = generate_grid_pnp_dataset(
            dest=args.dest or default_dest,
            z_levels_m=(0.0, 0.025) if is_box else (0.0, 0.03, 0.06),
            box_size_m=DEFAULT_BOX_SIZE_M if is_box else None,
            grid_step_m=step_m,
            include_base_cam=is_3cm,
            seed=args.seed,
            replay_every=args.replay_every,
            max_episodes=args.max_episodes,
        )
    elif args.mode == "mixed":
        res = generate_mixed_pnp_dataset(
            dest=args.dest or "so101_rubiks_cube_bowl_sim_200",
            n_elevated=args.n_elevated,
            n_normal=args.n_normal,
            seed=args.seed,
        )
    else:
        res = generate_elevated_pnp_dataset(
            dest=args.dest or "so101_rubiks_cube_bowl_sim_elevated",
            n_episodes=args.n_episodes,
            seed=args.seed,
        )
    print(json.dumps(res, indent=2))
