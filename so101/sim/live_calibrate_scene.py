"""Static live-robot calibration capture and pixel-matched camera/scene fitter."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from so101.config import load_cameras, load_ports, project_root
from so101.dataset.schema import JOINT_NAMES
from so101.hardware import action_dict_from_qpos, make_follower, read_follower_qpos
from so101.home import install_shutdown_interrupt, resolve_rest_qpos, safe_power_down
from so101.ik_pick import solve_to_target
from so101.sim.calibration import clamp_qpos, joint_limits_from_calibration, load_follower_calibration
from so101.zmq_rgbd import LatestZMQRGBD

REST_Q = np.array([-2.725, -104.220, 13.978, 106.681, -4.703, 8.0], dtype=np.float32)
SAFE_REST_Q = np.array([-3.8, -105.3, 15.7, 64.9, -4.2, 8.0], dtype=np.float32)

# Safe static targets in URDF mm: high enough to clear table/bowl (z >= 80mm) and stand (y >= -140mm).
CAL_TARGETS_MM: list[tuple[str, tuple[float, float, float] | None]] = [
    ("p0_rest", None),
    ("p1_front_left", (180.0, 140.0, 85.0)),
    ("p2_far_left", (350.0, 140.0, 85.0)),
    ("p3_center_low", (260.0, 0.0, 85.0)),
    ("p4_far_center", (390.0, 0.0, 85.0)),
    ("p5_front_right", (180.0, -140.0, 85.0)),
    ("p6_far_right", (350.0, -140.0, 85.0)),
    ("p7_left_high", (260.0, 100.0, 160.0)),
    ("p8_right_high", (320.0, -80.0, 160.0)),
]


_TABLE_X_LEFT = -0.027
_TABLE_X_RIGHT = 0.573
_ORIGIN_TARGET_UV = (90.04, 253.07)


def _cal_dir() -> Path:
    return project_root() / "outputs" / "ik_pick" / "live_scene_cal"


def _build_static_poses() -> list[tuple[str, np.ndarray, tuple[float, float, float] | None]]:
    limits = joint_limits_from_calibration(load_follower_calibration())
    poses: list[tuple[str, np.ndarray, tuple[float, float, float] | None]] = []
    seed = REST_Q.copy()
    for tag, xyz_mm in CAL_TARGETS_MM:
        if xyz_mm is None:
            q = clamp_qpos(REST_Q, limits)
        else:
            q, err = solve_to_target(xyz_mm, seed, gripper=8.0, roll=-4.7)
            if err > 15.0:
                raise RuntimeError(f"Calibration pose {tag} unreachable (err={err:.1f}mm)")
            q = clamp_qpos(q, limits)
            seed = q.copy()
        poses.append((tag, q.astype(np.float32), xyz_mm))
    return poses


def _move_smooth(follower: Any, q_from: np.ndarray, q_to: np.ndarray, steps: int = 25, fps: float = 15.0) -> None:
    dt = 1.0 / fps
    for i in range(1, steps + 1):
        t0 = time.perf_counter()
        a = i / float(steps)
        cmd = ((1.0 - a) * q_from + a * q_to).astype(np.float32)
        follower.send_action(action_dict_from_qpos(cmd))
        rem = dt - (time.perf_counter() - t0)
        if rem > 0:
            time.sleep(rem)


def _extract_wood_texture(over_rgb: np.ndarray, out_path: Path) -> None:
    """Crop unobstructed upper-middle wood region and mirror-tile into seamless texture."""
    # Upper-middle non-glare table strip on p0_rest: y=[40:210], x=[180:520]
    patch_bgr = cv2.cvtColor(over_rgb[40:210, 180:520], cv2.COLOR_RGB2BGR)
    h_tile = np.concatenate([patch_bgr, cv2.flip(patch_bgr, 1)], axis=1)
    seamless = np.concatenate([h_tile, cv2.flip(h_tile, 0)], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), seamless)


def capture_live_calibration() -> dict[str, Any]:
    """Move the live follower arm through 9 static poses and capture RGB-D + encoder states."""
    install_shutdown_interrupt()
    cal_dir = _cal_dir()
    cal_dir.mkdir(parents=True, exist_ok=True)

    cams = load_cameras()
    over_cfg = next((c for c in cams if c.name == "overhead"), cams[0])
    rgbd = LatestZMQRGBD(over_cfg.zmq_host, over_cfg.zmq_port)

    # Wait for all 3 RGB streams + wrist depth before moving hardware.
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        imgs = rgbd.latest_images()
        wd = rgbd.latest_depth("wrist")
        if all(k in imgs for k in ("overhead", "wrist", "base")) and wd is not None:
            break
        time.sleep(0.1)
    else:
        rgbd.close()
        raise RuntimeError(
            f"Timed out waiting for ZMQ streams from {over_cfg.zmq_host}:{over_cfg.zmq_port} "
            f"(rgb={list(rgbd.latest_images().keys())}, depth={rgbd.latest_depth('wrist') is not None})"
        )

    poses = _build_static_poses()
    ports = load_ports()
    follower = make_follower(ports, camera=None, with_cameras=False)
    try:
        follower.connect(calibrate=False)
    except TypeError:
        follower.connect()

    records: list[dict[str, Any]] = []
    q_cur = read_follower_qpos(follower)
    try:
        for tag, q_cmd, xyz_mm in poses:
            _move_smooth(follower, q_cur, q_cmd, steps=25, fps=15.0)
            time.sleep(0.6)
            q_obs = read_follower_qpos(follower)
            q_cur = q_obs.copy()

            over_rgb = rgbd.latest_rgb("overhead")
            wrist_rgb = rgbd.latest_rgb("wrist")
            base_rgb = rgbd.latest_rgb("base")
            wrist_depth = rgbd.latest_depth("wrist")
            if over_rgb is None or wrist_rgb is None or base_rgb is None or wrist_depth is None:
                raise RuntimeError(f"Missing live frame at pose {tag}")

            cv2.imwrite(str(cal_dir / f"{tag}_overhead.jpg"), cv2.cvtColor(over_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(cal_dir / f"{tag}_wrist.jpg"), cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(cal_dir / f"{tag}_base.jpg"), cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR))
            np.save(cal_dir / f"{tag}_wrist_depth.npy", wrist_depth)

            if tag == "p0_rest":
                wood_path = project_root() / "assets" / "sim" / "cube_bowl" / "table_real_wood.png"
                _extract_wood_texture(over_rgb, wood_path)

            rec = {
                "tag": tag,
                "target_xyz_mm": list(xyz_mm) if xyz_mm is not None else None,
                "q_cmd": [round(float(v), 3) for v in q_cmd],
                "q_obs": [round(float(v), 3) for v in q_obs],
                "wrist_depth_median_mm": round(float(np.median(wrist_depth[(wrist_depth > 50) & (wrist_depth < 1200)])), 1),
            }
            records.append(rec)
            print(f"[cal_capture] {tag}: obs_err={np.linalg.norm(q_obs[:5]-q_cmd[:5]):.2f}deg depth_med={rec['wrist_depth_median_mm']}mm", flush=True)

        _move_smooth(follower, q_cur, REST_Q, steps=20, fps=15.0)
    finally:
        try:
            safe_power_down(follower, resolve_rest_qpos(project_root(), REST_Q), sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[cal_capture] disconnect: {exc}", flush=True)
            rgbd.close()

    (cal_dir / "poses.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return {"cal_dir": str(cal_dir), "poses": len(records), "joint_names": list(JOINT_NAMES)}


def _orange_arm_mask_bgr(bgr: np.ndarray, *, max_u: int = 585) -> np.ndarray:
    """Segment orange/peach SO-101 arm in BGR (used for wrist fingers)."""
    b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
    # Include both vivid orange PLA and pale lamp-lit peach links, plus black servo/tape tips near fingers.
    orange = (r > 135) & ((r - b) > 18) & ((r - g) > 6)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_m = (cv2.inRange(hsv, (0, 68, 95), (23, 255, 255)) | cv2.inRange(hsv, (165, 68, 95), (180, 255, 255))) > 0
    m = orange | hsv_m
    m[:, max_u:] = False
    return m


def _live_overhead_arm_masks(samples: list[dict[str, Any]]) -> list[np.ndarray]:
    """Segment the robot arm in live overhead views while suppressing lamp glare and cables."""
    stack = np.stack([s["over_bgr"] for s in samples], axis=0).astype(np.int16)
    bg = np.median(stack, axis=0).astype(np.int16)
    masks: list[np.ndarray] = []
    u_grid = np.broadcast_to(np.arange(640)[None, :], (480, 640))
    v_grid = np.broadcast_to(np.arange(480)[:, None], (480, 640))
    for s in samples:
        bgr = s["over_bgr"]
        diff = np.abs(bgr.astype(np.int16) - bg).max(axis=2) > 26
        b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
        base_roi = (u_grid >= 15) & (u_grid < 150) & (v_grid >= 180) & (v_grid <= 325)
        base_peach = base_roi & (r > 135) & ((r - b) > 30) & ((r - g) > 12)
        base_dark = (u_grid >= 64) & (u_grid < 130) & (v_grid >= 200) & (v_grid <= 295) & (r < 75) & (g < 75) & (b < 75)
        m = (diff | base_peach | base_dark) & (u_grid < 580) & (v_grid >= 70) & (v_grid <= 420)
        # Exclude hanging USB cable below the baseplate.
        m = m & ~((u_grid < 115) & (v_grid > 325))
        m_u8 = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        masks.append(m_u8)
    return masks


def _live_base_arm_masks(samples: list[dict[str, Any]]) -> list[np.ndarray]:
    """Segment the moving orange/black gripper in live base views (excluding wood/props)."""
    u_grid = np.broadcast_to(np.arange(640)[None, :], (480, 640))
    v_grid = np.broadcast_to(np.arange(480)[:, None], (480, 640))
    masks: list[np.ndarray] = []
    for s in samples:
        bgr = s["base_bgr"]
        b, g, r = bgr[:, :, 0].astype(int), bgr[:, :, 1].astype(int), bgr[:, :, 2].astype(int)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        orange = (
            (hsv[:, :, 0] >= 3)
            & (hsv[:, :, 0] <= 20)
            & (hsv[:, :, 1] > 145)
            & (hsv[:, :, 2] > 85)
            & ((r - b) > 85)
            & ((r - g) > 45)
        )
        dark_tips = (hsv[:, :, 2] < 65) & (v_grid >= 150) & (v_grid <= 365) & (u_grid >= 180) & (u_grid <= 520)
        m = (orange | dark_tips) & (u_grid >= 140) & (u_grid <= 520) & (v_grid < 385)
        m_u8 = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        masks.append(m_u8)
    return masks


def _arm_geom_ids(model: Any) -> set[int]:
    """Return all MuJoCo geom IDs belonging to the SO-101 arm and Pinc EE."""
    import mujoco

    arm_bodies = {
        "base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1",
        "pinc_base", "pinc_left_proximal", "pinc_left_distal", "pinc_right_proximal", "pinc_right_distal",
    }
    gids: set[int] = set()
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname in arm_bodies:
            # Only visible geoms (group != 3) or collision geoms if visual not hidden
            if int(model.geom_group[gid]) != 3 and float(model.geom_rgba[gid, 3]) > 0.05:
                gids.add(gid)
    return gids


def _render_arm_seg_mask(seg_ren: Any, data: Any, cam_name: str, arm_gid_arr: np.ndarray) -> np.ndarray:
    seg_ren.update_scene(data, camera=cam_name)
    seg = np.asarray(seg_ren.render())
    geom_img = seg[:, :, 0] if seg.ndim == 3 else seg
    return np.isin(geom_img, arm_gid_arr)


def _sim_arm_mask_rgb(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, (3, 100, 100), (26, 255, 255)) > 0


def _detect_live_table_edges(over_bgr: np.ndarray) -> tuple[float, float]:
    """Detect median pixel X of left (floor->table) and right (table->wall) edges."""
    gray = cv2.cvtColor(over_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    warm = over_bgr[:, :, 2].astype(np.float64) - over_bgr[:, :, 0].astype(np.float64)
    lefts, rights = [], []
    for v in list(range(20, 130, 10)) + list(range(365, 455, 10)):
        fl = float(np.median(gray[v, 40:55]))
        wd = float(np.median(gray[v, 76:96]))
        idx_l = np.where(gray[v, 55:80] >= 0.5 * (fl + wd))[0]
        if len(idx_l) > 0:
            lefts.append(55 + int(idx_l[0]))
        idx_r = np.where(warm[v, 580:626] <= -6.0)[0]
        if len(idx_r) > 0:
            rights.append(580 + int(idx_r[0]))
    return (float(np.median(lefts)) if lefts else 65.0), (float(np.median(rights)) if rights else 609.0)


def _detect_live_table_edge_rows(samples: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    """Fit linear left/right table edge targets across clean rows at y_w=(+0.19, 0.0, -0.19)."""
    stack = np.stack([s["over_bgr"] for s in samples], axis=0)
    med_bgr = np.median(stack, axis=0).astype(np.uint8)
    gray_m = cv2.cvtColor(med_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    warm_m = med_bgr[:, :, 2].astype(np.float64) - med_bgr[:, :, 0].astype(np.float64)
    l_cross: list[tuple[int, int]] = []
    r_cross: list[tuple[int, int]] = []
    for v in range(30, 460, 15):
        wood_idx = np.where(warm_m[v, 585:633] > -12.0)[0]
        if len(wood_idx) > 0:
            r_cross.append((v, 585 + int(wood_idx[-1]) + 1))
        if v < 135:
            fl = float(np.median(gray_m[v, 38:52]))
            wd = float(np.median(gray_m[v, 76:92]))
            idx_l = np.where(gray_m[v, 56:78] >= 0.35 * (fl + wd))[0]
            if len(idx_l) > 0:
                l_cross.append((v, 56 + int(idx_l[0])))
        elif v > 365:
            dl = np.convolve(gray_m[v, 54:74], [-1, -1, 0, 1, 1], mode="valid")
            l_cross.append((v, 56 + int(np.argmax(dl))))
    lf = np.polyfit([p[0] for p in l_cross], [p[1] for p in l_cross], 1) if len(l_cross) >= 2 else np.array([0.0, 65.0])
    rf = np.polyfit([p[0] for p in r_cross], [p[1] for p in r_cross], 1) if len(r_cross) >= 2 else np.array([0.0, 610.0])
    return [
        (y_w, float(lf[0] * v + lf[1]), float(rf[0] * v + rf[1]))
        for y_w, v in ((0.19, 78.0), (0.0, 253.0), (-0.19, 428.0))
    ]


def _mean_overhead_edge_err_px(world: Any, edge_rows: list[tuple[float, float, float]]) -> float:
    """Mean absolute pixel error across the 60 cm table left and right edges."""
    from so101.sim.view_match import _project

    errs: list[float] = []
    for y_w, u_l_tgt, u_r_tgt in edge_rows:
        uv_l = _project(world, "overhead", np.array([_TABLE_X_LEFT, y_w, 0.0], dtype=np.float64), 640, 480)
        uv_r = _project(world, "overhead", np.array([_TABLE_X_RIGHT, y_w, 0.0], dtype=np.float64), 640, 480)
        errs.append(abs(float(uv_l[0]) - u_l_tgt))
        errs.append(abs(float(uv_r[0]) - u_r_tgt))
    return float(np.mean(errs))


def _solve_overhead_xy_for_origin(
    world: Any,
    oid: int,
    fovy: float,
    rx: float,
    ry: float,
    rz: float,
    u0: float,
    v0: float,
    z: float = 0.795,
) -> tuple[float, float]:
    """Solve overhead camera (x, y) at fixed height z so world origin (0,0,0) projects to (u0, v0)."""
    from so101.sim.view_match import _project

    world.model.cam_fovy[oid] = float(fovy)
    world.model.cam_quat[oid] = _mul_euler_quat(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), rx, ry, rz)
    px, py = 0.2565, -0.0615
    target = np.array([u0, v0], dtype=np.float64)
    origin = np.zeros(3, dtype=np.float64)
    for _ in range(4):
        world.model.cam_pos[oid] = np.array([px, py, z], dtype=np.float64)
        uv = np.asarray(_project(world, "overhead", origin, 640, 480), dtype=np.float64)
        world.model.cam_pos[oid] = np.array([px + 0.01, py, z], dtype=np.float64)
        uvx = np.asarray(_project(world, "overhead", origin, 640, 480), dtype=np.float64)
        world.model.cam_pos[oid] = np.array([px, py + 0.01, z], dtype=np.float64)
        uvy = np.asarray(_project(world, "overhead", origin, 640, 480), dtype=np.float64)
        jac = np.column_stack([(uvx - uv) / 0.01, (uvy - uv) / 0.01])
        dp = np.linalg.solve(jac, target - uv)
        px += float(dp[0])
        py += float(dp[1])
    world.model.cam_pos[oid] = np.array([px, py, z], dtype=np.float64)
    return px, py


def _mul_euler_quat(base_quat: np.ndarray, rx: float, ry: float, rz: float) -> np.ndarray:
    import mujoco

    dq = np.zeros(4, dtype=np.float64)
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_euler2Quat(dq, np.deg2rad([rx, ry, rz]), "xyz")
    mujoco.mju_mulQuat(out, np.asarray(base_quat, dtype=np.float64), dq)
    return out


def _coord_search(
    eval_fn: Any,
    init_p: list[float],
    steps: list[list[float]],
    bounds: list[tuple[float, float]],
) -> tuple[float, list[float]]:
    best_p = list(init_p)
    best_loss = float(eval_fn(*best_p))
    for step_vec in steps:
        for _ in range(12):
            improved = False
            for k, step in enumerate(step_vec):
                if step <= 0.0:
                    continue
                for sgn in (-1.0, 1.0):
                    cand = list(best_p)
                    cand[k] = float(np.clip(cand[k] + sgn * step, bounds[k][0], bounds[k][1]))
                    loss = float(eval_fn(*cand))
                    if loss < best_loss - 1e-5:
                        best_loss = loss
                        best_p = cand
                        improved = True
            if not improved:
                break
    return best_loss, best_p


def fit_scene_from_capture() -> dict[str, Any]:
    """Fit joint homing offsets plus overhead, wrist, and shoulder-base cameras."""
    import mujoco
    import so101.sim.cube_bowl as cb
    from so101.sim.cube_bowl import CUBE_HALF_M, CubeBowlWorld
    from so101.sim.view_match import MATCH_PATH, _close_renderers, _project, _render, load_match

    cal_dir = _cal_dir()
    poses = json.loads((cal_dir / "poses.json").read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = []
    for rec in poses:
        tag = str(rec["tag"])
        samples.append(
            {
                "tag": tag,
                "q_obs": np.asarray(rec["q_obs"], dtype=np.float32),
                "over_bgr": cv2.imread(str(cal_dir / f"{tag}_overhead.jpg")),
                "wrist_bgr": cv2.imread(str(cal_dir / f"{tag}_wrist.jpg")),
                "base_bgr": cv2.imread(str(cal_dir / f"{tag}_base.jpg")),
                "wrist_depth": np.load(cal_dir / f"{tag}_wrist_depth.npy"),
            }
        )

    edge_rows = _detect_live_table_edge_rows(samples)
    u_left_target, u_right_target = edge_rows[1][1], edge_rows[1][2]
    print(
        f"[fit] Detected live table edges (top/mid/bot): "
        f"left={[round(r[1], 1) for r in edge_rows]} right={[round(r[2], 1) for r in edge_rows]}",
        flush=True,
    )

    # Temporarily zero offset during joint optimization; world.set_arm reads cb._JOINT_OFFSET_DEG.
    orig_offset = cb._JOINT_OFFSET_DEG.copy()
    cb._JOINT_OFFSET_DEG[:] = 0.0
    world = CubeBowlWorld(apply_saved_match=False, wrist_perpendicular=False)
    try:
        world.set_cube(np.array([1.8, 1.8, CUBE_HALF_M]))
        world.set_bowl_xy(np.array([1.8, -1.8]))

        oid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
        wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        bid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "base"))
        lid_pad = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "pinc_left_pad"))

        seg_ren = mujoco.Renderer(world.model, 480, 640)
        seg_ren.enable_segmentation_rendering()
        arm_gids = np.array(sorted(_arm_geom_ids(world.model)), dtype=np.int32)

        # 1. Fit overhead camera (z=0.795 pinned) + joint zero offsets (locked if straight_up.json exists)
        su_path = cal_dir / "straight_up.json"
        fixed_joint_offset: np.ndarray | None = None
        if su_path.is_file():
            fixed_joint_offset = np.asarray(
                json.loads(su_path.read_text(encoding="utf-8"))["joint_offset_deg"],
                dtype=np.float64,
            )[:6]
            print(f"[fit] Locked straight-up joint offset={np.round(fixed_joint_offset[:5], 2).tolist()}deg", flush=True)

        roll_off = float(fixed_joint_offset[4]) if fixed_joint_offset is not None else 0.0
        over_masks = _live_overhead_arm_masks(samples)
        over_q_base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _apply_joint_off(q_obs: np.ndarray, off4: tuple[float, float, float, float]) -> np.ndarray:
            q = q_obs.copy()
            q[:5] += np.array([*off4, roll_off], dtype=np.float32)
            return q

        if fixed_joint_offset is not None:
            cb._JOINT_OFFSET_DEG[:] = fixed_joint_offset

            def eval_overhead_pinned(fovy: float, rx: float, ry: float, rz: float) -> float:
                _solve_overhead_xy_for_origin(world, oid, fovy, rx, ry, rz, *_ORIGIN_TARGET_UV)
                edge_err = _mean_overhead_edge_err_px(world, edge_rows)
                ious = []
                for s, lm in zip(samples, over_masks):
                    world.set_arm(s["q_obs"])
                    sm = _render_arm_seg_mask(seg_ren, world.data, "overhead", arm_gids)
                    ious.append(float(np.logical_and(lm, sm).sum()) / max(1.0, float(np.logical_or(lm, sm).sum())))
                return (1.0 - float(np.mean(ious))) + 0.08 * edge_err

            _, over_pin_p = _coord_search(
                eval_overhead_pinned,
                [36.65, 6.5, 0.25, -0.3],
                [
                    [0.6, 1.0, 0.3, 0.5],
                    [0.15, 0.25, 0.1, 0.15],
                    [0.05, 0.05, 0.05, 0.05],
                ],
                [(35.5, 39.5), (-5.0, 8.0), (-0.6, 0.6), (-2.5, 2.5)],
            )
            over_fovy = float(over_pin_p[0])
            px, py = _solve_overhead_xy_for_origin(world, oid, over_fovy, *over_pin_p[1:], *_ORIGIN_TARGET_UV)
            over_pos = np.array([px, py, 0.795], dtype=np.float64)
            over_quat = _mul_euler_quat(over_q_base, *over_pin_p[1:])
            joint_offset = fixed_joint_offset.copy()
        else:
            over_bounds = [
                (0.23, 0.31), (-0.08, 0.04), (0.795, 0.795), (35.0, 41.0),
                (-6.0, 7.0), (-3.0, 3.0), (-3.0, 3.0),
                (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (18.0, 24.0),
            ]
            over_init = [0.2565, -0.0615, 0.795, 36.8, 5.3, 0.15, -0.5, 0.0, 0.0, 0.0, 21.0]
            over_steps = [
                [0.012, 0.012, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0],
                [0.004, 0.004, 0.0, 0.3, 0.4, 0.4, 0.4, 0.0, 0.0, 0.0, 0.8],
            ]

            def eval_overhead(
                px: float, py: float, pz: float, fovy: float,
                rx: float, ry: float, rz: float,
                pan_off: float, lift_off: float, elbow_off: float, wf_off: float,
            ) -> float:
                world.model.cam_pos[oid] = np.array([px, py, pz])
                world.model.cam_fovy[oid] = float(fovy)
                world.model.cam_quat[oid] = _mul_euler_quat(over_q_base, rx, ry, rz)
                off4 = (pan_off, lift_off, elbow_off, wf_off)
                edge_err = _mean_overhead_edge_err_px(world, edge_rows)
                ious = []
                pad_z_pen = 0.0
                for idx_s, (s, lm) in enumerate(zip(samples, over_masks)):
                    world.set_arm(_apply_joint_off(s["q_obs"], off4))
                    if idx_s in (4, 6) and lid_pad >= 0:
                        R_pad = world.data.geom_xmat[lid_pad].reshape(3, 3)
                        half_pad = world.model.geom_size[lid_pad]
                        z_bot_mm = (
                            float(world.data.geom_xpos[lid_pad][2])
                            - float(np.sum(np.abs(R_pad[2, :]) * half_pad))
                        ) * 1000.0
                        if z_bot_mm < -1.0 or z_bot_mm > 5.0:
                            pad_z_pen += 0.015 * abs(z_bot_mm - 1.5)
                    sm = _render_arm_seg_mask(seg_ren, world.data, "overhead", arm_gids)
                    inter = float(np.logical_and(lm, sm).sum())
                    union = float(np.logical_or(lm, sm).sum())
                    ious.append(inter / max(1.0, union))
                return (1.0 - float(np.mean(ious))) + 0.025 * edge_err + pad_z_pen

            _, over_p = _coord_search(eval_overhead, over_init, over_steps, over_bounds)
            over_pos = np.array(over_p[:3], dtype=np.float64)
            over_quat = _mul_euler_quat(over_q_base, *over_p[4:7])
            over_fovy = float(over_p[3])
            joint_offset = np.array([over_p[7], over_p[8], over_p[9], over_p[10], roll_off, 0.0], dtype=np.float64)

        cb._JOINT_OFFSET_DEG[:] = joint_offset

        world.model.cam_pos[oid] = over_pos
        world.model.cam_quat[oid] = over_quat
        world.model.cam_fovy[oid] = over_fovy

        world.set_arm(samples[0]["q_obs"])
        over_edge_err = _mean_overhead_edge_err_px(world, edge_rows)
        over_ious = []
        for s, lm in zip(samples, over_masks):
            world.set_arm(s["q_obs"])
            sm = _render_arm_seg_mask(seg_ren, world.data, "overhead", arm_gids)
            over_ious.append(float(np.logical_and(lm, sm).sum()) / max(1.0, float(np.logical_or(lm, sm).sum())))
        over_iou = float(np.mean(over_ious))
        print(
            f"[fit] Joint offset={np.round(joint_offset[:5], 2).tolist()}deg | "
            f"Overhead: pos={np.round(over_pos, 4).tolist()} fovy={over_fovy:.2f} iou={over_iou:.4f} edge_err={over_edge_err:.2f}px",
            flush=True,
        )

        # 2. Fit wrist_cam (on pinc_base) against free-in-air workspace poses + full-frame D405 depth
        wrist_quat0 = np.array([0.59966056, 0.37470951, -0.37470951, -0.59966056], dtype=np.float64)
        air_tags = {"p1_front_left", "p3_center_low", "p5_front_right", "p7_left_high", "p8_right_high"}
        air_samples = [s for s in samples if s["tag"] in air_tags]
        air_wrist_masks = [_orange_arm_mask_bgr(s["wrist_bgr"], max_u=640) for s in air_samples]
        wrist_bounds = [
            (-0.005, 0.030),
            (-0.005, 0.005),
            (0.080, 0.125),
            (52.0, 62.0),
            (-15.0, 15.0),
            (-3.0, 3.0),
            (-3.0, 3.0),
        ]
        d_ren = mujoco.Renderer(world.model, 480, 640)
        d_ren.enable_depth_rendering()

        def _wrist_depth_med_err_mm() -> float:
            d_errs = []
            for s in air_samples:
                world.set_arm(s["q_obs"])
                d_ren.update_scene(world.data, camera="wrist_cam")
                sim_d_mm = np.asarray(d_ren.render(), dtype=np.float64)[80:450, 100:540] * 1000.0
                live_d_mm = s["wrist_depth"].astype(np.float64)[80:450, 100:540]
                roi = (live_d_mm > 90.0) & (live_d_mm < 850.0) & (sim_d_mm < 1000.0)
                if int(np.count_nonzero(roi)) > 300:
                    d_errs.append(float(np.median(np.abs(sim_d_mm[roi] - live_d_mm[roi]))))
            return float(np.median(d_errs)) if d_errs else 100.0

        def eval_wrist(px: float, py: float, pz: float, fovy: float, rx: float, ry: float, rz: float) -> float:
            world.model.cam_pos[wid] = np.array([px, py, pz])
            world.model.cam_fovy[wid] = float(fovy)
            world.model.cam_quat[wid] = _mul_euler_quat(wrist_quat0, rx, ry, rz)
            ious = []
            for s, lm in zip(air_samples, air_wrist_masks):
                world.set_arm(s["q_obs"])
                sm = _render_arm_seg_mask(seg_ren, world.data, "wrist_cam", arm_gids)
                inter = float(np.logical_and(lm[300:, 60:580], sm[300:, 60:580]).sum())
                union = float(np.logical_or(lm[300:, 60:580], sm[300:, 60:580]).sum())
                ious.append(inter / max(1.0, union))
            d_err = _wrist_depth_med_err_mm()
            return (1.0 - float(np.mean(ious))) + 0.015 * d_err

        _, wrist_p = _coord_search(
            eval_wrist,
            [0.012, 0.003, 0.103, 56.0, 2.5, 0.0, 0.0],
            [
                [0.006, 0.002, 0.006, 2.0, 4.0, 1.0, 1.0],
                [0.002, 0.001, 0.002, 1.0, 1.5, 0.5, 0.5],
            ],
            wrist_bounds,
        )
        wrist_pos = np.array(wrist_p[:3], dtype=np.float64)
        wrist_quat = _mul_euler_quat(wrist_quat0, *wrist_p[4:])
        wrist_fovy = float(wrist_p[3])
        world.model.cam_pos[wid] = wrist_pos
        world.model.cam_quat[wid] = wrist_quat
        world.model.cam_fovy[wid] = wrist_fovy

        w_ious = []
        for s, lm in zip(air_samples, air_wrist_masks):
            world.set_arm(s["q_obs"])
            sm = _render_arm_seg_mask(seg_ren, world.data, "wrist_cam", arm_gids)
            w_ious.append(float(np.logical_and(lm[300:, 60:580], sm[300:, 60:580]).sum()) / max(1.0, float(np.logical_or(lm[300:, 60:580], sm[300:, 60:580]).sum())))
        wrist_iou = float(np.mean(w_ious))
        depth_med_err_mm = _wrist_depth_med_err_mm()
        d_ren.close()
        print(f"[fit] Wrist (air): pos={np.round(wrist_pos, 4).tolist()} fovy={wrist_fovy:.2f} iou={wrist_iou:.4f} depth_med_err={depth_med_err_mm:.1f}mm", flush=True)

        # 3. Fit shoulder-mounted base camera around free-in-air truth on p7_left_high / p8_right_high
        base_pos = world.model.cam_pos[bid].copy() if bid >= 0 else np.array([-0.080, 0.010, 0.021])
        base_quat = world.model.cam_quat[bid].copy() if bid >= 0 else np.array([1.0, 0.0, 0.0, 0.0])
        base_fovy = float(world.model.cam_fovy[bid]) if bid >= 0 else 56.0
        base_iou = 0.0
        if bid >= 0:
            R_base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
            base_q0 = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(base_q0, R_base.ravel())
            base_masks = _live_base_arm_masks(samples)
            active_base = [
                (s, lm) for s, lm in zip(samples, base_masks)
                if s["tag"] in ("p7_left_high", "p8_right_high") and int(lm[:385, 140:520].sum()) > 1500
            ]
            q_hor = (
                np.asarray(json.loads(su_path.read_text(encoding="utf-8"))["q_obs_med"], dtype=np.float32)
                if su_path.is_file()
                else samples[0]["q_obs"]
            )
            print(f"[fit] Base 3-pt horizon target v(0..640)=256.0..263.0px (air active poses={len(active_base)})", flush=True)
            base_bounds = [
                (-0.085, -0.072), (0.004, 0.018), (0.015, 0.026),
                (54.0, 59.0), (-4.0, -0.5), (0.5, 4.5), (-0.5, 2.0),
            ]
            if active_base:
                def eval_base(px: float, py: float, pz: float, fovy: float, rx: float, ry: float, rz: float) -> float:
                    world.model.cam_pos[bid] = np.array([px, py, pz])
                    world.model.cam_fovy[bid] = float(fovy)
                    world.model.cam_quat[bid] = _mul_euler_quat(base_q0, rx, ry, rz)
                    world.set_arm(q_hor)
                    sm0 = _render_arm_seg_mask(seg_ren, world.data, "base", arm_gids)
                    occ_pen = 0.002 * max(0.0, float(sm0.sum()) - 300.0)
                    h_errs = []
                    for y_w in (0.25, 0.0, -0.25):
                        uv_h = _project(world, "base", np.array([_TABLE_X_RIGHT, y_w, 0.0]), 640, 480)
                        v_tgt = 256.0 + (7.0 / 640.0) * float(uv_h[0])
                        h_errs.append(abs(float(uv_h[1]) - v_tgt))
                    hor_err = float(np.mean(h_errs))
                    ious = []
                    for s, lm in active_base:
                        world.set_arm(s["q_obs"])
                        sm = _render_arm_seg_mask(seg_ren, world.data, "base", arm_gids)[:385, 140:520]
                        lm_roi = lm[:385, 140:520]
                        inter = float(np.logical_and(lm_roi, sm).sum())
                        union = float(np.logical_or(lm_roi, sm).sum())
                        ious.append(inter / max(1.0, union))
                    return (1.0 - float(np.mean(ious))) + 0.03 * hor_err + occ_pen

                _, base_p = _coord_search(
                    eval_base,
                    [-0.076, 0.011, 0.020, 56.5, -2.5, 2.5, 0.8],
                    [
                        [0.003, 0.003, 0.003, 1.0, 1.0, 1.0, 0.8],
                        [0.001, 0.001, 0.001, 0.5, 0.4, 0.4, 0.3],
                        [0.0005, 0.0005, 0.0005, 0.2, 0.15, 0.15, 0.15],
                    ],
                    base_bounds,
                )
                base_pos = np.array(base_p[:3], dtype=np.float64)
                base_quat = _mul_euler_quat(base_q0, *base_p[4:])
                base_fovy = float(base_p[3])
                world.model.cam_pos[bid] = base_pos
                world.model.cam_quat[bid] = base_quat
                world.model.cam_fovy[bid] = base_fovy
                b_ious = []
                for s, lm in active_base:
                    world.set_arm(s["q_obs"])
                    sm = _render_arm_seg_mask(seg_ren, world.data, "base", arm_gids)[:385, 140:520]
                    lm_roi = lm[:385, 140:520]
                    b_ious.append(float(np.logical_and(lm_roi, sm).sum()) / max(1.0, float(np.logical_or(lm_roi, sm).sum())))
                base_iou = float(np.mean(b_ious))
                print(f"[fit] Base: pos={np.round(base_pos, 4).tolist()} fovy={base_fovy:.2f} iou={base_iou:.4f}", flush=True)
        seg_ren.close()

        existing = load_match() or {}
        existing.update(
            {
                "joint_offset_deg": joint_offset,
                "overhead_pos": over_pos,
                "overhead_quat": over_quat,
                "overhead_fovy": np.array([over_fovy]),
                "overhead_error": np.array([over_edge_err]),
                "pinc_wrist_pos": wrist_pos,
                "pinc_wrist_quat": wrist_quat,
                "pinc_wrist_fovy": np.array([wrist_fovy]),
                "base_pos": base_pos,
                "base_quat": base_quat,
                "base_fovy": np.array([base_fovy]),
            }
        )
        MATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(MATCH_PATH, **existing)

        _save_verification_overlays(world, samples, cal_dir, over_iou, over_edge_err, wrist_iou, depth_med_err_mm, base_iou)

        return {
            "joint_offset_deg": [round(float(v), 2) for v in joint_offset[:5]],
            "u_left_target_px": round(u_left_target, 1),
            "u_right_target_px": round(u_right_target, 1),
            "overhead_pos": [round(float(v), 5) for v in over_pos],
            "overhead_quat": [round(float(v), 6) for v in over_quat],
            "overhead_fovy": round(over_fovy, 2),
            "overhead_iou": round(over_iou, 4),
            "overhead_edge_err_px": round(over_edge_err, 2),
            "pinc_wrist_pos": [round(float(v), 5) for v in wrist_pos],
            "pinc_wrist_quat": [round(float(v), 6) for v in wrist_quat],
            "pinc_wrist_fovy": round(wrist_fovy, 2),
            "wrist_iou": round(wrist_iou, 4),
            "wrist_depth_med_err_mm": round(depth_med_err_mm, 1),
            "base_pos": [round(float(v), 5) for v in base_pos],
            "base_quat": [round(float(v), 6) for v in base_quat],
            "base_fovy": round(base_fovy, 2),
            "base_iou": round(base_iou, 4),
        }
    finally:
        cb._JOINT_OFFSET_DEG[:] = orig_offset
        _close_renderers()
        world.close()


def _save_verification_overlays(
    world: Any,
    samples: list[dict[str, Any]],
    cal_dir: Path,
    over_iou: float,
    over_edge_err: float,
    wrist_iou: float,
    depth_med_err_mm: float,
    base_iou: float,
) -> None:
    from so101.sim.cube_bowl import CUBE_HALF_M
    from so101.sim.view_match import _project, _render

    pick_idxs = [0, 1, 7, 8] if len(samples) >= 9 else list(range(len(samples)))

    # 1. verify_overhead_overlay.jpg
    over_rows = []
    for idx in pick_idxs:
        s = samples[idx]
        world.set_arm(s["q_obs"])
        sim_bgr = cv2.cvtColor(_render(world, "overhead", 480, 640), cv2.COLOR_RGB2BGR)
        live_bgr = s["over_bgr"].copy()
        blend = cv2.addWeighted(live_bgr, 0.5, sim_bgr, 0.5, 0)
        cv2.putText(sim_bgr, f"SIM {s['tag']}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(blend, f"50/50 IoU={over_iou:.3f} edge={over_edge_err:.1f}px", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        over_rows.append(np.concatenate([sim_bgr, live_bgr, blend], axis=1))
    cv2.imwrite(str(cal_dir / "verify_overhead_overlay.jpg"), np.concatenate(over_rows, axis=0))

    # 2. verify_wrist_overlay.jpg
    wrist_rows = []
    for idx in pick_idxs:
        s = samples[idx]
        world.set_arm(s["q_obs"])
        sim_bgr = cv2.cvtColor(_render(world, "wrist_cam", 480, 640), cv2.COLOR_RGB2BGR)
        live_bgr = s["wrist_bgr"].copy()
        blend = cv2.addWeighted(live_bgr, 0.5, sim_bgr, 0.5, 0)
        cv2.putText(blend, f"Wrist {s['tag']} IoU={wrist_iou:.3f} dErr={depth_med_err_mm:.1f}mm", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        wrist_rows.append(np.concatenate([sim_bgr, live_bgr, blend], axis=1))
    cv2.imwrite(str(cal_dir / "verify_wrist_overlay.jpg"), np.concatenate(wrist_rows, axis=0))

    # 3. verify_base_overlay.jpg
    base_rows = []
    for idx in pick_idxs:
        s = samples[idx]
        world.set_arm(s["q_obs"])
        sim_bgr = cv2.cvtColor(_render(world, "base", 480, 640), cv2.COLOR_RGB2BGR)
        live_bgr = s["base_bgr"].copy()
        blend = cv2.addWeighted(live_bgr, 0.5, sim_bgr, 0.5, 0)
        cv2.putText(blend, f"Base {s['tag']} IoU={base_iou:.3f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        base_rows.append(np.concatenate([sim_bgr, live_bgr, blend], axis=1))
    cv2.imwrite(str(cal_dir / "verify_base_overlay.jpg"), np.concatenate(base_rows, axis=0))

    # 4. verify_3d_op_box.jpg (with 3x3cm cube and 12x6cm bowl in sim)
    _render_verify_3d_op_box(world, cal_dir, samples[0]["q_obs"], samples[0]["over_bgr"])

    # 5. verify_straight_up.jpg + straight_up_3cam_compare.jpg (when straight_up.json exists)
    render_straight_up_compare(world, cal_dir)

    # 6. working_zone_3d.jpg (4-panel reachability sheet when poses.json exists)
    if (cal_dir / "poses.json").is_file():
        render_working_zone_3d(world, cal_dir)


def _working_zone_polygon_xy() -> tuple[np.ndarray, np.ndarray, tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return 8-vertex notched C-shaped working-zone footprint and keep-out bounds."""
    from so101.sim.elevated_pnp import OP_BOX_X, OP_BOX_Y, OP_BOX_Z, ROBOT_KEEPOUT_X, ROBOT_KEEPOUT_Y

    x0, x1 = float(OP_BOX_X[0]), float(OP_BOX_X[1])
    y0, y1 = float(OP_BOX_Y[0]), float(OP_BOX_Y[1])
    kx = float(ROBOT_KEEPOUT_X[1])
    ky0, ky1 = float(ROBOT_KEEPOUT_Y[0]), float(ROBOT_KEEPOUT_Y[1])
    poly_xy = np.array([
        [x0, y0], [x1, y0], [x1, y1], [x0, y1],
        [x0, ky1], [kx, ky1], [kx, ky0], [x0, ky0],
    ], dtype=np.float64)
    keepout_xy = np.array([
        [x0, ky0], [kx, ky0], [kx, ky1], [x0, ky1],
    ], dtype=np.float64)
    return poly_xy, keepout_xy, OP_BOX_X, OP_BOX_Y, OP_BOX_Z, ROBOT_KEEPOUT_Y


def _draw_notched_3d_zone(
    img: np.ndarray,
    proj_fn: Any,
    *,
    draw_keepout: bool = True,
) -> None:
    """Draw 8-vertex C-shaped 3D working zone + translucent red robot keep-out box."""
    poly_xy, keepout_xy, _xr, _yr, zr, _ky = _working_zone_polygon_xy()
    z0, z1 = float(zr[0]), float(zr[1])

    if draw_keepout:
        ko_bot = [proj_fn(np.array([p[0], p[1], z0])) for p in keepout_xy]
        ko_top = [proj_fn(np.array([p[0], p[1], z1])) for p in keepout_xy]
        if all(p is not None for p in ko_bot):
            pts = np.array(ko_bot, dtype=np.int32).reshape(-1, 1, 2)
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], (30, 30, 220))
            cv2.addWeighted(overlay, 0.22, img, 0.78, 0.0, img)
            cv2.polylines(img, [pts], True, (40, 40, 240), 2, cv2.LINE_AA)
            cx_k, cy_k = float(np.mean(keepout_xy[:, 0])), float(np.mean(keepout_xy[:, 1]))
            lbl_pt = proj_fn(np.array([cx_k, cy_k, z0]))
            if lbl_pt is not None:
                cv2.putText(img, "NO-GO", (lbl_pt[0] - 24, lbl_pt[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 255), 2, cv2.LINE_AA)
        if all(p is not None for p in ko_top):
            cv2.polylines(img, [np.array(ko_top, dtype=np.int32).reshape(-1, 1, 2)], True, (40, 40, 240), 1, cv2.LINE_AA)
        for pb, pt in zip(ko_bot, ko_top):
            if pb is not None and pt is not None:
                cv2.line(img, pb, pt, (40, 40, 240), 1, cv2.LINE_AA)

    bot_pts = [proj_fn(np.array([p[0], p[1], z0])) for p in poly_xy]
    top_pts = [proj_fn(np.array([p[0], p[1], z1])) for p in poly_xy]
    n = len(poly_xy)
    for i in range(n):
        j = (i + 1) % n
        if bot_pts[i] is not None and bot_pts[j] is not None:
            cv2.line(img, bot_pts[i], bot_pts[j], (0, 230, 0), 2, cv2.LINE_AA)
        if top_pts[i] is not None and top_pts[j] is not None:
            cv2.line(img, top_pts[i], top_pts[j], (0, 225, 255), 2, cv2.LINE_AA)
        if bot_pts[i] is not None and top_pts[i] is not None:
            cv2.line(img, bot_pts[i], top_pts[i], (255, 220, 0), 2, cv2.LINE_AA)


def _render_verify_3d_op_box(world: Any, cal_dir: Path, q_obs: np.ndarray, live_over_bgr: np.ndarray) -> None:
    """Render calibrated SIM vs LIVE notched 3D working-zone check image."""
    import mujoco
    from so101.sim.cube_bowl import CUBE_HALF_M
    from so101.sim.elevated_pnp import OP_BOX_X, OP_BOX_Y, OP_BOX_Z, ROBOT_KEEPOUT_X, ROBOT_KEEPOUT_Y
    from so101.sim.view_match import _project, _render

    world.set_arm(q_obs)
    world.set_cube(np.array([0.24, 0.08, CUBE_HALF_M], dtype=np.float64), yaw_deg=15.0)
    world.set_bowl_xy(np.array([0.26, -0.10], dtype=np.float64))
    sim_box = cv2.cvtColor(_render(world, "overhead", 480, 640), cv2.COLOR_RGB2BGR)
    live_box = live_over_bgr.copy()

    cid = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead")
    cam_pos = world.data.cam_xpos[cid]
    cam_fwd = -world.data.cam_xmat[cid].reshape(3, 3)[:, 2]

    def _proj(pt: np.ndarray) -> tuple[int, int] | None:
        if float(np.dot(pt - cam_pos, cam_fwd)) <= 0.03:
            return None
        uv = _project(world, "overhead", pt, 640, 480)
        return (int(round(uv[0])), int(round(uv[1])))

    title_suffix = (
        f"x=[{OP_BOX_X[0]:.2f},{OP_BOX_X[1]:.2f}] y=[{OP_BOX_Y[0]:.2f},{OP_BOX_Y[1]:.2f}] "
        f"z=[{OP_BOX_Z[0]:.2f},{OP_BOX_Z[1]:.2f}] no-go x<={ROBOT_KEEPOUT_X[1]:.2f},|y|<={ROBOT_KEEPOUT_Y[1]:.2f}"
    )
    for img, title in ((sim_box, "Calibrated SIM"), (live_box, "LIVE")):
        _draw_notched_3d_zone(img, _proj, draw_keepout=True)
        cv2.rectangle(img, (0, 0), (640, 28), (15, 15, 15), -1)
        cv2.putText(img, f"{title}: {title_suffix}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(cal_dir / "verify_3d_op_box.jpg"), np.concatenate([sim_box, live_box], axis=1))


def render_straight_up_compare(world: Any, cal_dir: Path) -> None:
    """Render straight-up free views and, when live captures exist, 3-camera SIM/LIVE overlay."""
    import mujoco
    from so101.sim.cube_bowl import CUBE_HALF_M
    from so101.sim.view_match import _render

    su_path = cal_dir / "straight_up.json"
    if not su_path.is_file():
        return
    su = json.loads(su_path.read_text(encoding="utf-8"))
    world.set_cube(np.array([1.8, 1.8, CUBE_HALF_M], dtype=np.float64))
    world.set_bowl_xy(np.array([1.8, -1.8], dtype=np.float64))
    world.set_arm(np.asarray(su["q_obs_med"], dtype=np.float32))

    free_ren = mujoco.Renderer(world.model, 480, 640)
    panels = []
    try:
        for title, az in (("Side View (Vertical)", -90.0), ("Front View (Jaws Closed)", 0.0)):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.08, 0.0, 0.25]
            cam.distance = 0.82
            cam.azimuth = az
            cam.elevation = -5.0
            free_ren.update_scene(world.data, camera=cam)
            im = cv2.cvtColor(np.asarray(free_ren.render()), cv2.COLOR_RGB2BGR)
            cv2.putText(im, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            panels.append(im)
    finally:
        free_ren.close()

    sim_o = cv2.cvtColor(_render(world, "overhead", 480, 640), cv2.COLOR_RGB2BGR)
    over_up = sim_o.copy()
    cv2.putText(over_up, "Overhead (Straight Up)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    panels.append(over_up)
    row3 = np.concatenate(panels, axis=1)
    cv2.imwrite(str(cal_dir / "verify_straight_up.jpg"), row3)

    p_over = cal_dir / "straight_up_overhead.jpg"
    p_wrist = cal_dir / "straight_up_wrist.jpg"
    p_base = cal_dir / "straight_up_base.jpg"
    if not (p_over.is_file() and p_wrist.is_file() and p_base.is_file()):
        return

    sim_w = cv2.cvtColor(_render(world, "wrist_cam", 480, 640), cv2.COLOR_RGB2BGR)
    sim_b = cv2.cvtColor(_render(world, "base", 480, 640), cv2.COLOR_RGB2BGR)
    over_live = cv2.imread(str(p_over))
    wrist_live = cv2.imread(str(p_wrist))
    base_live = cv2.imread(str(p_base))

    d_str = "wrist_cam"
    p_dep = cal_dir / "straight_up_wrist_depth.npy"
    if p_dep.is_file():
        d_ren = mujoco.Renderer(world.model, 480, 640)
        d_ren.enable_depth_rendering()
        try:
            d_ren.update_scene(world.data, camera="wrist_cam")
            sd = np.asarray(d_ren.render(), dtype=np.float64)[80:450, 100:540] * 1000.0
            ld = np.load(p_dep).astype(np.float64)[80:450, 100:540]
            roi = (ld > 90.0) & (ld < 850.0) & (sd < 1000.0)
            if int(np.count_nonzero(roi)) > 300:
                d_str = f"wrist_cam (dErr={float(np.median(np.abs(sd[roi] - ld[roi]))):.1f}mm)"
        finally:
            d_ren.close()

    def _cmp_row(sim_bgr: np.ndarray, live_bgr: np.ndarray, title: str) -> np.ndarray:
        bl = cv2.addWeighted(live_bgr, 0.5, sim_bgr, 0.5, 0)
        sc = sim_bgr.copy()
        lc = live_bgr.copy()
        cv2.putText(sc, f"SIM {title}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
        cv2.putText(lc, f"LIVE {title}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
        cv2.putText(bl, f"50/50 BLEND {title}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
        return np.concatenate([sc, lc, bl], axis=1)

    rows = [
        _cmp_row(sim_o, over_live, "overhead (straight up)"),
        _cmp_row(sim_w, wrist_live, d_str),
        _cmp_row(sim_b, base_live, "base (straight up)"),
        row3,
    ]
    cv2.imwrite(str(cal_dir / "straight_up_3cam_compare.jpg"), np.concatenate(rows, axis=0))


def _solve_mujoco_jaw_ik(world: Any, target_m: np.ndarray, lo4: np.ndarray, hi4: np.ndarray) -> tuple[np.ndarray, float]:
    """Fast MuJoCo damped-LS Jacobian IK solver directly for _jaw_center(world)."""
    from so101.sim.cube_pick_check import _jaw_center

    target_m = np.asarray(target_m, dtype=np.float64)
    pan_ang = float(np.rad2deg(np.arctan2(target_m[1], max(target_m[0], 1e-4))))
    seeds = (
        np.array([pan_ang, -50.0, 45.0, 55.0], dtype=np.float64),
        np.array([pan_ang, -10.0, 15.0, 20.0], dtype=np.float64),
        np.array([-pan_ang, -50.0, 45.0, 55.0], dtype=np.float64),
        np.array([-pan_ang, -10.0, 15.0, 20.0], dtype=np.float64),
    )
    best_q = np.array([0.0, 0.0, 0.0, 0.0, -4.7, 8.0], dtype=np.float64)
    best_err = float("inf")
    q_full = best_q.copy()
    eps = 0.5
    lam2 = 0.002 ** 2

    for s4 in seeds:
        q4 = np.clip(s4, lo4, hi4)
        prev_err = float("inf")
        stall = 0
        for _ in range(35):
            q_full[:4] = q4
            world.set_arm(q_full.astype(np.float32))
            cur = _jaw_center(world)
            err_vec = target_m - cur
            err = float(np.linalg.norm(err_vec))
            if err < best_err:
                best_err = err
                best_q = q_full.copy()
            if err < 0.004:
                return best_q.astype(np.float32), best_err
            if prev_err - err < 1e-4:
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
            prev_err = err

            J = np.zeros((3, 4), dtype=np.float64)
            for k in range(4):
                qk = q4.copy()
                qk[k] += eps
                q_full[:4] = qk
                world.set_arm(q_full.astype(np.float32))
                J[:, k] = (_jaw_center(world) - cur) / eps

            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(3), err_vec)
            q4 = np.clip(q4 + np.clip(dq, -12.0, 12.0), lo4, hi4)

        q_full[:4] = q4
        world.set_arm(q_full.astype(np.float32))
        err = float(np.linalg.norm(target_m - _jaw_center(world)))
        if err < best_err:
            best_err = err
            best_q = q_full.copy()
        if best_err < 0.004:
            return best_q.astype(np.float32), best_err

    return best_q.astype(np.float32), best_err


def _draw_clipped_grid(
    img: np.ndarray,
    proj_fn: Any,
    xs: np.ndarray,
    ys: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    kx1: float,
    ky0: float,
    ky1: float,
) -> None:
    """Draw 5cm grid lines on z=0, splitting segments cleanly around robot keep-out notch."""
    for wx in xs:
        if wx < kx1 - 1e-6:
            segs = [((wx, y0), (wx, ky0)), ((wx, ky1), (wx, y1))]
        else:
            segs = [((wx, y0), (wx, y1))]
        for (ax, ay), (bx, by) in segs:
            p0 = proj_fn(np.array([ax, ay, 0.0]))
            p1 = proj_fn(np.array([bx, by, 0.0]))
            if p0 is not None and p1 is not None:
                cv2.line(img, p0, p1, (0, 140, 0), 1, cv2.LINE_AA)
    for wy in ys:
        start_x = kx1 if (ky0 + 1e-6 < wy < ky1 - 1e-6) else x0
        p0 = proj_fn(np.array([start_x, wy, 0.0]))
        p1 = proj_fn(np.array([x1, wy, 0.0]))
        if p0 is not None and p1 is not None:
            cv2.line(img, p0, p1, (0, 140, 0), 1, cv2.LINE_AA)


def render_working_zone_3d(world: Any, cal_dir: Path) -> dict[str, Any]:
    """Sweep 5cm reachability in the trimmed working zone and render working_zone_3d.jpg."""
    import mujoco
    from so101.sim.calibration import joint_limits_from_calibration, load_follower_calibration
    from so101.sim.cube_bowl import CUBE_HALF_M
    from so101.sim.elevated_pnp import (
        OP_BOX_X,
        OP_BOX_Y,
        OP_BOX_Z,
        ROBOT_KEEPOUT_X,
        ROBOT_KEEPOUT_Y,
        in_working_zone,
    )
    from so101.sim.view_match import _project, _render

    poses = json.loads((cal_dir / "poses.json").read_text(encoding="utf-8"))
    q_rest = np.asarray(poses[0]["q_obs"], dtype=np.float32)

    cal_limits = joint_limits_from_calibration(load_follower_calibration())
    usable_lo = np.array([-120.0, -125.0, -85.0, -40.0], dtype=np.float64)
    usable_hi = np.array([120.0, 95.0, 120.0, 125.0], dtype=np.float64)
    if cal_limits is not None:
        lo4 = np.maximum(usable_lo, np.asarray(cal_limits[0][:4], dtype=np.float64))
        hi4 = np.minimum(usable_hi, np.asarray(cal_limits[1][:4], dtype=np.float64))
    else:
        lo4, hi4 = usable_lo, usable_hi

    xs = np.round(np.arange(OP_BOX_X[0], OP_BOX_X[1] + 1e-6, 0.05), 3)
    ys = np.round(np.arange(OP_BOX_Y[0], OP_BOX_Y[1] + 1e-6, 0.05), 3)

    grid_cells: list[dict[str, Any]] = []
    excluded_keepout = 0
    for wx in xs:
        for wy in ys:
            if not in_working_zone(float(wx), float(wy)):
                excluded_keepout += 1
                continue
            _, err_low = _solve_mujoco_jaw_ik(world, np.array([wx, wy, 0.025]), lo4, hi4)
            _, err_high = _solve_mujoco_jaw_ik(world, np.array([wx, wy, 0.085]), lo4, hi4)
            low_ok = err_low < 0.012
            high_ok = err_high < 0.012
            status = "full" if (low_ok and high_ok) else ("partial" if (low_ok or high_ok) else "out")
            grid_cells.append({
                "x": float(wx),
                "y": float(wy),
                "r": float(np.hypot(wx, wy)),
                "status": status,
            })

    full_cells = [c for c in grid_cells if c["status"] == "full"]
    part_cells = [c for c in grid_cells if c["status"] == "partial"]
    out_cells = [c for c in grid_cells if c["status"] == "out"]
    reach_cells = full_cells + part_cells

    world.set_cube(np.array([0.24, 0.08, CUBE_HALF_M], dtype=np.float64), yaw_deg=15.0)
    world.set_bowl_xy(np.array([0.26, -0.10], dtype=np.float64))
    world.set_arm(q_rest)

    W, H = 640, 480
    sim_over_bgr = cv2.cvtColor(_render(world, "overhead", H, W), cv2.COLOR_RGB2BGR)
    live_over_bgr = cv2.imread(str(cal_dir / "p0_rest_overhead.jpg"))
    sim_base_bgr = cv2.cvtColor(_render(world, "base", H, W), cv2.COLOR_RGB2BGR)
    live_base_bgr = cv2.imread(str(cal_dir / "p0_rest_base.jpg"))
    blend_base_bgr = cv2.addWeighted(sim_base_bgr, 0.5, live_base_bgr, 0.5, 0.0)

    def _named_proj(cam_name: str):
        cid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
        cam_pos = world.data.cam_xpos[cid].copy()
        cam_fwd = -world.data.cam_xmat[cid].reshape(3, 3)[:, 2].copy()

        def _proj(pt_w: np.ndarray) -> tuple[int, int] | None:
            if float(np.dot(pt_w - cam_pos, cam_fwd)) <= 0.03:
                return None
            uv = _project(world, cam_name, pt_w, W, H)
            return (int(round(uv[0])), int(round(uv[1])))

        return _proj

    def _draw_dots(img: np.ndarray, proj_fn: Any, *, min_x: float = -9.0, rad_scale: float = 1.0) -> None:
        for c in grid_cells:
            if c["x"] < min_x:
                continue
            pt = proj_fn(np.array([c["x"], c["y"], 0.002]))
            if pt is None:
                continue
            if not (0 <= pt[0] < W and 0 <= pt[1] < H):
                continue
            if c["status"] == "full":
                col, rad = (0, 255, 100), max(2, int(round(4 * rad_scale)))
            elif c["status"] == "partial":
                col, rad = (0, 220, 255), max(2, int(round(4 * rad_scale)))
            else:
                col, rad = (40, 60, 240), max(2, int(round(3 * rad_scale)))
            cv2.circle(img, pt, rad, col, -1, cv2.LINE_AA)
            if rad_scale >= 1.0:
                cv2.circle(img, pt, rad, (20, 20, 20), 1, cv2.LINE_AA)

    proj_over = _named_proj("overhead")
    proj_base = _named_proj("base")

    x0, x1 = float(OP_BOX_X[0]), float(OP_BOX_X[1])
    y0, y1 = float(OP_BOX_Y[0]), float(OP_BOX_Y[1])
    z0, z1 = float(OP_BOX_Z[0]), float(OP_BOX_Z[1])
    kx1 = float(ROBOT_KEEPOUT_X[1])
    ky0, ky1 = float(ROBOT_KEEPOUT_Y[0]), float(ROBOT_KEEPOUT_Y[1])

    for panel in (sim_over_bgr, live_over_bgr):
        _draw_clipped_grid(panel, proj_over, xs, ys, x0, x1, y0, y1, kx1, ky0, ky1)
        _draw_dots(panel, proj_over)
        _draw_notched_3d_zone(panel, proj_over, draw_keepout=True)

    # Bottom-Left: depth-clipped side/horizon rectangle for x >= 0.15m
    base_corners = np.array([
        [0.15, y0, z0], [x1, y0, z0], [x1, y1, z0], [0.15, y1, z0],
        [0.15, y0, z1], [x1, y0, z1], [x1, y1, z1], [0.15, y1, z1],
    ], dtype=np.float64)
    bp = [proj_base(c) for c in base_corners]
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        if bp[i] and bp[j]:
            cv2.line(blend_base_bgr, bp[i], bp[j], (0, 230, 0), 2, cv2.LINE_AA)
    for i, j in ((4, 5), (5, 6), (6, 7), (7, 4)):
        if bp[i] and bp[j]:
            cv2.line(blend_base_bgr, bp[i], bp[j], (0, 225, 255), 2, cv2.LINE_AA)
    for i, j in ((0, 4), (1, 5), (2, 6), (3, 7)):
        if bp[i] and bp[j]:
            cv2.line(blend_base_bgr, bp[i], bp[j], (255, 220, 0), 2, cv2.LINE_AA)
    _draw_dots(blend_base_bgr, proj_base, min_x=0.15, rad_scale=0.75)

    # Bottom-Right: SIM 3D Isometric View
    iso_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(iso_cam)
    iso_cam.azimuth = -35.0
    iso_cam.elevation = -32.0
    iso_cam.distance = 0.92
    iso_cam.lookat[:] = [0.27, 0.0, 0.03]

    iso_renderer = mujoco.Renderer(world.model, height=H, width=W)
    try:
        iso_renderer.update_scene(world.data, camera=iso_cam)
        iso_bgr = cv2.cvtColor(iso_renderer.render(), cv2.COLOR_RGB2BGR)
        g0, g1 = iso_renderer._scene.camera[0], iso_renderer._scene.camera[1]
        iso_pos = 0.5 * (np.array(g0.pos, dtype=np.float64) + np.array(g1.pos, dtype=np.float64))
        iso_fwd = 0.5 * (np.array(g0.forward, dtype=np.float64) + np.array(g1.forward, dtype=np.float64))
        iso_fwd /= np.linalg.norm(iso_fwd)
        iso_up = 0.5 * (np.array(g0.up, dtype=np.float64) + np.array(g1.up, dtype=np.float64))
        iso_up /= np.linalg.norm(iso_up)
        iso_right = np.cross(iso_fwd, iso_up)
        iso_right /= np.linalg.norm(iso_right)
        iso_up = np.cross(iso_right, iso_fwd)
        fy = 0.5 * H / np.tan(0.5 * np.deg2rad(float(world.model.vis.global_.fovy)))

        def _proj_iso(pt_w: np.ndarray) -> tuple[int, int] | None:
            rel = pt_w - iso_pos
            zc = float(np.dot(rel, iso_fwd))
            if zc <= 0.03:
                return None
            xc = float(np.dot(rel, iso_right))
            yc = float(np.dot(rel, iso_up))
            return (int(round(0.5 * W + fy * (xc / zc))), int(round(0.5 * H - fy * (yc / zc))))

        _draw_clipped_grid(iso_bgr, _proj_iso, xs, ys, x0, x1, y0, y1, kx1, ky0, ky1)
        _draw_dots(iso_bgr, _proj_iso)
        _draw_notched_3d_zone(iso_bgr, _proj_iso, draw_keepout=True)
    finally:
        iso_renderer.close()

    def _banner(img: np.ndarray, title: str, subtitle: str) -> None:
        cv2.rectangle(img, (0, 0), (W, 44), (15, 15, 15), -1)
        cv2.putText(img, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, subtitle, (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 240, 190), 1, cv2.LINE_AA)

    _banner(
        sim_over_bgr,
        f"SIM overhead: Safe Working Zone ({int(round((x1-x0)*100))}x{int(round((y1-y0)*100))}x{int(round((z1-z0)*100))} cm)",
        f"Full({len(full_cells)}) Partial({len(part_cells)}) Out({len(out_cells)}) Keepout({excluded_keepout})",
    )
    _banner(
        live_over_bgr,
        "LIVE overhead (p0_rest): Trimmed + Robot Keep-out",
        f"x=[{x0:.2f},{x1:.2f}] y=[{y0:.2f},{y1:.2f}] | NO-GO x<={kx1:.2f}, |y|<={ky1:.2f}",
    )
    _banner(
        blend_base_bgr,
        "50/50 BLEND base: Side/Horizon Envelope (x>=0.15m)",
        f"Depth-clipped box y=[{y0:.2f},{y1:.2f}] z=[{z0:.2f},{z1:.2f}] m",
    )
    _banner(
        iso_bgr,
        "SIM 3D Isometric View: Trimmed 5cm Working Zone",
        "Green=z2.5-8.5cm Yellow=partial Red=out/NO-GO",
    )

    cv2.rectangle(sim_over_bgr, (8, H - 72), (255, H - 8), (15, 15, 15), -1)
    cv2.circle(sim_over_bgr, (20, H - 56), 5, (0, 255, 100), -1)
    cv2.putText(sim_over_bgr, f"Full z=2.5..8.5cm ({len(full_cells)} pts)", (32, H - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.circle(sim_over_bgr, (20, H - 38), 5, (0, 220, 255), -1)
    cv2.putText(sim_over_bgr, f"Partial 1-height ({len(part_cells)} pts)", (32, H - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.circle(sim_over_bgr, (20, H - 20), 4, (40, 60, 240), -1)
    cv2.putText(sim_over_bgr, f"Out ({len(out_cells)}) / Keepout ({excluded_keepout})", (32, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)

    canvas = np.concatenate([
        np.concatenate([sim_over_bgr, live_over_bgr], axis=1),
        np.concatenate([blend_base_bgr, iso_bgr], axis=1),
    ], axis=0)
    out_path = cal_dir / "working_zone_3d.jpg"
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    return {
        "image": str(out_path),
        "box_x": [x0, x1],
        "box_y": [y0, y1],
        "box_z": [z0, z1],
        "robot_keepout_x": [float(ROBOT_KEEPOUT_X[0]), kx1],
        "robot_keepout_y": [ky0, ky1],
        "grid_active": len(grid_cells),
        "excluded_keepout": excluded_keepout,
        "full": len(full_cells),
        "partial": len(part_cells),
        "reachable": len(reach_cells),
        "out": len(out_cells),
        "full_bounds": {
            "x": [min(c["x"] for c in full_cells), max(c["x"] for c in full_cells)],
            "y": [min(c["y"] for c in full_cells), max(c["y"] for c in full_cells)],
            "r": [round(min(c["r"] for c in full_cells), 3), round(max(c["r"] for c in full_cells), 3)],
        } if full_cells else None,
        "reachable_bounds": {
            "x": [min(c["x"] for c in reach_cells), max(c["x"] for c in reach_cells)],
            "y": [min(c["y"] for c in reach_cells), max(c["y"] for c in reach_cells)],
            "r": [round(min(c["r"] for c in reach_cells), 3), round(max(c["r"] for c in reach_cells), 3)],
        } if reach_cells else None,
    }


def _plan_safe_pnp_trajectory() -> np.ndarray:
    """Build and clearance-check a smooth live-safe pick-and-place trajectory in MuJoCo."""
    import mujoco
    from so101.sim.cube_bowl import CUBE_HALF_M, CubeBowlWorld
    from so101.sim.cube_pick_check import fit_tip_transform
    from so101.sim.elevated_pnp import _interp_waypoints, _solve_jaw_target

    limits = joint_limits_from_calibration(load_follower_calibration())
    world = CubeBowlWorld(apply_saved_match=True)
    try:
        world.set_cube(np.array([1.8, 1.8, CUBE_HALF_M]))
        world.set_bowl_xy(np.array([1.8, -1.8]))
        coef = fit_tip_transform(world)

        q_rest = clamp_qpos(SAFE_REST_Q, limits)
        q_hover = _solve_jaw_target(world, coef, np.array([0.25, 0.08, 0.115]), q_rest, gripper=8.0)
        q_grasp = _solve_jaw_target(world, coef, np.array([0.25, 0.08, 0.035]), q_hover, gripper=8.0)
        q_close = q_grasp.copy()
        q_close[5] = 55.0
        q_lift = _solve_jaw_target(world, coef, np.array([0.25, 0.08, 0.135]), q_close, gripper=55.0)
        q_carry = _solve_jaw_target(world, coef, np.array([0.27, -0.08, 0.135]), q_lift, gripper=55.0)
        q_place = _solve_jaw_target(world, coef, np.array([0.27, -0.08, 0.085]), q_carry, gripper=55.0)
        q_open = q_place.copy()
        q_open[5] = 8.0
        q_retreat = _solve_jaw_target(world, coef, np.array([0.27, -0.08, 0.135]), q_open, gripper=8.0)

        waypoints = [
            (q_rest, 1),
            (q_hover, 28),
            (q_grasp, 20),
            (q_close, 14),
            (q_lift, 20),
            (q_carry, 28),
            (q_place, 18),
            (q_open, 12),
            (q_retreat, 15),
            (q_rest, 25),
        ]
        traj = np.stack([clamp_qpos(q, limits) for q in _interp_waypoints(waypoints)], axis=0).astype(np.float32)

        lid_pad = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "pinc_left_pad"))
        min_z_mm = float("inf")
        for idx, q in enumerate(traj):
            world.set_arm(q)
            R_pad = world.data.geom_xmat[lid_pad].reshape(3, 3)
            half_pad = world.model.geom_size[lid_pad]
            z_bot_mm = (
                float(world.data.geom_xpos[lid_pad][2]) - float(np.sum(np.abs(R_pad[2, :]) * half_pad))
            ) * 1000.0
            min_z_mm = min(min_z_mm, z_bot_mm)
            if z_bot_mm < 6.0:
                raise RuntimeError(f"Trajectory frame {idx} unsafe clearance z_bot={z_bot_mm:.1f}mm < 6.0mm")
        print(f"[live_traj] Pre-planned {len(traj)} frames (min pad_bot_z={min_z_mm:.1f}mm >= 6.0mm)", flush=True)
        return traj
    finally:
        world.close()


def _tile_cam_row(sim_bgr: np.ndarray, live_bgr: np.ndarray, label: str) -> np.ndarray:
    blend = cv2.addWeighted(live_bgr, 0.5, sim_bgr, 0.5, 0)
    cv2.putText(sim_bgr, f"SIM {label}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)
    cv2.putText(live_bgr, f"LIVE {label}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
    return np.concatenate([sim_bgr, live_bgr, blend], axis=1)


def _render_traj_comparison(
    out_dir: Path,
    q_obs_aligned: np.ndarray,
    live_over_aligned: list[np.ndarray],
    live_wrist_aligned: list[np.ndarray],
    live_base_aligned: list[np.ndarray],
    *,
    fps: int,
    n_total_frames: int,
    zmq_lag: int,
    joint_track_err_deg: float,
    live_depth_aligned: list[np.ndarray] | None = None,
    preserved_depth_metrics: tuple[float, float] | None = None,
    save_baseplate_zoom: bool = True,
) -> dict[str, Any]:
    """Render 3-camera SIM-vs-LIVE comparison video, keyframe sheets, and metrics."""
    import mujoco
    from so101.sim.cube_bowl import CUBE_HALF_M, CubeBowlWorld
    from so101.sim.view_match import _close_renderers, _render

    n_cmp = min(len(q_obs_aligned), len(live_over_aligned), len(live_wrist_aligned), len(live_base_aligned))
    over_samples = [{"over_bgr": bgr} for bgr in live_over_aligned[:n_cmp]]
    base_samples = [{"base_bgr": bgr} for bgr in live_base_aligned[:n_cmp]]
    live_over_masks = _live_overhead_arm_masks(over_samples)
    live_base_masks = _live_base_arm_masks(base_samples)
    edge_rows = _detect_live_table_edge_rows(over_samples)

    world = CubeBowlWorld(apply_saved_match=True)
    seg_ren = mujoco.Renderer(world.model, 480, 640)
    seg_ren.enable_segmentation_rendering()
    d_ren = None
    if live_depth_aligned is not None:
        d_ren = mujoco.Renderer(world.model, 480, 640)
        d_ren.enable_depth_rendering()
    arm_gids = np.array(sorted(_arm_geom_ids(world.model)), dtype=np.int32)

    over_ious: list[float] = []
    base_ious: list[float] = []
    depth_errs: list[float] = []
    over_tiles: list[np.ndarray] = []
    wrist_tiles: list[np.ndarray] = []
    base_tiles: list[np.ndarray] = []
    zoom_crops: dict[int, np.ndarray] = {}

    vid_path = out_dir / "traj_compare_3cam.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (960, 720))

    try:
        world.set_cube(np.array([1.8, 1.8, CUBE_HALF_M]))
        world.set_bowl_xy(np.array([1.8, -1.8]))
        world.set_arm(q_obs_aligned[0])
        over_edge_err_px = _mean_overhead_edge_err_px(world, edge_rows)

        for i in range(n_cmp):
            world.set_arm(q_obs_aligned[i])
            sim_o = cv2.cvtColor(_render(world, "overhead", 480, 640), cv2.COLOR_RGB2BGR)
            sim_w = cv2.cvtColor(_render(world, "wrist_cam", 480, 640), cv2.COLOR_RGB2BGR)
            sim_b = cv2.cvtColor(_render(world, "base", 480, 640), cv2.COLOR_RGB2BGR)

            sm_o = _render_arm_seg_mask(seg_ren, world.data, "overhead", arm_gids)
            lm_o = live_over_masks[i]
            o_iou = float(np.logical_and(lm_o, sm_o).sum()) / max(1.0, float(np.logical_or(lm_o, sm_o).sum()))
            over_ious.append(o_iou)

            sm_b = _render_arm_seg_mask(seg_ren, world.data, "base", arm_gids)[:385, 140:520]
            lm_b = live_base_masks[i][:385, 140:520]
            if int(lm_b.sum()) > 2500:
                base_ious.append(float(np.logical_and(lm_b, sm_b).sum()) / max(1.0, float(np.logical_or(lm_b, sm_b).sum())))

            d_str = ""
            if d_ren is not None and live_depth_aligned is not None:
                d_ren.update_scene(world.data, camera="wrist_cam")
                sd = np.asarray(d_ren.render(), dtype=np.float64)[80:450, 100:540] * 1000.0
                ld = live_depth_aligned[i].astype(np.float64)[80:450, 100:540]
                roi = (ld > 90.0) & (ld < 850.0) & (sd < 1000.0)
                d_err = float(np.median(np.abs(sd[roi] - ld[roi]))) if int(np.count_nonzero(roi)) > 300 else float("nan")
                if np.isfinite(d_err):
                    depth_errs.append(d_err)
                    d_str = f"dErr={d_err:.1f}mm"

            if save_baseplate_zoom and i in (28, 52, 128):
                bl_full = cv2.addWeighted(live_over_aligned[i], 0.5, sim_o, 0.5, 0)
                crop = cv2.resize(bl_full[170:335, 10:165], (310, 330), interpolation=cv2.INTER_NEAREST)
                cv2.putText(crop, f"s{i} 50/50", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                zoom_crops[i] = crop

            row_o = _tile_cam_row(sim_o, live_over_aligned[i].copy(), f"Over s{i} IoU={o_iou:.2f}")
            row_w = _tile_cam_row(sim_w, live_wrist_aligned[i].copy(), f"Wrist s{i} {d_str}")
            row_b = _tile_cam_row(sim_b, live_base_aligned[i].copy(), f"Base s{i}")

            frame_v = np.concatenate(
                [cv2.resize(row_o, (960, 240)), cv2.resize(row_w, (960, 240)), cv2.resize(row_b, (960, 240))],
                axis=0,
            )
            vw.write(frame_v)
            over_tiles.append(cv2.resize(row_o, (960, 240)))
            wrist_tiles.append(cv2.resize(row_w, (960, 240)))
            base_tiles.append(cv2.resize(row_b, (960, 240)))

        key_idxs = sorted({max(0, min(n_cmp - 1, k)) for k in (0, 28, 52, 60, 82, 128)})
        cv2.imwrite(str(out_dir / "traj_compare_overhead.jpg"), np.concatenate([over_tiles[k] for k in key_idxs], axis=0))
        cv2.imwrite(str(out_dir / "traj_compare_wrist.jpg"), np.concatenate([wrist_tiles[k] for k in key_idxs], axis=0))
        cv2.imwrite(str(out_dir / "traj_compare_base.jpg"), np.concatenate([base_tiles[k] for k in key_idxs], axis=0))
        if save_baseplate_zoom and zoom_crops:
            cv2.imwrite(
                str(out_dir / "traj_baseplate_zoom.jpg"),
                np.concatenate([zoom_crops[k] for k in sorted(zoom_crops)], axis=1),
            )
    finally:
        vw.release()
        seg_ren.close()
        if d_ren is not None:
            d_ren.close()
        _close_renderers()
        world.close()

    if depth_errs:
        w_med, w_mean = round(float(np.median(depth_errs)), 1), round(float(np.mean(depth_errs)), 1)
    elif preserved_depth_metrics is not None:
        w_med, w_mean = preserved_depth_metrics
    else:
        w_med, w_mean = -1.0, -1.0

    metrics = {
        "n_frames": int(n_total_frames),
        "fps": int(fps),
        "zmq_lag_frames": int(zmq_lag),
        "joint_track_mean_abs_err_deg": round(float(joint_track_err_deg), 2),
        "overhead_edge_err_px": round(over_edge_err_px, 2),
        "overhead_iou_mean": round(float(np.mean(over_ious)), 4),
        "wrist_depth_med_err_mm": w_med,
        "wrist_depth_mean_err_mm": w_mean,
        "base_iou_mean": round(float(np.mean(base_ious)), 4) if base_ious else 0.0,
        "base_active_frames": int(len(base_ious)),
        "video": str(vid_path),
        "sheets": {
            "overhead": str(out_dir / "traj_compare_overhead.jpg"),
            "wrist": str(out_dir / "traj_compare_wrist.jpg"),
            "base": str(out_dir / "traj_compare_base.jpg"),
        },
    }
    if save_baseplate_zoom and zoom_crops:
        metrics["sheets"]["baseplate_zoom"] = str(out_dir / "traj_baseplate_zoom.jpg")
    (out_dir / "traj_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def record_and_compare_live_trajectory(fps: int = 15) -> dict[str, Any]:
    """Execute one smooth trajectory on the live follower arm and compare all 3 cameras + depth vs MuJoCo."""
    from so101.sim.cube_bowl import CUBE_HALF_M, CubeBowlWorld
    from so101.sim.view_match import _close_renderers, _render

    traj = _plan_safe_pnp_trajectory()
    out_dir = project_root() / "outputs" / "ik_pick" / "live_traj_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    install_shutdown_interrupt()
    cams = load_cameras()
    over_cfg = next((c for c in cams if c.name == "overhead"), cams[0])
    rgbd = LatestZMQRGBD(over_cfg.zmq_host, over_cfg.zmq_port)

    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        imgs = rgbd.latest_images()
        if all(k in imgs for k in ("overhead", "wrist", "base")) and rgbd.latest_depth("wrist") is not None:
            break
        time.sleep(0.1)
    else:
        rgbd.close()
        raise RuntimeError(f"Timed out waiting for ZMQ streams (got {list(rgbd.latest_images().keys())})")

    follower = make_follower(load_ports(), camera=None, with_cameras=False)
    try:
        follower.connect(calibrate=False)
    except TypeError:
        follower.connect()

    q_obs_list: list[np.ndarray] = []
    live_over_list: list[np.ndarray] = []
    live_wrist_list: list[np.ndarray] = []
    live_base_list: list[np.ndarray] = []
    live_depth_list: list[np.ndarray] = []
    dt = 1.0 / float(fps)

    try:
        q_cur = read_follower_qpos(follower)
        _move_smooth(follower, q_cur, traj[0], steps=30, fps=float(fps))
        time.sleep(0.3)

        print(f"[live_traj] Recording {len(traj)} live frames @ {fps} Hz...", flush=True)
        for q_cmd in traj:
            t0 = time.perf_counter()
            follower.send_action(action_dict_from_qpos(q_cmd))
            q_obs = read_follower_qpos(follower)
            o_rgb = rgbd.latest_rgb("overhead")
            w_rgb = rgbd.latest_rgb("wrist")
            b_rgb = rgbd.latest_rgb("base")
            w_dep = rgbd.latest_depth("wrist")
            if o_rgb is None or w_rgb is None or b_rgb is None or w_dep is None:
                raise RuntimeError("Missing live camera frame during trajectory capture")

            q_obs_list.append(q_obs.copy())
            live_over_list.append(cv2.cvtColor(o_rgb, cv2.COLOR_RGB2BGR))
            live_wrist_list.append(cv2.cvtColor(w_rgb, cv2.COLOR_RGB2BGR))
            live_base_list.append(cv2.cvtColor(b_rgb, cv2.COLOR_RGB2BGR))
            live_depth_list.append(w_dep.copy())

            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
    finally:
        try:
            safe_power_down(follower, SAFE_REST_Q, sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[live_traj] disconnect: {exc}", flush=True)
            rgbd.close()

    q_obs_arr = np.stack(q_obs_list, axis=0).astype(np.float32)
    np.savez(out_dir / "traj_data.npz", q_cmd=traj, q_obs=q_obs_arr, fps=np.array([fps]))

    # Estimate ZMQ video stream latency lag in {0..4} frames via overhead motion cross-correlation.
    n_raw = len(q_obs_arr)
    world = CubeBowlWorld(apply_saved_match=True)
    try:
        world.set_cube(np.array([1.8, 1.8, CUBE_HALF_M]))
        world.set_bowl_xy(np.array([1.8, -1.8]))
        sim_over_gray = []
        for i in range(n_raw):
            world.set_arm(q_obs_arr[i])
            sim_over_gray.append(cv2.cvtColor(_render(world, "overhead", 240, 320), cv2.COLOR_RGB2GRAY).astype(np.float32))
    finally:
        _close_renderers()
        world.close()

    live_over_small = [cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (320, 240)).astype(np.float32) for b in live_over_list]
    m_sim = np.array([np.mean(np.abs(sim_over_gray[i] - sim_over_gray[i - 1])) for i in range(1, n_raw)])
    m_live = np.array([np.mean(np.abs(live_over_small[i] - live_over_small[i - 1])) for i in range(1, n_raw)])
    zmq_lag = 0
    best_corr = -1.0
    for cand_lag in range(5):
        a = m_sim[: len(m_sim) - cand_lag] if cand_lag > 0 else m_sim
        b = m_live[cand_lag:]
        if len(a) > 10 and np.std(a) > 1e-6 and np.std(b) > 1e-6:
            c = float(np.corrcoef(a, b)[0, 1])
            if c > best_corr:
                best_corr = c
                zmq_lag = cand_lag
    print(f"[live_traj] Compensating ZMQ video lag = {zmq_lag} frames (corr={best_corr:.4f})", flush=True)

    n_cmp = n_raw - zmq_lag
    return _render_traj_comparison(
        out_dir,
        q_obs_arr[:n_cmp],
        live_over_list[zmq_lag:],
        live_wrist_list[zmq_lag:],
        live_base_list[zmq_lag:],
        fps=fps,
        n_total_frames=n_raw,
        zmq_lag=zmq_lag,
        joint_track_err_deg=float(np.mean(np.abs(q_obs_arr[:, :5] - traj[:, :5]))),
        live_depth_aligned=live_depth_list[zmq_lag:],
    )


def rerender_traj_compare() -> dict[str, Any]:
    """Re-render SIM vs LIVE trajectory comparisons offline from saved video + joint telemetry."""
    out_dir = project_root() / "outputs" / "ik_pick" / "live_traj_compare"
    vid_path = out_dir / "traj_compare_3cam.mp4"
    tdata = np.load(out_dir / "traj_data.npz")
    q_obs_arr = np.asarray(tdata["q_obs"], dtype=np.float32)
    q_cmd_arr = np.asarray(tdata["q_cmd"], dtype=np.float32)
    fps = int(np.asarray(tdata["fps"]).reshape(-1)[0]) if "fps" in tdata else 15

    metrics_path = out_dir / "traj_metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    zmq_lag = int(saved.get("zmq_lag_frames", 2))
    depth_pair = (
        float(saved.get("wrist_depth_med_err_mm", -1.0)),
        float(saved.get("wrist_depth_mean_err_mm", -1.0)),
    )
    track_err = float(saved.get("joint_track_mean_abs_err_deg", float(np.mean(np.abs(q_obs_arr[:, :5] - q_cmd_arr[:, :5])))))

    # Read ALL frames before opening VideoWriter to overwrite vid_path.
    live_over_list: list[np.ndarray] = []
    live_wrist_list: list[np.ndarray] = []
    live_base_list: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open saved trajectory comparison video: {vid_path}")
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            live_over_list.append(cv2.resize(fr[0:240, 320:640], (640, 480)))
            live_wrist_list.append(cv2.resize(fr[240:480, 320:640], (640, 480)))
            live_base_list.append(cv2.resize(fr[480:720, 320:640], (640, 480)))
    finally:
        cap.release()

    if not live_over_list:
        raise RuntimeError(f"No frames read from {vid_path}")

    n_cmp = min(len(live_over_list), max(0, len(q_obs_arr) - zmq_lag))
    return _render_traj_comparison(
        out_dir,
        q_obs_arr[:n_cmp],
        live_over_list[:n_cmp],
        live_wrist_list[:n_cmp],
        live_base_list[:n_cmp],
        fps=fps,
        n_total_frames=int(len(q_obs_arr)),
        zmq_lag=zmq_lag,
        joint_track_err_deg=track_err,
        preserved_depth_metrics=depth_pair,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--record-traj", action="store_true")
    parser.add_argument("--rerender-traj", action="store_true")
    args = parser.parse_args()
    out: dict[str, Any] = {}
    if args.capture or args.all:
        out["capture"] = capture_live_calibration()
    if args.fit or args.all:
        out["fit"] = fit_scene_from_capture()
    if args.record_traj:
        out["record_traj"] = record_and_compare_live_trajectory()
    if args.rerender_traj:
        out["rerender_traj"] = rerender_traj_compare()
    print(json.dumps(out, indent=2))
