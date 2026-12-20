"""Fit MuJoCo wrist and overhead cameras to live SO-101 views."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from so101.config import project_root
from so101.sim.cube_bowl import CUBE_HALF_M, GRIPPER_OPEN_CMD, CubeBowlWorld
from so101.sim.cube_pick_check import _jaw_tips, fit_tip_transform, map_tip_mm

MATCH_PATH = project_root() / "outputs" / "ik_pick" / "view_match.npz"
TRAIN_DIR = project_root() / "outputs" / "ik_pick" / "view_train"
IMAGE_W = 640
IMAGE_H = 480


def load_match(path: Path | None = None) -> dict[str, np.ndarray] | None:
    """Load a saved camera match, or None if it has not been trained."""
    target = MATCH_PATH if path is None else Path(path)
    if not target.is_file():
        return None
    with np.load(target) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def apply_match(world: CubeBowlWorld, match: dict[str, np.ndarray] | None = None) -> bool:
    """Apply a saved wrist and overhead camera match. Returns True if applied.

    With PincOpen EE the stock absolute wrist pose no longer matches the dataset
    (longer fingers / D405-over-gripper). Re-apply ``wrist_params`` from the
    model's XML wrist default, then nudge for the Pinc mount.
    """
    import mujoco

    fitted = load_match() if match is None else match
    if fitted is None:
        return False
    wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
    oid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
    bid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "base"))
    if wid >= 0 and "wrist_pos" in fitted:
        use_pinc = bool(getattr(world, "pinc_mujoco", False))
        # Pinc remounts wrist_cam onto pinc_base in pinc_mujoco; stock absolute
        # / wrist_params were fit on camera_mount and would break D405 framing.
        if use_pinc:
            body = int(world.model.cam_bodyid[wid])
            body_name = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
            if body_name == "pinc_base":
                if "pinc_wrist_pos" in fitted:
                    world.model.cam_pos[wid] = np.asarray(fitted["pinc_wrist_pos"], dtype=np.float64).reshape(3)
                    world.model.cam_quat[wid] = np.asarray(fitted["pinc_wrist_quat"], dtype=np.float64).reshape(4)
                    world.model.cam_fovy[wid] = float(np.asarray(fitted["pinc_wrist_fovy"]).reshape(-1)[0])
            else:
                world.model.cam_pos[wid] = np.asarray(fitted["wrist_pos"], dtype=np.float64).reshape(3)
                world.model.cam_quat[wid] = np.asarray(fitted["wrist_quat"], dtype=np.float64).reshape(4)
                world.model.cam_fovy[wid] = float(np.asarray(fitted["wrist_fovy"]).reshape(-1)[0])
        else:
            world.model.cam_pos[wid] = np.asarray(fitted["wrist_pos"], dtype=np.float64).reshape(3)
            world.model.cam_quat[wid] = np.asarray(fitted["wrist_quat"], dtype=np.float64).reshape(4)
            world.model.cam_fovy[wid] = float(np.asarray(fitted["wrist_fovy"]).reshape(-1)[0])
    elif wid >= 0 and bool(getattr(world, "pinc_mujoco", False)) and "pinc_wrist_pos" in fitted:
        world.model.cam_pos[wid] = np.asarray(fitted["pinc_wrist_pos"], dtype=np.float64).reshape(3)
        world.model.cam_quat[wid] = np.asarray(fitted["pinc_wrist_quat"], dtype=np.float64).reshape(4)
        world.model.cam_fovy[wid] = float(np.asarray(fitted["pinc_wrist_fovy"]).reshape(-1)[0])
    if oid >= 0 and "overhead_pos" in fitted:
        world.model.cam_pos[oid] = np.asarray(fitted["overhead_pos"], dtype=np.float64).reshape(3)
        world.model.cam_quat[oid] = np.asarray(fitted["overhead_quat"], dtype=np.float64).reshape(4)
        world.model.cam_fovy[oid] = float(np.asarray(fitted["overhead_fovy"]).reshape(-1)[0])
    if bid >= 0 and "base_pos" in fitted:
        world.model.cam_pos[bid] = np.asarray(fitted["base_pos"], dtype=np.float64).reshape(3)
        world.model.cam_quat[bid] = np.asarray(fitted["base_quat"], dtype=np.float64).reshape(4)
        world.model.cam_fovy[bid] = float(np.asarray(fitted["base_fovy"]).reshape(-1)[0])
    return True


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = (float(v) for v in a)
    w2, x2, y2, z2 = (float(v) for v in b)
    q = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _axes(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, x, y, z = (float(v) for v in quat)
    x_axis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], dtype=np.float64)
    y_axis = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dtype=np.float64)
    z_axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dtype=np.float64)
    return x_axis, y_axis, z_axis


def align_wrist_to_jaws(world: CubeBowlWorld, *, extra_pitch_deg: float = 0.0) -> dict[str, float]:
    """Make the wrist camera's optical axis perpendicular to the jaw opening axis.

    The image x-axis is set parallel to the jaw axis, so the jaws open left-right
    in the image. Camera position is unchanged. The camera is fixed to its body,
    so aligning once holds for every arm pose. ``extra_pitch_deg`` tilts about the
    image x-axis (negative looks down toward the fingertips) and keeps the camera
    perpendicular to the jaws.

    Returns the deviation from perpendicular before and after (degrees, 0 means
    exactly perpendicular) and the angle between image x and the jaw axis.
    Returns an empty dict if the camera or jaw geometry is missing or ambiguous.
    """
    import mujoco

    wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
    if wid < 0:
        return {}
    qpos0 = world.data.qpos.copy()
    ctrl0 = world.data.ctrl.copy()
    try:
        # Any reachable pose with the gripper open; only the body-fixed geometry matters.
        world.set_arm(np.array([0.0, -30.0, 40.0, 40.0, -4.7, GRIPPER_OPEN_CMD], dtype=np.float32))
        fixed, moving = _jaw_tips(world)
        jaw = np.asarray(fixed - moving, dtype=np.float64)
        if float(np.linalg.norm(jaw)) < 1e-6:
            return {}
        jaw /= np.linalg.norm(jaw)

        rot = np.asarray(world.data.cam_xmat[wid], dtype=np.float64).reshape(3, 3)
        look = -rot[:, 2]
        before = float(np.degrees(np.arccos(np.clip(abs(look @ jaw), 0.0, 1.0))))

        # Remove the component of the view direction along the jaw axis.
        look_p = look - float(look @ jaw) * jaw
        if float(np.linalg.norm(look_p)) < 1e-6:
            return {}  # camera looks straight along the jaw axis; ambiguous
        look_p /= np.linalg.norm(look_p)
        x_ax = jaw if float(jaw @ rot[:, 0]) >= 0.0 else -jaw
        z_ax = -look_p
        y_ax = np.cross(z_ax, x_ax)
        new_rot = np.stack([x_ax, y_ax, z_ax], axis=1)
        if abs(extra_pitch_deg) > 1e-6:
            c, s = np.cos(np.deg2rad(extra_pitch_deg)), np.sin(np.deg2rad(extra_pitch_deg))
            new_rot = new_rot @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

        # World rotation -> rotation relative to the camera's parent body.
        body = int(world.model.cam_bodyid[wid])
        body_rot = np.asarray(world.data.xmat[body], dtype=np.float64).reshape(3, 3)
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, (body_rot.T @ new_rot).reshape(-1))
        world.model.cam_quat[wid] = quat

        mujoco.mj_forward(world.model, world.data)
        rot2 = np.asarray(world.data.cam_xmat[wid], dtype=np.float64).reshape(3, 3)
        after = float(np.degrees(np.arccos(np.clip(abs(rot2[:, 2] @ jaw), 0.0, 1.0))))
        x_err = float(np.degrees(np.arccos(np.clip(abs(rot2[:, 0] @ jaw), 0.0, 1.0))))
        return {
            "off_perpendicular_before_deg": 90.0 - before,
            "off_perpendicular_after_deg": 90.0 - after,
            "image_x_vs_jaw_deg": x_err,
        }
    finally:
        world.data.qpos[:] = qpos0
        world.data.ctrl[:] = ctrl0
        world.data.qvel[:] = 0.0
        mujoco.mj_forward(world.model, world.data)


def set_wrist_camera(
    world: CubeBowlWorld,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    *,
    fovy: float,
    pitch_deg: float,
    forward_m: float,
    up_m: float,
    lateral_m: float = 0.0,
    roll_deg: float = 0.0,
) -> None:
    """Place the wrist camera from the model default using framing offsets."""
    import mujoco

    wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
    if wid < 0:
        return
    quat = np.asarray(base_quat, dtype=np.float64).copy()
    half = 0.5 * float(np.deg2rad(pitch_deg))
    quat = _quat_mul(quat, np.array([np.cos(half), np.sin(half), 0.0, 0.0], dtype=np.float64))
    if abs(roll_deg) > 1e-6:
        half_r = 0.5 * float(np.deg2rad(roll_deg))
        quat = _quat_mul(quat, np.array([np.cos(half_r), 0.0, 0.0, np.sin(half_r)], dtype=np.float64))
    _x_axis, y_axis, z_axis = _axes(quat)
    look = -z_axis
    norm = float(np.linalg.norm(look))
    if norm > 1e-8:
        look = look / norm
    world.model.cam_quat[wid] = quat
    world.model.cam_pos[wid] = np.asarray(base_pos, dtype=np.float64) + look * float(forward_m) + y_axis * float(up_m) + _x_axis * float(lateral_m)
    world.model.cam_fovy[wid] = float(fovy)


_RENDERERS: dict[tuple[int, int, int], Any] = {}


def _render(world: CubeBowlWorld, camera: str, height: int = IMAGE_H, width: int = IMAGE_W) -> np.ndarray | None:
    import mujoco

    key = (id(world.model), height, width)
    renderer = _RENDERERS.get(key)
    if renderer is None:
        renderer = mujoco.Renderer(world.model, height, width)
        _RENDERERS[key] = renderer
    renderer.update_scene(world.data, camera=camera)
    return np.asarray(renderer.render())


_DEPTH_RENDERERS: dict[tuple[int, int, int], Any] = {}


def _render_depth_mm(world: CubeBowlWorld, camera: str, height: int = 120, width: int = 160) -> np.ndarray:
    import mujoco

    key = (id(world.model), height, width)
    renderer = _DEPTH_RENDERERS.get(key)
    if renderer is None:
        renderer = mujoco.Renderer(world.model, height, width)
        renderer.enable_depth_rendering()
        _DEPTH_RENDERERS[key] = renderer
    renderer.update_scene(world.data, camera=camera)
    depth_m = np.asarray(renderer.render(), dtype=np.float32)
    return depth_m * 1000.0


def _close_renderers() -> None:
    while _DEPTH_RENDERERS:
        _, renderer = _DEPTH_RENDERERS.popitem()
        try:
            renderer.close()
        except Exception:
            pass
    while _RENDERERS:
        _, renderer = _RENDERERS.popitem()
        try:
            renderer.close()
        except Exception:
            pass


def _centroids(mask: np.ndarray) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    ys, xs = np.nonzero(mask)
    if xs.size < 20:
        return None, None
    mid = float(np.median(xs))
    left = xs <= mid
    right = ~left
    def center(sel: np.ndarray) -> tuple[float, float] | None:
        if int(np.count_nonzero(sel)) < 12:
            return None
        return float(xs[sel].mean()), float(ys[sel].mean())
    return center(left), center(right)


def _live_fingers(bgr: np.ndarray) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    import cv2

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 80, 80), (25, 255, 255))
    mask[: int(0.35 * mask.shape[0])] = 0
    return _centroids(mask > 0)


def _sim_fingers(rgb: np.ndarray) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    yellow = (rgb[:, :, 0] > 170) & (rgb[:, :, 1] > 140) & (rgb[:, :, 2] < 120)
    return _centroids(yellow)


def _live_cube(bgr: np.ndarray) -> tuple[float, float] | None:
    import cv2

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1] > 70
    val = hsv[:, :, 2] > 60
    hue = hsv[:, :, 0]
    color = sat & val & ((hue < 15) | (hue > 95))
    # Stickers sit on the cube; keep compact clusters away from the orange fingers.
    orange = cv2.inRange(hsv, (5, 80, 80), (25, 255, 255)) > 0
    mask = color & ~orange
    ys, xs = np.nonzero(mask)
    if xs.size < 12:
        return None
    return float(xs.mean()), float(ys.mean())


def _sim_cube(rgb: np.ndarray) -> tuple[float, float] | None:
    light = (rgb[:, :, 0] > 200) & (rgb[:, :, 1] > 200) & (rgb[:, :, 2] > 190)
    # The bowl is also light; the cube is the smaller compact blob.
    ys, xs = np.nonzero(light)
    if xs.size < 20:
        return None
    return float(np.median(xs)), float(np.median(ys))


def _pair_error(
    live: tuple[tuple[float, float] | None, tuple[float, float] | None],
    sim: tuple[tuple[float, float] | None, tuple[float, float] | None],
    live_shape: tuple[int, int],
    sim_shape: tuple[int, int],
) -> float:
    err = 0.0
    seen = 0
    for a, b in zip(live, sim):
        if a is None or b is None:
            err += 0.45
            continue
        ax, ay = a[0] / live_shape[1], a[1] / live_shape[0]
        bx, by = b[0] / sim_shape[1], b[1] / sim_shape[0]
        err += abs(ax - bx) + abs(ay - by)
        seen += 1
    if seen == 0:
        return 2.0
    return err


def _place_scene(world: CubeBowlWorld, cube_xy_mm: tuple[float, float], bowl_xy_mm: tuple[float, float]) -> None:
    coef = fit_tip_transform(world)
    cube = map_tip_mm((cube_xy_mm[0], cube_xy_mm[1], 52.0), coef)
    bowl = map_tip_mm((bowl_xy_mm[0], bowl_xy_mm[1], 52.0), coef)
    world.set_cube(np.array([cube[0], cube[1], CUBE_HALF_M], dtype=np.float64))
    world.set_bowl_xy(np.array([bowl[0], bowl[1]], dtype=np.float64))


def _project(world: CubeBowlWorld, camera: str, point: np.ndarray, width: int, height: int) -> tuple[float, float] | None:
    import mujoco

    cid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, camera))
    if cid < 0:
        return None
    mujoco.mj_forward(world.model, world.data)
    cam_pos = np.asarray(world.data.cam_xpos[cid], dtype=np.float64)
    rot = np.asarray(world.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    rel = rot.T @ (np.asarray(point, dtype=np.float64).reshape(3) - cam_pos)
    depth = -float(rel[2])
    if depth <= 1e-6:
        return None
    fovy = float(world.model.cam_fovy[cid])
    f = 0.5 * height / np.tan(0.5 * np.deg2rad(fovy))
    u = 0.5 * width + f * float(rel[0]) / depth
    v = 0.5 * height - f * float(rel[1]) / depth
    return float(u), float(v)


def _look_quat(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Camera quaternion looking from eye toward target. MuJoCo looks along -Z."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward = forward / max(float(np.linalg.norm(forward)), 1e-12)
    z_axis = -forward
    up = np.asarray(up, dtype=np.float64)
    x_axis = np.cross(up, z_axis)
    if float(np.linalg.norm(x_axis)) < 1e-8:
        x_axis = np.cross(np.array([1.0, 0.0, 0.0]), z_axis)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-12)
    rot = np.stack([x_axis, y_axis, z_axis], axis=1)
    # Rotation matrix to quaternion, wxyz.
    m = rot
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m[2, 1] - m[1, 2]) * s
        y = (m[0, 2] - m[2, 0]) * s
        z = (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _set_overhead(world: CubeBowlWorld, pos: np.ndarray, quat: np.ndarray, fovy: float) -> None:
    import mujoco

    oid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
    world.model.cam_pos[oid] = np.asarray(pos, dtype=np.float64).reshape(3)
    world.model.cam_quat[oid] = np.asarray(quat, dtype=np.float64).reshape(4)
    world.model.cam_fovy[oid] = float(fovy)


def _overhead_error(
    world: CubeBowlWorld,
    targets: list[tuple[np.ndarray, tuple[float, float]]],
) -> float:
    err = 0.0
    for point, pixel in targets:
        proj = _project(world, "overhead", point, IMAGE_W, IMAGE_H)
        if proj is None:
            err += 400.0
            continue
        err += abs(proj[0] - pixel[0]) + abs(proj[1] - pixel[1])
    return err


def fit_views(
    cube_xy_mm: tuple[float, float] = (213.133, 160.816),
    bowl_xy_mm: tuple[float, float] = (324.861, -109.659),
    cube_pixel: tuple[float, float] = (281.104, 103.119),
    bowl_pixel: tuple[float, float] = (395.400, 355.800),
) -> dict[str, Any]:
    """Fit wrist and overhead cameras from the captured live views."""
    import cv2
    import mujoco

    poses = json.loads((TRAIN_DIR / "poses.json").read_text())
    world = CubeBowlWorld(apply_saved_match=False)
    try:
        wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        # CubeBowlWorld already applied the previous wrist framing. Recover the model default
        # by reading the attached camera before that framing... the default is not stored.
        # Re-apply framing from the current camera by starting from the framed pose is wrong.
        # Store the framed camera, then search relative to the XML default instead.
        base_pos = np.array([-0.00296, 0.05436, -0.05310], dtype=np.float64)
        base_quat = np.array([0.958280, -0.285792, -0.001556, 0.004547], dtype=np.float64)
        _place_scene(world, cube_xy_mm, bowl_xy_mm)

        samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for rec in poses:
            wrist = cv2.imread(str(TRAIN_DIR / f"{rec['tag']}_wrist.jpg"))
            if wrist is None:
                continue
            samples.append((np.asarray(rec["q"], dtype=np.float32), wrist, wrist))

        best: dict[str, Any] | None = None
        grid = []
        for fovy in (48.0, 58.0, 65.0, 74.0, 84.0):
            for pitch in (-42.0, -32.0, -22.0, -12.0, -4.0, 6.0):
                for forward in (-0.14, -0.10, -0.08, -0.04, 0.0, 0.03):
                    for up in (-0.02, 0.0, 0.02, 0.035, 0.055):
                        grid.append((fovy, pitch, forward, up, 0.0, 0.0))
        for lateral in (-0.02, 0.02):
            grid.append((65.0, -22.0, -0.08, 0.035, lateral, 0.0))

        def score_wrist(params: tuple[float, float, float, float, float, float]) -> float:
            fovy, pitch, forward, up, lateral, roll = params
            set_wrist_camera(
                world,
                base_pos,
                base_quat,
                fovy=fovy,
                pitch_deg=pitch,
                forward_m=forward,
                up_m=up,
                lateral_m=lateral,
                roll_deg=roll,
            )
            total = 0.0
            for q, wrist, _ in samples:
                world.set_arm(q)
                world.set_cube(
                    np.array(
                        [
                            *map_tip_mm((cube_xy_mm[0], cube_xy_mm[1], 52.0), fit_tip_transform(world))[:2],
                            CUBE_HALF_M,
                        ],
                        dtype=np.float64,
                    )
                )
                rgb = _render(world, "wrist_cam")
                if rgb is None:
                    return 20.0
                total += _pair_error(_live_fingers(wrist), _sim_fingers(rgb), wrist.shape[:2], rgb.shape[:2])
                live_cube = _live_cube(wrist)
                sim_cube = _sim_cube(rgb)
                if live_cube is not None and sim_cube is not None:
                    total += 0.6 * (
                        abs(live_cube[0] / wrist.shape[1] - sim_cube[0] / rgb.shape[1])
                        + abs(live_cube[1] / wrist.shape[0] - sim_cube[1] / rgb.shape[0])
                    )
            return total

        # The tip transform is constant; avoid refitting inside the loop by placing once.
        _place_scene(world, cube_xy_mm, bowl_xy_mm)
        coef = fit_tip_transform(world)
        cube_m = map_tip_mm((cube_xy_mm[0], cube_xy_mm[1], 52.0), coef)

        def score_wrist_fast(params: tuple[float, float, float, float, float, float]) -> float:
            fovy, pitch, forward, up, lateral, roll = params
            set_wrist_camera(
                world,
                base_pos,
                base_quat,
                fovy=fovy,
                pitch_deg=pitch,
                forward_m=forward,
                up_m=up,
                lateral_m=lateral,
                roll_deg=roll,
            )
            total = 0.0
            for q, wrist, _ in samples:
                world.set_arm(q)
                world.set_cube(np.array([cube_m[0], cube_m[1], CUBE_HALF_M], dtype=np.float64))
                rgb = _render(world, "wrist_cam", 120, 160)
                if rgb is None:
                    return 20.0
                total += _pair_error(_live_fingers(wrist), _sim_fingers(rgb), wrist.shape[:2], rgb.shape[:2])
                live_cube = _live_cube(wrist)
                sim_cube = _sim_cube(rgb)
                if live_cube is not None and sim_cube is not None:
                    total += 0.8 * (
                        abs(live_cube[0] / wrist.shape[1] - sim_cube[0] / rgb.shape[1])
                        + abs(live_cube[1] / wrist.shape[0] - sim_cube[1] / rgb.shape[0])
                    )
                elif live_cube is not None:
                    total += 0.25
            return total

        best_params = (65.0, -22.0, -0.08, 0.035, 0.0, 0.0)
        best_score = float("inf")
        for i, params in enumerate(grid):
            score = score_wrist_fast(params)
            if score < best_score:
                best_score = score
                best_params = params
            if i % 100 == 0:
                print(f"wrist search {i}/{len(grid)} best={best_score:.3f} {best_params}", flush=True)
        # Local refinement around the best grid point.
        fovy, pitch, forward, up, lateral, roll = best_params
        for df, dp, dfor, du in (
            (0.0, 0.0, 0.0, 0.0),
            (4.0, 0.0, 0.0, 0.0),
            (-4.0, 0.0, 0.0, 0.0),
            (0.0, 4.0, 0.0, 0.0),
            (0.0, -4.0, 0.0, 0.0),
            (0.0, 0.0, 0.015, 0.0),
            (0.0, 0.0, -0.015, 0.0),
            (0.0, 0.0, 0.0, 0.012),
            (0.0, 0.0, 0.0, -0.012),
            (0.0, 0.0, 0.0, 0.0),
        ):
            params = (fovy + df, pitch + dp, forward + dfor, up + du, lateral, roll)
            score = score_wrist_fast(params)
            if score < best_score:
                best_score = score
                best_params = params
        for dlat in (-0.015, 0.015):
            params = (*best_params[:4], best_params[4] + dlat, best_params[5])
            score = score_wrist_fast(params)
            if score < best_score:
                best_score = score
                best_params = params
        for droll in (-8.0, 8.0, -16.0, 16.0):
            params = (*best_params[:5], droll)
            score = score_wrist_fast(params)
            if score < best_score:
                best_score = score
                best_params = params

        set_wrist_camera(
            world,
            base_pos,
            base_quat,
            fovy=best_params[0],
            pitch_deg=best_params[1],
            forward_m=best_params[2],
            up_m=best_params[3],
            lateral_m=best_params[4],
            roll_deg=best_params[5],
        )
        wrist_pos = np.asarray(world.model.cam_pos[wid], dtype=np.float64).copy()
        wrist_quat = np.asarray(world.model.cam_quat[wid], dtype=np.float64).copy()
        wrist_fovy = float(world.model.cam_fovy[wid])

        # Overhead: match cube, bowl, and the fingertip across the captured poses.
        rest = next(rec for rec in poses if rec["tag"] == "rest")
        world.set_arm(np.asarray(rest["q"], dtype=np.float32))
        world.set_cube(np.array([cube_m[0], cube_m[1], CUBE_HALF_M], dtype=np.float64))
        targets: list[tuple[np.ndarray, tuple[float, float]]] = [
            (world.cube_pos().copy(), cube_pixel),
            (np.array([*world.bowl_pos()[:2], 0.02], dtype=np.float64), bowl_pixel),
        ]
        live_over = cv2.imread(str(TRAIN_DIR / "rest_overhead.jpg"))
        tip_pixel = _overhead_tip(live_over) if live_over is not None else None
        if tip_pixel is not None:
            targets.append((world.fingertip().copy(), tip_pixel))

        cube_w = world.cube_pos().copy()
        bowl_w = np.array([*world.bowl_pos()[:2], 0.02], dtype=np.float64)
        best_over: tuple[float, np.ndarray, np.ndarray, float] | None = None
        for height in (0.42, 0.52, 0.62, 0.75, 0.90):
            for fovy in (42.0, 50.0, 58.0, 66.0, 74.0):
                for yaw in np.deg2rad(np.arange(0.0, 360.0, 30.0)):
                    for dx in (-0.06, 0.0, 0.06):
                        for dy in (-0.06, 0.0, 0.06):
                            eye = np.array(
                                [
                                    0.5 * (cube_w[0] + bowl_w[0]) + dx,
                                    0.5 * (cube_w[1] + bowl_w[1]) + dy,
                                    height,
                                ],
                                dtype=np.float64,
                            )
                            target = np.array(
                                [0.5 * (cube_w[0] + bowl_w[0]), 0.5 * (cube_w[1] + bowl_w[1]), 0.0],
                                dtype=np.float64,
                            )
                            up = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
                            quat = _look_quat(eye, target, up)
                            _set_overhead(world, eye, quat, fovy)
                            err = _overhead_error(world, targets)
                            if best_over is None or err < best_over[0]:
                                best_over = (err, eye.copy(), quat.copy(), float(fovy))
        assert best_over is not None
        # Refine height and field of view around the best overhead camera.
        err0, eye0, quat0, fovy0 = best_over
        for dh in (-0.04, 0.04, -0.08, 0.08):
            for df in (-3.0, 3.0):
                eye = eye0.copy()
                eye[2] = max(0.28, float(eye0[2] + dh))
                target = np.array(
                    [0.5 * (cube_w[0] + bowl_w[0]), 0.5 * (cube_w[1] + bowl_w[1]), 0.0],
                    dtype=np.float64,
                )
                # Keep the same up direction by rebuilding from the current orientation.
                _set_overhead(world, eye0, quat0, fovy0)
                mujoco.mj_forward(world.model, world.data)
                oid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead"))
                rot = np.asarray(world.data.cam_xmat[oid], dtype=np.float64).reshape(3, 3)
                up = rot[:, 1]
                quat = _look_quat(eye, target, up)
                _set_overhead(world, eye, quat, fovy0 + df)
                err = _overhead_error(world, targets)
                if err < best_over[0]:
                    best_over = (err, eye.copy(), quat.copy(), float(fovy0 + df))

        MATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            MATCH_PATH,
            wrist_pos=wrist_pos,
            wrist_quat=wrist_quat,
            wrist_fovy=np.array([wrist_fovy]),
            wrist_params=np.array(best_params, dtype=np.float64),
            wrist_score=np.array([best_score]),
            overhead_pos=best_over[1],
            overhead_quat=best_over[2],
            overhead_fovy=np.array([best_over[3]]),
            overhead_error=np.array([best_over[0]]),
        )
        apply_match(
            world,
            {
                "wrist_pos": wrist_pos,
                "wrist_quat": wrist_quat,
                "wrist_fovy": np.array([wrist_fovy]),
                "overhead_pos": best_over[1],
                "overhead_quat": best_over[2],
                "overhead_fovy": np.array([best_over[3]]),
            },
        )
        _save_comparisons(world, poses, cube_m)
        return {
            "wrist_params": [float(v) for v in best_params],
            "wrist_score": float(best_score),
            "overhead_error": float(best_over[0]),
            "overhead_fovy": float(best_over[3]),
            "tip_pixel": None if tip_pixel is None else [float(tip_pixel[0]), float(tip_pixel[1])],
            "samples": len(samples),
        }
    finally:
        _close_renderers()
        world.close()


def _overhead_tip(bgr: np.ndarray) -> tuple[float, float] | None:
    """Estimate the gripper tip in the overhead image from the dark jaw region."""
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = gray < 55
    # The arm occupies the left side; the gripper is the rightmost dark mass there.
    dark[:, 280:] = False
    ys, xs = np.nonzero(dark)
    if xs.size < 30:
        return None
    cutoff = np.percentile(xs, 92)
    sel = xs >= cutoff
    if int(np.count_nonzero(sel)) < 8:
        return None
    return float(xs[sel].mean()), float(ys[sel].mean())


def _save_comparisons(world: CubeBowlWorld, poses: list[dict[str, Any]], cube_m: np.ndarray) -> None:
    import cv2

    out = TRAIN_DIR
    for rec in poses:
        tag = str(rec["tag"])
        world.set_arm(np.asarray(rec["q"], dtype=np.float32))
        world.set_cube(np.array([cube_m[0], cube_m[1], CUBE_HALF_M], dtype=np.float64))
        wrist = _render(world, "wrist_cam")
        over = _render(world, "overhead")
        if wrist is not None:
            cv2.imwrite(str(out / f"{tag}_sim_wrist.jpg"), cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR))
        if over is not None:
            cv2.imwrite(str(out / f"{tag}_sim_overhead.jpg"), cv2.cvtColor(over, cv2.COLOR_RGB2BGR))
        live_w = cv2.imread(str(out / f"{tag}_wrist.jpg"))
        live_o = cv2.imread(str(out / f"{tag}_overhead.jpg"))
        if live_w is not None and wrist is not None:
            sim_bgr = cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR)
            sim_bgr = cv2.resize(sim_bgr, (live_w.shape[1], live_w.shape[0]))
            cv2.imwrite(str(out / f"{tag}_pair_wrist.jpg"), np.concatenate([live_w, sim_bgr], axis=1))
        if live_o is not None and over is not None:
            sim_bgr = cv2.cvtColor(over, cv2.COLOR_RGB2BGR)
            sim_bgr = cv2.resize(sim_bgr, (live_o.shape[1], live_o.shape[0]))
            cv2.imwrite(str(out / f"{tag}_pair_overhead.jpg"), np.concatenate([live_o, sim_bgr], axis=1))


def _depth_error(live: np.ndarray, sim: np.ndarray) -> float:
    import cv2

    live_s = cv2.resize(np.asarray(live, dtype=np.float32), (80, 60), interpolation=cv2.INTER_AREA)
    sim_s = cv2.resize(np.asarray(sim, dtype=np.float32), (80, 60), interpolation=cv2.INTER_AREA)
    # The lower half holds the fingers and the nearby table, which the wrist depth sees reliably.
    live_s = live_s[24:]
    sim_s = sim_s[24:]
    valid = (live_s > 40.0) & (live_s < 1600.0) & (sim_s > 8.0) & (sim_s < 2500.0)
    if float(np.mean(valid)) < 0.25:
        return 4.0
    abs_err = float(np.median(np.abs(live_s[valid] - sim_s[valid]))) / 220.0
    live_cut = float(np.percentile(live_s[live_s > 40.0], 20))
    sim_cut = float(np.percentile(sim_s[sim_s > 8.0], 20))
    live_near = live_s <= live_cut
    sim_near = sim_s <= sim_cut
    union = float(np.logical_or(live_near, sim_near).sum())
    iou = float(np.logical_and(live_near, sim_near).sum()) / max(union, 1.0)
    live_med = float(np.median(live_s[valid]))
    sim_med = float(np.median(sim_s[valid]))
    return abs_err + (1.0 - iou) + abs(live_med - sim_med) / 280.0


def fit_views_with_depth(
    cube_xy_mm: tuple[float, float] = (205.344, 146.859),
    bowl_xy_mm: tuple[float, float] = (327.267, -112.240),
    cube_pixel: tuple[float, float] = (273.653, 116.114),
    bowl_pixel: tuple[float, float] = (397.800, 358.200),
) -> dict[str, Any]:
    """Fit the wrist camera with live depth, and the overhead camera with live RGB."""
    import cv2
    import mujoco

    poses = json.loads((TRAIN_DIR / "poses.json").read_text())
    world = CubeBowlWorld(apply_saved_match=False)
    try:
        _place_scene(world, cube_xy_mm, bowl_xy_mm)
        coef = fit_tip_transform(world)
        cube_m = map_tip_mm((cube_xy_mm[0], cube_xy_mm[1], 52.0), coef)
        base_pos = np.array([-0.00296, 0.05436, -0.05310], dtype=np.float64)
        base_quat = np.array([0.958280, -0.285792, -0.001556, 0.004547], dtype=np.float64)
        samples = []
        for rec in poses:
            tag = str(rec["tag"])
            wrist = cv2.imread(str(TRAIN_DIR / f"{tag}_wrist.jpg"))
            depth_path = TRAIN_DIR / f"{tag}_wrist_depth.npy"
            if wrist is None or not depth_path.is_file():
                continue
            samples.append(
                (
                    np.asarray(rec["q"], dtype=np.float32),
                    wrist,
                    np.load(depth_path),
                    _live_fingers(wrist),
                    tag,
                )
            )
        if not samples:
            raise RuntimeError("no live wrist depth captures found")

        def score(params: tuple[float, float, float, float, float, float]) -> float:
            fovy, pitch, forward, up, lateral, roll = params
            set_wrist_camera(
                world,
                base_pos,
                base_quat,
                fovy=fovy,
                pitch_deg=pitch,
                forward_m=forward,
                up_m=up,
                lateral_m=lateral,
                roll_deg=roll,
            )
            total = 0.0
            for q, wrist, depth, fingers, _tag in samples:
                world.set_arm(q)
                world.set_cube(np.array([cube_m[0], cube_m[1], CUBE_HALF_M], dtype=np.float64))
                rgb = _render(world, "wrist_cam", 120, 160)
                sim_depth = _render_depth_mm(world, "wrist_cam", 120, 160)
                if rgb is None:
                    return 40.0
                total += 1.4 * _depth_error(depth, sim_depth)
                total += _pair_error(fingers, _sim_fingers(rgb), wrist.shape[:2], rgb.shape[:2])
                yellow = (rgb[:, :, 0] > 170) & (rgb[:, :, 1] > 140) & (rgb[:, :, 2] < 120)
                frac = float(yellow.mean())
                if frac > 0.36 or frac < 0.01:
                    total += 1.2
            return total

        best_params = (65.0, -22.0, -0.08, 0.035, 0.0, 0.0)
        best_score = float("inf")
        grid = []
        for fovy in (52.0, 62.0, 72.0, 82.0):
            for pitch in (-62.0, -50.0, -38.0, -26.0, -14.0, -2.0, 8.0):
                for forward in (-0.10, -0.06, -0.02, 0.02, 0.05, 0.08):
                    for up in (-0.03, 0.0, 0.025, 0.05):
                        grid.append((fovy, pitch, forward, up, 0.0, 0.0))
        for i, params in enumerate(grid):
            value = score(params)
            if value < best_score:
                best_score = value
                best_params = params
            if i % 80 == 0:
                print(f"depth wrist search {i}/{len(grid)} best={best_score:.3f} {best_params}", flush=True)

        fovy, pitch, forward, up, lateral, roll = best_params
        for cand in (
            (fovy + 5.0, pitch, forward, up, lateral, roll),
            (fovy - 5.0, pitch, forward, up, lateral, roll),
            (fovy, pitch + 5.0, forward, up, lateral, roll),
            (fovy, pitch - 5.0, forward, up, lateral, roll),
            (fovy, pitch, forward + 0.02, up, lateral, roll),
            (fovy, pitch, forward - 0.02, up, lateral, roll),
            (fovy, pitch, forward, up + 0.012, lateral, roll),
            (fovy, pitch, forward, up - 0.012, lateral, roll),
            (fovy, pitch, forward, up, 0.018, roll),
            (fovy, pitch, forward, up, -0.018, roll),
            (fovy, pitch, forward, up, lateral, 8.0),
            (fovy, pitch, forward, up, lateral, -8.0),
        ):
            value = score(cand)
            if value < best_score:
                best_score = value
                best_params = cand

        set_wrist_camera(
            world,
            base_pos,
            base_quat,
            fovy=best_params[0],
            pitch_deg=best_params[1],
            forward_m=best_params[2],
            up_m=best_params[3],
            lateral_m=best_params[4],
            roll_deg=best_params[5],
        )
        wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        wrist_pos = np.asarray(world.model.cam_pos[wid], dtype=np.float64).copy()
        wrist_quat = np.asarray(world.model.cam_quat[wid], dtype=np.float64).copy()
        wrist_fovy = float(world.model.cam_fovy[wid])

        rest = next(rec for rec in poses if rec["tag"] == "rest")
        world.set_arm(np.asarray(rest["q"], dtype=np.float32))
        world.set_cube(np.array([cube_m[0], cube_m[1], CUBE_HALF_M], dtype=np.float64))
        targets: list[tuple[np.ndarray, tuple[float, float]]] = [
            (world.cube_pos().copy(), cube_pixel),
            (np.array([*world.bowl_pos()[:2], 0.02], dtype=np.float64), bowl_pixel),
        ]
        live_over = cv2.imread(str(TRAIN_DIR / "rest_overhead.jpg"))
        tip_pixel = _overhead_tip(live_over) if live_over is not None else None
        if tip_pixel is not None:
            targets.append((world.fingertip().copy(), tip_pixel))
        cube_w = world.cube_pos().copy()
        bowl_w = np.array([*world.bowl_pos()[:2], 0.02], dtype=np.float64)
        best_over: tuple[float, np.ndarray, np.ndarray, float] | None = None
        for height in (0.42, 0.52, 0.62, 0.75, 0.90):
            for fovy_o in (42.0, 50.0, 58.0, 66.0, 74.0):
                for yaw in np.deg2rad(np.arange(0.0, 360.0, 30.0)):
                    for dx in (-0.06, 0.0, 0.06):
                        for dy in (-0.06, 0.0, 0.06):
                            eye = np.array(
                                [
                                    0.5 * (cube_w[0] + bowl_w[0]) + dx,
                                    0.5 * (cube_w[1] + bowl_w[1]) + dy,
                                    height,
                                ],
                                dtype=np.float64,
                            )
                            target = np.array(
                                [0.5 * (cube_w[0] + bowl_w[0]), 0.5 * (cube_w[1] + bowl_w[1]), 0.0],
                                dtype=np.float64,
                            )
                            up_vec = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
                            quat = _look_quat(eye, target, up_vec)
                            _set_overhead(world, eye, quat, fovy_o)
                            err = _overhead_error(world, targets)
                            if best_over is None or err < best_over[0]:
                                best_over = (err, eye.copy(), quat.copy(), float(fovy_o))
        assert best_over is not None

        MATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            MATCH_PATH,
            wrist_pos=wrist_pos,
            wrist_quat=wrist_quat,
            wrist_fovy=np.array([wrist_fovy]),
            wrist_params=np.array(best_params, dtype=np.float64),
            wrist_score=np.array([best_score]),
            overhead_pos=best_over[1],
            overhead_quat=best_over[2],
            overhead_fovy=np.array([best_over[3]]),
            overhead_error=np.array([best_over[0]]),
            used_depth=np.array([1]),
        )
        apply_match(
            world,
            {
                "wrist_pos": wrist_pos,
                "wrist_quat": wrist_quat,
                "wrist_fovy": np.array([wrist_fovy]),
                "overhead_pos": best_over[1],
                "overhead_quat": best_over[2],
                "overhead_fovy": np.array([best_over[3]]),
            },
        )
        _save_comparisons(world, poses, cube_m)
        _save_depth_comparisons(world, samples, cube_m)
        return {
            "wrist_params": [float(v) for v in best_params],
            "wrist_score": float(best_score),
            "overhead_error": float(best_over[0]),
            "overhead_fovy": float(best_over[3]),
            "samples": len(samples),
            "used_depth": True,
            "tip_pixel": None if tip_pixel is None else [float(tip_pixel[0]), float(tip_pixel[1])],
        }
    finally:
        _close_renderers()
        world.close()


def _save_depth_comparisons(
    world: CubeBowlWorld,
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any, str]],
    cube_m: np.ndarray,
) -> None:
    import cv2

    from so101.zmq_rgbd import depth_colormap_bgr

    for q, _wrist, depth, _fingers, tag in samples:
        world.set_arm(q)
        world.set_cube(np.array([cube_m[0], cube_m[1], CUBE_HALF_M], dtype=np.float64))
        sim = _render_depth_mm(world, "wrist_cam", IMAGE_H, IMAGE_W)
        sim_u16 = np.clip(sim, 0, 65535).astype(np.uint16)
        np.save(TRAIN_DIR / f"{tag}_sim_wrist_depth.npy", sim_u16)
        live_vis = depth_colormap_bgr(np.asarray(depth, dtype=np.uint16))
        sim_vis = depth_colormap_bgr(sim_u16)
        sim_vis = cv2.resize(sim_vis, (live_vis.shape[1], live_vis.shape[0]))
        cv2.imwrite(str(TRAIN_DIR / f"{tag}_pair_wrist_depth.jpg"), np.concatenate([live_vis, sim_vis], axis=1))


def _read_video_frame(path: Path, index: int) -> np.ndarray | None:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _grasp_index(grip: np.ndarray) -> int | None:
    seen_open = False
    for k, value in enumerate(grip):
        if float(value) < 25.0:
            seen_open = True
        if seen_open and float(value) >= 65.0:
            return int(k)
    return None


def _place_index(grip: np.ndarray) -> int | None:
    held_at = None
    for k in range(1, len(grip)):
        if float(grip[k]) >= 60.0 and held_at is None:
            held_at = k
        if held_at is not None and k > held_at + 20 and float(grip[k]) < 45.0 and float(grip[k - 1]) >= 45.0:
            return int(max(0, k - 3))
    return None


def _depth_mm(depth: np.ndarray) -> np.ndarray:
    z = np.asarray(depth)
    if z.ndim == 3:
        z = z[0]
    valid = z[z > 0]
    if valid.size and float(np.median(valid)) < 90.0 and float(np.max(valid)) < 900.0:
        return np.clip(z.astype(np.float32) * 10.0, 0, 65535).astype(np.uint16)
    return np.asarray(z, dtype=np.uint16)


def _wrist_structure_error(live: np.ndarray, sim: np.ndarray) -> float:
    import cv2

    live_s = cv2.resize(np.asarray(live, dtype=np.float32), (80, 60), interpolation=cv2.INTER_AREA)
    sim_s = cv2.resize(np.asarray(sim, dtype=np.float32), (80, 60), interpolation=cv2.INTER_AREA)
    live_valid = live_s[live_s > 40.0]
    sim_valid = sim_s[sim_s > 8.0]
    if live_valid.size < 20 or sim_valid.size < 20:
        return 6.0
    live_near = (live_s > 40.0) & (live_s < float(np.percentile(live_valid, 22)))
    sim_near = (sim_s > 8.0) & (sim_s < float(np.percentile(sim_valid, 22)))

    def blobs(mask: np.ndarray) -> tuple[float, float, float, float]:
        return (
            float(mask[36:, :40].mean()),
            float(mask[36:, 40:].mean()),
            float(mask[:28].mean()),
            float(mask.mean()),
        )

    ll, lr, lt, lm = blobs(live_near)
    sl, sr, st, sm = blobs(sim_near)
    err = abs(ll - sl) + abs(lr - sr) + abs(lt - st) + 0.5 * abs(lm - sm)
    if sl < 0.03 or sr < 0.03:
        err += 1.4
    if st > 0.40:
        err += 0.8
    live_f = float(np.median(live_s[live_near])) if np.any(live_near) else 0.0
    sim_f = float(np.median(sim_s[sim_near])) if np.any(sim_near) else 0.0
    err += abs(live_f - sim_f) / 180.0
    live_med = float(np.median(live_valid))
    sim_med = float(np.median(sim_valid))
    err += abs(live_med - sim_med) / 320.0
    return float(err)


def _overhead_gripper_tip(bgr: np.ndarray) -> tuple[float, float] | None:
    import cv2

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (5, 70, 70), (28, 255, 255)) > 0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = gray < 62
    dark[:, 340:] = False
    ys, xs = np.nonzero(dark)
    if xs.size < 25:
        return None
    # Prefer dark pixels next to the orange arm, which mark the gripper.
    near = []
    for x, y in zip(xs[::3], ys[::3]):
        x0, x1 = max(0, x - 18), min(bgr.shape[1], x + 18)
        y0, y1 = max(0, y - 18), min(bgr.shape[0], y + 18)
        if np.any(orange[y0:y1, x0:x1]):
            near.append((x, y))
    if len(near) < 8:
        cutoff = np.percentile(xs, 90)
        sel = xs >= cutoff
        if int(np.count_nonzero(sel)) < 6:
            return None
        return float(xs[sel].mean()), float(ys[sel].mean())
    pts = np.asarray(near, dtype=np.float64)
    cutoff = np.percentile(pts[:, 0], 88)
    sel = pts[:, 0] >= cutoff
    if int(np.count_nonzero(sel)) < 4:
        return None
    return float(pts[sel, 0].mean()), float(pts[sel, 1].mean())


def _episode_dirs(name: str) -> list[Path]:
    root = project_root() / "data" / "datasets" / name / "episodes"
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())


def build_combined_corpus() -> dict[str, Any]:
    """Collect IK, depth, and frames from demonstrations, eval runs, and live captures."""
    from so101.ik_pick import detect_bowl, detect_cube, load_calibration, pixel_to_xy

    cal = load_calibration()
    overhead_points: list[dict[str, Any]] = []
    wrist_samples: list[dict[str, Any]] = []
    counts = {
        "cube_episodes": 0,
        "cube_frames": 0,
        "eval_episodes": 0,
        "bag_episodes": 0,
        "live_frames": 0,
        "ik_rows": 0,
        "depth_frames": 0,
        "overhead_marks": 0,
    }

    def add_cube_episode(folder: Path, source: str) -> None:
        state = np.load(folder / "state.npy")
        counts["cube_frames"] += int(state.shape[0])
        if (folder / "ee_xyz.npy").is_file():
            counts["ik_rows"] += int(np.load(folder / "ee_xyz.npy").shape[0])
        elif (folder / "ik_qpos.npy").is_file():
            counts["ik_rows"] += int(np.load(folder / "ik_qpos.npy").shape[0])
        start = _read_video_frame(folder / "overhead.mp4", 0)
        cube = detect_cube(start) if start is not None else None
        bowl = detect_bowl(start) if start is not None else None
        cube_xy = pixel_to_xy(cube, cal["cube_coef"]) if cube is not None else None
        bowl_xy = pixel_to_xy(bowl, cal["bowl_coef"]) if bowl is not None else None
        if cube is not None and bowl is not None and cube_xy is not None and bowl_xy is not None:
            overhead_points.append(
                {
                    "cube_pixel": cube,
                    "bowl_pixel": bowl,
                    "cube_xy": cube_xy,
                    "bowl_xy": bowl_xy,
                    "q": np.asarray(state[0], dtype=np.float32),
                    "tip_pixel": _overhead_gripper_tip(start) if start is not None else None,
                    "source": source,
                }
            )
            counts["overhead_marks"] += 1
        grip = state[:, 5]
        indices = [0]
        grasp = _grasp_index(grip)
        place = _place_index(grip)
        if grasp is not None:
            indices.append(grasp)
            hover = max(0, grasp - 12)
            indices.append(hover)
        if place is not None:
            indices.append(place)
        depth = np.load(folder / "wrist_depth.npy") if (folder / "wrist_depth.npy").is_file() else None
        for idx in indices:
            if idx < 0 or idx >= len(state):
                continue
            wrist = _read_video_frame(folder / "wrist.mp4", idx)
            if wrist is None:
                continue
            z = None if depth is None else _depth_mm(depth[min(idx, len(depth) - 1)])
            if z is not None:
                counts["depth_frames"] += 1
            wrist_samples.append(
                {
                    "q": np.asarray(state[idx], dtype=np.float32),
                    "wrist": wrist,
                    "depth": z,
                    "cube_xy": cube_xy,
                    "bowl_xy": bowl_xy,
                    "source": source,
                    "ik_err": None,
                }
            )
            if (folder / "ik_err_mm.npy").is_file():
                err = np.load(folder / "ik_err_mm.npy")
                wrist_samples[-1]["ik_err"] = float(err[min(idx, len(err) - 1)])
            if (folder / "ee_xyz.npy").is_file() and start is not None and idx in {grasp, place}:
                over = _read_video_frame(folder / "overhead.mp4", idx)
                tip = _overhead_gripper_tip(over) if over is not None else None
                if tip is not None and overhead_points:
                    overhead_points[-1].setdefault("tips", []).append(
                        {"q": np.asarray(state[idx], dtype=np.float32), "pixel": tip, "ee": np.load(folder / "ee_xyz.npy")[idx]}
                    )

    for folder in _episode_dirs("so101_rubiks_cube_bowl"):
        counts["cube_episodes"] += 1
        add_cube_episode(folder, "cube_demo")
    for folder in _episode_dirs("so101_rubiks_cube_bowl_eval"):
        counts["eval_episodes"] += 1
        add_cube_episode(folder, "cube_eval")

    for folder in _episode_dirs("so101_bag_clip_bowl"):
        counts["bag_episodes"] += 1
        state = np.load(folder / "state.npy")
        wrist = _read_video_frame(folder / "wrist.mp4", 0)
        if wrist is None:
            continue
        z = None
        if (folder / "wrist_depth.npy").is_file():
            z = _depth_mm(np.load(folder / "wrist_depth.npy")[0])
            counts["depth_frames"] += 1
        wrist_samples.append(
            {
                "q": np.asarray(state[0], dtype=np.float32),
                "wrist": wrist,
                "depth": z,
                "cube_xy": None,
                "bowl_xy": None,
                "source": "bag_clip",
                "ik_err": None,
            }
        )
        over = _read_video_frame(folder / "overhead.mp4", 0)
        if over is not None:
            tip = _overhead_gripper_tip(over)
            overhead_points.append(
                {
                    "cube_pixel": None,
                    "bowl_pixel": None,
                    "cube_xy": None,
                    "bowl_xy": None,
                    "q": np.asarray(state[0], dtype=np.float32),
                    "tip_pixel": tip,
                    "source": "bag_clip",
                }
            )

    poses_path = TRAIN_DIR / "poses.json"
    if poses_path.is_file():
        import cv2

        for rec in json.loads(poses_path.read_text()):
            tag = str(rec["tag"])
            wrist = cv2.imread(str(TRAIN_DIR / f"{tag}_wrist.jpg"))
            if wrist is None:
                continue
            depth_path = TRAIN_DIR / f"{tag}_wrist_depth.npy"
            z = np.load(depth_path) if depth_path.is_file() else None
            if z is not None:
                counts["depth_frames"] += 1
            wrist_samples.append(
                {
                    "q": np.asarray(rec["q"], dtype=np.float32),
                    "wrist": wrist,
                    "depth": z,
                    "cube_xy": (205.344, 146.859),
                    "bowl_xy": (327.267, -112.240),
                    "source": "live",
                    "ik_err": None,
                    "tag": tag,
                }
            )
            counts["live_frames"] += 1
            over = cv2.imread(str(TRAIN_DIR / f"{tag}_overhead.jpg"))
            if over is not None and tag.startswith("rest"):
                from so101.ik_pick import detect_bowl, detect_cube, load_calibration, pixel_to_xy

                cube = detect_cube(over)
                bowl = detect_bowl(over)
                if cube is not None and bowl is not None:
                    overhead_points.append(
                        {
                            "cube_pixel": cube,
                            "bowl_pixel": bowl,
                            "cube_xy": pixel_to_xy(cube, cal["cube_coef"]),
                            "bowl_xy": pixel_to_xy(bowl, cal["bowl_coef"]),
                            "q": np.asarray(rec["q"], dtype=np.float32),
                            "tip_pixel": _overhead_gripper_tip(over),
                            "source": "live",
                        }
                    )
                    counts["overhead_marks"] += 1

    summary = {
        **counts,
        "wrist_samples": len(wrist_samples),
        "overhead_points": len(overhead_points),
        "sources": sorted({str(s["source"]) for s in wrist_samples}),
    }
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    (TRAIN_DIR / "combined_corpus.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {"summary": summary, "overhead_points": overhead_points, "wrist_samples": wrist_samples, "cal": cal}


def fit_combined_views() -> dict[str, Any]:
    """Fit wrist and overhead cameras from IK, depth, and frames together."""
    import cv2
    import mujoco

    corpus = build_combined_corpus()
    summary = corpus["summary"]
    print(json.dumps(summary), flush=True)
    world = CubeBowlWorld(apply_saved_match=False)
    try:
        coef = fit_tip_transform(world)
        base_pos = np.array([-0.00296, 0.05436, -0.05310], dtype=np.float64)
        base_quat = np.array([0.958280, -0.285792, -0.001556, 0.004547], dtype=np.float64)

        usable = [s for s in corpus["wrist_samples"] if s["depth"] is not None]
        # Keep every source represented, then fill with the remaining samples.
        chosen: list[dict[str, Any]] = []
        for source, limit in (("live", 5), ("cube_demo", 36), ("cube_eval", 8), ("bag_clip", 12)):
            group = [s for s in usable if s["source"] == source]
            if not group:
                continue
            step = max(1, len(group) // limit)
            chosen.extend(group[::step][:limit])
        if len(chosen) < 8:
            chosen = usable[:24]
        print(f"wrist fit samples {len(chosen)} of {len(usable)}", flush=True)

        def place_sample(sample: dict[str, Any]) -> None:
            if sample["cube_xy"] is not None:
                cube = map_tip_mm((sample["cube_xy"][0], sample["cube_xy"][1], 52.0), coef)
                world.set_cube(np.array([cube[0], cube[1], CUBE_HALF_M], dtype=np.float64))
            if sample["bowl_xy"] is not None:
                bowl = map_tip_mm((sample["bowl_xy"][0], sample["bowl_xy"][1], 52.0), coef)
                world.set_bowl_xy(np.array([bowl[0], bowl[1]], dtype=np.float64))

        def score(params: tuple[float, float, float, float, float, float]) -> float:
            set_wrist_camera(
                world,
                base_pos,
                base_quat,
                fovy=params[0],
                pitch_deg=params[1],
                forward_m=params[2],
                up_m=params[3],
                lateral_m=params[4],
                roll_deg=params[5],
            )
            total = 0.0
            weight_sum = 0.0
            for sample in chosen:
                place_sample(sample)
                world.set_arm(sample["q"])
                rgb = _render(world, "wrist_cam", 120, 160)
                sim_depth = _render_depth_mm(world, "wrist_cam", 120, 160)
                if rgb is None:
                    return 40.0
                weight = 1.0
                if sample["source"] == "live":
                    weight = 1.6
                if sample.get("ik_err") is not None:
                    weight *= 1.0 / (1.0 + float(sample["ik_err"]) / 8.0)
                err = 1.5 * _wrist_structure_error(sample["depth"], sim_depth)
                err += _pair_error(
                    _live_fingers(sample["wrist"]),
                    _sim_fingers(rgb),
                    sample["wrist"].shape[:2],
                    rgb.shape[:2],
                )
                total += weight * err
                weight_sum += weight
            return total / max(weight_sum, 1e-6)

        wid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        if getattr(world, "pinc_mujoco", False):
            # PincOpen remounts wrist_cam directly on pinc_base; do not overwrite it
            # with the stock camera_mount base_pos / base_quat.
            best_params = (float(world.model.cam_fovy[wid]), 0.0, 0.0, 0.0, 0.0, 0.0)
            best_score = 0.0
        else:
            best_params = (65.0, -22.0, -0.08, 0.035, 0.0, 0.0)
            best_score = float("inf")
            grid = []
            for fovy in (50.0, 60.0, 70.0, 80.0):
                for pitch in (-70.0, -55.0, -40.0, -26.0, -12.0, 0.0, 10.0):
                    for forward in (-0.10, -0.06, -0.02, 0.03, 0.07):
                        for up in (-0.03, 0.0, 0.03, 0.055):
                            grid.append((fovy, pitch, forward, up, 0.0, 0.0))
            for i, params in enumerate(grid):
                value = score(params)
                if value < best_score:
                    best_score = value
                    best_params = params
                if i % 40 == 0:
                    print(f"combined wrist search {i}/{len(grid)} best={best_score:.3f} {best_params}", flush=True)
            fovy, pitch, forward, up, lateral, roll = best_params
            for cand in (
                (fovy + 4.0, pitch, forward, up, lateral, roll),
                (fovy - 4.0, pitch, forward, up, lateral, roll),
                (fovy, pitch + 4.0, forward, up, lateral, roll),
                (fovy, pitch - 4.0, forward, up, lateral, roll),
                (fovy, pitch, forward + 0.02, up, lateral, roll),
                (fovy, pitch, forward - 0.02, up, lateral, roll),
                (fovy, pitch, forward, up + 0.012, lateral, roll),
                (fovy, pitch, forward, up - 0.012, lateral, roll),
                (fovy, pitch, forward, up, 0.016, roll),
                (fovy, pitch, forward, up, -0.016, roll),
                (fovy, pitch, forward, up, lateral, 8.0),
                (fovy, pitch, forward, up, lateral, -8.0),
                (fovy, pitch + 8.0, forward, up, lateral, roll),
                (fovy, pitch - 8.0, forward, up, lateral, roll),
            ):
                value = score(cand)
                if value < best_score:
                    best_score = value
                    best_params = cand

            set_wrist_camera(
                world,
                base_pos,
                base_quat,
                fovy=best_params[0],
                pitch_deg=best_params[1],
                forward_m=best_params[2],
                up_m=best_params[3],
                lateral_m=best_params[4],
                roll_deg=best_params[5],
            )
        wrist_pos = np.asarray(world.model.cam_pos[wid], dtype=np.float64).copy()
        wrist_quat = np.asarray(world.model.cam_quat[wid], dtype=np.float64).copy()
        wrist_fovy = float(world.model.cam_fovy[wid])

        marks = [p for p in corpus["overhead_points"] if p.get("cube_pixel") is not None and p.get("cube_xy") is not None]
        if not marks:
            raise RuntimeError("no overhead cube and bowl marks available")

        def overhead_cost() -> float:
            err = 0.0
            n = 0
            for mark in marks:
                cube = map_tip_mm((mark["cube_xy"][0], mark["cube_xy"][1], 52.0), coef)
                bowl = map_tip_mm((mark["bowl_xy"][0], mark["bowl_xy"][1], 52.0), coef)
                world.set_cube(np.array([cube[0], cube[1], CUBE_HALF_M], dtype=np.float64))
                world.set_bowl_xy(np.array([bowl[0], bowl[1]], dtype=np.float64))
                world.set_arm(mark["q"])
                targets = [
                    (world.cube_pos().copy(), mark["cube_pixel"]),
                    (np.array([*world.bowl_pos()[:2], 0.02], dtype=np.float64), mark["bowl_pixel"]),
                ]
                if mark.get("tip_pixel") is not None:
                    targets.append((world.fingertip().copy(), mark["tip_pixel"]))
                for tip in mark.get("tips") or []:
                    world.set_arm(np.asarray(tip["q"], dtype=np.float32))
                    targets.append((world.fingertip().copy(), tip["pixel"]))
                err += _overhead_error(world, targets)
                n += len(targets)
            return err / max(n, 1)

        # Fit overhead 6-DoF + fovy via solvePnPRansac on 3D-2D correspondences.
        pts3d_list: list[list[float]] = []
        pts2d_list: list[tuple[float, float]] = []
        for mark in marks:
            cube = map_tip_mm((mark["cube_xy"][0], mark["cube_xy"][1], 52.0), coef)
            bowl = map_tip_mm((mark["bowl_xy"][0], mark["bowl_xy"][1], 52.0), coef)
            pts3d_list.append([float(cube[0]), float(cube[1]), float(CUBE_HALF_M)])
            pts2d_list.append((float(mark["cube_pixel"][0]), float(mark["cube_pixel"][1])))
            pts3d_list.append([float(bowl[0]), float(bowl[1]), 0.02])
            pts2d_list.append((float(mark["bowl_pixel"][0]), float(mark["bowl_pixel"][1])))
        pts3d = np.asarray(pts3d_list, dtype=np.float64)
        pts2d = np.asarray(pts2d_list, dtype=np.float64)

        f0 = 0.5 * IMAGE_H / np.tan(np.deg2rad(56.0) * 0.5)
        K0 = np.array([[f0, 0.0, 0.5 * IMAGE_W], [0.0, f0, 0.5 * IMAGE_H], [0.0, 0.0, 1.0]], dtype=np.float64)
        ok, rv0, tv0, inliers = cv2.solvePnPRansac(
            pts3d, pts2d, K0, None, reprojectionError=12.0, iterationsCount=500, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok or inliers is None or len(inliers) < 4:
            raise RuntimeError("solvePnPRansac failed for overhead camera")
        in_idx = inliers.ravel()

        p3_fit = pts3d[in_idx]
        p2_fit = pts2d[in_idx]
        best_over: tuple[float, np.ndarray, np.ndarray, float] | None = None
        for fovy_o in range(44, 72, 2):
            f = 0.5 * IMAGE_H / np.tan(np.deg2rad(float(fovy_o)) * 0.5)
            K = np.array([[f, 0.0, 0.5 * IMAGE_W], [0.0, f, 0.5 * IMAGE_H], [0.0, 0.0, 1.0]], dtype=np.float64)
            ok_p, rv, tv = cv2.solvePnP(
                p3_fit, p2_fit, K, None, rv0.copy(), tv0.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if not ok_p:
                continue
            R_cv, _ = cv2.Rodrigues(rv)
            eye = (-R_cv.T @ tv.reshape(3)).astype(np.float64)
            if eye[2] < 0.25:
                continue
            proj, _ = cv2.projectPoints(p3_fit, rv, tv, K, None)
            errs = np.linalg.norm(proj.reshape(-1, 2) - p2_fit, axis=1)
            med_err = float(np.median(errs))
            R_mj = R_cv.T @ np.diag([1.0, -1.0, -1.0])
            quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, R_mj.reshape(-1))
            if best_over is None or med_err < best_over[0]:
                best_over = (med_err, eye, quat, float(fovy_o))
        assert best_over is not None

        MATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            MATCH_PATH,
            wrist_pos=wrist_pos,
            wrist_quat=wrist_quat,
            wrist_fovy=np.array([wrist_fovy]),
            wrist_params=np.array(best_params, dtype=np.float64),
            wrist_score=np.array([best_score]),
            overhead_pos=best_over[1],
            overhead_quat=best_over[2],
            overhead_fovy=np.array([best_over[3]]),
            overhead_error=np.array([best_over[0]]),
            used_depth=np.array([1]),
            used_ik=np.array([1]),
            used_frames=np.array([1]),
            cube_episodes=np.array([summary["cube_episodes"]]),
            wrist_samples=np.array([summary["wrist_samples"]]),
            overhead_marks=np.array([summary["overhead_marks"]]),
        )
        apply_match(
            world,
            {
                "wrist_pos": wrist_pos,
                "wrist_quat": wrist_quat,
                "wrist_fovy": np.array([wrist_fovy]),
                "overhead_pos": best_over[1],
                "overhead_quat": best_over[2],
                "overhead_fovy": np.array([best_over[3]]),
            },
        )
        if (TRAIN_DIR / "poses.json").is_file():
            poses = json.loads((TRAIN_DIR / "poses.json").read_text())
            cube_m = map_tip_mm((205.344, 146.859, 52.0), coef)
            bowl_m = map_tip_mm((327.267, -112.240, 52.0), coef)
            world.set_bowl_xy(np.array([bowl_m[0], bowl_m[1]], dtype=np.float64))
            _save_comparisons(world, poses, cube_m)
            live_samples = []
            for rec in poses:
                tag = str(rec["tag"])
                wrist = cv2.imread(str(TRAIN_DIR / f"{tag}_wrist.jpg"))
                depth_path = TRAIN_DIR / f"{tag}_wrist_depth.npy"
                if wrist is None or not depth_path.is_file():
                    continue
                live_samples.append(
                    (
                        np.asarray(rec["q"], dtype=np.float32),
                        wrist,
                        np.load(depth_path),
                        _live_fingers(wrist),
                        tag,
                    )
                )
            if live_samples:
                _save_depth_comparisons(world, live_samples, cube_m)
        # Save one demonstration pair so the combined fit can be checked.
        demo = next((s for s in corpus["wrist_samples"] if s["source"] == "cube_demo"), None)
        if demo is not None:
            place_sample(demo)
            world.set_arm(demo["q"])
            rgb = _render(world, "wrist_cam")
            if rgb is not None:
                sim_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                sim_bgr = cv2.resize(sim_bgr, (demo["wrist"].shape[1], demo["wrist"].shape[0]))
                cv2.imwrite(str(TRAIN_DIR / "demo_pair_wrist.jpg"), np.concatenate([demo["wrist"], sim_bgr], axis=1))
        result = {
            "wrist_params": [float(v) for v in best_params],
            "wrist_score": float(best_score),
            "overhead_error_px": float(best_over[0]),
            "overhead_fovy": float(best_over[3]),
            "fit_samples": len(chosen),
            **summary,
        }
        (TRAIN_DIR / "combined_fit.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        _close_renderers()
        world.close()


if __name__ == "__main__":
    print(json.dumps(fit_combined_views(), indent=2))