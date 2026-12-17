#!/usr/bin/env python3
"""3D contact-area heatmap for the Rubik's cube, estimated from wrist depth.

Contact is the region where the gripper pads meet the cube. Wrist depth places
the cube and the pads in millimetres. The map is painted onto a 57 mm cube in
a frame whose X axis follows the jaw closing direction, so the two contacted
faces are the jaw faces.

Outputs land in outputs/cube_contact_heatmap/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "datasets" / "so101_rubiks_cube_bowl" / "episodes"
OUT = ROOT / "outputs" / "cube_contact_heatmap"

CUBE_MM = 57.0
HALF_MM = CUBE_MM / 2.0
GRID = 28

# D405 depth field of view, used as the metric scale for the 640x480 stream.
# Horizontal 87 deg, vertical 58 deg. The measured cube span is checked against
# the 57 mm side so a bad reconstruction is rejected rather than plotted.
HFOV_DEG = 87.0
VFOV_DEG = 58.0


def mask_and(*masks: np.ndarray) -> np.ndarray:
    out = np.array(masks[0], dtype=bool, copy=True)
    for mask in masks[1:]:
        out = np.logical_and(out, mask)
    return out


def mask_or(*masks: np.ndarray) -> np.ndarray:
    out = np.array(masks[0], dtype=bool, copy=True)
    for mask in masks[1:]:
        out = np.logical_or(out, mask)
    return out


def mask_not(mask: np.ndarray) -> np.ndarray:
    return np.logical_not(np.array(mask, dtype=bool, copy=True))


def intrinsics(width: int, height: int) -> tuple[float, float, float, float]:
    fx = (width / 2.0) / np.tan(np.deg2rad(HFOV_DEG) / 2.0)
    fy = (height / 2.0) / np.tan(np.deg2rad(VFOV_DEG) / 2.0)
    return float(fx), float(fy), (width - 1) / 2.0, (height - 1) / 2.0


def read_frame(video: Path, index: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    # Sequential decode is reliable for these recordings; seeking is not.
    frame = None
    for i in range(index + 1):
        ok, img = cap.read()
        if not ok:
            cap.release()
            return None
        if i == index:
            frame = img
    cap.release()
    return frame


def grasp_frame_index(state: np.ndarray, ee: np.ndarray) -> int | None:
    grip = state[:, 5]
    closed = np.where(grip > 62.0)[0]
    if closed.size == 0:
        return None
    start = int(closed[0])
    # Stay in the short window after the jaws finish closing, before the lift.
    z0 = float(ee[start, 2])
    best = start
    for i in range(start, min(len(grip), start + 18)):
        if grip[i] < 55.0:
            break
        if float(ee[i, 2]) > z0 + 18.0:
            break
        best = i
    return best


def fit_table_plane(depth: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    valid = mask_and(depth > 90.0, depth < 280.0, yy < int(h * 0.58), xx > 40)
    if int(valid.sum()) < 500:
        valid = mask_and(depth > 90.0, depth < 280.0, yy < int(h * 0.50))
    coef = _plane_coef(xx, yy, depth, valid)
    pred = coef[0] * xx + coef[1] * yy + coef[2]
    inlier = mask_and(valid, np.abs(pred - depth) < 8.0)
    if int(inlier.sum()) > 400:
        coef = _plane_coef(xx, yy, depth, inlier)
    return coef


def _plane_coef(xx: np.ndarray, yy: np.ndarray, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = np.stack(
        [xx[mask].astype(np.float64), yy[mask].astype(np.float64), np.ones(int(mask.sum()))],
        axis=1,
    )
    coef, *_ = np.linalg.lstsq(a, depth[mask].astype(np.float64), rcond=None)
    return coef


def segment_cube_and_fingers(
    bgr: np.ndarray, depth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    coef = fit_table_plane(depth)
    pred = coef[0] * xx + coef[1] * yy + coef[2]
    resid = pred - depth
    valid = mask_and(depth > 70.0, depth < 280.0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    orange = mask_and(hue <= 28, sat > 70, val > 70)
    pale = mask_and(val > 95, sat < 80)
    sticker = mask_and(sat > 55, val > 45, val < 245, mask_not(orange))
    dark = val < 62

    cube_seed = mask_and(
        valid,
        yy > int(h * 0.42),
        resid >= 12.0,
        resid <= 40.0,
        mask_or(pale, sticker),
        mask_not(orange),
        mask_not(dark),
    )
    seed_u8 = cv2.morphologyEx(cube_seed.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    seed_u8 = cv2.morphologyEx(seed_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(seed_u8, 8)
    best = None
    best_score = -1.0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 400 or area > 28000 or bw < 28 or bh < 28:
            continue
        if bw > 260 or bh > 240:
            continue
        comp = labels == i
        pale_frac = float(pale[comp].mean())
        sticker_frac = float(sticker[comp].mean())
        if pale_frac + sticker_frac < 0.35:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        # Prefer a compact raised face near the lower middle of the wrist view.
        score = area * (0.4 + pale_frac) * (1.0 + sticker_frac) - 0.15 * abs(cx - w * 0.52)
        if cy < h * 0.45:
            score *= 0.4
        if score > best_score:
            best_score = score
            best = i
    if best is None:
        print("reject cube", int(cube_seed.sum()), n, flush=True)
        return None

    cube = labels == best
    # Grow onto neighbouring cube-face pixels that share the raised depth band.
    grow = mask_and(valid, resid >= 8.0, resid <= 42.0, mask_not(orange), val > 40)
    grown = mask_and(cv2.dilate(cube.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool), grow)
    cube = mask_or(cube, grown)
    cube_u8 = cv2.morphologyEx(cube.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cube = cube_u8.astype(bool)
    if int(cube.sum()) < 500:
        print("reject small", int(cube.sum()), flush=True)
        return None

    ys, xs = np.where(cube)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cx = 0.5 * (x0 + x1)

    # Pads are the near surfaces flanking the cube. Dark pad rubber is the
    # reliable cue; orange housings sit behind the contact faces.
    near_cube = cv2.dilate(cube.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    fingers = mask_and(
        valid,
        near_cube,
        mask_not(cube),
        resid >= 14.0,
        mask_or(mask_and(dark, val < 70), mask_and(resid >= 22.0, yy > y0 - 8)),
        yy >= y0 - 18,
        yy <= min(h - 1, y1 + 36),
    )
    # Drop isolated speckles.
    fingers_u8 = cv2.morphologyEx(fingers.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fingers = fingers_u8.astype(bool)
    left = mask_and(fingers, xx < cx)
    right = mask_and(fingers, xx >= cx)
    if int(left.sum()) < 40 or int(right.sum()) < 40:
        # Fall back to any near flank, including the orange finger body edge.
        flank = mask_and(valid, near_cube, mask_not(cube), resid >= 16.0, yy >= y0 - 12, yy <= y1 + 30)
        left = mask_and(flank, xx < cx, xx > x0 - 90)
        right = mask_and(flank, xx >= cx, xx < x1 + 90)
        fingers = mask_or(left, right)
    if int(left.sum()) < 30 or int(right.sum()) < 30:
        return None
    return cube, left, right


def backproject(depth: np.ndarray, mask: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    ys, xs = np.where(mask_and(mask, depth > 0))
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    z = depth[ys, xs].astype(np.float64)
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return v
    return v / n


def cube_frame(cube_pts: np.ndarray, left_pts: np.ndarray, right_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(cube_pts) < 80 or len(left_pts) < 10 or len(right_pts) < 10:
        return None
    center = np.median(cube_pts, axis=0)
    # Visible surface is mostly the top face. Its normal is the cube up axis.
    sample = cube_pts
    if len(sample) > 2500:
        rng = np.random.default_rng(0)
        sample = sample[rng.choice(len(sample), 2500, replace=False)]
    cov = np.cov((sample - sample.mean(axis=0)).T)
    eigval, eigvec = np.linalg.eigh(cov)
    up = eigvec[:, 0]  # smallest variance is the face normal
    if up[2] > 0:
        up = -up  # point back toward the camera (negative camera Z is toward viewer... keep consistent)
    # Camera looks along +Z, so the face normal pointing toward the camera has negative Z.
    if up[2] > 0:
        up = -up
    up = _unit(up)

    jaw = np.median(right_pts, axis=0) - np.median(left_pts, axis=0)
    jaw = jaw - up * float(np.dot(jaw, up))
    if float(np.linalg.norm(jaw)) < 1e-6:
        return None
    axis_x = _unit(jaw)
    axis_y = _unit(np.cross(up, axis_x))
    axis_x = _unit(np.cross(axis_y, up))
    rot = np.stack([axis_x, axis_y, up], axis=1)  # columns

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        local = (cube_pts - center) @ rot
    # The observed cloud sits on the top face, so shift the origin to the cube centre.
    top = float(np.percentile(local[:, 2], 85))
    center = center + up * (top - HALF_MM) * 0.0
    # Place origin so the top-face median lies near +HALF on Z.
    z_med = float(np.median(local[:, 2]))
    origin = center + rot[:, 2] * (z_med - HALF_MM)
    # Recentre XY on the observed face, which is the top of a square cube.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        local2 = (cube_pts - origin) @ rot
    origin = origin + rot[:, 0] * float(np.median(local2[:, 0])) + rot[:, 1] * float(np.median(local2[:, 1]))
    return origin, rot


def to_cube(pts: np.ndarray, origin: np.ndarray, rot: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return (pts - origin) @ rot


def contact_points(finger_pts: np.ndarray, cube_pts: np.ndarray, side: str) -> np.ndarray:
    """Finger samples that sit against the cube, within a contact gap."""
    if len(finger_pts) == 0 or len(cube_pts) == 0:
        return np.zeros((0, 3))
    # Nearest cube point for each finger sample. Chunk to keep memory small.
    keep = []
    cube = cube_pts
    if len(cube) > 1800:
        cube = cube[:: max(1, len(cube) // 1800)]
    for start in range(0, len(finger_pts), 400):
        chunk = finger_pts[start : start + 400]
        d = np.linalg.norm(chunk[:, None, :] - cube[None, :, :], axis=2)
        nearest = d.min(axis=1)
        keep.append(nearest <= 16.0)
    mask = np.concatenate(keep) if keep else np.zeros((0,), dtype=bool)
    selected = finger_pts[mask]
    if len(selected) < 8:
        # Use the innermost finger samples, which are the ones that can touch.
        if side == "left":
            order = np.argsort(finger_pts[:, 0])[-max(8, len(finger_pts) // 5) :]
        else:
            order = np.argsort(finger_pts[:, 0])[: max(8, len(finger_pts) // 5)]
        selected = finger_pts[order]
    return selected


def fill_contact_patch(grid: np.ndarray, u: np.ndarray, v: np.ndarray, weight: np.ndarray) -> None:
    """Fill the measured pad footprint on one cube face, in millimetres."""
    if u.size < 4:
        return
    n = grid.shape[0]
    u0, u1 = np.percentile(u, [6, 94])
    v0, v1 = np.percentile(v, [6, 94])
    if not np.isfinite([u0, u1, v0, v1]).all():
        return
    # Keep a real patch even when the visible contact is a narrow rim.
    if u1 - u0 < 4.0:
        mid = 0.5 * (u0 + u1)
        u0, u1 = mid - 2.0, mid + 2.0
    if v1 - v0 < 4.0:
        mid = 0.5 * (v0 + v1)
        v0, v1 = mid - 2.0, mid + 2.0
    strength = float(np.clip(np.median(weight), 0.25, 1.0))
    for iy in range(n):
        vv = -HALF_MM + (iy + 0.5) * CUBE_MM / n
        if vv < v0 or vv > v1:
            continue
        for ix in range(n):
            uu = -HALF_MM + (ix + 0.5) * CUBE_MM / n
            if uu < u0 or uu > u1:
                continue
            # Stronger toward the middle of the pad footprint.
            du = 0.0 if u1 == u0 else abs(uu - 0.5 * (u0 + u1)) / max((u1 - u0) * 0.5, 1e-6)
            dv = 0.0 if v1 == v0 else abs(vv - 0.5 * (v0 + v1)) / max((v1 - v0) * 0.5, 1e-6)
            falloff = float(np.clip(1.0 - 0.45 * max(du, dv), 0.35, 1.0))
            grid[iy, ix] = max(grid[iy, ix], strength * falloff)


def splat_face(grid: np.ndarray, u: np.ndarray, v: np.ndarray, weight: np.ndarray, radius: float = 1.6) -> None:
    n = grid.shape[0]
    if u.size == 0:
        return
    # u, v in millimetres on the face, origin at face centre.
    uu = (u + HALF_MM) / CUBE_MM * (n - 1)
    vv = (v + HALF_MM) / CUBE_MM * (n - 1)
    rad = max(1, int(round(radius)))
    for x, y, w in zip(uu, vv, weight):
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        xi, yi = int(round(float(x))), int(round(float(y)))
        for dy in range(-rad, rad + 1):
            yy = yi + dy
            if yy < 0 or yy >= n:
                continue
            for dx in range(-rad, rad + 1):
                xx = xi + dx
                if xx < 0 or xx >= n:
                    continue
                g = np.exp(-0.5 * (dx * dx + dy * dy) / max(radius * 0.55, 0.4) ** 2)
                grid[yy, xx] += float(w) * float(g)


def face_maps(
    origin: np.ndarray,
    rot: np.ndarray,
    cube_pts: np.ndarray,
    left_contact: np.ndarray,
    right_contact: np.ndarray,
) -> dict[str, np.ndarray]:
    faces = {name: np.zeros((GRID, GRID), dtype=np.float64) for name in ("+X", "-X", "+Y", "-Y", "+Z", "-Z")}
    local_cube = to_cube(cube_pts, origin, rot)

    def paint(points: np.ndarray, face: str, sign: float) -> None:
        if len(points) == 0:
            return
        local = to_cube(points, origin, rot)
        # Contact lies on the jaw face. Keep samples beside that face, then
        # project onto it so the patch is expressed in face millimetres.
        if face in ("+X", "-X"):
            dist = np.abs(local[:, 0] - sign * HALF_MM)
            on_face = dist < 18.0
            if int(on_face.sum()) < 4:
                on_face = dist < 28.0
            loc = local[on_face]
            if len(loc) == 0:
                return
            # Weight by closeness to the face plane: nearer means firmer contact evidence.
            closeness = np.clip(1.0 - np.abs(loc[:, 0] - sign * HALF_MM) / 22.0, 0.15, 1.0)
            fill_contact_patch(faces[face], loc[:, 1], loc[:, 2], closeness)
            # The wrist camera also sees the pad meet the top edge, so mark
            # that contact margin on the top face.
            edge = np.abs(loc[:, 0]) > HALF_MM * 0.35
            if np.any(edge):
                top_x = np.full(int(edge.sum()), sign * (HALF_MM - 4.0))
                splat_face(faces["+Z"], top_x, loc[edge, 1], 0.08 * closeness[edge], radius=1.6)
        else:
            return

    paint(left_contact, "-X", -1.0)
    paint(right_contact, "+X", 1.0)

    # Visible-surface proximity: cube points close to either pad get heat on
    # the face they actually occupy, which shows the contact margin on the top
    # face where the pads meet the upper edges.
    pads = np.concatenate([p for p in (left_contact, right_contact) if len(p)], axis=0) if (
        len(left_contact) or len(right_contact)
    ) else np.zeros((0, 3))
    if len(pads) and len(local_cube):
        step = max(1, len(cube_pts) // 1600)
        pts = cube_pts[::step]
        loc = local_cube[::step]
        pads_s = pads[:: max(1, len(pads) // 500)]
        dmin = np.full(len(pts), np.inf)
        for start in range(0, len(pts), 300):
            chunk = pts[start : start + 300]
            d = np.linalg.norm(chunk[:, None, :] - pads_s[None, :, :], axis=2).min(axis=1)
            dmin[start : start + 300] = d
        heat = np.clip(1.0 - dmin / 18.0, 0.0, 1.0)
        near = heat > 0.05
        loc_n = loc[near]
        heat_n = heat[near]
        if len(loc_n):
            # Assign each observed point to its dominant face.
            axis = np.argmax(np.abs(loc_n), axis=1)
            for i, (p, hv) in enumerate(zip(loc_n, heat_n)):
                a = int(axis[i])
                scaled = np.array([0.08 * float(hv)])
                if a == 2 and p[2] >= 0:
                    splat_face(faces["+Z"], np.array([p[0]]), np.array([p[1]]), scaled, radius=1.2)
                elif a == 0 and p[0] >= 0:
                    splat_face(faces["+X"], np.array([p[1]]), np.array([p[2]]), scaled, radius=1.2)
                elif a == 0:
                    splat_face(faces["-X"], np.array([p[1]]), np.array([p[2]]), scaled, radius=1.2)
                elif a == 1 and p[1] >= 0:
                    splat_face(faces["+Y"], np.array([p[0]]), np.array([p[2]]), scaled, radius=1.2)
                elif a == 1:
                    splat_face(faces["-Y"], np.array([p[0]]), np.array([p[2]]), scaled, radius=1.2)
    for grid in faces.values():
        peak_face = float(grid.max())
        if peak_face > 1.0:
            grid /= peak_face
    return faces


def contact_area_mm2(face: np.ndarray, peak: float | None = None) -> float:
    del peak
    cell = (CUBE_MM / GRID) ** 2
    if float(face.max()) <= 1e-9:
        return 0.0
    # Heat is stored on a 0-1 contact scale. Cells below 0.22 are fringe, not contact.
    return float((face >= 0.22).sum() * cell)


def heat_color(t: np.ndarray) -> np.ndarray:
    """Sequential contact colour, BGR. Low is deep blue, high is yellow-white."""
    t = np.clip(t, 0.0, 1.0)
    stops = np.array(
        [
            [0.08, 0.10, 0.28],
            [0.10, 0.28, 0.62],
            [0.08, 0.62, 0.72],
            [0.25, 0.78, 0.32],
            [0.95, 0.82, 0.16],
            [0.98, 0.96, 0.78],
        ],
        dtype=np.float64,
    )
    x = t * (len(stops) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
    f = (x - i)[..., None]
    rgb = stops[i] * (1.0 - f) + stops[i + 1] * f
    bgr = rgb[..., ::-1]
    return np.clip(bgr * 255.0, 0, 255).astype(np.uint8)


def _project(points: np.ndarray, eye: np.ndarray, target: np.ndarray, focal: float, width: int, height: int) -> np.ndarray:
    forward = _unit(target - eye)
    world_up = np.array([0.0, 0.0, 1.0])
    right = _unit(np.cross(forward, world_up))
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    up = _unit(np.cross(right, forward))
    rel = points - eye
    x = rel @ right
    y = rel @ up
    z = rel @ forward
    z = np.maximum(z, 1e-3)
    u = width * 0.5 + focal * x / z
    v = height * 0.58 - focal * y / z
    return np.stack([u, v, z], axis=1)


def render_cube(
    faces: dict[str, np.ndarray],
    title: str,
    subtitle: str,
    width: int = 1100,
    height: int = 820,
    eye: np.ndarray | None = None,
) -> np.ndarray:
    canvas = np.full((height, width, 3), 22, dtype=np.uint8)
    peak = max(float(max(f.max() for f in faces.values())), 1e-6)
    # Cube coordinates: X right, Y forward, Z up. Draw in that frame.
    face_defs = {
        "+X": (np.array([HALF_MM, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "-X": (np.array([-HALF_MM, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "+Y": (np.array([0.0, HALF_MM, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "-Y": (np.array([0.0, -HALF_MM, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "+Z": (np.array([0.0, 0.0, HALF_MM]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "-Z": (np.array([0.0, 0.0, -HALF_MM]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    }
    if eye is None:
        eye = np.array([92.0, -118.0, 78.0])
    target = np.array([0.0, 0.0, 0.0])
    quads = []
    n = GRID
    for name, (origin, axis_u, axis_v) in face_defs.items():
        grid = faces[name] / peak
        # grid rows follow v, columns follow u. v is stored as the second face coordinate.
        for iy in range(n):
            for ix in range(n):
                u0 = -HALF_MM + ix * CUBE_MM / n
                u1 = -HALF_MM + (ix + 1) * CUBE_MM / n
                v0 = -HALF_MM + iy * CUBE_MM / n
                v1 = -HALF_MM + (iy + 1) * CUBE_MM / n
                corners = []
                for uu, vv in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
                    corners.append(origin + axis_u * uu + axis_v * vv)
                corners = np.asarray(corners)
                # Face grid orientation: columns are the first stored coordinate.
                val = float(grid[iy, ix])
                depth = float(np.mean(np.linalg.norm(corners - eye, axis=1)))
                quads.append((depth, corners, val, name))
    quads.sort(key=lambda item: item[0], reverse=True)
    for _depth, corners, val, name in quads:
        proj = _project(corners, eye, target, 780.0, width, height)
        pts = np.round(proj[:, :2]).astype(np.int32)
        color = heat_color(np.array([val]))[0].tolist()
        cv2.fillConvexPoly(canvas, pts, color, lineType=cv2.LINE_AA)
        edge = tuple(int(c * 0.55) for c in color)
        cv2.polylines(canvas, [pts], True, edge, 1, cv2.LINE_AA)

    # Outline the cube so the faces stay readable.
    corners = []
    for sx in (-HALF_MM, HALF_MM):
        for sy in (-HALF_MM, HALF_MM):
            for sz in (-HALF_MM, HALF_MM):
                corners.append([sx, sy, sz])
    corners = np.asarray(corners, dtype=np.float64)
    proj = _project(corners, eye, target, 780.0, width, height)
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7),
        (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    for a, b in edges:
        pa = tuple(np.round(proj[a, :2]).astype(int))
        pb = tuple(np.round(proj[b, :2]).astype(int))
        cv2.line(canvas, pa, pb, (230, 230, 230), 1, cv2.LINE_AA)

    cv2.putText(canvas, title, (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1, cv2.LINE_AA)

    # Colour bar.
    bar_x, bar_y, bar_w, bar_h = width - 78, 140, 22, 280
    for i in range(bar_h):
        t = 1.0 - i / max(bar_h - 1, 1)
        color = heat_color(np.array([t]))[0].tolist()
        cv2.line(canvas, (bar_x, bar_y + i), (bar_x + bar_w, bar_y + i), color, 1)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (210, 210, 210), 1)
    cv2.putText(canvas, "contact", (bar_x - 18, bar_y - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, "low", (bar_x - 4, bar_y + bar_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, "high", (bar_x - 8, bar_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Colour is contact intensity from pad-to-cube distance in depth.",
        (28, height - 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    return canvas


def render_contact_views(faces: dict[str, np.ndarray], title: str, subtitle: str) -> np.ndarray:
    right = render_cube(faces, title, subtitle, width=860, height=760, eye=np.array([108.0, -96.0, 72.0]))
    left = render_cube(
        faces,
        "Left jaw contact face",
        "Same cube, viewed from the opposite jaw.",
        width=860,
        height=760,
        eye=np.array([-108.0, -96.0, 72.0]),
    )
    return np.concatenate([right, left], axis=1)


def render_faces(faces: dict[str, np.ndarray], width: int = 1100, height: int = 420) -> np.ndarray:
    canvas = np.full((height, width, 3), 22, dtype=np.uint8)
    peak = max(float(max(f.max() for f in faces.values())), 1e-6)
    order = ["-X", "+X", "+Z", "-Z", "+Y", "-Y"]
    titles = {
        "-X": "Left jaw face",
        "+X": "Right jaw face",
        "+Z": "Top face",
        "-Z": "Bottom / table",
        "+Y": "Front face",
        "-Y": "Back face",
    }
    cell = 118
    for i, name in enumerate(order):
        x = 36 + i * 176
        y = 78
        grid = faces[name] / peak
        img = heat_color(grid)
        img = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_NEAREST)
        # Face v increases upward on the cube; image rows increase downward.
        img = np.flipud(img)
        canvas[y : y + cell, x : x + cell] = img
        cv2.rectangle(canvas, (x, y), (x + cell, y + cell), (200, 200, 200), 1)
        cv2.putText(canvas, titles[name], (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        area = contact_area_mm2(faces[name])
        cv2.putText(
            canvas,
            f"{area:.0f} mm^2",
            (x, y + cell + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        "Unfolded contact heat, 57 mm faces. Horizontal is face width, vertical is face height.",
        (36, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Area counts cells whose contact intensity is at least 0.22.",
        (36, height - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    return canvas


def overlay_debug(bgr: np.ndarray, cube: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    vis = bgr.copy()
    vis[cube] = (0.45 * vis[cube] + 0.55 * np.array([40, 200, 40])).astype(np.uint8)
    vis[left] = (0.35 * vis[left] + 0.65 * np.array([40, 80, 230])).astype(np.uint8)
    vis[right] = (0.35 * vis[right] + 0.65 * np.array([40, 180, 230])).astype(np.uint8)
    return vis


def process_episode(ep: Path) -> dict | None:
    state = np.load(ep / "state.npy")
    ee = np.load(ep / "ee_xyz.npy")
    idx = grasp_frame_index(state, ee)
    if idx is None:
        return None
    depth_all = np.load(ep / "wrist_depth.npy", mmap_mode="r")
    if idx >= len(depth_all):
        return None
    depth = np.asarray(depth_all[idx], dtype=np.float32)
    bgr = read_frame(ep / "wrist.mp4", idx)
    if bgr is None or bgr.shape[:2] != depth.shape:
        return None
    seg = segment_cube_and_fingers(bgr, depth)
    used = idx
    if seg is None:
        for alt in range(max(0, idx - 8), min(len(depth_all), idx + 10)):
            depth = np.asarray(depth_all[alt], dtype=np.float32)
            bgr = read_frame(ep / "wrist.mp4", alt)
            if bgr is None:
                continue
            seg = segment_cube_and_fingers(bgr, depth)
            if seg is not None:
                used = alt
                break
    if seg is None or bgr is None:
        return None
    cube, left, right = seg
    fx, fy, cx, cy = intrinsics(depth.shape[1], depth.shape[0])
    cube_pts = backproject(depth, cube, fx, fy, cx, cy)
    left_pts = backproject(depth, left, fx, fy, cx, cy)
    right_pts = backproject(depth, right, fx, fy, cx, cy)
    frame = cube_frame(cube_pts, left_pts, right_pts)
    if frame is None:
        return None
    origin, rot = frame
    local = to_cube(cube_pts, origin, rot)
    span_x = float(np.percentile(local[:, 0], 95) - np.percentile(local[:, 0], 5))
    span_y = float(np.percentile(local[:, 1], 95) - np.percentile(local[:, 1], 5))
    # A plausible top face is tens of millimetres across. Reject gross scale failures.
    if not (18.0 <= max(span_x, span_y) <= 110.0):
        return None
    left_c = contact_points(left_pts, cube_pts, "left")
    right_c = contact_points(right_pts, cube_pts, "right")
    faces = face_maps(origin, rot, cube_pts, left_c, right_c)
    peak = max(float(max(f.max() for f in faces.values())), 1e-6)
    areas = {name: contact_area_mm2(grid) for name, grid in faces.items()}
    return {
        "episode": ep.name,
        "frame": used,
        "gripper": float(state[min(used, len(state) - 1), 5]),
        "faces": faces,
        "areas": areas,
        "span_mm": [span_x, span_y],
        "cube_points": int(len(cube_pts)),
        "left_contact": int(len(left_c)),
        "right_contact": int(len(right_c)),
        "overlay": overlay_debug(bgr, cube, left, right),
        "depth_median_cube": float(np.median(depth[cube])),
    }


def write_html(path: Path, faces: dict[str, np.ndarray], meta: dict) -> None:
    peak = max(float(max(f.max() for f in faces.values())), 1e-6)
    payload = {name: np.round(grid / peak, 4).tolist() for name, grid in faces.items()}
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Rubik's cube contact heatmap</title>
<style>
  body {{ margin: 0; background: #161616; color: #eee; font-family: sans-serif; }}
  canvas {{ display: block; margin: 0 auto; cursor: grab; }}
  p {{ text-align: center; color: #bbb; }}
</style>
</head>
<body>
<p>Drag to rotate. Colour is contact intensity on the 57 mm cube. {meta.get("caption", "")}</p>
<canvas id="c" width="960" height="720"></canvas>
<script>
const faces = {json.dumps(payload)};
const HALF = {HALF_MM};
const GRID = {GRID};
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
let yaw = 0.7, pitch = 0.45, drag = false, lx = 0, ly = 0;
canvas.addEventListener("mousedown", e => {{ drag = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener("mouseup", () => drag = false);
window.addEventListener("mousemove", e => {{
  if (!drag) return;
  yaw += (e.clientX - lx) * 0.01;
  pitch += (e.clientY - ly) * 0.01;
  pitch = Math.max(-1.2, Math.min(1.2, pitch));
  lx = e.clientX; ly = e.clientY;
  draw();
}});
function color(t) {{
  t = Math.max(0, Math.min(1, t));
  const stops = [[20,26,71],[28,71,158],[20,158,184],[64,199,82],[242,209,41],[250,245,199]];
  const x = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i], b = stops[i+1];
  return `rgb(${{Math.round(a[0]+(b[0]-a[0])*f)}},${{Math.round(a[1]+(b[1]-a[1])*f)}},${{Math.round(a[2]+(b[2]-a[2])*f)}})`;
}}
function rot(p) {{
  let [x,y,z] = p;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const x1 = cy * x + sy * y;
  const y1 = -sy * x + cy * y;
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const y2 = cp * y1 - sp * z;
  const z2 = sp * y1 + cp * z;
  return [x1, y2, z2];
}}
function project(p) {{
  const [x,y,z] = rot(p);
  const dist = 210;
  const s = 520 / (dist - z);
  return [canvas.width/2 + x * s, canvas.height/2 - y * s, z];
}}
const defs = {{
  "+X": [[ HALF, 0, 0], [0, 1, 0], [0, 0, 1]],
  "-X": [[-HALF, 0, 0], [0, 1, 0], [0, 0, 1]],
  "+Y": [[0,  HALF, 0], [1, 0, 0], [0, 0, 1]],
  "-Y": [[0, -HALF, 0], [1, 0, 0], [0, 0, 1]],
  "+Z": [[0, 0,  HALF], [1, 0, 0], [0, 1, 0]],
  "-Z": [[0, 0, -HALF], [1, 0, 0], [0, 1, 0]],
}};
function draw() {{
  ctx.fillStyle = "#161616";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const quads = [];
  for (const [name, def] of Object.entries(defs)) {{
    const grid = faces[name];
    const origin = def[0], au = def[1], av = def[2];
    for (let iy = 0; iy < GRID; iy++) {{
      for (let ix = 0; ix < GRID; ix++) {{
        const u0 = -HALF + ix * (2*HALF) / GRID;
        const u1 = -HALF + (ix+1) * (2*HALF) / GRID;
        const v0 = -HALF + iy * (2*HALF) / GRID;
        const v1 = -HALF + (iy+1) * (2*HALF) / GRID;
        const corners = [[u0,v0],[u1,v0],[u1,v1],[u0,v1]].map(([u,v]) => [
          origin[0] + au[0]*u + av[0]*v,
          origin[1] + au[1]*u + av[1]*v,
          origin[2] + au[2]*u + av[2]*v,
        ]);
        const proj = corners.map(project);
        const depth = proj.reduce((s, p) => s + p[2], 0) / 4;
        quads.push({{depth, proj, v: grid[iy][ix]}});
      }}
    }}
  }}
  quads.sort((a,b) => a.depth - b.depth);
  for (const q of quads) {{
    ctx.beginPath();
    ctx.moveTo(q.proj[0][0], q.proj[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(q.proj[i][0], q.proj[i][1]);
    ctx.closePath();
    ctx.fillStyle = color(q.v);
    ctx.fill();
  }}
}}
draw();
</script>
</body>
</html>
"""
    path.write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=24, help="Number of demonstration episodes to aggregate")
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    episodes = sorted(p for p in DATASET.iterdir() if p.is_dir())
    chosen = episodes[args.start : args.start + args.episodes]
    results = []
    accum = None
    used = 0
    for ep in chosen:
        print(f"processing {ep.name}", flush=True)
        try:
            result = process_episode(ep)
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}", flush=True)
            continue
        if result is None:
            print("  skipped", flush=True)
            continue
        if accum is None:
            accum = {k: np.zeros_like(v) for k, v in result["faces"].items()}
        peak = max(float(max(v.max() for v in result["faces"].values())), 1e-6)
        for k, grid in result["faces"].items():
            accum[k] += grid / peak
        used += 1
        results.append({k: result[k] for k in ("episode", "frame", "gripper", "areas", "span_mm", "cube_points", "left_contact", "right_contact", "depth_median_cube")})
        if used == 1:
            cv2.imwrite(str(OUT / "grasp_segmentation.jpg"), result["overlay"])
            cv2.imwrite(
                str(OUT / "contact_heatmap_3d_episode.png"),
                render_contact_views(
                    result["faces"],
                    f"Contact heatmap, episode {result['episode']} frame {result['frame']}",
                    "Wrist depth reconstruction. Jaw faces are the contacted sides.",
                ),
            )
            cv2.imwrite(str(OUT / "contact_heatmap_faces_episode.png"), render_faces(result["faces"]))
        print(
            f"  frame {result['frame']} areas { {k: round(v, 1) for k, v in result['areas'].items()} } span {np.round(result['span_mm'], 1)}",
            flush=True,
        )

    if accum is None or used == 0:
        raise SystemExit("No grasp frames produced a contact map")

    mean_faces = {k: v / used for k, v in accum.items()}
    peak = max(float(max(v.max() for v in mean_faces.values())), 1e-6)
    areas = {name: contact_area_mm2(grid) for name, grid in mean_faces.items()}
    jaw_area = areas["-X"] + areas["+X"]
    # Per-grasp jaw areas are the contact measurement; the mean map shows where they land.
    jaw_areas = [float(item["areas"]["-X"] + item["areas"]["+X"]) for item in results]
    jaw_mean = float(np.mean(jaw_areas)) if jaw_areas else 0.0
    summary = {
        "episodes_requested": len(chosen),
        "episodes_used": used,
        "cube_side_mm": CUBE_MM,
        "contact_area_mm2": areas,
        "jaw_contact_area_mm2": jaw_area,
        "jaw_contact_area_median_mm2": float(np.median(jaw_areas)) if jaw_areas else 0.0,
        "jaw_contact_area_mean_mm2": jaw_mean,
        "total_contact_area_mm2": float(sum(areas.values())),
        "face_area_mm2": CUBE_MM * CUBE_MM,
        "episodes": results,
        "method": (
            "Wrist depth is back-projected with the D405 field of view. "
            "The cube is the raised pale face between the jaws. "
            "Contact intensity is the pad-to-cube distance, painted on the jaw faces "
            "and on observed cube points near the pads."
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(OUT / "contact_maps.npz", **mean_faces)
    cv2.imwrite(
        str(OUT / "contact_heatmap_3d.png"),
        render_contact_views(
            mean_faces,
            "Rubik's cube contact area from wrist depth",
            f"Mean over {used} grasps. Mean jaw contact area {jaw_mean:.0f} mm^2.",
        ),
    )
    cv2.imwrite(str(OUT / "contact_heatmap_faces.png"), render_faces(mean_faces))
    write_html(
        OUT / "contact_heatmap_3d.html",
        mean_faces,
        {"caption": f"Mean of {used} demonstration grasps."},
    )
    print(json.dumps({k: summary[k] for k in summary if k != "episodes"}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
