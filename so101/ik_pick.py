"""IK pick-and-place for a cube that can sit anywhere the overhead camera sees.

Detects the cube and bowl, maps those pixels to robot tip positions from the
recorded demonstrations, then moves the follower with the URDF IK solver.
"""

from __future__ import annotations

import argparse
import functools
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from so101.config import project_root
from so101.ik import solve_ik_position
from so101.kinematics import ee_xyz_mm

DATASET = "so101_rubiks_cube_bowl"
CALIB_PATH = Path("outputs/ik_pick_calib.npz")
DEBUG_DIR = Path("outputs/ik_pick")

GRIPPER_OPEN = 8.0
GRIPPER_CLOSE = 78.0
HOVER_Z_MM = 135.0
GRASP_Z_MM = 52.0
LIFT_Z_MM = 145.0
PLACE_Z_MM = 96.0
CARRY_Z_MM = 150.0
# The cube sits on the bowl floor, above the table grasp height.
BOWL_HOVER_Z_MM = 158.0
BOWL_GRASP_Z_MM = 78.0
BOWL_GRASP_RETRY_Z_MM = 72.0
BOWL_GRASP_LOW_Z_MM = 68.0
TABLE_PLACE_Z_MM = 70.0
# Clear table spot used by the last table pick, away from the bowl.
TABLE_DROP_XY = (286.0, -145.0)
# Episode 93 is left out of the cube fit because the strict detector marks the arm.
EXCLUDED_EPISODES = {93}
# Home tip XY, used to pull the arm back after a missed grasp.
HOME_TIP_XY = (97.9, 3.4)
RECOVER_BACK_MM = 90.0
RECOVER_MAX_SHIFT_MM = 150.0
RECOVER_MIN_FROM_TIP_MM = 40.0


def _bgr(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {img.shape}")
    return img


def _cube_candidates(frame_bgr: np.ndarray, *, close: bool, min_bins: int, max_dark: float) -> list[tuple[float, float, float]]:
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    bright = ((v >= 190) & (s <= 75)).astype(np.uint8)
    if close:
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    found: list[tuple[float, float, float]] = []
    for i in range(1, n):
        x, y, w, hgt, area = [int(t) for t in stats[i]]
        if area < 140 or area > 1600:
            continue
        if min(w, hgt) < 14 or max(w, hgt) > 72:
            continue
        if max(w, hgt) / max(1, min(w, hgt)) > 2.1:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cx < 120 or cx > 600 or cy < 4 or cy > 470:
            continue
        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(fr.shape[1], x + w + pad), min(fr.shape[0], y + hgt + pad)
        hs, ss, vs = h[y0:y1, x0:x1], s[y0:y1, x0:x1], v[y0:y1, x0:x1]
        sat = (ss > 60) & (vs > 30)
        bins = int(np.unique((hs[sat].astype(np.int32) // 15)).size) if np.any(sat) else 0
        rad = 28
        xa, xb = max(0, int(cx - rad)), min(fr.shape[1], int(cx + rad))
        ya, yb = max(0, int(cy - rad)), min(fr.shape[0], int(cy + rad))
        dark = float((v[ya:yb, xa:xb] < 70).mean())
        if bins < min_bins or dark > max_dark:
            continue
        found.append((bins * 100.0 + area, cx, cy))
    found.sort(reverse=True)
    return found


def _detect_cube_by_sticker_cluster(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Find the cube from a compact group of colored stickers on a white face."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    mask = ((sat > 55) & (val > 40) & (val < 235)).astype(np.uint8)
    mask[:, :125] = 0
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    blobs: list[tuple[float, float, int]] = []
    for i in range(1, n):
        _x, _y, w, hgt, area = [int(t) for t in stats[i]]
        if 4 <= area <= 70 and w <= 16 and hgt <= 16:
            blobs.append((float(cents[i][0]), float(cents[i][1]), area))
    used = [False] * len(blobs)
    bowl = detect_bowl(fr)
    best: tuple[float, float, float] | None = None
    for start in range(len(blobs)):
        if used[start]:
            continue
        group = [start]
        used[start] = True
        changed = True
        while changed:
            changed = False
            for j, blob in enumerate(blobs):
                if used[j]:
                    continue
                if any((blob[0] - blobs[k][0]) ** 2 + (blob[1] - blobs[k][1]) ** 2 < 22.0 ** 2 for k in group):
                    group.append(j)
                    used[j] = True
                    changed = True
        if not (2 <= len(group) <= 10):
            continue
        xs = [blobs[k][0] for k in group]
        ys = [blobs[k][1] for k in group]
        if max(xs) - min(xs) > 40 or max(ys) - min(ys) > 40:
            continue
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        if bowl is not None and (cx - bowl[0]) ** 2 + (cy - bowl[1]) ** 2 < 48.0 ** 2:
            continue
        x0, y0 = max(0, int(cx - 20)), max(0, int(cy - 20))
        x1, y1 = min(fr.shape[1], int(cx + 20)), min(fr.shape[0], int(cy + 20))
        region_s = sat[y0:y1, x0:x1]
        region_v = val[y0:y1, x0:x1]
        region_h = hue[y0:y1, x0:x1]
        white_mask = (region_v > 165) & (region_s < 90)
        white = float(white_mask.mean())
        dark = float((region_v < 70).mean())
        sticker = (region_s > 55) & (region_v > 40) & (region_v < 235)
        sat_frac = float(((region_s > 55) & (region_v > 40)).mean())
        bins = int(np.unique((region_h[sticker].astype(np.int32) // 15)).size) if np.any(sticker) else 0
        strong = int(((region_s > 90) & (region_v > 40) & (region_v < 230)).sum())
        if white < 0.16 or dark > 0.16 or bins < 2 or sat_frac > 0.45 or strong < 8:
            continue
        region_mask = white_mask | sticker
        if np.any(region_mask):
            yy, xx = np.mgrid[y0:y1, x0:x1]
            cx = float(xx[region_mask].mean())
            cy = float(yy[region_mask].mean())
        score = white * 10.0 + bins + len(group) * 0.2
        if best is None or score > best[0]:
            best = (score, cx, cy)
    return None if best is None else (best[1], best[2])


def _detect_cube_by_sticker_groups(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Find the cube from compact, strongly colored stickers on a pale face."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    orange = (hue >= 3) & (hue <= 22) & (sat > 70) & (val > 70)
    mask = ((sat > 60) & (val > 40) & (val < 235)).astype(np.uint8)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    blobs: list[tuple[float, float, int]] = []
    for i in range(1, n):
        _x, _y, w, hgt, area = [int(t) for t in stats[i]]
        if 4 <= area <= 120 and w <= 20 and hgt <= 20:
            blobs.append((float(cents[i][0]), float(cents[i][1]), area))
    used = [False] * len(blobs)
    groups: list[tuple[float, float, int]] = []
    for start in range(len(blobs)):
        if used[start]:
            continue
        group = [start]
        used[start] = True
        changed = True
        while changed:
            changed = False
            for j, blob in enumerate(blobs):
                if used[j]:
                    continue
                if any((blob[0] - blobs[k][0]) ** 2 + (blob[1] - blobs[k][1]) ** 2 < 28.0 ** 2 for k in group):
                    group.append(j)
                    used[j] = True
                    changed = True
        if len(group) < 2:
            continue
        xs = [blobs[k][0] for k in group]
        ys = [blobs[k][1] for k in group]
        if max(xs) - min(xs) > 46 or max(ys) - min(ys) > 46:
            continue
        groups.append((float(np.mean(xs)), float(np.mean(ys)), len(group)))
    bowl = detect_bowl(fr)
    best: tuple[float, float, float] | None = None
    for cx, cy, count in groups:
        if cx < 140 or cx > 610 or cy < 4 or cy > 470:
            continue
        x0, y0 = max(0, int(cx - 24)), max(0, int(cy - 24))
        x1, y1 = min(fr.shape[1], int(cx + 24)), min(fr.shape[0], int(cy + 24))
        if float(orange[y0:y1, x0:x1].mean()) > 0.12:
            continue
        region_s = sat[y0:y1, x0:x1]
        region_v = val[y0:y1, x0:x1]
        strong = (region_s > 110) & (region_v > 35) & (region_v < 240)
        if int(strong.sum()) < 8 or int(region_s.max()) < 130:
            continue
        pale = (region_v > 145) & (region_s < 80)
        if float(pale.mean()) < 0.12:
            continue
        if bowl is not None and (cx - bowl[0]) ** 2 + (cy - bowl[1]) ** 2 < 38.0 ** 2:
            continue
        stick = (region_s > 60) & (region_v > 40)
        region = pale | stick
        yy, xx = np.mgrid[y0:y1, x0:x1]
        if np.any(region):
            cx = float(xx[region].mean())
            cy = float(yy[region].mean())
        score = float(strong.sum()) + float(count)
        if best is None or score > best[0]:
            best = (score, cx, cy)
    return None if best is None else (best[1], best[2])


def _detect_cube_by_face_and_stickers(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Find a cube from a white face with saturated stickers, including near the image edge."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    _hue, sat, val = cv2.split(hsv)
    bright = ((val > 168) & (sat < 92)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    bowl = detect_bowl(fr)
    best: tuple[float, float, float] | None = None
    for i in range(1, n):
        x, y, w, hgt, area = [int(t) for t in stats[i]]
        if area < 70 or area > 1800:
            continue
        if max(w, hgt) > 70 or min(w, hgt) < 8:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cx < 120 or cx > 610:
            continue
        x0, y0 = max(0, x - 8), max(0, y - 8)
        x1, y1 = min(fr.shape[1], x + w + 8), min(fr.shape[0], y + hgt + 8)
        region_s = sat[y0:y1, x0:x1]
        region_v = val[y0:y1, x0:x1]
        strong_n = int(((region_s > 80) & (region_v > 35) & (region_v < 235)).sum())
        if strong_n < 10:
            continue
        if bowl is not None:
            dist = ((cx - bowl[0]) ** 2 + (cy - bowl[1]) ** 2) ** 0.5
            if dist < 42.0 and strong_n < 25:
                continue
        white = float(((region_v > 165) & (region_s < 95)).mean())
        if white < 0.18:
            continue
        score = float(strong_n) + white * 20.0
        if best is None or score > best[0]:
            best = (score, cx, cy)
    return None if best is None else (best[1], best[2])


def cube_edge_angle_deg(frame_bgr: np.ndarray, center: tuple[float, float]) -> float | None:
    """Return the cube edge angle in degrees, wrapped to [-45, 45]."""
    fr = _bgr(frame_bgr)
    cx, cy = int(round(center[0])), int(round(center[1]))
    x0, y0 = max(0, cx - 30), max(0, cy - 30)
    x1, y1 = min(fr.shape[1], cx + 30), min(fr.shape[0], cy + 30)
    patch = fr[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = (((hsv[:, :, 2] > 160) & (hsv[:, :, 1] < 100)) | ((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 35))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 60:
        return None
    (_rx, _ry), (w, h), angle = cv2.minAreaRect(contour)
    if w < 8 or h < 8:
        return None
    return float(((angle + 45.0) % 90.0) - 45.0)


def _detect_cube_by_faint_stickers(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Find a pale cube whose stickers are too washed out for the strong-color detectors."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    color = (sat > 16) & (val > 110) & (
        ((hue >= 18) & (hue <= 48))
        | ((hue >= 50) & (hue <= 88))
        | (hue >= 145)
        | (hue <= 14)
    )
    orange_body = (hue >= 3) & (hue <= 24) & (sat > 70) & (val > 70)
    mask = cv2.morphologyEx(color.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    best: tuple[float, float, float] | None = None
    for i in range(1, n):
        x, y, w, hgt, area = [int(t) for t in stats[i]]
        if area < 40 or w < 16 or hgt < 16 or w > 62 or hgt > 62:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cx < 120 or cx > 600 or cy < 8 or cy > 460:
            continue
        x0, y0 = max(0, x - 6), max(0, y - 6)
        x1, y1 = min(fr.shape[1], x + w + 6), min(fr.shape[0], y + hgt + 6)
        if float(orange_body[y0:y1, x0:x1].mean()) > 0.08:
            continue
        region = labels[y : y + hgt, x : x + w] == i
        hues = hue[y : y + hgt, x : x + w][region]
        bins = int(np.unique((hues.astype(np.int32) // 16)).size) if hues.size else 0
        if bins < 4:
            continue
        pale = float(((val[y0:y1, x0:x1] > 140) & (sat[y0:y1, x0:x1] < 90)).mean())
        if pale < 0.45:
            continue
        score = float(bins) * 20.0 + float(area) + 40.0 * pale
        if best is None or score > best[0]:
            best = (score, cx, cy)
    return None if best is None else (best[1], best[2])


def _white_face_fraction(frame_bgr: np.ndarray, center: tuple[float, float]) -> float:
    fr = _bgr(frame_bgr)
    cx, cy = center
    x0, y0 = max(0, int(cx - 22)), max(0, int(cy - 22))
    x1, y1 = min(fr.shape[1], int(cx + 22)), min(fr.shape[0], int(cy + 22))
    patch = fr[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 180) & (hsv[:, :, 1] < 70)).mean())


def _compact_sticker_cluster(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Return the center of a compact, multi-color sticker group on a pale face."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    mask = ((sat > 50) & (val > 40) & (val < 240)).astype(np.uint8)
    mask[:, :120] = 0
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    blobs: list[tuple[float, float, int]] = []
    for i in range(1, n):
        _x, _y, w, hgt, area = [int(t) for t in stats[i]]
        if area < 6 or area > 140 or w > 22 or hgt > 22:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cx < 210 or cx > 600 or cy < 8 or cy > 460:
            continue
        blobs.append((cx, cy, int(hue[int(cy), int(cx)])))
    used = [False] * len(blobs)
    groups: list[tuple[int, int, float, float]] = []
    for i in range(len(blobs)):
        if used[i]:
            continue
        group = [i]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j, blob in enumerate(blobs):
                if used[j]:
                    continue
                if any((blob[0] - blobs[k][0]) ** 2 + (blob[1] - blobs[k][1]) ** 2 < 26.0 ** 2 for k in group):
                    group.append(j)
                    used[j] = True
                    changed = True
        if len(group) < 3:
            continue
        xs = [blobs[k][0] for k in group]
        ys = [blobs[k][1] for k in group]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        if not (12.0 <= span_x <= 32.0 and 12.0 <= span_y <= 32.0):
            continue
        bins = len({blobs[k][2] // 16 for k in group})
        if bins < 3:
            continue
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        if _white_face_fraction(fr, (cx, cy)) < 0.35:
            continue
        groups.append((bins, len(group), cx, cy))
    if not groups:
        return None
    groups.sort(reverse=True)
    return groups[0][2], groups[0][3]


def _prefer_sticker_cluster(
    frame_bgr: np.ndarray,
    found: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Replace a bright mark that has almost no sticker color with the cube cluster."""
    if found is None:
        return None
    if _white_face_fraction(frame_bgr, found) < 0.08:
        cluster = _compact_sticker_cluster(frame_bgr)
        if cluster is not None:
            return cluster
    if _white_face_fraction(frame_bgr, found) < 0.55 or _sticker_fraction(frame_bgr, found) >= 0.15:
        return found
    cluster = _compact_sticker_cluster(frame_bgr)
    if cluster is None:
        return found
    dist = ((cluster[0] - found[0]) ** 2 + (cluster[1] - found[1]) ** 2) ** 0.5
    if dist < 40.0:
        return found
    return cluster


def _sticker_fraction(frame_bgr: np.ndarray, center: tuple[float, float]) -> float:
    fr = _bgr(frame_bgr)
    cx, cy = center
    x0, y0 = max(0, int(cx - 22)), max(0, int(cy - 22))
    x1, y1 = min(fr.shape[1], int(cx + 22)), min(fr.shape[0], int(cy + 22))
    patch = fr[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    stick = (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40) & (hsv[:, :, 2] < 235)
    return float(stick.mean())


def detect_cube(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Return the overhead pixel center of the cube, or None."""
    fr = _bgr(frame_bgr)
    # The strict bright-face detector is the most accurate on the demonstrations.
    # The faint-sticker detector is next, because washed-out live cubes miss the
    # strict check and the looser detectors often mark the gripper.
    strict = detect_cube_strict_only(fr)
    if strict is not None:
        return strict
    faint = _detect_cube_by_faint_stickers(fr)
    grouped = _detect_cube_by_sticker_groups(fr)
    faced = _detect_cube_by_face_and_stickers(fr)
    bright: list[tuple[float, tuple[float, float]]] = []
    for candidate in (grouped, faint, faced):
        if candidate is None:
            continue
        white = _white_face_fraction(fr, candidate)
        if white >= 0.55:
            bright.append((white, candidate))
    if bright:
        bright.sort(key=lambda item: item[0], reverse=True)
        return _prefer_sticker_cluster(fr, bright[0][1])
    # A faint mark on empty table has almost no sticker color. Prefer the
    # candidate whose patch actually contains the cube stickers.
    if faint is not None and _sticker_fraction(fr, faint) < 0.05:
        options: list[tuple[float, tuple[float, float]]] = []
        for candidate in (grouped, faint, faced):
            if candidate is None:
                continue
            options.append((_sticker_fraction(fr, candidate), candidate))
        if options:
            options.sort(key=lambda item: item[0], reverse=True)
            if options[0][0] >= 0.20:
                return _prefer_sticker_cluster(fr, options[0][1])
    if faint is not None:
        return _prefer_sticker_cluster(fr, faint)
    if grouped is not None:
        return _prefer_sticker_cluster(fr, grouped)
    if faced is not None:
        return _prefer_sticker_cluster(fr, faced)
    candidates = _cube_candidates(fr, close=True, min_bins=4, max_dark=0.16)
    candidates += _cube_candidates(fr, close=False, min_bins=3, max_dark=0.16)
    bowl = detect_bowl(fr)
    if candidates:
        candidates.sort(reverse=True)
        for _score, cx, cy in candidates:
            if not _patch_looks_like_cube(fr, cx, cy):
                continue
            if bowl is not None and (cx - bowl[0]) ** 2 + (cy - bowl[1]) ** 2 < 52.0 ** 2:
                hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
                x0, y0 = max(0, int(cx - 18)), max(0, int(cy - 18))
                x1, y1 = min(fr.shape[1], int(cx + 18)), min(fr.shape[0], int(cy + 18))
                region = hsv[y0:y1, x0:x1]
                strong = int(((region[:, :, 1] > 90) & (region[:, :, 2] > 40) & (region[:, :, 2] < 230)).sum())
                if strong < 8:
                    continue
            return cx, cy
    found = None
    for candidate in (
        _detect_cube_by_sticker_cluster(fr),
        _detect_cube_by_white_square(fr),
        _detect_cube_by_white_face(fr),
        _detect_cube_by_template(fr),
    ):
        if candidate is None:
            continue
        if bowl is not None and (candidate[0] - bowl[0]) ** 2 + (candidate[1] - bowl[1]) ** 2 < 36.0 ** 2:
            continue
        found = candidate
        break
    if found is None:
        stickers = _detect_cube_by_stickers(fr)
        if stickers is not None and _patch_looks_like_cube(fr, stickers[0], stickers[1]):
            hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
            sx, sy = stickers
            x0, y0 = max(0, int(sx - 18)), max(0, int(sy - 18))
            x1, y1 = min(fr.shape[1], int(sx + 18)), min(fr.shape[0], int(sy + 18))
            region = hsv[y0:y1, x0:x1]
            strong = int(((region[:, :, 1] > 90) & (region[:, :, 2] > 40) & (region[:, :, 2] < 230)).sum())
            near_bowl = bowl is not None and (sx - bowl[0]) ** 2 + (sy - bowl[1]) ** 2 < 36.0 ** 2
            if strong >= 8 and not near_bowl:
                found = stickers
    return found


def _detect_cube_by_white_square(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Find a face-up cube as a compact white square on the table."""
    fr = _bgr(frame_bgr)
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bowl = detect_bowl(fr)
    best: tuple[float, float, float] | None = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 280 or area > 1500:
            continue
        x, y, w, hgt = cv2.boundingRect(contour)
        if w < 18 or hgt < 18 or w > 62 or hgt > 62:
            continue
        if max(w, hgt) / max(1, min(w, hgt)) > 1.7:
            continue
        cx, cy = x + w / 2.0, y + hgt / 2.0
        if cx < 140 or cx > 600 or cy < 20 or cy > 460:
            continue
        if bowl is not None and (cx - bowl[0]) ** 2 + (cy - bowl[1]) ** 2 < 70.0 ** 2:
            continue
        patch = hsv[y : y + hgt, x : x + w]
        if patch.size == 0:
            continue
        white = float(((patch[:, :, 2] > 170) & (patch[:, :, 1] < 80)).mean())
        if white < 0.45:
            continue
        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(fr.shape[1], x + w + pad), min(fr.shape[0], y + hgt + pad)
        around = gray[y0:y1, x0:x1]
        contrast = float(gray[y : y + hgt, x : x + w].mean() - around.mean())
        if contrast < 4.0:
            continue
        score = white * 10.0 + contrast
        if best is None or score > best[0]:
            best = (score, float(cx), float(cy))
    return None if best is None else (best[1], best[2])


def _detect_cube_by_white_face(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Find a bright cube face, including when glare merges weaker thresholds."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    bright = ((v >= 220) & (s <= 65)).astype(np.uint8)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    bowl = detect_bowl(fr)
    best: tuple[float, float, float] | None = None
    for i in range(1, n):
        x, y, w, hgt, area = [int(t) for t in stats[i]]
        if area < 50 or area > 900:
            continue
        if max(w, hgt) > 55 or min(w, hgt) < 8:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cx < 140 or cx > 600 or cy < 8 or cy > 470:
            continue
        if bowl is not None and (cx - bowl[0]) ** 2 + (cy - bowl[1]) ** 2 < 58.0 ** 2:
            continue
        # Search a small neighborhood so a partial face still covers the stickers.
        local_best = None
        for dx, dy in ((0, 0), (8, 8), (-8, 8), (8, -8), (-8, -8), (0, 12), (12, 0), (12, 14), (0, 18), (14, 8)):
            px, py = cx + dx, cy + dy
            x0, y0 = max(0, int(px - 22)), max(0, int(py - 22))
            x1, y1 = min(fr.shape[1], int(px + 22)), min(fr.shape[0], int(py + 22))
            sat = (s[y0:y1, x0:x1] > 50) & (v[y0:y1, x0:x1] > 30) & (v[y0:y1, x0:x1] < 240)
            sat_n = int(sat.sum())
            if sat_n < 12 or sat_n > 140:
                continue
            bins = int(np.unique((h[y0:y1, x0:x1][sat].astype(np.int32) // 15)).size)
            dark = float((v[y0:y1, x0:x1] < 70).mean())
            white = float(((v[y0:y1, x0:x1] > 175) & (s[y0:y1, x0:x1] < 85)).mean())
            if bins < 3 or dark > 0.18 or white < 0.18:
                continue
            score = float(bins * 20 + sat_n)
            if local_best is None or score > local_best[0]:
                local_best = (score, px, py)
        if local_best is None:
            continue
        if best is None or local_best[0] > best[0]:
            best = local_best
    return None if best is None else (best[1], best[2])


def _detect_cube_by_stickers(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Find a rotated cube from its colored stickers and nearby white face."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sat = ((s > 65) & (v > 35) & (v < 235)).astype(np.uint8)
    sat[:, :130] = 0
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(sat, 8)
    blobs: list[tuple[float, float, int]] = []
    for i in range(1, n):
        x, y, w, hgt, area = [int(t) for t in stats[i]]
        if 3 <= area <= 90 and w <= 18 and hgt <= 18:
            blobs.append((float(cents[i][0]), float(cents[i][1]), area))
    used = [False] * len(blobs)
    best: tuple[float, float, float] | None = None
    for start in range(len(blobs)):
        if used[start]:
            continue
        group = [start]
        used[start] = True
        changed = True
        while changed:
            changed = False
            for j, blob in enumerate(blobs):
                if used[j]:
                    continue
                if any((blob[0] - blobs[k][0]) ** 2 + (blob[1] - blobs[k][1]) ** 2 < 26.0 ** 2 for k in group):
                    group.append(j)
                    used[j] = True
                    changed = True
        if len(group) < 2:
            continue
        cx = float(np.mean([blobs[k][0] for k in group]))
        cy = float(np.mean([blobs[k][1] for k in group]))
        span_x = max(blobs[k][0] for k in group) - min(blobs[k][0] for k in group)
        span_y = max(blobs[k][1] for k in group) - min(blobs[k][1] for k in group)
        if span_x > 55 or span_y > 55:
            continue
        x0, y0 = max(0, int(cx - 18)), max(0, int(cy - 18))
        x1, y1 = min(fr.shape[1], int(cx + 18)), min(fr.shape[0], int(cy + 18))
        white = float(((v[y0:y1, x0:x1] > 165) & (s[y0:y1, x0:x1] < 90)).mean())
        dark = float((v[y0:y1, x0:x1] < 70).mean())
        if white < 0.08 or dark > 0.22:
            continue
        score = float(len(group)) + white
        if best is None or score > best[0]:
            best = (score, cx, cy)
    return None if best is None else (best[1], best[2])


@functools.lru_cache(maxsize=1)
def _cube_templates() -> list[np.ndarray]:
    root = project_root() / "data" / "datasets" / DATASET / "episodes"
    templates: list[np.ndarray] = []
    for i in (0, 1, 2, 4, 7, 13, 17, 25, 50, 55, 57):
        path = root / f"{i:06d}" / "overhead.mp4"
        if not path.is_file():
            continue
        cap = cv2.VideoCapture(str(path))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        found = detect_cube_strict_only(fr)
        if found is None:
            continue
        cx, cy = int(found[0]), int(found[1])
        if 22 <= cx <= fr.shape[1] - 22 and 22 <= cy <= fr.shape[0] - 22:
            templates.append(fr[cy - 18 : cy + 18, cx - 18 : cx + 18].copy())
    return templates


def detect_cube_strict_only(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Bright-face detector without the template fallback."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    bright = ((v >= 190) & (s <= 75)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    best: tuple[float, float, float] | None = None
    for i in range(1, n):
        x, y, w, hgt, area = [int(t) for t in stats[i]]
        if area < 180 or area > 1400:
            continue
        if min(w, hgt) < 16 or max(w, hgt) > 68:
            continue
        if max(w, hgt) / max(1, min(w, hgt)) > 1.9:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cx < 120 or cx > 600:
            continue
        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(fr.shape[1], x + w + pad), min(fr.shape[0], y + hgt + pad)
        hs, ss, vs = h[y0:y1, x0:x1], s[y0:y1, x0:x1], v[y0:y1, x0:x1]
        sat = (ss > 60) & (vs > 30)
        bins = int(np.unique((hs[sat].astype(np.int32) // 15)).size) if np.any(sat) else 0
        rad = 28
        xa, xb = max(0, int(cx - rad)), min(fr.shape[1], int(cx + rad))
        ya, yb = max(0, int(cy - rad)), min(fr.shape[0], int(cy + rad))
        dark = float((v[ya:yb, xa:xb] < 70).mean())
        if bins < 4 or dark > 0.16:
            continue
        score = bins * 100.0 + area
        if best is None or score > best[0]:
            best = (score, cx, cy)
    return None if best is None else (best[1], best[2])


def _patch_looks_like_cube(frame_bgr: np.ndarray, cx: float, cy: float) -> bool:
    fr = frame_bgr
    x, y = int(round(cx)), int(round(cy))
    x0, y0 = max(0, x - 20), max(0, y - 20)
    x1, y1 = min(fr.shape[1], x + 20), min(fr.shape[0], y + 20)
    patch = fr[y0:y1, x0:x1]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    white = float(((v > 165) & (s < 90)).mean())
    sat = (s > 50) & (v > 30) & (v < 240)
    bins = int(np.unique((h[sat].astype(np.int32) // 15)).size) if np.any(sat) else 0
    full = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    rad = 42
    xa, xb = max(0, x - rad), min(fr.shape[1], x + rad)
    ya, yb = max(0, y - rad), min(fr.shape[0], y + rad)
    nh = full[ya:yb, xa:xb]
    bowl = float(((nh[:, :, 1] < 45) & (nh[:, :, 2] > 145)).mean())
    dark = float((nh[:, :, 2] < 70).mean())
    if dark > 0.24:
        return False
    if bowl > 0.78:
        return False
    if white < 0.08 or bins < 3 or float(sat.mean()) < 0.025:
        return False
    return True


def _detect_cube_by_template(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    templates = _cube_templates()
    if not templates:
        return None
    peaks: list[tuple[float, float, float]] = []
    for tmpl in templates:
        if tmpl.shape[0] < 30 or tmpl.shape[1] < 30:
            continue
        res = cv2.matchTemplate(frame_bgr, tmpl, cv2.TM_CCOEFF_NORMED)
        res[:, :90] = -1
        flat = res.copy()
        for _ in range(4):
            _, maxv, _, maxloc = cv2.minMaxLoc(flat)
            if maxv < 0.70:
                break
            peaks.append((float(maxv), maxloc[0] + tmpl.shape[1] / 2.0, maxloc[1] + tmpl.shape[0] / 2.0))
            flat[max(0, maxloc[1] - 12) : maxloc[1] + 12, max(0, maxloc[0] - 12) : maxloc[0] + 12] = -1
    peaks.sort(reverse=True)
    for score, cx, cy in peaks[:24]:
        if score < 0.72:
            continue
        if _patch_looks_like_cube(frame_bgr, cx, cy):
            return float(cx), float(cy)
    return None


def _bowl_from_region(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Estimate the bowl center from its bright interior, including a clipped rim."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 145)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    best: tuple[float, float, float] | None = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, hgt = [int(v) for v in stats[i][:4]]
        if area < 1200 or area > 14000:
            continue
        if w < 70 or w > 150 or hgt < 30 or hgt > 150:
            continue
        cx = float(cents[i][0])
        cy = float(cents[i][1])
        if y <= 2:
            cy = float(y + hgt) - 0.5 * float(w)
        if cx < 80 or cx > 600 or cy < 8 or cy > 450:
            continue
        score = float(area)
        if best is None or score > best[0]:
            best = (score, cx, cy)
    return None if best is None else (best[1], best[2])


def detect_bowl(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Return the overhead pixel center of the bowl, or None."""
    fr = _bgr(frame_bgr)
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=60,
        param1=80,
        param2=28,
        minRadius=40,
        maxRadius=110,
    )
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    good: list[tuple[float, float, float, float, float]] = []
    if circles is not None:
        for c in circles[0]:
            x, y, r = [float(v) for v in c]
            if x < 80 or x > 600 or y < 18 or y > 450:
                continue
            xa, xb = max(0, int(x - r * 0.4)), min(fr.shape[1], int(x + r * 0.4))
            ya, yb = max(0, int(y - r * 0.4)), min(fr.shape[0], int(y + r * 0.4))
            patch = hsv[ya:yb, xa:xb]
            if patch.size == 0:
                continue
            sat = float(patch[:, :, 1].mean())
            val = float(patch[:, :, 2].mean())
            if sat < 55 and val > 130:
                good.append((x, y, r, sat, val))
    region = _bowl_from_region(fr)
    if good:
        sized = [c for c in good if 46.0 <= c[2] <= 72.0]
        pool = sized or good
        pool.sort(key=lambda c: -(c[4] - 0.6 * c[3] - 0.15 * abs(c[2] - 58.0)))
        chosen = pool[0]
        if region is None or (chosen[0] - region[0]) ** 2 + (chosen[1] - region[1]) ** 2 < 80.0 ** 2:
            return chosen[0], chosen[1]
    return region


def recover_view_xy(
    gx: float,
    gy: float,
    home_xy: tuple[float, float] = HOME_TIP_XY,
    distance_mm: float = RECOVER_BACK_MM,
) -> tuple[float, float]:
    """Return a point pulled back from the grasp toward the home tip."""
    dx = float(home_xy[0]) - float(gx)
    dy = float(home_xy[1]) - float(gy)
    dist = float((dx * dx + dy * dy) ** 0.5)
    if dist <= float(distance_mm) or dist < 1e-6:
        return float(home_xy[0]), float(home_xy[1])
    scale = float(distance_mm) / dist
    return float(gx) + dx * scale, float(gy) + dy * scale


def recovery_detection_ok(
    pixel: tuple[float, float],
    coef: np.ndarray,
    previous_xy: tuple[float, float],
    retracted_xy: tuple[float, float],
    *,
    max_shift_mm: float = RECOVER_MAX_SHIFT_MM,
    min_from_tip_mm: float = RECOVER_MIN_FROM_TIP_MM,
) -> bool:
    """Keep a recovered cube mark that is near the last grasp and off the gripper."""
    mapped = pixel_to_xy(pixel, coef)
    shift = float(
        ((mapped[0] - float(previous_xy[0])) ** 2 + (mapped[1] - float(previous_xy[1])) ** 2) ** 0.5
    )
    from_tip = float(
        ((mapped[0] - float(retracted_xy[0])) ** 2 + (mapped[1] - float(retracted_xy[1])) ** 2) ** 0.5
    )
    return shift <= float(max_shift_mm) and from_tip >= float(min_from_tip_mm)


def pixel_to_xy(pixel: tuple[float, float], coef: np.ndarray) -> tuple[float, float]:
    u, v = float(pixel[0]), float(pixel[1])
    xy = np.array([u, v, 1.0], dtype=np.float64) @ np.asarray(coef, dtype=np.float64)
    return float(xy[0]), float(xy[1])


def _read_first_bgr(episode: int) -> np.ndarray:
    path = project_root() / "data" / "datasets" / DATASET / "episodes" / f"{episode:06d}" / "overhead.mp4"
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read {path}")
    return frame


def _grasp_tip(episode: int) -> np.ndarray | None:
    root = project_root() / "data" / "datasets" / DATASET / "episodes" / f"{episode:06d}"
    ee = np.load(root / "ee_xyz.npy")
    grip = np.load(root / "state.npy")[:, 5]
    seen_open = False
    grasp = None
    for k, value in enumerate(grip):
        if value < 25:
            seen_open = True
        if seen_open and value >= 65:
            grasp = k
            break
    if grasp is None:
        return None
    a, b = max(0, grasp - 12), min(len(ee), grasp + 8)
    kk = a + int(np.argmin(ee[a:b, 2]))
    return np.asarray(ee[kk], dtype=np.float64)


def _place_tip(episode: int) -> np.ndarray | None:
    root = project_root() / "data" / "datasets" / DATASET / "episodes" / f"{episode:06d}"
    ee = np.load(root / "ee_xyz.npy")
    grip = np.load(root / "state.npy")[:, 5]
    held_at = None
    place = None
    for k in range(1, len(grip)):
        if grip[k] >= 60 and held_at is None:
            held_at = k
        if held_at is not None and k > held_at + 20 and grip[k] < 45 and grip[k - 1] >= 45:
            place = k
            break
    if place is None:
        return None
    k = max(0, place - 3)
    if not (95.0 <= float(ee[k, 2]) <= 165.0):
        return None
    return np.asarray(ee[k], dtype=np.float64)


def _fit_affine(pixels: np.ndarray, xy: np.ndarray, max_err: float) -> np.ndarray:
    design = np.concatenate([pixels, np.ones((len(pixels), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(design, xy, rcond=None)
    err = np.linalg.norm(design @ coef - xy, axis=1)
    keep = err < max_err
    if int(keep.sum()) >= 8:
        coef, *_ = np.linalg.lstsq(design[keep], xy[keep], rcond=None)
    return np.asarray(coef, dtype=np.float64)


def fit_calibration(path: Path | None = None) -> dict[str, np.ndarray]:
    """Fit overhead pixel to tip XY from the cube demonstrations.

    The cube map uses the grasp tip, which assumes the demonstrations close on
    the cube from a consistent tip position relative to the cube center.
    The bowl map uses the release tip, so the place offset is already in that fit.
    """
    cube_px: list[list[float]] = []
    cube_xy: list[list[float]] = []
    bowl_px: list[list[float]] = []
    bowl_xy: list[list[float]] = []
    episode_root = project_root() / "data" / "datasets" / DATASET / "episodes"
    episode_ids = sorted(int(path.name) for path in episode_root.iterdir() if path.is_dir() and path.name.isdigit())
    for i in episode_ids:
        frame = _read_first_bgr(i)
        cube = detect_cube_strict_only(frame)
        grasp = _grasp_tip(i)
        if cube is not None and grasp is not None and i not in EXCLUDED_EPISODES:
            cube_px.append([cube[0], cube[1]])
            cube_xy.append([float(grasp[0]), float(grasp[1])])
        bowl = detect_bowl(frame)
        place = _place_tip(i)
        if bowl is not None and place is not None:
            bowl_px.append([bowl[0], bowl[1]])
            bowl_xy.append([float(place[0]), float(place[1])])
    if len(cube_px) < 8 or len(bowl_px) < 8:
        raise RuntimeError(f"not enough calibration samples: cube={len(cube_px)} bowl={len(bowl_px)}")
    cube_coef = _fit_affine(np.asarray(cube_px), np.asarray(cube_xy), 28.0)
    bowl_coef = _fit_affine(np.asarray(bowl_px), np.asarray(bowl_xy), 35.0)
    out = path or (project_root() / CALIB_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, cube_coef=cube_coef, bowl_coef=bowl_coef, n_cube=len(cube_px), n_bowl=len(bowl_px))
    return {"cube_coef": cube_coef, "bowl_coef": bowl_coef}


def load_calibration(path: Path | None = None) -> dict[str, np.ndarray]:
    target = path or (project_root() / CALIB_PATH)
    if not target.is_file():
        return fit_calibration(target)
    data = np.load(target)
    return {"cube_coef": data["cube_coef"], "bowl_coef": data["bowl_coef"]}


def _joints_usable(q: np.ndarray) -> bool:
    pan, lift, elbow, wrist = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1)[:4]]
    return (
        -120.0 <= pan <= 120.0
        and -125.0 <= lift <= 95.0
        and -85.0 <= elbow <= 120.0
        and -40.0 <= wrist <= 125.0
    )


def _solve_from_seed(
    target: np.ndarray,
    seed: np.ndarray,
    gripper: float,
    max_rounds: int,
) -> tuple[np.ndarray, float]:
    q = np.asarray(seed, dtype=np.float64).reshape(-1)[:6].copy()
    q[5] = float(gripper)
    err = float("inf")
    for _ in range(max_rounds):
        q_next, err = solve_ik_position(
            target,
            q,
            n_iter=10,
            damping=1.2,
            max_step_deg=2.5,
            pos_tol_mm=1.5,
        )
        q = np.asarray(q_next, dtype=np.float64).reshape(-1)[:6]
        q[5] = float(gripper)
        if err < 2.5:
            break
    q[5] = float(gripper)
    tip = np.asarray(ee_xyz_mm(q), dtype=np.float64)
    err = float(np.linalg.norm(target - tip))
    return q.astype(np.float32), err


def solve_to_target(
    target_xyz_mm: tuple[float, float, float] | np.ndarray,
    q_seed_deg: np.ndarray,
    *,
    gripper: float,
    max_rounds: int = 40,
    roll: float | None = None,
) -> tuple[np.ndarray, float]:
    """Iterate the position IK solver until the tip is near the target."""
    seed = np.asarray(q_seed_deg, dtype=np.float64).reshape(-1)[:6].copy()
    if roll is not None:
        seed[4] = float(np.clip(roll, -50.0, 50.0))
    target = np.asarray(target_xyz_mm, dtype=np.float64).reshape(3)
    seeds = [
        seed,
        np.array([-2.7, -70.0, 30.0, 40.0, float(seed[4]), float(gripper)]),
        np.array([-2.7, -40.0, 45.0, 50.0, float(seed[4]), float(gripper)]),
        np.array([10.0, -20.0, 20.0, 20.0, float(seed[4]), float(gripper)]),
        np.array([-10.0, 10.0, 10.0, 0.0, float(seed[4]), float(gripper)]),
        np.array([20.0, -90.0, 40.0, 80.0, float(seed[4]), float(gripper)]),
    ]
    candidates: list[tuple[np.ndarray, float]] = []
    for start in seeds:
        q, err = _solve_from_seed(target, start, gripper, max_rounds)
        if _joints_usable(q):
            candidates.append((q, err))
    best = None
    if candidates:
        best = min(
            candidates,
            key=lambda item: (
                item[1] >= 8.0,
                item[1] + 0.02 * float(np.linalg.norm(item[0][:4] - seed[:4])),
            ),
        )
    if best is None:
        q, err = _solve_from_seed(target, seed, gripper, max_rounds)
        if roll is not None:
            q[4] = float(seed[4])
        return q, max(err, 99.0)
    q, err = best
    if roll is not None:
        q = np.asarray(q, dtype=np.float32).copy()
        q[4] = float(seed[4])
        q, err = _solve_from_seed(target, q, gripper, max_rounds)
        q[4] = float(seed[4])
    return q, err


def detect_cube_in_bowl(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """Return the overhead pixel of a cube sitting inside the bowl, or None."""
    fr = _bgr(frame_bgr)
    bowl = detect_bowl(fr)
    if bowl is None:
        return None
    bx, by = float(bowl[0]), float(bowl[1])

    def near_bowl(pt: tuple[float, float] | None, radius: float = 62.0) -> bool:
        return pt is not None and (float(pt[0]) - bx) ** 2 + (float(pt[1]) - by) ** 2 < radius ** 2

    faint = _detect_cube_by_faint_stickers(fr)
    if near_bowl(faint):
        return faint

    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    mask = ((sat > 42) & (val > 70) & (val < 245)).astype(np.uint8)
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    blobs: list[tuple[float, float]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        hgt = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 6 or area > 90 or w > 18 or hgt > 18:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if (cx - bx) ** 2 + (cy - by) ** 2 > 54.0 ** 2:
            continue
        blobs.append((cx, cy))
    best: tuple[float, float, float] | None = None
    for i, (sx, sy) in enumerate(blobs):
        group = [(sx, sy)]
        for j, (ox, oy) in enumerate(blobs):
            if i == j:
                continue
            if (ox - sx) ** 2 + (oy - sy) ** 2 < 28.0 ** 2:
                group.append((ox, oy))
        if len(group) < 2:
            continue
        cx = float(np.mean([p[0] for p in group]))
        cy = float(np.mean([p[1] for p in group]))
        span_x = max(p[0] for p in group) - min(p[0] for p in group)
        span_y = max(p[1] for p in group) - min(p[1] for p in group)
        if span_x > 42 or span_y > 42:
            continue
        x0, y0 = max(0, int(cx - 18)), max(0, int(cy - 18))
        x1, y1 = min(fr.shape[1], int(cx + 18)), min(fr.shape[0], int(cy + 18))
        patch_h, patch_s, patch_v = hue[y0:y1, x0:x1], sat[y0:y1, x0:x1], val[y0:y1, x0:x1]
        stick = (patch_s > 45) & (patch_v > 50)
        bins = int(np.unique((patch_h[stick].astype(np.int32) // 16)).size) if np.any(stick) else 0
        white = float(((patch_v > 160) & (patch_s < 90)).mean())
        if bins < 2 or white < 0.18:
            continue
        score = float(bins) * 8.0 + white * 10.0 + float(len(group))
        if best is None or score > best[0]:
            best = (score, cx, cy)
    if best is not None:
        return best[1], best[2]

    found = detect_cube(fr)
    if near_bowl(found, 58.0):
        return found
    return None


def plan_unbowl(
    frame_bgr: np.ndarray,
    calib: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    calib = calib or load_calibration()
    cube = detect_cube_in_bowl(frame_bgr)
    bowl = detect_bowl(frame_bgr)
    if bowl is None:
        raise RuntimeError("bowl not found in the overhead image")
    if cube is None:
        raise RuntimeError("cube not found inside the bowl")
    grasp_xy = pixel_to_xy(cube, calib["cube_coef"])
    return {
        "cube_px": cube,
        "bowl_px": bowl,
        "grasp_xy": grasp_xy,
        "place_xy": TABLE_DROP_XY,
        "cube_angle": cube_edge_angle_deg(frame_bgr, cube),
    }


def plan_pick_place(
    frame_bgr: np.ndarray,
    calib: dict[str, np.ndarray] | None = None,
    cube_px: tuple[float, float] | None = None,
) -> dict[str, Any]:
    calib = calib or load_calibration()
    cube = detect_cube(frame_bgr) if cube_px is None else cube_px
    bowl = detect_bowl(frame_bgr)
    if cube is None:
        raise RuntimeError("cube not found in the overhead image")
    if bowl is None:
        raise RuntimeError("bowl not found in the overhead image")
    grasp_xy = pixel_to_xy(cube, calib["cube_coef"])
    place_xy = pixel_to_xy(bowl, calib["bowl_coef"])
    return {
        "cube_px": cube,
        "bowl_px": bowl,
        "grasp_xy": grasp_xy,
        "place_xy": place_xy,
        "cube_angle": cube_edge_angle_deg(frame_bgr, cube),
    }


def _send(follower: Any, qpos: np.ndarray) -> None:
    from so101.hardware import action_dict_from_qpos

    follower.send_action(action_dict_from_qpos(np.asarray(qpos, dtype=np.float32)))


def _move_joints(
    follower: Any,
    target: np.ndarray,
    *,
    steps: int = 28,
    dt: float = 0.04,
    sleep: Any = time.sleep,
) -> None:
    from so101.hardware import read_follower_qpos

    current = read_follower_qpos(follower)
    target = np.asarray(target, dtype=np.float32).reshape(-1)[:6]
    steps = max(1, int(steps))
    for i in range(1, steps + 1):
        alpha = i / steps
        q = (1.0 - alpha) * current + alpha * target
        _send(follower, q)
        if dt > 0:
            sleep(dt)


def _move_tip(
    follower: Any,
    xyz: tuple[float, float, float],
    gripper: float,
    *,
    label: str,
    roll: float | None = None,
) -> np.ndarray:
    from so101.hardware import read_follower_qpos

    seed = read_follower_qpos(follower)
    seed[5] = float(gripper)
    q, err = solve_to_target(xyz, seed, gripper=gripper, roll=roll)
    print(
        f"[ik-pick] {label} target=({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) "
        f"err={err:.1f} mm q={np.round(q, 1).tolist()}",
        flush=True,
    )
    if err > 18.0:
        raise RuntimeError(f"IK could not reach {label}: error {err:.1f} mm")
    _move_joints(follower, q, steps=32 if label.startswith("hover") or label.startswith("carry") else 24)
    return q


def _wrist_cube_pose(frame_bgr: np.ndarray) -> tuple[float, float, float, float] | None:
    """Return cube center, width, and height in the wrist image, or None."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    orange = (hue >= 5) & (hue <= 26) & (sat > 55) & (val > 70)
    strong = (sat >= 135) & (val > 40) & (val < 250) & ~orange
    strong[:70] = False
    mask = cv2.dilate(strong.astype(np.uint8), np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _cents = cv2.connectedComponentsWithStats(mask, 8)
    gap = _finger_gap_x(fr)
    best: tuple[float, float, float, float, float] | None = None
    for i in range(1, n):
        x, y, w, hgt, area = [int(t) for t in stats[i]]
        if area < 24 or w < 12 or hgt < 10 or w > 260 or hgt > 190:
            continue
        if x <= 2 or x + w >= fr.shape[1] - 2:
            continue
        region = labels[y : y + hgt, x : x + w] == i
        sticker = region & strong[y : y + hgt, x : x + w]
        strong_n = int(sticker.sum())
        if strong_n < 18:
            continue
        hues = hue[y : y + hgt, x : x + w][sticker]
        bins = int(np.unique((hues.astype(np.int32) // 12)).size) if hues.size else 0
        if bins < 2:
            continue
        yy, xx = np.mgrid[y : y + hgt, x : x + w]
        cx = float(xx[sticker].mean())
        cy = float(yy[sticker].mean())
        if cy < 200 or cx < 24 or cx > fr.shape[1] - 24:
            continue
        if abs(cx - gap) > 320.0:
            continue
        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(fr.shape[1], x + w + pad), min(fr.shape[0], y + hgt + pad)
        pale = (val[y0:y1, x0:x1] > 165) & (sat[y0:y1, x0:x1] < 90)
        pale_frac = float(pale.mean()) if pale.size else 0.0
        # At grasp height the white faces are dimmer, so a multicolor cube
        # beside the fingers is kept even when the pale fraction is low.
        pale_needed = 0.06 if bins >= 3 and abs(cx - gap) < 160.0 else 0.12
        if pale_frac < pale_needed:
            continue
        score = float(strong_n) + 30.0 * bins + 80.0 * pale_frac - 1.5 * abs(cx - gap)
        if best is None or score > best[0]:
            best = (score, cx, cy, float(w), float(hgt))
    return None if best is None else (best[1], best[2], best[3], best[4])


def _finger_gap_x(frame_bgr: np.ndarray) -> float:
    """Return the midpoint between the inner finger edges."""
    fr = _bgr(frame_bgr)
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    dark = ((hsv[:, :, 2] < 70) & (hsv[:, :, 1] < 120)).astype(np.uint8)
    dark[:240] = 0
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
    left = None
    right = None
    mid = fr.shape[1] / 2.0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 700 or area > 6500:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        cx = float(cents[i][0])
        cy = float(cents[i][1])
        if cy < 300 or w > 160:
            continue
        if cx < mid and (left is None or area > left[0]):
            left = (area, x + w)
        if cx >= mid and x > mid - 30 and (right is None or area > right[0]):
            right = (area, x)
    if left is None or right is None:
        return 352.0
    gap = 0.5 * (float(left[1]) + float(right[1]))
    if gap < 250.0 or gap > 450.0:
        return 352.0
    return gap


def _jaw_lateral_xy(qpos: np.ndarray) -> np.ndarray:
    q = np.asarray(qpos, dtype=np.float64).reshape(-1)[:6]
    tip = np.asarray(ee_xyz_mm(q)[:2], dtype=np.float64)
    moved = q.copy()
    moved[1] += 2.0
    forward = np.asarray(ee_xyz_mm(moved)[:2], dtype=np.float64) - tip
    norm = float(np.linalg.norm(forward))
    if norm < 1e-3:
        forward = tip / max(float(np.linalg.norm(tip)), 1e-3)
    else:
        forward = forward / norm
    return np.array([-forward[1], forward[0]], dtype=np.float64)


def wrist_cube_yaw_deg(frame_bgr: np.ndarray) -> float | None:
    """Return the cube edge angle in the wrist image, folded to [-45, 45]."""
    pose = _wrist_cube_pose(frame_bgr)
    if pose is None:
        return None
    fr = _bgr(frame_bgr)
    cx, cy, width, height = pose
    rad = float(np.clip(max(width, height) * 0.9, 42.0, 80.0))
    x0, y0 = max(0, int(cx - rad)), max(0, int(cy - rad))
    x1, y1 = min(fr.shape[1], int(cx + rad)), min(fr.shape[0], int(cy + rad))
    crop = fr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=18, minLineLength=16, maxLineGap=6)
    if lines is None or len(lines) < 6:
        return None
    weights: list[float] = []
    folded: list[float] = []
    for line in lines[:, 0]:
        x1l, y1l, x2l, y2l = [float(v) for v in line]
        length = float(np.hypot(x2l - x1l, y2l - y1l))
        if length < 16.0:
            continue
        ang = float(np.degrees(np.arctan2(y2l - y1l, x2l - x1l)))
        weights.append(length)
        folded.append(float(((ang + 45.0) % 90.0) - 45.0))
    if len(folded) < 6:
        return None

    def _diff(a: float, b: float) -> float:
        delta = abs(a - b) % 90.0
        return min(delta, 90.0 - delta)

    best: tuple[float, float, list[tuple[float, float]]] | None = None
    for seed in folded:
        near = [(weight, ang) for weight, ang in zip(weights, folded) if _diff(ang, seed) <= 10.0]
        score = float(sum(weight for weight, _ang in near))
        if best is None or score > best[0]:
            best = (score, seed, near)
    if best is None:
        return None
    score, seed, near = best
    if score < 0.45 * float(sum(weights)):
        return None
    acc = 0.0
    wsum = 0.0
    for weight, ang in near:
        delta = ang - seed
        if delta > 45.0:
            delta -= 90.0
        if delta < -45.0:
            delta += 90.0
        acc += weight * (seed + delta)
        wsum += weight
    mean = acc / max(wsum, 1e-6)
    return float(((mean + 45.0) % 90.0) - 45.0)


def _wrist_cube_error(frame: np.ndarray, *, close: bool) -> tuple[float, float, float] | None:
    pose = _wrist_cube_pose(frame)
    if pose is None:
        return None
    cx, cy, width, height = pose
    gap = _finger_gap_x(frame)
    span = float(np.clip(max(width, height, 24.0), 28.0, 120.0))
    mm_per_px = 57.0 / span
    # Sideways error centers the cube between the fingers. A forward target is
    # not used here, because the cube sits lower in the wrist image than the
    # old demonstration row and a large forward move walks the jaws off it.
    _ = close
    return (cx - gap) * mm_per_px, 0.0, mm_per_px


def _center_grasp_from_wrist(
    follower: Any,
    xyz: tuple[float, float, float],
    roll: float,
    *,
    close: bool,
    gripper: float = GRIPPER_OPEN,
) -> tuple[float, float, float]:
    """Shift the tip so the cube sits between the fingers, as in the demonstrations."""
    from so101.hardware import read_follower_qpos

    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    lateral_gain = -1.0
    probed = False
    for _ in range(5):
        frame = _camera_bgr(follower, "wrist")
        err = _wrist_cube_error(frame, close=close)
        if err is None:
            print("[ik-pick] wrist cube not visible for centering", flush=True)
            break
        err_x, err_y, scale = err
        print(
            f"[ik-pick] wrist center err=({err_x:.1f}, {err_y:.1f}) mm scale={scale:.2f} close={int(close)}",
            flush=True,
        )
        if abs(err_x) < 3.5:
            break
        q = read_follower_qpos(follower)
        lateral = _jaw_lateral_xy(q)
        if not probed:
            probe = 8.0
            _move_tip(
                follower,
                (x + float(lateral[0]) * probe, y + float(lateral[1]) * probe, z),
                gripper,
                label="wrist probe",
                roll=roll,
            )
            after = _wrist_cube_error(_camera_bgr(follower, "wrist"), close=close)
            _move_tip(follower, (x, y, z), gripper, label="wrist probe back", roll=roll)
            if after is not None and abs(after[0] - err_x) > 0.6:
                deriv = (after[0] - err_x) / probe
                lateral_gain = -1.0 / deriv if abs(deriv) > 1e-3 else -1.0
                lateral_gain = float(np.clip(lateral_gain, -2.5, 2.5))
            probed = True
        step_l = float(np.clip(lateral_gain * err_x, -16.0, 16.0))
        x += float(lateral[0]) * step_l
        y += float(lateral[1]) * step_l
        _move_tip(follower, (x, y, z), gripper, label="wrist center", roll=roll)
        nxt = _wrist_cube_error(_camera_bgr(follower, "wrist"), close=close)
        if nxt is not None and abs(nxt[0]) > abs(err_x) + 2.0:
            lateral_gain *= -1.0
            x -= float(lateral[0]) * step_l
            y -= float(lateral[1]) * step_l
            _move_tip(follower, (x, y, z), gripper, label="wrist center undo", roll=roll)
    return x, y, z


def _align_grasp_yaw(
    follower: Any,
    xyz: tuple[float, float, float],
    roll: float,
) -> float:
    """Rotate the wrist so the cube faces line up with the fingers."""
    yaw = wrist_cube_yaw_deg(_camera_bgr(follower, "wrist"))
    print(f"[ik-pick] wrist cube yaw={yaw}", flush=True)
    if yaw is None or abs(yaw) < 10.0 or abs(yaw) > 42.0:
        return float(roll)
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])

    def _try(delta: float) -> tuple[float, float | None]:
        trial = float(np.clip(float(roll) + delta, -40.0, 40.0))
        _move_tip(follower, (x, y, z), GRIPPER_OPEN, label="wrist yaw", roll=trial)
        return trial, wrist_cube_yaw_deg(_camera_bgr(follower, "wrist"))

    trial, after = _try(-float(yaw))
    if after is not None and abs(after) + 3.0 < abs(yaw):
        print(f"[ik-pick] wrist yaw aligned roll={trial:.1f} yaw={after:.1f}", flush=True)
        return trial
    other, after_other = _try(float(yaw))
    if after_other is not None and abs(after_other) + 3.0 < abs(yaw):
        print(f"[ik-pick] wrist yaw aligned roll={other:.1f} yaw={after_other:.1f}", flush=True)
        return other
    print("[ik-pick] wrist yaw alignment did not square the cube; restoring roll", flush=True)
    _move_tip(follower, (x, y, z), GRIPPER_OPEN, label="wrist yaw restore", roll=float(roll))
    return float(roll)


def _close_on_cube(
    follower: Any,
    xyz: tuple[float, float, float],
    roll: float,
) -> tuple[float, float]:
    """Close partway, recenter if the cube shifted, then finish the grasp."""
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    _set_gripper(follower, 48.0, steps=14)
    err = _wrist_cube_error(_camera_bgr(follower, "wrist"), close=True)
    if err is not None and abs(err[0]) > 10.0:
        print(f"[ik-pick] cube shifted during close, err={err[0]:.1f} mm; recentering", flush=True)
        _set_gripper(follower, GRIPPER_OPEN, steps=12)
        x, y, z = _center_grasp_from_wrist(follower, (x, y, z), roll, close=True)
    _set_gripper(follower, GRIPPER_CLOSE, steps=16)
    return x, y


def _save_wrist_overlay(frame_bgr: np.ndarray, name: str) -> None:
    vis = frame_bgr.copy()
    pose = _wrist_cube_pose(vis)
    gap = _finger_gap_x(vis)
    cv2.line(vis, (int(gap), 220), (int(gap), vis.shape[0] - 1), (255, 0, 0), 1)
    if pose is not None:
        cv2.circle(vis, (int(pose[0]), int(pose[1])), 10, (0, 0, 255), 2)
    out_dir = project_root() / DEBUG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / name), vis)


def _confirm_cube_held(
    follower: Any,
    xyz: tuple[float, float, float],
    roll: float,
) -> bool:
    """Shift sideways and treat the cube as held only if it moves with the gripper."""
    before = detect_cube(_overhead_bgr(follower))
    wrist_held = _cube_held_in_wrist(_camera_bgr(follower, "wrist"))
    _move_tip(
        follower,
        (float(xyz[0]) + 28.0, float(xyz[1]), float(xyz[2])),
        GRIPPER_CLOSE,
        label="hold check",
        roll=roll,
    )
    after = detect_cube(_overhead_bgr(follower))
    moved_with_arm = False
    stayed = False
    if before is not None and after is not None:
        shift = ((float(after[0]) - float(before[0])) ** 2 + (float(after[1]) - float(before[1])) ** 2) ** 0.5
        moved_with_arm = shift >= 12.0
        stayed = shift < 12.0
        print(
            f"[ik-pick] hold shift cube {None if before is None else (round(before[0], 1), round(before[1], 1))} "
            f"-> {None if after is None else (round(after[0], 1), round(after[1], 1))} "
            f"moved={shift:.1f} px wrist={int(wrist_held)}",
            flush=True,
        )
    if stayed:
        _move_tip(follower, xyz, GRIPPER_CLOSE, label="hold check back", roll=roll)
        return False
    if moved_with_arm:
        return True
    return bool(wrist_held)


def _cube_held_in_wrist(frame_bgr: np.ndarray) -> bool:
    pose = _wrist_cube_pose(frame_bgr)
    if pose is None:
        return False
    cx, _cy, width, height = pose
    gap = _finger_gap_x(frame_bgr)
    # After a lift, a held cube stays large in the wrist image. A cube left on
    # the table looks smaller from the lift height.
    return max(width, height) >= 70.0 and abs(cx - gap) < 90.0


def _align_held_cube_over_bowl(
    follower: Any,
    plan: dict[str, Any],
    calib: dict[str, np.ndarray],
    roll: float,
) -> tuple[float, float]:
    """Keep the mapped bowl target. Held-cube detection still marks the arm."""
    from so101.hardware import read_follower_qpos

    del calib, roll
    tip = np.asarray(ee_xyz_mm(read_follower_qpos(follower)), dtype=np.float64)
    px, py = float(tip[0]), float(tip[1])
    frame = _overhead_bgr(follower)
    _save_debug(frame, plan, "place_align_0.jpg")
    print(f"[ik-pick] placing at mapped bowl target ({px:.1f}, {py:.1f})", flush=True)
    return px, py


def _set_gripper(follower: Any, gripper: float, *, steps: int = 12) -> None:
    from so101.hardware import read_follower_qpos

    q = read_follower_qpos(follower)
    q[5] = float(gripper)
    _move_joints(follower, q, steps=steps, dt=0.04)
    time.sleep(0.25)


def _camera_bgr(follower: Any, name: str) -> np.ndarray:
    from so101.hardware import rgb_from_obs

    last_err: BaseException | None = None
    obs = None
    for _ in range(40):
        try:
            obs = follower.get_observation()
            break
        except TimeoutError as exc:
            last_err = exc
            time.sleep(0.05)
    if obs is None:
        raise RuntimeError(f"no camera observation: {last_err}")
    rgb = rgb_from_obs(obs, name)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _recover_grasp_xy(
    follower: Any,
    plan: dict[str, Any],
    calib: dict[str, np.ndarray],
    gx: float,
    gy: float,
    *,
    height: float,
    roll: float,
    detect: Any,
    home: np.ndarray,
) -> tuple[float, float]:
    """Pull back for a clear overhead view, then map the cube again."""
    rx, ry = recover_view_xy(gx, gy)
    view_xy = (rx, ry)
    try:
        _move_tip(follower, (rx, ry, float(height)), GRIPPER_OPEN, label="recover view", roll=roll)
    except RuntimeError as exc:
        print(f"[ik-pick] recover view unreachable ({exc}); looking from home", flush=True)
        _move_joints(follower, home, steps=50, dt=0.04)
        view_xy = HOME_TIP_XY
    time.sleep(0.3)
    frame, found = _stable_cube_view(follower, detect)
    _save_debug(frame, plan, "recover_view.jpg")
    coef = calib["cube_coef"]
    if found is not None and recovery_detection_ok(found, coef, (gx, gy), view_xy):
        nx, ny = pixel_to_xy(found, coef)
        plan["cube_px"] = found
        plan["grasp_xy"] = (nx, ny)
        print(
            f"[ik-pick] recover cube px=({found[0]:.1f}, {found[1]:.1f}) "
            f"grasp xy=({nx:.1f}, {ny:.1f})",
            flush=True,
        )
        return nx, ny
    print("[ik-pick] cube hidden after retract; looking from home", flush=True)
    _move_joints(follower, home, steps=50, dt=0.04)
    time.sleep(0.3)
    frame, found = _stable_cube_view(follower, detect)
    _save_debug(frame, plan, "recover_home.jpg")
    if found is not None and recovery_detection_ok(found, coef, (gx, gy), HOME_TIP_XY):
        nx, ny = pixel_to_xy(found, coef)
        plan["cube_px"] = found
        plan["grasp_xy"] = (nx, ny)
        print(
            f"[ik-pick] recover home cube px=({found[0]:.1f}, {found[1]:.1f}) "
            f"grasp xy=({nx:.1f}, {ny:.1f})",
            flush=True,
        )
        return nx, ny
    print("[ik-pick] cube was not redetected; keeping the previous grasp", flush=True)
    return gx, gy


def _stable_cube_view(
    follower: Any,
    detect: Any,
    samples: int = 6,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Pick the overhead frame whose cube detection agrees with the majority."""
    seen: list[tuple[np.ndarray, tuple[float, float] | None]] = []
    for _ in range(max(1, int(samples))):
        frame = _overhead_bgr(follower)
        seen.append((frame, detect(frame)))
        time.sleep(0.06)
    if detect is detect_cube:
        clustered = []
        for frame, _pt in seen:
            cluster = _compact_sticker_cluster(frame)
            if cluster is not None:
                clustered.append((frame, cluster))
        if clustered:
            xs = sorted(item[1][0] for item in clustered)
            ys = sorted(item[1][1] for item in clustered)
            median = (xs[len(xs) // 2], ys[len(ys) // 2])
            frame, pt = min(
                clustered,
                key=lambda item: (item[1][0] - median[0]) ** 2 + (item[1][1] - median[1]) ** 2,
            )
            print(
                f"[ik-pick] stable cube px=({pt[0]:.1f}, {pt[1]:.1f}) "
                f"from {len(clustered)}/{len(seen)} sticker clusters",
                flush=True,
            )
            return frame, pt
    found = [(frame, pt) for frame, pt in seen if pt is not None]
    if not found:
        return seen[0]
    best: list[tuple[np.ndarray, tuple[float, float]]] = []
    for _frame, pt in found:
        group = [
            item
            for item in found
            if (item[1][0] - pt[0]) ** 2 + (item[1][1] - pt[1]) ** 2 <= 28.0 ** 2
        ]
        if len(group) > len(best):
            best = group
    xs = sorted(item[1][0] for item in best)
    ys = sorted(item[1][1] for item in best)
    median = (xs[len(xs) // 2], ys[len(ys) // 2])
    frame, pt = min(
        best,
        key=lambda item: (item[1][0] - median[0]) ** 2 + (item[1][1] - median[1]) ** 2,
    )
    print(
        f"[ik-pick] stable cube px=({pt[0]:.1f}, {pt[1]:.1f}) "
        f"from {len(best)}/{len(seen)} frames",
        flush=True,
    )
    return frame, pt


def _overhead_bgr(follower: Any) -> np.ndarray:
    return _camera_bgr(follower, "overhead")


def _save_debug(frame_bgr: np.ndarray, plan: dict[str, Any] | None, name: str) -> Path:
    out_dir = project_root() / DEBUG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = frame_bgr.copy()
    if plan is not None:
        cx, cy = plan["cube_px"]
        bx, by = plan["bowl_px"]
        cv2.circle(vis, (int(cx), int(cy)), 12, (0, 0, 255), 2)
        cv2.circle(vis, (int(bx), int(by)), 16, (0, 255, 0), 2)
    path = out_dir / name
    cv2.imwrite(str(path), vis)
    return path


def run_unbowl(*, dry_run: bool = False, refit: bool = False) -> dict[str, Any]:
    """Pick the cube out of the bowl and set it back on the table."""
    from so101.config import load_cameras, load_ports
    from so101.hardware import make_follower, read_follower_qpos
    from so101.home import install_shutdown_interrupt, load_home_qpos, resolve_rest_qpos, safe_power_down

    install_shutdown_interrupt()
    calib = fit_calibration() if refit or not (project_root() / CALIB_PATH).is_file() else load_calibration()
    ports = load_ports()
    cameras = load_cameras()
    home = load_home_qpos(project_root())
    if home is None:
        home = np.array([-2.725, -104.220, 13.978, 106.681, -4.703, 6.863], dtype=np.float32)

    follower = make_follower(ports, cameras, with_cameras=True)
    follower.connect()
    moved = False
    plan: dict[str, Any] | None = None
    try:
        if not dry_run:
            print("[ik-pick] moving to home before looking for the cube in the bowl", flush=True)
            _move_joints(follower, home, steps=60, dt=0.04)
            moved = True
            time.sleep(0.4)
        frame = _overhead_bgr(follower)
        _save_debug(frame, None, "live_overhead.jpg")
        plan = plan_unbowl(frame, calib)
        debug = _save_debug(frame, plan, "live_detect.jpg")
        print(
            f"[ik-pick] bowl cube px=({plan['cube_px'][0]:.1f}, {plan['cube_px'][1]:.1f}) "
            f"grasp xy=({plan['grasp_xy'][0]:.1f}, {plan['grasp_xy'][1]:.1f})",
            flush=True,
        )
        print(
            f"[ik-pick] bowl px=({plan['bowl_px'][0]:.1f}, {plan['bowl_px'][1]:.1f}) "
            f"table place xy=({plan['place_xy'][0]:.1f}, {plan['place_xy'][1]:.1f})",
            flush=True,
        )
        print(f"[ik-pick] detection image {debug}", flush=True)
        gx, gy = plan["grasp_xy"]
        px, py = plan["place_xy"]
        angle = plan.get("cube_angle")
        roll = -4.7 if angle is None else float(np.clip(-4.7 + float(angle), -40.0, 40.0))
        print(f"[ik-pick] cube angle={angle} grasp roll={roll:.1f}", flush=True)
        seed = read_follower_qpos(follower)
        for label, xyz in (
            ("hover cube", (gx, gy, BOWL_HOVER_Z_MM)),
            ("grasp", (gx, gy, BOWL_GRASP_Z_MM)),
            ("lift", (gx, gy, LIFT_Z_MM)),
            ("carry", (px, py, CARRY_Z_MM)),
            ("place", (px, py, TABLE_PLACE_Z_MM)),
        ):
            _q, err = solve_to_target(xyz, seed, gripper=GRIPPER_OPEN, roll=roll)
            print(f"[ik-pick] dry {label} err={err:.1f} mm", flush=True)
            if err > 18.0:
                raise RuntimeError(f"planned {label} is unreachable: {err:.1f} mm")
            seed = _q
        if dry_run:
            print("[ik-pick] dry run finished without moving the arm", flush=True)
            return plan

        def grasp_from_bowl(gx: float, gy: float, grasp_z: float, retry: bool) -> tuple[float, float, bool]:
            _set_gripper(follower, GRIPPER_OPEN)
            _move_tip(follower, (gx, gy, BOWL_HOVER_Z_MM), GRIPPER_OPEN, label="hover cube", roll=roll)
            _save_debug(_overhead_bgr(follower), plan, "hover.jpg")
            hover_wrist = _camera_bgr(follower, "wrist")
            cv2.imwrite(str(project_root() / DEBUG_DIR / "hover_wrist.jpg"), hover_wrist)
            _save_wrist_overlay(hover_wrist, "hover_wrist_det.jpg")
            # Wrist centering walks the jaws off a cube sitting in the bowl, so
            # the overhead map is kept and the fingers close around that point.
            _move_tip(follower, (gx, gy, grasp_z), GRIPPER_OPEN, label="grasp", roll=roll)
            _save_debug(_overhead_bgr(follower), plan, "grasp_view.jpg")
            grasp_wrist = _camera_bgr(follower, "wrist")
            retry_name = "grasp_wrist_retry.jpg" if retry else "grasp_wrist.jpg"
            cv2.imwrite(str(project_root() / DEBUG_DIR / retry_name), grasp_wrist)
            _save_wrist_overlay(grasp_wrist, "grasp_wrist_retry_det.jpg" if retry else "grasp_wrist_det.jpg")
            _set_gripper(follower, GRIPPER_CLOSE, steps=20)
            held_q = read_follower_qpos(follower)
            close_angle = float(held_q[5])
            print(f"[ik-pick] gripper after close {close_angle:.1f}", flush=True)
            _move_tip(follower, (gx, gy, LIFT_Z_MM), GRIPPER_CLOSE, label="lift", roll=roll)
            _save_debug(_overhead_bgr(follower), plan, "lift.jpg")
            lift_wrist = _camera_bgr(follower, "wrist")
            _save_wrist_overlay(lift_wrist, "lift_wrist_retry_det.jpg" if retry else "lift_wrist_det.jpg")
            wrist_held = _cube_held_in_wrist(lift_wrist)
            _move_tip(
                follower,
                (gx + 36.0, gy, LIFT_Z_MM),
                GRIPPER_CLOSE,
                label="hold check",
                roll=roll,
            )
            still = detect_cube_in_bowl(_overhead_bgr(follower))
            bowl_now = detect_bowl(_overhead_bgr(follower))
            left_bowl = True
            if still is not None and bowl_now is not None:
                left_bowl = (still[0] - bowl_now[0]) ** 2 + (still[1] - bowl_now[1]) ** 2 > 58.0 ** 2
            held = bool(left_bowl and (close_angle < 76.6 or wrist_held))
            print(
                f"[ik-pick] bowl hold close={close_angle:.1f} left_bowl={int(left_bowl)} "
                f"wrist={int(wrist_held)} held={int(held)}",
                flush=True,
            )
            if not held:
                _move_tip(follower, (gx, gy, LIFT_Z_MM), GRIPPER_CLOSE, label="hold check back", roll=roll)
            return gx, gy, held

        held = False
        for attempt, grasp_z in enumerate((BOWL_GRASP_Z_MM, BOWL_GRASP_RETRY_Z_MM, BOWL_GRASP_LOW_Z_MM)):
            if attempt:
                print(f"[ik-pick] bowl grasp missed; retrying at z={grasp_z:.0f}", flush=True)
                _set_gripper(follower, GRIPPER_OPEN, steps=16)
                gx, gy = _recover_grasp_xy(
                    follower,
                    plan,
                    calib,
                    gx,
                    gy,
                    height=BOWL_HOVER_Z_MM,
                    roll=roll,
                    detect=detect_cube_in_bowl,
                    home=home,
                )
            gx, gy, held = grasp_from_bowl(gx, gy, grasp_z, retry=attempt > 0)
            print(f"[ik-pick] cube held={int(held)}", flush=True)
            if held:
                break
        if not held:
            print("[ik-pick] cube was not lifted; leaving it in the bowl", flush=True)
            _set_gripper(follower, GRIPPER_OPEN, steps=16)
            _move_tip(follower, (gx, gy, BOWL_HOVER_Z_MM), GRIPPER_OPEN, label="hover miss", roll=roll)
            print("[ik-pick] returning home", flush=True)
            _move_joints(follower, home, steps=70, dt=0.04)
            after = _overhead_bgr(follower)
            _save_debug(after, None, "live_after.jpg")
            tip = ee_xyz_mm(read_follower_qpos(follower))
            print(f"[ik-pick] finished at tip {tuple(round(float(v), 1) for v in tip)}", flush=True)
            plan["held"] = False
            return plan
        plan["held"] = True
        _move_tip(follower, (px, py, CARRY_Z_MM), GRIPPER_CLOSE, label="carry", roll=roll)
        _move_tip(follower, (px, py, TABLE_PLACE_Z_MM), GRIPPER_CLOSE, label="place", roll=roll)
        _save_debug(_overhead_bgr(follower), plan, "place.jpg")
        _set_gripper(follower, GRIPPER_OPEN, steps=20)
        time.sleep(0.35)
        _move_tip(follower, (px, py, CARRY_Z_MM), GRIPPER_OPEN, label="retreat", roll=roll)
        print("[ik-pick] returning home", flush=True)
        _move_joints(follower, home, steps=70, dt=0.04)
        after = _overhead_bgr(follower)
        _save_debug(after, None, "live_after.jpg")
        tip = ee_xyz_mm(read_follower_qpos(follower))
        print(f"[ik-pick] finished at tip {tuple(round(float(v), 1) for v in tip)}", flush=True)
        return plan
    except KeyboardInterrupt:
        print("\n[ik-pick] interrupted, parking", flush=True)
        raise
    finally:
        try:
            if moved or not dry_run:
                rest = resolve_rest_qpos(project_root(), home)
                safe_power_down(follower, rest, sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[ik-pick] disconnect: {exc}", flush=True)


def _apply_sim_grasp(plan: dict[str, Any], roll: float) -> float:
    """Replay the planned grasp in MuJoCo and keep a candidate that holds."""
    try:
        from so101.sim.cube_pick_check import check_cube_pick

        result = check_cube_pick(
            (float(plan["grasp_xy"][0]), float(plan["grasp_xy"][1])),
            (float(plan["place_xy"][0]), float(plan["place_xy"][1])),
            float(roll),
            None if plan.get("cube_angle") is None else float(plan["cube_angle"]),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ik-pick] sim check unavailable: {exc}", flush=True)
        return roll
    print(
        f"[ik-pick] sim held={int(bool(result.get('held')))} placed={int(bool(result.get('placed')))} "
        f"rise={float(result.get('rise_m', 0.0)):.3f} m "
        f"cube_z={float(result.get('cube_z_m', 0.0)):.3f} m "
        f"bowl_dist={float(result.get('bowl_dist_m', 0.0)):.3f} m "
        f"candidates={int(result.get('candidates', 0))} "
        f"wrist_grasp={int(result.get('wrist_grasp_px', -1))} "
        f"wrist_lift={int(result.get('wrist_lift_px', -1))}",
        flush=True,
    )
    if result.get("held"):
        plan["grasp_xy"] = (float(result["grasp_xy"][0]), float(result["grasp_xy"][1]))
        plan["sim_grasp"] = result["grasp_xy"]
        print(
            f"[ik-pick] sim grasp xy=({plan['grasp_xy'][0]:.1f}, {plan['grasp_xy'][1]:.1f}) "
            f"roll={float(result['roll']):.1f}",
            flush=True,
        )
        return float(result["roll"])
    print("[ik-pick] sim check missed; keeping the detected grasp", flush=True)
    return roll


def run_pick_place(*, dry_run: bool = False, refit: bool = False, sim_check: bool = True) -> dict[str, Any]:
    from so101.config import load_cameras, load_ports
    from so101.hardware import make_follower, read_follower_qpos
    from so101.home import install_shutdown_interrupt, load_home_qpos, resolve_rest_qpos, safe_power_down

    install_shutdown_interrupt()
    calib = fit_calibration() if refit or not (project_root() / CALIB_PATH).is_file() else load_calibration()
    ports = load_ports()
    cameras = load_cameras()
    home = load_home_qpos(project_root())
    if home is None:
        home = np.array([-2.725, -104.220, 13.978, 106.681, -4.703, 6.863], dtype=np.float32)

    follower = make_follower(ports, cameras, with_cameras=True)
    follower.connect()
    moved = False
    plan: dict[str, Any] | None = None
    try:
        if not dry_run:
            print("[ik-pick] moving to home before looking for the cube", flush=True)
            _move_joints(follower, home, steps=60, dt=0.04)
            moved = True
            time.sleep(0.4)
        frame, cube_px = _stable_cube_view(follower, detect_cube)
        _save_debug(frame, None, "live_overhead.jpg")
        plan = plan_pick_place(frame, calib, cube_px=cube_px)
        debug = _save_debug(frame, plan, "live_detect.jpg")
        print(
            f"[ik-pick] cube px=({plan['cube_px'][0]:.1f}, {plan['cube_px'][1]:.1f}) "
            f"grasp xy=({plan['grasp_xy'][0]:.1f}, {plan['grasp_xy'][1]:.1f})",
            flush=True,
        )
        print(
            f"[ik-pick] bowl px=({plan['bowl_px'][0]:.1f}, {plan['bowl_px'][1]:.1f}) "
            f"place xy=({plan['place_xy'][0]:.1f}, {plan['place_xy'][1]:.1f})",
            flush=True,
        )
        print(f"[ik-pick] detection image {debug}", flush=True)
        gx, gy = plan["grasp_xy"]
        px, py = plan["place_xy"]
        angle = plan.get("cube_angle")
        roll = -4.7 if angle is None else float(np.clip(-4.7 + float(angle), -40.0, 40.0))
        print(f"[ik-pick] cube angle={angle} grasp roll={roll:.1f}", flush=True)
        if sim_check:
            roll = _apply_sim_grasp(plan, roll)
            gx, gy = plan["grasp_xy"]
            print(f"[ik-pick] grasp after sim check xy=({gx:.1f}, {gy:.1f}) roll={roll:.1f}", flush=True)
        seed = read_follower_qpos(follower)
        for label, xyz in (
            ("hover cube", (gx, gy, HOVER_Z_MM)),
            ("grasp", (gx, gy, GRASP_Z_MM)),
            ("lift", (gx, gy, LIFT_Z_MM)),
            ("carry", (px, py, CARRY_Z_MM)),
            ("place", (px, py, PLACE_Z_MM)),
        ):
            _q, err = solve_to_target(xyz, seed, gripper=GRIPPER_OPEN, roll=roll)
            print(f"[ik-pick] dry {label} err={err:.1f} mm", flush=True)
            if err > 18.0:
                raise RuntimeError(f"planned {label} is unreachable: {err:.1f} mm")
            seed = _q
        if dry_run:
            print("[ik-pick] dry run finished without moving the arm", flush=True)
            return plan

        _set_gripper(follower, GRIPPER_OPEN)
        _move_tip(follower, (gx, gy, HOVER_Z_MM), GRIPPER_OPEN, label="hover cube", roll=roll)
        _save_debug(_overhead_bgr(follower), plan, "hover.jpg")
        hover_wrist = _camera_bgr(follower, "wrist")
        cv2.imwrite(str(project_root() / DEBUG_DIR / "hover_wrist.jpg"), hover_wrist)
        _save_wrist_overlay(hover_wrist, "hover_wrist_det.jpg")
        gx, gy, _hz = _center_grasp_from_wrist(follower, (gx, gy, HOVER_Z_MM), roll, close=False)
        roll = _align_grasp_yaw(follower, (gx, gy, HOVER_Z_MM), roll)
        gx, gy, _hz = _center_grasp_from_wrist(follower, (gx, gy, HOVER_Z_MM), roll, close=False)
        hover_centered = _camera_bgr(follower, "wrist")
        cv2.imwrite(str(project_root() / DEBUG_DIR / "hover_wrist_centered.jpg"), hover_centered)
        _save_wrist_overlay(hover_centered, "hover_wrist_centered_det.jpg")
        _move_tip(follower, (gx, gy, GRASP_Z_MM), GRIPPER_OPEN, label="grasp", roll=roll)
        gx, gy, _gz = _center_grasp_from_wrist(follower, (gx, gy, GRASP_Z_MM), roll, close=True)
        _save_debug(_overhead_bgr(follower), plan, "grasp_view.jpg")
        grasp_wrist = _camera_bgr(follower, "wrist")
        cv2.imwrite(str(project_root() / DEBUG_DIR / "grasp_wrist.jpg"), grasp_wrist)
        _save_wrist_overlay(grasp_wrist, "grasp_wrist_det.jpg")
        gx, gy = _close_on_cube(follower, (gx, gy, GRASP_Z_MM), roll)
        held_q = read_follower_qpos(follower)
        print(f"[ik-pick] gripper after close {float(held_q[5]):.1f}", flush=True)
        _move_tip(follower, (gx, gy, LIFT_Z_MM), GRIPPER_CLOSE, label="lift", roll=roll)
        _save_debug(_overhead_bgr(follower), plan, "lift.jpg")
        lift_wrist = _camera_bgr(follower, "wrist")
        _save_wrist_overlay(lift_wrist, "lift_wrist_det.jpg")
        held = _confirm_cube_held(follower, (gx, gy, LIFT_Z_MM), roll)
        print(f"[ik-pick] cube held={int(held)}", flush=True)
        if not held:
            print("[ik-pick] grasp missed; opening and retrying once", flush=True)
            _set_gripper(follower, GRIPPER_OPEN, steps=16)
            gx, gy = _recover_grasp_xy(
                follower,
                plan,
                calib,
                gx,
                gy,
                height=LIFT_Z_MM,
                roll=roll,
                detect=detect_cube,
                home=home,
            )
            _move_tip(follower, (gx, gy, HOVER_Z_MM), GRIPPER_OPEN, label="hover retry target", roll=roll)
            gx, gy, _hz = _center_grasp_from_wrist(follower, (gx, gy, HOVER_Z_MM), roll, close=False)
            roll = _align_grasp_yaw(follower, (gx, gy, HOVER_Z_MM), roll)
            gx, gy, _hz = _center_grasp_from_wrist(follower, (gx, gy, HOVER_Z_MM), roll, close=False)
            _move_tip(follower, (gx, gy, GRASP_Z_MM), GRIPPER_OPEN, label="grasp retry", roll=roll)
            gx, gy, _gz = _center_grasp_from_wrist(follower, (gx, gy, GRASP_Z_MM), roll, close=True)
            retry_wrist = _camera_bgr(follower, "wrist")
            cv2.imwrite(str(project_root() / DEBUG_DIR / "grasp_wrist_retry.jpg"), retry_wrist)
            _save_wrist_overlay(retry_wrist, "grasp_wrist_retry_det.jpg")
            gx, gy = _close_on_cube(follower, (gx, gy, GRASP_Z_MM), roll)
            _move_tip(follower, (gx, gy, LIFT_Z_MM), GRIPPER_CLOSE, label="lift retry", roll=roll)
            _save_debug(_overhead_bgr(follower), plan, "lift.jpg")
            retry_lift = _camera_bgr(follower, "wrist")
            _save_wrist_overlay(retry_lift, "lift_wrist_retry_det.jpg")
            held = _confirm_cube_held(follower, (gx, gy, LIFT_Z_MM), roll)
            print(f"[ik-pick] cube held after retry={int(held)}", flush=True)
        if not held:
            print("[ik-pick] cube was not lifted; leaving it in place", flush=True)
            _set_gripper(follower, GRIPPER_OPEN, steps=16)
            _move_tip(follower, (gx, gy, HOVER_Z_MM), GRIPPER_OPEN, label="hover miss", roll=roll)
            print("[ik-pick] returning home", flush=True)
            _move_joints(follower, home, steps=70, dt=0.04)
            after = _overhead_bgr(follower)
            _save_debug(after, None, "live_after.jpg")
            tip = ee_xyz_mm(read_follower_qpos(follower))
            print(f"[ik-pick] finished at tip {tuple(round(float(v), 1) for v in tip)}", flush=True)
            plan["held"] = False
            return plan
        plan["held"] = True
        _move_tip(follower, (px, py, CARRY_Z_MM), GRIPPER_CLOSE, label="carry", roll=roll)
        px, py = _align_held_cube_over_bowl(follower, plan, calib, roll)
        _move_tip(follower, (px, py, PLACE_Z_MM), GRIPPER_CLOSE, label="place", roll=roll)
        _save_debug(_overhead_bgr(follower), plan, "place.jpg")
        _set_gripper(follower, GRIPPER_OPEN, steps=28)
        time.sleep(0.35)
        _move_tip(follower, (px, py, CARRY_Z_MM), GRIPPER_OPEN, label="retreat", roll=roll)
        print("[ik-pick] returning home", flush=True)
        _move_joints(follower, home, steps=70, dt=0.04)
        after = _overhead_bgr(follower)
        _save_debug(after, None, "live_after.jpg")
        tip = ee_xyz_mm(read_follower_qpos(follower))
        print(f"[ik-pick] finished at tip {tuple(round(float(v), 1) for v in tip)}", flush=True)
        return plan
    except KeyboardInterrupt:
        print("\n[ik-pick] interrupted, parking", flush=True)
        raise
    finally:
        try:
            if moved or not dry_run:
                rest = resolve_rest_qpos(project_root(), home)
                safe_power_down(follower, rest, sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[ik-pick] disconnect: {exc}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IK pick-and-place from the current cube location")
    parser.add_argument("--dry-run", action="store_true", help="Detect and plan without moving")
    parser.add_argument("--refit", action="store_true", help="Refit pixel-to-robot calibration")
    parser.add_argument("--from-bowl", action="store_true", help="Pick the cube out of the bowl and place it on the table")
    parser.add_argument("--no-sim-check", action="store_true", help="Skip the MuJoCo grasp check")
    args = parser.parse_args(argv)
    if args.from_bowl:
        run_unbowl(dry_run=bool(args.dry_run), refit=bool(args.refit))
    else:
        run_pick_place(dry_run=bool(args.dry_run), refit=bool(args.refit), sim_check=not bool(args.no_sim_check))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
