"""Reconstruct MuJoCo scene geometry (bowl mesh, dimensions) from D405 depth."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from so101.config import project_root
from so101.ik_pick import detect_bowl, detect_cube, load_calibration, pixel_to_xy
from so101.sim.cube_bowl import CubeBowlWorld
from so101.sim.cube_pick_check import fit_tip_transform, map_tip_mm

DEFAULT_BOWL_STL = project_root() / "assets" / "sim" / "cube_bowl" / "bowl_depth.stl"
DEFAULT_CUBE_OBJ = project_root() / "assets" / "sim" / "cube_bowl" / "cube_depth.obj"


def _write_binary_stl(path: Path, triangles: np.ndarray) -> None:
    """Write an (N, 3, 3) float32 triangle array to a binary STL file."""
    tris = np.asarray(triangles, dtype=np.float32)
    n = int(tris.shape[0])
    v0 = tris[:, 0]
    v1 = tris[:, 1]
    v2 = tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"depth_geom bowl mesh".ljust(80, b"\x00"))
        f.write(struct.pack("<I", n))
        for i in range(n):
            f.write(struct.pack("<3f", *normals[i]))
            f.write(struct.pack("<3f", *v0[i]))
            f.write(struct.pack("<3f", *v1[i]))
            f.write(struct.pack("<3f", *v2[i]))
            f.write(struct.pack("<H", 0))


def _revolve_profile_stl(profile_rz: list[tuple[float, float]], sectors: int = 48) -> np.ndarray:
    """Revolve a closed 2D (r, z) polyline around the Z axis into triangles."""
    pts = np.asarray(profile_rz, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * np.pi, sectors + 1)
    tris: list[list[np.ndarray]] = []
    for k in range(len(pts) - 1):
        r0, z0 = pts[k]
        r1, z1 = pts[k + 1]
        if abs(r0 - r1) < 1e-7 and abs(z0 - z1) < 1e-7:
            continue
        for s in range(sectors):
            t0, t1 = thetas[s], thetas[s + 1]
            c0, s0 = np.cos(t0), np.sin(t0)
            c1, s1 = np.cos(t1), np.sin(t1)
            p00 = np.array([r0 * c0, r0 * s0, z0])
            p01 = np.array([r0 * c1, r0 * s1, z0])
            p10 = np.array([r1 * c0, r1 * s0, z1])
            p11 = np.array([r1 * c1, r1 * s1, z1])
            if r0 > 1e-6:
                tris.append([p00, p01, p11])
            if r1 > 1e-6:
                tris.append([p00, p11, p10])
    return np.asarray(tris, dtype=np.float32)


def _backproject_world(
    world: CubeBowlWorld,
    depth_mm: np.ndarray,
    *,
    cam_name: str = "wrist_cam",
    stride: int = 2,
    min_mm: float = 100.0,
    max_mm: float = 950.0,
) -> np.ndarray:
    """Back-project a depth image into MuJoCo world coordinates."""
    import mujoco

    cid = int(mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
    h, w = depth_mm.shape[:2]
    fovy = float(world.model.cam_fovy[cid])
    f = 0.5 * h / np.tan(np.deg2rad(fovy) * 0.5)
    cx, cy = 0.5 * w, 0.5 * h

    d = depth_mm[::stride, ::stride].astype(np.float64)
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    valid = (d >= min_mm) & (d <= max_mm)
    z = d[valid] * 0.001
    x_cam = (us[valid] - cx) * z / f
    y_cam = -(vs[valid] - cy) * z / f
    z_cam = -z
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)

    cam_pos = np.asarray(world.data.cam_xpos[cid], dtype=np.float64)
    cam_rot = np.asarray(world.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    return cam_pos[None, :] + pts_cam @ cam_rot.T


def reconstruct_bowl_from_depth(
    dataset_name: str = "so101_rubiks_cube_bowl",
    episode_idx: int = 0,
    out_stl: Path | None = None,
) -> dict[str, Any]:
    """Fuse wrist depth frames from an episode to build the bowl STL mesh."""
    import cv2

    root = project_root()
    ep_dir = root / "data" / "datasets" / dataset_name / "episodes" / f"{episode_idx:06d}"
    wd = np.load(ep_dir / "wrist_depth.npy")
    states = np.load(ep_dir / "state.npy")
    cap = cv2.VideoCapture(str(ep_dir / "overhead.mp4"))
    ok, over0 = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"failed to read {ep_dir / 'overhead.mp4'}")

    cal = load_calibration()
    bowl_px = detect_bowl(over0)
    if bowl_px is None:
        raise RuntimeError("failed to detect bowl in episode 0 overhead")
    bowl_xy_mm = pixel_to_xy(bowl_px, cal["bowl_coef"])

    world = CubeBowlWorld(apply_saved_match=False)
    try:
        coef = fit_tip_transform(world)
        bowl_m = map_tip_mm((bowl_xy_mm[0], bowl_xy_mm[1], 52.0), coef)
        bx, by = float(bowl_m[0]), float(bowl_m[1])

        # Sample rest & place frames where wrist_cam sees the bowl clearly.
        n = len(states)
        idxs = list(range(0, min(20, n), 4)) + list(range(max(0, n - 55), n, 5))
        clouds = []
        for idx in idxs:
            world.set_arm(states[idx])
            clouds.append(_backproject_world(world, wd[idx], stride=2))
        pts = np.vstack(clouds)

        # Estimate table Z from ring outside the bowl (r in [0.085, 0.14] m).
        r = np.hypot(pts[:, 0] - bx, pts[:, 1] - by)
        table_pts = pts[(r >= 0.085) & (r <= 0.140) & (pts[:, 2] > -0.04) & (pts[:, 2] < 0.04)]
        z_table = float(np.median(table_pts[:, 2])) if len(table_pts) > 50 else 0.0

        # Extract bowl points above table and bin radial height profile.
        bowl_pts = pts[(r <= 0.075) & (pts[:, 2] >= z_table - 0.005) & (pts[:, 2] <= z_table + 0.085)]
        rb = np.hypot(bowl_pts[:, 0] - bx, bowl_pts[:, 1] - by)
        zb = bowl_pts[:, 2] - z_table

        edges = np.linspace(0.0, 0.075, 26)
        r_prof: list[float] = []
        z_prof: list[float] = []
        for i in range(len(edges) - 1):
            m = (rb >= edges[i]) & (rb < edges[i + 1])
            if int(np.count_nonzero(m)) >= 12:
                r_prof.append(0.5 * (edges[i] + edges[i + 1]))
                z_prof.append(float(np.percentile(zb[m], 70)))

        # Measure key dimensions from radial profile, then build smooth watertight profile.
        z_arr = np.asarray(z_prof, dtype=np.float64)
        r_arr = np.asarray(r_prof, dtype=np.float64)
        rim_h = float(np.clip(np.max(z_arr), 0.040, 0.075)) if len(z_arr) else 0.052
        rim_mask = z_arr >= 0.75 * rim_h
        r_outer = float(np.clip(np.max(r_arr[rim_mask]) if np.any(rim_mask) else 0.066, 0.058, 0.072))
        r_inner = max(0.048, r_outer - 0.007)
        floor_z = float(np.clip(np.min(z_arr[r_arr < 0.035]) if np.any(r_arr < 0.035) else 0.005, 0.003, 0.012))

        # Watertight revolved cross-section: outer bottom -> outer wall -> rim -> inner wall -> inner floor.
        profile = [
            (0.0, 0.0),
            (r_outer * 0.78, 0.0),
            (r_outer * 0.90, rim_h * 0.28),
            (r_outer, rim_h * 0.92),
            (r_outer - 0.002, rim_h),
            (r_inner + 0.002, rim_h),
            (r_inner, rim_h * 0.90),
            (r_inner * 0.85, floor_z + 0.005),
            (r_inner * 0.65, floor_z),
            (0.0, floor_z),
        ]
        stl_path = DEFAULT_BOWL_STL if out_stl is None else Path(out_stl)
        tris = _revolve_profile_stl(profile, sectors=48)
        _write_binary_stl(stl_path, tris)
        return {
            "stl_path": str(stl_path),
            "triangles": int(tris.shape[0]),
            "bowl_xy_m": [bx, by],
            "z_table_m": z_table,
            "rim_height_mm": rim_h * 1000.0,
            "outer_diam_mm": 2.0 * r_outer * 1000.0,
            "inner_diam_mm": 2.0 * r_inner * 1000.0,
            "floor_z_mm": floor_z * 1000.0,
        }
    finally:
        world.close()


def _write_box_obj(path: Path, hx: float, hy: float, hz: float) -> None:
    """Write a UV-mapped watertight box OBJ centered at origin."""
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    # 6 faces (2 triangles each, outward CCW)
    faces = [
        (4, 5, 6, 7),  # +Z top
        (1, 0, 3, 2),  # -Z bottom
        (0, 1, 5, 4),  # -Y front
        (2, 3, 7, 6),  # +Y back
        (1, 2, 6, 5),  # +X right
        (3, 0, 4, 7),  # -X left
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("# depth_geom cube mesh\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for a, b, c, d in faces:
            f.write(f"f {a+1}/1 {b+1}/2 {c+1}/3\n")
            f.write(f"f {a+1}/1 {c+1}/3 {d+1}/4\n")


def reconstruct_cube_from_depth(
    dataset_name: str = "so101_rubiks_cube_bowl",
    episode_idx: int = 0,
    out_obj: Path | None = None,
) -> dict[str, Any]:
    """Fuse wrist depth hover frames to measure the cube and write cube_depth.obj."""
    import cv2

    root = project_root()
    ep_dir = root / "data" / "datasets" / dataset_name / "episodes" / f"{episode_idx:06d}"
    wd = np.load(ep_dir / "wrist_depth.npy")
    states = np.load(ep_dir / "state.npy")
    cap = cv2.VideoCapture(str(ep_dir / "overhead.mp4"))
    ok, over0 = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"failed to read {ep_dir / 'overhead.mp4'}")

    cal = load_calibration()
    cube_px = detect_cube(over0)
    if cube_px is None:
        raise RuntimeError("failed to detect cube in episode 0 overhead")
    cube_xy_mm = pixel_to_xy(cube_px, cal["cube_coef"])

    world = CubeBowlWorld(apply_saved_match=False)
    try:
        coef = fit_tip_transform(world)
        cube_m = map_tip_mm((cube_xy_mm[0], cube_xy_mm[1], 52.0), coef)
        cx_m, cy_m = float(cube_m[0]), float(cube_m[1])

        # Hover approach frames where wrist_cam looks cleanly down at the cube.
        n = len(states)
        idxs = list(range(min(85, n - 1), min(145, n), 6))
        clouds = []
        for idx in idxs:
            world.set_arm(states[idx])
            clouds.append(_backproject_world(world, wd[idx], stride=2, min_mm=100.0, max_mm=650.0))
        pts = np.vstack(clouds)

        r = np.hypot(pts[:, 0] - cx_m, pts[:, 1] - cy_m)
        table_pts = pts[(r >= 0.048) & (r <= 0.110) & (pts[:, 2] > -0.04) & (pts[:, 2] < 0.04)]
        z_table = float(np.median(table_pts[:, 2])) if len(table_pts) > 50 else 0.0

        cube_pts = pts[(r <= 0.036) & (pts[:, 2] >= z_table + 0.008) & (pts[:, 2] <= z_table + 0.065)]
        if len(cube_pts) < 30:
            raise RuntimeError(f"too few cube depth points ({len(cube_pts)})")

        height_m = float(np.clip(np.percentile(cube_pts[:, 2] - z_table, 92), 0.025, 0.065))
        # Use top-surface points to measure XY extent without table/shadow bleed.
        top_pts = cube_pts[(cube_pts[:, 2] - z_table) >= 0.65 * height_m]
        xy = (top_pts[:, :2] if len(top_pts) >= 20 else cube_pts[:, :2]).astype(np.float32)
        # Robust 5-95% extent along rotated principal axes
        mean_xy = xy.mean(axis=0)
        _, _, vh = np.linalg.svd(xy - mean_xy)
        proj = (xy - mean_xy) @ vh.T
        sx = float(np.percentile(proj[:, 0], 95) - np.percentile(proj[:, 0], 5))
        sy = float(np.percentile(proj[:, 1], 95) - np.percentile(proj[:, 1], 5))
        side_m = float(np.clip(0.5 * (sx + sy), 0.028, 0.062))

        obj_path = DEFAULT_CUBE_OBJ if out_obj is None else Path(out_obj)
        half_xy = 0.5 * side_m
        half_z = 0.5 * height_m
        _write_box_obj(obj_path, half_xy, half_xy, half_z)
        return {
            "obj_path": str(obj_path),
            "cube_xy_m": [cx_m, cy_m],
            "z_table_m": z_table,
            "side_mm": side_m * 1000.0,
            "height_mm": height_m * 1000.0,
            "half_extents_m": [half_xy, half_xy, half_z],
            "points": int(len(cube_pts)),
        }
    finally:
        world.close()


if __name__ == "__main__":
    print(json.dumps({"bowl": reconstruct_bowl_from_depth(), "cube": reconstruct_cube_from_depth()}, indent=2))
