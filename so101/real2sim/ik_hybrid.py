"""Run IK pick-and-place through HybridGraspPolicy + DepthGraspController."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from so101.depth_grasp import DepthGraspConfig, DepthGraspController
from so101.hybrid_policy import HybridGraspPolicy
from so101.ik_pick import (
    CALIB_PATH,
    CARRY_Z_MM,
    GRASP_Z_MM,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    HOVER_Z_MM,
    LIFT_Z_MM,
    PLACE_Z_MM,
    _apply_sim_grasp,
    _stable_cube_view,
    detect_cube,
    fit_calibration,
    load_calibration,
    plan_pick_place,
    solve_to_target,
)


class IKWaypointBasePolicy:
    """Base policy that interpolates between IK-solved pick-and-place waypoints."""

    def __init__(
        self,
        waypoints: list[tuple[np.ndarray, int]],
    ) -> None:
        self.waypoints = [(np.asarray(q, dtype=np.float32), max(1, int(n))) for q, n in waypoints]
        self._seg_idx = 0
        self._step_in_seg = 0
        self._start_q: np.ndarray | None = None

    def reset(self) -> None:
        self._seg_idx = 0
        self._step_in_seg = 0
        self._start_q = None

    @property
    def done(self) -> bool:
        return self._seg_idx >= len(self.waypoints)

    def select_action(self, _image_rgb: Any, state: np.ndarray) -> np.ndarray:
        if self.done:
            return np.asarray(self.waypoints[-1][0], dtype=np.float32)
        target_q, n_steps = self.waypoints[self._seg_idx]
        if self._start_q is None:
            self._start_q = np.asarray(state, dtype=np.float32).reshape(6).copy()
        alpha = min(1.0, float(self._step_in_seg + 1) / float(n_steps))
        out = ((1.0 - alpha) * self._start_q + alpha * target_q).astype(np.float32)
        self._step_in_seg += 1
        if self._step_in_seg >= n_steps:
            self._seg_idx += 1
            self._step_in_seg = 0
            self._start_q = target_q.copy()
        return out


def build_ik_waypoints(
    grasp_xy: tuple[float, float],
    place_xy: tuple[float, float],
    seed_qpos: np.ndarray,
    *,
    roll: float = -4.7,
    gripper_open: float = GRIPPER_OPEN,
    gripper_closed: float = GRIPPER_CLOSE,
) -> list[tuple[np.ndarray, int]]:
    """Solve IK waypoints for hover, grasp, close, lift, carry, place, and release."""
    gx, gy = float(grasp_xy[0]), float(grasp_xy[1])
    px, py = float(place_xy[0]), float(place_xy[1])
    q_hover, e_h = solve_to_target((gx, gy, HOVER_Z_MM), seed_qpos, gripper=gripper_open, roll=roll)
    q_grasp, e_g = solve_to_target((gx, gy, GRASP_Z_MM), q_hover, gripper=gripper_open, roll=roll)
    q_close = q_grasp.copy()
    q_close[5] = float(gripper_closed)
    q_lift, e_l = solve_to_target((gx, gy, LIFT_Z_MM), q_close, gripper=gripper_closed, roll=roll)
    q_carry, e_c = solve_to_target((px, py, CARRY_Z_MM), q_lift, gripper=gripper_closed, roll=roll)
    q_place, e_p = solve_to_target((px, py, PLACE_Z_MM), q_carry, gripper=gripper_closed, roll=roll)
    q_release = q_place.copy()
    q_release[5] = float(gripper_open)
    for lbl, err in (("hover", e_h), ("grasp", e_g), ("lift", e_l), ("carry", e_c), ("place", e_p)):
        if err > 18.0:
            raise RuntimeError(f"IK {lbl} unreachable: {err:.1f} mm")
    return [
        (q_hover, 30),
        (q_grasp, 25),
        (q_close, 15),
        (q_lift, 25),
        (q_carry, 35),
        (q_place, 25),
        (q_release, 15),
    ]


def _load_grasp_cfg(path: str | Path) -> DepthGraspConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return DepthGraspConfig(**{k: v for k, v in data.items() if hasattr(DepthGraspConfig, k)})


def run_ik_hybrid(
    *,
    grasp_config: str = "config/hybrid_grasp_cube.yaml",
    dry_run: bool = False,
    refit: bool = False,
    sim_check: bool = True,
    fps: float = 15.0,
) -> None:
    """Detect cube & bowl, solve IK waypoints, and execute via HybridGraspPolicy."""
    from so101.config import load_cameras, load_ports, project_root
    from so101.hardware import make_follower, read_follower_qpos, send_follower_action
    from so101.home import install_shutdown_interrupt, load_home_qpos, resolve_rest_qpos, safe_power_down
    from so101.zmq_rgbd import LatestZMQRGBD

    install_shutdown_interrupt()
    root = project_root()
    calib = fit_calibration() if refit or not (root / CALIB_PATH).is_file() else load_calibration()
    ports = load_ports()
    cameras = load_cameras()
    home = load_home_qpos(root)
    if home is None:
        home = np.array([-2.725, -104.220, 13.978, 106.681, -4.703, GRIPPER_OPEN], dtype=np.float32)

    cfg = _load_grasp_cfg(grasp_config)
    follower = make_follower(ports, cameras, with_cameras=True)
    rgbd = LatestZMQRGBD(cameras)
    follower.connect()
    moved = False
    try:
        frame, cube_px = _stable_cube_view(follower, detect_cube)
        plan = plan_pick_place(frame, calib, cube_px=cube_px)
        angle = plan.get("cube_angle")
        roll = -4.7 if angle is None else float(np.clip(-4.7 + float(angle), -40.0, 40.0))
        if sim_check:
            roll = _apply_sim_grasp(plan, roll)
        gx, gy = plan["grasp_xy"]
        px, py = plan["place_xy"]
        print(f"[ik-hybrid] grasp=({gx:.1f}, {gy:.1f}) place=({px:.1f}, {py:.1f}) roll={roll:.1f}", flush=True)

        seed = read_follower_qpos(follower)
        waypoints = build_ik_waypoints(
            (gx, gy),
            (px, py),
            seed,
            roll=roll,
            gripper_open=cfg.gripper_open,
            gripper_closed=cfg.gripper_closed,
        )
        base = IKWaypointBasePolicy(waypoints)
        policy = HybridGraspPolicy(base, grasp=DepthGraspController(cfg))
        policy.reset()
        if dry_run:
            print(f"[ik-hybrid] dry-run OK ({len(waypoints)} IK segments, grasp_cfg={grasp_config})", flush=True)
            return

        dt = 1.0 / max(1.0, float(fps))
        moved = True
        while not base.done:
            t0 = time.perf_counter()
            obs = follower.get_observation()
            state = read_follower_qpos(follower)
            wrist_rgb = obs.get("wrist")
            depth_u16 = rgbd.latest_depth("wrist")
            cmd = policy.select_action(wrist_rgb, state, depth_u16=depth_u16)
            send_follower_action(follower, cmd)
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)
        print("[ik-hybrid] trajectory complete", flush=True)
    finally:
        rgbd.close()
        if moved:
            safe_power_down(follower, resolve_rest_qpos(root, home), steps=60, dt=0.04)
        follower.disconnect()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="IK pick-and-place wrapped in HybridGraspPolicy")
    p.add_argument("--grasp-config", default="config/hybrid_grasp_cube.yaml")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--refit", action="store_true")
    p.add_argument("--no-sim-check", action="store_true")
    args = p.parse_args(argv)
    run_ik_hybrid(
        grasp_config=args.grasp_config,
        dry_run=bool(args.dry_run),
        refit=bool(args.refit),
        sim_check=not bool(args.no_sim_check),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
