"""Real-to-Sim Step 3: MuJoCo grasp pose & jaw-closure optimization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from so101.real2sim.segment import ObjectBBox3D
from so101.real2sim.sim_env import Real2SimEnv

DEFAULT_HOME_QPOS = np.array([-2.725, -104.220, 13.978, 106.681, -4.703, 8.0], dtype=np.float32)


@dataclass(frozen=True)
class GraspOptConfig:
    """Search space and safety thresholds for sim grasp optimization."""

    gripper_open_cmd: float = 8.0
    gripper_closed_candidates: tuple[float, ...] = (65.0, 72.0, 76.0, 80.0)
    lateral_offsets_m: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.006, 0.0), (-0.006, 0.0))
    yaw_offsets_rad: tuple[float, ...] = (0.0, np.pi / 2.0)
    hover_z_mm: float = 135.0
    grasp_z_mm: float = 18.0
    lift_z_mm: float = 145.0
    min_lift_m: float = 0.04
    max_contact_force_n: float | None = None
    # Offset from fingertip plane to D405 wrist optical origin (mm).
    wrist_to_tip_mm: float = 95.0
    settle_steps: int = 120


@dataclass(frozen=True)
class GraspPlan:
    """Output of sim grasp & closure optimization."""

    target_mm: float
    gripper_closed: float
    approach_qpos: np.ndarray
    yaw_rad: float
    lift_rise_m: float
    peak_contact_force_n: float
    success: bool
    reason: str = ""


def analytic_fallback_plan(
    bbox_3d: ObjectBBox3D,
    cfg: GraspOptConfig | None = None,
) -> GraspPlan:
    """Compute a conservative grasp plan from 3D bbox geometry without MuJoCo."""
    c = cfg or GraspOptConfig()
    # Front-surface target_mm accounts for object half-depth + wrist-to-tip standoff.
    half_depth_mm = float(min(bbox_3d.extent_whd[0], bbox_3d.extent_whd[1])) * 500.0
    target_mm = float(np.clip(c.wrist_to_tip_mm + half_depth_mm, 80.0, 185.0))
    # Map object width (m) to conservative jaw closure command (wider object -> less closed).
    obj_width_mm = float(min(bbox_3d.extent_whd[0], bbox_3d.extent_whd[1])) * 1000.0
    # 57mm cube -> ~74 cmd; 20mm clip -> ~82 cmd; soft material -> slightly gentler.
    raw_closed = 86.0 - 0.22 * np.clip(obj_width_mm, 10.0, 75.0)
    if bbox_3d.material == "soft":
        raw_closed -= 4.0
    gripper_closed = float(np.clip(raw_closed, 60.0, 85.0))
    return GraspPlan(
        target_mm=target_mm,
        gripper_closed=gripper_closed,
        approach_qpos=DEFAULT_HOME_QPOS.copy(),
        yaw_rad=float(bbox_3d.yaw_rad),
        lift_rise_m=0.0,
        peak_contact_force_n=0.0,
        success=False,
        reason="analytic_fallback",
    )


def optimize_grasp(
    bbox_3d: ObjectBBox3D,
    *,
    sim_env: Real2SimEnv | None = None,
    pose_base_m: np.ndarray | None = None,
    cfg: GraspOptConfig | None = None,
) -> GraspPlan:
    """Search candidate approaches & ``gripper_closed`` angles in MuJoCo.

    Selects the gentlest closure that lifts the object by at least ``cfg.min_lift_m``
    while keeping peak contact force below ``max_contact_force_n``.
    """
    c = cfg or GraspOptConfig()
    fallback = analytic_fallback_plan(bbox_3d, c)
    max_force = (
        float(c.max_contact_force_n)
        if c.max_contact_force_n is not None
        else float(bbox_3d.prior.max_contact_force_n)
    )

    try:
        from so101.ik_pick import solve_to_target
    except Exception:  # noqa: BLE001
        return fallback

    env = sim_env or Real2SimEnv()
    obj_xyz = (
        np.asarray(pose_base_m, dtype=np.float64).reshape(3)
        if pose_base_m is not None
        else np.array([0.27, 0.0, float(bbox_3d.extent_whd[2]) * 0.5], dtype=np.float64)
    )

    best_plan: GraspPlan | None = None
    prior = bbox_3d.prior
    mass = bbox_3d.estimated_mass_kg()

    for dx, dy in c.lateral_offsets_m:
        cand_xy_mm = ((obj_xyz[0] + dx) * 1000.0, (obj_xyz[1] + dy) * 1000.0)
        for yaw_off in c.yaw_offsets_rad:
            roll_deg = float(np.rad2deg(bbox_3d.yaw_rad + yaw_off))
            hover_q, err_h = solve_to_target(
                (cand_xy_mm[0], cand_xy_mm[1], c.hover_z_mm),
                DEFAULT_HOME_QPOS,
                gripper=c.gripper_open_cmd,
                roll=roll_deg,
            )
            grasp_q, err_g = solve_to_target(
                (cand_xy_mm[0], cand_xy_mm[1], c.grasp_z_mm),
                hover_q,
                gripper=c.gripper_open_cmd,
                roll=roll_deg,
            )
            lift_q, err_l = solve_to_target(
                (cand_xy_mm[0], cand_xy_mm[1], c.lift_z_mm),
                grasp_q,
                gripper=c.gripper_open_cmd,
                roll=roll_deg,
            )
            if max(err_h, err_g, err_l) > 15.0:
                continue

            for g_closed in sorted(c.gripper_closed_candidates):
                try:
                    env.spawn_object_from_bbox(
                        bbox_3d.extent_whd,
                        obj_xyz,
                        yaw_rad=bbox_3d.yaw_rad,
                        friction=max(prior.friction, 2.0),
                        mass=mass,
                    )
                except ImportError:
                    return fallback

                # Align spawned object XY under the MuJoCo jaw midpoint at grasp pose
                # when using a real Real2SimEnv (absorbs URDF-to-MJCF frame offset).
                if hasattr(env, "jaw_center") and hasattr(env, "obj_qadr") and env.data is not None:
                    env.set_arm(grasp_q)
                    jaw_xy = env.jaw_center()[:2]
                    env.data.qpos[env.obj_qadr : env.obj_qadr + 2] = jaw_xy

                env.set_arm(hover_q)
                z0 = float(env.object_pos()[2])
                f1 = env.step_to(grasp_q, n_steps=c.settle_steps)
                close_q = grasp_q.copy()
                close_q[5] = float(g_closed)
                f2 = env.step_to(close_q, n_steps=c.settle_steps)
                lift_closed_q = lift_q.copy()
                lift_closed_q[5] = float(g_closed)
                f3 = env.step_to(lift_closed_q, n_steps=c.settle_steps)
                z1 = float(env.object_pos()[2])

                rise = z1 - z0
                peak_f = max(f1, f2, f3)
                if rise >= c.min_lift_m and peak_f <= max_force:
                    plan = GraspPlan(
                        target_mm=fallback.target_mm,
                        gripper_closed=float(g_closed),
                        approach_qpos=np.asarray(hover_q, dtype=np.float32),
                        yaw_rad=float(bbox_3d.yaw_rad + yaw_off),
                        lift_rise_m=float(rise),
                        peak_contact_force_n=float(peak_f),
                        success=True,
                        reason="sim_verified",
                    )
                    if best_plan is None or plan.peak_contact_force_n < best_plan.peak_contact_force_n:
                        best_plan = plan
                    break  # gentlest closure that succeeded for this pose

    return best_plan or fallback


def export_synthetic_rollout(
    out_dir: str | Path,
    states: np.ndarray,
    actions: np.ndarray,
    *,
    wrist_rgb: np.ndarray | None = None,
    overhead_rgb: np.ndarray | None = None,
    wrist_depth: np.ndarray | None = None,
    fps: int = 15,
    task: str = "real2sim synthetic grasp",
) -> Path:
    """Export a rollout in ``so101/dataset/`` format for ACT/SmolVLA fine-tuning."""
    ep_dir = Path(out_dir)
    ep_dir.mkdir(parents=True, exist_ok=True)
    np.save(ep_dir / "state.npy", np.asarray(states, dtype=np.float32))
    np.save(ep_dir / "action.npy", np.asarray(actions, dtype=np.float32))
    if wrist_depth is not None:
        np.save(ep_dir / "wrist_depth.npy", np.asarray(wrist_depth, dtype=np.uint16))

    meta: dict[str, Any] = {
        "fps": int(fps),
        "n_frames": int(len(states)),
        "task": str(task),
        "synthetic": True,
    }
    (ep_dir / "episode.json").write_text(json.dumps(meta, indent=2) + "\n")

    for name, frames in (("wrist.mp4", wrist_rgb), ("overhead.mp4", overhead_rgb)):
        if frames is not None and len(frames) > 0:
            import cv2  # type: ignore[import-untyped]

            h, w = frames.shape[1], frames.shape[2]
            writer = cv2.VideoWriter(
                str(ep_dir / name),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(fps),
                (int(w), int(h)),
            )
            try:
                for frame in frames:
                    writer.write(cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
    return ep_dir
