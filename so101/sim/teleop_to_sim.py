"""Convert real teleop episodes into a CubeBowlWorld MuJoCo twin dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from so101.config import project_root
from so101.dataset import EpisodeWriter, SO101Dataset, compute_stats, write_stats
from so101.dataset.schema import JOINT_NAMES, DatasetMeta
from so101.sim.cube_bowl import CUBE_HALF_M, CubeBowlWorld, sim_arm_to_live_deg
from so101.sim.cube_pick_check import _hold_command, _jaw_center
from so101.sim.view_match import _close_renderers, _render


def convert_cube_bowl_dataset(
    source: str = "so101_rubiks_cube_bowl",
    dest: str = "so101_rubiks_cube_bowl_sim_full",
    *,
    only_placed: bool = True,
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Replay teleop states in CubeBowlWorld using per-episode scene & grasp frames."""
    root = project_root()
    src = SO101Dataset(root / "data" / "datasets" / source)
    dest_root = root / "data" / "datasets" / dest
    if dest_root.exists():
        shutil.rmtree(dest_root)

    h = int(src.meta.camera_height)
    w_px = int(src.meta.camera_width)
    fps = int(src.meta.fps)
    meta = DatasetMeta(
        name=dest,
        fps=fps,
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_names=["wrist", "overhead"],
        camera_width=w_px,
        camera_height=h,
        task=str(src.meta.task),
        episode_count=0,
        use_depth=False,
    )
    out = SO101Dataset.create(dest_root, meta)

    n_total = int(src.meta.episode_count)
    limit = n_total if max_episodes is None else min(n_total, int(max_episodes))
    world = CubeBowlWorld()
    tags = ["method_teleop_to_sim", "framework_so101", f"source_{source}", "cube_bowl_sim"]

    saved = 0
    skipped = 0
    dists: list[float] = []
    try:
        for ep_i in range(limit):
            ep = src.load_episode(ep_i)
            states = np.asarray(ep.state, dtype=np.float32)
            actions = np.asarray(ep.action, dtype=np.float32)
            closed = np.where(states[:, 5] > 45.0)[0]
            if len(closed) < 5:
                skipped += 1
                continue

            # Place cube and bowl from actual teleop grasp/release frames.
            world.set_arm(states[int(closed[0])])
            cube_xy_m = _jaw_center(world)[:2].copy()
            world.set_arm(states[int(closed[-1])])
            bowl_xy_m = _jaw_center(world)[:2].copy()
            world.set_cube(np.array([cube_xy_m[0], cube_xy_m[1], CUBE_HALF_M], dtype=np.float64))
            world.set_bowl_xy(np.array([bowl_xy_m[0], bowl_xy_m[1]], dtype=np.float64))
            world.set_arm(states[0])

            frames: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
            for i in range(ep.num_frames):
                cmd = np.asarray(states[i], dtype=np.float32).reshape(-1)[:6].copy()
                if cmd[5] > 45.0:
                    cmd[5] = max(float(cmd[5]), 92.0)
                world.step_toward(cmd, steps=6)
                q_deg = sim_arm_to_live_deg(np.rad2deg(world.data.qpos[world.qadr[:5]]))
                q_out = np.array([*q_deg, _hold_command(world)], dtype=np.float32)
                wrist_rgb = _render(world, "wrist_cam", h, w_px)
                over_rgb = _render(world, "overhead", h, w_px)
                if wrist_rgb is None or over_rgb is None:
                    raise RuntimeError("sim render failed")
                ts = (
                    float(ep.timestamps[i])
                    if getattr(ep, "timestamps", None) is not None
                    else float(i) / max(1, fps)
                )
                act_out = np.asarray(actions[i], dtype=np.float32).reshape(-1)[:6]
                frames.append((q_out, act_out, ts, wrist_rgb.copy(), over_rgb.copy()))

            dist_mm = float(np.linalg.norm(world.cube_pos()[:2] - world.bowl_pos()[:2]) * 1000.0)
            end_z_mm = float(world.cube_pos()[2] * 1000.0)
            placed = dist_mm <= 60.0 and end_z_mm >= 18.0
            if only_placed and not placed:
                skipped += 1
                continue

            idx = out.next_episode_index()
            writer = EpisodeWriter(out, idx, source="teleop_to_sim", tags=tags)
            for q_out, act_out, ts, wrist_rgb, over_rgb in frames:
                writer.add_frame(
                    state=q_out,
                    action=act_out,
                    timestamp=ts,
                    images={"wrist": wrist_rgb, "overhead": over_rgb},
                )
            writer.save()
            saved += 1
            dists.append(dist_mm)
            if saved % 10 == 0 or ep_i + 1 == limit:
                print(
                    f"[{ep_i+1}/{limit}] saved={saved} skipped={skipped} last_dist={dist_mm:.1f}mm",
                    flush=True,
                )
    finally:
        _close_renderers()
        world.close()

    if saved > 0:
        write_stats(out.root, compute_stats(out))
    return {
        "source": source,
        "dest": str(dest_root),
        "total_source": limit,
        "saved": saved,
        "skipped": skipped,
        "median_bowl_dist_mm": round(float(np.median(dists)), 1) if dists else None,
    }


if __name__ == "__main__":
    print(json.dumps(convert_cube_bowl_dataset(), indent=2))
