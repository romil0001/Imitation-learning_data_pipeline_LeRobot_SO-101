"""Replay every Nth dataset episode on the real robot while recording live overhead vs sim overhead."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from so101.config import load_cameras, load_ports, project_root
from so101.dataset import SO101Dataset
from so101.hardware import action_dict_from_qpos, make_follower, make_lerobot_cameras
from so101.home import install_shutdown_interrupt, resolve_rest_qpos, safe_power_down


def compare_every_n(
    dataset_name: str = "so101_rubiks_cube_bowl_sim_grid225",
    every: int = 15,
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Replay every `every`-th episode on the follower arm and compare sim vs live overhead."""
    from lerobot.cameras.zmq import ZMQCamera

    install_shutdown_interrupt()
    root = project_root()
    ds = SO101Dataset(root / "data" / "datasets" / dataset_name)
    fps = int(ds.meta.fps)
    out_dir = root / "outputs" / "ik_pick" / "live_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    over_cfg = next((c for c in load_cameras() if c.name == "overhead"), None)
    if over_cfg is None:
        raise RuntimeError("No 'overhead' camera configured in config/camera.env")

    cam = ZMQCamera(make_lerobot_cameras([over_cfg])["overhead"])
    follower = make_follower(load_ports(), camera=None, with_cameras=False)

    ep_indices = list(range(0, ds.meta.episode_count, max(1, every)))
    if max_episodes is not None:
        ep_indices = ep_indices[:max_episodes]

    cam.connect()
    follower.connect()
    summary_rows: list[np.ndarray] = []
    videos: list[str] = []
    rest_q = np.array([-2.725, -104.22, 13.978, 106.681, -4.703, 6.863], dtype=np.float32)

    try:
        for ep_idx in ep_indices:
            ep = ds.load_episode(ep_idx)
            sim_frames = ep.load_frames("overhead")
            n = min(ep.num_frames, len(sim_frames))
            pair_frames: list[np.ndarray] = []

            print(f"[live_compare] Replaying ep={ep_idx} ({n} frames @ {fps} fps)...", flush=True)
            last_live_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            for i in range(n):
                t0 = time.perf_counter()
                follower.send_action(action_dict_from_qpos(ep.action[i]))
                try:
                    live_rgb = cam.async_read(timeout_ms=1000)
                    last_live_rgb = live_rgb
                except TimeoutError:
                    live_rgb = last_live_rgb
                sim_bgr = cv2.resize(cv2.cvtColor(sim_frames[i], cv2.COLOR_RGB2BGR), (640, 480))
                live_bgr = cv2.resize(live_rgb, (640, 480))
                cv2.putText(sim_bgr, f"SIM overhead ep{ep_idx} step={i}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(live_bgr, f"LIVE overhead ep{ep_idx} step={i}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                pair_frames.append(np.concatenate([sim_bgr, live_bgr], axis=1))
                leftover = (1.0 / fps) - (time.perf_counter() - t0)
                if leftover > 0:
                    time.sleep(leftover)

            vid_path = out_dir / f"ep_{ep_idx:03d}_sim_vs_live.mp4"
            vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (1280, 480))
            for pf in pair_frames:
                vw.write(pf)
            vw.release()
            videos.append(str(vid_path))

            # Save a 4-keyframe sheet per episode and add mid-grasp/carry to master summary.
            k_idxs = [0, n // 3, (2 * n) // 3, n - 1]
            sheet = np.concatenate([pair_frames[k] for k in k_idxs], axis=0)
            cv2.imwrite(str(out_dir / f"ep_{ep_idx:03d}_sim_vs_live.jpg"), sheet)
            summary_rows.append(cv2.resize(pair_frames[n // 3], (640, 240)))
    finally:
        try:
            safe_power_down(follower, resolve_rest_qpos(root, rest_q), sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[live_compare] follower disconnect: {exc}", flush=True)
            try:
                cam.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"[live_compare] cam disconnect: {exc}", flush=True)

    master_path = out_dir / "sim_vs_live_every15.jpg"
    if summary_rows:
        cols = 2
        while len(summary_rows) % cols != 0:
            summary_rows.append(np.zeros_like(summary_rows[0]))
        grid = np.concatenate(
            [np.concatenate(summary_rows[r : r + cols], axis=1) for r in range(0, len(summary_rows), cols)],
            axis=0,
        )
        cv2.imwrite(str(master_path), grid)

    return {
        "dataset": dataset_name,
        "every": every,
        "replayed_episodes": ep_indices,
        "master_sheet": str(master_path),
        "videos": videos,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="so101_rubiks_cube_bowl_sim_grid225")
    parser.add_argument("--every", type=int, default=15)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(compare_every_n(args.dataset, every=args.every, max_episodes=args.max_episodes), indent=2))
