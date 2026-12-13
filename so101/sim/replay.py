"""Open-loop replay of saved episode actions in MuJoCo (verify before real arm)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from so101.hardware import action_dict_from_qpos, qpos_from_obs
from so101.replay import replay_episode


def _episode_indices(ds: Any, episode: int | None, max_episodes: int | None) -> list[int]:
    n = int(ds.meta.episode_count)
    if n <= 0:
        return []
    if episode is not None:
        if episode < 0 or episode >= n:
            raise IndexError(f"Episode {episode} does not exist (count={n})")
        return [int(episode)]
    end = n if max_episodes is None else min(n, int(max_episodes))
    return list(range(end))


def replay_episode_in_sim(
    follower: Any,
    episode: Any,
    fps: int,
    *,
    sleep: Callable[[float], None] = time.sleep,
    record_wrist: list[np.ndarray] | None = None,
    settle_steps: int = 8,
) -> dict[str, float]:
    """Reset sim near episode start state, then open-loop ``action.npy``.

    Returns tracking error stats (deg / gripper %).
    """
    start = np.asarray(episode.state[0], dtype=np.float32).reshape(-1)[:6]
    # Hard-set home for this episode when the env supports it.
    env = getattr(follower, "env", None)
    if env is not None and hasattr(env, "initial_joints"):
        env.initial_joints = start.copy()
    follower.reset()
    # Drive to start pose briefly so dynamics settle near recorded state[0].
    for _ in range(max(0, int(settle_steps))):
        follower.send_action(action_dict_from_qpos(start))
        if sleep is not time.sleep:
            sleep(0.0)
        else:
            sleep(1.0 / max(1, int(fps)))

    errs: list[np.ndarray] = []
    dt = 1.0 / max(1e-3, float(fps))
    for i in range(episode.num_frames):
        t0 = time.perf_counter()
        cmd = np.asarray(episode.action[i], dtype=np.float32).reshape(-1)[:6]
        follower.send_action(action_dict_from_qpos(cmd))
        obs = follower.get_observation()
        q = qpos_from_obs(obs)
        errs.append(np.abs(q - cmd))
        if record_wrist is not None:
            wrist = obs.get("wrist")
            if wrist is not None:
                record_wrist.append(np.asarray(wrist, dtype=np.uint8).copy())
        leftover = dt - (time.perf_counter() - t0)
        if leftover > 0:
            sleep(leftover)

    stack = np.stack(errs, axis=0) if errs else np.zeros((1, 6), dtype=np.float32)
    return {
        "mean_abs_err_deg": float(stack[:, :5].mean()),
        "max_abs_err_deg": float(stack[:, :5].max()),
        "mean_abs_err_grip": float(stack[:, 5].mean()),
        "max_abs_err_grip": float(stack[:, 5].max()),
        "frames": float(episode.num_frames),
    }


def replay_dataset_in_sim(
    *,
    dataset_name: str = "sim_bag_clip_replay",
    episode: int | None = None,
    max_episodes: int | None = None,
    hub_path: str = "",
    sim_task: str = "bag_clip",
    viewer: bool = False,
    realtime: bool = True,
    save_videos: bool = True,
    output_dir: str | Path = "",
    trust_remote_code: bool = True,
) -> int:
    """Replay one/all dataset episodes in MuJoCo. Returns episodes played."""
    import os
    import sys

    from so101.config import project_root
    from so101.dataset import SO101Dataset
    from so101.dataset.video import write_mp4
    from so101.sim.follower import DEFAULT_HUB_PATH, SimFollower

    root = project_root()
    ds = SO101Dataset(root / "data" / "datasets" / dataset_name)
    idxs = _episode_indices(ds, episode, max_episodes)
    if not idxs:
        print(f"No episodes in {dataset_name}", flush=True)
        return 0

    if bool(viewer):
        if sys.platform.startswith("linux"):
            os.environ["MUJOCO_GL"] = "glfw"
        from so101.sim.follower import ensure_mjpython_for_viewer

        ensure_mjpython_for_viewer()
    elif "MUJOCO_GL" not in os.environ and sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"

    hub = (hub_path or "").strip() or DEFAULT_HUB_PATH
    out = Path(output_dir) if str(output_dir).strip() else (
        root / "outputs" / "sim_replay" / dataset_name
    )
    if save_videos:
        out.mkdir(parents=True, exist_ok=True)

    fps = int(ds.meta.fps)
    h, w = int(ds.meta.camera_height), int(ds.meta.camera_width)
    # Long enough for the longest episode in this batch.
    max_frames = max(ds.load_episode(i).num_frames for i in idxs)
    follower = SimFollower(
        sim_task=(sim_task or "bag_clip").strip().lower(),
        hub_path=hub,
        episode_length=max(max_frames + 60, 120),
        height=h,
        width=w,
        fps=fps,
        trust_remote_code=bool(trust_remote_code),
        clamp_to_calibration=True,
    )
    follower.connect()
    if bool(viewer):
        follower.open_viewer()

    sleep: Callable[[float], None] = time.sleep if realtime else (lambda _t: None)
    print(
        f"Sim replay: dataset={dataset_name}  episodes={idxs}  fps={fps}  "
        f"realtime={realtime}  viewer={viewer}",
        flush=True,
    )
    played = 0
    try:
        for ep_i in idxs:
            ep = ds.load_episode(ep_i)
            frames: list[np.ndarray] | None = [] if save_videos else None
            print(
                f"Episode {ep_i:06d}  frames={ep.num_frames}  "
                f"(~{ep.num_frames / max(1, fps):.1f}s)",
                flush=True,
            )
            stats = replay_episode_in_sim(
                follower, ep, fps, sleep=sleep, record_wrist=frames
            )
            played += 1
            print(
                f"  done  mean|err| arm={stats['mean_abs_err_deg']:.2f}°  "
                f"grip={stats['mean_abs_err_grip']:.2f}  "
                f"max arm={stats['max_abs_err_deg']:.2f}°",
                flush=True,
            )
            if frames and save_videos:
                path = out / f"ep{ep_i:06d}_wrist.mp4"
                write_mp4(path, frames, fps)
                print(f"  wrist video → {path}", flush=True)
    finally:
        follower.disconnect()

    print(f"Sim replay finished: {played} episode(s)", flush=True)
    if save_videos:
        print(f"Videos → {out}", flush=True)
    return played


def replay_from_env(
    *,
    dataset_name: str = "so101_bag_clip_bowl",
    episode: int = 0,
    confirm: bool = True,
    sim: bool = False,
    all_episodes: bool = False,
    max_episodes: int | None = None,
    viewer: bool = False,
    realtime: bool = True,
    save_videos: bool = True,
    sim_task: str = "bag_clip",
    hub_path: str = "",
) -> int:
    """Hardware or MuJoCo open-loop replay entry."""
    if sim:
        return replay_dataset_in_sim(
            dataset_name=dataset_name,
            episode=None if all_episodes else int(episode),
            max_episodes=max_episodes,
            hub_path=hub_path,
            sim_task=sim_task,
            viewer=bool(viewer),
            realtime=bool(realtime),
            save_videos=bool(save_videos),
        )

    # Real arm: one episode (existing behaviour).
    from so101.config import load_ports, project_root
    from so101.dataset import SO101Dataset
    from so101.hardware import make_follower
    from so101.home import install_shutdown_interrupt, resolve_rest_qpos, safe_power_down

    install_shutdown_interrupt()
    ports = load_ports()
    proj = project_root()
    ds = SO101Dataset(proj / "data" / "datasets" / dataset_name)
    if all_episodes:
        idxs = _episode_indices(ds, None, max_episodes)
    else:
        idxs = _episode_indices(ds, episode, None)
    if not idxs:
        print(f"No episodes in {dataset_name}", flush=True)
        return 0

    print("FOLLOWER ONLY: USB + 12V ON. Leader can be OFF. Clear the workspace.")
    print(f"Replay dataset={dataset_name} episodes={idxs} fps={ds.meta.fps}")
    if confirm:
        input("Confirm hardware, then press Enter (Ctrl-C to abort) ")

    follower = make_follower(ports, camera=None, with_cameras=False)
    follower.connect()
    rest_pose = ds.load_episode(idxs[0]).state[0]
    played = 0
    try:
        for ep_i in idxs:
            ep = ds.load_episode(ep_i)
            print(f"Episode {ep_i:06d} frames={ep.num_frames}", flush=True)
            replay_episode(follower, ep, ds.meta.fps)
            played += 1
    except KeyboardInterrupt:
        print("\nCtrl-C — parking arm before disconnect.", flush=True)
        raise SystemExit(130) from None
    finally:
        try:
            safe_power_down(follower, resolve_rest_qpos(proj, rest_pose), sleep=time.sleep)
        finally:
            try:
                follower.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"disconnect: {exc}", flush=True)
    return played
