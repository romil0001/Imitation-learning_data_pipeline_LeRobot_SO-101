"""Open-loop copy of a real dataset into MuJoCo (sim twin episodes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES, DatasetMeta
from so101.hardware import action_dict_from_qpos, qpos_from_obs
from so101.sim.follower import gym_obs_to_follower_obs

# Demo convention on this arm: high gripper % = CLOSED.
# Absolute floors used when the episode has a hard close; soft closes use relative.
_CLOSED_THRESH = 55.0
_OPEN_THRESH = 40.0
_HOLD_FRAMES = 3
_MIN_RISE = 8.0
_TABLE_Z = 0.006

# Dataset cam name → MuJoCo camera name in the bag-clip scene.
_SIM_CAMERAS: dict[str, str] = {
    "wrist": "wrist_cam",
    "overhead": "overhead",
    "base": "base",
}


def grasp_hold_release_indices(
    gripper: np.ndarray,
    *,
    closed_thresh: float | None = None,
    open_thresh: float | None = None,
    hold: int = _HOLD_FRAMES,
) -> tuple[int | None, int | None]:
    """Return (grasp_start, release_start) from gripper % (high=closed).

    Thresholds adapt to each episode: early-frame baseline vs peak close.
    Soft closes that never reach 55% still count as grasps.
    """
    g = np.asarray(gripper, dtype=np.float64).reshape(-1)
    if g.size < hold + 2:
        return None, None

    n0 = max(1, min(40, g.size // 4))
    baseline = float(np.percentile(g[:n0], 25))
    peak = float(np.max(g))
    rise = peak - baseline
    if rise < _MIN_RISE:
        return None, None

    if closed_thresh is None:
        # Prefer absolute when the peak is a clear close; else relative.
        closed_thresh = (
            _CLOSED_THRESH
            if peak >= _CLOSED_THRESH
            else baseline + max(12.0, 0.45 * rise)
        )
    if open_thresh is None:
        open_thresh = (
            _OPEN_THRESH
            if peak >= _CLOSED_THRESH
            else baseline + max(4.0, 0.18 * rise)
        )

    closed = g >= float(closed_thresh)
    grasp: int | None = None
    for i in range(0, g.size - hold + 1):
        if not np.all(closed[i : i + hold]):
            continue
        pre = g[:i]
        if pre.size == 0 or float(np.min(pre)) <= float(open_thresh) + 5.0 or i < 5:
            grasp = int(i)
            break
    if grasp is None:
        for i in range(1, g.size):
            if g[i - 1] < closed_thresh <= g[i]:
                grasp = int(i)
                break
    if grasp is None:
        # Last resort: peak close frame if the rise is real (not episode start).
        peak_i = int(np.argmax(g))
        if peak_i >= 10:
            grasp = peak_i

    if grasp is None:
        return None, None

    # Snap grasp to the tightest close in a short window (better FK clip XY).
    win_end = min(g.size, grasp + max(hold, 12))
    grasp = int(grasp + int(np.argmax(g[grasp:win_end])))

    release: int | None = None
    for i in range(grasp + hold, g.size):
        if g[i] <= float(open_thresh):
            release = int(i)
            break
    # Reject blink closes / start-of-ep noise.
    if release is not None and (release - grasp) < max(12, hold * 4):
        return None, None
    if grasp < 8 and release is not None and release < 25:
        return None, None
    return grasp, release


def _clip_xy_at_grasp(world: Any, joints: np.ndarray) -> np.ndarray:
    """FK grasp joints → table-plane XY under the jaw midpoint."""
    world.set_arm_qpos(joints)
    if hasattr(world, "jaw_midpoint"):
        p = world.jaw_midpoint()
    else:
        p = world.gripper_xpos()
    return np.array([float(p[0]), float(p[1]), _TABLE_Z], dtype=np.float64)


def _resolve_copy_cameras(
    requested: str | list[str] | tuple[str, ...] | None,
    source_names: tuple[str, ...] | list[str],
) -> tuple[str, ...]:
    """Pick dataset camera names to render; default = source ∩ sim scene cams."""
    if requested is None or (isinstance(requested, str) and not requested.strip()):
        names = [n for n in source_names if n in _SIM_CAMERAS]
    elif isinstance(requested, str):
        names = [p.strip() for p in requested.split(",") if p.strip()]
    else:
        names = [str(n).strip() for n in requested if str(n).strip()]
    if not names:
        names = ["wrist"]
    unknown = [n for n in names if n not in _SIM_CAMERAS]
    if unknown:
        raise ValueError(
            f"Unsupported sim-copy cameras {unknown}; available={sorted(_SIM_CAMERAS)}"
        )
    # Keep wrist first for primary camera_name.
    ordered = sorted(names, key=lambda n: (0 if n == "wrist" else 1, n))
    if "wrist" not in ordered:
        ordered = ["wrist", *ordered]
    return tuple(dict.fromkeys(ordered))


def copy_dataset_to_sim(
    *,
    source: str = "so101_bag_clip_bowl_trimmed",
    dest: str = "",
    max_episodes: int | None = None,
    hub_path: str = "",
    sim_task: str = "bag_clip",
    trust_remote_code: bool = True,
    include_depth: bool = False,
    settle_steps: int = 8,
    match_grasp: bool = True,
    use_ik: bool = True,
    cameras: str | list[str] | tuple[str, ...] | None = None,
) -> int:
    """Replay every source episode in sim; write a multi-cam sim twin dataset.

    Actions are copied from the source (optionally IK-retargeted); states/images
    are measured in MuJoCo. Cameras default to the source set that exists in the
    bag-clip scene (typically ``wrist,overhead,base``). When ``match_grasp`` is
    True, the bag clip is placed at the FK jaw-mid XY and welded to the
    gripperframe while jaws are closed. When ``use_ik`` is True, arm joints are
    retargeted so the gripperframe tracks a clip-aligned EE path.
    """
    import os
    import sys

    from so101.config import project_root
    from so101.dataset import EpisodeWriter, SO101Dataset, compute_stats, write_stats
    from so101.sim.follower import DEFAULT_HUB_PATH, SimFollower

    root = project_root()
    src_name = (source or "").strip() or "so101_bag_clip_bowl_trimmed"
    dest_name = (dest or "").strip() or f"{src_name}_sim"
    src = SO101Dataset(root / "data" / "datasets" / src_name)
    n = int(src.meta.episode_count)
    if n <= 0:
        print(f"Source {src_name} has 0 episodes", flush=True)
        return 0
    limit = n if max_episodes is None else min(n, int(max_episodes))

    if "MUJOCO_GL" not in os.environ and sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"

    cam_names = _resolve_copy_cameras(cameras, tuple(src.meta.names()))
    sim_cam_map = {name: _SIM_CAMERAS[name] for name in cam_names}

    fps = int(src.meta.fps)
    h, w = int(src.meta.camera_height), int(src.meta.camera_width)
    dest_root = root / "data" / "datasets" / dest_name
    fresh = DatasetMeta(
        name=dest_name,
        fps=fps,
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_names=cam_names,
        camera_width=w,
        camera_height=h,
        task=str(src.meta.task),
        episode_count=0,
        use_depth=bool(include_depth),
        depth_camera_name="wrist",
        depth_camera_names=("wrist",) if include_depth else (),
    )
    if (dest_root / "meta.json").is_file():
        out = SO101Dataset(dest_root)
        if out.meta.episode_count > 0:
            raise FileExistsError(
                f"{dest_root} already has {out.meta.episode_count} episodes. "
                "Delete it or pick a new --dest name."
            )
        out = SO101Dataset.create(dest_root, fresh)
    else:
        out = SO101Dataset.create(dest_root, fresh)

    hub = (hub_path or "").strip() or DEFAULT_HUB_PATH
    max_frames = max(src.load_episode(i).num_frames for i in range(limit))
    # Zero domain noise for a deterministic twin; clip pose set per episode.
    follower = SimFollower(
        sim_task=(sim_task or "bag_clip").strip().lower(),
        hub_path=hub,
        episode_length=max(max_frames + 80, 120),
        height=h,
        width=w,
        fps=fps,
        trust_remote_code=bool(trust_remote_code),
        clamp_to_calibration=True,
        joint_noise=0.0,
        bowl_pos_noise=(0.0, 0.0, 0.0),
        clip_pos_noise=(0.0, 0.0, 0.0),
        clip_yaw_noise=0.0,
        camera_pos_noise=(0.0, 0.0, 0.0),
        clip_slot="left",
        cameras=sim_cam_map,
    )
    follower.connect()

    depth_src: Any | None = None
    if include_depth:
        from so101.sim.depth import SimDepthSource

        depth_src = SimDepthSource(follower, height=h, width=w)

    tags = [
        "method_sim_copy",
        "framework_so101",
        f"source_{src_name}",
        "open_loop_sim",
        "grasp_matched" if match_grasp else "grasp_unmatched",
        "ik_retarget" if use_ik else "fk_open_loop",
        f"cams_{'_'.join(cam_names)}",
    ]
    print(
        f"Sim-copy {src_name} → {dest_name}  episodes=0..{limit - 1}  "
        f"fps={fps}  cams={list(cam_names)}  depth={include_depth}  "
        f"match_grasp={match_grasp}  use_ik={use_ik}",
        flush=True,
    )
    written = 0
    try:
        for ep_i in range(limit):
            ep = src.load_episode(ep_i)
            start = np.asarray(ep.state[0], dtype=np.float32).reshape(-1)[:6]
            actions = np.asarray(ep.action, dtype=np.float32)
            states = np.asarray(ep.state, dtype=np.float32)
            grasp_i, release_i = grasp_hold_release_indices(states[:, 5])
            if grasp_i is None:
                grasp_i, release_i = grasp_hold_release_indices(actions[:, 5])

            env = getattr(follower, "env", None)
            world = getattr(env, "_ensure_world", lambda: None)() if env is not None else None
            clip_xyz = None
            play = actions[:, :6].copy()
            if match_grasp and world is not None and grasp_i is not None:
                q_grasp = states[grasp_i] if grasp_i < len(states) else actions[grasp_i]
                clip_xyz = _clip_xy_at_grasp(world, q_grasp)
                if use_ik:
                    from so101.sim.ik import retarget_trajectory_ik

                    # Retarget measured states (smoother than actions) onto the clip.
                    play, _targets = retarget_trajectory_ik(
                        world,
                        states[:, :6],
                        clip_xyz,
                        grasp_i,
                    )
                    # Keep gripper command stream from the demo actions.
                    play[:, 5] = actions[:, 5]
                    start = play[0].copy()
                print(
                    f"  grasp@{grasp_i}"
                    + (f" release@{release_i}" if release_i is not None else "")
                    + f"  clip_xy=({clip_xyz[0]:.3f},{clip_xyz[1]:.3f})"
                    + ("  ik=on" if use_ik else "  ik=off"),
                    flush=True,
                )
            elif match_grasp:
                print(f"  no clear grasp event — left-slot clip", flush=True)

            if env is not None and hasattr(env, "initial_joints"):
                env.initial_joints = start.copy()
            follower.reset()
            if world is not None and clip_xyz is not None:
                world.set_clip_pose(clip_xyz, yaw=0.0)
            for _ in range(max(0, int(settle_steps))):
                follower.send_action(action_dict_from_qpos(start))
                if world is not None and clip_xyz is not None:
                    world.set_clip_pose(clip_xyz, yaw=0.0)

            idx = out.next_episode_index()
            writer = EpisodeWriter(out, idx, source="sim_copy", tags=tags)
            print(
                f"Episode {ep_i:06d} → {idx:06d}  frames={ep.num_frames}",
                flush=True,
            )
            for i in range(ep.num_frames):
                cmd = np.asarray(play[i], dtype=np.float32).reshape(-1)[:6]
                follower.send_action(action_dict_from_qpos(cmd))
                # Puppet clip after the arm step, then re-render all cams.
                if (
                    match_grasp
                    and world is not None
                    and clip_xyz is not None
                    and grasp_i is not None
                    and env is not None
                ):
                    if i < grasp_i:
                        world.set_clip_pose(clip_xyz, yaw=0.0)
                    elif release_i is None or i < release_i:
                        world.attach_clip_to_gripper(z_offset=0.0)
                    mapped = gym_obs_to_follower_obs(env._obs(world))
                    follower._obs = mapped
                obs = follower.get_observation()
                q = qpos_from_obs(obs)
                images: dict[str, np.ndarray] = {}
                for name in cam_names:
                    frame = obs.get(name)
                    if frame is None:
                        writer.abort()
                        raise RuntimeError(f"sim copy missing camera {name!r}")
                    images[name] = np.asarray(frame, dtype=np.uint8)
                ts = (
                    float(ep.timestamps[i])
                    if getattr(ep, "timestamps", None) is not None
                    else float(i) / max(1, fps)
                )
                kwargs: dict[str, Any] = {
                    "state": q,
                    "action": cmd,
                    "timestamp": ts,
                    "images": images,
                }
                if depth_src is not None:
                    z = depth_src.latest_depth("wrist")
                    if z is None:
                        writer.abort()
                        raise RuntimeError("sim depth render failed")
                    kwargs["depths"] = {"wrist": np.asarray(z, dtype=np.uint16)}
                writer.add_frame(**kwargs)
            folder = writer.save()
            written += 1
            print(f"  saved → {folder}", flush=True)
    finally:
        if depth_src is not None:
            depth_src.close()
        follower.disconnect()

    if written > 0:
        print("Computing stats…", flush=True)
        write_stats(out.root, compute_stats(out))
    print(f"Sim-copy done: {written} episode(s) → {out.root}", flush=True)
    return written
