"""Teleop record loop: leader actions, follower state + RGB, custom dataset."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from so101.dataset import JOINT_NAMES, EpisodeWriter, SO101Dataset
from so101.hardware import action_dict_from_qpos, qpos_from_obs, rgb_from_obs
from so101.keys import KeySource


def _load_collection_ik() -> Any | None:
    """Load the IK learner when a checkpoint exists so collection can log it."""
    try:
        from so101.ik_learner import default_checkpoint, load_ik_learner

        path = default_checkpoint()
        if not path.is_file():
            return None
        model = load_ik_learner(path)
        print(f"IK learner on: {path} (tip pose + learned joints saved with each episode)", flush=True)
        return model
    except Exception as exc:  # noqa: BLE001 — collection should continue without IK
        print(f"IK learner unavailable ({exc}); recording joints only", flush=True)
        return None


def _log_ik_frame(writer: EpisodeWriter, model: Any, state: np.ndarray, action: np.ndarray) -> float | None:
    from so101.ik_learner import ik_for_command

    try:
        xyz, pred, err = ik_for_command(model, state, action)
    except Exception as exc:  # noqa: BLE001
        print(f"IK frame skipped ({exc})", flush=True)
        writer.add_ik(np.zeros(3, dtype=np.float32), np.asarray(action, dtype=np.float32), float("nan"))
        return None
    writer.add_ik(xyz, pred, err)
    return err


def _refresh_collection_ik(dataset: SO101Dataset) -> Any | None:
    """Update the IK learner from poses collected so far."""
    try:
        from so101.ik_learner import default_checkpoint, train_ik_learner

        model, metrics = train_ik_learner(
            samples=1200,
            epochs=12,
            dataset_root=dataset.root,
        )
        model.save(default_checkpoint())
        print(
            f"IK learner updated from collection  joint_mae={metrics['joint_mae_deg']:.1f} deg  "
            f"tip_mae={metrics['tip_mae_mm']:.1f} mm",
            flush=True,
        )
        return model
    except Exception as exc:  # noqa: BLE001
        print(f"IK learner update skipped ({exc})", flush=True)
        return None


def _busy_wait(elapsed: float, fps: int, sleep: Callable[[float], None]) -> None:
    leftover = (1.0 / fps) - elapsed
    if leftover > 0:
        sleep(leftover)


def _resolve_record_home(dataset: SO101Dataset) -> np.ndarray | None:
    """Prefer config/home_qpos.yaml, then protocol, else mean episode starts."""
    from so101.config import project_root
    from so101.home import load_home_qpos, mean_start_qpos

    root = project_root()
    configured = load_home_qpos(root)
    if configured is not None:
        return configured
    proto = root / "config" / "eval" / "bag_clip_in_bowl.yaml"
    if proto.is_file():
        try:
            from so101.eval_protocol import load_protocol

            loaded = load_protocol(proto)
            if loaded.home_qpos:
                return np.asarray(loaded.home_qpos, dtype=np.float32)
        except Exception:
            pass
    if dataset.meta.episode_count > 0:
        try:
            return mean_start_qpos(dataset)
        except Exception:
            return None
    return None


def _park_follower_home(
    follower: Any,
    home_qpos: np.ndarray | None,
    *,
    sleep: Callable[[float], None],
) -> None:
    if home_qpos is None:
        print("No home pose available — holding current joints until cameras recover.", flush=True)
        return
    from so101.home import interpolate_to_qpos

    print("Stale camera frame — slowly returning follower to home…", flush=True)
    try:
        interpolate_to_qpos(follower, home_qpos, n_steps=80, dt=0.04, sleep=sleep)
        print("Follower at home. Waiting for fresh ZMQ frames…", flush=True)
    except Exception as exc:  # noqa: BLE001 — keep session alive
        print(f"Home park failed ({exc}); waiting for cameras anyway.", flush=True)


def _wait_for_observation(
    follower: Any,
    *,
    sleep: Callable[[float], None],
    home_qpos: np.ndarray | None,
    retries: int = 120,
    pause_s: float = 0.05,
) -> tuple[Any, bool]:
    """Return ``(obs, did_park)``. Parks to home once on the first stale frame."""
    parked = False
    last: BaseException | None = None
    for attempt in range(max(1, retries)):
        try:
            return follower.get_observation(), parked
        except TimeoutError as e:
            last = e
            if not parked:
                _park_follower_home(follower, home_qpos, sleep=sleep)
                parked = True
            if attempt + 1 >= retries:
                break
            if (attempt + 1) % 20 == 0:
                print(
                    f"Still waiting for fresh ZMQ ({e}) — retry {attempt + 1}/{retries}",
                    flush=True,
                )
            sleep(pause_s)
    assert last is not None
    raise last


def run_record_loop(
    *,
    dataset: SO101Dataset,
    follower: Any,
    leader: Any,
    camera_name: str | None = None,
    camera_names: list[str] | None = None,
    fps: int,
    keys: KeySource,
    num_episodes: int | None = None,
    depth_source: Any | None = None,
    depth_camera_name: str = "wrist",
    depth_camera_names: list[str] | None = None,
    home_qpos: np.ndarray | None = None,
    condition: str = "",
    sleep: Callable[[float], None] = time.sleep,
    sim: bool = False,
    on_episode_start: Callable[[], None] | None = None,
    use_ik: bool = True,
) -> int:
    """Record until num_episodes are saved (or until q). Returns saved count."""
    names = list(camera_names) if camera_names else [str(camera_name)]
    depth_names = list(depth_camera_names) if depth_camera_names else (
        list(dataset.meta.depth_names()) if dataset.meta.use_depth else []
    )
    if not depth_names and dataset.meta.use_depth:
        depth_names = [depth_camera_name]
    if home_qpos is None:
        home_qpos = _resolve_record_home(dataset)
    saved = 0
    phase = "record"
    index = dataset.next_episode_index()
    from so101.dataset.tags import collection_tags

    tags = collection_tags(condition=condition, sim=bool(sim))
    ik_model = _load_collection_ik() if use_ik else None
    if on_episode_start is not None:
        on_episode_start()
    writer = EpisodeWriter(dataset, index, tags=tags)
    print(
        f"Recording episode {index:06d}  Space=start  C=save  B=redo  A=quit",
        flush=True,
    )

    while True:
        t0 = time.perf_counter()
        try:
            obs, did_park = _wait_for_observation(follower, sleep=sleep, home_qpos=home_qpos)
        except TimeoutError:
            if phase == "record":
                writer.abort()
                print(
                    f"Quit: cameras stayed stale; discarded unfinished episode {index:06d}",
                    flush=True,
                )
            else:
                print("Quit: cameras stayed stale during reset.", flush=True)
            break
        if did_park and phase == "record":
            # Drop any frames captured before the stall; restart the same index.
            writer.abort()
            writer = EpisodeWriter(dataset, index, tags=tags)
            print(
                f"Camera stall — discarded in-progress episode {index:06d}; "
                "recording restarts when you continue teleop (C=save B=redo A=quit)",
                flush=True,
            )
        action = leader.get_action()
        sent = follower.send_action(action)
        depths: dict[str, np.ndarray] | None = None
        if dataset.meta.use_depth and depth_source is not None:
            depths = {}
            for dname in depth_names:
                z = depth_source.latest_depth(dname)
                if z is None and phase == "record":
                    z = depth_source.wait_for_depth(dname, timeout_s=2.0)
                if z is not None:
                    depths[dname] = z
        if phase == "record":
            if dataset.meta.use_depth:
                if depth_source is None:
                    raise RuntimeError("depth_source required when recording with use_depth")
                if depths is None or any(n not in depths for n in depth_names):
                    raise RuntimeError(f"No depth frame yet for {depth_names!r}")
            state = qpos_from_obs(obs)
            commanded = qpos_from_obs(sent if sent is not None else action)
            writer.add_frame(
                state=state,
                action=commanded,
                timestamp=time.time(),
                images={name: rgb_from_obs(obs, name) for name in names},
                depths=depths,
            )
            if ik_model is not None:
                ik_err = _log_ik_frame(writer, ik_model, state, commanded)
                if ik_err is not None and writer.num_frames % 15 == 1:
                    print(f"IK tip error {ik_err:.1f} mm", flush=True)
            from so101.live_viz import publish_live_joints

            publish_live_joints(
                qpos_from_obs(obs),
                qpos_from_obs(sent if sent is not None else action),
            )
        key = keys.poll()
        # Space=start episode, C=success/save, B=failure/redo, A=invalid/quit
        # Legacy: n/r/q still accepted.
        if phase == "record":
            if key in {"c", "n"}:
                writer.save()
                saved += 1
                print(f"Saved episode {index:06d} ({saved} total)", flush=True)
                if ik_model is not None:
                    from so101.config import project_root

                    data_root = (project_root() / "data" / "datasets").resolve()
                    try:
                        under_data = dataset.root.resolve().is_relative_to(data_root)
                    except AttributeError:
                        under_data = str(dataset.root.resolve()).startswith(str(data_root))
                    if under_data:
                        updated = _refresh_collection_ik(dataset)
                        if updated is not None:
                            ik_model = updated
                if num_episodes is not None and saved >= num_episodes:
                    break
                phase = "reset"
                print(
                    "Reset the scene, then Space for the next episode (A to stop)",
                    flush=True,
                )
            elif key in {"b", "r"}:
                writer.abort()
                writer = EpisodeWriter(dataset, index, tags=tags)
                print(f"Redo episode {index:06d} (failure)", flush=True)
            elif key in {"a", "q"}:
                writer.abort()
                print("Quit without saving the current episode (invalid)", flush=True)
                break
        else:
            if key in {" ", "c", "n"}:
                index = dataset.next_episode_index()
                if on_episode_start is not None:
                    on_episode_start()
                writer = EpisodeWriter(dataset, index, tags=tags)
                phase = "record"
                print(
                    f"Recording episode {index:06d}  Space=start  C=save  B=redo  A=quit",
                    flush=True,
                )
            elif key in {"a", "q"}:
                print("Stopped after reset", flush=True)
                break
        _busy_wait(time.perf_counter() - t0, fps, sleep)

    return saved


def record_from_sim(
    *,
    dataset_name: str = "so101_bag_clip_sim_teleop",
    num_episodes: int = 50,
    task: str = "Place bag clip in bowl",
    condition: str = "",
    confirm: bool = True,
    sim_viewer: bool = False,
    use_depth: bool = True,
    cameras: str = "wrist,overhead,base",
    fps: int = 15,
    height: int = 480,
    width: int = 640,
    mock_leader: bool = False,
    hub_path: str = "",
    auto_frames: int | None = None,
    use_ik: bool = True,
) -> int:
    """Leader (or mock) teleop → MuJoCo Pinc EE follower → EpisodeWriter.

    ``auto_frames``: when set (typically with ``mock_leader``), save after N
    frames then quit — for non-interactive smoke tests.
    """
    import os
    import sys

    from so101.config import load_ports, project_root
    from so101.dataset import DatasetMeta, compute_stats, write_stats
    from so101.hardware import make_leader
    from so101.keys import OperatorKeys
    from so101.sim.bag_clip_env import TELEOP_CAMERAS
    from so101.sim.follower import DEFAULT_HUB_PATH, SimFollower, ensure_mjpython_for_viewer

    if sim_viewer:
        ensure_mjpython_for_viewer()

    if "MUJOCO_GL" not in os.environ and sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"

    cam_list = [c.strip() for c in (cameras or "").split(",") if c.strip()]
    if not cam_list:
        cam_list = list(TELEOP_CAMERAS.keys())
    sim_cam_map = {n: TELEOP_CAMERAS.get(n, n if n != "wrist" else "wrist_cam") for n in cam_list}
    # Always include wrist.
    if "wrist" not in sim_cam_map:
        sim_cam_map = {"wrist": "wrist_cam", **sim_cam_map}
        cam_list = ["wrist", *[c for c in cam_list if c != "wrist"]]

    depth_names = ["wrist"] if use_depth else []
    root = project_root() / "data" / "datasets" / dataset_name
    fresh_meta = DatasetMeta(
        name=dataset_name,
        fps=int(fps),
        joint_names=list(JOINT_NAMES),
        camera_name="wrist",
        camera_names=tuple(cam_list),
        camera_width=int(width),
        camera_height=int(height),
        task=task,
        episode_count=0,
        use_depth=bool(use_depth),
        depth_camera_name="wrist",
        depth_camera_names=tuple(depth_names),
    )
    if (root / "meta.json").is_file():
        dataset = SO101Dataset(root)
        if dataset.meta.episode_count == 0:
            dataset = SO101Dataset.create(root, fresh_meta)
        else:
            print(f"Resuming {root} with {dataset.meta.episode_count} episodes", flush=True)
            cam_list = list(dataset.meta.names())
            use_depth = bool(dataset.meta.use_depth)
            depth_names = list(dataset.meta.depth_names())
            fps = int(dataset.meta.fps)
            height = int(dataset.meta.camera_height)
            width = int(dataset.meta.camera_width)
    else:
        dataset = SO101Dataset.create(root, fresh_meta)

    remaining = num_episodes - dataset.meta.episode_count
    if remaining < 1:
        print(f"Already have {dataset.meta.episode_count} episodes (target {num_episodes})")
        return 0

    print(
        f"SIM TELEOP  dataset={root}  this_run={remaining}  "
        f"cams={cam_list}  depth={use_depth}  pinc_mujoco=True",
        flush=True,
    )
    if mock_leader:
        print("Leader: MOCK (scripted open/close + hold) — no USB leader required", flush=True)
    else:
        print("LEADER ONLY: plug leader USB / 12V. Follower arm stays unpowered.", flush=True)
    if confirm:
        input("Confirm, then press Enter (Ctrl-C to abort) ")

    home_qpos = _resolve_record_home(dataset)
    hub = (hub_path or "").strip() or DEFAULT_HUB_PATH
    follower = SimFollower(
        sim_task="bag_clip",
        hub_path=hub,
        episode_length=max(900, int(fps) * 120),
        height=int(height),
        width=int(width),
        fps=int(fps),
        clamp_to_calibration=True,
        joint_noise=0.0,
        bowl_pos_noise=(0.01, 0.01, 0.0),
        clip_pos_noise=(0.01, 0.01, 0.0),
        clip_yaw_noise=0.2,
        camera_pos_noise=(0.0, 0.0, 0.0),
        cameras=sim_cam_map,
        pinc_mujoco=True,
        clip_slot="left",
    )
    follower.connect()
    if sim_viewer:
        follower.open_viewer()

    if mock_leader:
        leader = _MockLeader(home_qpos=home_qpos, fps=int(fps))
    else:
        ports = load_ports()
        leader = make_leader(ports)
        leader.connect()

    depth_source = None
    if use_depth:
        from so101.sim.depth import SimDepthSource

        depth_source = SimDepthSource(follower, height=int(height), width=int(width))

    def _reset_ep() -> None:
        follower.reset()
        if home_qpos is not None:
            from so101.hardware import action_dict_from_qpos

            for _ in range(8):
                follower.send_action(action_dict_from_qpos(home_qpos))

    keys_ctx: Any
    if auto_frames is not None and int(auto_frames) > 0:
        keys_ctx = _AutoSaveKeys(save_after=int(auto_frames))
    else:
        keys_ctx = OperatorKeys(allowed={" ", "a", "b", "c", "n", "r", "q"})

    try:
        with keys_ctx as keys:
            saved = run_record_loop(
                dataset=dataset,
                follower=follower,
                leader=leader,
                camera_names=cam_list,
                fps=int(fps),
                keys=keys,
                num_episodes=remaining,
                depth_source=depth_source,
                depth_camera_name="wrist",
                depth_camera_names=depth_names,
                home_qpos=home_qpos,
                condition=condition,
                sim=True,
                on_episode_start=_reset_ep,
                use_ik=use_ik,
            )
    finally:
        if depth_source is not None:
            depth_source.close()
        if not mock_leader:
            try:
                leader.disconnect()
            except Exception:  # noqa: BLE001
                pass
        follower.disconnect()

    if dataset.meta.episode_count > 0:
        write_stats(root, compute_stats(SO101Dataset(root)))
        print(f"Wrote stats.json  episodes={dataset.meta.episode_count}")
    return saved


class _AutoSaveKeys:
    """Emit save then quit after ``save_after`` frames (smoke / CI)."""

    def __init__(self, save_after: int = 45) -> None:
        self._i = 0
        self._save_after = max(2, int(save_after))

    def __enter__(self) -> "_AutoSaveKeys":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def poll(self) -> str | None:
        self._i += 1
        if self._i == self._save_after:
            return "c"
        if self._i == self._save_after + 1:
            return "q"
        return None


class _MockLeader:
    """Scripted leader for smoke tests (no USB). Sweeps gripper open→closed."""

    def __init__(self, home_qpos: np.ndarray | None, fps: int = 15) -> None:
        from so101.home import load_home_qpos
        from so101.config import project_root

        home = home_qpos
        if home is None:
            home = load_home_qpos(project_root())
        if home is None:
            home = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], dtype=np.float32)
        self._home = np.asarray(home, dtype=np.float32).reshape(-1)[:6].copy()
        self._t = 0
        self._fps = max(1, int(fps))

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def get_action(self) -> dict[str, float]:
        # 0–2s open, 2–4s close, then hold closed with slight arm sway.
        t = self._t / float(self._fps)
        self._t += 1
        q = self._home.copy()
        if t < 2.0:
            g = 10.0
        elif t < 4.0:
            g = 10.0 + (t - 2.0) / 2.0 * 80.0
        else:
            g = 90.0
            q[0] = float(self._home[0]) + 5.0 * np.sin(0.5 * (t - 4.0))
        q[5] = g
        return {f"{name}.pos": float(q[i]) for i, name in enumerate(JOINT_NAMES)}


def record_from_env(
    *,
    dataset_name: str = "so101_bag_clip_bowl",
    num_episodes: int = 50,
    task: str = "Place bag clip in bowl",
    condition: str = "",
    confirm: bool = True,
    use_ik: bool = True,
) -> int:
    from so101.config import load_cameras, load_ports, project_root
    from so101.dataset import DatasetMeta, compute_stats, write_stats
    from so101.hardware import make_follower, make_leader
    from so101.home import move_to_rest, resolve_rest_qpos, safe_power_down
    from so101.keys import OperatorKeys

    ports = load_ports()
    cameras = load_cameras()
    cam0 = cameras[0]
    names = [c.name for c in cameras]
    use_depth = cam0.use_depth and cam0.backend == "zmq"
    depth_names = [n for n in names if n in {"wrist", "base"}] if use_depth else []
    if use_depth and not depth_names:
        depth_names = [names[0]]
    depth_name = depth_names[0] if depth_names else "wrist"
    root = project_root() / "data" / "datasets" / dataset_name
    fresh_meta = DatasetMeta(
        name=dataset_name,
        fps=cam0.fps,
        joint_names=list(JOINT_NAMES),
        camera_name=names[0],
        camera_names=tuple(names),
        camera_width=cam0.width,
        camera_height=cam0.height,
        task=task,
        episode_count=0,
        use_depth=use_depth,
        depth_camera_name=depth_name,
        depth_camera_names=tuple(depth_names),
    )
    if (root / "meta.json").is_file():
        dataset = SO101Dataset(root)
        if dataset.meta.episode_count == 0:
            dataset = SO101Dataset.create(root, fresh_meta)
            print(f"Reset empty dataset meta at {root} → cameras={list(names)} depth={use_depth}", flush=True)
        else:
            stored = list(dataset.meta.names())
            if stored != names or bool(dataset.meta.use_depth) != bool(use_depth):
                raise ValueError(
                    f"Dataset at {root} has cameras={stored} use_depth={dataset.meta.use_depth} "
                    f"but camera.env has cameras={names} use_depth={use_depth}. "
                    "Delete the dataset folder or pick a new --dataset name before changing cameras."
                )
            use_depth = dataset.meta.use_depth
            depth_name = dataset.meta.depth_camera_name
            depth_names = list(dataset.meta.depth_names())
            names = stored
            print(f"Resuming {root} with {dataset.meta.episode_count} episodes", flush=True)
    else:
        dataset = SO101Dataset.create(root, fresh_meta)
    remaining = num_episodes - dataset.meta.episode_count
    if remaining < 1:
        print(f"Already have {dataset.meta.episode_count} episodes (target {num_episodes})")
        return 0

    print("BOTH ARMS: follower + leader USB and 12V ON. Omen publisher must be running.")
    print(f"Dataset {root}  this_run={remaining}  target={num_episodes}  task={task!r}")
    if condition.strip():
        print(f"Condition tag: {condition.strip()}")
    print(f"Cameras: {', '.join(names)}  {cam0.width}x{cam0.height}@{cam0.fps}")
    if use_depth:
        print(f"Depth: {depth_names} uint16 from ZMQ (Omen publisher must not use --no-depth)")
    print("Live preview: dashboard http://127.0.0.1:8080  (cameras, depth, joint graphs)", flush=True)
    print("Keys n/r/q work in this terminal or on the dashboard Keys panel.", flush=True)
    print(
        "Script: home → jaw OPEN → continuous pick/place/release → stop immediately (target 20–35s).",
        flush=True,
    )
    if confirm:
        input("Confirm hardware, then press Enter (Ctrl-C to abort) ")

    home_qpos = _resolve_record_home(dataset)
    if home_qpos is not None:
        print(f"Stale-cam home pose ready ({len(home_qpos)} joints)", flush=True)

    follower = make_follower(ports, cameras, with_cameras=True)
    leader = make_leader(ports)
    follower.connect()
    leader.connect()
    depth_source = None
    if use_depth:
        from so101.zmq_rgbd import LatestZMQRGBD

        depth_source = LatestZMQRGBD(cam0.zmq_host, cam0.zmq_port)
        for dname in depth_names:
            print(f"Waiting for depth {dname!r} from {cam0.zmq_host}:{cam0.zmq_port} ...", flush=True)
            depth_source.wait_for_depth(dname, timeout_s=20.0)
        print("Depth stream OK", flush=True)
        try:
            sample = depth_source.latest_depth(depth_name)
            if sample is not None:
                valid = sample[sample > 0]
                if valid.size:
                    med = float(np.median(valid))
                    print(
                        f"Depth check {depth_name}: median={med:.0f} mm "
                        f"(gripper tips are ~140–150 mm from the wrist camera)",
                        flush=True,
                    )
        except Exception as exc:  # noqa: BLE001 — recording can continue
            print(f"Depth check skipped ({exc})", flush=True)
    try:
        move_to_rest(follower, project_root(), fallback=home_qpos, sleep=time.sleep)
        with OperatorKeys(allowed={" ", "a", "b", "c", "n", "r", "q"}) as keys:
            saved = run_record_loop(
                dataset=dataset,
                follower=follower,
                leader=leader,
                camera_names=names,
                fps=cam0.fps,
                keys=keys,
                num_episodes=remaining,
                depth_source=depth_source,
                depth_camera_name=depth_name,
                depth_camera_names=depth_names,
                home_qpos=home_qpos,
                condition=condition,
                use_ik=use_ik,
            )
    finally:
        if depth_source is not None:
            depth_source.close()
        leader.disconnect()
        safe_power_down(follower, resolve_rest_qpos(project_root(), home_qpos), sleep=time.sleep)
        follower.disconnect()

    if dataset.meta.episode_count > 0:
        write_stats(root, compute_stats(SO101Dataset(root)))
        print(f"Wrote stats.json  episodes={dataset.meta.episode_count}")
    return saved
