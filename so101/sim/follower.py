"""Follower-shaped wrapper around LeRobot EnvHub SO-101 tabletop MuJoCo."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES

DEFAULT_HUB_PATH = (
    "lerobot/so101-tabletop-mujoco@4684f500b94d07194f2c860314c4e27cb9349e8c"
)

_MJPYTHON_REEXEC_ENV = "SO101_MJPYTHON_REEXEC"


def under_mjpython() -> bool:
    """True when this process was launched via MuJoCo's macOS ``mjpython`` trampoline."""
    if sys.platform != "darwin":
        return True
    try:
        from mujoco import viewer as _viewer

        base = getattr(_viewer, "_MjPythonBase", None)
        mj = getattr(_viewer, "_MJPYTHON", None)
        return base is not None and isinstance(mj, base)
    except Exception:  # noqa: BLE001
        return False


def ensure_mjpython_for_viewer() -> None:
    """On macOS, re-exec under ``mjpython`` so ``launch_passive`` can open a GLFW window."""
    if sys.platform != "darwin" or under_mjpython():
        return
    if os.environ.get(_MJPYTHON_REEXEC_ENV) == "1":
        print(
            "[sim] still not under mjpython after re-exec — viewer will fail",
            flush=True,
        )
        return
    candidates: list[Path] = []
    which = shutil.which("mjpython")
    if which:
        candidates.append(Path(which))
    candidates.extend(
        [
            Path(sys.executable).with_name("mjpython"),
            Path(sys.prefix) / "bin" / "mjpython",
        ]
    )
    mjpython = next((p for p in candidates if p.is_file()), None)
    if mjpython is None:
        print(
            "[sim] --sim-viewer needs mjpython on macOS "
            "(conda env lerobot: bin/mjpython next to python)",
            flush=True,
        )
        return
    os.environ[_MJPYTHON_REEXEC_ENV] = "1"
    print(f"[sim] re-exec under mjpython for GLFW viewer → {mjpython}", flush=True)
    main_mod = sys.modules.get("__main__")
    spec = getattr(main_mod, "__spec__", None)
    if spec is not None and spec.name:
        mod_name = spec.name.removesuffix(".__main__")
        cmd = [str(mjpython), "-m", mod_name, *sys.argv[1:]]
    else:
        cmd = [str(mjpython), *sys.argv]
    os.execv(str(mjpython), cmd)

# Map sim / HubEnv pixel keys → real-robot dataset / ACT camera names.
# Bag-clip scene exposes wrist/overhead/base; Hub tabletop uses wrist/front.
_CAMERA_MAP = {
    "wrist": "wrist",
    "wrist_cam": "wrist",
    "overhead": "overhead",
    "base": "base",
    "front": "overhead",  # HubEnv tabletop alias
    "top": "overhead",
}


def make_tabletop_env(
    *,
    hub_path: str = DEFAULT_HUB_PATH,
    episode_length: int = 900,
    height: int = 480,
    width: int = 640,
    fps: int = 30,
    trust_remote_code: bool = True,
) -> Any:
    """Download + import Hub env.py and construct a single ``SO101Env``."""
    from lerobot.envs.utils import _download_hub_file, _import_hub_module

    repo_id, _revision, local_file, _ = _download_hub_file(
        hub_path, bool(trust_remote_code), None
    )
    if not trust_remote_code:
        raise RuntimeError(
            "HubEnv requires trust_remote_code=True (remote env.py). "
            "Re-run with trust enabled after reviewing the pinned commit."
        )
    mod = _import_hub_module(local_file, repo_id)
    kwargs = {
        **getattr(mod, "DEFAULTS", {}),
        "episode_length": int(episode_length),
        "observation_height": int(height),
        "observation_width": int(width),
        "fps": int(fps),
    }
    return mod.SO101Env(**kwargs)


def make_sim_env(
    *,
    sim_task: str = "bag_clip",
    hub_path: str = DEFAULT_HUB_PATH,
    episode_length: int = 900,
    height: int = 480,
    width: int = 640,
    fps: int = 15,
    trust_remote_code: bool = True,
    **kwargs: Any,
) -> Any:
    """Factory: default bag-clip→bowl; ``sim_task=tabletop`` keeps Hub cubes."""
    task = (sim_task or "bag_clip").strip().lower()
    if task in ("tabletop", "cubes", "cube"):
        return make_tabletop_env(
            hub_path=hub_path,
            episode_length=episode_length,
            height=height,
            width=width,
            fps=fps,
            trust_remote_code=trust_remote_code,
        )
    from so101.sim.bag_clip_env import make_bag_clip_env

    return make_bag_clip_env(
        hub_path=hub_path,
        episode_length=episode_length,
        observation_height=height,
        observation_width=width,
        fps=fps,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )


def gym_obs_to_follower_obs(gym_obs: dict[str, Any]) -> dict[str, Any]:
    """Convert HubEnv observation → SO101Follower-style dict."""
    q = np.asarray(gym_obs["agent_pos"], dtype=np.float32).reshape(-1)
    if q.shape[0] != len(JOINT_NAMES):
        raise ValueError(f"agent_pos length {q.shape[0]} != {len(JOINT_NAMES)}")
    out: dict[str, Any] = {f"{name}.pos": float(q[i]) for i, name in enumerate(JOINT_NAMES)}
    pixels = gym_obs.get("pixels") or {}
    if not isinstance(pixels, dict):
        raise TypeError("gym obs pixels must be a dict of camera → HxWx3")
    for src, dst in _CAMERA_MAP.items():
        if src not in pixels:
            continue
        img = np.asarray(pixels[src])
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        # Prefer a dedicated base/overhead frame over HubEnv aliases.
        if dst in out and src in ("front", "top", "wrist_cam"):
            continue
        out[dst] = img
    # Tabletop HubEnv has no base cam — duplicate overhead so 3-cam ACT still loads.
    if "overhead" in out and "base" not in out:
        out["base"] = np.asarray(out["overhead"], dtype=np.uint8).copy()
    if "wrist" not in out and "wrist_cam" in pixels:
        img = np.asarray(pixels["wrist_cam"])
        out["wrist"] = (
            img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)
        )
    return out


class SimFollower:
    """``get_observation`` / ``send_action`` compatible with residual RL loop."""

    def __init__(
        self,
        env: Any | None = None,
        *,
        calibration_path: str | Path | None = None,
        clamp_to_calibration: bool = True,
        **env_kwargs: Any,
    ) -> None:
        from so101.sim.calibration import (
            clamp_qpos,
            joint_limits_from_calibration,
            load_follower_calibration,
        )

        self.env = env if env is not None else make_sim_env(**env_kwargs)
        self._obs: dict[str, Any] | None = None
        self._info: dict[str, Any] = {}
        self._connected = False
        self._viewer: Any | None = None
        self.last_reward: float = 0.0
        self.last_terminated: bool = False
        self.last_truncated: bool = False
        self._clamp_qpos = clamp_qpos
        self._joint_limits = None
        if clamp_to_calibration:
            cal = load_follower_calibration(calibration_path)
            self._joint_limits = joint_limits_from_calibration(cal)
            if self._joint_limits is not None:
                print(
                    "[sim] joint clamps from follower calibration "
                    f"({calibration_path or 'default my_follower_arm.json'})",
                    flush=True,
                )

    def connect(self) -> None:
        self._connected = True
        self.reset()

    def open_viewer(self) -> bool:
        """Open a passive MuJoCo GLFW window synced to this env. Returns True if open."""
        if self._viewer is not None:
            return True
        world = getattr(self.env, "_ensure_world", lambda: None)()
        if world is None or not hasattr(world, "model") or not hasattr(world, "data"):
            print("[sim] viewer skipped — env has no MuJoCo world", flush=True)
            return False
        try:
            import mujoco
            import mujoco.viewer
        except Exception as exc:  # noqa: BLE001
            print(f"[sim] viewer unavailable: {exc}", flush=True)
            return False
        if not isinstance(world.model, mujoco.MjModel):
            print("[sim] viewer skipped — not a live MjModel", flush=True)
            return False
        # Ensure world exists / is reset so the window shows the scene.
        if self._obs is None:
            self.reset()
        if sys.platform == "darwin" and not under_mjpython():
            print(
                "[sim] viewer needs mjpython on macOS — re-run with VIEWER=1 "
                "(script auto-selects mjpython) or: mjpython -m so101 residual-rl --sim --sim-viewer ...",
                flush=True,
            )
            return False
        try:
            self._viewer = mujoco.viewer.launch_passive(world.model, world.data)
        except Exception as exc:  # noqa: BLE001
            print(f"[sim] viewer failed to open: {exc}", flush=True)
            if sys.platform == "darwin":
                print(
                    "[sim] tip: use mjpython (not python) on macOS for --sim-viewer",
                    flush=True,
                )
            self._viewer = None
            return False
        self._sync_viewer()
        print("[sim] MuJoCo viewer open — close the window anytime; training continues", flush=True)
        return True

    def _sync_viewer(self) -> None:
        v = self._viewer
        if v is None:
            return
        try:
            if not v.is_running():
                self._viewer = None
                return
            v.sync()
        except Exception:  # noqa: BLE001
            self._viewer = None

    def close_viewer(self) -> None:
        v = self._viewer
        self._viewer = None
        if v is None:
            return
        try:
            v.close()
        except Exception:  # noqa: BLE001
            pass

    def disconnect(self) -> None:
        self._connected = False
        self.close_viewer()
        close = getattr(self.env, "close", None)
        if callable(close):
            close()

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        gym_obs, info = self.env.reset(seed=seed)
        self._info = dict(info or {})
        self._obs = gym_obs_to_follower_obs(gym_obs)
        self.last_reward = 0.0
        self.last_terminated = False
        self.last_truncated = False
        self._sync_viewer()
        return self._obs

    def get_observation(self) -> dict[str, Any]:
        if self._obs is None:
            return self.reset()
        return self._obs

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        q = np.array(
            [float(action[f"{name}.pos"]) for name in JOINT_NAMES], dtype=np.float32
        )
        q = self._clamp_qpos(q, self._joint_limits)
        gym_obs, reward, terminated, truncated, info = self.env.step(q)
        self._info = dict(info or {})
        self._obs = gym_obs_to_follower_obs(gym_obs)
        self.last_reward = float(reward)
        self.last_terminated = bool(terminated)
        self.last_truncated = bool(truncated)
        self._sync_viewer()
        # Echo clamped command so callers see applied targets.
        return {f"{name}.pos": float(q[i]) for i, name in enumerate(JOINT_NAMES)}

    @property
    def info(self) -> dict[str, Any]:
        return self._info

    def _gripper_xpos(self) -> np.ndarray | None:
        world = getattr(self.env, "_ensure_world", lambda: None)()
        if world is None:
            return None
        try:
            import mujoco

            grip_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
            if grip_id < 0:
                return None
            return np.asarray(world.data.xpos[grip_id], dtype=np.float64).copy()
        except Exception:  # noqa: BLE001
            return None

    def gripper_pos(self) -> np.ndarray | None:
        return self._gripper_xpos()

    def nearest_clip_xy(self) -> np.ndarray | None:
        """World-frame XY of the bag clip (meters)."""
        world = getattr(self.env, "_ensure_world", lambda: None)()
        if world is None:
            return None
        try:
            if hasattr(world, "clip_pos"):
                return np.asarray(world.clip_pos()[:2], dtype=np.float64)
            import mujoco

            clip_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "bag_clip")
            if clip_id < 0:
                return None
            return np.asarray(world.data.xpos[clip_id, :2], dtype=np.float64).copy()
        except Exception:  # noqa: BLE001
            return None

    def ee_to_clip_mm(self) -> float | None:
        grip = self._gripper_xpos()
        world = getattr(self.env, "_ensure_world", lambda: None)()
        if grip is None or world is None:
            return None
        try:
            if hasattr(world, "clip_pos"):
                clip = np.asarray(world.clip_pos(), dtype=np.float64)
            else:
                import mujoco

                clip_id = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, "bag_clip")
                if clip_id < 0:
                    return None
                clip = np.asarray(world.data.xpos[clip_id], dtype=np.float64)
            return float(np.linalg.norm(clip - grip) * 1000.0)
        except Exception:  # noqa: BLE001
            return None

    def clip_in_bowl(self) -> bool:
        world = getattr(self.env, "_ensure_world", lambda: None)()
        if world is None:
            return False
        fn = getattr(world, "clip_in_bowl", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:  # noqa: BLE001
                return False
        return bool(self._info.get("clip_in_bowl") or self._info.get("is_success"))

    def nearest_cube_xy(self) -> np.ndarray | None:
        """World-frame XY of the nearest cube (tabletop) or bag clip (bag_clip task)."""
        clip = self.nearest_clip_xy()
        if clip is not None:
            return clip
        world = getattr(self.env, "_ensure_world", lambda: None)()
        if world is None:
            return None
        try:
            import mujoco

            grip = self._gripper_xpos()
            if grip is None:
                return None
            bodies = getattr(world, "cube_bodies", None) or []
            if not bodies:
                return None
            cubes = np.stack(
                [np.asarray(world.data.xpos[b], dtype=np.float64) for b in bodies]
            )
            d = np.linalg.norm(cubes[:, :2] - grip[:2], axis=1)
            return cubes[int(np.argmin(d)), :2].astype(np.float64)
        except Exception:  # noqa: BLE001
            return None

    def ee_to_nearest_cube_mm(self) -> float | None:
        """EE→clip distance (bag_clip) or EE→nearest cube (tabletop), millimeters."""
        d_clip = self.ee_to_clip_mm()
        if d_clip is not None:
            return d_clip
        grip = self._gripper_xpos()
        world = getattr(self.env, "_ensure_world", lambda: None)()
        if grip is None or world is None:
            return None
        try:
            bodies = getattr(world, "cube_bodies", None) or []
            if not bodies:
                return None
            cubes = np.stack(
                [np.asarray(world.data.xpos[b], dtype=np.float64) for b in bodies]
            )
            d = float(np.min(np.linalg.norm(cubes - grip, axis=1)))
            return d * 1000.0
        except Exception:  # noqa: BLE001
            return None
