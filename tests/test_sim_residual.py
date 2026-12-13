"""Stub tests for MuJoCo sim residual adapters (no Hub download / GL required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from so101.dataset.schema import JOINT_NAMES
from so101.hardware import action_dict_from_qpos, qpos_from_obs, rgbs_from_obs
from so101.sim.depth import SimDepthSource
from so101.sim.follower import gym_obs_to_follower_obs
from so101.sim.scripted_base import ScriptedClipReachPolicy, ScriptedCubeReachPolicy


class _StubWorld:
    def __init__(self) -> None:
        self.cube_bodies = [0, 1]
        self.data = type(
            "D",
            (),
            {
                "xpos": np.array(
                    [
                        [0.25, 0.0, 0.015],
                        [0.30, 0.05, 0.015],
                        [0.0, 0.0, 0.0],
                    ],
                    dtype=np.float64,
                )
            },
        )()
        self.model = type("M", (), {})()

    def body_id(self, name: str) -> int:
        return 2 if name == "gripper" else -1


class _StubClipWorld:
    """Bag-clip world with privileged clip_in_bowl / clip_pos."""

    def __init__(self, *, in_bowl: bool = False) -> None:
        self.cube_bodies: list[int] = []
        self._in_bowl = in_bowl
        self._clip = np.array(
            [0.22, 0.125, 0.02] if in_bowl else [0.25, 0.0, 0.006], dtype=np.float64
        )
        self.data = type("D", (), {"xpos": np.zeros((4, 3), dtype=np.float64)})()
        self.model = type("M", (), {})()

    def clip_pos(self) -> np.ndarray:
        return self._clip.copy()

    def clip_in_bowl(self) -> bool:
        return self._in_bowl


class _StubEnv:
    """Minimal gym-like env matching HubEnv obs/action shapes."""

    def __init__(self, h: int = 48, w: int = 64, world: object | None = None) -> None:
        self.h, self.w = h, w
        self._q = np.array([0, -60, 50, 30, 0, 50], dtype=np.float32)
        self._world = world if world is not None else _StubWorld()
        self.action_space = type("A", (), {"shape": (6,)})()

    def _ensure_world(self):
        return self._world

    def _obs(self) -> dict:
        return {
            "agent_pos": self._q.copy(),
            "pixels": {
                "front": np.zeros((self.h, self.w, 3), dtype=np.uint8),
                "wrist": np.full((self.h, self.w, 3), 10, dtype=np.uint8),
            },
        }

    def reset(self, seed: int | None = None, **kwargs):
        _ = seed, kwargs
        success = bool(getattr(self._world, "clip_in_bowl", lambda: False)())
        return self._obs(), {"is_success": success, "clip_in_bowl": success}

    def step(self, action: np.ndarray):
        self._q = np.asarray(action, dtype=np.float32).reshape(6).copy()
        success = bool(getattr(self._world, "clip_in_bowl", lambda: False)())
        reward = 1.0 if success else 0.25
        return self._obs(), reward, success, False, {
            "is_success": success,
            "clip_in_bowl": success,
        }

    def close(self) -> None:
        return None

def test_gym_obs_maps_cameras_and_joints() -> None:
    gym_obs = {
        "agent_pos": np.arange(6, dtype=np.float32),
        "pixels": {
            "front": np.zeros((8, 8, 3), dtype=np.uint8),
            "wrist": np.ones((8, 8, 3), dtype=np.uint8),
        },
    }
    obs = gym_obs_to_follower_obs(gym_obs)
    q = qpos_from_obs(obs)
    np.testing.assert_array_equal(q, np.arange(6, dtype=np.float32))
    imgs = rgbs_from_obs(obs, ["wrist", "overhead", "base"])
    assert imgs[0].shape == (8, 8, 3)
    assert imgs[1].shape == (8, 8, 3)
    assert imgs[2].shape == (8, 8, 3)
    np.testing.assert_array_equal(imgs[1], imgs[2])  # Hub front → overhead, dup base


def test_gym_obs_maps_act_named_cameras() -> None:
    """Bag-clip scene already names cameras like ACT / camera.env."""
    oh = np.full((8, 8, 3), 2, dtype=np.uint8)
    base = np.full((8, 8, 3), 3, dtype=np.uint8)
    wrist = np.full((8, 8, 3), 4, dtype=np.uint8)
    obs = gym_obs_to_follower_obs(
        {
            "agent_pos": np.zeros(6, dtype=np.float32),
            "pixels": {"wrist": wrist, "overhead": oh, "base": base},
        }
    )
    imgs = rgbs_from_obs(obs, ["wrist", "overhead", "base"])
    np.testing.assert_array_equal(imgs[0], wrist)
    np.testing.assert_array_equal(imgs[1], oh)
    np.testing.assert_array_equal(imgs[2], base)
    assert not np.array_equal(imgs[1], imgs[2])


def test_under_mjpython_non_darwin() -> None:
    import sys
    from so101.sim.follower import ensure_mjpython_for_viewer, under_mjpython

    if sys.platform != "darwin":
        assert under_mjpython() is True
    # No-op when already satisfied or when mjpython missing after guard — must not raise.
    if under_mjpython():
        ensure_mjpython_for_viewer()


def test_sim_follower_step_roundtrip() -> None:
    from so101.sim.follower import SimFollower

    follower = SimFollower(env=_StubEnv(), clamp_to_calibration=False)
    follower.connect()
    assert follower.open_viewer() is False  # stub has no MuJoCo world
    obs = follower.get_observation()
    q0 = qpos_from_obs(obs)
    cmd = q0.copy()
    cmd[0] += 1.5
    follower.send_action(action_dict_from_qpos(cmd))
    q1 = qpos_from_obs(follower.get_observation())
    assert abs(float(q1[0]) - float(cmd[0])) < 1e-5
    follower.disconnect()


def test_sim_depth_fallback_uint16() -> None:
    from so101.sim.follower import SimFollower

    follower = SimFollower(env=_StubEnv(h=32, w=40), clamp_to_calibration=False)
    follower.connect()

    # Patch privileged distance; force render path to fail by clearing renderer.
    follower.ee_to_nearest_cube_mm = lambda: 123.0  # type: ignore[method-assign]
    follower.ee_to_clip_mm = lambda: None  # type: ignore[method-assign]
    depth = SimDepthSource(follower, height=32, width=40)
    # No mujoco renderer on stub → fallback ROI.
    frame = depth.latest_depth("wrist")
    assert frame is not None
    assert frame.dtype == np.uint16
    assert frame.shape == (32, 40)
    assert int(frame.max()) == 123
    depth.close()
    follower.disconnect()


def test_scripted_base_returns_six_dof() -> None:
    from so101.sim.follower import SimFollower

    follower = SimFollower(env=_StubEnv(), clamp_to_calibration=False)
    follower.connect()
    # Stub nearest-cube helpers (mujoco name lookup unavailable).
    follower.gripper_pos = lambda: np.array([0.2, 0.0, 0.15])  # type: ignore[method-assign]
    follower.nearest_cube_xy = lambda: np.array([0.25, 0.02])  # type: ignore[method-assign]
    policy = ScriptedCubeReachPolicy(follower)
    st = qpos_from_obs(follower.get_observation())
    out = policy.select_action(None, st)
    assert out.shape == (len(JOINT_NAMES),)
    assert out.dtype == np.float32
    follower.disconnect()


def test_scripted_clip_reach() -> None:
    from so101.sim.follower import SimFollower

    follower = SimFollower(
        env=_StubEnv(world=_StubClipWorld(in_bowl=False)),
        clamp_to_calibration=False,
    )
    follower.connect()
    follower.gripper_pos = lambda: np.array([0.2, 0.0, 0.15])  # type: ignore[method-assign]
    policy = ScriptedClipReachPolicy(follower)
    st = qpos_from_obs(follower.get_observation())
    out = policy.select_action(None, st)
    assert out.shape == (len(JOINT_NAMES),)
    assert follower.clip_in_bowl() is False
    follower.disconnect()


def test_clip_in_bowl_info() -> None:
    from so101.sim.follower import SimFollower

    follower = SimFollower(
        env=_StubEnv(world=_StubClipWorld(in_bowl=True)),
        clamp_to_calibration=False,
    )
    follower.connect()
    assert follower.clip_in_bowl() is True
    xy = follower.nearest_clip_xy()
    assert xy is not None and xy.shape == (2,)
    follower.disconnect()


def test_open_sim_replay_dataset_and_replay_actions(tmp_path: Path) -> None:
    from so101.dataset import EpisodeWriter, SO101Dataset
    from so101.dataset.tags import sim_replay_tags
    from so101.replay import replay_episode
    from so101.sim.replay_export import open_sim_replay_dataset

    ds = open_sim_replay_dataset(
        name="sim_bag_clip_replay_unit",
        fps=15,
        width=32,
        height=24,
        root=tmp_path,
    )
    assert ds.meta.names() == ("wrist",)
    idx = ds.next_episode_index()
    writer = EpisodeWriter(ds, idx, source="sim_replay", tags=sim_replay_tags("scripted"))
    for i in range(4):
        q = np.zeros(6, dtype=np.float32)
        q[0] = float(i)
        a = q.copy()
        a[0] += 1.0
        img = np.zeros((24, 32, 3), dtype=np.uint8)
        writer.add_frame(state=q, action=a, timestamp=i / 15.0, images={"wrist": img})
    writer.save()
    ep = SO101Dataset(ds.root).load_episode(idx)
    assert ep.num_frames == 4

    class _Fake:
        def __init__(self) -> None:
            self.n = 0

        def send_action(self, _action: dict[str, float]) -> None:
            self.n += 1

    fake = _Fake()
    replay_episode(fake, ep, fps=1000, sleep=lambda _t: None)
    assert fake.n == 4


def test_calibration_joint_limits_and_clamp(tmp_path: Path) -> None:
    from so101.sim.calibration import (
        clamp_qpos,
        joint_limits_from_calibration,
        load_follower_calibration,
    )
    from so101.sim.follower import SimFollower

    cal = {
        "shoulder_pan": {
            "id": 1,
            "drive_mode": 0,
            "homing_offset": 0,
            "range_min": 1000,
            "range_max": 3000,
        },
        "shoulder_lift": {
            "id": 2,
            "drive_mode": 0,
            "homing_offset": 0,
            "range_min": 1000,
            "range_max": 3000,
        },
        "elbow_flex": {
            "id": 3,
            "drive_mode": 0,
            "homing_offset": 0,
            "range_min": 1000,
            "range_max": 3000,
        },
        "wrist_flex": {
            "id": 4,
            "drive_mode": 0,
            "homing_offset": 0,
            "range_min": 1000,
            "range_max": 3000,
        },
        "wrist_roll": {
            "id": 5,
            "drive_mode": 0,
            "homing_offset": 0,
            "range_min": 0,
            "range_max": 4095,
        },
        "gripper": {
            "id": 6,
            "drive_mode": 0,
            "homing_offset": 0,
            "range_min": 2000,
            "range_max": 3000,
        },
    }
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(cal))
    loaded = load_follower_calibration(path)
    assert loaded is not None
    limits = joint_limits_from_calibration(loaded)
    assert limits is not None
    lo, hi = limits
    assert float(lo[5]) == 0.0 and float(hi[5]) == 100.0
    assert float(lo[0]) < 0 < float(hi[0])

    q = np.array([999.0, 0.0, 0.0, 0.0, 0.0, 150.0], dtype=np.float32)
    clamped = clamp_qpos(q, limits)
    assert float(clamped[0]) == float(hi[0])
    assert float(clamped[5]) == 100.0

    env = _StubEnv()
    follower = SimFollower(env=env, calibration_path=path, clamp_to_calibration=True)
    follower.connect()
    out = follower.send_action(action_dict_from_qpos(q))
    assert float(out["shoulder_pan.pos"]) == float(hi[0])
    assert float(out["gripper.pos"]) == 100.0
    follower.disconnect()


def test_resolve_home_joints_reads_config() -> None:
    from so101.config import project_root
    from so101.sim.bag_clip_env import resolve_home_joints

    q = resolve_home_joints(project_root())
    assert q.shape == (6,)
    # Matches config/home_qpos.yaml captured pose (approx).
    assert abs(float(q[1]) + 104.220) < 0.5


def test_pinc_visual_meshes_vendored() -> None:
    from so101.sim.pinc_visual import pinc_mesh_dir

    d = pinc_mesh_dir()
    assert d.is_dir()
    for name in (
        "gripper_hand_w_motor_simple.stl",
        "gripper_left_finger_simple.stl",
        "gripper_right_finger_simple.stl",
    ):
        assert (d / name).is_file(), name


def test_expand_limits_allows_home() -> None:
    """Menagerie ±100° would clip home; expander must widen ranges."""
    import types

    from so101.sim.bag_clip_env import _expand_limits_for_home

    home = np.array([-2.725, -104.220, 13.978, 106.681, -4.703, 6.863], dtype=np.float32)

    class _J:
        def __init__(self, i: int) -> None:
            self.id = i

    class _Model:
        def __init__(self) -> None:
            self.jnt_range = np.array(
                [[-1.75, 1.75], [-1.75, 1.75], [-1.69, 1.69], [-1.66, 1.66], [-2.7, 2.8], [-0.17, 1.7]],
                dtype=np.float64,
            )
            self.actuator_ctrlrange = self.jnt_range.copy()

        def joint(self, name: str):
            return _J(JOINT_NAMES.index(name))

        def actuator(self, name: str):
            return _J(JOINT_NAMES.index(name))

    m = _Model()
    _expand_limits_for_home(m, home, margin_deg=5.0)
    assert float(m.jnt_range[1, 0]) <= np.deg2rad(-104.220) - 0.01
    assert float(m.jnt_range[3, 1]) >= np.deg2rad(106.681) + 0.01


def test_hub_env_optional_smoke() -> None:
    """Live bag-clip sim smoke: set SO101_SIM_SMOKE=1 (needs mujoco + Hub)."""
    import os

    if not os.environ.get("SO101_SIM_SMOKE"):
        pytest.skip("set SO101_SIM_SMOKE=1 to run bag-clip sim smoke")
    pytest.importorskip("mujoco")
    from so101.sim.depth import SimDepthSource
    from so101.sim.follower import SimFollower

    follower = SimFollower(
        sim_task="bag_clip",
        episode_length=30,
        height=48,
        width=64,
        fps=30,
        trust_remote_code=True,
    )
    follower.connect()
    obs = follower.get_observation()
    assert set(f"{n}.pos" for n in JOINT_NAMES).issubset(obs)
    q = qpos_from_obs(obs)
    # Home-ish shoulder_lift from calibration home (~-104°), not Hub HOME -60°.
    assert float(q[1]) < -80.0
    assert follower.nearest_clip_xy() is not None
    depth = SimDepthSource(follower, height=48, width=64)
    z = depth.latest_depth("wrist")
    assert z is not None and z.dtype == np.uint16 and z.shape == (48, 64)
    depth.close()
    follower.disconnect()
