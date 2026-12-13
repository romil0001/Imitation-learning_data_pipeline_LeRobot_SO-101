"""Eval loop: policy.select_action -> follower (no real arms in tests)."""

from __future__ import annotations

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.eval import run_eval_loop
from so101.hardware import qpos_from_obs


class FakeFollower:
    def __init__(self) -> None:
        self.t = 0
        self.sent: list[np.ndarray] = []

    def get_observation(self) -> dict:
        q = np.zeros(6, dtype=np.float32)
        q[0] = float(self.t)
        img = np.zeros((24, 32, 3), dtype=np.uint8)
        obs = {f"{n}.pos": float(q[i]) for i, n in enumerate(JOINT_NAMES)}
        obs["front"] = img
        self.t += 1
        return obs

    def send_action(self, action: dict) -> dict:
        self.sent.append(qpos_from_obs(action))
        return action


class StubPolicy:
    def __init__(self) -> None:
        self.resets = 0
        self.seen_states: list[np.ndarray] = []

    def reset(self) -> None:
        self.resets += 1

    def select_action(self, image_rgb: np.ndarray, state: np.ndarray, depth_u16=None) -> np.ndarray:
        assert image_rgb.shape == (24, 32, 3)
        self.seen_states.append(state.copy())
        out = state.copy()
        out[1] = 42.0
        return out


def test_eval_loop_waits_for_late_depth() -> None:
    class LateDepth:
        def __init__(self) -> None:
            self.ready = False

        def latest_depth(self, name: str):
            del name
            if not self.ready:
                return None
            return np.ones((24, 32), dtype=np.uint16)

        def wait_for_depth(self, name: str, timeout_s: float = 2.0):
            del name, timeout_s
            self.ready = True
            return self.latest_depth("wrist")

    class Writer:
        class dataset:
            class meta:
                @staticmethod
                def names() -> tuple[str, ...]:
                    return ("front",)

                @staticmethod
                def depth_names() -> tuple[str, ...]:
                    return ("wrist",)

        def __init__(self) -> None:
            self.frames = 0

        def add_frame(self, **_kwargs) -> None:
            self.frames += 1

    writer = Writer()
    follower = FakeFollower()
    policy = StubPolicy()
    n = run_eval_loop(
        follower=follower,
        policy=policy,
        camera_name="front",
        fps=15,
        duration_s=999,
        max_steps=2,
        sleep=lambda _s: None,
        depth_source=LateDepth(),
        writer=writer,
    )
    assert n == 2
    assert writer.frames == 2


def test_eval_loop_sends_policy_actions() -> None:
    follower = FakeFollower()
    policy = StubPolicy()
    n = run_eval_loop(
        follower=follower,
        policy=policy,
        camera_name="front",
        fps=15,
        duration_s=999,
        max_steps=5,
        sleep=lambda _s: None,
    )
    assert n == 5
    assert policy.resets == 1
    assert len(follower.sent) == 5
    assert follower.sent[0][1] == 42.0
    assert policy.seen_states[3][0] == 3.0
