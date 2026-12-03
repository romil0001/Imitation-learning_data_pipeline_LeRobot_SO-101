"""Phase-mix depth gating (offline, no robot)."""

from __future__ import annotations

import numpy as np

from so101.depth_grasp import DepthGraspConfig, DepthGraspController
from so101.rl.dense_reward import DenseDepthReward, DenseDepthRewardConfig
from so101.rl.phase_mix_policy import PhaseMixPolicy
from so101.rl.residual_sac import ResidualSAC, ResidualSACConfig
from so101.rl.train_loop import _should_learn


def _depth(h: int, w: int, fill_mm: int) -> np.ndarray:
    return np.full((h, w), fill_mm, dtype=np.uint16)


class _Base:
    cfg = type("C", (), {"use_depth": False, "depth_camera_name": "wrist"})()

    def select_action(self, image_rgb, state, depth_u16=None):
        del image_rgb, depth_u16
        out = np.asarray(state, dtype=np.float32).copy()
        out[:5] += 5.0
        out[5] = 55.0
        return out


class _FixedAgent:
    """Stand-in ResidualSAC with a fixed residual."""

    def __init__(self, delta: float = 1.0) -> None:
        self.cfg = ResidualSACConfig(hidden=8, device="cpu", max_delta_deg=2.0)
        self._delta = float(delta)

    def act(self, feat, deterministic: bool = True):
        del feat, deterministic
        return np.full(6, self._delta, dtype=np.float32)


def _policy(*, far: float = 280.0, near: float = 180.0, residual: float = 1.5) -> PhaseMixPolicy:
    reward = DenseDepthReward(DenseDepthRewardConfig(target_mm=95.0))
    grasp = DepthGraspController(
        DepthGraspConfig(
            enabled=True,
            enter_mm=near,
            exit_mm=far,
            target_mm=95.0,
            close_gripper=True,
            gripper_closed=2.0,
            track_enabled=False,
        )
    )
    return PhaseMixPolicy(
        _Base(),
        _FixedAgent(residual),  # type: ignore[arg-type]
        reward,
        grasp=grasp,
        explore=False,
        far_enter_mm=far,
        near_enter_mm=near,
        base_scale=1.0,
        residual_scale=1.0,
        low_pass_alpha=0.0,
        approach_dampen_mm=0.0,  # disable for unit tests
        approach_dampen_scale=1.0,
        auto_close=False,
    )


def test_phase_far_no_residual() -> None:
    policy = _policy()
    state = np.zeros(6, dtype=np.float32)
    out = policy.select_action(np.zeros((8, 8, 3), dtype=np.uint8), state, depth_u16=_depth(32, 32, 800))
    assert policy.last_phase == "far"
    assert policy.last_residual is not None
    np.testing.assert_allclose(policy.last_residual, 0.0, atol=1e-6)
    np.testing.assert_allclose(out[:5], 5.0, atol=1e-5)


def test_phase_mid_adds_residual() -> None:
    policy = _policy(residual=1.5)
    state = np.zeros(6, dtype=np.float32)
    out = policy.select_action(np.zeros((8, 8, 3), dtype=np.uint8), state, depth_u16=_depth(32, 32, 220))
    assert policy.last_phase == "mid"
    assert policy.last_residual is not None
    np.testing.assert_allclose(policy.last_residual, 1.5, atol=1e-5)
    np.testing.assert_allclose(out[:5], 5.0 + 1.5, atol=1e-4)


def test_phase_near_uses_grasp() -> None:
    policy = _policy()
    state = np.zeros(6, dtype=np.float32)
    state[5] = 55.0
    out = policy.select_action(np.zeros((8, 8, 3), dtype=np.uint8), state, depth_u16=_depth(32, 32, 100))
    assert policy.last_phase == "near"
    assert policy.last_residual is not None
    np.testing.assert_allclose(policy.last_residual, 0.0, atol=1e-6)
    # Grasp close_gripper engages in enter band → jaw commanded closed.
    assert float(out[5]) <= 10.0


def test_phase_stays_near_while_grasp_busy_even_if_depth_spikes() -> None:
    """Depth spike mid-close must not hand the jaw back to ACT (open/close chatter)."""
    policy = _policy(far=500.0, near=200.0)
    policy.grasp.cfg.hold_close_frames = 40
    policy.grasp.cfg.retry_on_miss = 0
    policy.grasp.cfg.detect_grasp = True
    policy.grasp.cfg.track_enabled = False
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    state = np.array([0, 0, 0, 0, 0, 55], dtype=np.float32)
    out = policy.select_action(img, state, depth_u16=_depth(32, 32, 100))
    assert policy.grasp.phase == "closing"
    assert float(out[5]) == 2.0
    # Depth spikes above near_enter — still near + closed while closing.
    out2 = policy.select_action(img, state, depth_u16=_depth(32, 32, 400))
    assert policy.last_phase == "near"
    assert policy.grasp.phase == "closing"
    assert float(out2[5]) == 2.0


def test_phase_mix_place_after_held_keeps_act_and_closed_jaw() -> None:
    policy = _policy(far=500.0, near=200.0)
    policy.grasp.cfg.place_after_held = True
    policy.grasp.cfg.detect_grasp = True
    policy.grasp.cfg.stall_gap = 4.0
    policy.grasp.cfg.hold_close_frames = 1
    policy.grasp.cfg.retry_on_miss = 0
    policy.grasp.cfg.gripper_closed = 2.0
    policy.grasp.cfg.track_enabled = False
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    # Stall-held close at near depth.
    state = np.array([0, 0, 0, 0, 0, 20], dtype=np.float32)
    policy.select_action(img, state, depth_u16=_depth(32, 32, 100))
    assert policy.grasp.grasp_held is True
    # Lift away (far depth): still place with ACT deltas, jaw locked.
    out = policy.select_action(img, np.zeros(6, dtype=np.float32), depth_u16=_depth(32, 32, 800))
    assert policy.grasp.grasp_held is True
    np.testing.assert_allclose(out[:5], 5.0, atol=1e-4)
    assert float(out[5]) == 2.0


def test_should_learn_mid_only() -> None:
    policy = _policy()
    assert _should_learn(policy, "mid") is True
    assert _should_learn(policy, "far") is False
    assert _should_learn(policy, "near") is False
    plain = type("P", (), {})()
    assert _should_learn(plain, None) is True


def test_phase_mix_rejects_bad_thresholds() -> None:
    try:
        PhaseMixPolicy(
            _Base(),
            ResidualSAC(ResidualSACConfig(hidden=8, device="cpu")),
            far_enter_mm=100.0,
            near_enter_mm=200.0,
        )
    except ValueError as exc:
        assert "near_enter_mm" in str(exc)
    else:
        raise AssertionError("expected ValueError")
