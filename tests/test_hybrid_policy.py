"""Tests for HybridGraspPolicy (base + depth grasp)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.depth_grasp import DepthGraspConfig
from so101.hybrid_policy import HybridGraspPolicy


class _StubBase:
    def __init__(self) -> None:
        self.resets = 0
        self.calls = 0

    def reset(self) -> None:
        self.resets += 1

    def select_action(self, image_rgb, state, depth_u16=None):
        self.calls += 1
        out = np.asarray(state, dtype=np.float32).copy()
        out[JOINT_NAMES.index("gripper")] = 80.0
        return out


def test_hybrid_grasp_config_matches_corrected_depth() -> None:
    from so101.grasp_config import load_grasp_config

    cfg = load_grasp_config("config/hybrid_grasp.yaml")
    assert cfg.ignore_gripper_depth is True
    assert cfg.enter_mm == 200.0
    assert cfg.target_mm == 155.0
    assert cfg.preclose_push_mm == 0.0
    assert cfg.fuse_close_err_mm == 14.0
    assert cfg.gripper_open > cfg.gripper_closed
    assert cfg.gripper_closed == 0.0
    assert cfg.gripper_open == 100.0


def test_hybrid_closes_at_corrected_contact_depth() -> None:
    from so101.depth_grasp import DepthGraspController
    from so101.grasp_config import load_grasp_config

    cfg = load_grasp_config("config/hybrid_grasp.yaml")
    cfg.warmup_hold_frames = 0
    cfg.smooth_alpha = 1.0
    cfg.max_gripper_step = 100.0
    cfg.track_enabled = False
    cfg.detect_grasp = False
    ctrl = DepthGraspController(cfg)
    open_state = np.array([0, -100, 0, 0, 0, 80.0], dtype=np.float32)
    far = np.full((48, 64), 340, dtype=np.uint16)
    ctrl.override(open_state, open_state, far)
    assert ctrl.phase == "act_approach"
    near = np.full((48, 64), 155, dtype=np.uint16)
    action = open_state.copy()
    out = ctrl.override(action, open_state, near)
    assert ctrl.phase == "fuse"
    assert float(out[5]) < 80.0
    # Finger-pad depth is no longer the contact reading, so it must not pinch.
    ctrl = DepthGraspController(cfg)
    ctrl.override(open_state, open_state, far)
    finger = np.full((48, 64), 126, dtype=np.uint16)
    out_finger = ctrl.override(action, open_state, finger)
    assert float(out_finger[5]) > 50.0


def test_hybrid_uses_depth_near_object() -> None:
    base = _StubBase()
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=10.0,
        close_gripper=True,
        gripper_closed=11.0,
        hold_close_frames=2,
        gain_deg_per_mm=0.0,
    )
    policy = HybridGraspPolicy(base, grasp_cfg=cfg)
    policy.reset()
    assert base.resets == 1
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    depth = np.full((48, 64), 100, dtype=np.uint16)
    out = policy.select_action(img, state, depth_u16=depth)
    assert out[JOINT_NAMES.index("gripper")] == 11.0
    assert policy.cfg.use_depth is True


def test_depth_only_servos_without_rgb_base(tmp_path) -> None:
    from so101.algorithms.loaders import load_depth_only
    from so101.algorithms.registry import LoadContext

    g = tmp_path / "depth_only.yaml"
    g.write_text(
        "enter_mm: 200\ntarget_mm: 100\ntol_mm: 20\nmin_mm: 40\n"
        "close_gripper: true\ngripper_closed: 1.0\nhold_close_frames: 2\n"
        "track_enabled: false\ndetect_grasp: false\n"
    )
    ctx = LoadContext(
        checkpoint="",
        dataset_name="so101_bag_clip_bowl",
        root=Path("."),
        device="cpu",
        task="test",
        camera_names=("wrist",),
        image_height=48,
        image_width=64,
        grasp_config=str(g),
        policy_base="",
    )
    policy = load_depth_only(ctx)
    assert policy.cfg.use_depth is True
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    state[JOINT_NAMES.index("gripper")] = 55.0
    depth = np.full((48, 64), 100, dtype=np.uint16)
    out = policy.select_action(img, state, depth_u16=depth)
    assert out[JOINT_NAMES.index("gripper")] == policy.grasp.cfg.gripper_closed


def test_hybrid_passthrough_when_far() -> None:
    base = _StubBase()
    cfg = DepthGraspConfig(enter_mm=120.0, target_mm=90.0, binary_gripper=False)
    policy = HybridGraspPolicy(base, grasp_cfg=cfg)
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    state = np.arange(6, dtype=np.float32)
    depth = np.full((48, 64), 500, dtype=np.uint16)
    out = policy.select_action([img, img], state, depth_u16=depth)
    assert out[JOINT_NAMES.index("gripper")] == 80.0
    assert base.calls == 1


def test_hybrid_flushes_action_queue_on_phase_exit() -> None:
    from collections import deque

    class _QueueBase(_StubBase):
        def __init__(self) -> None:
            super().__init__()
            self._action_queue = deque([np.zeros(6, dtype=np.float32) for _ in range(10)])

    base = _QueueBase()
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=10.0,
        close_gripper=True,
        gripper_closed=11.0,
        hold_close_frames=1,
        detect_grasp=False,
        gain_deg_per_mm=0.0,
    )
    policy = HybridGraspPolicy(base, grasp_cfg=cfg, flush_on_exit=True)
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    depth = np.full((48, 64), 100, dtype=np.uint16)
    policy.select_action(img, state, depth_u16=depth)
    assert policy.grasp.phase == "done"
    assert policy.handback_flushes == 1
    assert len(base._action_queue) == 0
    assert policy.grasp.depth_error_at_closure_mm == 0.0
