"""Depth grasp servo: metric wrist depth overrides vertical joints near contact."""

from __future__ import annotations

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.depth_grasp import (
    DepthGraspConfig,
    DepthGraspController,
    median_roi_depth_mm,
    nearest_depth_blob,
)


def _depth(h: int, w: int, fill_mm: int, *, invalid: int = 0) -> np.ndarray:
    z = np.full((h, w), fill_mm, dtype=np.uint16)
    z[:2, :] = invalid
    return z


def test_median_roi_depth_center_patch() -> None:
    z = np.zeros((100, 100), dtype=np.uint16)
    z[40:60, 40:60] = 120
    med = median_roi_depth_mm(z, roi_frac=0.2, min_mm=1.0, max_mm=2000.0)
    assert med is not None
    assert abs(med - 120.0) < 1.0


def test_median_roi_ignores_invalid() -> None:
    z = np.zeros((40, 40), dtype=np.uint16)
    assert median_roi_depth_mm(z, roi_frac=0.5, min_mm=1.0, max_mm=2000.0) is None


def test_idle_passthrough_when_far() -> None:
    cfg = DepthGraspConfig(enter_mm=150.0, target_mm=90.0, binary_gripper=False)
    ctrl = DepthGraspController(cfg)
    action = np.array([1, 2, 3, 4, 5, 50], dtype=np.float32)
    state = action.copy()
    out = ctrl.override(action, state, _depth(48, 64, 400))
    np.testing.assert_array_equal(out, action)
    assert ctrl.phase == "idle"


def test_enters_grasp_and_pulls_closer_when_too_far() -> None:
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=10.0,
        gain_deg_per_mm=0.1,
        vertical_joints=("elbow_flex",),
        joint_signs={"elbow_flex": 1.0},
        close_gripper=False,
    )
    ctrl = DepthGraspController(cfg)
    state = np.zeros(6, dtype=np.float32)
    action = np.zeros(6, dtype=np.float32)
    # 150 mm > target 100 → positive error → +elbow_flex with sign +1
    out = ctrl.override(action, state, _depth(48, 64, 150))
    assert ctrl.phase == "grasping"
    ei = JOINT_NAMES.index("elbow_flex")
    assert out[ei] > action[ei]


def test_closes_gripper_when_in_tolerance() -> None:
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=15.0,
        close_gripper=True,
        gripper_closed=12.0,
        hold_close_frames=3,
        detect_grasp=False,
        track_enabled=False,
    )
    ctrl = DepthGraspController(cfg)
    state = np.zeros(6, dtype=np.float32)
    action = np.array([0, 0, 0, 0, 0, 80], dtype=np.float32)
    out = ctrl.override(action, state, _depth(48, 64, 105))
    gi = JOINT_NAMES.index("gripper")
    assert out[gi] == 12.0
    assert ctrl.phase in {"closing", "done"}


def test_done_passthrough_after_hold() -> None:
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=20.0,
        close_gripper=True,
        gripper_closed=10.0,
        hold_close_frames=2,
        gain_deg_per_mm=0.0,
        detect_grasp=False,
        track_enabled=False,
        binary_gripper=False,
    )
    ctrl = DepthGraspController(cfg)
    state = np.zeros(6, dtype=np.float32)
    action = np.array([1, 2, 3, 4, 5, 90], dtype=np.float32)
    ctrl.override(action, state, _depth(48, 64, 100))
    ctrl.override(action, state, _depth(48, 64, 100))
    out = ctrl.override(action, state, _depth(48, 64, 100))
    assert ctrl.phase == "done"
    np.testing.assert_array_equal(out, action)


def test_grasp_held_when_jaw_stalls_short() -> None:
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=20.0,
        close_gripper=True,
        gripper_closed=10.0,
        hold_close_frames=2,
        gain_deg_per_mm=0.0,
        detect_grasp=True,
        stall_gap=4.0,
        retry_on_miss=0,
        track_enabled=False,
    )
    ctrl = DepthGraspController(cfg)
    # Measured jaw stuck open-ish while commanding closed → held.
    state = np.array([0, 0, 0, 0, 0, 25], dtype=np.float32)
    action = np.zeros(6, dtype=np.float32)
    z = _depth(48, 64, 100)
    ctrl.override(action, state, z)  # enter closing
    out = ctrl.override(action, state, z)  # finish hold
    assert ctrl.phase == "done"
    assert ctrl.grasp_held is True
    assert ctrl.last_gripper_residual is not None
    assert ctrl.last_gripper_residual >= 4.0
    assert out[JOINT_NAMES.index("gripper")] == 10.0


def test_thin_object_held_via_depth_confirm() -> None:
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=20.0,
        close_gripper=True,
        gripper_closed=10.0,
        hold_close_frames=1,
        gain_deg_per_mm=0.0,
        detect_grasp=True,
        stall_gap=4.0,
        retry_on_miss=0,
        track_enabled=False,
        depth_confirm=True,
        depth_confirm_tol_mm=30.0,
    )
    ctrl = DepthGraspController(cfg)
    # Empty-looking residual but depth still at target → thin object held.
    state = np.array([0, 0, 0, 0, 0, 10.2], dtype=np.float32)
    out = ctrl.override(np.zeros(6, np.float32), state, _depth(48, 64, 105))
    assert ctrl.phase == "done"
    assert ctrl.grasp_held is True
    assert out[JOINT_NAMES.index("gripper")] == 10.0


def test_grasp_miss_retries_then_opens() -> None:
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=20.0,
        close_gripper=True,
        gripper_closed=10.0,
        gripper_open=60.0,
        hold_close_frames=1,
        gain_deg_per_mm=0.0,
        detect_grasp=True,
        stall_gap=4.0,
        retry_on_miss=1,
        track_enabled=False,
        binary_gripper=True,
        reopen_frames=1,
    )
    ctrl = DepthGraspController(cfg)
    # Empty close: measured ≈ commanded.
    state = np.array([0, 0, 0, 0, 0, 10.5], dtype=np.float32)
    action = np.zeros(6, dtype=np.float32)
    z = _depth(48, 64, 100)
    out = ctrl.override(action, state, z)
    assert ctrl.grasp_held is not True
    # First miss → reopen then grasping, or already reopening.
    assert ctrl.phase in {"grasping", "reopening"}
    assert out[JOINT_NAMES.index("gripper")] == 60.0
    # Drain reopen + second empty close → done miss.
    out2 = out
    for _ in range(4):
        out2 = ctrl.override(action, state, z)
    assert ctrl.phase == "done"
    assert ctrl.grasp_held is not True
    assert out2[JOINT_NAMES.index("gripper")] in {10.0, 60.0}


def test_reset_returns_to_idle() -> None:
    cfg = DepthGraspConfig(enter_mm=200.0, target_mm=100.0, close_gripper=False)
    ctrl = DepthGraspController(cfg)
    ctrl.override(np.zeros(6, np.float32), np.zeros(6, np.float32), _depth(48, 64, 120))
    assert ctrl.phase == "grasping"
    ctrl.reset()
    assert ctrl.phase == "idle"


def test_none_depth_passthrough() -> None:
    ctrl = DepthGraspController(DepthGraspConfig())
    action = np.arange(6, dtype=np.float32)
    out = ctrl.override(action, action, None)
    np.testing.assert_array_equal(out, action)


def test_nearest_blob_ignores_wrist_fingers() -> None:
    z = np.full((120, 160), 420, dtype=np.uint16)
    # Finger pads at the lower left and lower right, nearer than the scene.
    z[80:115, 10:55] = 126
    z[80:115, 105:150] = 126
    # Object surface in front of the fingers.
    z[45:70, 65:95] = 210
    raw = nearest_depth_blob(z, roi_frac=0.9, min_mm=105.0, max_mm=2000.0, band_mm=25.0)
    assert raw is not None
    assert abs(raw[2] - 126.0) < 8.0
    front = nearest_depth_blob(
        z,
        roi_frac=0.9,
        min_mm=105.0,
        max_mm=2000.0,
        band_mm=25.0,
        ignore_gripper=True,
    )
    assert front is not None
    assert abs(front[2] - 210.0) < 12.0


def test_nearest_blob_prefers_closer_off_center() -> None:
    z = np.full((100, 100), 800, dtype=np.uint16)
    # Near object on the right half of the image.
    z[40:55, 70:90] = 120
    blob = nearest_depth_blob(z, roi_frac=0.9, min_mm=40.0, max_mm=2000.0, band_mm=30.0)
    assert blob is not None
    ox, oy, depth = blob
    assert ox > 0.2
    assert abs(depth - 120.0) < 5.0
    assert abs(oy) < 0.3


def test_track_pans_toward_off_center_blob() -> None:
    cfg = DepthGraspConfig(
        enter_mm=200.0,
        target_mm=100.0,
        tol_mm=5.0,
        close_gripper=False,
        track_enabled=True,
        track_roi_frac=0.9,
        track_band_mm=30.0,
        gain_deg_per_norm=10.0,
        lateral_joints=("shoulder_pan",),
        lateral_signs={"shoulder_pan": 1.0},
        gain_deg_per_mm=0.0,
        max_delta_deg=5.0,
    )
    ctrl = DepthGraspController(cfg)
    z = np.full((80, 80), 500, dtype=np.uint16)
    z[30:50, 55:75] = 140  # right of center, near enough to enter
    state = np.zeros(6, dtype=np.float32)
    action = np.zeros(6, dtype=np.float32)
    out = ctrl.override(action, state, z)
    assert ctrl.phase == "grasping"
    assert ctrl.last_offset_xy is not None
    assert ctrl.last_offset_xy[0] > 0
    pi = JOINT_NAMES.index("shoulder_pan")
    assert out[pi] > 0

    # Flip sign → pan the other way.
    cfg.lateral_signs = {"shoulder_pan": -1.0}
    ctrl = DepthGraspController(cfg)
    out2 = ctrl.override(action, state, z)
    assert out2[pi] < 0


def test_grasp_config_roundtrip_track_fields(tmp_path) -> None:
    from so101.grasp_config import load_grasp_config

    p = tmp_path / "g.yaml"
    p.write_text(
        "track_enabled: true\ntrack_roi_frac: 0.55\nlateral_joints: [shoulder_pan]\n"
        "lateral_signs: {shoulder_pan: -1.0}\ngain_deg_per_norm: 6.5\n"
        "approach_dampen: 0.4\n"
    )
    cfg = load_grasp_config(p)
    assert cfg.track_enabled is True
    assert cfg.track_roi_frac == 0.55
    assert cfg.lateral_joints == ("shoulder_pan",)
    assert cfg.lateral_signs["shoulder_pan"] == -1.0
    assert cfg.gain_deg_per_norm == 6.5
    assert cfg.approach_dampen == 0.4


def test_approach_dampen_slows_idle_arm_deltas() -> None:
    cfg = DepthGraspConfig(
        enter_mm=150.0,
        exit_mm=800.0,
        approach_dampen=0.25,
        track_enabled=False,
        close_gripper=False,
        binary_gripper=False,
    )
    ctrl = DepthGraspController(cfg)
    state = np.zeros(6, dtype=np.float32)
    action = np.array([40, -40, 40, 0, 0, 50], dtype=np.float32)
    out = ctrl.override(action, state, _depth(48, 64, 500))
    assert ctrl.phase == "idle"
    # 0.25 * 40 = 10 on pan
    assert abs(float(out[0]) - 10.0) < 1e-3
    assert abs(float(out[5]) - 50.0) < 1e-3  # gripper undamped


def test_fuse_near_depth_still_lets_act_approach() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=0.5,
        smooth_alpha=1.0,
        max_step_deg=8.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=("shoulder_lift",),
        joint_signs={"shoulder_lift": 1.0},
        gain_deg_per_mm=0.5,
        max_delta_deg=3.0,
        target_mm=120.0,
        preclose_push_mm=0.0,
        fuse_vert_min_err_mm=20.0,
        enter_mm=200.0,
        exit_mm=400.0,
        binary_gripper=False,
        close_gripper=False,
        detect_grasp=False,
        fuse_force_open=False,
    )
    ctrl = DepthGraspController(cfg)
    state = np.array([0, -100, 50, 90, 0, 10], dtype=np.float32)
    action = np.array([0, -20, 10, 60, 0, 90], dtype=np.float32)
    # Inside enter_mm → fuse still allows ACT vertical approach.
    out = ctrl.override(action, state, _depth(48, 64, 120))
    assert float(out[1]) > float(state[1]) + 2.0


def test_fuse_far_is_pure_act_approach() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=0.5,
        smooth_alpha=1.0,
        max_step_deg=20.0,
        max_gripper_step=100.0,
        track_enabled=True,
        gain_deg_per_norm=20.0,
        lateral_joints=("shoulder_pan",),
        lateral_signs={"shoulder_pan": 1.0},
        vertical_joints=("shoulder_lift",),
        joint_signs={"shoulder_lift": 1.0},
        gain_deg_per_mm=0.5,
        max_delta_deg=5.0,
        enter_mm=200.0,
        exit_mm=400.0,
        target_mm=110.0,
        binary_gripper=False,
        close_gripper=False,
        detect_grasp=False,
        fuse_force_open=False,
    )
    ctrl = DepthGraspController(cfg)
    state = np.array([0, -100, 50, 90, 0, 10], dtype=np.float32)
    action = np.array([5, -80, 40, 80, 0, 50], dtype=np.float32)
    # Far depth + off-center blob would yank pan if fused; approach must stay ACT.
    z = _depth(48, 64, 350)
    out = ctrl.override(action, state, z)
    assert ctrl.phase == "act_approach"
    assert abs(float(out[0]) - 5.0) < 1e-2
    assert abs(float(out[1]) - (-80.0)) < 1e-2


def test_fuse_opens_gripper_when_empty_pinch() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=1.0,
        smooth_alpha=1.0,
        max_step_deg=10.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=(),
        detect_grasp=True,
        stall_gap=4.0,
        empty_grip_max=25.0,
        open_seen_min=40.0,
        close_settle_frames=3,
        reopen_frames=5,
        retry_on_miss=0,
        gripper_closed=0.0,
        gripper_open=100.0,
        binary_gripper=False,
        close_gripper=False,
        enter_mm=250.0,
        exit_mm=400.0,
    )
    ctrl = DepthGraspController(cfg)
    z = _depth(48, 64, 200)
    open_state = np.array([0, 0, 0, 0, 0, 80.0], dtype=np.float32)
    ctrl.override(open_state, open_state, z)
    state = np.array([0, 0, 0, 0, 0, 1.2], dtype=np.float32)
    action = np.array([0, 0, 0, 0, 0, 0.0], dtype=np.float32)
    # First frame enters closed band (stability reset); then settle.
    for _ in range(8):
        out = ctrl.override(action, state, z)
    assert abs(float(out[5]) - 100.0) < 1e-3
    assert ctrl.grasp_held is not True


def test_fuse_retry_retreats_then_resumes() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=1.0,
        smooth_alpha=1.0,
        max_step_deg=10.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=("shoulder_lift",),
        joint_signs={"shoulder_lift": 1.0},
        detect_grasp=True,
        stall_gap=4.0,
        empty_grip_max=25.0,
        open_seen_min=40.0,
        close_settle_frames=3,
        reopen_frames=6,
        reopen_retreat_deg=3.0,
        retry_on_miss=1,
        gripper_closed=0.0,
        gripper_open=100.0,
        binary_gripper=False,
        close_gripper=False,
        enter_mm=250.0,
        exit_mm=400.0,
        max_delta_deg=5.0,
    )
    ctrl = DepthGraspController(cfg)
    z = _depth(48, 64, 200)
    ctrl.override(
        np.array([0, 0, 0, 0, 0, 80], dtype=np.float32),
        np.array([0, 0, 0, 0, 0, 80], dtype=np.float32),
        z,
    )
    state = np.array([0, -20, 0, 0, 0, 1.0], dtype=np.float32)
    action = np.array([0, -20, 0, 0, 0, 0.0], dtype=np.float32)
    saw_open = False
    for _ in range(12):
        out = ctrl.override(action, state, z)
        if float(out[5]) >= 50.0:
            saw_open = True
            break
    assert saw_open
    assert ctrl._retry_left > 0 or ctrl.phase in {"retry", "fuse"}
    for _ in range(20):
        out = ctrl.override(action, state, z)
    assert ctrl._retry_left == 0


def test_fuse_place_mode_after_held() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=0.5,
        smooth_alpha=1.0,
        max_step_deg=3.0,
        place_max_step_deg=8.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=("shoulder_lift",),
        joint_signs={"shoulder_lift": 1.0},
        detect_grasp=True,
        stall_gap=4.0,
        empty_grip_max=25.0,
        open_seen_min=40.0,
        place_release_min=45.0,
        close_settle_frames=3,
        gripper_closed=0.0,
        gripper_open=100.0,
        binary_gripper=False,
        close_gripper=False,
        enter_mm=250.0,
        exit_mm=400.0,
        target_mm=120.0,
        fuse_vert_min_err_mm=100.0,
    )
    ctrl = DepthGraspController(cfg)
    z = _depth(48, 64, 200)
    ctrl.override(
        np.array([0, 0, 0, 0, 0, 80], dtype=np.float32),
        np.array([0, 0, 0, 0, 0, 80], dtype=np.float32),
        z,
    )
    state = np.array([0, -10, 0, 0, 0, 10.0], dtype=np.float32)
    action = np.array([20, 20, 0, 0, 0, 5.0], dtype=np.float32)
    for _ in range(8):
        out = ctrl.override(action, state, z)
    assert ctrl.grasp_held is True
    assert ctrl._place_mode is True
    # Place is 100% ACT on arm; gripper held shut while ACT < release.
    assert abs(float(out[5]) - 0.0) < 1e-3
    assert abs(float(out[0]) - 20.0) < 1e-3
    assert abs(float(out[1]) - 20.0) < 1e-3


def test_fuse_skips_vertical_depth_when_error_small() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=0.5,
        smooth_alpha=1.0,
        max_step_deg=10.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=("shoulder_lift",),
        joint_signs={"shoulder_lift": 1.0},
        gain_deg_per_mm=1.0,
        max_delta_deg=10.0,
        target_mm=120.0,
        preclose_push_mm=0.0,
        fuse_vert_min_err_mm=25.0,
        fuse_force_open=False,
        exit_mm=400.0,
        binary_gripper=False,
        close_gripper=False,
        detect_grasp=False,
    )
    ctrl = DepthGraspController(cfg)
    state = np.zeros(6, dtype=np.float32)
    action = np.array([0, 20, 0, 0, 0, 50], dtype=np.float32)
    out = ctrl.override(action, state, _depth(48, 64, 125))
    assert abs(float(out[1]) - 10.0) < 1e-3


def test_fuse_force_opens_jaws_from_home() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=1.0,
        smooth_alpha=1.0,
        max_step_deg=10.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=(),
        fuse_force_open=True,
        open_seen_min=40.0,
        gripper_open=100.0,
        gripper_closed=0.0,
        binary_gripper=False,
        close_gripper=False,
        detect_grasp=True,
        exit_mm=400.0,
        target_mm=110.0,
        preclose_push_mm=0.0,
        fuse_close_err_mm=5.0,
    )
    ctrl = DepthGraspController(cfg)
    # ACT stalls mid-shut like the live hover (~21).
    state = np.array([0, -100, 0, 0, 0, 7.0], dtype=np.float32)
    action = np.array([0, -100, 0, 0, 0, 21.0], dtype=np.float32)
    out = ctrl.override(action, state, _depth(48, 64, 200))
    assert float(out[5]) > 50.0


def test_fuse_force_closes_near_contact_after_open() -> None:
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=1.0,
        smooth_alpha=1.0,
        max_step_deg=10.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=(),
        fuse_force_open=True,
        fuse_close_err_mm=12.0,
        open_seen_min=40.0,
        empty_grip_max=25.0,
        gripper_open=100.0,
        gripper_closed=0.0,
        binary_gripper=False,
        close_gripper=False,
        detect_grasp=True,
        stall_gap=4.0,
        close_settle_frames=50,
        exit_mm=400.0,
        target_mm=110.0,
        preclose_push_mm=12.0,
    )
    ctrl = DepthGraspController(cfg)
    z_far = _depth(48, 64, 200)
    open_state = np.array([0, -100, 0, 0, 0, 80.0], dtype=np.float32)
    ctrl.override(open_state, open_state, z_far)
    assert ctrl._saw_gripper_open is True
    # Near contact: eff_target=98 → depth 105 ⇒ err≈+7 ≤ fuse_close_err.
    state = np.array([0, -100, 0, 0, 0, 80.0], dtype=np.float32)
    action = np.array([0, -100, 0, 0, 0, 80.0], dtype=np.float32)
    out = ctrl.override(action, state, _depth(48, 64, 105))
    assert float(out[5]) < 30.0


def test_fuse_does_not_force_close_at_home_depth() -> None:
    """Wrist ~126mm at home is near target_mm but still above contact — keep jaws open."""
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=1.0,
        smooth_alpha=1.0,
        max_step_deg=10.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=(),
        fuse_force_open=True,
        fuse_close_err_mm=12.0,
        open_seen_min=40.0,
        gripper_open=100.0,
        gripper_closed=0.0,
        binary_gripper=False,
        close_gripper=False,
        detect_grasp=True,
        exit_mm=400.0,
        target_mm=110.0,
        preclose_push_mm=12.0,
    )
    ctrl = DepthGraspController(cfg)
    open_state = np.array([0, -100, 0, 0, 0, 80.0], dtype=np.float32)
    ctrl.override(open_state, open_state, _depth(48, 64, 200))
    assert ctrl._saw_gripper_open is True
    # Home-like wrist depth (err vs eff_target 98 ≈ +28) must not pinch yet.
    state = np.array([0, -104, 14, 97, -5, 80.0], dtype=np.float32)
    action = np.array([0, -104, 14, 97, -5, 80.0], dtype=np.float32)
    out = ctrl.override(action, state, _depth(48, 64, 126))
    assert float(out[5]) > 50.0
    assert ctrl.grasp_held is not True


def test_fuse_mid_close_does_not_false_held() -> None:
    """Jaws still slamming shut must not trip HELD→PLACE (demo-poisoning)."""
    cfg = DepthGraspConfig(
        fuse_mode=True,
        warmup_hold_frames=0,
        fuse_act_weight=1.0,
        smooth_alpha=1.0,
        max_step_deg=10.0,
        max_gripper_step=100.0,
        track_enabled=False,
        vertical_joints=(),
        fuse_force_open=False,
        detect_grasp=True,
        stall_gap=4.0,
        empty_grip_max=25.0,
        open_seen_min=40.0,
        close_settle_frames=3,
        gripper_stable_tol=1.5,
        gripper_closed=0.0,
        gripper_open=100.0,
        binary_gripper=False,
        close_gripper=False,
        exit_mm=400.0,
        target_mm=110.0,
        preclose_push_mm=12.0,
        fuse_close_err_mm=12.0,
    )
    ctrl = DepthGraspController(cfg)
    z = _depth(48, 64, 105)
    ctrl.override(
        np.array([0, 0, 0, 0, 0, 80], dtype=np.float32),
        np.array([0, 0, 0, 0, 0, 80], dtype=np.float32),
        z,
    )
    action = np.array([0, 0, 0, 0, 0, 0.0], dtype=np.float32)
    # Simulate closing trajectory: measured still dropping through empty_grip_max.
    for g in (22.0, 18.0, 14.0, 10.0):
        state = np.array([0, 0, 0, 0, 0, g], dtype=np.float32)
        ctrl.override(action, state, z)
        assert ctrl.grasp_held is not True
        assert ctrl._place_mode is False


def test_align_only_dives_and_holds_open_while_high() -> None:
    """Centered but ~28mm above eff_target must not hand off; depth should dive."""
    cfg = DepthGraspConfig(
        align_only=True,
        fuse_mode=False,
        warmup_hold_frames=0,
        act_approach_frames=0,
        enter_mm=200.0,
        target_mm=110.0,
        preclose_push_mm=12.0,
        fuse_close_err_mm=14.0,
        fuse_vert_min_err_mm=10.0,
        close_ox_max=0.14,
        align_release_frames=2,
        hold_gripper_open_until_aligned=True,
        gripper_open=100.0,
        track_enabled=True,
        track_roi_frac=0.55,
        near_pct=0.0,
        gain_deg_per_mm=0.35,
        max_delta_deg=5.0,
        vertical_joints=("shoulder_lift", "elbow_flex"),
        joint_signs={"shoulder_lift": 1.0, "elbow_flex": 1.0},
        detect_grasp=False,
        binary_gripper=False,
        close_gripper=False,
        min_mm=40.0,
    )
    ctrl = DepthGraspController(cfg)
    state = np.array([0.0, -50.0, 20.0, 50.0, 0.0, 98.0], dtype=np.float32)
    action = state.copy()
    # Live hover: depth≈126 → err=+28 > 14.
    out = ctrl.override(action, state, _depth(48, 64, 126))
    assert ctrl._align_released is False
    assert float(out[5]) >= 99.0
    li = JOINT_NAMES.index("shoulder_lift")
    ei = JOINT_NAMES.index("elbow_flex")
    assert out[li] > state[li] or out[ei] > state[ei]


def test_align_only_releases_when_centered_and_near() -> None:
    cfg = DepthGraspConfig(
        align_only=True,
        fuse_mode=False,
        warmup_hold_frames=0,
        act_approach_frames=0,
        enter_mm=200.0,
        target_mm=110.0,
        preclose_push_mm=12.0,
        fuse_close_err_mm=14.0,
        fuse_vert_min_err_mm=10.0,
        close_ox_max=0.14,
        align_release_frames=2,
        hold_gripper_open_until_aligned=True,
        gripper_open=100.0,
        track_enabled=True,
        track_roi_frac=0.55,
        near_pct=0.0,
        vertical_joints=("shoulder_lift",),
        joint_signs={"shoulder_lift": 1.0},
        detect_grasp=False,
        binary_gripper=False,
        close_gripper=False,
        min_mm=40.0,
    )
    ctrl = DepthGraspController(cfg)
    state = np.array([0.0, -50.0, 20.0, 50.0, 0.0, 98.0], dtype=np.float32)
    action = np.array([0.0, -50.0, 20.0, 50.0, 0.0, 10.0], dtype=np.float32)
    z = _depth(48, 64, 100)  # err=+2 ≤ 14
    ctrl.override(action, state, z)
    assert ctrl._align_released is False
    out = ctrl.override(action, state, z)
    assert ctrl._align_released is True
    assert float(out[5]) == 10.0


def test_align_only_ignores_depth_spike_while_diving() -> None:
    """A single 131→290mm spike must not abort an in-progress dive."""
    cfg = DepthGraspConfig(
        align_only=True,
        fuse_mode=False,
        warmup_hold_frames=0,
        act_approach_frames=0,
        enter_mm=200.0,
        exit_mm=350.0,
        target_mm=110.0,
        preclose_push_mm=12.0,
        fuse_close_err_mm=14.0,
        fuse_vert_min_err_mm=10.0,
        close_ox_max=0.14,
        align_release_frames=4,
        hold_gripper_open_until_aligned=True,
        gripper_open=100.0,
        track_enabled=True,
        track_roi_frac=0.55,
        near_pct=0.0,
        gain_deg_per_mm=0.35,
        max_delta_deg=5.0,
        vertical_joints=("shoulder_lift",),
        joint_signs={"shoulder_lift": 1.0},
        detect_grasp=False,
        binary_gripper=False,
        close_gripper=False,
        min_mm=40.0,
    )
    ctrl = DepthGraspController(cfg)
    state = np.array([0.0, -20.0, 10.0, 50.0, 0.0, 98.0], dtype=np.float32)
    action = np.array([5.0, -10.0, 0.0, 40.0, 0.0, 10.0], dtype=np.float32)
    ctrl.override(action, state, _depth(48, 64, 131))
    assert ctrl.phase == "grasping"
    assert ctrl._align_released is False
    # Spike like the live log — must stay grasping and keep diving on held depth.
    out = ctrl.override(action, state, _depth(48, 64, 290))
    assert ctrl.phase == "grasping"
    assert ctrl._align_released is False
    assert float(out[5]) >= 99.0
    li = JOINT_NAMES.index("shoulder_lift")
    assert out[li] > state[li]
