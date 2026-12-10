"""Unit tests for sim sparse milestone stage bonuses (no MuJoCo)."""

from __future__ import annotations

import numpy as np
import pytest

from so101.sim.milestone_reward import (
    AT_LOCATION_XY_M,
    GRASP_HOLD_XY_M,
    LIFT_Z_DELTA_M,
    MOVED_XY_PROGRESS_M,
    StageTracker,
)


def _poses(
    *,
    clip_xy: tuple[float, float] = (0.23, 0.02),
    jaw_xy: tuple[float, float] | None = None,
    bowl_xy: tuple[float, float] = (0.35, -0.04),
    clip_z: float = 0.006,
    gripper_pct: float = 20.0,
) -> dict[str, np.ndarray | float]:
    if jaw_xy is None:
        jaw_xy = clip_xy
    return {
        "clip_pos": np.array([clip_xy[0], clip_xy[1], clip_z], dtype=np.float64),
        "jaw_pos": np.array([jaw_xy[0], jaw_xy[1], clip_z + 0.02], dtype=np.float64),
        "bowl_pos": np.array([bowl_xy[0], bowl_xy[1], 0.0], dtype=np.float64),
        "gripper_pct": gripper_pct,
        "in_bowl": False,
    }


def test_approach_bonus_once() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    kw = _poses(clip_xy=(0.23, 0.02), jaw_xy=(0.25, 0.02))
    d1 = t.reward_delta(**kw)
    d2 = t.reward_delta(**kw)
    assert d1 == pytest.approx(0.1)
    assert d2 == 0.0
    assert t.stage_approach is True


def test_in_bowl_returns_one_no_double_count() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    kw = _poses()
    kw["in_bowl"] = True
    r1 = t.terminal_or_shaped(**kw)
    r2 = t.terminal_or_shaped(**kw)
    assert r1 == 1.0
    assert r2 == 1.0
    assert t.stage_placed is True


def test_reset_clears_stage_flags() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    kw = _poses(jaw_xy=(0.25, 0.02))
    t.reward_delta(**kw)
    assert t.stage_approach
    t.reset(clip_z0=0.01)
    assert not t.stage_approach
    assert t.grasp_xy is None


def test_grasp_lift_bonus_once() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    clip_xy = (0.23, 0.02)
    jaw = (0.23, 0.02)
    # Isolate grasp bonus: approach already awarded on a prior step.
    t.reward_delta(**_poses(clip_xy=clip_xy, jaw_xy=(clip_xy[0] + 0.05, clip_xy[1])))
    kw = _poses(clip_xy=clip_xy, jaw_xy=jaw, clip_z=0.006 + LIFT_Z_DELTA_M + 0.005, gripper_pct=60.0)
    d1 = t.reward_delta(**kw)
    d2 = t.reward_delta(**kw)
    assert d1 == pytest.approx(0.3)
    assert d2 == 0.0
    assert t.stage_grasp_lift
    assert t.grasp_xy is not None
    assert np.linalg.norm(t.grasp_xy - np.array(clip_xy)) < 1e-6


def test_moved_bonus_requires_grasp_and_progress() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    bowl_xy = (0.40, -0.04)
    grasp = np.array([0.23, 0.02])
    # grasp+lift
    lift_kw = _poses(
        clip_xy=tuple(grasp),
        jaw_xy=tuple(grasp),
        bowl_xy=bowl_xy,
        clip_z=0.006 + LIFT_Z_DELTA_M + 0.01,
        gripper_pct=70.0,
    )
    t.reward_delta(**lift_kw)
    # not enough progress toward bowl
    mid = grasp + np.array([0.02, 0.0])
    kw_mid = _poses(
        clip_xy=tuple(mid),
        jaw_xy=tuple(mid),
        bowl_xy=bowl_xy,
        clip_z=lift_kw["clip_pos"][2],
        gripper_pct=70.0,
    )
    assert t.reward_delta(**kw_mid) == 0.0
    # sufficient progress
    progress = grasp + np.array([MOVED_XY_PROGRESS_M + 0.02, 0.0])
    kw_ok = _poses(
        clip_xy=tuple(progress),
        jaw_xy=tuple(progress),
        bowl_xy=bowl_xy,
        clip_z=lift_kw["clip_pos"][2],
        gripper_pct=70.0,
    )
    d = t.reward_delta(**kw_ok)
    assert d == pytest.approx(0.5)
    assert t.stage_moved


def test_at_location_bonus_before_in_bowl() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    bowl_xy = (0.35, -0.04)
    grasp_xy = (0.23, 0.02)
    t.stage_approach = True
    t.stage_grasp_lift = True
    t.stage_moved = True
    t.grasp_xy = np.array(grasp_xy, dtype=np.float64)
    near = (bowl_xy[0] + AT_LOCATION_XY_M * 0.5, bowl_xy[1])
    kw = _poses(
        clip_xy=near,
        jaw_xy=near,
        bowl_xy=bowl_xy,
        clip_z=0.03,
        gripper_pct=70.0,
    )
    d1 = t.reward_delta(**kw)
    d2 = t.reward_delta(**kw)
    assert d1 == pytest.approx(0.7)
    assert d2 == 0.0
    assert t.stage_at_location


def test_at_location_requires_grasp_lift_and_moved() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    bowl_xy = (0.35, -0.04)
    near = (bowl_xy[0] + AT_LOCATION_XY_M * 0.5, bowl_xy[1])
    t.stage_approach = True
    kw = _poses(clip_xy=near, jaw_xy=near, bowl_xy=bowl_xy, gripper_pct=70.0)
    assert t.reward_delta(**kw) == 0.0
    assert not t.stage_at_location


def test_terminal_shaped_includes_distance_and_bonuses() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    kw = _poses(clip_xy=(0.23, 0.02), jaw_xy=(0.25, 0.02))
    r = t.terminal_or_shaped(**kw)
    d_only = float(np.linalg.norm(kw["clip_pos"] - kw["bowl_pos"]))
    base = float(np.clip(1.0 - d_only / 0.35, -0.5, 0.95))
    assert r == pytest.approx(base + 0.1)


def test_in_bowl_does_not_add_prior_stage_bonuses() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    kw = _poses(jaw_xy=(0.25, 0.02))
    t.terminal_or_shaped(**kw)
    kw["in_bowl"] = True
    assert t.terminal_or_shaped(**kw) == 1.0


def test_grasp_hold_xy_threshold() -> None:
    t = StageTracker()
    t.reset(clip_z0=0.006)
    clip_xy = (0.23, 0.02)
    # jaw outside hold and approach radii
    offset = max(GRASP_HOLD_XY_M, 0.06) + 0.01
    kw = _poses(
        clip_xy=clip_xy,
        jaw_xy=(clip_xy[0] + offset, clip_xy[1]),
        clip_z=0.006 + LIFT_Z_DELTA_M + 0.01,
        gripper_pct=80.0,
    )
    assert t.reward_delta(**kw) == 0.0
