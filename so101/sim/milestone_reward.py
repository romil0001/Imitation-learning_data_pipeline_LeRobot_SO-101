"""One-shot sparse milestone bonuses for bag-clip sim (no MuJoCo dependency)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Detection thresholds (meters / gripper %); tuned with bowl success geometry.
APPROACH_XY_M = 0.06
GRASP_HOLD_XY_M = 0.04
GRASP_CLOSED_PCT = 55.0
LIFT_Z_DELTA_M = 0.02
MOVED_XY_PROGRESS_M = 0.05
AT_LOCATION_XY_M = 0.08

BONUS_APPROACH = 0.1
BONUS_GRASP_LIFT = 0.3
BONUS_MOVED = 0.5
BONUS_AT_LOCATION = 0.7

_DISTANCE_SCALE_M = 0.35


def distance_shaping(clip_pos: np.ndarray, bowl_pos: np.ndarray) -> float:
    d = float(np.linalg.norm(np.asarray(clip_pos) - np.asarray(bowl_pos)))
    return float(np.clip(1.0 - d / _DISTANCE_SCALE_M, -0.5, 0.95))


@dataclass
class StageTracker:
    stage_approach: bool = False
    stage_grasp_lift: bool = False
    stage_moved: bool = False
    stage_at_location: bool = False
    stage_placed: bool = False
    clip_z0: float = 0.0
    grasp_xy: np.ndarray | None = field(default=None, repr=False)

    def reset(self, *, clip_z0: float) -> None:
        self.stage_approach = False
        self.stage_grasp_lift = False
        self.stage_moved = False
        self.stage_at_location = False
        self.stage_placed = False
        self.clip_z0 = float(clip_z0)
        self.grasp_xy = None

    def _clip_jaw_xy_dist(self, clip_pos: np.ndarray, jaw_pos: np.ndarray) -> float:
        c = np.asarray(clip_pos, dtype=np.float64).reshape(3)
        j = np.asarray(jaw_pos, dtype=np.float64).reshape(3)
        return float(np.linalg.norm(c[:2] - j[:2]))

    def _gripper_closed(self, gripper_pct: float) -> bool:
        return float(gripper_pct) >= GRASP_CLOSED_PCT

    def reward_delta(
        self,
        *,
        clip_pos: np.ndarray,
        jaw_pos: np.ndarray,
        bowl_pos: np.ndarray,
        gripper_pct: float,
        in_bowl: bool,
    ) -> float:
        """Sparse milestone bonuses awarded this step only (not distance shaping)."""
        if in_bowl:
            self.stage_placed = True
            return 0.0

        bonus = 0.0
        jaw_dist = self._clip_jaw_xy_dist(clip_pos, jaw_pos)
        clip = np.asarray(clip_pos, dtype=np.float64).reshape(3)
        bowl = np.asarray(bowl_pos, dtype=np.float64).reshape(3)

        if not self.stage_approach and jaw_dist < APPROACH_XY_M:
            self.stage_approach = True
            bonus += BONUS_APPROACH

        if (
            not self.stage_grasp_lift
            and jaw_dist < GRASP_HOLD_XY_M
            and self._gripper_closed(gripper_pct)
            and float(clip[2]) >= float(self.clip_z0) + LIFT_Z_DELTA_M
        ):
            self.stage_grasp_lift = True
            self.grasp_xy = clip[:2].copy()
            bonus += BONUS_GRASP_LIFT

        if (
            not self.stage_moved
            and self.stage_grasp_lift
            and self.grasp_xy is not None
            and jaw_dist < GRASP_HOLD_XY_M
            and self._gripper_closed(gripper_pct)
        ):
            bowl_xy = bowl[:2]
            d_grasp = float(np.linalg.norm(self.grasp_xy - bowl_xy))
            d_now = float(np.linalg.norm(clip[:2] - bowl_xy))
            if d_grasp - d_now >= MOVED_XY_PROGRESS_M:
                self.stage_moved = True
                bonus += BONUS_MOVED

        if (
            not self.stage_at_location
            and self.stage_grasp_lift
            and self.stage_moved
            and float(np.linalg.norm(clip[:2] - bowl[:2])) < AT_LOCATION_XY_M
        ):
            self.stage_at_location = True
            bonus += BONUS_AT_LOCATION

        return float(bonus)

    def terminal_or_shaped(
        self,
        *,
        clip_pos: np.ndarray,
        jaw_pos: np.ndarray,
        bowl_pos: np.ndarray,
        gripper_pct: float,
        in_bowl: bool,
    ) -> float:
        """Full shaped reward: 1.0 on in-bowl else distance + one-shot stage bonuses."""
        if in_bowl:
            self.stage_placed = True
            return 1.0
        r = distance_shaping(clip_pos, bowl_pos)
        r += self.reward_delta(
            clip_pos=clip_pos,
            jaw_pos=jaw_pos,
            bowl_pos=bowl_pos,
            gripper_pct=gripper_pct,
            in_bowl=False,
        )
        return float(r)
