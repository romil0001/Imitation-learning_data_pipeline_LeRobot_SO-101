"""Close only when an object stalls the jaw; open when empty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.depth_grasp import gripper_stall_held


@dataclass
class GripperGraspGate:
    """Near → attempt close; keep closed only on stall; else open.

    Depth-near alone used to force-close forever (pinch on air). This gate
    tries a close, waits until the jaw has actually moved near closed, then
    requires stall (object in fingers) to hold. Empty → reopen + cooldown.
    When not near / not holding, leaves the base gripper command alone.
    """

    closed: float = 2.0
    opened: float = 55.0
    stall_gap: float = 2.5
    hold_frames: int = 40
    tol_mm: float = 45.0
    # Jaw must reach this band before we score stall vs empty.
    settle_margin: float = 15.0
    # After an empty miss, stay open this many frames before retrying.
    miss_cooldown_frames: int = 45
    # Brief stall drop (noise) must persist this many frames before we reopen.
    held_slip_frames: int = 12
    phase: str = "open"  # open | closing | held | cooldown
    _close_left: int = 0
    _cooldown_left: int = 0
    _slip_left: int = 0

    def reset(self) -> None:
        self.phase = "open"
        self._close_left = 0
        self._cooldown_left = 0
        self._slip_left = 0

    def apply(
        self,
        out: np.ndarray,
        state: np.ndarray,
        depth_mm: float | None,
        target_mm: float,
    ) -> np.ndarray:
        if out.shape[0] <= 5:
            return out
        gi = JOINT_NAMES.index("gripper")
        measured = float(np.asarray(state, dtype=np.float32).reshape(-1)[gi])
        near = depth_mm is not None and abs(float(depth_mm) - float(target_mm)) <= self.tol_mm
        stall = gripper_stall_held(measured, self.closed, stall_gap=self.stall_gap)
        settled = measured <= float(self.closed) + float(self.settle_margin)
        out = out.copy()

        if self.phase == "held":
            if stall:
                self._slip_left = max(1, int(self.held_slip_frames))
                out[gi] = self.closed
                return out
            self._slip_left -= 1
            out[gi] = self.closed
            if self._slip_left > 0:
                return out
            # Lost the object — stay open; do not immediately re-pinch.
            self.phase = "cooldown"
            self._cooldown_left = max(1, int(self.miss_cooldown_frames))
            out[gi] = self.opened
            return out

        if self.phase == "cooldown":
            out[gi] = self.opened
            self._cooldown_left -= 1
            if self._cooldown_left <= 0:
                self.phase = "open"
            return out

        if self.phase == "closing":
            out[gi] = self.closed
            self._close_left -= 1
            if self._close_left > 0:
                return out
            # Wait until the jaw has actually approached closed before judging.
            if not settled:
                out[gi] = self.closed
                return out
            if stall:
                self.phase = "held"
                self._slip_left = max(1, int(self.held_slip_frames))
                out[gi] = self.closed
            else:
                self.phase = "cooldown"
                self._cooldown_left = max(1, int(self.miss_cooldown_frames))
                out[gi] = self.opened
            return out

        # open — only take over gripper when near; otherwise leave ACT alone
        if near:
            self.phase = "closing"
            self._close_left = max(1, int(self.hold_frames))
            out[gi] = self.closed
        return out
