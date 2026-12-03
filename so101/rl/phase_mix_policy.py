"""Depth-gated mix: far=ACT, mid=ACT+residual SAC, near=depth-grasp."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from so101.depth_grasp import DepthGraspController, DepthGraspConfig
from so101.rl.dense_reward import DenseDepthReward
from so101.rl.gripper_gate import GripperGraspGate
from so101.rl.residual_sac import ResidualSAC
from so101.rl.skill_gate import arm_mix_weights, mix_arm

PhaseName = Literal["far", "mid", "near"]


class PhaseMixPolicy:
    """``far → ACT``, ``mid → ACT + δ``, ``near → depth_grasp.override(ACT)``."""

    def __init__(
        self,
        base: Any,
        agent: ResidualSAC,
        reward_fn: DenseDepthReward | None = None,
        grasp: DepthGraspController | None = None,
        *,
        grasp_cfg: DepthGraspConfig | None = None,
        explore: bool = True,
        far_enter_mm: float = 280.0,
        near_enter_mm: float = 180.0,
        base_scale: float = 1.0,
        residual_scale: float = 1.0,
        low_pass_alpha: float = 0.0,
        approach_dampen_mm: float = 260.0,
        approach_dampen_scale: float = 0.35,
        auto_close: bool = True,
        auto_close_tol_mm: float = 40.0,
        gripper_closed: float = 2.0,
        gripper_open: float = 55.0,
        stall_gap: float = 2.5,
        hold_close_frames: int = 20,
        skill_gate: Any | None = None,
        camera_names: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self.base = base
        self.agent = agent
        self.reward_fn = reward_fn or DenseDepthReward()
        self.grasp = grasp or DepthGraspController(grasp_cfg or DepthGraspConfig())
        self.explore = bool(explore)
        self.far_enter_mm = float(far_enter_mm)
        self.near_enter_mm = float(near_enter_mm)
        if self.near_enter_mm >= self.far_enter_mm:
            raise ValueError(
                f"near_enter_mm ({self.near_enter_mm}) must be < far_enter_mm ({self.far_enter_mm})"
            )
        self.base_scale = float(np.clip(base_scale, 0.05, 1.0))
        self.residual_scale = float(np.clip(residual_scale, 0.0, 1.0))
        self.low_pass_alpha = float(np.clip(low_pass_alpha, 0.0, 1.0))
        self.approach_dampen_mm = float(approach_dampen_mm)
        self.approach_dampen_scale = float(np.clip(approach_dampen_scale, 0.05, 1.0))
        self.auto_close = bool(auto_close)
        self.gripper_gate = GripperGraspGate(
            closed=float(gripper_closed),
            opened=float(gripper_open),
            stall_gap=float(stall_gap),
            hold_frames=int(hold_close_frames),
            tol_mm=float(auto_close_tol_mm),
        )
        self.cfg = type("Cfg", (), {"use_depth": True, "depth_camera_name": "wrist"})()
        base_cfg = getattr(base, "cfg", None)
        if base_cfg is not None and hasattr(base_cfg, "depth_camera_name"):
            self.cfg.depth_camera_name = base_cfg.depth_camera_name
        self.camera_names = tuple(camera_names) if camera_names else ()
        self.last_phase: PhaseName = "far"
        self.last_residual: np.ndarray | None = None
        self.last_features: np.ndarray | None = None
        self.last_prop: np.ndarray | None = None
        self.last_base: np.ndarray | None = None
        self.last_depth_mm: float | None = None
        self.skill_gate = skill_gate
        self.last_skill_probs: dict[str, float] | None = None
        self._skill_log_tick = 0
        self._prev_out: np.ndarray | None = None
        self._last_image: Any = None

    def reset(self) -> None:
        if hasattr(self.base, "reset"):
            self.base.reset()
        self.reward_fn.reset()
        self.grasp.reset()
        self.gripper_gate.reset()
        self.last_phase = "far"
        self.last_residual = None
        self.last_features = None
        self.last_prop = None
        self.last_base = None
        self.last_depth_mm = None
        self.last_skill_probs = None
        self._skill_log_tick = 0
        self._prev_out = None
        self._last_image = None

    def _phase_for_depth(self, med: float | None, feat: np.ndarray | None = None) -> PhaseName:
        # Log learned probabilities every frame batch. Demos are almost all
        # contact-range, so far/mid stay on the geometric thresholds; the
        # learned head is informative (near vs place) rather than the only switch.
        if self.skill_gate is not None and feat is not None:
            _phase, weights = self.skill_gate.phase_for(
                feat, grasp_held=bool(self.grasp.grasp_held)
            )
            self.last_skill_probs = weights
            self._skill_log_tick += 1
            if self._skill_log_tick % 15 == 1:
                bits = " ".join(f"{k}={100.0 * v:.0f}%" for k, v in weights.items())
                print(f"[skill-gate] {_phase}  {bits}", flush=True)
        # Once depth-grasp is mid-close / placing, stay near even if depth spikes.
        # Leaving early hands the jaw back to ACT and causes open/close chatter.
        if self.grasp.phase in {"grasping", "closing", "done"}:
            return "near"
        if med is None or med > self.far_enter_mm:
            return "far"
        if med <= self.near_enter_mm:
            return "near"
        return "mid"

    def _scaled_base(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
        state: np.ndarray,
        depth_u16: np.ndarray | None,
    ) -> np.ndarray:
        try:
            base_a = self.base.select_action(image_rgb, state, depth_u16=depth_u16)
        except TypeError:
            base_a = self.base.select_action(image_rgb, state)
        base_a = np.asarray(base_a, dtype=np.float32).reshape(-1)
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        if self.base_scale < 0.999:
            n_arm = min(5, base_a.shape[0], st.shape[0])
            base_a = base_a.copy()
            base_a[:n_arm] = st[:n_arm] + self.base_scale * (base_a[:n_arm] - st[:n_arm])
        return base_a

    def _mid_action(
        self,
        base_a: np.ndarray,
        state: np.ndarray,
        prop: np.ndarray,
        med: float | None,
        *,
        image_rgb: Any = None,
        apply_gripper: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ACT plus residual, slowed further as depth nears contact."""
        mid_base = base_a
        mid_res_scale = self.residual_scale
        if med is not None and med < self.approach_dampen_mm:
            st = np.asarray(state, dtype=np.float32).reshape(-1)
            mid_base = base_a.copy()
            n_arm = min(5, mid_base.shape[0], st.shape[0])
            s = self.approach_dampen_scale
            mid_base[:n_arm] = st[:n_arm] + s * (mid_base[:n_arm] - st[:n_arm])
            mid_res_scale = self.residual_scale * s
        try:
            residual = self.agent.act(
                prop,
                deterministic=not self.explore,
                image_rgb=image_rgb if image_rgb is not None else self._last_image,
                camera_names=self.camera_names or None,
            )
        except TypeError:
            residual = self.agent.act(prop, deterministic=not self.explore)
        residual = np.asarray(residual, dtype=np.float32).reshape(-1) * mid_res_scale
        n = min(mid_base.shape[0], residual.shape[0])
        out = mid_base.copy()
        out[:n] = mid_base[:n] + residual[:n]
        if apply_gripper and self.auto_close:
            out = self.gripper_gate.apply(
                out,
                state,
                med,
                float(self.reward_fn.cfg.target_mm),
            )
        return out, residual

    def _maybe_low_pass(self, out: np.ndarray) -> np.ndarray:
        if self.low_pass_alpha <= 1e-6:
            return out
        if self._prev_out is None:
            self._prev_out = out.copy()
            return out
        a = self.low_pass_alpha
        smoothed = a * out + (1.0 - a) * self._prev_out
        self._prev_out = smoothed.astype(np.float32, copy=True)
        return self._prev_out.copy()

    def select_action(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
        state: np.ndarray,
        depth_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        prop, med, _ = self.reward_fn.features(state, depth_u16)
        self._last_image = image_rgb
        phase = self._phase_for_depth(med, prop)
        base_a = self._scaled_base(image_rgb, state, depth_u16)
        act_dim = int(self.agent.cfg.act_dim)
        zero_res = np.zeros(act_dim, dtype=np.float32)

        if self.grasp.grasp_held:
            # Place-in-bowl: ACT arm + depth lateral inside override; jaws stay locked.
            residual = zero_res
            out = self.grasp.override(base_a, state, depth_u16)
            phase = "near"
        elif phase == "far":
            out = base_a
            residual = zero_res
        elif phase == "mid":
            out, residual = self._mid_action(
                base_a, state, prop, med, image_rgb=image_rgb
            )
        else:
            # near: classical depth-grasp on ACT (no residual credit).
            residual = zero_res
            out = self.grasp.override(base_a, state, depth_u16)

        # Do not soft-mix arms while depth-grasp owns contact — mixing ACT back in
        # reopens/closes the jaw after a successful pinch.
        grasp_busy = self.grasp.phase in {"grasping", "closing", "done"}
        if (
            self.skill_gate is not None
            and self.last_skill_probs
            and not self.grasp.grasp_held
            and not grasp_busy
        ):
            weights = arm_mix_weights(
                self.last_skill_probs,
                med,
                far_enter_mm=self.far_enter_mm,
                near_enter_mm=self.near_enter_mm,
                geometric_phase=phase,
            )
            if weights:
                actions: dict[str, np.ndarray] = {}
                if weights.get("far", 0.0) > 0.0:
                    actions["far"] = base_a
                if weights.get("mid", 0.0) > 0.0:
                    mid_arm, residual = self._mid_action(
                        base_a,
                        state,
                        prop,
                        med,
                        image_rgb=image_rgb,
                        apply_gripper=False,
                    )
                    actions["mid"] = mid_arm
                if weights.get("near", 0.0) > 0.0:
                    actions["near"] = out
                if actions:
                    mixed = mix_arm(actions, weights)
                    grip = float(out[5]) if out.shape[0] > 5 else None
                    out = mixed
                    if grip is not None and out.shape[0] > 5:
                        out[5] = grip

        grip_cmd = float(out[5]) if out.shape[0] > 5 and self.auto_close and phase == "mid" else None
        # Depth-grasp jaw commands must survive low-pass (EMA was blending open).
        if phase == "near" and out.shape[0] > 5:
            grip_cmd = float(out[5])
        out = self._maybe_low_pass(np.asarray(out, dtype=np.float32).reshape(-1))
        if grip_cmd is not None:
            out[5] = grip_cmd
        if self.grasp.grasp_held and self.grasp.cfg.close_gripper and out.shape[0] > 5:
            out[5] = float(self.grasp.cfg.gripper_closed)
        elif (
            grasp_busy
            and self.grasp.phase == "done"
            and not self.grasp.grasp_held
            and out.shape[0] > 5
        ):
            out[5] = float(self.grasp.cfg.gripper_open)
        self.last_phase = phase
        self.last_base = base_a
        self.last_residual = residual
        self.last_prop = prop
        encode = getattr(self.agent, "encode_obs", None)
        if callable(encode):
            self.last_features = encode(
                prop, image_rgb=image_rgb, camera_names=self.camera_names or None
            )
        else:
            self.last_features = prop
        self.last_depth_mm = med
        return out.astype(np.float32)
