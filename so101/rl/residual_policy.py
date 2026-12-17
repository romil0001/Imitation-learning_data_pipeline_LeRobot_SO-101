"""Base policy (ACT) + learned residual δa from ResidualSAC."""

from __future__ import annotations

from typing import Any

import numpy as np

from so101.depth_grasp import DepthGraspConfig, DepthGraspController
from so101.rl.dense_reward import DenseDepthReward
from so101.rl.gripper_gate import GripperGraspGate
from so101.rl.residual_sac import ResidualSAC


class ResidualRLPolicy:
    """``action = base(obs) + residual(features)`` with optional slowing / EMA.

    Near contact, ``DepthGraspController`` steers + closes (same as hybrid).
    Without a grasp config, a stall-gated gripper assist is used instead.
    """

    def __init__(
        self,
        base: Any,
        agent: ResidualSAC,
        reward_fn: DenseDepthReward | None = None,
        *,
        explore: bool = True,
        base_scale: float = 1.0,
        residual_scale: float = 1.0,
        low_pass_alpha: float = 0.0,
        auto_close: bool = True,
        auto_close_tol_mm: float = 40.0,
        gripper_closed: float = 2.0,
        gripper_open: float = 55.0,
        stall_gap: float = 2.5,
        hold_close_frames: int = 40,
        grasp: DepthGraspController | None = None,
        grasp_cfg: DepthGraspConfig | None = None,
        camera_names: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self.base = base
        self.agent = agent
        self.reward_fn = reward_fn or DenseDepthReward()
        self.explore = bool(explore)
        self.base_scale = float(np.clip(base_scale, 0.05, 1.0))
        self.residual_scale = float(np.clip(residual_scale, 0.0, 1.0))
        self.low_pass_alpha = float(np.clip(low_pass_alpha, 0.0, 1.0))
        self.auto_close = bool(auto_close)
        self.grasp = grasp
        if self.grasp is None and grasp_cfg is not None:
            self.grasp = DepthGraspController(grasp_cfg)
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
        self.last_residual: np.ndarray | None = None
        self.last_features: np.ndarray | None = None
        self.last_prop: np.ndarray | None = None
        self.last_base: np.ndarray | None = None
        self._prev_out: np.ndarray | None = None

    def reset(self) -> None:
        if hasattr(self.base, "reset"):
            self.base.reset()
        self.reward_fn.reset()
        self.gripper_gate.reset()
        if self.grasp is not None:
            self.grasp.reset()
        self.last_residual = None
        self.last_features = None
        self.last_prop = None
        self.last_base = None
        self._prev_out = None

    def select_action(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
        state: np.ndarray,
        depth_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        try:
            base_a = self.base.select_action(image_rgb, state, depth_u16=depth_u16)
        except TypeError:
            base_a = self.base.select_action(image_rgb, state)
        base_a = np.asarray(base_a, dtype=np.float32).reshape(-1)
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        # Slow ACT: only take a fraction of the commanded delta.
        if self.base_scale < 0.999:
            n_arm = min(5, base_a.shape[0], st.shape[0])
            base_a = base_a.copy()
            base_a[:n_arm] = st[:n_arm] + self.base_scale * (base_a[:n_arm] - st[:n_arm])

        prop, med, _ = self.reward_fn.features(state, depth_u16)
        cams = self.camera_names or None
        residual = self.agent.act(
            prop,
            deterministic=not self.explore,
            image_rgb=image_rgb,
            camera_names=cams,
        )
        residual = residual * self.residual_scale
        n = min(base_a.shape[0], residual.shape[0])
        out = base_a.copy()
        out[:n] = base_a[:n] + residual[:n]
        feat = self.agent.encode_obs(prop, image_rgb=image_rgb, camera_names=cams)

        grip_cmd: float | None = None
        if self.grasp is not None:
            # Near contact: metric depth servo + stall-detect close (hybrid path).
            out = self.grasp.override(out, st, depth_u16)
            if out.shape[0] > 5:
                grip_cmd = float(out[5])
        elif self.auto_close:
            out = self.gripper_gate.apply(
                out,
                st,
                med,
                float(self.reward_fn.cfg.target_mm),
            )
            # Only freeze jaw EMA when the gate overrode (near / closing / held / cooldown).
            if self.gripper_gate.phase != "open" or (
                med is not None
                and abs(float(med) - float(self.reward_fn.cfg.target_mm))
                <= self.gripper_gate.tol_mm
            ):
                grip_cmd = float(out[5])

        if self.low_pass_alpha > 1e-6:
            if self._prev_out is None:
                self._prev_out = out.copy()
            else:
                a = self.low_pass_alpha
                out = a * out + (1.0 - a) * self._prev_out
                self._prev_out = out.astype(np.float32, copy=True)
            if grip_cmd is not None and out.shape[0] > 5:
                out[5] = grip_cmd

        self.last_base = base_a
        self.last_residual = residual
        self.last_prop = prop
        self.last_features = feat
        return out.astype(np.float32)
