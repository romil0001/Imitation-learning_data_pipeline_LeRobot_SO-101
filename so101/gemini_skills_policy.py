"""Gemini discrete skills → joint-space executor (no SmolVLA motion)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES
from so101.gemini_client import GeminiHlConfig, GeminiPlan, PlanGenerator, normalize_skill
from so101.ik import solve_ik_delta

_LIVE_PATH = Path(__file__).resolve().parents[1] / "outputs" / "gemini_live.json"

_PAN = JOINT_NAMES.index("shoulder_pan")
_LIFT = JOINT_NAMES.index("shoulder_lift")
_ELBOW = JOINT_NAMES.index("elbow_flex")
_WRIST = JOINT_NAMES.index("wrist_flex")
_GRIP = JOINT_NAMES.index("gripper")


class GeminiSkillsPolicy:
    """Async Gemini skill planner + scripted / depth-grasp joint executor."""

    def __init__(
        self,
        client: PlanGenerator,
        cfg: GeminiHlConfig,
        *,
        grasp_controller: Any | None = None,
        place_qpos: np.ndarray | None = None,
        async_refresh: bool = True,
    ) -> None:
        self.client = client
        self.hl_cfg = cfg
        self.grasp = grasp_controller
        self.place_qpos = (
            None
            if place_qpos is None
            else np.asarray(place_qpos, dtype=np.float32).reshape(6).copy()
        )
        self.async_refresh = bool(async_refresh)
        self.cfg = type(
            "Cfg",
            (),
            {
                "use_depth": bool(getattr(cfg, "use_depth", True)),
                "depth_camera_name": "wrist",
            },
        )()
        self.skill = normalize_skill(getattr(cfg, "fallback_skill", None) or "HOLD")
        self.plan = GeminiPlan(task=self.skill, skill=self.skill)
        self._last_call = 0.0
        self._pending_refresh = True
        self._lock = threading.Lock()
        self._refresh_thread: threading.Thread | None = None
        self._place_open = False

    def reset(self) -> None:
        self._pending_refresh = True
        self._last_call = 0.0
        self._place_open = False
        if self.grasp is not None and hasattr(self.grasp, "reset"):
            self.grasp.reset()

    def _as_image_list(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
    ) -> list[np.ndarray]:
        if isinstance(image_rgb, (list, tuple)):
            return [np.asarray(x) for x in image_rgb]
        return [np.asarray(image_rgb)]

    def _write_live(self, plan: GeminiPlan) -> None:
        try:
            _LIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "ts": time.time(),
                "skill": plan.skill,
                "reason": plan.reason,
                "task": plan.task,
                "dx": plan.dx,
                "dy": plan.dy,
                "dz": plan.dz,
            }
            tmp = _LIVE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            tmp.replace(_LIVE_PATH)
        except OSError:
            pass

    def _run_refresh(self, images: list[np.ndarray]) -> None:
        prev = self.skill
        keep = GeminiPlan(
            task=self.plan.task or self.skill,
            reason=self.plan.reason,
            skill=self.skill,
            dx=self.plan.dx,
            dy=self.plan.dy,
            dz=self.plan.dz,
        )
        plan = self.client.generate_plan(
            images,
            prompt=str(self.hl_cfg.prompt).strip(),
            on_error_plan=keep,
        )
        skill = normalize_skill(plan.skill or plan.task, fallback=self.skill)
        plan.skill = skill
        with self._lock:
            print(
                f"[gemini] skill={skill}"
                + ("" if skill == prev else "  (changed)")
                + f"\n[gemini] reason: {plan.reason or '(no reason)'}",
                flush=True,
            )
            self._write_live(plan)
            self.plan = plan
            self.skill = skill
            if skill != "PLACE":
                self._place_open = False

    def _maybe_refresh(self, images: list[np.ndarray], *, force: bool = False) -> None:
        now = time.monotonic()
        due = force or self._pending_refresh or (now - self._last_call) >= float(self.hl_cfg.period_s)
        if not due:
            return
        if self.async_refresh:
            if self._refresh_thread is not None and self._refresh_thread.is_alive():
                return
            snap = [np.asarray(im).copy() for im in images]
            self._last_call = now
            self._pending_refresh = False

            def _worker() -> None:
                try:
                    self._run_refresh(snap)
                except Exception as exc:  # noqa: BLE001
                    print(f"[gemini] async refresh failed ({exc!r})", flush=True)

            self._refresh_thread = threading.Thread(target=_worker, daemon=True, name="gemini-skills")
            self._refresh_thread.start()
            return
        self._run_refresh(images)
        self._last_call = time.monotonic()
        self._pending_refresh = False

    def _scale(self, base: float, axis: float) -> float:
        # axis in [-1,1]; 0 → default step, ±1 → up to 2× default
        a = float(np.clip(axis, -1.0, 1.0))
        return float(base) * (1.0 + abs(a))

    def _ik_step(self, st: np.ndarray, dx_mm: float, dy_mm: float, dz_mm: float) -> np.ndarray:
        cfg = self.hl_cfg
        return solve_ik_delta(
            st,
            dx_mm=dx_mm,
            dy_mm=dy_mm,
            dz_mm=dz_mm,
            n_iter=int(max(1, getattr(cfg, "ik_iters", 8))),
            damping=float(max(1e-6, getattr(cfg, "ik_damping", 1.5))),
            max_step_deg=float(max(0.1, getattr(cfg, "ik_max_joint_step_deg", 2.0))),
        )

    def _apply_skill(self, state: np.ndarray, depth_u16: np.ndarray | None) -> np.ndarray:
        st = np.asarray(state, dtype=np.float32).reshape(6).copy()
        out = st.copy()
        skill = self.skill
        plan = self.plan
        cfg = self.hl_cfg
        use_ik = bool(getattr(cfg, "use_ik", False))

        if skill == "HOLD":
            return out

        if skill == "MOVE_LEFT":
            if use_ik:
                return self._ik_step(st, 0.0, +self._scale(float(cfg.ik_step_mm), plan.dx), 0.0)
            step = self._scale(cfg.pan_delta_deg, plan.dx)
            out[_PAN] = st[_PAN] - step
            return out
        if skill == "MOVE_RIGHT":
            if use_ik:
                return self._ik_step(st, 0.0, -self._scale(float(cfg.ik_step_mm), plan.dx), 0.0)
            step = self._scale(cfg.pan_delta_deg, plan.dx)
            out[_PAN] = st[_PAN] + step
            return out
        if skill == "MOVE_FORWARD":
            if use_ik:
                return self._ik_step(st, +self._scale(float(cfg.ik_step_mm), plan.dz), 0.0, 0.0)
            out[_LIFT] = st[_LIFT] + self._scale(cfg.forward_lift_deg, plan.dy)
            out[_ELBOW] = st[_ELBOW] + self._scale(cfg.forward_elbow_deg, plan.dz)
            return out
        if skill == "MOVE_BACK":
            if use_ik:
                return self._ik_step(st, -self._scale(float(cfg.ik_step_mm), plan.dz), 0.0, 0.0)
            out[_LIFT] = st[_LIFT] - self._scale(cfg.forward_lift_deg, plan.dy)
            out[_ELBOW] = st[_ELBOW] - self._scale(cfg.forward_elbow_deg, plan.dz)
            return out

        if skill == "GRASP":
            if self.grasp is None or depth_u16 is None:
                # Soft close without depth.
                out[_GRIP] = min(float(st[_GRIP]), float(cfg.gripper_closed))
                return out
            return np.asarray(
                self.grasp.override(st, st, depth_u16),
                dtype=np.float32,
            ).reshape(6)

        if skill == "LIFT":
            if use_ik:
                out = self._ik_step(st, 0.0, 0.0, +self._scale(float(cfg.ik_step_mm), plan.dy))
                if self.grasp is not None and getattr(self.grasp, "grasp_held", None) is True:
                    out[_GRIP] = float(cfg.gripper_closed)
                return out
            out[_LIFT] = st[_LIFT] + float(cfg.lift_shoulder_deg)
            out[_ELBOW] = st[_ELBOW] + float(cfg.lift_elbow_deg)
            # Keep jaws closed while lifting if we already pinched.
            if self.grasp is not None and getattr(self.grasp, "grasp_held", None) is True:
                out[_GRIP] = float(cfg.gripper_closed)
            return out

        if skill == "PLACE":
            target = self.place_qpos
            if target is None:
                out[_GRIP] = float(cfg.gripper_open)
                return out
            step = float(cfg.place_step_deg)
            delta = target - st
            # Keep gripper closed until near place pose, then open.
            arm_err = float(np.linalg.norm(delta[:5]))
            if arm_err > 8.0 and not self._place_open:
                clipped = np.clip(delta, -step, step)
                out = st + clipped
                out[_GRIP] = float(cfg.gripper_closed)
                return out
            self._place_open = True
            clipped = np.clip(delta, -step, step)
            out = st + clipped
            out[_GRIP] = float(cfg.gripper_open)
            return out

        return out

    def select_action(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
        state: np.ndarray,
        depth_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        images = self._as_image_list(image_rgb)
        self._maybe_refresh(images, force=self._pending_refresh)
        return self._apply_skill(state, depth_u16)
