"""High-level Gemini planner wrapping a language-conditioned base (SmolVLA)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from so101.gemini_client import GeminiHlConfig, TaskGenerator

_LIVE_REASON_PATH = Path(__file__).resolve().parents[1] / "outputs" / "gemini_live.json"


class GeminiHlPolicy:
    """Periodically set ``base.cfg.task`` from Gemini; joints come from ``base``.

    By default Gemini runs on a background thread so API latency / 503 backoff
    cannot stall the SmolVLA control loop (that hitch feels like jitter).
    """

    def __init__(
        self,
        base: Any,
        client: TaskGenerator,
        cfg: GeminiHlConfig,
        *,
        initial_task: str = "",
        async_refresh: bool = True,
    ) -> None:
        self.base = base
        self.client = client
        self.hl_cfg = cfg
        self.async_refresh = bool(async_refresh)
        self.task = (initial_task or cfg.fallback_task or "Place bag clip in bowl").strip()
        self._last_call = 0.0
        self._pending_refresh = True
        self._lock = threading.Lock()
        self._refresh_thread: threading.Thread | None = None
        base_cfg = getattr(base, "cfg", None)
        use_depth = bool(getattr(base_cfg, "use_depth", False)) if base_cfg is not None else False
        depth_cam = getattr(base_cfg, "depth_camera_name", "wrist") if base_cfg is not None else "wrist"
        self.cfg = type("Cfg", (), {"use_depth": use_depth, "depth_camera_name": depth_cam})()
        self._apply_task(self.task)

    def _apply_task(self, task: str) -> None:
        task = (task or "").strip() or self.hl_cfg.fallback_task
        self.task = task
        base_cfg = getattr(self.base, "cfg", None)
        if base_cfg is not None and hasattr(base_cfg, "task"):
            base_cfg.task = task

    def _as_image_list(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
    ) -> list[np.ndarray]:
        if isinstance(image_rgb, (list, tuple)):
            return [np.asarray(x) for x in image_rgb]
        return [np.asarray(image_rgb)]

    def _run_refresh(self, images: list[np.ndarray]) -> None:
        prev = self.task
        new_task = self.client.generate_task(
            images,
            prompt=str(self.hl_cfg.prompt).strip(),
            on_error_task=self.task,
        )
        reason = str(getattr(self.client, "last_reason", "") or "").strip()
        with self._lock:
            # Always print so the operator console stays "live" even when the task sticks.
            print(
                f"[gemini] reason: {reason or '(no reason)'}\n"
                f"[gemini] task: {new_task!r}"
                + ("" if new_task == prev else "  (changed)"),
                flush=True,
            )
            try:
                _LIVE_REASON_PATH.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "ts": time.time(),
                    "reason": reason,
                    "task": new_task,
                    "changed": new_task != prev,
                }
                tmp = _LIVE_REASON_PATH.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
                tmp.replace(_LIVE_REASON_PATH)
            except OSError:
                pass
            self._apply_task(new_task)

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
                except Exception as exc:  # noqa: BLE001 — never kill the control loop
                    print(f"[gemini] async refresh failed ({exc!r})", flush=True)

            self._refresh_thread = threading.Thread(target=_worker, daemon=True, name="gemini-refresh")
            self._refresh_thread.start()
            return
        self._run_refresh(images)
        self._last_call = time.monotonic()
        self._pending_refresh = False

    def reset(self) -> None:
        if hasattr(self.base, "reset"):
            self.base.reset()
        self._pending_refresh = True
        self._last_call = 0.0

    def select_action(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
        state: np.ndarray,
        depth_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        images = self._as_image_list(image_rgb)
        self._maybe_refresh(images, force=self._pending_refresh)
        try:
            return self.base.select_action(image_rgb, state, depth_u16=depth_u16)
        except TypeError:
            return self.base.select_action(image_rgb, state)
