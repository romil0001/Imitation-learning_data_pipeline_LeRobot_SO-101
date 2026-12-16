"""Two-stage language chaining via Gemini VLM over the overhead camera.

Watches the overhead RGB stream asynchronously and switches SmolVLA's language
prompt between:
  1. Clear: when an occluding object covers the target, e.g.
     "pick up the <occluder> and place it to the left"
  2. Grasp: once the target is exposed, e.g.
     "pick up the <target> and put it in the bowl" (or configured target_task)
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

Stage = Literal["grasp", "clear"]

_SYSTEM_PROMPT = (
    "You are a robotic manipulation supervisor watching an overhead camera. "
    "Determine whether the target object for the task is covered or blocked "
    "from above by another object (an occluder) that must be moved aside first.\n"
    "Respond ONLY with a single JSON object with keys:\n"
    '  "covered": boolean (true if another object is on top of or blocking the target, false if the target is clearly exposed),\n'
    '  "occluder": string (short noun phrase for the top blocking object, e.g. "red cloth" or "pen", or "" if not covered),\n'
    '  "reason": string (brief 1-sentence explanation)'
)


@dataclass
class GeminiHLConfig:
    target_task: str = "Place keys into metal cup"
    target_name: str = ""
    clear_prompt_template: str = "pick up the {occluder} and place it to the left"
    overhead_camera_name: str = "overhead"
    camera_names: tuple[str, ...] = ("wrist", "overhead")
    poll_interval_s: float = 1.5
    confirm_frames: int = 2
    model: str = "gemini-2.5-flash"
    reset_on_switch: bool = True
    api_key_env: str = "GEMINI_API_KEY"
    use_depth: bool = False
    depth_camera_name: str = "wrist"


@dataclass(frozen=True)
class VLMDecision:
    covered: bool
    occluder: str = ""
    reason: str = ""


def parse_vlm_json(text: str) -> VLMDecision:
    """Parse Gemini JSON output, tolerating markdown code fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    data = json.loads(cleaned)
    covered = bool(data.get("covered", False))
    occluder = str(data.get("occluder", "") or "").strip()
    reason = str(data.get("reason", "") or "").strip()
    if covered and not occluder:
        occluder = "object"
    return VLMDecision(covered=covered, occluder=occluder, reason=reason)


def _encode_jpeg_rgb(image_rgb: np.ndarray) -> bytes:
    from PIL import Image

    arr = np.asarray(image_rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def make_gemini_vlm_fn(
    *,
    model: str = "gemini-2.5-flash",
    api_key_env: str = "GEMINI_API_KEY",
    client: Any | None = None,
) -> Callable[[np.ndarray, str], VLMDecision]:
    """Create a callable ``(overhead_rgb, query_prompt) -> VLMDecision`` using google-genai."""

    def _query(overhead_rgb: np.ndarray, query_prompt: str) -> VLMDecision:
        nonlocal client
        from google import genai
        from google.genai import types

        if client is None:
            api_key = os.environ.get(api_key_env, "").strip()
            if not api_key:
                raise RuntimeError(
                    f"Missing {api_key_env} environment variable for Gemini high-level policy"
                )
            client = genai.Client(api_key=api_key)

        jpeg_bytes = _encode_jpeg_rgb(overhead_rgb)
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                query_prompt,
            ],
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        return parse_vlm_json(response.text or "{}")

    return _query


def _walk_policy_chain(policy: Any) -> list[Any]:
    seen: set[int] = set()
    chain: list[Any] = []
    cur = policy
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = getattr(cur, "base", None)
    return chain


def set_policy_task(policy: Any, task: str) -> bool:
    """Update the active language task on the underlying policy chain."""
    updated = False
    for node in _walk_policy_chain(policy):
        setter = getattr(node, "set_task", None)
        if callable(setter):
            setter(task)
            updated = True
            continue
        cfg = getattr(node, "cfg", None)
        if cfg is not None and hasattr(cfg, "task"):
            cfg.task = task
            updated = True
    return updated


def _call_select(
    policy: Any,
    image_rgb: Any,
    state: np.ndarray,
    depth_u16: np.ndarray | None,
) -> np.ndarray:
    try:
        action = policy.select_action(image_rgb, state, depth_u16=depth_u16)
    except TypeError:
        action = policy.select_action(image_rgb, state)
    return np.asarray(action, dtype=np.float32).reshape(-1)


class GeminiHLPolicy:
    """Wraps a language-conditioned policy (e.g. SmolVLA or HybridGraspPolicy(SmolVLA)).

    Polls the overhead camera asynchronously via Gemini to switch between a
    clearing prompt (when the target is covered) and the target grasp prompt
    (once exposed).
    """

    def __init__(
        self,
        base: Any,
        cfg: GeminiHLConfig | None = None,
        *,
        vlm_fn: Callable[[np.ndarray, str], VLMDecision | dict[str, Any]] | None = None,
        now: Callable[[], float] = time.monotonic,
        sync: bool = False,
    ) -> None:
        self.base = base
        resolved_cfg = cfg or GeminiHLConfig()
        base_cfg = getattr(base, "cfg", None)
        use_depth = bool(getattr(base_cfg, "use_depth", resolved_cfg.use_depth))
        depth_name = str(getattr(base_cfg, "depth_camera_name", resolved_cfg.depth_camera_name))
        self.cfg = replace(resolved_cfg, use_depth=use_depth, depth_camera_name=depth_name)
        self._now = now
        self._sync = bool(sync)
        self._vlm_fn = vlm_fn or make_gemini_vlm_fn(
            model=self.cfg.model,
            api_key_env=self.cfg.api_key_env,
        )

        self.hl_cfg = self.cfg
        self.cfg_eval = type("Cfg", (), {"use_depth": use_depth, "depth_camera_name": depth_name})()

        self._executor: ThreadPoolExecutor | None = (
            None if self._sync else ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemini-hl")
        )
        self._inflight: tuple[int, Future[VLMDecision]] | None = None
        self._epoch = 0
        self._last_poll_t = -1e9
        self._stage: Stage = "grasp"
        self._active_task = self.hl_cfg.target_task
        self._pending_stage: Stage | None = None
        self._pending_count = 0
        self.last_decision: VLMDecision | None = None

        set_policy_task(self.base, self._active_task)

    @property
    def cfg(self) -> GeminiHLConfig:  # type: ignore[override]
        return self._hl_cfg

    @cfg.setter
    def cfg(self, value: GeminiHLConfig) -> None:
        self._hl_cfg = value

    @property
    def stage(self) -> Stage:
        return self._stage

    @property
    def active_task(self) -> str:
        return self._active_task

    @property
    def use_depth(self) -> bool:
        return bool(self.cfg_eval.use_depth)

    @property
    def depth_camera_name(self) -> str:
        return str(self.cfg_eval.depth_camera_name)

    def _overhead_index(self, n_images: int) -> int:
        names = tuple(self._hl_cfg.camera_names)
        if self._hl_cfg.overhead_camera_name in names:
            idx = names.index(self._hl_cfg.overhead_camera_name)
            if idx < n_images:
                return idx
        return min(1, n_images - 1)

    def _extract_overhead(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
    ) -> np.ndarray:
        if isinstance(image_rgb, (list, tuple)):
            if not image_rgb:
                raise ValueError("Expected at least one camera image")
            return np.asarray(image_rgb[self._overhead_index(len(image_rgb))])
        return np.asarray(image_rgb)

    def _build_query_prompt(self) -> str:
        target = self._hl_cfg.target_name.strip()
        target_desc = f'"{target}" (for task: "{self._hl_cfg.target_task}")' if target else f'for task: "{self._hl_cfg.target_task}"'
        return (
            f"Target {target_desc}. Current stage: {self._stage}. "
            "Is the target currently covered or occluded by another object?"
        )

    def _format_task_for_decision(self, decision: VLMDecision) -> tuple[Stage, str]:
        if decision.covered:
            occluder = decision.occluder or "object"
            target = self._hl_cfg.target_name.strip() or "target"
            prompt = self._hl_cfg.clear_prompt_template.format(
                occluder=occluder,
                target=target,
            )
            return "clear", prompt
        return "grasp", self._hl_cfg.target_task

    def _invoke_vlm(self, frame: np.ndarray, prompt: str) -> VLMDecision:
        raw = self._vlm_fn(frame, prompt)
        if isinstance(raw, VLMDecision):
            return raw
        if isinstance(raw, dict):
            covered = bool(raw.get("covered", False))
            occluder = str(raw.get("occluder", "") or "").strip()
            if covered and not occluder:
                occluder = "object"
            return VLMDecision(
                covered=covered,
                occluder=occluder,
                reason=str(raw.get("reason", "") or "").strip(),
            )
        raise TypeError(f"Unsupported VLM decision type: {type(raw)!r}")

    def _apply_decision(self, decision: VLMDecision) -> None:
        self.last_decision = decision
        next_stage, next_task = self._format_task_for_decision(decision)
        if next_stage == self._stage:
            self._pending_stage = None
            self._pending_count = 0
            if next_stage == "clear" and next_task != self._active_task:
                self._active_task = next_task
                set_policy_task(self.base, next_task)
            return

        if self._pending_stage == next_stage:
            self._pending_count += 1
        else:
            self._pending_stage = next_stage
            self._pending_count = 1

        if self._pending_count < max(1, int(self._hl_cfg.confirm_frames)):
            return

        self._stage = next_stage
        self._active_task = next_task
        self._pending_stage = None
        self._pending_count = 0
        set_policy_task(self.base, next_task)
        if self._hl_cfg.reset_on_switch and hasattr(self.base, "reset"):
            self.base.reset()
        print(
            f"[gemini-hl] stage={self._stage} task={self._active_task!r}"
            + (f" ({decision.reason})" if decision.reason else ""),
            flush=True,
        )

    def _harvest_inflight(self) -> None:
        if self._inflight is None:
            return
        epoch, fut = self._inflight
        if not fut.done():
            return
        self._inflight = None
        if epoch != self._epoch:
            return
        try:
            decision = fut.result()
        except Exception as exc:  # noqa: BLE001
            print(f"[gemini-hl] VLM poll failed (keeping {self._stage}): {exc}", flush=True)
            return
        self._apply_decision(decision)

    def _maybe_poll(self, overhead_rgb: np.ndarray) -> None:
        self._harvest_inflight()
        t = self._now()
        if t - self._last_poll_t < float(self._hl_cfg.poll_interval_s):
            return
        if self._inflight is not None:
            return
        self._last_poll_t = t
        query = self._build_query_prompt()
        frame = overhead_rgb.copy()
        if self._sync or self._executor is None:
            try:
                decision = self._invoke_vlm(frame, query)
            except Exception as exc:  # noqa: BLE001
                print(f"[gemini-hl] VLM poll failed (keeping {self._stage}): {exc}", flush=True)
                return
            self._apply_decision(decision)
            return
        fut = self._executor.submit(self._invoke_vlm, frame, query)
        self._inflight = (self._epoch, fut)

    def reset(self) -> None:
        self._epoch += 1
        self._inflight = None
        self._last_poll_t = -1e9
        self._stage = "grasp"
        self._active_task = self._hl_cfg.target_task
        self._pending_stage = None
        self._pending_count = 0
        self.last_decision = None
        set_policy_task(self.base, self._active_task)
        if hasattr(self.base, "reset"):
            self.base.reset()

    def select_action(
        self,
        image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
        state: np.ndarray,
        depth_u16: np.ndarray | None = None,
    ) -> np.ndarray:
        overhead = self._extract_overhead(image_rgb)
        self._maybe_poll(overhead)
        return _call_select(self.base, image_rgb, state, depth_u16)

    def close(self) -> None:
        self._epoch += 1
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
