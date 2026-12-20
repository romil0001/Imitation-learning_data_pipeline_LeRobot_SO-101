"""Google AI Studio Gemini client for high-level task text (free tier)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, fields
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml


class GeminiClientError(RuntimeError):
    """Raised when the API key is missing or the SDK cannot be imported."""


SKILLS = frozenset(
    {
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "MOVE_FORWARD",
        "MOVE_BACK",
        "GRASP",
        "LIFT",
        "PLACE",
        "HOLD",
    }
)


@dataclass
class GeminiPlan:
    """Parsed Gemini planner reply."""

    task: str
    reason: str = ""
    skill: str = ""
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0


@dataclass
class GeminiHlConfig:
    model: str = "gemini-3.5-flash-lite"
    period_s: float = 2.0
    max_side: int = 384
    jpeg_quality: int = 70
    fallback_task: str = "Move toward bag clip, grasp, lift, place in bowl"
    fallback_skill: str = "HOLD"
    max_task_chars: int = 140
    max_reason_chars: int = 320
    backoff_s: float = 2.0
    backend: str = "api"
    agy_bin: str = ""
    # Joint-executor knobs (used by gemini-skills; ignored by language HL).
    pan_delta_deg: float = 2.0
    forward_lift_deg: float = 1.5
    forward_elbow_deg: float = 1.2
    lift_shoulder_deg: float = 2.0
    lift_elbow_deg: float = -1.5
    place_step_deg: float = 3.0
    gripper_open: float = 55.0
    gripper_closed: float = 15.0
    max_dx: float = 1.0
    max_dy: float = 1.0
    max_dz: float = 1.0
    use_depth: bool = True
    use_ik: bool = False
    ik_step_mm: float = 18.0
    ik_iters: int = 8
    ik_damping: float = 1.5
    ik_max_joint_step_deg: float = 2.0
    prompt: str = (
        "You are a high-level planner for a tabletop robot arm with wrist/overhead cameras. "
        "Look at the image(s). Infer where the bag clip and bowl are relative to the gripper "
        "(left/right/forward/back/up/down). Reply with JSON only, no markdown: "
        '{"reason":"<2-3 sentences: where objects are; which way to move for grasp; '
        'grasp then lift; which way to turn/move to place in the bowl>",'
        '"task":"<one imperative under 140 chars with direction + current phase>"} '
        "Task styles: 'Move left toward bag clip to grasp', 'Close gripper on bag clip', "
        "'Lift bag clip up', 'Turn right toward bowl with bag clip', "
        "'Lower bag clip into bowl and open gripper'. "
        "One current phase in task; full sequence plan in reason. Prefer left/right/forward/back/up/down."
    )


def default_gemini_config_path(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parents[1]
    return base / "config" / "gemini_hl.yaml"


def default_gemini_skills_config_path(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parents[1]
    return base / "config" / "gemini_skills.yaml"


def normalize_skill(raw: str, *, fallback: str = "HOLD") -> str:
    """Map free text / enum to a canonical skill name."""
    s = (raw or "").strip().upper().replace("-", "_").replace(" ", "_")
    if s in SKILLS:
        return s
    # Compact forms from the model
    aliases = {
        "LEFT": "MOVE_LEFT",
        "RIGHT": "MOVE_RIGHT",
        "FORWARD": "MOVE_FORWARD",
        "BACK": "MOVE_BACK",
        "BACKWARD": "MOVE_BACK",
        "OPEN": "HOLD",
        "WAIT": "HOLD",
        "CLOSE": "GRASP",
        "CLOSE_GRIPPER": "GRASP",
        "PICK": "GRASP",
        "DROP": "PLACE",
        "RELEASE": "PLACE",
    }
    if s in aliases:
        return aliases[s]
    low = (raw or "").strip().lower()
    if not low:
        return fallback if fallback in SKILLS else "HOLD"
    # Directions first so "Move left … to grasp" maps to MOVE_LEFT, not GRASP.
    if "left" in low:
        return "MOVE_LEFT"
    if "right" in low:
        return "MOVE_RIGHT"
    if "forward" in low or "ahead" in low:
        return "MOVE_FORWARD"
    if "back" in low or "retreat" in low:
        return "MOVE_BACK"
    if "place" in low or ("bowl" in low and "lift" not in low):
        return "PLACE"
    if "lift" in low or "raise" in low:
        return "LIFT"
    if "grasp" in low or "close gripper" in low or "pinch" in low:
        return "GRASP"
    if "hold" in low or "wait" in low:
        return "HOLD"
    return fallback if fallback in SKILLS else "HOLD"


def _clip_delta(value: Any, limit: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    lim = abs(float(limit)) if limit else 1.0
    return float(np.clip(v, -lim, lim))


def load_gemini_hl_config(path: str | Path | None = None) -> GeminiHlConfig:
    if not path:
        return GeminiHlConfig()
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Gemini config {p} must be a mapping")
    known = {f.name for f in fields(GeminiHlConfig)}
    kwargs = {k: v for k, v in data.items() if k in known}
    return GeminiHlConfig(**kwargs)


def _load_dotenv_key(env_var: str) -> str:
    """Read ``env_var`` from project ``.env`` if unset in the process env."""
    if (os.environ.get(env_var) or "").strip():
        return ""
    try:
        from so101.config import load_env_file, project_root

        path = project_root() / ".env"
        if not path.is_file():
            return ""
        return (load_env_file(path).get(env_var) or "").strip()
    except Exception:
        return ""


def require_api_key(env_var: str = "GEMINI_API_KEY") -> str:
    key = (os.environ.get(env_var) or "").strip() or _load_dotenv_key(env_var)
    if key and not (os.environ.get(env_var) or "").strip():
        os.environ[env_var] = key
    if not key:
        raise GeminiClientError(
            f"{env_var} is not set. Put it in the project .env or export it, e.g.\n"
            f"  export {env_var}='...'\n"
            "Create/rotate keys at https://aistudio.google.com/apikey "
            "(never commit the key)."
        )
    return key


def _resize_rgb(image: np.ndarray, max_side: int) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"Expected HxWx3 RGB, got shape {getattr(arr, 'shape', None)}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    h, w = int(arr.shape[0]), int(arr.shape[1])
    side = max(h, w)
    if side <= max_side or max_side <= 0:
        return np.asarray(arr, dtype=np.uint8)
    scale = max_side / float(side)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    try:
        from PIL import Image
    except ImportError as exc:
        raise GeminiClientError(
            "Pillow is required to resize frames for Gemini. "
            "Install pillow in the LeRobot conda env."
        ) from exc
    img = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    img = img.resize((nw, nh), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def rgb_to_jpeg_bytes(image: np.ndarray, *, max_side: int = 512, quality: int = 85) -> bytes:
    try:
        from PIL import Image
    except ImportError as exc:
        raise GeminiClientError(
            "Pillow is required to encode JPEG for Gemini. "
            "Install pillow in the LeRobot conda env."
        ) from exc
    rgb = _resize_rgb(image, max_side)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality), optimize=True)
    return buf.getvalue()


_JSON_RE = re.compile(r"\{(?:[^{}]|\{[^{}]*\})*\}", re.DOTALL)


def parse_plan_json(
    text: str,
    *,
    max_chars: int = 80,
    max_reason_chars: int = 240,
    fallback: str = "",
    fallback_skill: str = "HOLD",
) -> GeminiPlan:
    """Parse ``{"task"|"skill":..., "reason":..., "dx"|"dy"|"dz":...}``."""
    raw = (text or "").strip()
    fb = (fallback or "").strip()
    fb_skill = normalize_skill(fallback_skill, fallback="HOLD")
    if not raw:
        return GeminiPlan(task=fb or fb_skill, reason="", skill=fb_skill)
    candidates: list[str] = [raw]
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    match = _JSON_RE.search(raw)
    if match:
        candidates.insert(0, match.group(0))
    for cand in candidates:
        try:
            data = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        reason = str(data.get("reason") or data.get("reasoning") or "").strip()
        skill_raw = str(data.get("skill") or "").strip()
        task = str(data.get("task") or "").strip()
        dx = _clip_delta(data.get("dx", 0.0), 1.0)
        dy = _clip_delta(data.get("dy", 0.0), 1.0)
        dz = _clip_delta(data.get("dz", 0.0), 1.0)
        if skill_raw or task:
            skill = normalize_skill(skill_raw or task, fallback=fb_skill)
            if not task:
                task = skill
            return GeminiPlan(
                task=task[: max(1, int(max_chars))],
                reason=reason[: max(0, int(max_reason_chars))],
                skill=skill,
                dx=dx,
                dy=dy,
                dz=dz,
            )
    # Last resort: treat the whole reply as the task if it is short and plain.
    if "\n" not in raw and len(raw) <= max_chars and "{" not in raw:
        skill = normalize_skill(raw, fallback=fb_skill)
        return GeminiPlan(task=raw, reason="", skill=skill)
    return GeminiPlan(task=fb or fb_skill, reason="", skill=fb_skill)


def parse_task_json(text: str, *, max_chars: int = 80, fallback: str = "") -> str:
    return parse_plan_json(text, max_chars=max_chars, fallback=fallback).task


class TaskGenerator(Protocol):
    def generate_task(
        self,
        images: list[np.ndarray],
        *,
        prompt: str,
        on_error_task: str | None = None,
    ) -> str: ...

    last_reason: str


class PlanGenerator(Protocol):
    def generate_plan(
        self,
        images: list[np.ndarray],
        *,
        prompt: str,
        on_error_plan: GeminiPlan | None = None,
    ) -> GeminiPlan: ...

    last_reason: str


class GeminiTaskClient:
    """Calls Gemini with one or more RGB frames; returns a short task string."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        max_side: int = 512,
        jpeg_quality: int = 85,
        max_task_chars: int = 80,
        max_reason_chars: int = 240,
        fallback_task: str = "Place bag clip in bowl",
        backoff_s: float = 2.0,
        client: Any | None = None,
        backend: str = "api",
        agy_bin: str = "",
    ) -> None:
        self.backend = (backend or "api").strip().lower()
        self.agy_bin = str(agy_bin or "")
        if self.backend == "agy":
            self.api_key = ""
        else:
            self.api_key = api_key if api_key is not None else require_api_key()
        self.model = model
        self.max_side = int(max_side)
        self.jpeg_quality = int(jpeg_quality)
        self.max_task_chars = int(max_task_chars)
        self.max_reason_chars = int(max_reason_chars)
        self.fallback_task = str(fallback_task)
        self.backoff_s = float(backoff_s)
        self._client = client
        self._next_ok_at = 0.0
        self._current_backoff = float(backoff_s)
        self.last_reason: str = ""
        self.last_raw: str = ""
        self.last_plan: GeminiPlan = GeminiPlan(task=self.fallback_task, skill="HOLD")

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google import genai
        except ImportError as exc:
            raise GeminiClientError(
                "google-genai is not installed. In the LeRobot conda env run:\n"
                "  pip install google-genai"
            ) from exc
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_model(self, images: list[np.ndarray], prompt: str) -> str:
        if self.backend == "agy":
            from PIL import Image

            from so101.agy_vlm import run_agy_vision_json
            from so101.config import project_root

            out_dir = project_root() / "outputs" / "agy_vlm"
            out_dir.mkdir(parents=True, exist_ok=True)
            img_paths: list[Path] = []
            for idx, img in enumerate(images):
                rgb = _resize_rgb(img, self.max_side)
                p = out_dir / f"hl_{idx}.jpg"
                Image.fromarray(rgb).save(p, format="JPEG", quality=int(self.jpeg_quality), optimize=True)
                img_paths.append(p)
            schema = {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "task": {"type": "string"},
                    "reason": {"type": "string"},
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                    "dz": {"type": "number"},
                },
                "required": ["reason"],
            }
            data, _ = run_agy_vision_json(
                img_paths,
                prompt,
                schema,
                model=self.model,
                agy_bin=self.agy_bin,
            )
            return json.dumps(data)

        try:
            from google.genai import types
        except ImportError:
            types = None  # type: ignore[assignment]

        parts: list[Any] = [prompt]
        for img in images:
            jpeg = rgb_to_jpeg_bytes(img, max_side=self.max_side, quality=self.jpeg_quality)
            if types is not None:
                parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
            else:
                parts.append({"mime_type": "image/jpeg", "data": jpeg})
        client = self._ensure_client()
        response = client.models.generate_content(model=self.model, contents=parts)
        text = getattr(response, "text", None) or ""
        if not text and getattr(response, "candidates", None):
            try:
                text = response.candidates[0].content.parts[0].text
            except (AttributeError, IndexError, TypeError):
                text = ""
        return str(text)

    def generate_plan(
        self,
        images: list[np.ndarray],
        *,
        prompt: str,
        on_error_plan: GeminiPlan | None = None,
    ) -> GeminiPlan:
        """Return a typed plan (skill + optional deltas). Keeps prior plan on API faults."""
        keep = on_error_plan or GeminiPlan(
            task=self.fallback_task,
            skill=normalize_skill(self.fallback_task, fallback="HOLD"),
        )
        if not keep.skill:
            keep = GeminiPlan(
                task=keep.task or self.fallback_task,
                reason=keep.reason,
                skill=normalize_skill(keep.task or self.fallback_task, fallback="HOLD"),
                dx=keep.dx,
                dy=keep.dy,
                dz=keep.dz,
            )
        now = time.monotonic()
        if now < self._next_ok_at:
            return keep
        if not images:
            return keep
        try:
            self.last_raw = self._call_model(images, prompt)
            plan = parse_plan_json(
                self.last_raw,
                max_chars=self.max_task_chars,
                max_reason_chars=self.max_reason_chars,
                fallback=keep.task or self.fallback_task,
                fallback_skill=keep.skill or "HOLD",
            )
            if not plan.skill:
                plan.skill = normalize_skill(plan.task, fallback=keep.skill or "HOLD")
            self.last_reason = plan.reason
            self.last_plan = plan
            self._current_backoff = self.backoff_s
            self._next_ok_at = 0.0
            return plan
        except GeminiClientError:
            raise
        except Exception as exc:  # noqa: BLE001 — keep robot loop alive on API faults
            msg = str(exc).lower()
            is_rate = "429" in msg or "resource_exhausted" in msg or "rate" in msg
            delay = self._current_backoff if is_rate else min(self._current_backoff, 5.0)
            self._next_ok_at = time.monotonic() + delay
            self._current_backoff = min(60.0, max(self.backoff_s, delay * 2.0))
            self.last_reason = ""
            print(f"[gemini] request failed ({exc!r}); keeping prior skill, backoff {delay:.1f}s", flush=True)
            return keep

    def generate_task(
        self,
        images: list[np.ndarray],
        *,
        prompt: str,
        on_error_task: str | None = None,
    ) -> str:
        """Return a short task string. On rate-limit/network errors, keep ``on_error_task``."""
        keep = (on_error_task if on_error_task is not None else self.fallback_task).strip()
        keep = keep or self.fallback_task
        plan = self.generate_plan(
            images,
            prompt=prompt,
            on_error_plan=GeminiPlan(task=keep, skill=normalize_skill(keep, fallback="HOLD")),
        )
        return plan.task or keep