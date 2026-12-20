"""Zero-API-key vision language interface via the local Antigravity CLI (``agy``)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np

from so101.config import project_root

BUNDLED_AGY_PATH = Path("/Applications/Gemini.app/Contents/Helpers/agy")

_PICK_PLACE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pick_yx": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
        "place_yx": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
        "pick_label": {"type": "string"},
        "place_label": {"type": "string"},
        "elevated_est_mm": {"type": "number"},
        "place_rim_est_mm": {"type": "number"},
        "pick_yaw_deg": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": [
        "pick_yx",
        "place_yx",
        "pick_label",
        "place_label",
        "elevated_est_mm",
        "pick_yaw_deg",
        "reason",
    ],
}

_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "cube_in_bowl": {"type": "boolean"},
        "bowl_empty": {"type": "boolean"},
        "arm_clear": {"type": "boolean"},
        "success": {"type": "boolean"},
    },
    "required": ["reason", "cube_in_bowl", "bowl_empty", "arm_clear", "success"],
}


@dataclass(frozen=True)
class VlmPickPlaceDetection:
    """Localized pick and place targets returned by ``agy`` VLM."""

    pick_yx: tuple[float, float]
    place_yx: tuple[float, float]
    pick_uv: tuple[float, float]
    place_uv: tuple[float, float]
    pick_label: str
    place_label: str
    elevated_est_mm: float
    reason: str
    duration_s: float
    model: str
    image_path: Path
    pick_yaw_deg: float = 0.0
    place_rim_est_mm: float | None = None
    place_bbox_xyxy: tuple[float, float, float, float] | None = None


def resolve_agy_binary(explicit: str = "") -> Path:
    """Locate an executable ``agy`` CLI binary without requiring a separate API key."""
    candidates: list[Path] = []
    if (explicit or "").strip():
        candidates.append(Path(explicit.strip()))
    env_bin = (os.environ.get("AGY_BIN") or "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    which_bin = shutil.which("agy")
    if which_bin:
        candidates.append(Path(which_bin))
    candidates.append(Path.home() / ".local" / "bin" / "agy")
    candidates.append(BUNDLED_AGY_PATH)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Antigravity CLI (`agy`) not found. Install it with:\n"
        "  curl -fsSL https://antigravity.google/cli/install.sh | bash\n"
        "or pass AGY_BIN=/path/to/agy."
    )


def _save_rgb_jpeg(image_rgb: np.ndarray, out_path: Path, *, quality: int = 90) -> Path:
    from PIL import Image

    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"Expected HxWx3 RGB image, got shape {getattr(arr, 'shape', None)}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out_path, format="JPEG", quality=int(quality))
    return out_path


def _extract_json_dict(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        raise RuntimeError("Empty output from agy CLI")
    candidates: list[str] = []
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            candidates.append(ln)
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1))
    brace = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if brace:
        candidates.append(brace.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise RuntimeError(f"Could not parse JSON from agy output: {raw[:400]}")


def run_agy_vision_json(
    image_paths: list[Path | str] | tuple[Path | str, ...],
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str = "gemini-3.5-flash-lite",
    timeout_s: float = 30.0,
    agy_bin: str = "",
    cwd: Path | None = None,
) -> tuple[dict[str, Any], float]:
    """Run headless ``agy -p`` over workspace image(s) and return ``(structured_json, duration_s)``."""
    bin_path = resolve_agy_binary(agy_bin)
    run_cwd = Path(cwd) if cwd is not None else project_root()
    abs_paths = [str(Path(p).resolve()) for p in image_paths]
    img_lines = "\n".join(f"- {p}" for p in abs_paths)
    full_prompt = (
        f"Image file(s):\n{img_lines}\n\n"
        "Call read_file ONCE on each listed image path and answer visually based only on what you see. "
        "Do NOT run shell commands, inspect other files, or write files. "
        "Reply immediately with JSON matching the schema.\n\n"
        f"{prompt.strip()}"
    )
    cmd = [
        str(bin_path),
        "--model",
        str(model),
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(schema, separators=(",", ":")),
        "--print-timeout",
        f"{max(5, int(round(timeout_s)))}s",
        "--disable-slash-commands",
        "-p",
        full_prompt,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(run_cwd),
        capture_output=True,
        text=True,
        timeout=float(timeout_s) + 15.0,
        check=False,
    )
    if not (proc.stdout or "").strip():
        err = (proc.stderr or "").strip()
        raise RuntimeError(f"agy exited with code {proc.returncode}: {err[:400]}")

    envelope = _extract_json_dict(proc.stdout)
    status = str(envelope.get("status") or "").upper()
    if status != "SUCCESS":
        err = envelope.get("error") or proc.stderr or envelope
        raise RuntimeError(f"agy failed (status={status or proc.returncode}): {err}")

    structured = envelope.get("structured_output")
    if isinstance(structured, dict):
        return structured, float(envelope.get("duration_seconds") or 0.0)
    resp_text = str(envelope.get("response") or "")
    return _extract_json_dict(resp_text), float(envelope.get("duration_seconds") or 0.0)


def locate_pick_place(
    image_rgb: np.ndarray,
    *,
    task: str = "Place the Rubik's cube in the bowl",
    model: str = "gemini-3.5-flash-lite",
    timeout_s: float = 30.0,
    agy_bin: str = "",
    work_dir: Path | None = None,
    image_path: str | Path | None = None,
    base_rgb: np.ndarray | None = None,
    wrist_rgb: np.ndarray | None = None,
) -> VlmPickPlaceDetection:
    """Ask ``agy`` VLM to locate pick and place targets in normalized ``[y, x]`` (0..1000)."""
    arr = np.asarray(image_rgb)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    out_dir = Path(work_dir) if work_dir is not None else (project_root() / "outputs" / "agy_vlm")
    if image_path is not None and Path(image_path).is_file():
        img_file = Path(image_path).resolve()
    else:
        img_file = _save_rgb_jpeg(arr, out_dir / "latest_overhead.jpg").resolve()

    image_paths: list[Path] = [img_file]
    extra_notes: list[str] = []
    if base_rgb is not None:
        base_file = _save_rgb_jpeg(base_rgb, out_dir / "latest_base.jpg").resolve()
        image_paths.append(base_file)
        extra_notes.append(
            f"- Image {len(image_paths)} is a side-view camera from the robot base: use it to judge whether "
            "the target object sits flat on the table (elevated_est_mm=0) or on top of a box/stand "
            "(estimate the pedestal height in mm, e.g. 25 or 50, NOT including the cube itself)."
        )
    if wrist_rgb is not None:
        wrist_file = _save_rgb_jpeg(wrist_rgb, out_dir / "latest_wrist.jpg").resolve()
        image_paths.append(wrist_file)
        extra_notes.append(
            f"- Image {len(image_paths)} is the wrist-mounted camera view for additional context."
        )

    cam_note = ""
    if extra_notes:
        cam_note = (
            "\nMulti-camera rules:\n"
            "- Image 1 is the overhead camera: ALWAYS report pick_yx and place_yx in Image 1's pixel coordinates.\n"
            + "\n".join(extra_notes)
        )

    prompt = (
        f'Robot task instruction: "{task}".\n'
        "Locate the center of the object to pick up (pick_yx) and the center of the target "
        "container/location to place it into (place_yx), using normalized [y, x] coordinates "
        "where 0 is top/left edge and 1000 is bottom/right edge.\n"
        "Also estimate:\n"
        "- elevated_est_mm: 0 if the object sits flat on the wooden table, or the pedestal/box height in mm (e.g. 25 or 50) if raised.\n"
        "- place_rim_est_mm: estimated height in mm of the destination container's rim above the table "
        "(e.g. 60 for a bowl, 100 for a cup/mug, 180-210 for a wine glass; omit or 60 if unsure).\n"
        "- pick_yaw_deg: in-plane rotation angle in [-45, 45] degrees of the object's top edges relative to image axes (0 if axis-aligned)."
        f"{cam_note}"
    )
    data, dur_s = run_agy_vision_json(
        image_paths,
        prompt,
        _PICK_PLACE_SCHEMA,
        model=model,
        timeout_s=timeout_s,
        agy_bin=agy_bin,
    )
    py, px = (float(data["pick_yx"][0]), float(data["pick_yx"][1]))
    ly, lx = (float(data["place_yx"][0]), float(data["place_yx"][1]))
    py_c = float(np.clip(py, 0.0, 1000.0))
    px_c = float(np.clip(px, 0.0, 1000.0))
    ly_c = float(np.clip(ly, 0.0, 1000.0))
    lx_c = float(np.clip(lx, 0.0, 1000.0))
    yaw_c = float(np.clip(float(data.get("pick_yaw_deg") or 0.0), -45.0, 45.0))
    raw_rim = data.get("place_rim_est_mm")
    place_rim_c = None if raw_rim is None else float(np.clip(float(raw_rim), 20.0, 250.0))

    return VlmPickPlaceDetection(
        pick_yx=(py_c, px_c),
        place_yx=(ly_c, lx_c),
        pick_uv=(px_c / 1000.0 * w, py_c / 1000.0 * h),
        place_uv=(lx_c / 1000.0 * w, ly_c / 1000.0 * h),
        pick_label=str(data.get("pick_label") or "object").strip(),
        place_label=str(data.get("place_label") or "bowl").strip(),
        elevated_est_mm=max(0.0, float(data.get("elevated_est_mm") or 0.0)),
        reason=str(data.get("reason") or "").strip(),
        duration_s=dur_s,
        model=str(model),
        image_path=img_file,
        pick_yaw_deg=yaw_c,
        place_rim_est_mm=place_rim_c,
    )


def verify_task_done(
    image_rgb: np.ndarray,
    *,
    task: str = "Place the Rubik's cube in the bowl",
    model: str = "gemini-3.5-flash-lite",
    timeout_s: float = 30.0,
    agy_bin: str = "",
    work_dir: Path | None = None,
    base_rgb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Ask ``agy`` VLM to verify from post-action overhead (and optional base) frames whether the task succeeded."""
    out_dir = Path(work_dir) if work_dir is not None else (project_root() / "outputs" / "agy_vlm")
    img_file = _save_rgb_jpeg(image_rgb, out_dir / "latest_verify.jpg").resolve()
    verify_paths = [img_file]
    base_note = ""
    if base_rgb is not None:
        verify_paths.append(_save_rgb_jpeg(base_rgb, out_dir / "latest_verify_base.jpg").resolve())
        base_note = " (Image 2 is the side-view base camera for confirmation)"
    prompt = (
        f'Robot task: "{task}".\n'
        f"Inspect the post-execution camera image(s) carefully{base_note}:\n"
        "1. First describe in 'reason' where the target object currently is and whether the bowl interior is empty or holds the object.\n"
        "2. Set cube_in_bowl=true ONLY if the object is visibly resting inside the bowl interior (false if still on the wooden table or elsewhere).\n"
        "3. Set bowl_empty=true if the bowl interior has no object inside it.\n"
        "4. Set arm_clear=true if the robot arm is clear of the bowl/object.\n"
        "5. Set success=true ONLY when cube_in_bowl is true and bowl_empty is false."
    )
    data, dur_s = run_agy_vision_json(
        verify_paths,
        prompt,
        _VERIFY_SCHEMA,
        model=model,
        timeout_s=timeout_s,
        agy_bin=agy_bin,
    )
    cube_in_bowl = bool(data.get("cube_in_bowl", False))
    bowl_empty = bool(data.get("bowl_empty", True))
    success = cube_in_bowl and not bowl_empty
    return {
        "success": success,
        "cube_in_bowl": cube_in_bowl,
        "bowl_empty": bowl_empty,
        "arm_clear": bool(data.get("arm_clear", True)),
        "reason": str(data.get("reason") or "").strip(),
        "duration_s": dur_s,
        "image_path": str(img_file),
    }
