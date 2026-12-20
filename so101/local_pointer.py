"""Local open-weight object pointing using Florence-2 (0.23B).

Runs 100% offline on Apple Silicon (MPS), 4 GB CUDA GPUs, or CPU.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from so101.agy_vlm import VlmPickPlaceDetection, _save_rgb_jpeg

DEFAULT_FLORENCE_MODEL_ID = "florence-community/Florence-2-base"
D405_FOCAL_PX_640 = 395.0


@dataclass(frozen=True)
class PointDetection:
    label: str
    cx_px: float
    cy_px: float
    cx_norm: float  # [0, 1]
    cy_norm: float  # [0, 1]
    bbox_xyxy: tuple[float, float, float, float]


def _resolve_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LocalFlorencePointer:
    """Phrase-grounding pointer for localizing targets (e.g., 'cube', 'bowl')."""

    DEFAULT_MODEL_ID = DEFAULT_FLORENCE_MODEL_ID
    TASK_PROMPT = "<CAPTION_TO_PHRASE_GROUNDING>"

    def __init__(
        self,
        model_id: str = DEFAULT_FLORENCE_MODEL_ID,
        device: str | None = None,
        *,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = str(model_id or DEFAULT_FLORENCE_MODEL_ID)
        self.device = _resolve_device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        use_native = not self.model_id.startswith("microsoft/")
        if use_native:
            try:
                from transformers import Florence2ForConditionalGeneration

                self.processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    local_files_only=local_files_only,
                )
                self.model = (
                    Florence2ForConditionalGeneration.from_pretrained(
                        self.model_id,
                        dtype=self.dtype,
                        local_files_only=local_files_only,
                    )
                    .to(self.device)
                    .eval()
                )
                return
            except ImportError:
                pass

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def locate(
        self,
        rgb_uint8: np.ndarray,
        phrase: str,
        *,
        task_prompt: str | None = None,
    ) -> list[PointDetection]:
        """Return grounded bounding boxes and center points for ``phrase`` in ``rgb_uint8``."""
        h, w = rgb_uint8.shape[:2]
        pil_img = Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8), mode="RGB")
        prompt_task = task_prompt or self.TASK_PROMPT
        prompt = f"{prompt_task}{phrase}"

        inputs = self.processor(text=prompt, images=pil_img, return_tensors="pt")
        inputs = {
            k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }

        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=128,
            num_beams=3,
            do_sample=False,
        )
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            generated_text,
            task=prompt_task,
            image_size=(w, h),
        )
        res = parsed.get(prompt_task, {})
        bboxes = res.get("bboxes", [])
        labels = res.get("labels", res.get("bboxes_labels", [phrase] * len(bboxes)))

        detections: list[PointDetection] = []
        for bbox, label in zip(bboxes, labels):
            x1, y1, x2, y2 = [float(c) for c in bbox]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            detections.append(
                PointDetection(
                    label=str(label),
                    cx_px=cx,
                    cy_px=cy,
                    cx_norm=cx / max(w, 1),
                    cy_norm=cy / max(h, 1),
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return detections


def _bbox_area(bbox_xyxy: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = bbox_xyxy
    return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))


def _bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _bbox_area(a) + _bbox_area(b) - inter
    return 0.0 if union <= 1e-6 else inter / union


def _is_border_sliver(d: PointDetection, w: int, h: int) -> bool:
    x1, y1, x2, y2 = d.bbox_xyxy
    bw = max(float(x2 - x1), 1.0)
    bh = max(float(y2 - y1), 1.0)
    touches_tb = (y1 <= 4.0) or (y2 >= float(h) - 4.0)
    touches_lr = (x1 <= 4.0) or (x2 >= float(w) - 4.0)
    if touches_tb and (bh < 22.0 or (bw / bh) > 3.5 or d.cy_px < 18.0 or d.cy_px > float(h) - 18.0):
        return True
    if touches_lr and (bw < 22.0 or (bh / bw) > 3.5 or d.cx_px > float(w) - 18.0):
        return True
    return False


def _pick_best_detection(
    detections: Sequence[PointDetection],
    *,
    min_cx_px: float = 120.0,
    max_area_frac: float = 0.25,
    image_wh: tuple[int, int] = (640, 480),
    strict: bool = False,
) -> PointDetection | None:
    """Filter out left robot-arm false positives and oversized boxes (returning None when ``strict=True``)."""
    if not detections:
        return None
    w = max(int(image_wh[0]), 1)
    h = max(int(image_wh[1]), 1)
    img_area = float(w * h)

    non_arm = [
        d
        for d in detections
        if d.cx_px >= min_cx_px and not (d.bbox_xyxy[0] < 120.0 and d.cx_px < 185.0)
    ]
    if strict and not non_arm:
        return None
    pool = non_arm if non_arm else list(detections)

    sized = [d for d in pool if _bbox_area(d.bbox_xyxy) <= max_area_frac * img_area]
    interior = [d for d in sized if not _is_border_sliver(d, w, h)]
    if strict:
        return interior[0] if interior else None
    if interior:
        return interior[0]
    return sized[0] if sized else pool[0]


def _call_locate_prompt(
    pointer: LocalFlorencePointer,
    image_rgb: np.ndarray,
    phrase: str,
    task_prompt: str | None = None,
) -> list[PointDetection]:
    if task_prompt is None:
        return pointer.locate(image_rgb, phrase)
    try:
        return pointer.locate(image_rgb, phrase, task_prompt=task_prompt)
    except TypeError:
        return []


def _locate_with_fallback(
    pointer: LocalFlorencePointer,
    image_rgb: np.ndarray,
    phrase: str,
    *,
    min_cx_px: float,
    max_area_frac: float,
) -> PointDetection | None:
    h, w = image_rgb.shape[:2]
    parts = phrase.strip().split()
    phrases = [phrase] + ([parts[-1]] if len(parts) > 1 else [])
    first_dets: list[PointDetection] = []
    for p in phrases:
        for tp in (None, "<OPEN_VOCABULARY_DETECTION>"):
            dets = _call_locate_prompt(pointer, image_rgb, p, tp)
            if not first_dets and dets:
                first_dets = dets
            best = _pick_best_detection(
                dets,
                min_cx_px=min_cx_px,
                max_area_frac=max_area_frac,
                image_wh=(w, h),
                strict=True,
            )
            if best is not None:
                return best
    return _pick_best_detection(
        first_dets,
        min_cx_px=min_cx_px,
        max_area_frac=max_area_frac,
        image_wh=(w, h),
        strict=False,
    )


def locate_pick_place_local(
    image_rgb: np.ndarray,
    *,
    task: str = "Place the Rubik's cube in the bowl",
    pick_phrase: str = "cube",
    place_phrase: str = "bowl",
    pointer: LocalFlorencePointer | None = None,
    model_id: str = DEFAULT_FLORENCE_MODEL_ID,
    device: str | None = None,
    local_files_only: bool = False,
    image_path: str | Path | None = None,
    save_dir: str | Path = "outputs/agy_vlm",
    elevated_est_mm: float = 0.0,
    allow_pick_inside_place: bool = False,
) -> VlmPickPlaceDetection:
    """Locate pick and place objects locally using Florence-2 phrase grounding."""
    del task
    h, w = image_rgb.shape[:2]
    saved_path = (
        Path(image_path)
        if image_path is not None
        else _save_rgb_jpeg(image_rgb, Path(save_dir) / "latest_overhead.jpg")
    )
    ptr = pointer or LocalFlorencePointer(
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
    )

    t0 = time.perf_counter()
    place_det = _locate_with_fallback(
        ptr,
        image_rgb,
        place_phrase,
        min_cx_px=120.0,
        max_area_frac=0.40,
    )
    pick_dets = _locate_all_with_fallback(ptr, image_rgb, pick_phrase)

    pick_candidates = list(pick_dets)
    if place_det is not None:
        if allow_pick_inside_place:
            bx1, by1, bx2, by2 = place_det.bbox_xyxy
            inside = [
                d
                for d in pick_candidates
                if (bx1 <= d.cx_px <= bx2)
                and (by1 <= d.cy_px <= by2)
                and _bbox_iou(d.bbox_xyxy, place_det.bbox_xyxy) < 0.70
            ]
            if inside:
                pick_candidates = inside
            else:
                pick_candidates = [
                    PointDetection(
                        label=pick_phrase,
                        cx_px=place_det.cx_px,
                        cy_px=place_det.cy_px,
                        cx_norm=place_det.cx_norm,
                        cy_norm=place_det.cy_norm,
                        bbox_xyxy=(
                            place_det.cx_px - 16.0,
                            place_det.cy_px - 16.0,
                            place_det.cx_px + 16.0,
                            place_det.cy_px + 16.0,
                        ),
                    )
                ]
        elif pick_candidates:
            non_container = [
                d for d in pick_candidates if _bbox_iou(d.bbox_xyxy, place_det.bbox_xyxy) < 0.45
            ]
            if non_container:
                pick_candidates = non_container

    img_area = float(max(w, 1) * max(h, 1))
    valid_picks = [
        d
        for d in pick_candidates
        if d.cx_px >= 120.0
        and not (d.bbox_xyxy[0] < 120.0 and d.cx_px < 185.0)
        and _bbox_area(d.bbox_xyxy) <= 0.08 * img_area
    ]
    if (
        not allow_pick_inside_place
        and pick_phrase.strip().lower() == "cube"
        and place_phrase.strip().lower() != "pink box"
        and len(valid_picks) >= 2
        and any(
            _bbox_iou(valid_picks[i].bbox_xyxy, valid_picks[j].bbox_xyxy) < 0.30
            for i in range(len(valid_picks))
            for j in range(i + 1, len(valid_picks))
        )
    ):
        pink_dets = _locate_all_with_fallback(ptr, image_rgb, "pink box")
        if pink_dets:
            non_pink = [
                d
                for d in valid_picks
                if all(_bbox_iou(d.bbox_xyxy, pb.bbox_xyxy) < 0.45 for pb in pink_dets)
            ]
            if non_pink:
                pick_candidates = non_pink
                valid_picks = non_pink
        if len(valid_picks) >= 2 and any(
            _bbox_iou(valid_picks[i].bbox_xyxy, valid_picks[j].bbox_xyxy) < 0.30
            for i in range(len(valid_picks))
            for j in range(i + 1, len(valid_picks))
        ):
            smallest = min(valid_picks, key=lambda d: _bbox_area(d.bbox_xyxy))
            pick_candidates = [smallest]

    duration_s = round(time.perf_counter() - t0, 3)

    pick_det = _pick_best_detection(
        pick_candidates,
        min_cx_px=120.0,
        max_area_frac=0.08,
        image_wh=(w, h),
    )
    if pick_det is not None:
        px1, py1, px2, py2 = pick_det.bbox_xyxy
        p_area = max(_bbox_area(pick_det.bbox_xyxy), 1.0)
        inner = [
            c
            for c in pick_candidates
            if c is not pick_det
            and c.bbox_xyxy[0] >= px1 - 4.0
            and c.bbox_xyxy[1] >= py1 - 4.0
            and c.bbox_xyxy[2] <= px2 + 4.0
            and c.bbox_xyxy[3] <= py2 + 4.0
            and (c.bbox_xyxy[2] - c.bbox_xyxy[0]) >= 16.0
            and (c.bbox_xyxy[3] - c.bbox_xyxy[1]) >= 16.0
            and 0.25 * p_area <= _bbox_area(c.bbox_xyxy) < 0.85 * p_area
        ]
        if inner:
            pick_det = min(inner, key=lambda c: _bbox_area(c.bbox_xyxy))

    if pick_det is None:
        raise RuntimeError(f"Florence-2 did not detect pick target for phrase {pick_phrase!r}")
    if place_det is None:
        raise RuntimeError(f"Florence-2 did not detect place target for phrase {place_phrase!r}")

    pick_uv = (int(round(pick_det.cx_px)), int(round(pick_det.cy_px)))
    place_uv = (int(round(place_det.cx_px)), int(round(place_det.cy_px)))
    pick_yx = (
        int(round(pick_det.cy_px / max(h, 1) * 1000.0)),
        int(round(pick_det.cx_px / max(w, 1) * 1000.0)),
    )
    place_yx = (
        int(round(place_det.cy_px / max(h, 1) * 1000.0)),
        int(round(place_det.cx_px / max(w, 1) * 1000.0)),
    )
    return VlmPickPlaceDetection(
        pick_yx=pick_yx,
        place_yx=place_yx,
        pick_uv=pick_uv,
        place_uv=place_uv,
        pick_label=pick_det.label or pick_phrase,
        place_label=place_det.label or place_phrase,
        elevated_est_mm=float(elevated_est_mm),
        reason=(
            f"Florence-2 ({ptr.device.type}) grounded {pick_phrase!r} at {pick_uv} "
            f"and {place_phrase!r} at {place_uv}"
        ),
        duration_s=duration_s,
        model=ptr.model_id,
        image_path=saved_path,
        pick_yaw_deg=0.0,
        place_bbox_xyxy=place_det.bbox_xyxy,
    )


def verify_task_done_local(
    image_rgb: np.ndarray,
    *,
    task: str = "Place the Rubik's cube in the bowl",
    pick_phrase: str = "cube",
    place_phrase: str = "bowl",
    pointer: LocalFlorencePointer | None = None,
    model_id: str = DEFAULT_FLORENCE_MODEL_ID,
    device: str | None = None,
    local_files_only: bool = False,
    image_path: str | Path | None = None,
    save_dir: str | Path = "outputs/agy_vlm",
    pre_rgb: np.ndarray | None = None,
    pre_place_uv: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Verify pick-and-place completion locally by checking cube-in-bowl containment and interior color change."""
    del task
    saved_path = (
        Path(image_path)
        if image_path is not None
        else _save_rgb_jpeg(image_rgb, Path(save_dir) / "latest_verify.jpg")
    )
    ptr = pointer or LocalFlorencePointer(
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
    )

    t0 = time.perf_counter()
    place_det = _locate_with_fallback(
        ptr,
        image_rgb,
        place_phrase,
        min_cx_px=120.0,
        max_area_frac=0.40,
    )
    place_shift_px: float | None = None
    container_moved = False
    if pre_place_uv is not None and place_det is not None:
        place_shift_px = math.hypot(
            place_det.cx_px - float(pre_place_uv[0]),
            place_det.cy_px - float(pre_place_uv[1]),
        )
        container_moved = place_shift_px > 35.0
    pick_dets = _locate_all_with_fallback(ptr, image_rgb, pick_phrase)
    if place_det is not None and pick_dets:
        non_container = [d for d in pick_dets if _bbox_iou(d.bbox_xyxy, place_det.bbox_xyxy) < 0.45]
        pick_pool = non_container if non_container else pick_dets
    else:
        pick_pool = pick_dets
    pick_det = _pick_best_detection(
        pick_pool,
        min_cx_px=120.0,
        max_area_frac=0.08,
        image_wh=(image_rgb.shape[1], image_rgb.shape[0]),
    )
    duration_s = round(time.perf_counter() - t0, 3)

    cube_in_bowl = False
    post_colorful: int | None = None
    changed_px_strong: int | None = None
    pick_clearly_outside = False
    if pick_det is not None and place_det is not None:
        pick_area = max(1.0, _bbox_area(pick_det.bbox_xyxy))
        place_area = max(1.0, _bbox_area(place_det.bbox_xyxy))
        max_iou = 0.75 if pick_area <= 0.85 * place_area else 0.50
        iou = _bbox_iou(pick_det.bbox_xyxy, place_det.bbox_xyxy)
        if iou < max_iou:
            x1, y1, x2, y2 = place_det.bbox_xyxy
            inside_bbox = (x1 <= pick_det.cx_px <= x2) and (y1 <= pick_det.cy_px <= y2)
            bowl_radius = 0.45 * min(max(1.0, x2 - x1), max(1.0, y2 - y1))
            dist_px = math.hypot(pick_det.cx_px - place_det.cx_px, pick_det.cy_px - place_det.cy_px)
            cube_in_bowl = bool(inside_bbox or dist_px <= bowl_radius)
            pick_clearly_outside = (not cube_in_bowl) and (iou < 0.15)

    if place_det is not None and not cube_in_bowl:
        import cv2

        arr = np.asarray(image_rgb, dtype=np.uint8)
        h, w = arr.shape[:2]
        x1, y1, x2, y2 = place_det.bbox_xyxy
        bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        rx = max(4.0, 0.36 * (x2 - x1))
        ry = max(4.0, 0.36 * (y2 - y1))
        yy, xx = np.ogrid[:h, :w]
        mask = ((xx - bcx) / rx) ** 2 + ((yy - bcy) / ry) ** 2 <= 1.0
        post_hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        post_colorful = int(np.count_nonzero((post_hsv[:, :, 1][mask] > 65) & (post_hsv[:, :, 2][mask] > 40)))
        if pre_rgb is not None and np.asarray(pre_rgb).shape[:2] == (h, w) and not container_moved:
            pre_arr = np.asarray(pre_rgb, dtype=np.uint8)
            pre_hsv = cv2.cvtColor(pre_arr, cv2.COLOR_RGB2HSV)
            pre_colorful = int(np.count_nonzero((pre_hsv[:, :, 1][mask] > 65) & (pre_hsv[:, :, 2][mask] > 40)))
            delta_rgb = arr.astype(np.float32) - pre_arr.astype(np.float32)
            med_shift = np.median(delta_rgb[mask], axis=0)
            abs_diff = np.mean(np.abs(delta_rgb[mask] - med_shift), axis=1)
            changed_px = int(np.count_nonzero(abs_diff > 20.0))
            changed_px_strong = int(np.count_nonzero(abs_diff > 25.0))
            if (not pick_clearly_outside and changed_px_strong >= 200) or (
                (not pick_clearly_outside or changed_px_strong >= 60)
                and post_colorful >= 20
                and (changed_px >= 250 or (post_colorful - pre_colorful) >= 15)
            ):
                cube_in_bowl = True
        elif not pick_clearly_outside and post_colorful >= 20:
            cube_in_bowl = True

    bowl_empty = not cube_in_bowl
    arm_clear = True
    success = bool(cube_in_bowl and not bowl_empty and arm_clear)
    reason = (
        f"Florence-2 verify: pick_det={pick_det.bbox_xyxy if pick_det else None}, "
        f"place_det={place_det.bbox_xyxy if place_det else None}, "
        f"cube_in_bowl={cube_in_bowl}"
        + (f", post_colorful={post_colorful}" if post_colorful is not None else "")
        + (f", changed_strong={changed_px_strong}" if changed_px_strong is not None else "")
        + (f", place_shift={place_shift_px:.0f}px" if container_moved and place_shift_px is not None else "")
    )
    return {
        "success": success,
        "cube_in_bowl": cube_in_bowl,
        "bowl_empty": bowl_empty,
        "arm_clear": arm_clear,
        "reason": reason,
        "duration_s": duration_s,
        "image_path": str(saved_path),
    }


@dataclass(frozen=True)
class BaseElevationEstimate:
    detected: bool
    stand_mm: float
    z_top_mm: float | None
    bbox_xyxy: tuple[float, float, float, float] | None
    duration_s: float
    reason: str


@dataclass(frozen=True)
class WristServoObservation:
    detected: bool
    cx_px: float | None
    cy_px: float | None
    bbox_xyxy: tuple[float, float, float, float] | None
    cube_depth_mm: float | None
    table_depth_mm: float | None
    stand_mm: float | None
    lat_err_mm: float
    duration_s: float
    reason: str


def _locate_all_with_fallback(
    pointer: LocalFlorencePointer,
    image_rgb: np.ndarray,
    phrase: str,
) -> list[PointDetection]:
    h, w = image_rgb.shape[:2]
    img_area = float(max(w, 1) * max(h, 1))
    parts = phrase.strip().split()
    phrases = [phrase] + ([parts[-1]] if len(parts) > 1 else [])
    first_dets: list[PointDetection] = []
    for p in phrases:
        for tp in (None, "<OPEN_VOCABULARY_DETECTION>"):
            dets = _call_locate_prompt(pointer, image_rgb, p, tp)
            if not first_dets and dets:
                first_dets = dets
            if any(_bbox_area(d.bbox_xyxy) <= 0.65 * img_area for d in dets):
                return dets
    return first_dets


def estimate_elevation_from_base_local(
    base_rgb: np.ndarray | None,
    *,
    pick_phrase: str = "cube",
    pointer: LocalFlorencePointer | None = None,
    model_id: str = DEFAULT_FLORENCE_MODEL_ID,
    device: str | None = None,
    local_files_only: bool = False,
    expected_u_px: float | None = None,
    v_table_px: float | None = None,
    dv_dz_px_per_mm: float | None = None,
    cube_height_mm: float = 30.0,
    base_depth_mm: np.ndarray | None = None,
    base_plane: Any = None,
    base_height_map_mm: np.ndarray | None = None,
    base_stereo_z_fn: Callable[[float], float] | None = None,
    wrist_rgb: np.ndarray | None = None,
    wrist_depth_mm: np.ndarray | None = None,
    wrist_plane: Any = None,
    wrist_height_map_mm: np.ndarray | None = None,
    wrist_expected_u_px: float | None = None,
) -> BaseElevationEstimate:
    """Estimate target elevation ``stand_mm`` above table from Base (RGB+D) and optional Wrist (RGB+D)."""
    if base_rgb is not None and wrist_rgb is None and expected_u_px is not None:
        bw = base_rgb.shape[1]
        if float(expected_u_px) < -110.0 or float(expected_u_px) > float(bw) + 110.0:
            return BaseElevationEstimate(
                detected=False,
                stand_mm=0.0,
                z_top_mm=None,
                bbox_xyxy=None,
                duration_s=0.0,
                reason=f"Cube outside base camera FOV (u={expected_u_px:.1f} px)",
            )

    est = estimate_object_height_multicam_local(
        pick_phrase,
        base_rgb=base_rgb,
        base_depth_mm=base_depth_mm,
        base_plane=base_plane,
        base_height_map_mm=base_height_map_mm,
        base_expected_u_px=expected_u_px,
        base_v_table_px=v_table_px,
        base_dv_dz_px_per_mm=dv_dz_px_per_mm,
        base_stereo_z_fn=base_stereo_z_fn,
        wrist_rgb=wrist_rgb,
        wrist_depth_mm=wrist_depth_mm,
        wrist_plane=wrist_plane,
        wrist_height_map_mm=wrist_height_map_mm,
        wrist_expected_u_px=wrist_expected_u_px,
        pointer=pointer,
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
        default_height_mm=float(cube_height_mm),
        min_height_mm=0.0,
        max_height_mm=float(cube_height_mm) + 90.0,
        prefer_top_small_box=True,
        pinhole_only_wrist_container=False,
    )
    if not est.detected:
        return BaseElevationEstimate(
            detected=False,
            stand_mm=0.0,
            z_top_mm=None,
            bbox_xyxy=None,
            duration_s=est.duration_s,
            reason=f"Florence-2 base found no valid {pick_phrase!r} matching FOV",
        )

    has_height_obs = (
        est.base_rgb_mm is not None
        or est.base_depth_mm is not None
        or est.wrist_depth_mm is not None
    )
    z_top_mm = est.height_mm if has_height_obs else None
    stand_mm = 0.0
    if z_top_mm is not None:
        stand_raw = max(0.0, float(z_top_mm) - float(cube_height_mm))
        stand_mm = 0.0 if stand_raw < 8.0 else float(np.clip(stand_raw, 0.0, 90.0))

    return BaseElevationEstimate(
        detected=True,
        stand_mm=round(float(stand_mm), 1),
        z_top_mm=None if z_top_mm is None else round(float(z_top_mm), 1),
        bbox_xyxy=est.base_bbox_xyxy if est.base_bbox_xyxy is not None else est.wrist_bbox_xyxy,
        duration_s=est.duration_s,
        reason=f"{est.reason} -> stand={stand_mm:.1f}mm",
    )


def is_wrist_gripper_finger(
    bbox_xyxy: tuple[float, float, float, float],
    *,
    gap_x_px: float,
    width: int,
    height: int,
    depth_mm: np.ndarray | None = None,
) -> bool:
    """Return True when a wrist detection matches the arm's own gripper finger."""
    x1, y1, x2, y2 = bbox_xyxy
    cx = 0.5 * (float(x1) + float(x2))
    cy = 0.5 * (float(y1) + float(y2))
    h = float(max(1, height))
    if cy >= 0.90 * h and (cx <= 65.0 or cx >= float(width) - 65.0):
        return True
    if y2 >= 0.94 * h and cy >= 0.76 * h and 65.0 <= abs(cx - float(gap_x_px)) <= 235.0:
        return True
    if depth_mm is not None:
        depth = np.asarray(depth_mm, dtype=np.float32)
        dh, dw = depth.shape[:2]
        bw = max(4.0, float(x2 - x1))
        bh = max(4.0, float(y2 - y1))
        ix1 = max(0, int(round(x1 + 0.2 * bw)))
        ix2 = min(dw, int(round(x2 - 0.2 * bw)))
        iy1 = max(0, int(round(y1 + 0.2 * bh)))
        iy2 = min(dh, int(round(y2 - 0.2 * bh)))
        if ix2 > ix1 and iy2 > iy1:
            crop = depth[iy1:iy2, ix1:ix2]
            vc = crop[(crop >= 50.0) & (crop <= 450.0)]
            if vc.size >= 16:
                obj_d = float(np.median(vc))
                if obj_d < 140.0 and cy >= 0.70 * h and abs(cx - float(gap_x_px)) >= 55.0:
                    return True
    return False


def inspect_wrist_hover_local(
    wrist_rgb: np.ndarray,
    wrist_depth_mm: np.ndarray | None = None,
    *,
    pick_phrase: str = "cube",
    pointer: LocalFlorencePointer | None = None,
    model_id: str = DEFAULT_FLORENCE_MODEL_ID,
    device: str | None = None,
    local_files_only: bool = False,
    gap_x_px: float | None = None,
    cube_size_mm: float = 30.0,
) -> WristServoObservation:
    """Inspect hover wrist RGB (+ optional depth) to get lateral servo error and stand height."""
    h, w = wrist_rgb.shape[:2]
    gap_x = 352.0 if gap_x_px is None else float(gap_x_px)
    ptr = pointer or LocalFlorencePointer(
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
    )
    img_area = float(max(w, 1) * max(h, 1))
    t0 = time.perf_counter()
    dets = _locate_all_with_fallback(ptr, wrist_rgb, pick_phrase)
    duration_s = round(time.perf_counter() - t0, 3)

    pool = [
        d
        for d in dets
        if (0.002 * img_area <= _bbox_area(d.bbox_xyxy) <= 0.30 * img_area)
        and d.cy_px <= 0.96 * h
        and not is_wrist_gripper_finger(
            d.bbox_xyxy,
            gap_x_px=gap_x,
            width=w,
            height=h,
            depth_mm=wrist_depth_mm,
        )
    ]
    if not pool:
        return WristServoObservation(
            detected=False,
            cx_px=None,
            cy_px=None,
            bbox_xyxy=None,
            cube_depth_mm=None,
            table_depth_mm=None,
            stand_mm=None,
            lat_err_mm=0.0,
            duration_s=duration_s,
            reason=f"Florence-2 wrist found no {pick_phrase!r} at hover",
        )

    best = min(pool, key=lambda d: math.hypot(d.cx_px - gap_x, d.cy_px - 0.72 * h))
    x1, y1, x2, y2 = best.bbox_xyxy
    mm_per_px = float(cube_size_mm) / max(20.0, float(x2 - x1))
    lat_err_mm = (float(best.cx_px) - gap_x) * mm_per_px

    cube_depth_mm: float | None = None
    table_depth_mm: float | None = None
    stand_mm: float | None = None
    if wrist_depth_mm is not None:
        depth = np.asarray(wrist_depth_mm, dtype=np.float32)
        dh, dw = depth.shape[:2]
        # Inner 60% crop for clean top-face depth.
        bw = max(4.0, float(x2 - x1))
        bh = max(4.0, float(y2 - y1))
        ix1 = max(0, int(round(x1 + 0.2 * bw)))
        ix2 = min(dw, int(round(x2 - 0.2 * bw)))
        iy1 = max(0, int(round(y1 + 0.2 * bh)))
        iy2 = min(dh, int(round(y2 - 0.2 * bh)))
        if ix2 > ix1 and iy2 > iy1:
            crop = depth[iy1:iy2, ix1:ix2]
            valid_cube = crop[(crop >= 50.0) & (crop <= 450.0)]
            if valid_cube.size >= 16:
                cube_depth_mm = float(np.median(valid_cube))

        rx1 = max(0, int(round(x1 - 110.0)))
        rx2 = min(dw, int(round(x2 + 110.0)))
        ry1 = max(0, int(round(y1 - 20.0)))
        ry2 = min(int(round(0.85 * dh)), int(round(y2 + 20.0)))
        if rx2 > rx1 and ry2 > ry1:
            ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
            mx1 = max(0, int(round(x1 - 35.0)) - rx1)
            mx2 = min(rx2 - rx1, int(round(x2 + 35.0)) - rx1)
            my1 = max(0, int(round(y1 - 35.0)) - ry1)
            my2 = min(ry2 - ry1, int(round(y2 + 35.0)) - ry1)
            if mx2 > mx1 and my2 > my1:
                ring_mask[my1:my2, mx1:mx2] = False
            ring_vals = depth[ry1:ry2, rx1:rx2][ring_mask]
            valid_ring = ring_vals[(ring_vals >= 70.0) & (ring_vals <= 500.0)]
            if valid_ring.size >= 25:
                table_depth_mm = float(np.percentile(valid_ring, 75))

        if cube_depth_mm is not None and table_depth_mm is not None and table_depth_mm > cube_depth_mm:
            stand_raw = max(0.0, (table_depth_mm - cube_depth_mm) - float(cube_size_mm))
            stand_mm = 0.0 if stand_raw < 8.0 else float(np.clip(stand_raw, 0.0, 65.0))

    return WristServoObservation(
        detected=True,
        cx_px=round(float(best.cx_px), 1),
        cy_px=round(float(best.cy_px), 1),
        bbox_xyxy=best.bbox_xyxy,
        cube_depth_mm=None if cube_depth_mm is None else round(cube_depth_mm, 1),
        table_depth_mm=None if table_depth_mm is None else round(table_depth_mm, 1),
        stand_mm=None if stand_mm is None else round(stand_mm, 1),
        lat_err_mm=round(float(lat_err_mm), 1),
        duration_s=duration_s,
        reason=(
            f"wrist {pick_phrase!r} at ({best.cx_px:.1f},{best.cy_px:.1f}) "
            f"lat_err={lat_err_mm:+.1f}mm cube_d={cube_depth_mm} table_d={table_depth_mm} stand={stand_mm}"
        ),
    )


def check_wrist_held_local(
    wrist_rgb: np.ndarray,
    *,
    pick_phrase: str = "cube",
    pointer: LocalFlorencePointer | None = None,
    model_id: str = DEFAULT_FLORENCE_MODEL_ID,
    device: str | None = None,
    local_files_only: bool = False,
    gap_x_px: float | None = None,
) -> dict[str, Any]:
    """Verify from the lifted wrist frame whether the object is still held between the fingers."""
    h, w = wrist_rgb.shape[:2]
    gap_x = 352.0 if gap_x_px is None else float(gap_x_px)
    ptr = pointer or LocalFlorencePointer(
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
    )
    img_area = float(max(w, 1) * max(h, 1))
    t0 = time.perf_counter()
    dets = _locate_all_with_fallback(ptr, wrist_rgb, pick_phrase)
    duration_s = round(time.perf_counter() - t0, 3)

    in_pocket = [
        d
        for d in dets
        if (0.004 * img_area <= _bbox_area(d.bbox_xyxy) <= 0.35 * img_area)
        and abs(d.cx_px - gap_x) <= 65.0
        and (d.bbox_xyxy[0] <= gap_x <= d.bbox_xyxy[2])
        and (0.40 * h <= d.cy_px <= 0.90 * h)
        and d.bbox_xyxy[1] <= 0.84 * h
    ]
    best = in_pocket[0] if in_pocket else None
    held = best is not None
    return {
        "held": held,
        "bbox_xyxy": None if best is None else best.bbox_xyxy,
        "duration_s": duration_s,
        "reason": (
            f"wrist held={held} bbox={None if best is None else tuple(round(v, 1) for v in best.bbox_xyxy)}"
        ),
    }


def _clean_phrase_fragment(text: str) -> str:
    s = re.sub(r"[.,!?;:\"'`]+$", "", (text or "").strip())
    s = re.sub(
        r"\b(?:and\s+(?:put|place|drop|set)\s+(?:it|them)|and\s+(?:put|place|drop|set))\b.*$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    while True:
        prev = s
        s = re.sub(
            r"^(?:please|can you|could you|pick\s+up|pick|place|put|grab|move|drop|set|take)\s+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        s = re.sub(r"^(?:the|a|an|this|that)\s+", "", s, flags=re.IGNORECASE).strip()
        if s == prev:
            break
    if re.search(r"\brubik'?s?\s*cube\b", s, flags=re.IGNORECASE):
        return "cube"
    return s


def parse_pick_place_phrases(task: str) -> tuple[str, str]:
    """Extract ``(pick_phrase, place_phrase)`` from a natural-language task instruction."""
    raw = (task or "").strip()
    if not raw:
        return "cube", "bowl"
    unbowl = re.match(
        r"^\s*(.+?)\s+(?:out\s+of|from)\s+(?:the\s+|a\s+|an\s+)?(?:bowl|cup|mug|wine\s*glass|glass)\s*(?:and\s+(?:put|place|drop|set)\s+(?:it|them)\s+(?:on(?:to)?|in(?:to)?|at)\s+(?:the\s+|a\s+|an\s+)?(.+))?$",
        raw,
        flags=re.IGNORECASE,
    )
    if unbowl is not None:
        left = _clean_phrase_fragment(unbowl.group(1))
        right = _clean_phrase_fragment(unbowl.group(2) or "table")
        return (left or "cube"), (right or "table")
    match = re.search(
        r"\b(?:inside|into|onto|on\s+top\s+of|in|on|over|to)\b",
        raw,
        flags=re.IGNORECASE,
    )
    if match is None:
        cleaned = _clean_phrase_fragment(raw)
        return (cleaned or "cube"), "bowl"
    left = _clean_phrase_fragment(raw[: match.start()])
    right = _clean_phrase_fragment(raw[match.end() :])
    return (left or "cube"), (right or "bowl")


@dataclass(frozen=True)
class TablePlaneFit:
    normal_xyz: tuple[float, float, float]
    cam_height_mm: float
    inliers: int
    total: int
    median_res_mm: float
    focal_px: float


@dataclass(frozen=True)
class ObjectHeightEstimate:
    label: str
    detected: bool
    height_mm: float
    overhead_uv: tuple[float, float] | None
    overhead_bbox_xyxy: tuple[float, float, float, float] | None
    base_rgb_mm: float | None
    base_depth_mm: float | None
    base_clipped_top: bool
    base_bbox_xyxy: tuple[float, float, float, float] | None
    wrist_depth_mm: float | None
    wrist_bbox_xyxy: tuple[float, float, float, float] | None
    sources_used: tuple[str, ...]
    duration_s: float
    reason: str


@dataclass(frozen=True)
class ContainerHeightEstimate:
    detected: bool
    rim_height_mm: float
    clipped_top: bool
    source: str
    bbox_xyxy: tuple[float, float, float, float] | None
    duration_s: float
    reason: str


def fit_table_plane_from_depth(
    depth_mm: np.ndarray,
    *,
    camera_role: str = "wrist",
    exclude_bboxes: list[tuple[float, float, float, float]] | None = None,
    focal_px: float | None = None,
) -> TablePlaneFit | None:
    """Fit a 3D table plane ``nx*X + ny*Y + nz*Z = h_cam`` (mm) from RealSense D405 depth."""
    depth = np.asarray(depth_mm, dtype=np.float64)
    if depth.ndim != 2 or min(depth.shape) < 32:
        return None
    h, w = depth.shape
    role = str(camera_role or "wrist").strip().lower()
    f = float(focal_px) if focal_px is not None else D405_FOCAL_PX_640 * (float(h) / 480.0)
    cx = 0.5 * float(w)
    cy = 0.5 * float(h)

    if role == "base":
        z_lo, z_hi = 60.0, 550.0
        base_tbl = np.zeros((h, w), dtype=bool)
        base_tbl[int(0.56 * h) : int(0.96 * h), int(0.08 * w) : int(0.92 * w)] = True
    else:
        z_lo, z_hi = 200.0, 720.0
        base_tbl = np.zeros((h, w), dtype=bool)
        base_tbl[int(0.65 * h) : int(0.94 * h), int(0.10 * w) : int(0.90 * w)] = True

    def _mask_with_pad(pad_px: int | None) -> np.ndarray:
        m = base_tbl.copy()
        if pad_px is None:
            fallback_m = np.zeros((h, w), dtype=bool)
            fallback_m[int(0.58 * h) : int(0.95 * h), int(0.25 * w) : int(0.75 * w)] = True
            m = fallback_m
        elif exclude_bboxes:
            for bx1, _by1, bx2, _by2 in exclude_bboxes:
                x0 = max(0, int(round(bx1)) - pad_px)
                x1 = min(w, int(round(bx2)) + pad_px)
                if x1 > x0:
                    m[:, x0:x1] = False
        if role != "base":
            m &= depth >= 185.0
        return m & np.isfinite(depth) & (depth >= z_lo) & (depth <= z_hi)

    valid_tbl = _mask_with_pad(35)
    if int(np.count_nonzero(valid_tbl)) < 100 and exclude_bboxes:
        valid_tbl = _mask_with_pad(12)
    if int(np.count_nonzero(valid_tbl)) < 100:
        valid_tbl = _mask_with_pad(None)

    z_all = depth[valid_tbl]
    if z_all.size < 80:
        return None
    vv, uu = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    x_all = (uu[valid_tbl] - cx) / max(f, 1.0) * z_all
    y_all = (vv[valid_tbl] - cy) / max(f, 1.0) * z_all
    idx = np.linspace(0, z_all.size - 1, min(int(z_all.size), 2500), dtype=int)
    pts = np.ascontiguousarray(np.column_stack([x_all[idx], y_all[idx], z_all[idx]]), dtype=np.float64)

    keep = np.ones(len(pts), dtype=bool)
    n = np.zeros(3, dtype=np.float64)
    h_cam = 0.0
    for _ in range(5):
        if int(keep.sum()) < 80:
            return None
        abc, *_ = np.linalg.lstsq(pts[keep], np.ones(int(keep.sum()), dtype=np.float64), rcond=None)
        norm = float(np.linalg.norm(abc))
        if norm <= 1e-9:
            return None
        n = abc / norm
        h_cam = 1.0 / norm
        if n[1] < 0.0:
            n = -n
            h_cam = -h_cam
        res = np.abs(h_cam - np.einsum("ij,j->i", pts, n))
        keep = res < 8.0

    inliers = int(keep.sum())
    if inliers < 80:
        return None
    if role == "base":
        if n[1] < 0.70 or abs(float(n[2])) > 0.45 or not (15.0 <= h_cam <= 150.0):
            return None
    else:
        if n[1] < 0.50 or not (0.05 <= float(n[2]) <= 0.75) or not (150.0 <= h_cam <= 520.0):
            return None

    med_res = float(np.median(np.abs(h_cam - np.einsum("ij,j->i", pts[keep], n))))
    return TablePlaneFit(
        normal_xyz=(round(float(n[0]), 5), round(float(n[1]), 5), round(float(n[2]), 5)),
        cam_height_mm=round(float(h_cam), 2),
        inliers=inliers,
        total=int(len(pts)),
        median_res_mm=round(med_res, 2),
        focal_px=round(float(f), 2),
    )


def depth_to_height_map_mm(
    depth_mm: np.ndarray,
    plane: TablePlaneFit,
) -> np.ndarray:
    """Convert raw D405 depth (mm) into height above the fitted 3D table plane (mm)."""
    depth = np.asarray(depth_mm, dtype=np.float64)
    h, w = depth.shape[:2]
    f = max(float(plane.focal_px), 1.0)
    cx = 0.5 * float(w)
    cy = 0.5 * float(h)
    nx, ny, nz = [float(v) for v in plane.normal_xyz]
    valid = np.isfinite(depth) & (depth > 0.0) & (depth <= 2000.0)
    z_safe = np.where(valid, depth, 0.0)
    vv, uu = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    x_cam = (uu - cx) / f * z_safe
    y_cam = (vv - cy) / f * z_safe
    heights = float(plane.cam_height_mm) - (nx * x_cam + ny * y_cam + nz * z_safe)
    out = np.full((h, w), np.nan, dtype=np.float32)
    out[valid] = heights[valid].astype(np.float32)
    return out


def measure_bbox_height_from_height_map(
    height_map_mm: np.ndarray,
    depth_mm: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    min_depth_mm: float = 65.0,
    max_depth_mm: float = 750.0,
    top_band_frac: float = 0.35,
    percentile: float = 95.0,
    max_height_mm: float = 380.0,
) -> tuple[float | None, float | None, int]:
    """Measure object top height (mm) inside a bbox from a 3D table height map."""
    hm = np.asarray(height_map_mm, dtype=np.float32)
    depth = np.asarray(depth_mm, dtype=np.float32)
    if hm.shape != depth.shape or hm.ndim != 2:
        return None, None, 0
    h, w = hm.shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    bx1, bx2 = max(0, x1), min(w, x2)
    by1, by2 = max(0, y1), min(h, y2)
    if bx2 <= bx1 or by2 <= by1:
        return None, None, 0

    sub_h = hm[by1:by2, bx1:bx2]
    sub_d = depth[by1:by2, bx1:bx2]
    valid_box = np.isfinite(sub_h) & (sub_d >= float(min_depth_mm)) & (sub_d <= float(max_depth_mm))
    d_valid = sub_d[valid_box]
    if d_valid.size < 20:
        return None, None, 0
    z_med = float(np.median(d_valid))

    top_y2 = min(by2, max(by1 + 12, int(round(y1 + float(top_band_frac) * max(1, y2 - y1)))))
    if top_y2 > by1:
        top_h = hm[by1:top_y2, bx1:bx2]
        top_d = depth[by1:top_y2, bx1:bx2]
        fg_top = top_h[
            np.isfinite(top_h)
            & (top_d >= float(min_depth_mm))
            & (top_d <= z_med + 130.0)
            & (top_h > 10.0)
            & (top_h < float(max_height_mm))
        ]
        if fg_top.size >= 20:
            return float(np.percentile(fg_top, float(percentile))), round(z_med, 1), int(fg_top.size)

    fg_all = sub_h[
        valid_box & (sub_d <= z_med + 130.0) & (sub_h > 10.0) & (sub_h < float(max_height_mm))
    ]
    if fg_all.size >= 25:
        return float(np.percentile(fg_all, float(percentile))), round(z_med, 1), int(fg_all.size)
    return None, round(z_med, 1), 0


def _wrist_rest_rim_height_from_depth(
    wrist_depth_mm: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> float | None:
    """Estimate true 3D rim height above the table plane from the parked wrist D405 depth map."""
    plane = fit_table_plane_from_depth(
        wrist_depth_mm,
        camera_role="wrist",
        exclude_bboxes=[bbox_xyxy],
    )
    if plane is None:
        return None
    hm = depth_to_height_map_mm(wrist_depth_mm, plane)
    rim_mm, _z_med, _n_px = measure_bbox_height_from_height_map(
        hm,
        wrist_depth_mm,
        bbox_xyxy,
        min_depth_mm=185.0,
        max_depth_mm=750.0,
        top_band_frac=0.35,
        percentile=96.0,
    )
    if rim_mm is None:
        return None
    return float(np.clip(rim_mm, 35.0, 225.0))


def _filter_base_candidates(
    dets: list[PointDetection],
    width: int,
    height: int,
    *,
    expected_u_px: float | None = None,
    max_area_frac: float = 0.65,
    min_h_px: float = 18.0,
    max_dx_px: float = 160.0,
    prefer_top_small_box: bool = False,
    prefer_bottom_box: bool = False,
) -> PointDetection | None:
    img_area = float(max(width, 1) * max(height, 1))
    pool = [
        d
        for d in dets
        if (0.002 * img_area <= _bbox_area(d.bbox_xyxy) <= max_area_frac * img_area)
        and (d.bbox_xyxy[3] - d.bbox_xyxy[1]) >= min_h_px
    ]
    if expected_u_px is not None:
        u_ref = float(np.clip(float(expected_u_px), 0.0, float(width)))
        pool = [
            d
            for d in pool
            if (
                min(
                    abs(d.cx_px - u_ref),
                    abs(d.bbox_xyxy[0] - u_ref),
                    abs(d.bbox_xyxy[2] - u_ref),
                )
                <= max_dx_px
                or (d.bbox_xyxy[0] - 40.0 <= u_ref <= d.bbox_xyxy[2] + 40.0)
            )
        ]
    if not pool:
        return None
    if prefer_bottom_box:
        return max(pool, key=lambda d: (d.bbox_xyxy[1] + d.bbox_xyxy[3]))
    if prefer_top_small_box:
        min_y1 = min(d.bbox_xyxy[1] for d in pool)
        top_pool = [d for d in pool if d.bbox_xyxy[1] <= min_y1 + 12.0]
        return min(top_pool, key=lambda d: (d.bbox_xyxy[3] - d.bbox_xyxy[1]))
    if expected_u_px is not None:
        u_ref = float(np.clip(float(expected_u_px), 0.0, float(width)))
        return min(pool, key=lambda d: abs(d.cx_px - u_ref))
    return max(pool, key=lambda d: _bbox_area(d.bbox_xyxy))


def _filter_wrist_candidate(
    dets: list[PointDetection],
    width: int,
    height: int,
    *,
    wrist_depth_mm: np.ndarray | None = None,
    wrist_expected_u_px: float | None = None,
) -> PointDetection | None:
    w_area = float(max(width, 1) * max(height, 1))
    wpool = [
        d
        for d in dets
        if 0.004 * w_area <= _bbox_area(d.bbox_xyxy) <= 0.55 * w_area
    ]
    if not wpool:
        return None
    non_finger = [
        d
        for d in wpool
        if not (
            d.bbox_xyxy[3] >= 0.99 * height
            and (d.bbox_xyxy[0] <= 15.0 or d.bbox_xyxy[2] >= width - 15.0)
            and _bbox_area(d.bbox_xyxy) <= 0.08 * w_area
        )
    ]
    if wrist_depth_mm is not None:
        depth = np.asarray(wrist_depth_mm, dtype=np.float32)
        dh, dw = depth.shape[:2]
        filtered: list[PointDetection] = []
        for d in non_finger:
            x1, y1, x2, y2 = d.bbox_xyxy
            bw = max(4.0, float(x2 - x1))
            bh = max(4.0, float(y2 - y1))
            ix1 = max(0, int(round(x1 + 0.2 * bw)))
            ix2 = min(dw, int(round(x2 - 0.2 * bw)))
            iy1 = max(0, int(round(y1 + 0.2 * bh)))
            iy2 = min(dh, int(round(y2 - 0.2 * bh)))
            if ix2 > ix1 and iy2 > iy1:
                crop = depth[iy1:iy2, ix1:ix2]
                valid = crop[crop > 0.0]
                if valid.size >= 16 and float(np.median(valid)) < 185.0:
                    continue
            filtered.append(d)
        non_finger = filtered
    if wrist_expected_u_px is not None and -120.0 <= float(wrist_expected_u_px) <= float(width) + 120.0:
        near_exp = [d for d in non_finger if abs(d.cx_px - float(wrist_expected_u_px)) <= 200.0]
        non_finger = near_exp
    if not non_finger:
        return None
    if wrist_expected_u_px is not None and -120.0 <= float(wrist_expected_u_px) <= float(width) + 120.0:
        return min(non_finger, key=lambda d: abs(d.cx_px - float(wrist_expected_u_px)))
    return max(non_finger, key=lambda d: _bbox_area(d.bbox_xyxy))


def estimate_object_height_multicam_local(
    phrase: str,
    *,
    overhead_uv: tuple[float, float] | None = None,
    overhead_bbox_xyxy: tuple[float, float, float, float] | None = None,
    base_rgb: np.ndarray | None = None,
    base_depth_mm: np.ndarray | None = None,
    base_plane: TablePlaneFit | None = None,
    base_height_map_mm: np.ndarray | None = None,
    base_expected_u_px: float | None = None,
    base_v_table_px: float | None = None,
    base_dv_dz_px_per_mm: float | None = None,
    base_stereo_z_fn: Callable[[float], float] | None = None,
    wrist_rgb: np.ndarray | None = None,
    wrist_depth_mm: np.ndarray | None = None,
    wrist_plane: TablePlaneFit | None = None,
    wrist_height_map_mm: np.ndarray | None = None,
    wrist_expected_u_px: float | None = None,
    pointer: LocalFlorencePointer | None = None,
    model_id: str = DEFAULT_FLORENCE_MODEL_ID,
    device: str | None = None,
    local_files_only: bool = False,
    overhead_diam_mm: float = 100.0,
    default_height_mm: float = 60.0,
    min_height_mm: float = 15.0,
    max_height_mm: float = 240.0,
    prefer_top_small_box: bool = False,
    prefer_bottom_box: bool = False,
    pinhole_only_wrist_container: bool = False,
) -> ObjectHeightEstimate:
    """Estimate any object's top height (mm) above the table using Overhead + Base (RGB+D) + Wrist (RGB+D)."""
    ptr = pointer or LocalFlorencePointer(
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
    )
    total_t = 0.0
    base_det: PointDetection | None = None
    base_rgb_mm: float | None = None
    base_depth_val: float | None = None
    base_n_px = 0
    base_clipped_top = False

    if base_rgb is not None:
        bh, bw = base_rgb.shape[:2]
        in_fov = base_expected_u_px is None or (-140.0 <= float(base_expected_u_px) <= float(bw) + 140.0)
        if in_fov:
            t0 = time.perf_counter()
            dets = _locate_all_with_fallback(ptr, base_rgb, phrase)
            total_t += time.perf_counter() - t0
            base_det = _filter_base_candidates(
                dets,
                bw,
                bh,
                expected_u_px=base_expected_u_px,
                max_area_frac=0.25 if prefer_top_small_box else 0.65,
                min_h_px=18.0,
                max_dx_px=140.0 if prefer_top_small_box else 180.0,
                prefer_top_small_box=prefer_top_small_box,
                prefer_bottom_box=prefer_bottom_box,
            )
            if base_det is not None:
                y1 = float(base_det.bbox_xyxy[1])
                base_clipped_top = y1 <= 8.0
                if base_stereo_z_fn is not None:
                    base_rgb_mm = round(float(base_stereo_z_fn(y1)), 1)
                elif base_v_table_px is not None and base_dv_dz_px_per_mm is not None and float(base_dv_dz_px_per_mm) > 0.1:
                    base_rgb_mm = round((float(base_v_table_px) - y1) / float(base_dv_dz_px_per_mm), 1)

                if base_depth_mm is not None:
                    b_hm = base_height_map_mm
                    if b_hm is None:
                        bp = base_plane or fit_table_plane_from_depth(
                            base_depth_mm,
                            camera_role="base",
                            exclude_bboxes=[base_det.bbox_xyxy],
                        )
                        if bp is not None:
                            b_hm = depth_to_height_map_mm(base_depth_mm, bp)
                    if b_hm is not None:
                        bd_est, _bd_zmed, base_n_px = measure_bbox_height_from_height_map(
                            b_hm,
                            base_depth_mm,
                            base_det.bbox_xyxy,
                            min_depth_mm=65.0,
                            max_depth_mm=600.0,
                            top_band_frac=0.35,
                            percentile=95.0,
                            max_height_mm=max(270.0, float(max_height_mm) + 30.0),
                        )
                        if bd_est is not None:
                            base_depth_val = round(float(bd_est), 1)

    wrist_det: PointDetection | None = None
    wrist_depth_val: float | None = None
    wrist_used_pinhole = False
    if wrist_rgb is not None:
        wh, ww = wrist_rgb.shape[:2]
        wrist_in_fov = (
            wrist_expected_u_px is None
            or (-160.0 <= float(wrist_expected_u_px) <= float(ww) + 160.0)
            or base_det is None
            or base_clipped_top
        )
        if wrist_in_fov:
            t1 = time.perf_counter()
            wdets = _locate_all_with_fallback(ptr, wrist_rgb, phrase)
            total_t += time.perf_counter() - t1
            wrist_det = _filter_wrist_candidate(
                wdets,
                ww,
                wh,
                wrist_depth_mm=wrist_depth_mm,
                wrist_expected_u_px=wrist_expected_u_px,
            )
            if wrist_det is not None:
                if wrist_depth_mm is not None:
                    w_hm = wrist_height_map_mm
                    if w_hm is None:
                        wp = wrist_plane or fit_table_plane_from_depth(
                            wrist_depth_mm,
                            camera_role="wrist",
                            exclude_bboxes=[wrist_det.bbox_xyxy],
                        )
                        if wp is not None:
                            w_hm = depth_to_height_map_mm(wrist_depth_mm, wp)
                    if w_hm is not None:
                        wd_est, _wd_zmed, _wn = measure_bbox_height_from_height_map(
                            w_hm,
                            wrist_depth_mm,
                            wrist_det.bbox_xyxy,
                            min_depth_mm=185.0,
                            max_depth_mm=750.0,
                            top_band_frac=0.35,
                            percentile=96.0,
                            max_height_mm=max(270.0, float(max_height_mm) + 30.0),
                        )
                        if wd_est is not None:
                            wrist_depth_val = round(float(wd_est), 1)

                if wrist_depth_val is None and (pinhole_only_wrist_container or wrist_depth_mm is None or base_det is None or base_clipped_top):
                    x1, y1, x2, y2 = wrist_det.bbox_xyxy
                    d_mm = 420.0
                    if wrist_depth_mm is not None:
                        depth = np.asarray(wrist_depth_mm, dtype=np.float32)
                        dh, dw = depth.shape[:2]
                        bw_box = max(4.0, float(x2 - x1))
                        bh_box = max(4.0, float(y2 - y1))
                        ix1 = max(0, int(round(x1 + 0.25 * bw_box)))
                        ix2 = min(dw, int(round(x2 - 0.25 * bw_box)))
                        iy1 = max(0, int(round(y1 + 0.25 * bh_box)))
                        iy2 = min(dh, int(round(y2 - 0.25 * bh_box)))
                        if ix2 > ix1 and iy2 > iy1:
                            crop = depth[iy1:iy2, ix1:ix2]
                            valid = crop[(crop >= 120.0) & (crop <= 900.0)]
                            if valid.size >= 16:
                                d_mm = float(np.median(valid))
                    fy_px = D405_FOCAL_PX_640 * (float(wh) / 480.0)
                    h_apparent_mm = max(1.0, float(y2 - y1)) * (d_mm / max(fy_px, 1.0))
                    wrist_depth_val = round(
                        float(max(10.0, (h_apparent_mm - 0.38 * float(overhead_diam_mm)) / 0.93)),
                        1,
                    )
                    wrist_used_pinhole = True

    base_fused: float | None = None
    if base_det is not None and not base_clipped_top:
        if base_rgb_mm is not None and base_depth_val is not None:
            if abs(base_rgb_mm - base_depth_val) <= 22.0:
                base_fused = 0.55 * base_depth_val + 0.45 * base_rgb_mm
            else:
                base_fused = base_depth_val if base_n_px >= 120 else base_rgb_mm
        elif base_depth_val is not None:
            base_fused = base_depth_val
        elif base_rgb_mm is not None:
            base_fused = base_rgb_mm

    base_lower_bound: float | None = None
    if base_det is not None and base_clipped_top:
        if base_rgb_mm is not None:
            base_lower_bound = base_rgb_mm
        elif base_depth_val is not None:
            base_lower_bound = base_depth_val

    sources: list[str] = []
    if overhead_uv is not None or overhead_bbox_xyxy is not None:
        sources.append("overhead")

    detected = (base_det is not None) or (wrist_det is not None)
    if base_fused is not None and wrist_depth_val is not None:
        if abs(base_fused - wrist_depth_val) <= 25.0:
            raw_h = 0.5 * (base_fused + wrist_depth_val)
        else:
            raw_h = base_fused if base_fused < 95.0 else wrist_depth_val
    elif base_fused is not None:
        raw_h = base_fused
    elif wrist_depth_val is not None:
        raw_h = max(wrist_depth_val, base_lower_bound) if base_lower_bound is not None else wrist_depth_val
    elif base_lower_bound is not None:
        raw_h = base_lower_bound
    else:
        raw_h = float(default_height_mm)

    if base_det is not None:
        if base_clipped_top:
            sources.append("base_clipped")
        if base_rgb_mm is not None:
            sources.append("base_rgb")
        if base_depth_val is not None:
            sources.append("base_depth")
    if wrist_depth_val is not None:
        sources.append("wrist_pinhole" if wrist_used_pinhole else "wrist_depth")

    height_mm = round(float(np.clip(raw_h, float(min_height_mm), float(max_height_mm))), 1) if detected else round(float(default_height_mm), 1)
    parts: list[str] = []
    if base_rgb_mm is not None:
        parts.append(f"base_rgb={'>=' if base_clipped_top else ''}{base_rgb_mm:.1f}mm")
    if base_depth_val is not None:
        parts.append(f"base_d={'>=' if base_clipped_top else ''}{base_depth_val:.1f}mm")
    if wrist_depth_val is not None:
        tag = "wrist_pinhole" if wrist_used_pinhole else "wrist_d"
        parts.append(f"{tag}={wrist_depth_val:.1f}mm")
    detail = ", ".join(parts) if parts else f"default={default_height_mm:.1f}mm"
    reason = f"3cam {phrase!r}: {detail} -> fused={height_mm:.1f}mm ({'+'.join(sources) if sources else 'default'})"

    return ObjectHeightEstimate(
        label=phrase,
        detected=detected,
        height_mm=height_mm,
        overhead_uv=overhead_uv,
        overhead_bbox_xyxy=overhead_bbox_xyxy,
        base_rgb_mm=base_rgb_mm,
        base_depth_mm=base_depth_val,
        base_clipped_top=base_clipped_top,
        base_bbox_xyxy=None if base_det is None else base_det.bbox_xyxy,
        wrist_depth_mm=wrist_depth_val,
        wrist_bbox_xyxy=None if wrist_det is None else wrist_det.bbox_xyxy,
        sources_used=tuple(sources),
        duration_s=round(total_t, 3),
        reason=reason,
    )


def estimate_container_height_local(
    base_rgb: np.ndarray | None,
    *,
    wrist_rgb: np.ndarray | None = None,
    wrist_depth_mm: np.ndarray | None = None,
    base_depth_mm: np.ndarray | None = None,
    base_plane: TablePlaneFit | None = None,
    base_height_map_mm: np.ndarray | None = None,
    wrist_plane: TablePlaneFit | None = None,
    wrist_height_map_mm: np.ndarray | None = None,
    base_stereo_z_fn: Callable[[float], float] | None = None,
    wrist_expected_u_px: float | None = None,
    place_phrase: str = "bowl",
    pointer: LocalFlorencePointer | None = None,
    model_id: str = DEFAULT_FLORENCE_MODEL_ID,
    device: str | None = None,
    local_files_only: bool = False,
    expected_u_px: float | None = None,
    v_table_px: float | None = None,
    dv_dz_px_per_mm: float | None = None,
    overhead_diam_mm: float = 100.0,
    default_rim_mm: float = 60.0,
) -> ContainerHeightEstimate:
    """Estimate destination container rim height using Overhead + Base (RGB+D) + Wrist (RGB+D)."""
    est = estimate_object_height_multicam_local(
        place_phrase,
        base_rgb=base_rgb,
        base_depth_mm=base_depth_mm,
        base_plane=base_plane,
        base_height_map_mm=base_height_map_mm,
        base_expected_u_px=expected_u_px,
        base_v_table_px=v_table_px,
        base_dv_dz_px_per_mm=dv_dz_px_per_mm,
        base_stereo_z_fn=base_stereo_z_fn,
        wrist_rgb=wrist_rgb,
        wrist_depth_mm=wrist_depth_mm,
        wrist_plane=wrist_plane,
        wrist_height_map_mm=wrist_height_map_mm,
        wrist_expected_u_px=wrist_expected_u_px,
        pointer=pointer,
        model_id=model_id,
        device=device,
        local_files_only=local_files_only,
        overhead_diam_mm=overhead_diam_mm,
        default_height_mm=default_rim_mm,
        min_height_mm=30.0,
        max_height_mm=225.0,
        prefer_top_small_box=False,
        pinhole_only_wrist_container=True,
    )
    has_base = est.base_bbox_xyxy is not None and (est.base_rgb_mm is not None or est.base_depth_mm is not None)
    has_wrist = est.wrist_depth_mm is not None
    if not est.detected:
        src = "default"
    elif has_base and has_wrist:
        src = "base+wrist_rest"
    elif has_wrist:
        src = "wrist_rest"
    elif has_base:
        src = "base"
    else:
        src = "default"
    return ContainerHeightEstimate(
        detected=est.detected,
        rim_height_mm=est.height_mm,
        clipped_top=est.base_clipped_top,
        source=src,
        bbox_xyxy=est.base_bbox_xyxy if est.base_bbox_xyxy is not None else est.wrist_bbox_xyxy,
        duration_s=est.duration_s,
        reason=est.reason,
    )
