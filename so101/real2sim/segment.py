"""Real-to-Sim Step 1: VLM object marking & masked D405 3D point cloud extraction."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from so101.gemini_hl_policy import _encode_jpeg_rgb

_SEGMENT_SYSTEM_PROMPT = (
    "You are a robotic perception module. Locate the target object to grasp in the image.\n"
    "Respond ONLY with a single JSON object with keys:\n"
    '  "box_2d": [ymin, xmin, ymax, xmax] normalized to 0..1000,\n'
    '  "label": string (short object name),\n'
    '  "material": string (one of: "rigid_plastic", "metal", "soft", "cardboard", "glass", "unknown"),\n'
    '  "confidence": float in [0.0, 1.0]\n'
)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for D405 (default 640x480)."""

    fx: float = 385.0
    fy: float = 385.0
    cx: float = 320.0
    cy: float = 240.0
    width: int = 640
    height: int = 480


@dataclass(frozen=True)
class MaterialPrior:
    """Conservative physical priors inferred from VLM material class."""

    friction: float
    density_kg_m3: float
    max_contact_force_n: float


MATERIAL_PRIORS: dict[str, MaterialPrior] = {
    "rigid_plastic": MaterialPrior(friction=1.2, density_kg_m3=950.0, max_contact_force_n=50.0),
    "metal": MaterialPrior(friction=0.9, density_kg_m3=2700.0, max_contact_force_n=80.0),
    "soft": MaterialPrior(friction=1.6, density_kg_m3=300.0, max_contact_force_n=15.0),
    "cardboard": MaterialPrior(friction=1.3, density_kg_m3=400.0, max_contact_force_n=25.0),
    "glass": MaterialPrior(friction=0.7, density_kg_m3=2500.0, max_contact_force_n=35.0),
    "unknown": MaterialPrior(friction=1.0, density_kg_m3=800.0, max_contact_force_n=45.0),
}


@dataclass(frozen=True)
class VLMBoxResult:
    """Structured VLM bounding-box and material prediction."""

    box_norm: tuple[float, float, float, float]  # (ymin, xmin, ymax, xmax) in [0, 1]
    label: str = ""
    material: str = "unknown"
    confidence: float = 1.0


@dataclass(frozen=True)
class ObjectBBox3D:
    """Oriented 3D bounding box estimated from masked depth."""

    center_xyz: np.ndarray  # (3,) meters in camera frame
    extent_whd: np.ndarray  # (3,) meters (width, height, depth)
    yaw_rad: float
    n_points: int
    material: str = "unknown"
    label: str = ""

    @property
    def prior(self) -> MaterialPrior:
        return MATERIAL_PRIORS.get(self.material, MATERIAL_PRIORS["unknown"])

    def estimated_mass_kg(self, min_mass: float = 0.015, max_mass: float = 0.5) -> float:
        vol = float(np.prod(np.maximum(self.extent_whd, 0.01)))
        mass = vol * self.prior.density_kg_m3
        return float(np.clip(mass, min_mass, max_mass))


def _normalize_box(raw: list[float] | tuple[float, ...]) -> tuple[float, float, float, float]:
    if len(raw) != 4:
        raise ValueError(f"Expected 4 box coordinates, got {len(raw)}")
    vals = [float(v) for v in raw]
    # Support both [0, 1] and Gemini's [0, 1000] convention.
    if max(vals) > 1.5:
        vals = [v / 1000.0 for v in vals]
    ymin, xmin, ymax, xmax = (float(np.clip(v, 0.0, 1.0)) for v in vals)
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    return (ymin, xmin, ymax, xmax)


def parse_vlm_box_json(text: str) -> VLMBoxResult:
    """Parse Gemini JSON bounding-box output, tolerating markdown fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    data = json.loads(cleaned)
    raw_box = data.get("box_2d") or data.get("bbox") or data.get("box")
    if raw_box is None:
        raise ValueError(f"Missing box_2d in VLM response: {data}")
    box_norm = _normalize_box(raw_box)
    label = str(data.get("label", "") or "").strip()
    material = str(data.get("material", "unknown") or "unknown").strip().lower()
    if material not in MATERIAL_PRIORS:
        material = "unknown"
    confidence = float(np.clip(float(data.get("confidence", 1.0)), 0.0, 1.0))
    return VLMBoxResult(box_norm=box_norm, label=label, material=material, confidence=confidence)


def make_gemini_segment_fn(
    *,
    model: str = "gemini-3.5-flash-lite",
    api_key_env: str = "GEMINI_API_KEY",
    client: Any | None = None,
) -> Callable[[np.ndarray, str], VLMBoxResult]:
    """Build a callable ``(rgb_image, target_name) -> VLMBoxResult`` backed by Gemini."""
    if client is None:
        from google import genai  # type: ignore[import-untyped]

        api_key = os.environ.get(api_key_env, "").strip()
        client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def _query(image_rgb: np.ndarray, target_name: str) -> VLMBoxResult:
        from google.genai import types  # type: ignore[import-untyped]

        jpeg = _encode_jpeg_rgb(image_rgb)
        prompt = f"{_SEGMENT_SYSTEM_PROMPT}\nTarget object: {target_name}"
        resp = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                prompt,
            ],
        )
        return parse_vlm_box_json(resp.text or "")

    return _query


def extract_masked_point_cloud(
    depth_u16: np.ndarray,
    box_norm: tuple[float, float, float, float],
    intrinsics: CameraIntrinsics | None = None,
    *,
    min_mm: float = 50.0,
    max_mm: float = 600.0,
    depth_scale_m_per_unit: float = 0.001,
    mad_k: float = 2.5,
) -> np.ndarray:
    """Project valid depth pixels inside ``box_norm`` to a filtered (N, 3) point cloud (m)."""
    depth = np.asarray(depth_u16, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"Expected 2D depth image, got shape {depth.shape}")
    h, w = depth.shape
    intr = intrinsics or CameraIntrinsics(width=w, height=h)

    ymin, xmin, ymax, xmax = box_norm
    y0 = max(0, int(np.floor(ymin * h)))
    y1 = min(h, int(np.ceil(ymax * h)))
    x0 = max(0, int(np.floor(xmin * w)))
    x1 = min(w, int(np.ceil(xmax * w)))
    if y1 <= y0 or x1 <= x0:
        return np.zeros((0, 3), dtype=np.float32)

    roi = depth[y0:y1, x0:x1]
    valid = (roi >= float(min_mm)) & (roi <= float(max_mm)) & np.isfinite(roi)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)

    ys_local, xs_local = np.nonzero(valid)
    z_m = roi[ys_local, xs_local] * float(depth_scale_m_per_unit)

    # Robust MAD depth filter to reject background table / flying pixels.
    if len(z_m) >= 8:
        med_z = float(np.median(z_m))
        mad = float(np.median(np.abs(z_m - med_z)))
        tol = max(0.015, mad_k * 1.4826 * mad)
        keep = np.abs(z_m - med_z) <= tol
        if np.any(keep):
            ys_local = ys_local[keep]
            xs_local = xs_local[keep]
            z_m = z_m[keep]

    xs = (xs_local.astype(np.float32) + float(x0) - intr.cx) * z_m / intr.fx
    ys = (ys_local.astype(np.float32) + float(y0) - intr.cy) * z_m / intr.fy
    return np.stack([xs, ys, z_m], axis=-1).astype(np.float32)


def estimate_bbox_3d(
    points_xyz: np.ndarray,
    *,
    material: str = "unknown",
    label: str = "",
    min_extent_m: float = 0.015,
) -> ObjectBBox3D:
    """Estimate an oriented 3D bounding box from a (N, 3) camera-frame point cloud."""
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        raise ValueError(f"Need at least 3 points for 3D bbox, got {len(pts)}")

    center = np.median(pts, axis=0)
    centered = pts - center

    # 2D PCA in XY for dominant orientation.
    xy = centered[:, :2]
    cov = np.cov(xy.T) if len(xy) > 2 else np.eye(2, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(principal[1], principal[0]))

    c, s = float(np.cos(-yaw)), float(np.sin(-yaw))
    rot_xy = np.array([[c, -s], [s, c]], dtype=np.float64)
    aligned_xy = xy @ rot_xy.T
    aligned = np.column_stack([aligned_xy, centered[:, 2]])

    lo = np.percentile(aligned, 5, axis=0)
    hi = np.percentile(aligned, 95, axis=0)
    extent = np.maximum(hi - lo, float(min_extent_m))

    return ObjectBBox3D(
        center_xyz=center.astype(np.float32),
        extent_whd=extent.astype(np.float32),
        yaw_rad=yaw,
        n_points=int(len(pts)),
        material=material,
        label=label,
    )


def segment_and_reconstruct(
    rgb: np.ndarray,
    depth_u16: np.ndarray,
    target_name: str,
    vlm_fn: Callable[[np.ndarray, str], VLMBoxResult],
    intrinsics: CameraIntrinsics | None = None,
    *,
    min_mm: float = 50.0,
    max_mm: float = 600.0,
) -> tuple[VLMBoxResult, ObjectBBox3D]:
    """Run VLM marking + masked depth projection + 3D bbox estimation."""
    box_res = vlm_fn(rgb, target_name)
    pts = extract_masked_point_cloud(
        depth_u16,
        box_res.box_norm,
        intrinsics=intrinsics,
        min_mm=min_mm,
        max_mm=max_mm,
    )
    bbox_3d = estimate_bbox_3d(pts, material=box_res.material, label=box_res.label or target_name)
    return box_res, bbox_3d
