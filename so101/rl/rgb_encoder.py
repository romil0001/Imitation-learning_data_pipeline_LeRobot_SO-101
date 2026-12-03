"""Tiny RGB encoder for residual SAC (wrist / overhead crops → embedding)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


def select_rgb(
    image_rgb: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None,
    camera_names: Sequence[str] | None = None,
    *,
    prefer: str = "wrist",
) -> np.ndarray | None:
    """Pick one HxWx3 uint8 frame (prefer wrist when multi-cam)."""
    if image_rgb is None:
        return None
    if isinstance(image_rgb, (list, tuple)):
        if not image_rgb:
            return None
        if camera_names:
            names = [str(n) for n in camera_names]
            if prefer in names:
                return np.asarray(image_rgb[names.index(prefer)])
        return np.asarray(image_rgb[0])
    return np.asarray(image_rgb)


def preprocess_rgb(
    image_rgb: np.ndarray,
    *,
    size: int = 64,
) -> np.ndarray:
    """HxWx3 uint8 → float32 CHW in [0, 1], resized to ``size``."""
    import cv2

    img = np.asarray(image_rgb)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    chw = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
    return chw


class TinyRgbEncoder(nn.Module):
    """Three-stride CNN: 64×64 RGB → ``embed_dim`` vector."""

    def __init__(self, embed_dim: int = 32, in_ch: int = 3) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(32, self.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B×3×H×W float
        h = self.conv(x).flatten(1)
        return self.fc(h)
