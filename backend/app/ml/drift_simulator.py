from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance

SUPPORTED_DRIFT_TYPES = [
    "brightness",
    "contrast",
    "gaussian_blur",
    "gaussian_noise",
    "rotation",
    "compression",
    "color_shift",
    "combined",
]


def _apply_brightness(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    # Darken or brighten strongly based on intensity (0..1)
    direction = -1.0 if rng.random() < 0.5 else 1.0
    factor = 1.0 + direction * (0.65 * intensity + 0.15)
    factor = float(np.clip(factor, 0.18, 2.2))
    return ImageEnhance.Brightness(img).enhance(factor)


def _apply_contrast(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    # Lower contrast heavily (fog/washout effect) or exaggerate
    if rng.random() < 0.7:
        factor = float(np.clip(1.0 - 0.78 * intensity, 0.15, 1.0))
    else:
        factor = float(np.clip(1.0 + 1.8 * intensity, 1.0, 3.0))
    return ImageEnhance.Contrast(img).enhance(factor)


def _apply_gaussian_blur(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    arr = np.array(img, dtype=np.uint8)
    k = int(round(1 + intensity * 6))
    if k % 2 == 0:
        k += 1
    k = max(3, min(k, 11))
    sigma = max(0.6, intensity * 2.4)
    blurred = cv2.GaussianBlur(arr, (k, k), sigmaX=sigma, sigmaY=sigma)
    return Image.fromarray(blurred)


def _apply_gaussian_noise(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    sigma = 8.0 + intensity * 52.0
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def _apply_rotation(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    max_angle = 10.0 + intensity * 40.0
    angle = float(rng.uniform(-max_angle, max_angle))
    if abs(angle) < 5.0 * intensity:
        angle = max_angle * (0.6 if rng.random() < 0.5 else -0.6)
    return img.rotate(angle, resample=Image.BILINEAR, fillcolor=(128, 128, 128))


def _apply_compression(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    quality = int(np.clip(round(60 - intensity * 54), 5, 90))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _apply_color_shift(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    # Shift white balance / hue channels dramatically to simulate sensor/lighting shift
    gains = np.array(
        [
            1.0 + rng.uniform(-0.55, 0.55) * intensity,
            1.0 + rng.uniform(-0.45, 0.45) * intensity,
            1.0 + rng.uniform(-0.55, 0.55) * intensity,
        ],
        dtype=np.float32,
    )
    # Ensure visible shift
    if np.max(np.abs(gains - 1.0)) < 0.25 * intensity:
        gains[0] += 0.35 * intensity
        gains[2] -= 0.30 * intensity
    shifted = np.clip(arr * gains[None, None, :], 0, 255).astype(np.uint8)
    out = Image.fromarray(shifted)
    sat = float(np.clip(1.0 + rng.choice([-1.0, 1.0]) * 0.6 * intensity, 0.2, 2.0))
    return ImageEnhance.Color(out).enhance(sat)


def _apply_combined(img: Image.Image, intensity: float, rng: np.random.Generator) -> Image.Image:
    sub = float(np.clip(intensity * 0.85, 0.15, 1.0))
    out = _apply_brightness(img, sub, rng)
    out = _apply_color_shift(out, sub * 0.85, rng)
    out = _apply_gaussian_noise(out, sub * 0.7, rng)
    if intensity >= 0.35:
        out = _apply_gaussian_blur(out, sub * 0.55, rng)
    out = _apply_compression(out, sub * 0.7, rng)
    return out


_TRANSFORMS: Dict[str, Callable[[Image.Image, float, np.random.Generator], Image.Image]] = {
    "brightness": _apply_brightness,
    "contrast": _apply_contrast,
    "gaussian_blur": _apply_gaussian_blur,
    "gaussian_noise": _apply_gaussian_noise,
    "rotation": _apply_rotation,
    "compression": _apply_compression,
    "color_shift": _apply_color_shift,
    "combined": _apply_combined,
}


def apply_drift_to_image(
    img: Image.Image,
    drift_type: str = "brightness",
    intensity: float = 0.6,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Image.Image:
    dtype = drift_type.lower().strip()
    if dtype not in _TRANSFORMS:
        raise ValueError(f"Unsupported drift_type '{drift_type}'. Choose from {SUPPORTED_DRIFT_TYPES}.")
    intensity = float(np.clip(intensity, 0.0, 1.0))
    if intensity == 0.0:
        return img.convert("RGB").copy()
    if rng is None:
        rng = np.random.default_rng(seed if seed is not None else 42)
    return _TRANSFORMS[dtype](img.convert("RGB"), intensity, rng)


def apply_drift_to_array(
    images: np.ndarray,
    drift_type: str = "brightness",
    intensity: float = 0.6,
    affected_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply reproducible drift transformation to a batch of HWC uint8 RGB images.

    Returns (drifted_images, affected_mask).
    """
    n = len(images)
    rng = np.random.default_rng(seed)
    affected_ratio = float(np.clip(affected_ratio, 0.0, 1.0))
    num_affected = int(round(n * affected_ratio))
    mask = np.zeros(n, dtype=bool)
    if num_affected > 0:
        chosen = rng.choice(n, size=num_affected, replace=False)
        mask[chosen] = True

    out = images.copy()
    for i in range(n):
        if mask[i]:
            pil = Image.fromarray(images[i])
            drifted = apply_drift_to_image(pil, drift_type=drift_type, intensity=intensity, rng=rng)
            out[i] = np.array(drifted.resize((images.shape[2], images.shape[1]), Image.BILINEAR), dtype=np.uint8)
    return out, mask


def compute_array_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_image_pil_hash(img: Image.Image) -> str:
    arr = np.array(img.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.uint8)
    return compute_array_hash(arr)
