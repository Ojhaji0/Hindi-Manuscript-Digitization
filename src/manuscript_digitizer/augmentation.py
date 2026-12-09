"""
Data augmentation for Hindi manuscript images.

Generates multiple synthetic variants of each original scan to:
  - Stress-test the preprocessing and OCR pipeline
  - Create augmented training/evaluation data
  - Measure pipeline robustness across scan quality conditions

Augmentation techniques:
  1. Rotation        — simulate imperfect scanning alignment
  2. Brightness      — simulate varying lighting / faded ink
  3. Contrast        — aged paper vs fresh scan variation
  4. Gaussian noise  — scanner sensor noise
  5. Blur            — simulate out-of-focus scans
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import cv2
import numpy as np

from .batch import list_images
from .exceptions import ImageLoadError

logger = logging.getLogger(__name__)

AUG_CONFIGS = [
    {
        "name": "rot_2",
        "rotation": 2,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "rot_neg2",
        "rotation": -2,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "rot_5",
        "rotation": 5,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "rot_neg5",
        "rotation": -5,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "rot_10",
        "rotation": 10,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "bright_p20",
        "rotation": 0,
        "brightness": 50,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "bright_n20",
        "rotation": 0,
        "brightness": -50,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "bright_p40",
        "rotation": 0,
        "brightness": 80,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "bright_n40",
        "rotation": 0,
        "brightness": -80,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "contrast_low",
        "rotation": 0,
        "brightness": 0,
        "contrast": 0.7,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "contrast_high",
        "rotation": 0,
        "brightness": 0,
        "contrast": 1.5,
        "noise_sigma": 0,
        "blur_k": 0,
    },
    {
        "name": "noise_5",
        "rotation": 0,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 5,
        "blur_k": 0,
    },
    {
        "name": "noise_15",
        "rotation": 0,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 15,
        "blur_k": 0,
    },
    {
        "name": "noise_25",
        "rotation": 0,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 25,
        "blur_k": 0,
    },
    {
        "name": "blur_3",
        "rotation": 0,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 3,
    },
    {
        "name": "blur_5",
        "rotation": 0,
        "brightness": 0,
        "contrast": 1.0,
        "noise_sigma": 0,
        "blur_k": 5,
    },
    {
        "name": "combined_mild",
        "rotation": 2,
        "brightness": 20,
        "contrast": 0.9,
        "noise_sigma": 5,
        "blur_k": 3,
    },
    {
        "name": "combined_hard",
        "rotation": -4,
        "brightness": -30,
        "contrast": 0.75,
        "noise_sigma": 15,
        "blur_k": 5,
    },
]


# ---------------------------------------------------------------------------
# Augmentation transforms
# ---------------------------------------------------------------------------


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    if angle == 0:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _adjust_brightness_contrast(img: np.ndarray, brightness: int, contrast: float) -> np.ndarray:
    if brightness == 0 and contrast == 1.0:
        return img
    result = img.astype(np.float32)
    result = result * contrast + brightness
    return np.clip(result, 0, 255).astype(np.uint8)


def _add_gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0:
        return img
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _blur(img: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 0:
        return img
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.GaussianBlur(img, (k, k), 0)


def augment_image(
    img: np.ndarray, config: dict, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Apply one augmentation config to an image."""
    rng = rng or np.random.default_rng()
    result = _rotate(img, config.get("rotation", 0))
    result = _adjust_brightness_contrast(
        result, config.get("brightness", 0), config.get("contrast", 1.0)
    )
    result = _add_gaussian_noise(result, config.get("noise_sigma", 0), rng)
    result = _blur(result, config.get("blur_k", 0))
    return result


# ---------------------------------------------------------------------------
# Batch augmentation
# ---------------------------------------------------------------------------


def augment_folder(
    input_folder: str,
    output_folder: str,
    max_variants: int = 5,
    seed: int = 42,
) -> int:
    """
    Generate up to ``max_variants`` augmented copies of each image in ``input_folder``.
    Saves results to ``output_folder``. Returns the number of images written.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(output_folder, exist_ok=True)

    images = list_images(input_folder)
    if not images:
        logger.warning("No supported images found in %s", input_folder)
        return 0

    configs = AUG_CONFIGS[:max_variants]
    total = 0
    for src in images:
        img = cv2.imread(src)
        if img is None:
            logger.warning("Cannot read %s, skipping", src)
            continue
        base, ext = os.path.splitext(os.path.basename(src))
        for cfg in configs:
            out_path = os.path.join(output_folder, f"{base}_aug_{cfg['name']}{ext}")
            cv2.imwrite(out_path, augment_image(img, cfg, rng))
            total += 1
        logger.info("%s -> %d variants", os.path.basename(src), len(configs))
    return total


def augment_single(
    image_path: str,
    output_folder: str,
    max_variants: int = 5,
    seed: int = 42,
) -> List[str]:
    """Augment a single image. Returns list of output paths."""
    os.makedirs(output_folder, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise ImageLoadError(f"Cannot load image: {image_path}")

    base = os.path.splitext(os.path.basename(image_path))[0]
    ext = os.path.splitext(image_path)[1]
    rng = np.random.default_rng(seed)
    paths = []

    for cfg in AUG_CONFIGS[:max_variants]:
        aug = augment_image(img, cfg, rng)
        out_path = os.path.join(output_folder, f"{base}_aug_{cfg['name']}{ext}")
        cv2.imwrite(out_path, aug)
        paths.append(out_path)

    return paths
