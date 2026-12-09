"""
Custom image preprocessing pipeline for Hindi manuscript scans.
Applied before OCR to improve text clarity and recognition accuracy.

Pipeline stages:
  1. Grayscale conversion
  2. Denoising (median blur: removes scanner speckle, keeps stroke edges)
  3. Background flattening (divide by a morphological closing: removes shadows,
     stains and uneven lighting)
  4. Binarization (Otsu on the flattened page, or adaptive Gaussian threshold)
  5. Speck removal (connected components smaller than a few pixels)
  6. Deskewing (Hough line transform)
  7. Border crop

The order matters. Thresholding a noisy page directly turns the noise into
thousands of black specks that the OCR engine reads as characters; on the
synthetic benchmark the earlier blur-then-adaptive-threshold pipeline took the
character error rate of noisy pages from about 1% to over 90%.
"""

import logging
from typing import Optional

import cv2
import numpy as np

from .exceptions import ImageLoadError

logger = logging.getLogger(__name__)


DEFAULT_PARAMS = {
    "blur_kernel": 3,  # Median blur kernel size (odd; 0 = off)
    "background_kernel": 51,  # Closing kernel for background flattening, > stroke width (0 = off)
    "use_otsu": True,  # True = global Otsu (after flattening), False = adaptive Gaussian
    "threshold_block": 31,  # Adaptive threshold block size (must be odd)
    "threshold_c": 15,  # Adaptive threshold constant subtracted from mean
    "speck_area": 4,  # Remove black blobs smaller than this many pixels (0 = off); keep
    # it below the size of an anusvara dot, or "सिंह" is read as "सिह"
    "deskew_tolerance": 1.0,  # Max angle (degrees) to correct without user confirmation
    "border_margin": 10,  # Pixels to crop from each edge after binarization
}


def load_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise ImageLoadError(f"Cannot load image: {image_path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Median blur: removes salt-and-pepper speckle without smearing strokes."""
    if kernel_size <= 1:
        return gray
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.medianBlur(gray, k)


def flatten_background(gray: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    """
    Even out the paper: estimate the background with a closing (which erases the
    dark strokes) and divide by it. Shadows, stains and faded corners become white
    paper, so one global threshold works across the whole page.
    """
    if kernel_size <= 1:
        return gray
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.divide(gray, background, scale=255)


def remove_specks(binary: np.ndarray, min_area: int = 12) -> np.ndarray:
    """Turn black connected components smaller than ``min_area`` pixels white."""
    if min_area <= 0:
        return binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(255 - binary, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = np.asarray(stats)[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 0, 255).astype(np.uint8)


def binarize(
    blurred: np.ndarray, use_otsu: bool = True, block_size: int = 31, c: int = 15
) -> np.ndarray:
    if use_otsu:
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        bs = block_size if block_size % 2 == 1 else block_size + 1
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, c
        )
    return binary


def _compute_skew_angle(binary: np.ndarray) -> float:
    """Estimate skew angle using Hough line transform."""
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
    if lines is None:
        return 0.0
    angles = []
    for line in lines:
        _rho, theta = line[0]
        angle_deg = np.degrees(theta) - 90
        if abs(angle_deg) < 45:
            angles.append(angle_deg)
    if not angles:
        return 0.0
    return float(np.median(angles))


def deskew(binary: np.ndarray, tolerance: float = 1.0) -> np.ndarray:
    angle = _compute_skew_angle(binary)
    if abs(angle) < tolerance:
        return binary
    logger.debug("Deskewing by %.2f degrees", angle)
    h, w = binary.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        binary, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def crop_borders(binary: np.ndarray, margin: int = 10) -> np.ndarray:
    h, w = binary.shape
    m = max(0, margin)
    return binary[m : h - m, m : w - m]


def preprocess_image(image_path: str, params: Optional[dict] = None) -> np.ndarray:
    """
    Run the full preprocessing pipeline on a manuscript image.
    Returns a binary (black text on white background) numpy array.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    img = load_image(image_path)
    gray = to_grayscale(img)
    blurred = denoise(gray, kernel_size=p["blur_kernel"])
    flat = flatten_background(blurred, kernel_size=p["background_kernel"])
    binary = binarize(
        flat, use_otsu=p["use_otsu"], block_size=p["threshold_block"], c=p["threshold_c"]
    )
    binary = remove_specks(binary, min_area=p["speck_area"])
    deskewed = deskew(binary, tolerance=p["deskew_tolerance"])
    cropped = crop_borders(deskewed, margin=p["border_margin"])
    return cropped


def save_preprocessed(image_path: str, output_path: str, params: Optional[dict] = None) -> str:
    """Preprocess and save result to output_path. Returns output_path."""
    result = preprocess_image(image_path, params)
    if not cv2.imwrite(output_path, result):
        raise OSError(f"Could not write image: {output_path}")
    return output_path
