"""
Hyperparameter tuning for the image preprocessing pipeline.

Grid search over preprocessing parameters. Each combination is scored by the
average Character Error Rate (CER) of OCR output against the reference text in
the ground-truth JSON files. The best set can be saved and is then picked up
automatically by ``manuscript process``.

Tunable parameters:
  blur_kernel       : Median blur kernel size {0, 3, 5}
  background_kernel : Background flattening kernel {0, 31, 51, 81}
  use_otsu          : Global Otsu vs adaptive thresholding {True, False}
  threshold_block   : Adaptive threshold block size {15, 31}
  threshold_c       : Adaptive threshold constant {8, 15}
  speck_area        : Smallest blob kept, in pixels {0, 4, 8}
  deskew_tolerance  : Max skew angle to auto-correct {0.5, 1.0, 2.0}
"""

from __future__ import annotations

import json
import logging
import os
import random
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import get_settings
from .evaluation import load_ground_truth
from .exceptions import DataError
from .metrics import character_error_rate
from .ocr import BackendArg, OCRBackend, encode_for_ocr, get_backend

logger = logging.getLogger(__name__)

PARAM_GRID: Dict[str, list] = {
    "blur_kernel": [0, 3, 5],
    "background_kernel": [0, 31, 51, 81],
    "use_otsu": [True, False],
    "threshold_block": [15, 31],
    "threshold_c": [8, 15],
    "speck_area": [0, 4, 8],
    "deskew_tolerance": [0.5, 1.0, 2.0],
}


def _load_samples(ground_truth_dir: str, image_folder: str) -> List[dict]:
    samples = []
    for gt in load_ground_truth(ground_truth_dir):
        ref_text = gt.get("ocr_text", "")
        img_path = os.path.join(image_folder, gt["file_name"])
        if not ref_text:
            continue
        if not os.path.exists(img_path):
            logger.warning("Image not found: %s, skipping", img_path)
            continue
        samples.append({"image_path": img_path, "ref_text": ref_text})
    return samples


def _score(params: dict, samples: List[dict], engine: OCRBackend) -> float:
    total = 0.0
    for sample in samples:
        try:
            text = engine.recognize(encode_for_ocr(sample["image_path"], True, params))
            total += character_error_rate(sample["ref_text"], text)
        except Exception as exc:  # noqa: BLE001 - a failed call counts as the worst score
            logger.warning("OCR failed for %s: %s", sample["image_path"], exc)
            total += 1.0
    return total / len(samples)


def tune(
    ground_truth_dir: str,
    image_folder: str,
    max_combinations: int = 50,
    seed: int = 0,
    backend: BackendArg = None,
    on_trial: Optional[Callable[[int, int, dict, float], None]] = None,
) -> dict:
    """
    Run the grid search (randomly sampled down to ``max_combinations``).

    Returns ``{"best_params", "best_cer", "trials", "total_combinations", "samples"}``
    where ``trials`` is sorted best-first.
    """
    engine = get_backend(backend)
    engine.check_available()
    samples = _load_samples(ground_truth_dir, image_folder)
    if not samples:
        raise DataError("No ground-truth samples with both ocr_text and an image were found.")

    keys = list(PARAM_GRID)
    combinations = list(product(*PARAM_GRID.values()))
    total_combinations = len(combinations)
    if total_combinations > max_combinations:
        combinations = random.Random(seed).sample(combinations, max_combinations)
    logger.info(
        "Testing %d of %d combinations on %d samples",
        len(combinations),
        total_combinations,
        len(samples),
    )

    trials: List[Dict[str, Any]] = []
    for i, combo in enumerate(combinations, 1):
        params = dict(zip(keys, combo))
        cer = round(_score(params, samples, engine), 6)
        trials.append({"params": params, "avg_cer": cer})
        if on_trial:
            on_trial(i, len(combinations), params, cer)

    trials.sort(key=lambda t: t["avg_cer"])
    return {
        "best_params": trials[0]["params"],
        "best_cer": trials[0]["avg_cer"],
        "trials": trials,
        "total_combinations": total_combinations,
        "samples": len(samples),
    }


def save_params(params: dict, path: Optional[str] = None) -> Path:
    target = Path(path or get_settings().best_params_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def load_params(path: Optional[str] = None) -> dict:
    """Load saved preprocessing parameters; empty dict if none were saved."""
    target = Path(path or get_settings().best_params_path)
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))
