from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional
import cv2
import numpy as np


@dataclass
class QualityResult:
    image_path: str
    passed_basic_checks: bool
    overall_status: str
    metrics: Dict[str, Any]
    flags: list[str]
    warnings: list[str]

    def to_dict(self):
        return asdict(self)


def _gray(image):
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[-1] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            image = np.squeeze(image)
    return image.astype(np.float32)


def _u8(image):
    x = _gray(image)
    lo, hi = np.percentile(x, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros_like(x, dtype=np.uint8)
    y = np.clip((x - lo) / (hi - lo), 0, 1)
    return (255 * y).astype(np.uint8)


def basic_intensity_metrics(image):
    x = _gray(image)
    p01, p99 = np.percentile(x, [0.1, 99.0])
    return {
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "p01": float(p01),
        "p99": float(p99),
        "dynamic_range": float(x.max() - x.min()),
    }


def clipping_metrics(image, bit_depth=12):
    x = _gray(image)
    max_code = (1 << bit_depth) - 1
    return {
        "assumed_bit_depth": int(bit_depth),
        "assumed_max_code": int(max_code),
        "black_clipping_fraction": float(np.mean(x <= 0)),
        "white_clipping_fraction": float(np.mean(x >= max_code)),
    }


def blur_score(image):
    return float(cv2.Laplacian(_u8(image), cv2.CV_64F).var())


def edge_density(image):
    edges = cv2.Canny(_u8(image), 50, 150)
    return float(np.mean(edges > 0))


def noise_proxy(image):
    x = _gray(image)
    residual = x - cv2.GaussianBlur(x, (3, 3), 0)
    med = np.median(residual)
    mad = np.median(np.abs(residual - med))
    return float(1.4826 * mad)


def contrast_proxy(image):
    x = _gray(image)
    p05, p95 = np.percentile(x, [5, 95])
    mean_abs = max(abs(float(x.mean())), 1e-6)
    return float((p95 - p05) / mean_abs)


def quality_check(image, image_path="", bit_depth=12,
                  thresholds: Optional[Dict[str, float]] = None):
    thresholds = thresholds or {}
    x = _gray(image)
    intensity = basic_intensity_metrics(x)
    clip = clipping_metrics(x, bit_depth)
    metrics = {
        **intensity,
        **clip,
        "rows": int(x.shape[0]),
        "columns": int(x.shape[1]),
        "aspect_ratio": float(x.shape[1] / x.shape[0]),
        "blur_score_laplacian": blur_score(x),
        "edge_density": edge_density(x),
        "noise_proxy": noise_proxy(x),
        "contrast_proxy": contrast_proxy(x),
    }

    flags = []
    warnings = []

    if x.shape[0] < 512 or x.shape[1] < 512:
        flags.append("resolution_below_engineering_minimum")
    if clip["black_clipping_fraction"] > thresholds.get("max_black_clipping_fraction", 0.01):
        flags.append("excessive_black_clipping")
    if clip["white_clipping_fraction"] > thresholds.get("max_white_clipping_fraction", 0.01):
        flags.append("excessive_white_clipping")
    if metrics["blur_score_laplacian"] < thresholds.get("min_blur_score", 30.0):
        flags.append("possible_motion_or_focus_blur")

    if metrics["contrast_proxy"] < thresholds.get("min_contrast_proxy", 0.10):
        warnings.append("low_contrast_proxy")
    if metrics["noise_proxy"] > thresholds.get("max_noise_proxy", float("inf")):
        warnings.append("noise_proxy_above_configured_range")

    warnings += [
        "MTF_requires_calibrated_test_object_or_edge_measurement",
        "DQE_requires_detector_and_dose_characterization",
        "clinical_CNR_requires_defined_signal_and_background_regions",
        "thresholds_require_detector_specific_validation",
    ]

    return QualityResult(
        image_path=image_path,
        passed_basic_checks=(len(flags) == 0),
        overall_status="PASS" if not flags else "REVIEW",
        metrics=metrics,
        flags=flags,
        warnings=warnings,
    )


# Compatibility alias for earlier code/readme wording.
quality_metrics = quality_check
