"""Experimental Sen1Floods11 signed LabelHand policy."""
from dataclasses import dataclass

import numpy as np

POSITIVE_FRACTION = 0.10
NEGATIVE_FRACTION = 0.01
MINIMUM_VALID_FRACTION = 0.90


@dataclass(frozen=True)
class LabelResult:
    total: int
    valid: int
    water: int
    non_water: int
    nodata: int
    valid_fraction: float
    water_fraction: float | None
    label: int | None
    status: str


def classify_patch(labels: np.ndarray, min_valid: float = MINIMUM_VALID_FRACTION) -> LabelResult:
    """Classify a nonempty 2D integer label patch, preserving its original codes."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or not labels.size:
        raise ValueError("Expected a nonempty 2D label patch")
    if labels.dtype.kind not in "iu":
        raise ValueError("Expected integer label codes without coercion")
    if not 0 <= min_valid <= 1:
        raise ValueError("Minimum valid fraction must be between 0 and 1")
    codes, counts = np.unique(labels, return_counts=True)
    pixels = dict(zip(codes.tolist(), counts.tolist()))
    if unexpected := pixels.keys() - {-1, 0, 1}:
        raise ValueError(f"Unexpected LabelHand codes: {sorted(unexpected)}")
    water, non_water, nodata = (pixels.get(code, 0) for code in (1, 0, -1))
    valid = water + non_water
    total = labels.size
    valid_fraction = valid / total
    water_fraction = water / valid if valid else None
    label = None
    if not valid:
        status = "all_nodata"
    elif valid_fraction < min_valid:
        status = "insufficient_valid"
    elif water_fraction >= POSITIVE_FRACTION:
        label, status = 1, "positive"
    elif water_fraction <= NEGATIVE_FRACTION:
        label, status = 0, "negative"
    else:
        status = "ambiguous"
    return LabelResult(total, valid, water, non_water, nodata, valid_fraction,
                       water_fraction, label, status)
