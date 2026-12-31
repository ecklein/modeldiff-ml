"""Helpers for inference on observations that arrive in related groups."""

from __future__ import annotations

import numpy as np

# Percentile intervals from fewer groups than this are too narrow to rely on.
MIN_RELIABLE_GROUPS = 10


def group_totals(values: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the sum of values and the row count for each distinct group."""
    labels = np.asarray(groups)
    if labels.shape != values.shape:
        raise ValueError("groups must contain exactly one label per value")
    _, codes = np.unique(labels, return_inverse=True)
    return np.bincount(codes, weights=values), np.bincount(codes)
