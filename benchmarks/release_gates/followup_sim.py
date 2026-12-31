"""Paired simulations that vary prevalence, discordance, and suite size."""

from __future__ import annotations

import numpy as np

from .followup_methods import DIRICHLET_PRIOR, EB_CAP, METHODS, snapshots, suite_status
from .gates import (
    ALPHA,
    BUDGETS,
    FAIL,
    MIN_SUPPORT,
    MIXTURE_RHO,
    PASS,
    TOLERANCE,
    _measure,
    absorbing,
)

PREVALENCES = (0.005, 0.02, 0.20)
DISCORDANCES = (0.26, 0.80)
TARGETS = (
    ("safe", -0.02),
    ("boundary", TOLERANCE),
    ("near_unsafe", 0.025),
    ("mild_harm", 0.05),
    ("strong_harm", 0.12),
)
OUTSIDE_MEAN = -0.04


def look_schedule(final: int) -> np.ndarray:
    """Scheduled looks at 100–1,000 by 100, and then every 250 plus the final look."""
    return np.r_[np.arange(100, min(final, 1_001), 100), np.arange(1_250, final, 250), final]


def _counts(
    rng: np.random.Generator, support: np.ndarray, mean: float, discordance: float
) -> np.ndarray:
    negative, positive = (discordance - mean) / 2, (discordance + mean) / 2
    return rng.multinomial(support, (negative, 1 - discordance, positive))


def generate_counts(
    rng: np.random.Generator,
    sizes: np.ndarray,
    trials: int,
    prevalence: float,
    mean: float,
    discordance: float,
    *,
    overlap: bool,
) -> np.ndarray:
    """Draw focal cases and, optionally, four genuinely overlapping supersets."""
    support = rng.binomial(sizes, prevalence, size=(trials, len(sizes)))
    focal = _counts(rng, support, mean, discordance)
    if not overlap:
        return focal[:, None, :, :]
    strata = rng.multinomial(sizes - support, (0.25,) * 4)
    negatives = [
        _counts(rng, stratum, OUTSIDE_MEAN, 0.26) for stratum in np.moveaxis(strata, -1, 0)
    ]
    supersets = [focal + negatives[j] + negatives[(j + 1) % 4] for j in range(4)]
    return np.stack([focal, *supersets], axis=1)


def _by_budget(status: np.ndarray, method: str, indices: np.ndarray) -> np.ndarray:
    return (status if method == "fixed_horizon" else absorbing(status)[0])[:, indices]


def simulate_followup(seed: int, trials: int, *, quick: bool = False) -> dict:
    """Repeat matched trials over the grid and retain paired differences vs v0.5.0."""
    budgets = BUDGETS[:3] if quick else BUDGETS
    looks = look_schedule(budgets[-1])
    sizes = np.diff(looks, prepend=0)
    indices = np.searchsorted(looks, budgets)
    design = [
        (p, d, name, mu, False) for p in PREVALENCES for d in DISCORDANCES for name, mu in TARGETS
    ]
    design += [(0.02, d, name, mu, True) for d in DISCORDANCES for name, mu in TARGETS]
    cells = []
    for (prevalence, discordance, scenario, mu, overlap), cell_seed in zip(
        design, np.random.SeedSequence(seed).spawn(len(design)), strict=True
    ):
        counts = generate_counts(
            np.random.default_rng(cell_seed),
            sizes,
            trials,
            prevalence,
            mu,
            discordance,
            overlap=overlap,
        )
        k = counts.shape[1]
        truth = PASS if mu <= TOLERANCE else FAIL
        rows = {}
        reference = None
        for method in METHODS:
            status = suite_status(snapshots(counts, method, ALPHA / k))
            right = _by_budget(status, method, indices) == truth
            if reference is None:  # METHODS starts with v0.5.0.
                reference = right
            metrics = _measure(status, method, looks, budgets, truth)
            for j, result in enumerate(metrics):
                result["paired_correct_gain_vs_v05"] = int((right[:, j] & ~reference[:, j]).sum())
                result["paired_correct_loss_vs_v05"] = int((~right[:, j] & reference[:, j]).sum())
            rows[method] = metrics
        supersets_mean = (prevalence * mu + (1 - prevalence) / 2 * OUTSIDE_MEAN) / (
            prevalence + (1 - prevalence) / 2
        )
        cells.append(
            {
                "scenario": scenario,
                "prevalence": prevalence,
                "discordance": discordance,
                "focal_mean": mu,
                "suite_checks": k,
                "supersets_mean": supersets_mean if overlap else None,
                "target_decision": "pass" if truth == PASS else "fail",
                "methods": rows,
            }
        )
    return {
        "seed": seed,
        "trials_per_cell": trials,
        "looks": looks.tolist(),
        "budgets": budgets,
        "alpha": ALPHA,
        "tolerance": TOLERANCE,
        "min_support": MIN_SUPPORT,
        "mixture_rho": MIXTURE_RHO,
        "empirical_bernstein_weight_cap": EB_CAP,
        "dirichlet_prior_per_category": DIRICHLET_PRIOR,
        "cells": cells,
    }
