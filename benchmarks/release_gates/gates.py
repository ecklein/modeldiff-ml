"""Paired-loss gate baselines and a Monte Carlo label-budget benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALPHA = 0.05
TOLERANCE = 0.02
MIN_SUPPORT = 30
MIXTURE_RHO = 64.0  # Fixed in advance, in intrinsic-time units (V_n = n).
PENDING, PASS, FAIL = 0, 1, -1
METHODS = (
    "global_v05",
    "fixed_horizon",
    "repeated_fixed_time",
    "slice_v05",
    "normal_mixture",
)
BUDGETS = (1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000)


@dataclass(frozen=True)
class Scenario:
    name: str
    slice_mean: float
    discordance: float = 0.26
    outside_mean: float = -0.04


SCENARIOS = (
    Scenario("safe", -0.02),
    Scenario("boundary", TOLERANCE),
    Scenario("mild_harm", 0.05),
    Scenario("strong_harm", 0.12),
    Scenario("boundary_high_noise", TOLERANCE, 0.95),
)


def radii(count: np.ndarray, method: str, alpha: float) -> np.ndarray:
    """Bounds for paired zero-one loss deltas in [-1, 1]."""
    n = np.maximum(count, 1).astype(float)
    if method == "normal_mixture":
        # Howard et al., Eq. (14), l_0 = 1, Hoeffding V_n = n * (2**2)/4.
        v_plus_rho = n + MIXTURE_RHO
        return np.sqrt(v_plus_rho * np.log(v_plus_rho / (alpha**2 * MIXTURE_RHO))) / n
    if method in {"global_v05", "slice_v05"}:
        # The v0.5.0 CheckMonitor spends alpha/(n*(n+1)) over support counts.
        alpha = alpha / (n * (n + 1))
    elif method not in {"fixed_horizon", "repeated_fixed_time"}:
        raise ValueError(f"unknown gate method: {method}")
    return np.sqrt(2 * np.log(2 / alpha) / n)


def check_decisions(
    count: np.ndarray, total: np.ndarray, method: str, alpha: float = ALPHA
) -> np.ndarray:
    """Return the decision at each look; no stopping rule is applied here."""
    mean = total / np.maximum(count, 1)
    radius = radii(count, method, alpha)
    upper = np.minimum(1, mean + radius)
    lower = np.maximum(-1, mean - radius)
    return np.where(
        count < MIN_SUPPORT,
        PENDING,
        np.where(upper <= TOLERANCE, PASS, np.where(lower > TOLERANCE, FAIL, PENDING)),
    ).astype(np.int8)


def absorbing(decisions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Freeze the first decision on the last axis. Return -1 for no first look."""
    decided = decisions != PENDING
    any_decided = decided.any(axis=-1)
    first = decided.argmax(axis=-1)
    outcome = np.take_along_axis(decisions, first[..., None], axis=-1).squeeze(axis=-1)
    idx = np.arange(decisions.shape[-1])
    return np.where(any_decided[..., None] & (idx >= first[..., None]), outcome[..., None], 0), (
        np.where(any_decided, first, -1)
    )


def wilson(successes: int, trials: int) -> list[float]:
    """95% Wilson interval for a Monte Carlo proportion."""
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denominator
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return [float(max(0, center - half)), float(min(1, center + half))]


def _chunk_deltas(
    rng: np.random.Generator, counts: np.ndarray, mean: float, discordance: float
) -> np.ndarray:
    # Multinomial for +1, -1, 0, expressed as two conditional binomial draws.
    positive = (discordance + mean) / 2
    negative = (discordance - mean) / 2
    plus = rng.binomial(counts, positive)
    minus = rng.binomial(counts - plus, negative / (1 - positive))
    return plus - minus


def _measure(
    snapshots: np.ndarray, method: str, looks: np.ndarray, budgets: tuple[int, ...], truth: int
) -> list[dict]:
    frozen, first = absorbing(snapshots) if method != "fixed_horizon" else (snapshots, None)
    trials = len(frozen)
    results = []
    for budget in budgets:
        i = int(np.searchsorted(looks, budget))
        if i == len(looks) or looks[i] != budget:
            raise ValueError("each budget must be a scheduled look")
        current = frozen[:, i]
        correct = int((current == truth).sum())
        false = int((current == -truth).sum())
        pending = trials - correct - false
        if first is None:
            spent = np.full(trials, budget)
        else:
            spent = np.where(current != PENDING, looks[first], budget)
        results.append(
            {
                "budget": budget,
                "correct": correct,
                "false_pass": false if truth == FAIL else 0,
                "false_fail": false if truth == PASS else 0,
                "undecided": pending,
                "correct_rate_ci95": wilson(correct, trials),
                "wrong_rate_ci95": wilson(false, trials),
                "mean_labels_spent": float(spent.mean()),
                "median_labels_at_decision": (
                    float(np.median(spent[current != PENDING])) if pending < trials else None
                ),
            }
        )
    return results


def simulate_gates(seed: int, trials: int, *, quick: bool = False) -> dict:
    """Use i.i.d. streams, matched across methods, with an oracle-fixed slice."""
    budgets = BUDGETS[:3] if quick else BUDGETS
    looks = np.arange(100, budgets[-1] + 1, 100)
    cells = []
    seeds = np.random.SeedSequence(seed).spawn(2 * len(SCENARIOS))
    for pi, prevalence in enumerate((0.20, 0.02)):
        for si, scenario in enumerate(SCENARIOS):
            rng = np.random.default_rng(seeds[pi * len(SCENARIOS) + si])
            counts = rng.binomial(100, prevalence, size=(trials, len(looks)))
            inside = _chunk_deltas(rng, counts, scenario.slice_mean, scenario.discordance)
            outside = _chunk_deltas(rng, 100 - counts, scenario.outside_mean, 0.26)
            cumulative_counts = counts.cumsum(axis=1)
            cumulative_inside = inside.cumsum(axis=1)
            cumulative_global = (inside + outside).cumsum(axis=1)
            truth = PASS if scenario.slice_mean <= TOLERANCE else FAIL
            methods = {}
            for method in METHODS:
                global_gate = method == "global_v05"
                snapshots = check_decisions(
                    looks if global_gate else cumulative_counts,
                    cumulative_global if global_gate else cumulative_inside,
                    method,
                )
                methods[method] = _measure(snapshots, method, looks, budgets, truth)
            cells.append(
                {
                    "scenario": scenario.name,
                    "prevalence": prevalence,
                    "slice_mean": scenario.slice_mean,
                    "outside_mean": scenario.outside_mean,
                    "discordance_in_slice": scenario.discordance,
                    "global_mean": (
                        prevalence * scenario.slice_mean + (1 - prevalence) * scenario.outside_mean
                    ),
                    "target_decision": "pass" if truth == PASS else "fail",
                    "methods": methods,
                }
            )
    return {
        "seed": seed,
        "trials_per_cell": trials,
        "look_every": 100,
        "alpha": ALPHA,
        "tolerance": TOLERANCE,
        "min_support": MIN_SUPPORT,
        "mixture_rho": MIXTURE_RHO,
        "cells": cells,
    }
