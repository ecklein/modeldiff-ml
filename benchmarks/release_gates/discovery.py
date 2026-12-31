"""Recovery of planted two-predicate slices and independent replication."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from modeldiff import (
    ModelDiffConfig,
    StabilityConfig,
    compare_predictions,
    compare_stable_predictions,
)
from modeldiff.analysis.regions import Condition, discover_regions
from modeldiff.stability import _stable_candidates

from .gates import wilson


def configs(seed: int) -> tuple[ModelDiffConfig, StabilityConfig]:
    return (
        ModelDiffConfig(
            max_depth=2,
            beam_width=8,
            max_regions=5,
            min_region_fraction=0.008,
            quantiles=(0.2, 0.4, 0.6, 0.8),
            max_categories=8,
            n_bootstrap=199,
            n_permutations=499,
            random_state=seed,
        ),
        StabilityConfig(n_resamples=12, random_state=seed),
    )


def membership(X: pd.DataFrame, conditions: Sequence[Condition]) -> np.ndarray:
    mask = np.ones(len(X), dtype=bool)
    for condition in conditions:
        mask &= condition.apply(X)
    return mask


def dataset(
    rng: np.random.Generator, n: int, prevalence: float, effect: float
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    segment = rng.random(n) < np.sqrt(prevalence)
    context = rng.random(n) < np.sqrt(prevalence)
    planted = segment & context
    X = pd.DataFrame(
        {
            "segment": np.where(segment, "target", "other"),
            "context": np.where(context, "target", "other"),
            "decoy": rng.choice(["a", "b", "c"], n),
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        }
    )
    outside_mean = -0.04 if effect else 0.0
    mu = np.where(planted, effect, outside_mean)
    u = rng.random(n)
    candidate_only = u < (0.26 + mu) / 2
    baseline_only = (u < 0.26) & ~candidate_only
    both = (u >= 0.26) & (u < 0.38)
    y = rng.integers(0, 2, size=n, dtype=np.int8)
    return X, y, y ^ (baseline_only | both), y ^ (candidate_only | both), planted


def loss_delta(y: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return ((c >= 0.5) != y).astype(np.int8) - ((b >= 0.5) != y).astype(np.int8)


def holm(p_values: list[float], alpha: float = 0.05) -> set[int]:
    """Indices rejected by Holm's step-down method."""
    rejected = set()
    ordered = sorted(range(len(p_values)), key=p_values.__getitem__)
    for rank, i in enumerate(ordered):
        if p_values[i] > alpha / (len(ordered) - rank):
            break
        rejected.add(i)
    return rejected


def exact_positive_p(delta: np.ndarray) -> float:
    # For paired 0/1 errors, zero mean means equiprobable discordant signs.
    positive = int((delta > 0).sum())
    discordant = positive + int((delta < 0).sum())
    return float(binomtest(positive, discordant, alternative="greater").pvalue) if discordant else 1


def _found(rules: list, X: pd.DataFrame, planted: np.ndarray) -> bool:
    for rule in rules:
        mask = membership(X, rule.conditions)
        union = int((mask | planted).sum())
        if union and (mask & planted).sum() / union >= 0.5:
            return True
    return False


def _one_discovery_trial(
    seed: int, prevalence: float, effect: float, n: int
) -> dict[str, dict[str, int]]:
    sampling, replication = np.random.SeedSequence(seed).spawn(2)
    X, y, b, c, _ = dataset(np.random.default_rng(sampling), 2 * n, prevalence, effect)
    X_rep, y_rep, b_rep, c_rep, planted = dataset(
        np.random.default_rng(replication), 2 * n, prevalence, effect
    )
    rows = np.arange(n)
    delta = loss_delta(y, b, c)
    rep_delta = loss_delta(y_rep, b_rep, c_rep)
    config, stable = configs(seed)
    # Diagnostic only: the public report drops nonpositive holdout regions, so use
    # the v0.5.0 discovery routines to measure nomination before seeing holdout labels.
    candidates = {
        "single_pass": discover_regions(X.iloc[rows], delta[rows], config, "regression"),
        "stability": [
            rule
            for rule, _ in _stable_candidates(
                X,
                delta,
                rows,
                "regression",
                config,
                stable,
                "explicit",
                groups=None,
                time_values=None,
            )
        ],
    }
    common = dict(
        config=config,
        validation_strategy="explicit",
        discovery_indices=rows,
        validation_indices=np.arange(n, 2 * n),
    )
    raw = (b, c, X, y, "binary_classification", "accuracy")
    reports = {
        "single_pass": compare_predictions(*raw, **common),
        "stability": compare_stable_predictions(*raw, stability_config=stable, **common),
    }
    results = {}
    for name, report in reports.items():
        nominated = candidates[name]
        confirmed = report.regressions(significant_only=True)
        p_values = [
            exact_positive_p(rep_delta[membership(X_rep, rule.conditions)]) for rule in confirmed
        ]
        replicate = holm(p_values)
        replicated = [rule for i, rule in enumerate(confirmed) if i in replicate]
        results[name] = {
            "nominated": len(nominated),
            "confirmed": len(confirmed),
            "replicated": len(replicated),
            "any_confirmed": int(bool(confirmed)),
            "any_replicated": int(bool(replicated)),
        }
        if effect:
            results[name].update(
                {
                    "planted_nominated": int(_found(nominated, X_rep, planted)),
                    "planted_confirmed": int(_found(confirmed, X_rep, planted)),
                    "planted_replicated": int(_found(replicated, X_rep, planted)),
                }
            )
    return results


def simulate_discovery(seed: int, trials: int, *, quick: bool = False) -> dict:
    n = 600 if quick else 2_400
    cells = []
    seeds = np.random.SeedSequence(seed).spawn(6)
    for pi, prevalence in enumerate((0.20, 0.02)):
        for ei, effect in enumerate((0.00, 0.05, 0.12)):
            rng = np.random.default_rng(seeds[pi * 3 + ei])
            totals: dict[str, dict[str, int]] = {}
            for trial_seed in rng.integers(1, 2**32 - 1, size=trials):
                one = _one_discovery_trial(int(trial_seed), prevalence, effect, n)
                for method, counts in one.items():
                    total = totals.setdefault(method, {})
                    for key, value in counts.items():
                        total[key] = total.get(key, 0) + value
            results = {}
            for method, total in totals.items():
                results[method] = {
                    **total,
                    "replicated_fraction_of_confirmations": (
                        total["replicated"] / total["confirmed"] if total["confirmed"] else None
                    ),
                    "ci95": {
                        k: wilson(v, trials)
                        for k, v in total.items()
                        if k.startswith(("any_", "planted_"))
                    },
                }
            cells.append({"prevalence": prevalence, "effect": effect, "methods": results})
    configuration, stability = configs(seed)
    return {
        "seed": seed,
        "trials_per_cell": trials,
        "discovery_rows": n,
        "confirmation_rows": n,
        "replication_rows": 2 * n,
        "configuration": configuration.to_dict(),
        "stability": stability.to_dict(),
        "cells": cells,
    }
