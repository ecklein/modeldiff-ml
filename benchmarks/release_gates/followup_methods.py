"""Exploratory confidence-sequence comparators; not shipped package methods."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, xlogy

from .gates import FAIL, MIN_SUPPORT, PASS, PENDING, TOLERANCE, check_decisions

METHODS = (
    "slice_v05",
    "normal_mixture",
    "empirical_bernstein",
    "multinomial_mixture",
    "fixed_horizon",
    "repeated_fixed_time",
)
EB_CAP = 0.5
DIRICHLET_PRIOR = 0.5


def empirical_bernstein_interval(counts: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Batch-predictable Thm. 2 of Waudby-Smith and Ramdas on X=(delta+1)/2.

    The predictor and bet size are held fixed throughout a prescheduled batch.
    Only earlier batches inform either value, even when the size of the slice
    within a batch is random. Categories are [-1, 0, +1] on the final axis,
    and counts are per-batch (not cumulative) along the penultimate axis.
    """
    negative, zero, positive = np.moveaxis(counts, -1, 0)
    n = negative + zero + positive
    mx = zero / 2 + positive
    mx2 = zero / 4 + positive

    def previous(total: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [np.zeros_like(total[..., :1]), total.cumsum(axis=-1)[..., :-1]], axis=-1
        )

    prior_n, prior_x, prior_x2 = previous(n), previous(mx), previous(mx2)
    predict = (0.5 + prior_x) / (prior_n + 1)
    # Regularized residual variance of the previous observations around predict.
    # This predictable tuning rule is a batched variant, not the paper's Eq. 15.
    variance = (0.25 + prior_x2 - 2 * predict * prior_x + prior_n * predict**2) / (prior_n + 1)
    support_time = prior_n + 1
    log_alpha = np.log(2 / alpha)
    weights = np.minimum(
        EB_CAP, np.sqrt(2 * log_alpha / (variance * support_time * np.log1p(support_time)))
    )
    penalty_factors = -np.log1p(-weights) - weights
    residuals = np.maximum(mx2 - 2 * predict * mx + n * predict**2, 0)
    denom = np.maximum((weights * n).cumsum(axis=-1), np.finfo(float).tiny)
    center = (weights * mx).cumsum(axis=-1) / denom
    penalty = log_alpha + (penalty_factors * residuals).cumsum(axis=-1)
    # At empty looks no interval can resolve; max(denom, 1) would distort small weights.
    radius = penalty / np.where(n.cumsum(axis=-1) > 0, denom, 1)
    return np.maximum(-1, 2 * (center - radius) - 1), np.minimum(1, 2 * (center + radius) - 1)


def boundary_log_likelihood(counts: np.ndarray) -> np.ndarray:
    """Maximize trinomial log likelihood on p[+1] - p[-1] = TOLERANCE."""
    a, c, b = np.moveaxis(counts, -1, 0)
    n = np.maximum(a + b + c, 1)
    tau = TOLERANCE
    linear = (a + b) * (1 - tau) - 2 * (a + c) * tau
    constant = a * tau * (1 - tau)
    discriminant = np.sqrt(linear**2 + 8 * n * constant)
    # Solve -2*n*q^2 + linear*q + constant = 0 without cancellation.
    q = np.where(
        linear >= 0,
        (linear + discriminant) / (4 * n),
        2 * constant / np.where(linear < 0, discriminant - linear, 1),
    )
    q = np.clip(q, 0, (1 - tau) / 2)
    return xlogy(a, q) + xlogy(c, np.maximum(0, (1 - tau) - 2 * q)) + xlogy(b, q + tau)


def multinomial_decisions(cumulative: np.ndarray, alpha: float) -> np.ndarray:
    """Project a Dirichlet-mixture likelihood confidence region onto the delta."""
    n = cumulative.sum(axis=-1)
    prior = DIRICHLET_PRIOR
    log_mixture = (
        gammaln(3 * prior)
        - gammaln(n + 3 * prior)
        + (gammaln(cumulative + prior) - gammaln(prior)).sum(axis=-1)
    )
    log_evidence = log_mixture - boundary_log_likelihood(cumulative)
    signed_total = cumulative[..., 2] - cumulative[..., 0]
    return np.where(
        (n >= MIN_SUPPORT) & (log_evidence >= np.log(1 / alpha)),
        np.where(
            signed_total > n * TOLERANCE,
            FAIL,
            np.where(signed_total < n * TOLERANCE, PASS, PENDING),
        ),
        PENDING,
    ).astype(np.int8)


def snapshots(counts: np.ndarray, method: str, alpha: float) -> np.ndarray:
    """Per-check snapshots with no first-crossing rule or suite aggregation."""
    totals = counts.cumsum(axis=-2)
    n = totals.sum(axis=-1)
    if method == "multinomial_mixture":
        return multinomial_decisions(totals, alpha)
    if method == "empirical_bernstein":
        lower, upper = empirical_bernstein_interval(counts, alpha)
        return np.where(
            n < MIN_SUPPORT,
            PENDING,
            np.where(upper <= TOLERANCE, PASS, np.where(lower > TOLERANCE, FAIL, PENDING)),
        ).astype(np.int8)
    return check_decisions(n, totals[..., 2] - totals[..., 0], method, alpha)


def suite_status(per_check: np.ndarray) -> np.ndarray:
    """Block on any failure; pass only if every check passes at the same look."""
    return np.where(
        (per_check == FAIL).any(axis=-2),
        FAIL,
        np.where((per_check == PASS).all(axis=-2), PASS, PENDING),
    ).astype(np.int8)
