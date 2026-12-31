"""Benchmark checks: use python -m pytest benchmarks/release_gates/test_followup.py."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import xlogy

from modeldiff import CheckSuite, SavedCheck
from modeldiff.analysis.regions import Condition

from .followup_methods import (
    EB_CAP,
    boundary_log_likelihood,
    empirical_bernstein_interval,
    multinomial_decisions,
    suite_status,
)
from .followup_replay import evaluate_frozen, grouped_counts
from .followup_sim import look_schedule, simulate_followup
from .gates import ALPHA, FAIL, MIN_SUPPORT, PASS, TOLERANCE


def test_batch_empirical_bernstein_matches_rowwise_factorization() -> None:
    counts = np.array([[0, 0, 0], [3, 15, 2], [20, 119, 16], [11, 8, 3]])
    actual = np.asarray(empirical_bernstein_interval(counts, ALPHA)).T
    previous = np.empty(0)
    denominator = numerator = penalty = 0.0
    expected = []
    for group in counts:
        x = np.repeat([0.0, 0.5, 1.0], group)
        time = len(previous) + 1
        predictor = (0.5 + previous.sum()) / time
        variance = (0.25 + ((previous - predictor) ** 2).sum()) / time
        weight = min(EB_CAP, np.sqrt(2 * np.log(2 / ALPHA) / (variance * time * np.log1p(time))))
        for xi in x:
            denominator += weight
            numerator += weight * xi
            penalty += (-np.log1p(-weight) - weight) * (xi - predictor) ** 2
        previous = np.r_[previous, x]
        if denominator:
            center = numerator / denominator
            radius = (np.log(2 / ALPHA) + penalty) / denominator
            expected.append([max(-1, 2 * (center - radius) - 1), min(1, 2 * (center + radius) - 1)])
        else:
            expected.append([-1.0, 1.0])
    np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_multinomial_boundary_matches_scalar_optimization_including_edges() -> None:
    random = np.random.default_rng(22).integers(0, 2_000, size=(40, 3))
    cases = np.vstack([random, [[0, 0, 0], [200, 0, 0], [0, 0, 100], [0, 500, 0], [0, 4, 1]]])
    q_max = (1 - TOLERANCE) / 2
    expected = []
    for counts in cases:

        def log_likelihood(q: float, observed: np.ndarray = counts) -> float:
            return float(xlogy(observed, [q, (1 - TOLERANCE) - 2 * q, q + TOLERANCE]).sum())

        scalar = minimize_scalar(
            lambda q: -log_likelihood(q),
            bounds=(0, q_max),
            method="bounded",
            options={"xatol": 1e-12},
        )
        expected.append(max(-scalar.fun, log_likelihood(0), log_likelihood(q_max)))
    np.testing.assert_allclose(boundary_log_likelihood(cases), expected, atol=1e-8)
    assert multinomial_decisions(
        np.array([[300, 3, 0], [0, 3, 300], [0, 0, 29]]), ALPHA
    ).tolist() == [PASS, FAIL, 0]


def test_grouped_counts_scheduled_look_and_suite_semantics() -> None:
    np.testing.assert_array_equal(look_schedule(1_025)[-3:], [900, 1_000, 1_025])
    np.testing.assert_array_equal(look_schedule(1_000)[-2:], [900, 1_000])
    delta = np.array([-1, 0, 1, 1, 0, -1])
    masks = np.array([[1, 1, 1, 0, 0, 0], [1, 0, 1, 1, 0, 1]], dtype=bool)
    counts = grouped_counts(delta, masks, np.array([2, 6]))
    assert counts.tolist() == [[[1, 1, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 2]]]
    assert suite_status(np.array([[PASS, PASS, 0], [0, PASS, FAIL]])).tolist() == [0, PASS, FAIL]


def test_followup_simulation_accounts_for_every_trial() -> None:
    study = simulate_followup(5, 4, quick=True)
    assert len(study["cells"]) == 40
    assert study == simulate_followup(5, 4, quick=True)
    for cell in study["cells"]:
        assert cell["suite_checks"] in {1, 5}
        if cell["suite_checks"] == 5:
            assert cell["supersets_mean"] <= TOLERANCE
        for method, points in cell["methods"].items():
            for point, ref in zip(points, cell["methods"]["slice_v05"], strict=True):
                assert (
                    sum(point[k] for k in ("correct", "false_pass", "false_fail", "undecided")) == 4
                )
                assert point["correct"] - ref["correct"] == (
                    point["paired_correct_gain_vs_v05"] - point["paired_correct_loss_vs_v05"]
                ), method


def test_frozen_replay_keeps_no_checks_and_undecided_separate() -> None:
    X = pd.DataFrame({"x": np.ones(2_500)})
    y = np.zeros(len(X))
    check = SavedCheck("x", "x", (Condition("x", ">", 0),), TOLERANCE, MIN_SUPPORT, {})
    suite = CheckSuite("binary_classification", "accuracy", (check,))
    still = evaluate_frozen(suite, X, y, y, y)
    assert still["checks"][0]["discordance"] == 0
    assert still["methods"]["slice_v05"]["decision"] == "undecided"
    assert still["methods"]["multinomial_mixture"]["decision"] == "pass"
    empty = evaluate_frozen(CheckSuite("binary_classification", "accuracy", ()), X, y, y, y)
    assert empty["methods"]["slice_v05"]["decision"] == "no_checks"
