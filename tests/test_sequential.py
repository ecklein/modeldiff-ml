from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modeldiff import (
    CheckMonitor,
    CheckSuite,
    SavedCheck,
    SequentialCheckPolicy,
)
from modeldiff.analysis.regions import Condition
from modeldiff.statistics.confidence_sequences import BernsteinState


def _suite(*, tolerance: float = 0.5, minimum: int = 1, metric: str = "mae") -> CheckSuite:
    return CheckSuite(
        task="regression" if metric == "mae" else "binary_classification",
        metric=metric,
        checks=(
            SavedCheck(
                check_id="all-x",
                name="All observations",
                conditions=(Condition("x", ">", -1),),
                max_loss_increase=tolerance,
                min_samples=minimum,
                provenance={"source": "test"},
            ),
        ),
    )


def _batch(candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    n = len(candidate)
    return np.zeros(n), candidate, pd.DataFrame({"x": np.arange(n)}), np.zeros(n)


METHODS = ("hoeffding", "normal_mixture", "empirical_bernstein")


def _regression_monitor(
    *, tolerance: float = 0.5, minimum: int = 1, method: str = "hoeffding"
) -> CheckMonitor:
    return CheckMonitor(
        _suite(tolerance=tolerance, minimum=minimum),
        SequentialCheckPolicy(loss_delta_bounds=(-1, 1), method=method),
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("candidate_value", "expected"),
    [(0.25, "pass"), (0.75, "fail"), (0.50, "continue")],
)
def test_monitor_reaches_time_uniform_decisions(
    candidate_value: float, expected: str, method: str
) -> None:
    monitor = _regression_monitor(method=method)
    baseline, candidate, X, y = _batch(np.full(5000, candidate_value))

    result = monitor.update(baseline, candidate, X, y)

    assert result.overall_status == expected
    assert result.outcomes[0].status == expected
    assert result.outcomes[0].loss_delta == pytest.approx(candidate_value)
    assert result.outcomes[0].confidence_sequence is not None


@pytest.mark.parametrize("method", METHODS)
def test_monitor_is_chunk_invariant_and_supports_single_row_batches(method: str) -> None:
    values = np.r_[np.zeros(2500), np.full(2500, 0.25)]
    one_batch = _regression_monitor(method=method)
    many_batches = _regression_monitor(method=method)

    baseline, candidate, X, y = _batch(values)
    one_result = one_batch.update(baseline, candidate, X, y)
    batches = [np.arange(1), np.arange(1, 2), *np.array_split(np.arange(2, len(values)), 99)]
    for indices in batches:
        many_batches.update(
            baseline[indices],
            candidate[indices],
            X.iloc[indices].reset_index(drop=True),
            y[indices],
        )
    many_result = many_batches.result()

    assert many_result.to_dict() == one_result.to_dict()
    assert many_batches.to_dict() == one_batch.to_dict()


def test_monitor_state_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    monitor = _regression_monitor()
    baseline, candidate, X, y = _batch(np.full(100, 0.25))
    monitor.update(baseline, candidate, X, y)
    path = tmp_path / "state.json"
    monitor.to_json(path)

    loaded = CheckMonitor.load(path)

    assert loaded.to_dict() == monitor.to_dict()
    assert loaded.result().to_dict() == monitor.result().to_dict()
    tampered = json.loads(path.read_text())
    tampered["suite"]["checks"][0]["max_loss_increase"] = 0.9
    with pytest.raises(ValueError, match="fingerprint"):
        CheckMonitor.from_dict(tampered)

    missing_policy = monitor.to_dict()
    del missing_policy["policy"]["correction"]
    with pytest.raises(ValueError, match="sequential policy is missing"):
        CheckMonitor.from_dict(missing_policy)

    invalid_sum = monitor.to_dict()
    invalid_sum["accumulators"][0]["candidate_loss_sum"] = 500.0
    invalid_sum["accumulators"][0]["loss_delta_sum"] = 500.0
    with pytest.raises(ValueError, match="outside configured bounds"):
        CheckMonitor.from_dict(invalid_sum)


def test_state_10_resumes_with_hoeffding_and_state_11_requires_a_method() -> None:
    monitor = _regression_monitor()
    monitor.update(*_batch(np.full(100, 0.25)))
    old = monitor.to_dict()
    old["schema_version"] = "1.0"
    del old["policy"]["method"]

    resumed = CheckMonitor.from_dict(old)

    assert resumed.policy.method == "hoeffding"
    assert resumed.to_dict() == monitor.to_dict()
    assert monitor.to_dict()["schema_version"] == "1.1"
    with pytest.raises(ValueError, match="missing fields: method"):
        CheckMonitor.from_dict({**old, "schema_version": "1.1"})
    with pytest.raises(ValueError, match="method must be"):
        SequentialCheckPolicy(method="unknown")  # type: ignore[arg-type]


def test_empirical_bernstein_state_round_trips_and_rejects_tampering() -> None:
    monitor = _regression_monitor(method="empirical_bernstein")
    values = np.random.default_rng(8).choice([-1.0, 0.0, 1.0], size=200, p=[0.1, 0.7, 0.2])
    baseline, candidate, y = np.ones(200), 1 + values, np.zeros(200)
    X = pd.DataFrame({"x": np.arange(200)})
    monitor.update(baseline, candidate, X, y)

    loaded = CheckMonitor.from_json(monitor.to_json())
    assert loaded.to_dict() == monitor.to_dict()
    # Resuming from disk must give exactly what an uninterrupted monitor gives.
    assert loaded.update(baseline, candidate, X, y) == monitor.update(baseline, candidate, X, y)

    for name, value in (("value_sum", 0.0), ("penalty_sum", -1.0), ("weight_sum", 0.0)):
        tampered = monitor.to_dict()
        tampered["accumulators"][0]["empirical_bernstein"][name] = value
        with pytest.raises(ValueError, match="inconsistent"):
            CheckMonitor.from_dict(tampered)
    missing = monitor.to_dict()
    del missing["accumulators"][0]["empirical_bernstein"]
    with pytest.raises(ValueError, match="empirical Bernstein monitor state is missing"):
        CheckMonitor.from_dict(missing)


@pytest.mark.parametrize("method", METHODS)
def test_bound_violation_is_atomic_and_only_checks_matching_rows(method: str) -> None:
    monitor = _regression_monitor(method=method)
    monitor.update(*_batch(np.full(10, 0.2)))
    before = monitor.to_json()
    baseline, candidate, X, y = _batch(np.full(10, 2.0))
    with pytest.raises(ValueError, match="outside configured bounds"):
        monitor.update(baseline, candidate, X, y)
    assert monitor.to_json() == before

    outside_region = CheckSuite(
        task="regression",
        metric="mae",
        checks=(
            SavedCheck(
                check_id="none",
                name="No rows",
                conditions=(Condition("x", ">", 100),),
                max_loss_increase=0,
                min_samples=1,
                provenance={},
            ),
        ),
    )
    monitor = CheckMonitor(
        outside_region, SequentialCheckPolicy(loss_delta_bounds=(-1, 1))
    )
    result = monitor.update(baseline, candidate, X, y)
    assert result.overall_status == "insufficient_data"


def test_regression_requires_bounds_and_classification_derives_them() -> None:
    with pytest.raises(ValueError, match="regression monitoring requires"):
        CheckMonitor(_suite())

    classification = CheckMonitor(_suite(metric="accuracy"))
    assert classification.loss_delta_bounds == (-1, 1)

    log_loss = CheckMonitor(_suite(metric="log_loss"))
    maximum = -math.log(log_loss.suite.epsilon)
    assert log_loss.loss_delta_bounds == (-maximum, maximum)


def test_minimum_support_and_empty_suite_do_not_pass() -> None:
    monitor = _regression_monitor(minimum=20)
    baseline, candidate, X, y = _batch(np.zeros(10))
    result = monitor.update(baseline, candidate, X, y)
    assert result.overall_status == "insufficient_data"

    empty = CheckMonitor(
        CheckSuite(task="regression", metric="mae"),
        SequentialCheckPolicy(loss_delta_bounds=(-1, 1)),
    )
    assert empty.result().overall_status == "no_checks"


def test_confidence_sequence_matches_documented_alpha_spending_formula() -> None:
    monitor = _regression_monitor()
    baseline, candidate, X, y = _batch(np.full(100, 0.25))
    outcome = monitor.update(baseline, candidate, X, y).outcomes[0]
    alpha_n = 0.05 / (100 * 101)
    radius = 2 * math.sqrt(math.log(2 / alpha_n) / 200)

    assert outcome.confidence_sequence == pytest.approx(
        (max(-1, 0.25 - radius), min(1, 0.25 + radius))
    )


def test_normal_mixture_matches_published_formula() -> None:
    monitor = _regression_monitor(method="normal_mixture")
    outcome = monitor.update(*_batch(np.full(400, 0.25))).outcomes[0]
    # Deltas in [-1, 1] have sub-Gaussian scale 1, so intrinsic time equals the count.
    radius = math.sqrt((400 + 64) * math.log((400 + 64) / (0.05**2 * 64))) / 400
    assert outcome.confidence_sequence == pytest.approx((0.25 - radius, 0.25 + radius))


def test_empirical_bernstein_matches_row_by_row_reference() -> None:
    values = np.random.default_rng(2).choice([0.0, 0.5, 1.0], size=300, p=[0.1, 0.7, 0.2])
    log_term = math.log(2 / 0.05)
    mean, variance, value_sum, residual_sum = 0.5, 0.25, 0.0, 0.0
    weight_sum = weighted_sum = penalty = 0.0
    for t, value in enumerate(values, start=1):
        weight = min(0.5, math.sqrt(2 * log_term / (variance * t * math.log(t + 1))))
        weight_sum += weight
        weighted_sum += weight * value
        penalty += (value - mean) ** 2 * (-math.log(1 - weight) - weight)
        value_sum += value
        mean = (0.5 + value_sum) / (t + 1)
        residual_sum += (value - mean) ** 2
        variance = (0.25 + residual_sum) / (t + 1)
    radius = (log_term + penalty) / weight_sum
    expected = (weighted_sum / weight_sum - radius, weighted_sum / weight_sum + radius)

    assert BernsteinState().update(values, 0, 0.05).interval(0.05) == pytest.approx(expected)


@pytest.mark.parametrize("method", METHODS)
def test_sequences_rescale_with_the_loss_unit(method: str) -> None:
    deltas = np.random.default_rng(4).uniform(0, 1, size=500)
    intervals = []
    for scale in (1.0, 100.0):
        monitor = CheckMonitor(
            _suite(),
            SequentialCheckPolicy(loss_delta_bounds=(-scale, scale), method=method),
        )
        interval = monitor.update(*_batch(deltas * scale)).outcomes[0].confidence_sequence
        assert interval is not None
        intervals.append(np.array(interval) / scale)
    assert intervals[0] == pytest.approx(intervals[1])


def test_faster_methods_decide_when_hoeffding_cannot() -> None:
    # The candidate is worse on 19% of rows and better on 7%, a 12-point drop.
    rng = np.random.default_rng(6)
    values = rng.choice([-1.0, 0.0, 1.0], size=2000, p=[0.07, 0.74, 0.19])
    statuses = {}
    for method in METHODS:
        monitor = _regression_monitor(tolerance=0.02, method=method)
        result = monitor.update(
            np.ones(2000), 1 + values, pd.DataFrame({"x": np.arange(2000)}), np.zeros(2000)
        )
        statuses[method] = result.overall_status
    assert statuses == {
        "hoeffding": "continue",
        "normal_mixture": "fail",
        "empirical_bernstein": "fail",
    }


def test_bonferroni_produces_simultaneous_wider_sequences() -> None:
    base_check = _suite().checks[0]
    suite = CheckSuite(
        task="regression",
        metric="mae",
        checks=(
            base_check,
            SavedCheck(
                check_id="second",
                name="Second check",
                conditions=base_check.conditions,
                max_loss_increase=base_check.max_loss_increase,
                min_samples=base_check.min_samples,
                provenance={},
            ),
        ),
    )
    corrected = CheckMonitor(
        suite,
        SequentialCheckPolicy(correction="bonferroni", loss_delta_bounds=(-1, 1)),
    )
    uncorrected = CheckMonitor(
        suite,
        SequentialCheckPolicy(correction="none", loss_delta_bounds=(-1, 1)),
    )
    baseline, candidate, X, y = _batch(np.full(100, 0.25))

    corrected_interval = corrected.update(baseline, candidate, X, y).outcomes[
        0
    ].confidence_sequence
    uncorrected_interval = uncorrected.update(baseline, candidate, X, y).outcomes[
        0
    ].confidence_sequence

    assert corrected_interval is not None
    assert uncorrected_interval is not None
    assert corrected_interval[0] < uncorrected_interval[0]
    assert corrected_interval[1] > uncorrected_interval[1]


@pytest.mark.parametrize("method", METHODS)
def test_repeated_inspection_does_not_false_fail_at_the_tolerance(method: str) -> None:
    rng = np.random.default_rng(19)
    for _ in range(25):
        monitor = _regression_monitor(tolerance=0.5, method=method)
        for _ in range(10):
            values = rng.choice([0.0, 1.0], size=100)
            baseline, candidate, X, y = _batch(values)
            result = monitor.update(baseline, candidate, X, y)
            assert result.overall_status != "fail"


def test_monitor_outputs_escape_html_and_emit_junit(tmp_path: Path) -> None:
    suite = CheckSuite(
        task="regression",
        metric="mae",
        checks=(
            SavedCheck(
                check_id="html",
                name="<script>alert(1)</script>",
                conditions=(Condition("<x>", ">", -1),),
                max_loss_increase=0.5,
                min_samples=1,
                provenance={},
            ),
        ),
    )
    monitor = CheckMonitor(suite, SequentialCheckPolicy(loss_delta_bounds=(-1, 1)))
    result = monitor.update(
        np.zeros(5),
        np.full(5, 0.5),
        pd.DataFrame({"<x>": np.arange(5)}),
        np.zeros(5),
    )
    html = result.to_html(tmp_path / "result.html")
    junit = result.to_junit_xml(tmp_path / "result.xml")

    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "Time-uniform Hoeffding" in html
    assert result.to_dict()["method"] == "time_uniform_hoeffding_alpha_spending"
    assert "Method: Hoeffding" in result.summary()
    assert 'name="modeldiff-ml anytime-valid checks"' in junit
