"""Run explicitly with python -m pytest benchmarks/release_gates/test_benchmark.py."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.release_gates.discovery import dataset, exact_positive_p, holm, loss_delta
from benchmarks.release_gates.gates import (
    ALPHA,
    FAIL,
    MIN_SUPPORT,
    PASS,
    TOLERANCE,
    absorbing,
    check_decisions,
    simulate_gates,
)
from modeldiff import CheckMonitor, CheckSuite, SavedCheck
from modeldiff.analysis.regions import Condition


def test_vectorized_v05_matches_monitor_for_overlapping_checks() -> None:
    checks = tuple(
        SavedCheck(name, name, (Condition(name, "==", 1),), TOLERANCE, MIN_SUPPORT, {})
        for name in ("left", "right")
    )
    monitor = CheckMonitor(CheckSuite("binary_classification", "accuracy", checks))
    # The slices overlap and cross in opposite directions. Some looks are undecided.
    left = np.r_[np.ones(20), np.tile([1, 1, 0], 220)]
    right = np.r_[np.zeros(20), np.tile([0, 1, 1], 220)]
    X = pd.DataFrame({"left": left, "right": right})
    y = np.zeros(len(X))
    b = np.r_[np.zeros(20), np.tile([0, 0, 1], 220)]
    c = np.r_[np.zeros(20), np.tile([1, 0, 0], 220)]
    delta = loss_delta(y, b, c)
    decisions = {"pass": PASS, "fail": FAIL, "continue": 0, "insufficient_data": 0}
    starts = [0, 20, 50, 100, 200, 400]
    ends = [20, 50, 100, 200, 400, len(X)]
    for start, end in zip(starts, ends, strict=True):
        out = monitor.update(b[start:end], c[start:end], X.iloc[start:end], y[start:end])
        counts = np.array([left[:end].sum(), right[:end].sum()])
        sums = np.array([(left[:end] * delta[:end]).sum(), (right[:end] * delta[:end]).sum()])
        fast = check_decisions(counts, sums, "slice_v05", ALPHA / len(checks))
        assert fast.tolist() == [decisions[item.status] for item in out.outcomes]
    assert [item.status for item in out.outcomes] == ["fail", "pass"]


def test_first_decision_is_frozen_but_fixed_horizon_does_not_peek() -> None:
    decisions = np.array([[0, PASS, FAIL], [0, 0, 0], [FAIL, PASS, 0]])
    frozen, stops = absorbing(decisions)
    assert stops.tolist() == [1, -1, 0]
    assert frozen.tolist() == [[0, PASS, PASS], [0, 0, 0], [FAIL, FAIL, FAIL]]
    assert decisions[:, -1].tolist() == [FAIL, 0, 0]


def test_simulation_partitions_outcomes_and_is_reproducible() -> None:
    result = simulate_gates(81, 10, quick=True)
    assert result == simulate_gates(81, 10, quick=True)
    for cell in result["cells"]:
        for points in cell["methods"].values():
            for p in points:
                assert p["correct"] + p["false_pass"] + p["false_fail"] + p["undecided"] == 10
                assert p["mean_labels_spent"] <= p["budget"]


def test_planted_pair_losses_and_exact_replication_test() -> None:
    X, y, b, c, planted = dataset(np.random.default_rng(7), 100_000, 0.20, 0.12)
    delta = loss_delta(y, b, c)
    assert planted.tolist() == (X.segment.eq("target") & X.context.eq("target")).tolist()
    assert planted.mean() == pytest.approx(0.20, abs=0.005)
    assert delta[planted].mean() == pytest.approx(0.12, abs=0.015)
    assert delta.mean() < 0
    assert exact_positive_p(np.array([1, 1, 1, 0])) == 0.125
    assert exact_positive_p(np.zeros(4)) == 1
    assert holm([0.020, 0.001, 0.021, 0.60]) == {1}
