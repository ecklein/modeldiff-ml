"""Frozen-suite reuse across several updates, seeds, and public datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modeldiff import CheckMonitor, CheckSuite, compare_stable_predictions

from .discovery import configs, loss_delta, membership
from .followup_methods import METHODS, snapshots, suite_status
from .followup_sim import look_schedule
from .gates import ALPHA, FAIL, MIN_SUPPORT, PASS, TOLERANCE, absorbing, check_decisions
from .replay import (
    DATASETS,
    ReplayData,
    _adult,
    _bank,
    _predict,
    _random_parts,
    _status,
    _verified_archive,
)

EXTRA_DATASETS = {
    "magic-gamma": (
        "https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip",
        "252e0a78333c108d0ea54537b61154aa781e95a15675e65ddf9b76993617191d",
        "https://doi.org/10.24432/C52C8B",
    ),
    "online-shoppers": (
        "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
        "2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14",
        "https://doi.org/10.24432/C5F88Q",
    ),
}
MAGIC_COLUMNS = (
    "fLength",
    "fWidth",
    "fSize",
    "fConc",
    "fConc1",
    "fAsym",
    "fM3Long",
    "fM3Trans",
    "fAlpha",
    "fDist",
    "class",
)
THRESHOLD_UPDATE = 0.60
TRAINING_FRACTION = 0.25


def _new_data(name: str, cache: Path, download: bool, rng: np.random.Generator) -> ReplayData:
    with _verified_archive(name, cache, download, datasets=EXTRA_DATASETS) as archive:
        if name == "magic-gamma":
            with archive.open("magic04.data") as stream:
                raw = pd.read_csv(stream, names=MAGIC_COLUMNS)
            raw["target"] = raw.pop("class").eq("g").astype(int)
            removed = ("fAlpha", "fDist")
        elif name == "online-shoppers":
            with archive.open("online_shoppers_intention.csv") as stream:
                raw = pd.read_csv(stream)
            raw["target"] = raw.pop("Revenue").astype(int)
            # Exclude the transaction-adjacent PageValues feature for all models.
            raw = raw.drop(columns="PageValues")
            for column in ("OperatingSystems", "Browser", "Region", "TrafficType", "Weekend"):
                raw[column] = raw[column].astype(str)
            removed = ("BounceRates", "ExitRates")
        else:
            raise ValueError(f"unknown dataset {name!r}")
    raw = raw.drop_duplicates(subset=raw.columns.difference(["target"]))
    n = len(raw)
    train, discovery, confirmation, monitor = _random_parts(
        raw, rng, (n // 2, 5 * n // 8, 3 * n // 4)
    )
    return ReplayData(name, train, discovery, confirmation, monitor, removed)


def grouped_counts(delta: np.ndarray, masks: np.ndarray, looks: np.ndarray) -> np.ndarray:
    """Count -1/0/+1 by matching rows and scheduled chunk."""
    starts = np.r_[0, looks[:-1]]
    return np.stack(
        [np.add.reduceat(masks & (delta == outcome), starts, axis=-1) for outcome in (-1, 0, 1)],
        axis=-1,
    )


def _summarize_status(status: np.ndarray, looks: np.ndarray, method: str) -> dict:
    if method == "fixed_horizon":
        index = len(looks) - 1
        final = status[index]
    else:
        decisions, index = absorbing(status)
        final = decisions[-1]
    return {
        "decision": _status(int(final)),
        "labels_at_decision": int(looks[index]) if final else None,
    }


def evaluate_frozen(
    suite: CheckSuite, X: pd.DataFrame, y: np.ndarray, b: np.ndarray, c: np.ndarray
) -> dict:
    """Evaluate one clean monitor instance; no state carries over between candidates."""
    delta = loss_delta(y, b, c)
    looks = look_schedule(len(X))
    global_status = check_decisions(looks, delta.cumsum()[looks - 1], "global_v05")
    methods = {"global_v05": _summarize_status(global_status, looks, "global_v05")}
    if not suite.checks:
        return {
            "overall_loss_delta": float(delta.mean()),
            "checks": [],
            "methods": {
                **methods,
                **dict.fromkeys(METHODS, {"decision": "no_checks", "labels_at_decision": None}),
            },
        }
    masks = np.stack([membership(X, check.conditions) for check in suite.checks])
    counts = grouped_counts(delta, masks, looks)
    alpha = ALPHA / len(suite.checks)
    v05 = snapshots(counts, "slice_v05", alpha)
    release = CheckMonitor(suite)
    start = 0
    for i, stop in enumerate(looks):
        part = slice(start, stop)
        result = release.update(b[part], c[part], X.iloc[part], y[part])
        observed = [
            PASS if o.status == "pass" else FAIL if o.status == "fail" else 0
            for o in result.outcomes
        ]
        if not np.array_equal(v05[:, i], observed):
            raise AssertionError("v0.5.0 comparator diverged from CheckMonitor")
        start = stop
    for method in METHODS:
        status = v05 if method == "slice_v05" else snapshots(counts, method, alpha)
        methods[method] = _summarize_status(suite_status(status), looks, method)
    summaries = []
    for check, cat_counts in zip(suite.checks, counts.sum(axis=-2), strict=True):
        minus, _, plus = cat_counts
        support = int(cat_counts.sum())
        summaries.append(
            {
                "check_id": check.check_id,
                "support": support,
                "prevalence": support / len(X),
                "mean_delta": float((plus - minus) / support) if support else None,
                "discordance": float((plus + minus) / support) if support else None,
            }
        )
    return {"overall_loss_delta": float(delta.mean()), "checks": summaries, "methods": methods}


def _one_split(data: ReplayData, seed: int) -> dict:
    all_parts = (data.train, data.discovery, data.confirmation, data.monitor)
    feature_names = data.train.columns.difference(["target"])
    combined = pd.concat([part.loc[:, feature_names] for part in all_parts], ignore_index=True)
    if combined.duplicated().any():
        raise AssertionError("identical predictor vectors straddle evaluation rows")
    evaluation = pd.concat(all_parts[1:], ignore_index=True)
    X = evaluation.drop(columns="target")
    y = evaluation["target"].to_numpy()
    dis = len(data.discovery)
    end = dis + len(data.confirmation)
    sampling = np.random.default_rng(seed + 8_191)
    reduced = data.train.iloc[
        sampling.choice(
            len(data.train), size=int(TRAINING_FRACTION * len(data.train)), replace=False
        )
    ]
    with threadpool_limits(1):
        baseline = _predict(data.train, evaluation, "logistic", seed)
        ablated = _predict(data.train, evaluation, "logistic", seed, data.removed_features)
        boosted = _predict(data.train, evaluation, "boosted", seed)
        smaller_sample = _predict(reduced, evaluation, "logistic", seed)
    config, stability = configs(seed)
    report = compare_stable_predictions(
        baseline[:end],
        ablated[:end],
        X.iloc[:end],
        y[:end],
        "binary_classification",
        "accuracy",
        config=config,
        stability_config=stability,
        validation_strategy="explicit",
        discovery_indices=np.arange(dis),
        validation_indices=np.arange(dis, end),
    )
    confirmed = report.regressions(significant_only=True)
    suite = report.export_checks(confirmed, max_loss_increase=TOLERANCE, min_samples=MIN_SUPPORT)
    definitions = [
        {
            "check_id": check.check_id,
            "conditions": [condition.to_dict() for condition in check.conditions],
            "description": region.description,
            "confirmation_support": region.validation_support,
            "confirmation_delta": region.validation_delta,
            "confirmation_q": region.q_value,
        }
        for check, region in zip(suite.checks, confirmed, strict=True)
    ]
    update_mappings = (
        ("feature_ablation", ablated),
        ("family_switch", boosted),
        ("threshold_raise", (baseline >= THRESHOLD_UPDATE).astype(float)),
        ("training_downsample", smaller_sample),
        ("identity_control", baseline),
    )
    return {
        "dataset": data.name,
        "seed": seed,
        "rows": dict(
            zip(("train", "discovery", "confirmation", "monitor"), map(len, all_parts), strict=True)
        ),
        "baseline_monitor_accuracy": float(np.mean((baseline[end:] >= 0.5) == y[end:])),
        "ablated_features": data.removed_features,
        "frozen_checks": definitions,
        "updates": [
            {
                "update": name,
                "discovered_on_this_update": name == "feature_ablation",
                **evaluate_frozen(suite, X.iloc[end:], y[end:], baseline[end:], prediction[end:]),
            }
            for name, prediction in update_mappings
        ],
    }


def run_followup_replays(seed: int, cache: Path, *, download: bool, quick: bool) -> dict:
    sources = DATASETS | EXTRA_DATASETS
    names = tuple(sources) if not quick else ("adult",)
    cases = []
    for i, name in enumerate(names):
        for replicate in range(1 if quick else 3):
            split_seed = seed + 101 * i + replicate
            rng = np.random.default_rng(split_seed)
            if name == "adult":
                data = _adult(cache, download, rng)
            elif name == "bank-marketing":
                data = _bank(cache, download, rng)
            else:
                data = _new_data(name, cache, download, rng)
            case = _one_split(data, split_seed)
            case["archive_sha256"] = sources[name][1]
            case["source"] = sources[name][2]
            cases.append(case)
            print(f"Completed replay: {name}, split {replicate + 1}", flush=True)
    return {
        "seed": seed,
        "splits_per_dataset": 1 if quick else 3,
        "threshold_update": THRESHOLD_UPDATE,
        "training_fraction": TRAINING_FRACTION,
        "cases": cases,
    }
