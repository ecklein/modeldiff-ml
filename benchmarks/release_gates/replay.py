"""Deterministic, descriptive replays of four model updates on public tabular data."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from modeldiff import CheckMonitor, compare_stable_predictions

from .discovery import configs, loss_delta, membership
from .gates import (
    ALPHA,
    FAIL,
    METHODS,
    MIN_SUPPORT,
    PASS,
    TOLERANCE,
    absorbing,
    check_decisions,
)

DATASETS = {
    "adult": (
        "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
        "https://doi.org/10.24432/C5XW20",
    ),
    "bank-marketing": (
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
        "https://doi.org/10.24432/C5K306",
    ),
}
ADULT_COLUMNS = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "salary",
)


@dataclass(frozen=True)
class ReplayData:
    name: str
    train: pd.DataFrame
    discovery: pd.DataFrame
    confirmation: pd.DataFrame
    monitor: pd.DataFrame
    removed_features: tuple[str, ...]


def _verified_archive(
    name: str,
    data_dir: Path,
    download: bool,
    *,
    datasets: dict[str, tuple[str, str, str]] | None = None,
) -> ZipFile:
    url, digest, _ = (DATASETS if datasets is None else datasets)[name]
    path = data_dir / f"{name}.zip"
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urlopen(url, timeout=30) as response:
            data = response.read(5_000_001)
    else:
        raise FileNotFoundError(f"missing {path}; obtain the data with --download")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"archive checksum mismatch: {name}")
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return ZipFile(BytesIO(data))


def _random_parts(
    frame: pd.DataFrame, rng: np.random.Generator, cuts: tuple[int, ...]
) -> list[pd.DataFrame]:
    return [
        frame.iloc[rows].reset_index(drop=True)
        for rows in np.split(rng.permutation(len(frame)), cuts)
    ]


def _adult(data_dir: Path, download: bool, rng: np.random.Generator) -> ReplayData:
    with _verified_archive("adult", data_dir, download) as archive:
        read_kwargs = dict(names=ADULT_COLUMNS, skipinitialspace=True, comment="|")
        with archive.open("adult.data") as source:
            train = pd.read_csv(source, **read_kwargs)
        with archive.open("adult.test") as source:
            test = pd.read_csv(source, **read_kwargs)
    raw = pd.concat([train.assign(_train=True), test.assign(_train=False)], ignore_index=True)
    raw = raw.drop(columns="fnlwgt").replace("?", "(missing)")
    raw["target"] = raw.pop("salary").str.rstrip(".").eq(">50K").astype(int)
    # Remove identical predictor vectors, including copies across the official split.
    raw = raw.drop_duplicates(subset=raw.columns.difference(["_train", "target"]))
    train = raw.loc[raw["_train"]].drop(columns="_train")
    test = raw.loc[~raw["_train"]].drop(columns="_train")
    discovery, confirmation, monitor = _random_parts(test, rng, (4_000, 8_000))
    return ReplayData(
        "adult",
        train.reset_index(drop=True),
        discovery,
        confirmation,
        monitor,
        ("capital_gain", "capital_loss"),
    )


def _bank(data_dir: Path, download: bool, rng: np.random.Generator) -> ReplayData:
    with _verified_archive("bank-marketing", data_dir, download) as outer:
        with ZipFile(BytesIO(outer.read("bank.zip"))) as inner:
            with inner.open("bank-full.csv") as source:
                raw = pd.read_csv(source, sep=";")
    raw = raw.drop(columns="duration")  # Measured after the call starts.
    raw["target"] = raw.pop("y").eq("yes").astype(int)
    raw = raw.drop_duplicates(subset=raw.columns.difference(["target"]))
    n = len(raw)
    train, discovery, confirmation, monitor = _random_parts(
        raw, rng, (n // 2, 5 * n // 8, 3 * n // 4)
    )
    return ReplayData(
        "bank-marketing",
        train,
        discovery,
        confirmation,
        monitor,
        ("poutcome", "pdays", "previous"),
    )


def _predict(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    kind: str,
    seed: int,
    excluded: tuple[str, ...] = (),
) -> np.ndarray:
    X = training.drop(columns=["target", *excluded])
    numeric = list(X.select_dtypes(include="number").columns)
    categorical = [name for name in X if name not in numeric]
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
    classifier = (
        LogisticRegression(max_iter=1_000, random_state=seed)
        if kind == "logistic"
        else HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            early_stopping=False,
            random_state=seed,
        )
    )
    model = make_pipeline(preprocessing, classifier)
    model.fit(X, training["target"])
    return model.predict_proba(evaluation.loc[:, X.columns])[:, 1]


def _status(decision: int) -> str:
    if decision == PASS:
        return "pass"
    return "fail" if decision == FAIL else "undecided"


def _replay_gates(
    monitor: CheckMonitor, X: pd.DataFrame, y: np.ndarray, b: np.ndarray, c: np.ndarray
) -> dict:
    # Pre-specified looks, plus the whole stream, regardless of intermediate statuses.
    looks = np.r_[np.arange(100, len(X), 100), len(X)]
    delta = loss_delta(y, b, c)
    suite = monitor.suite
    counts, sums = [], []
    for check in suite.checks:
        mask = membership(X, check.conditions)
        counts.append(mask.cumsum()[looks - 1])
        sums.append((mask * delta).cumsum()[looks - 1])
    shape = (len(suite.checks), len(looks))
    counts = np.asarray(counts).reshape(shape)
    sums = np.asarray(sums).reshape(shape)
    actual = []
    start = 0
    for stop in looks:
        part = slice(start, stop)
        result = monitor.update(b[part], c[part], X.iloc[part], y[part])
        actual.append(
            [
                PASS if check.status == "pass" else FAIL if check.status == "fail" else 0
                for check in result.outcomes
            ]
        )
        start = stop
    alpha = ALPHA / max(1, len(suite.checks))
    reference = check_decisions(counts, sums, "slice_v05", alpha)
    if not np.array_equal(reference, np.asarray(actual).T):
        raise AssertionError("vectorized benchmark does not match the released CheckMonitor")

    results = {}
    for method in METHODS:
        if method == "global_v05":
            statuses = check_decisions(looks, delta.cumsum()[looks - 1], method)
        elif not suite.checks:
            results[method] = {"decision": "no_checks", "labels_at_decision": None}
            continue
        else:
            per_check = check_decisions(counts, sums, method, alpha)
            statuses = np.where(
                (per_check == FAIL).any(axis=0),
                FAIL,
                np.where((per_check == PASS).all(axis=0), PASS, 0),
            )
        if method == "fixed_horizon":
            final = statuses[-1]
            labels = int(looks[-1]) if final else None
        else:
            frozen, index = absorbing(statuses)
            final = frozen[-1]
            labels = int(looks[index]) if final else None
        results[method] = {"decision": _status(int(final)), "labels_at_decision": labels}
    return results


def _replay_pair(
    data: ReplayData,
    X: pd.DataFrame,
    baseline: np.ndarray,
    candidate: np.ndarray,
    candidate_name: str,
    seed: int,
) -> dict:
    n_discovery = len(data.discovery)
    n_selection = n_discovery + len(data.confirmation)
    y = np.concatenate(
        [part["target"].to_numpy() for part in (data.discovery, data.confirmation, data.monitor)]
    )
    config, stability = configs(seed)
    report = compare_stable_predictions(
        baseline[:n_selection],
        candidate[:n_selection],
        X.iloc[:n_selection],
        y[:n_selection],
        "binary_classification",
        "accuracy",
        config=config,
        stability_config=stability,
        validation_strategy="explicit",
        discovery_indices=np.arange(n_discovery),
        validation_indices=np.arange(n_discovery, n_selection),
    )
    confirmed = report.regressions(significant_only=True)
    suite = report.export_checks(confirmed, max_loss_increase=TOLERANCE, min_samples=MIN_SUPPORT)
    monitor = CheckMonitor(suite)
    future = slice(n_selection, None)
    truth = loss_delta(y[future], baseline[future], candidate[future])
    gates = _replay_gates(monitor, X.iloc[future], y[future], baseline[future], candidate[future])
    return {
        "candidate": candidate_name,
        "baseline_accuracy_on_replay": float(np.mean((baseline[future] >= 0.5) == y[future])),
        "candidate_accuracy_on_replay": float(np.mean((candidate[future] >= 0.5) == y[future])),
        "replay_global_loss_delta": float(truth.mean()),
        "gates": gates,
        "checks": [
            {
                "conditions": outcome.description,
                "holdout_mean_delta": region.validation_delta,
                "holdout_support": region.validation_support,
                "holdout_q": region.q_value,
                "stability_frequency": region.selection_frequency,
                "replay_support": outcome.support_count,
                "replay_mean_delta": outcome.loss_delta,
                "replay_v05_interval": outcome.confidence_sequence,
            }
            for region, outcome in zip(confirmed, monitor.result().outcomes, strict=True)
        ],
    }


def run_replays(seed: int, data_dir: Path, *, download: bool = False) -> dict:
    cases = []
    for factory, dataset_seed in zip((_adult, _bank), (seed, seed + 1), strict=True):
        data = factory(data_dir, download, np.random.default_rng(dataset_seed))
        evaluation = pd.concat(
            [data.discovery, data.confirmation, data.monitor],
            ignore_index=True,
        )
        with threadpool_limits(limits=1):
            baseline = _predict(data.train, evaluation, "logistic", dataset_seed)
            ablation = _predict(
                data.train, evaluation, "logistic", dataset_seed, data.removed_features
            )
            boosted = _predict(data.train, evaluation, "boosted", dataset_seed)
        X = evaluation.drop(columns="target")
        cases.append(
            {
                "dataset": data.name,
                "seed": dataset_seed,
                "archive_sha256": DATASETS[data.name][1],
                "source": DATASETS[data.name][2],
                "rows": {
                    "training": len(data.train),
                    "discovery": len(data.discovery),
                    "confirmation": len(data.confirmation),
                    "monitoring": len(data.monitor),
                },
                "ablated_features": data.removed_features,
                "pairs": [
                    _replay_pair(
                        data, X, baseline, ablation, "logistic_feature_ablation", dataset_seed
                    ),
                    _replay_pair(
                        data, X, baseline, boosted, "hist_gradient_boosting", dataset_seed
                    ),
                ],
            }
        )
    return {"seed": seed, "cases": cases}
