# CLAUDE.md

ModelDiff-ML compares a baseline and a candidate model observation by observation, finds readable
regions where behavior changed, and validates them on held-out data. Regions can be saved as release
checks and evaluated once or monitored over time. It is published to PyPI as `modeldiff-ml` and
imported as `modeldiff`. `README.md` is the authoritative description of user-facing behavior.

## Commands

The project uses a uv-managed `.venv` (it has no `pip`; use `uv pip install -e '.[dev]'` to set up).

```bash
.venv/bin/python -m pytest                                      # full suite with coverage, ~1s
.venv/bin/python -m pytest --no-cov tests/test_checks.py -k NAME  # focused run
.venv/bin/ruff check .
.venv/bin/mypy src                                              # strict mode
```

- Run all three before finishing a change. CI runs them on Python 3.11 and
  3.14 for pull requests and pushes to `main`.
- `ruff format` is not enforced and some files don't conform. Don't reformat files wholesale in an
  unrelated change.
- `examples/classification_example.py` rewrites the tracked `examples/classification_report.html`.

## Architecture

`compare()` only turns models into predictions; `compare_predictions()` in `api.py` is the pipeline:

1. `utils.validate_inputs` normalizes inputs (feature names become strings, the index is reset).
2. `metrics.base.observation_losses` computes per-row losses.
3. `splitting.make_split` separates discovery rows from validation rows.
4. `analysis.regions.discover_regions` runs a beam search on discovery rows only, once for
   regressions and once for improvements.
5. `api._validate_regions` applies the regions unchanged to validation rows, with bootstrap CIs and
   sign-flip p-values. Benjamini-Hochberg then runs jointly over both directions.
6. `result.py` holds the report objects; rendering lives in `reporting/`.

The other three workflows build on that:

- `stability.py`: repeats discovery on subsamples of the discovery rows, clusters regions by Jaccard
  overlap, and validates the survivors once. Optionally triages them against a known `CheckSuite`.
- `checks.py`: `SavedCheck`/`CheckSuite` plus `evaluate_checks`, a one-shot gate with `observed` or
  `confidence` (bootstrap) decisions.
- `sequential.py`: `CheckMonitor`, a resumable gate using time-uniform confidence sequences:
  Hoeffding (default), normal mixture or empirical Bernstein. The math is in
  `statistics/confidence_sequences.py`. It stores only sums and counts, never rows.

`cli.py` exposes these as `compare`, `stability`, `check` and `monitor`.

Some underscore-prefixed helpers are shared across modules: `stability` uses `api._validate_regions`,
`sequential` uses several from `checks`, and the benchmarks use `stability._stable_candidates`.
Search for callers before changing one.

## Invariants

- **Sign:** delta = candidate loss - baseline loss, so positive always means the candidate is worse.
- **Validation rows never influence discovery**, including thresholds, resampling and clustering.
  Group and time structure must be respected in resampling as well as in the outer split.
- **Groups are the unit of evidence:** with a group split, or `groups=` in `evaluate_checks`,
  bootstrap and sign-flip inference resample whole groups. `CheckMonitor` has no group support.
- **RMSE:** only the overall metric is square-rooted. Regions, checks and tolerances use mean squared
  error.
- **Missing values never match a condition**, including `!=`. `Condition.apply` must also handle
  pandas nullable dtypes, which was the v0.5.1 bug.
- **Checks never pass silently:** too little support gives `insufficient_data` and an empty suite
  gives `no_checks`. A delta equal to the tolerance passes.
- **Determinism:** randomness flows from `random_state` through `np.random.default_rng`, and sorts
  have explicit tie-breaks. Changing the order of RNG draws changes users' results for a fixed seed.
- **Monitor updates are atomic and chunk-invariant:** validate the whole batch before touching the
  accumulators. Regression metrics require explicit `loss_delta_bounds`.
- **Sequential validity:** any new interval method must stay valid at every look, not only at a fixed
  sample size. Tuning constants must not change under saved monitor state, and each empirical
  Bernstein weight may use only earlier rows.

## Serialized formats

- Comparison reports, stability reports, check suites, check results, monitor state and monitor
  results each have their own `schema_version`. Bump only the one that changes, and keep 1.0 check
  suites and 1.0 monitor state loadable.
- Check IDs hash the task, metric and conditions, and the monitor fingerprint hashes the whole suite
  dict. Changing `Condition.to_dict` or `CheckSuite.to_dict` breaks saved IDs or existing monitor
  state.
- Output is strict JSON: non-finite numbers become `null`. Reports contain no raw rows or sample IDs.
- CLI exit codes for `check` and `monitor`: 0 pass, 1 any other valid outcome, 2 invalid input.
  Requested report files are written before returning 1.

## Conventions

- Runtime dependencies are NumPy, pandas and SciPy only. scikit-learn is dev-only; the adapter
  duck-types estimators.
- Python 3.11+, 100-character lines, `from __future__ import annotations`, frozen dataclasses for
  configs and results, `ValueError` with a specific message for bad input.
- New public API is exported in `src/modeldiff/__init__.py` (`__all__`) and documented in `README.md`.
- Tests use synthetic data with planted regions; use the `fast_config` fixture to keep them quick.

## Releasing

Bump the version in both `pyproject.toml` and `src/modeldiff/__init__.py`. Pushing a `v*` tag
runs the CI checks and publishes to PyPI if they pass.

## Benchmarks

`benchmarks/release_gates/` studies how many labels the release gates need. It is not part of the
installed package, and pytest does not collect it by default. Its `README.md` and `FOLLOWUP.md`
describe the study designs; `RESULTS.md` and `FOLLOWUP_RESULTS.md` record the findings.

- Initial study: `python -m benchmarks.release_gates --study {all,gates,discovery,replay}`.
- Follow-up study: `python -m benchmarks.release_gates.followup --study {all,simulation,replay}`.
- Both accept `--quick` for a smoke run and `--download` to fetch the public UCI datasets.
- Both refuse to run unless `modeldiff.__version__` is `0.5.0`, because the published numbers describe
  that release. To run them from a newer checkout, extract the tag outside the repo
  (`git archive v0.5.0 src | tar -x -C DIR`) and set `PYTHONPATH=DIR/src`.
- `output/` and `data/` are gitignored, so saved results exist only locally. Full runs overwrite
  `output/`: pass `--output` elsewhere when checking a change. The simulations are seeded and should
  match the saved JSON exactly.
- `requirements.txt` pins the reference environment. matplotlib is not in the `dev` extra.
- Tests: `python -m pytest benchmarks/release_gates/test_benchmark.py` and `test_followup.py`.
- The benchmark's comparators are separate from the package's methods. In particular, its empirical
  Bernstein updates once per batch, while the shipped one updates per row. The multinomial mixture is
  not shipped.
