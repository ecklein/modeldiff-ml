# From regression slices to release gates

This benchmark asks which subgroup regressions survive discovery and independent replication,
and how many fresh labels release gates need to make a correct decision. It targets the
published `modeldiff-ml==0.5.0` release, corresponding to source commit
`f55e0338e7fd1151c68b315d01119a722b72ab1b`. The benchmark does not change the package's
monitoring implementation.

## Reproduce

From the repository root, using Python 3.14 (the reference run used 3.14.7):

```sh
python3.14 -m venv .venv-benchmark
.venv-benchmark/bin/python -m pip install -r benchmarks/release_gates/requirements.txt
LOKY_MAX_CPU_COUNT=1 .venv-benchmark/bin/python -m benchmarks.release_gates --download
```

Use `--study gates`, `--study discovery`, or `--study replay` to run a part separately.
`--quick` is a smoke run, not the reference experiment; pass an alternate `--output` so it
doesn't replace full results. `--data-dir` points at either an existing cache or a destination
for the two UCI archives. The runner checks their SHA-256 hashes before parsing them. Neither
raw datasets nor row-level predictions are included in the outputs.

The runner writes aggregate `gates.json`, `discovery.json`, `replay.json`, and the
`label-budget.png` and `label-budget.svg` figures under `benchmarks/release_gates/output/`.
The [reference run notes](RESULTS.md) summarize the default-seed results. With the repository's
dev dependencies installed, run the benchmark checks with:

```sh
python -m pytest tests benchmarks/release_gates/test_benchmark.py
```

The [paper follow-up](FOLLOWUP.md) adds two confidence-sequence comparators and frozen-suite
replays across four datasets. It writes to a separate output directory.

## Design

All experiments use the candidate-minus-baseline paired zero-one loss delta in `[-1, 1]`;
a positive delta is a drop in accuracy. The gate tolerance is +2 percentage points, with at
least 30 matching rows per check. The primary seed is 20261130, with separate seeds for each
study. This first benchmark is exploratory, not a preregistered evaluation.

### Discovery and replication

Each of six synthetic cells has 60 independently simulated trials. A conjunction of two
categorical predicates defines the planted slice (2% or 20% prevalence). Mean slice deltas
are 0, +5, or +12 points. Under the null the whole population has mean delta zero; otherwise
the complement improves by four points. Rows comprise 2,400 for discovery, 2,400 for first
confirmation, and 4,800 independently sampled for replication. The same data and search
configuration are used by single-pass and stability discovery, although stability selection
does 12 subsamples and therefore uses more computation.

A planted slice is recovered if any reported rule has membership Jaccard similarity of at
least 0.5 to it on the replication features. Raw nomination is measured before looking at
confirmation labels. The first confirmation uses v0.5.0's significance flag. The second uses
one-sided exact paired tests with Holm adjustment across the confirmed rules for each method
and trial. Counts refer to rules or trials as labeled; multiple overlapping rules may be
reported per trial. A replicated positive delta is not necessarily larger than the gate
tolerance.

### Labels to decision

Each of ten synthetic cells has 2,000 independent streams, with 2% or 20% slice prevalence.
The slice mean is −2, +2 (boundary), +5, or +12 points; a fifth scenario uses the boundary
with 95% prediction discordance as a peeking stress test. Ordinary discordance is 26% and
the complement mean is −4 points. Each synthetic stream is shared by all methods. The gate
receives a fixed, oracle-known slice to isolate monitoring power from search error; the
replay below exercises the two stages together.

| Method | Target and decision rule |
| --- | --- |
| Global v0.5.0 | Population mean with the same time-uniform bound as v0.5.0 |
| Fixed horizon | Slice mean with a fixed-time Hoeffding interval, at the stated budget only |
| Repeated fixed-time | Same fixed-time interval, inspected every 100 labels; first decision wins |
| Slice v0.5.0 | Slice mean with the release's time-uniform Hoeffding interval and alpha spending |
| Normal mixture | Slice mean with the two-sided normal-mixture boundary and fixed tuning parameter |

The mixture comparator uses [Howard et al., Eq. 14](https://arxiv.org/abs/1810.08240) with
`V_n = n` and `rho = 64`; it is not part of ModelDiff-ML v0.5.0. The nominal coverage level
is 95%: per look for the fixed-time methods and across looks for confidence sequences.
Pass if the upper bound is at or below tolerance, fail if the lower bound is above it, and
otherwise stay undecided. Sequential methods are inspected every 100 total labels and stop
on the first decision; the fixed-horizon result at each budget represents a separate
precommitted horizon. Budgets range from 1,000 to 100,000 **total labels**, not slice labels.
The reported rates count all trials, including undecided runs in the denominator. JSON
includes Wilson intervals for correct and wrong decisions, censored mean label usage, and
the median labels among decided runs only.

A global-gate decision is scored against the slice safety target. A “false pass” there
means a population-level pass missed a harmful subgroup, not failure of coverage for the
population mean. The vectorized v0.5.0 rule is checked against the package across synthetic
test paths and at every look of the public-data replays.

### Public-data replay

Use [Adult](https://doi.org/10.24432/C5XW20) (Becker and Kohavi) and
[Bank Marketing](https://doi.org/10.24432/C5K306) (Moro, Rita, and Cortez). For each, train a
full logistic baseline, a logistic candidate missing selected features, and a histogram
gradient-boosted candidate. Record both model comparisons. Preprocessing is fitted on
training rows only. Remove exact duplicates based on the retained predictors before
partitioning; omit Adult's sampling weight and the Bank call duration measured after a
call begins. Use Adult's supplied train/test split and a seeded split for Bank, then use
disjoint discovery, confirmation, and monitoring rows. Export only the significant stable
regressions before running the remaining labels through the saved suite.

Suite gates split alpha equally across checks, block if any check fails, and pass only if
all pass at the same look. An empty suite returns `no_checks`. The replays use historical
rows in seeded order, not independent live replications; they illustrate behavior rather
than estimate real-world error rates or prove validity under dependency or drift. Reusing a
check definition is not reusing evaluation rows, and v0.5.0's time-uniform guarantee is for
a fixed suite and model pair under the documented sampling assumptions.
