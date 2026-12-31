# Follow-up study: label efficiency and frozen-suite reuse

This study extends the [initial v0.5.0 benchmark](README.md) without changing the
published package. It asks whether the rare-slice result survives higher discordance,
five correlated checks, different update types, and a second pair of anytime-valid
comparators. The simulations measure decision error and power against known means;
the historical replays are descriptive evidence about operational feasibility.

## Reproduce

Use the benchmark's [pinned environment](requirements.txt) and run from the repository root:

```sh
LOKY_MAX_CPU_COUNT=1 .venv-benchmark/bin/python -m benchmarks.release_gates.followup --download
```

Use `--study simulation` or `--study replay` to run either part separately. Use
`--quick --output /tmp/modeldiff-followup-smoke` for a smoke run. Set `--data-dir` to an
existing archive cache if desired; SHA-256 is checked for all four downloaded archives.
The default output directory is `benchmarks/release_gates/output/followup/`. It contains
`simulation.json`, `replay.json`, and the publication-style `rare-slice-power.png` and
`rare-slice-power.svg`. Only aggregate outcomes and slice definitions are written, not
row-level data or predictions. See the [paper evidence memo](FOLLOWUP_RESULTS.md).

With the repository dev dependencies installed:

```sh
python -m pytest tests benchmarks/release_gates/test_benchmark.py \
  benchmarks/release_gates/test_followup.py
```

## Experiment A: matched simulation

The release target is paired zero-one candidate-minus-baseline loss, with delta values
−1, 0, +1. The check tolerates an increase of two percentage points and requires at
least 30 matching observations. Each baseline and alternative receives exactly the same
2,000 streams per cell (seed 271828). Simulated increments are drawn as multinomial
counts, equivalent in law to drawing the constituent i.i.d. rows. The three paired
outcomes have probabilities `(d−μ)/2, 1−d, (d+μ)/2`, where `d` is
baseline/candidate disagreement and `μ` is the expected paired loss delta.

- Thirty one-check cells cross prevalences 0.5%, 2%, and 20%; discordance 26% and 80%;
  and slice means −2, +2, +2.5, +5, and +12 percentage points.
- Ten five-check cells fix the focal prevalence at 2%, using the same discordance
  and mean grid. Four overlapping supersets include the focal slice and rotating pairs
  of equally likely outside strata. The outside mean is −4 points, so these four
  supersets are safe in all five-check settings. Each check receives alpha divided
  by the number of checks, even though the checks are correlated.
- First looks are every 100 total labels through 1,000, then every 250 up to 100,000.
  All sequential methods stop at the first suite verdict, regardless of whether it is
  right. A suite fails when any check fails and passes only if all checks pass at the
  same look. A fixed-horizon comparator takes exactly one look at its budget.
- The seven reported budgets are 1k, 2.5k, 5k, 10k, 25k, 50k, and 100k total labels.
  Trial counts distinguish correct decisions, false passes, false blocks, and undecided
  cases. Wilson intervals in the JSON are per cell, not simultaneous across the grid;
  paired gains and losses compare each method with v0.5.0 on the same trials.

### Methods

The four sequential methods use confidence level 95% before suite correction. The
released Hoeffding alpha-spending method and the two-sided normal mixture with
`rho = 64` are unchanged from the initial benchmark. The other two comparators are:

1. **Batch-predictable empirical Bernstein.** Apply [Waudby-Smith and Ramdas,
   Theorem 2](https://arxiv.org/abs/2010.09686) to `X = (delta + 1)/2`. Before each
   batch, compute a regularized mean and variance from earlier matching rows; hold
   the mean predictor and weight constant for the entire batch. If `n` is prior
   support, the plug-in weight is capped at 0.5 and otherwise equals
   `sqrt(2 log(2/alpha) / (variance * (n+1) * log(n+2)))`. This is a predictable
   batch adaptation, not the paper's row-wise default. Category counts suffice
   for the weighted sum and the squared-residual penalty. The method is not
   invariant to a different batch schedule, so the schedule is fixed for every comparison.
2. **Multinomial mixture.** Use the
   [Lindon–Malek likelihood confidence region](https://arxiv.org/abs/2011.03567)
   on the three paired accuracy categories with a fixed symmetric
   Dirichlet(1/2, 1/2, 1/2) mixture. At every look, the ratio of the integrated
   likelihood to the likelihood at the true category probabilities is a
   nonnegative martingale (a supermartingale if some true probabilities are zero).
   The region containing probabilities whose ratio is below the threshold at
   that look is therefore a confidence sequence by Ville's inequality.
   The implementation directly asks whether this region lies to one side of the
   tolerance. It maximizes the likelihood on the boundary
   `p(+1) − p(−1) = tolerance` and compares that likelihood with the mixture.
   Concavity and the side containing the unconstrained maximum determine the verdict.
   This is a specialization of prior theory, not a new inferential guarantee.

The fixed-horizon and repeatedly inspected baselines use the same pointwise Hoeffding
interval. Repeated inspection is a diagnostic comparator, not an anytime-valid rule.
The simulations do not establish error control; the assumptions and cited results do.

## Experiment B: replay frozen suites

Use three seeded splits of each of [Adult](https://doi.org/10.24432/C5XW20),
[Bank Marketing](https://doi.org/10.24432/C5K306),
[MAGIC Gamma Telescope](https://doi.org/10.24432/C52C8B), and
[Online Shoppers](https://doi.org/10.24432/C5F88Q). MAGIC is a public physics
simulation; accuracy here is a benchmark metric, not a recommendation for the
telescope's unequal error costs. Exact predictor duplicates are removed before
splitting. The benchmark excludes Adult's sampling weight, Bank call duration, and
Online Shoppers' transaction-adjacent PageValues. Adult retains its official training
split; the other datasets are partitioned 50% training, 12.5% discovery, 12.5%
confirmation, and 25% monitoring, up to integer rounding. Adult uses 4,000 rows each
for discovery and confirmation, and the remainder of its deduplicated test set
for monitoring. Transformations and models are fitted only on training rows.

Within each split, compare a logistic baseline with a logistic model missing specified
features and freeze the significant stability-selected slices from the confirmation set.
Reuse those rules and the same tolerance against four update types: the ablation
that motivated the suite, a switch to histogram gradient boosting, raising the baseline
decision threshold from 0.50 to 0.60, and retraining logistic regression on a random
25% subsample of its training rows. Also evaluate unchanged baseline predictions as
a negative control. Each comparison gets a fresh monitor and shares the untouched
monitoring rows with the other candidates in its split. The runner checks the
vectorized v0.5.0 verdicts against the released `CheckMonitor` at every look.

This is **48 update replays plus 12 identity controls**, not 60 independent
experiments. Splits and model pairs share source data, no row is replayed twice
within a monitor, and no suite is reselected for a transfer update. The historical
rows are not a simulation of dependent production traffic, and the per-check guarantees
do not compose across retrained models, resets, or adaptive release attempts without
additional design. A missing or undecided suite is not evidence of safety.
