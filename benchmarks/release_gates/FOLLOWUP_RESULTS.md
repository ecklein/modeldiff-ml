# Paper evidence memo: from regression slices to release gates

Reference run: published `modeldiff-ml==0.5.0`, seed 271828, 40 simulation cells
and 2,000 matched streams per cell; 48 historical model-update replays plus 12
unchanged-model controls. See the [protocol and reproduction command](FOLLOWUP.md).

## Rare slices remain expensive; the best bound depends on discordance

Correct block rates for a 12-point accuracy drop, a 2-point tolerance, and
different numbers of total fresh labels. Discordance is how often the two models
predict different binary labels inside the focal slice.

| Focal prevalence / discordance / budget | v0.5.0 | Normal mixture | Empirical Bernstein | Multinomial mixture |
| --- | ---: | ---: | ---: | ---: |
| 2% / 26% / 25k, one check | 0.00% | 6.55% | 84.75% | 67.05% |
| 2% / 26% / 25k, five overlapping checks | 0.00% | 0.65% | 64.70% | 52.60% |
| 2% / 80% / 25k, one check | 0.00% | 28.10% | 19.40% | 8.55% |
| 0.5% / 26% / 100k, one check | 0.00% | 6.85% | 85.45% | 68.40% |
| 0.5% / 80% / 100k, one check | 0.00% | 28.75% | 20.05% | 8.15% |

The 2%/26% single-check cell at 25k corresponds to about 500 slice observations.
Empirical Bernstein blocked 1,695 of 2,000 streams (95% Wilson interval
83.11–86.26%, rounded), gaining 1,695 correct blocks and losing none relative
to v0.5.0 on the same paths. No method uniformly dominated: under 80%
discordance the normal mixture beat both added comparators in these rare-slice
scenarios. These are comparisons of fixed tuning rules, not of optimally tuned
method families.

The largest simulated benefit was in **blocking strong regressions**, not in
approving nominally safe releases. At 2% prevalence and 26% discordance,
empirical Bernstein correctly blocked only 20.50% of the five-point drops by
100k labels (7.60% in the overlapping suite), and correctly approved only
46.45% of safe single-check streams with a two-point improvement (24.15%
with five overlapping checks).

At 100k labels, the largest observed wrong-decision counts in any of the 40
cells were 0 for v0.5.0, 11 for normal mixture, 16 for empirical Bernstein,
and 3 for multinomial mixture, out of 2,000 trials per cell. The repeated
fixed-time diagnostic had up to 56 wrong decisions, versus up to 2 for
the one-look fixed-horizon baseline. These empirical counts depend on the
chosen data and look schedule; they are not tests of validity or simultaneous
upper bounds on the worst-case error.

## A better bound did not make most frozen-slice replays actionable

The ablation used for slice discovery yielded nonempty suites in nine of
12 dataset/split combinations. All three Online Shoppers suites were empty.
Among the nine nonempty ablation replays, v0.5.0 blocked three (all on MAGIC),
the normal mixture six, empirical Bernstein nine, and the multinomial mixture
eight. The three Bank Marketing ablations increased aggregate loss by 0.62–0.87
points but the worst saved slice in each replay increased loss by 27.13–28.96
points. The v0.5.0 slice gate stayed undecided on all three.

For the **27 other updates with nonempty frozen suites**, no method blocked an
update; empirical Bernstein approved one and the multinomial mixture approved
two. None of the sequential gates could certify even the nine unchanged-model
controls with nonempty suites at the available budgets. The historical results
separate a lack of evidence from a pass, and failure to discover a slice from
failure to adjudicate a discovered one. They do not estimate real-world error
or prove those model updates safe. Seeds, pairs and controls share data.

## Candidate abstract framing

Model updates can improve aggregate accuracy while degrading specific
subpopulations. We evaluate an open-source workflow that discovers interpretable
regression slices, confirms them on held-out labels and freezes them as release
checks. Matched simulations show that the label cost of anytime-valid decisions
depends jointly on slice prevalence, baseline–candidate discordance, and the
number of checks. Variance-adaptive or multinomial methods substantially improve
some rare-slice decisions, but gains do not generalize to every discordance
regime or to most frozen-suite historical replays. Reporting undecided and
no-check outcomes is essential to evaluating the usefulness of a release gate.

For the paper, present this as an empirical benchmark of an end-to-end workflow,
not a new confidence-sequence theorem or a universal win for one method.
The main limitations are the zero-one loss target, idealized independent
simulation, reused historical source data across splits, a single training
baseline family, and the lack of prospective or drifted production streams.
An independently collected or chronological replay would be the strongest
next robustness check. Faster inference cannot protect a slice that the
discovery step never saved.
