# Reference run: ModelDiff-ML v0.5.0

Seed 20261130. See the [protocol](README.md) and the machine-readable outputs generated
by the runner for all budgets, scenarios, and uncertainty intervals.

## The main result: a rare slice can be too expensive to adjudicate

The table shows correct blocks out of 2,000 streams for a 12 percentage-point accuracy
drop inside the slice and a four-point improvement outside it. The tolerance is two
points. Slice gates made zero false passes in these scenarios; a stream that did not
block remained undecided.

| Slice prevalence and total budget | v0.5.0 slice gate | Normal-mixture slice gate |
| --- | ---: | ---: |
| 20% at 25,000 labels | 1,814 / 2,000 | 2,000 / 2,000 |
| 2% at 25,000 labels | 0 / 2,000 | 168 / 2,000 |
| 2% at 100,000 labels | 1 / 2,000 | 1,995 / 2,000 |

The average candidate still improved overall in both cells. By 100,000 labels the
global-only gate passed all 2,000 streams in each cell: it answered a different question.
The figure produced by the runner shows where these curves diverge and where fixed-horizon
and repeated fixed-time baselines land.

At the exact tolerance in the high-discordance common slice, the repeatedly inspected
fixed-time comparator incorrectly blocked 119 of 2,000 streams (5.95%; Wilson 95% interval
5.00–7.07%, rounded). The fixed-horizon comparator blocked 8 (0.40%), the normal mixture
blocked 34 (1.70%), and the v0.5.0 slice gate blocked none but also made no decisions in
this cell. The stress test illustrates the tradeoff; the simulation interval does not by
itself establish that the false-block probability exceeds 5%.

## Discovery: replication depended much more on prevalence than resampling

For a 12-point effect at 20% prevalence, both searches independently replicated a matching
rule in all 60 trials. At 2% prevalence, single-pass and stability search nominated the
planted slice in 20 and 22 trials, respectively, but replicated it in just 3 and 2. For the
five-point common effect, the corresponding replicated counts were 8 and 10. These runs
do not show a clear replication advantage for stability selection. Neither method
confirmed any regression in the simulated global-null cells; 60 trials per cell is too
small to pin down a low false-confirmation rate.

## Historical replay: useful discoveries, unresolved release decisions

| Dataset / update | Replay rows | Overall loss change | Saved checks | v0.5.0 slice gate | Mixture slice gate |
| --- | ---: | ---: | ---: | --- | --- |
| Adult / feature ablation | 4,947 | +1.96 pp | 5 | Undecided | Undecided |
| Adult / boosted trees | 4,947 | −2.89 pp | 0 | No checks | No checks |
| Bank Marketing / feature ablation | 11,299 | +0.81 pp | 3 | Undecided | Blocked at 10,800 |
| Bank Marketing / boosted trees | 11,299 | −0.08 pp | 0 | No checks | No checks |

For example, removing the previous-campaign features on Bank Marketing increased
observed loss by 17.62 points among the 369 replay rows with a successful prior campaign,
even though the aggregate increased by only 0.81 points. Neither of the two empty suites
is evidence of subgroup safety.

The paper-worthy next step is to replicate the prevalence-versus-label-budget result
across additional update types, datasets and confidence sequences. These four historical
comparisons and two levels of simulated prevalence are a starting benchmark, not evidence
that a particular method wins across deployments.
