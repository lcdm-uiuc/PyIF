# KSG tie sensitivity experiments

## Pilot experiment

- Sample size: 5,000
- Random seeds: 0–9
- Neighbor counts: 1, 4, 16
- Estimator revision: 9aed45d
- Total estimates: 2,700
- Results: results/ksg_ties_pilot.csv

The recorded working-tree status was dirty because the
benchmark output files were untracked.

## Independent validation

- IID sample sizes: 1,000 and 10,000
- Stationary AR(1) sample size: 5,000
- AR coefficient: 0.5
- Neighbor counts: 1, 2, 4, 8, 16
- IID seeds: 1000–1004 and 2000–2004
- AR seeds: 3000–3004
- Total estimates: 6,750

Results:
- results/ksg_ties_iid_1000.csv
- results/ksg_ties_iid_10000.csv
- results/ksg_ties_ar_5000.csv

The results record Git revision 95ef034 with a dirty
working tree because the benchmark extensions had not
yet been committed. No estimator implementation changes
appear in the subsequent working-tree inspection.

The extended benchmark was subsequently preserved in
commit ee282b0ede4a4310ace7b888587f21eedfa770c9.

All experiments use independent source and target
processes, with population transfer entropy equal to zero.

## Stress validation

- Sample size: 5,000
- Random seeds: 4000–4009
- Neighbor counts: 1, 4, 8, 16
- Benchmark revision: 659e048
- Working tree: clean
- Total estimates: 2,400
- Results: results/ksg_tie_stress.csv

Stress cases include independent integer and binary
observations, exactly and nearly constant series,
additional stale-run lengths, and binary symmetric
channels with analytically known nonzero transfer entropy.

## Proposed warning criterion

For each input series, define:

- p: fraction of observations belonging to repeated-value groups.
- m: multiplicity of the most frequent observed value.
- k: requested number of nearest neighbors.

The concentration score is:

    C = p * log(1 + (m - 1) / k)

A KSG warning is issued if any of the following holds:

- Source concentration score >= 0.13.
- Target concentration score >= 0.13.
- Fraction of consecutive equal-valued target observation
  pairs >= 0.009.

Exact-constant special cases are excluded because the
estimation shortcut returns zero.

The diagnostic applies to the legacy interface, the public
KSG estimator interface, and the optimized CPU workspace.
Warnings do not change the underlying numerical calculation.

## Experimental evaluation

Across all experiments, 11,850 estimates were obtained
from 1,860 distinct configurations.

For independent nonconstant processes, a configuration
was classified as problematic when the absolute mean
paired change relative to its untied baseline was at
least 0.05 nats.

For coupled binary processes, the criterion was applied
to the absolute difference between the mean estimate
and analytical population transfer entropy. Exactly
constant configurations were assessed using the
zero-TE shortcut rather than the paired-change criterion.

The 0.05-nat cutoff is an experimental screening threshold,
not a universal definition of acceptable estimation error.

The initial target-focused criterion detected 242 of 252
problematic configurations in independent validation.

Subsequent stress testing identified additional failures
on discrete source-only inputs, motivating the inclusion
of the source concentration score.

The final empirical criterion produced the following
combined descriptive results:

| Experiment | Problematic detected | Other configurations flagged |
|---|---:|---:|
| Gaussian pilot | 54/54 | 60 |
| IID, N = 1,000 | 79/79 | 88 |
| IID, N = 10,000 | 91/91 | 102 |
| AR, N = 5,000 | 82/82 | 98 |
| Targeted stress validation | 54/54 | 70 |
| Total | 360/360 | 418 |

The final thresholds and source/target conditions were
refined using these experiments. Their combined detection
rate is therefore descriptive, not an independent estimate
of generalization performance.

## Limitations

The warning prioritizes sensitivity over specificity.
It may flag configurations where the observed estimation
error is small.

The absence of a warning does not establish KSG validity.
The diagnostic does not identify every form of boundary
distance tie, strong self-predictability, insufficient
sampling, or finite-sample estimation bias.

The experimental evidence primarily concerns history
length one. Larger embeddings and other generating
processes may require further investigation.