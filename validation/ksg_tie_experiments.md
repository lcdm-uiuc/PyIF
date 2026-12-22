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