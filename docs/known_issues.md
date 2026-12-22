# Known estimator issues

## Legacy KSG implementation

The following issues were identified during Jingyuan Chen's Fall 2026 research experiments. Their investigation and resolution status is recorded below.

| Issue | Observed behavior | Status |
|---|---|---|
| History count allocation | Embedding length was subtracted twice, omitting the final embedded observations and potentially causing failures on valid inputs | Corrected; changes numerical estimates |
| Neighbor radius calculation | Marginal counting radii were calculated using only the kth joint-space neighbor rather than all k nearest neighbors | Corrected; changes numerical estimates for k > 1 in tested configurations |
| Repeated observations and exact zeros | Large erroneous estimates persist on mixed-data benchmarks after implementation corrections | Empirical warning implemented; statistical limitation remains; Mesner-Shalizi recommended |
| Marginal zero-distance counting | Target marginal counts excluded all equal-valued observations rather than only the reference observation | Corrected; changes estimates on affected tied inputs |
| Constant series | Nonzero estimates for constant target observations despite zero population TE | Addressed through an explicit zero-TE special case; changes constant-target estimates |
| Extreme numerical magnitudes | Internal distance calculations may overflow despite finite input observations | Mitigated through loss-checked common binary scaling; changes affected extreme-input estimates |
| Large integer observations | Conversion to floating point could collapse distinct integer observations | Corrected through loss-checked integer conversion; changes affected estimates |
| Strong self-predictability without ties | Large negative TE estimates persist despite implementation corrections and zero population TE | Statistical limitation remains; direct CMI estimation will be investigated separately |
| GPU thread bounds | Excess CUDA threads could access arrays outside their valid bounds | Corrected; validated using CUDA simulation |
| Boundary-distance ties | Equidistant candidates at the kth-neighbor boundary can produce different projected radii and TE estimates, even without duplicate observations | Characterized experimentally; existing tie-breaking convention retained |
| Neighbor self-exclusion | Dropping the first returned neighbor could retain the reference observation when duplicate joint points exist | Corrected; no numerical changes in 300 tested configurations |

The Mesner-Shalizi estimator provides an alternative for mixed-data estimation. Its test suite includes known-answer benchmarks, independent neighbor-counting verification, constant series, extreme numerical scaling, integer precision, and near-perfect prediction.

The Mesner-Shalizi tests establish properties of that estimator, not the correctness of the legacy KSG implementation. The KSG-specific corrections and remaining limitations are documented separately below.

Future KSG changes should include reproducible regression tests and independent numerical validation.

### Strong self-predictability without ties

Zero-coupling logistic map experiments returned KSG estimates
between -1.2 and -1.9 nats. An exact-echo benchmark without
ties or coupling returned -3.69 nats, compared with
approximately -0.001 nats from a direct conditional estimator.

A suspected cause is the difference-based estimation of TE
when the target is strongly predictable from its own past.
This explanation requires further investigation.

A direct conditional estimator will be investigated separately
from corrections to the existing KSG implementation.

For each KSG implementation correction, reproducible
before-and-after comparisons will document whether and under
what conditions the correction changes numerical estimates.

An independent zero-coupling logistic-map experiment
was conducted after the count coverage, projected
radius, numerical overflow, integer precision, and
joint-neighborhood self-exclusion corrections.

Each series followed x[t+1] = 4*x[t]*(1-x[t]), with
independent initial conditions sampled uniformly
between 0.1 and 0.9.

The experiment used 10,000 observations, a burn-in
of 500 observations, embedding=1, and random seeds
2026, 2027, and 2028.

Both input series contained only unique observations.

| k | Population TE | KSG median | MS median |
|---|---|---|---|
| 4 | 0 | -4.11571649 | 0.00884813 |
| 16 | 0 | -3.56085987 | 0.00221524 |

All estimates are in nats. MS standardization was disabled.

These results demonstrate that severe negative KSG
estimates can persist after implementation corrections
and in the absence of repeated input observations.

The results support, but do not conclusively establish,
the hypothesis that difference-based mutual-information
estimation is unreliable under strong self-predictability.

Direct conditional mutual information estimation
using Frenzel-Pompe will be investigated as a separate
selectable estimator rather than replacing the existing
KSG estimation method.

### History count allocation correction

The original CPU and GPU implementations allocated target
count arrays of length N - 2e, where N is the original
sample size and e is the embedding length. The embedded
subspaces already contained N - e observations.

The correction processes all N - e embedded observations
consistently. The GPU implementation also includes a
thread bounds check to prevent out-of-bounds accesses.

**Impact on existing estimates:** This correction changes
numerical TE estimates, including at the default embedding
length of 1.

**Pre-correction baseline commit:** `59b093dad0e90c1409d0b8c948f3fa9ca052222d`

A reproducible comparison used independent standard normal
series generated sequentially with
numpy.random.default_rng(2026), each of length 128.
Embedding lengths of 1, 2, 4, 8, and 16 were evaluated
with k values of 1, 4, and 16.

- Configurations with changed estimates: 15/15
- Mean absolute change: 0.012824 nats
- Maximum absolute change: 0.029304 nats
- Both positive and negative changes were observed.

The correction also resolves failures caused by empty
or negatively sized count arrays for otherwise valid inputs.

CPU and simulated GPU estimates agreed within 1e-12 nats
across six test configurations. Physical GPU validation has since passed on an NVIDIA A40. See [hardware validation results](../validation/ksg_gpu_validation.md).

These results establish the numerical impact of the
implementation correction, not the statistical accuracy
of the underlying estimator.

### Projected neighbor-radius correction

The legacy implementation calculated marginal counting radii
using only the kth nearest joint-space neighbor. KSG Algorithm 2
instead requires the maximum projected distance over all k
selected joint-space neighbors.

A shared radius calculation now implements this procedure for
both the CPU and GPU paths. The difference-based TE estimation
method remains unchanged.

**Pre-correction baseline commit:** `392a918`

**Impact on existing estimates:** This correction can change
estimates when k > 1. The tested k = 1 configurations remained
unchanged within numerical tolerance.

A reproducible comparison used independent standard normal
series generated sequentially with numpy.random.default_rng(2026),
each of length 48.

| Embedding | k | Before (nats) | After (nats) |
|---|---|---|---|
| 1 | 1 | -0.078934 | -0.078934 |
| 3 | 1 | 0.039081 | 0.039081 |
| 1 | 4 | 0.116956 | -0.018816 |
| 3 | 4 | -0.191798 | -0.010061 |
| 1 | 8 | 0.175711 | 0.003080 |
| 3 | 8 | -0.043430 | 0.022974 |

- Configurations with changed estimates: 4/6
- Maximum absolute change: 0.181738 nats
- Both positive and negative changes were observed.

Independent brute-force reference tests verify agreement with
KSG Algorithm 2 on the tested configurations without
kth-neighbor boundary ties, within a tolerance of 1e-12 nats.

The optimized CPU counting path also agrees with the independent
reference on these configurations. CPU and simulated GPU estimates
agreed across 24 additional configurations. Physical GPU validation has since passed on an NVIDIA A40. See [hardware validation results](../validation/ksg_gpu_validation.md).

### Boundary-distance ties

Distinct embedded observations may have identical joint-space
distances. This can occur even when the original time series
contain no repeated observations.

When multiple candidates are tied at the kth-neighbor boundary,
different valid selections of k neighbors may produce different
projected marginal radii.

This was observed in the seed-2026 benchmark at embedding=3
and k=4. Different neighbor selections produced TE estimates
of approximately -0.008897 and -0.010061 nats.

The existing neighbor-selection convention has been retained
during the projected-radius correction. Deterministic tie
handling and its numerical implications remain open for
investigation.

Further investigation compared ascending and descending
index-based tie-breaking conventions across ten random seeds
(2026 through 2035), using independent standard normal
series of length 48.

| Embedding | k | XKY boundary ties | XK boundary ties | Affected seeds | Maximum absolute difference |
|---|---|---|---|---|---|
| 1 | 1 | 0 | 0 | 0/10 | 0.00000000 |
| 1 | 4 | 0 | 4 | 3/10 | 0.00163666 |
| 1 | 8 | 0 | 1 | 1/10 | 0.00027910 |
| 3 | 1 | 0 | 3 | 3/10 | 0.01561728 |
| 3 | 4 | 3 | 4 | 3/10 | 0.00365881 |
| 3 | 8 | 2 | 4 | 3/10 | 0.00734624 |

Overall, 13 of 60 configurations produced different
estimates under the two tie-breaking conventions.
The maximum observed difference was 0.01561728 nats.

These results demonstrate sensitivity to boundary-distance
tie handling, rather than an error in either convention.

The existing convention is retained pending further
discussion of reproducibility and deterministic neighbor
selection.

### Extreme numerical magnitude correction

Finite input observations can produce distances exceeding
the representable floating-point range. This can result
in numerical warnings and incorrect TE estimates without
necessarily raising an exception.

The KSG implementation now reuses the loss-checked common
binary scaling procedure introduced for Mesner-Shalizi.
Extreme input series are rescaled together by a power of two
before constructing embedded spaces and KD-trees.

Scaling that cannot be reversed exactly is rejected rather
than silently discarding information. Independent
standardization is not applied.

The legacy and public estimator interfaces share this
correction. The optimized workspace falls back to the
legacy computational path for extreme-magnitude pairs
to avoid mixing differently scaled cached structures.

**Pre-correction baseline commit:** `2622fef`

**Impact on existing estimates:** Ordinary-scale inputs
bypass the new scaling procedure. All six ordinary-scale
benchmark configurations remained unchanged within
1e-12 nats.

A reproducible comparison used two independent uniform
series of length 48, generated sequentially using
numpy.random.default_rng(2026) with bounds -0.875 and
0.875. The first and last target observations were set
to -0.875 and 0.875, respectively.

Embedding lengths of 1 and 3, neighbor counts of 1, 4,
and 8, and binary scaling exponents of -1020, -600,
600, 1020, and 1024 were evaluated.

Before the correction:

- 29 of 30 scaling comparisons preserved the estimate.
- All six configurations scaled by 2**1024 generated
  numerical warnings.
- At embedding=3 and k=8, scaling by 2**1024 changed
  the estimate from 0.003123 to -0.038005 nats.
- Maximum observed absolute discrepancy: 0.041128 nats.

After the correction:

- All 30 scaling comparisons preserved the original
  estimates within 1e-12 nats without numerical
  runtime warnings.
- Lossy common scaling is explicitly rejected.
- Extreme-scale public API and workspace tests pass.
- All 18 extreme-scale CUDA simulator comparisons pass.

Physical GPU validation has since passed on an NVIDIA A40. See [hardware validation results](../validation/ksg_gpu_validation.md).
Large integer precision loss is addressed separately
in the following section.

### Large integer precision correction

The legacy KSG implementation converted integer observations
to floating-point representations without checking whether
the conversion preserved the original values.

For sufficiently large integers, distinct observations could
collapse into identical floating-point values, introducing
artificial ties and incorrect TE estimates.

The implementation now reuses the loss-checked integer
conversion procedure introduced for Mesner-Shalizi. When
direct conversion loses precision, exact integer translation
is attempted before conversion to float64.

Integer ranges that cannot be preserved by this procedure
are explicitly rejected. The conversion is conservative
and does not guarantee support for every potentially
representable integer range or exact floating-point
distance calculation.

The correction applies to the legacy estimator, public
estimator interface, and optimized workspace. Original
input arrays are not modified, and public API provenance
continues to reflect the original observations.

**Pre-correction baseline commit:** `8a685aa`

**Impact on existing estimates:** Ordinary integer inputs
remain unchanged in the tested configurations. Estimates
affected by integer precision loss can change substantially.

A reproducible comparison used two independent integer
series of length 48, sampled sequentially without replacement
from integers 0 through 255 using
numpy.random.default_rng(2026).

The estimator was evaluated with embedding=1 and k=4,
adding an offset of 2**62 to the target, source, or both.

| Input | Before (nats) | After (nats) |
|---|---|---|
| Ordinary | -0.028450 | -0.028450 |
| Target shifted | 2.540338 | -0.028450 |
| Source shifted | 0.000000 | -0.028450 |
| Both shifted | 0.000000 | -0.028450 |

Before the correction, floating-point conversion collapsed
48 distinct shifted observations into a single value.

- Maximum absolute change: 2.568788 nats.
- All 27 integer-specific regression tests pass.
- Positive and negative signed integer offsets are covered.
- Unsigned integer translation is covered.
- Original input preservation is verified.
- Public API data hashes and tie counts are preserved.
- All seven integer CUDA simulator comparisons pass.

Physical GPU validation has since passed on an NVIDIA A40. See [hardware validation results](../validation/ksg_gpu_validation.md).

This correction cannot recover information lost before
the input arrays were supplied to PyIF. It also does not
resolve the statistical limitations of KSG on genuinely
discrete or tied observations.

### Neighbor self-exclusion correction

The original nearest-neighbor selection discarded the
first returned observation, assuming that it was always
the reference observation itself.

In an experiment with six identical joint-space observations
and k=2, the reference observation was not returned first
in five cases and was incorrectly retained in two cases.

The corrected implementation explicitly excludes the
reference observation by index while preserving the
existing selection convention when self is returned first.

**Pre-correction baseline commit:** `6d96f0b`

**Impact on existing estimates:** No numerical changes
were observed in the tested configurations.

Before-and-after comparisons covered five data categories:

- Continuous observations
- Discrete observations
- Constant target
- Constant source
- Both series constant

Ten random seeds (2026 through 2035), embedding lengths
of 1 and 3, and neighbor counts of 1, 4, and 8 were used.

- Total comparisons: 300
- Changed estimates: 0
- Maximum absolute change: 0.0 nats

Six additional regression tests verify explicit
self-exclusion and preservation of projected radii.

This correction does not resolve the statistical
limitations of KSG on tied or discrete observations.

### Marginal zero-distance counting correction

The original target marginal counting implementation
excluded every observation with zero distance from the
reference observation.

The corrected implementation uses inclusive marginal
counts and excludes only the reference observation.
This correction applies to the CPU, GPU, and optimized
sorted counting paths.

The existing minimum-count safeguard is retained.

The sorted counting regression tests now cover all
embedded observations and compare both implementations
against an independent inclusive-counting calculation.

**Pre-correction baseline commit:** `466d983`

**Impact on existing estimates:** Estimates can change
when repeated target values occur within marginal
neighborhoods.

Jingyuan Chen's original Week 6 benchmarks were repeated
using eight seeds, 20,000 observations, embedding=1,
and k=16.

| Benchmark | Population TE | Before | After |
|---|---|---|---|
| Gaussian link | 0.24734812 | 0.25262642 | 0.25262642 |
| 80% zeros, no link | 0 | 0.78160326 | 0.92950582 |
| Echo, no link | 0 | -2.75649836 | -2.75649836 |
| Echo plus gated link | 0.04946962 | -3.47095048 | -3.47095048 |

All values are median estimates in nats.

The zero-heavy benchmark changed by approximately
0.147903 nats. The other three benchmarks remained
unchanged at the reported numerical precision.

The correction does not resolve the statistical
limitations of KSG on mixed data. In the zero-heavy
benchmark, the corrected counting procedure actually
increased the deviation from population TE.

Constant-target estimates also remained unchanged,
indicating a separate degeneracy problem.

Independent counting tests and CUDA simulator tests
pass. Physical GPU validation has since passed on an NVIDIA A40. See [hardware validation results](../validation/ksg_gpu_validation.md).

### Constant-series special case

The difference-based KSG estimator can return large
positive estimates when the target series is constant,
despite the absence of target uncertainty.

For a constant target and a continuously distributed
source, the observed erroneous estimate in the one-lag
case is explained by the difference between the
digamma of the number of other embedded observations
and the digamma of the neighbor count.

Correcting marginal zero-distance counting does not
resolve this degeneracy.

The implementation now explicitly returns zero when
either input series is constant, after performing the
existing input validation and numerical preparation.

This behavior is shared by the legacy interface, public
estimator interface, CPU and GPU backends, and optimized
workspace.

The optional legacy duplicate-data safety check retains
its existing behavior.

**Pre-correction baseline commit:** `1fdc359`

**Impact on existing estimates:** Constant-target
estimates can change substantially. Nonconstant series
do not enter the new special case.

A benchmark used a constant zero-valued target and
a standard normal source with 1,000 observations,
embedding=1, and numpy.random.default_rng(2026).

| k | Before (nats) | After (nats) |
|---|---|---|
| 1 | 7.48246786 | 0.00000000 |
| 4 | 5.64913452 | 0.00000000 |
| 16 | 4.16423886 | 0.00000000 |

Constant-source and jointly constant benchmarks already
returned zero before this correction.

The new behavior is verified across multiple embedding
lengths, neighbor counts, and estimator interfaces.
GPU computation is bypassed for constant inputs.

This special case does not establish the validity of
KSG for general discrete or mixed distributions.
A constant observed sample also does not necessarily
imply a constant underlying population process.

The constant-series shortcut applies only when every
observation in either input series is exactly equal.
Nearly constant series do not enter this special case
and may still produce large erroneous estimates.

In particular, a target that is constant except for
a single observation can produce a large positive KSG
estimate. The shortcut therefore does not address
near-constant or highly concentrated distributions.
Mesner-Shalizi is recommended as an alternative for
such mixed-data inputs.

## Combined impact of KSG corrections

The original implementation at commit `59b093d`
was compared against the corrected implementation
at commit `ba25384` using separate Git worktrees
and the same Python environment.

Both implementations received identical input series,
neighbor counts, embedding lengths, and CPU settings.

The comparison included:

- 32 Week 6 benchmark configurations
- 6 independent zero-coupling logistic-map configurations
- 9 constant-series configurations

All configurations used embedding=1.

| Benchmark | k | Population TE | Before | After |
|---|---|---|---|---|
| Gaussian link | 16 | 0.24734812 | 0.25593525 | 0.25262642 |
| 80% zeros, no link | 16 | 0 | 0.93629475 | 0.92950582 |
| Echo, no link | 16 | 0 | -2.35144514 | -2.75649836 |
| Echo plus gated link | 16 | 0.04946962 | -3.01853224 | -3.47095048 |
| Logistic null | 4 | 0 | -3.39077577 | -4.11571649 |
| Logistic null | 16 | 0 | -2.63895336 | -3.56085987 |
| Constant target | 1 | 0 | 7.48246786 | 0 |
| Constant target | 4 | 0 | 5.64913452 | 0 |
| Constant target | 16 | 0 | 4.16423886 | 0 |
| Constant source | 1, 4, 16 | 0 | 0 | 0 |
| Both constant | 1, 4, 16 | 0 | 0 | 0 |

Results are in nats. Values are medians across seeds
where multiple seeds were evaluated.

Of the 47 individual comparisons, 41 changed by more
than 1e-12 nats. The maximum absolute change was
7.48246785554133 nats.

The automated test suite increased from 150 to 295
passing tests.

The corrections improve implementation correctness
but do not guarantee improved statistical accuracy.

In particular, the echo and logistic-map benchmarks
produce estimates farther from population TE after
the corrections. These findings demonstrate that
severe estimation errors can persist even after
identified implementation defects are addressed.

### Remaining limitations

- KSG remains unreliable on the tested mixed-data
  and strongly self-predictive processes.
- Boundary-distance tie selection can affect estimates.
- Negative estimates are retained rather than clipped.
- Numerical safeguards have been validated on tested
  configurations, not all possible finite inputs.
- CUDA simulator and physical GPU validation have been completed.
  CPU and GPU estimates agreed exactly across 71 tested configurations
  on an NVIDIA A40. See [hardware validation results](../validation/ksg_gpu_validation.md).

Mesner-Shalizi remains available as a separate estimator.
Frenzel-Pompe direct conditional mutual information
estimation will be investigated separately.

The existing difference-based KSG estimation method
has not been replaced.

## KSG tie-warning diagnostic

An empirical warning criterion is now applied to KSG
estimation using the share and concentration of tied
observations, the requested neighbor count, and
consecutive target repetitions.

This diagnostic does not change numerical estimates or
resolve the statistical limitations of the KSG method.

The experimental development, thresholds, results,
and limitations are documented in
[KSG tie sensitivity experiments](../validation/ksg_tie_experiments.md).