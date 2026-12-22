
from dataclasses import dataclass

import warnings

import numpy as np


@dataclass(frozen=True)
class PreparedTarget:
    xk: np.ndarray
    k: np.ndarray
    embedding: int


@dataclass(frozen=True)
class PreparedSource:
    lag: np.ndarray
    embedding: int


def prepare_target(target, embedding=1):
    """Prepare target-only spaces for the legacy KSG estimator."""
    target = np.asarray(target)

    if target.ndim != 1:
        raise ValueError("target must be one-dimensional")

    if type(embedding) is not int or not 1 <= embedding < len(target):
        raise ValueError("embedding must be between 1 and len(target)-1")

    n = len(target) - embedding

    xk = np.empty((n, embedding + 1), dtype=np.float64)

    for i in range(embedding + 1):
        j = embedding - i
        xk[:, i] = target[j:j + n]

    k = np.ascontiguousarray(xk[:, 1:])

    return PreparedTarget(xk=xk, k=k, embedding=embedding)


def prepare_source(source, embedding=1):
    """Prepare the source lag aligned with target history."""
    source = np.asarray(source)

    if source.ndim != 1:
        raise ValueError("source must be one-dimensional")

    if type(embedding) is not int or not 1 <= embedding < len(source):
        raise ValueError("embedding must be between 1 and len(source)-1")

    lag = np.array(
        source[embedding - 1:-1],
        dtype=np.float64,
        copy=True
    )

    return PreparedSource(lag=lag, embedding=embedding)


def combine_spaces(target, source):
    """Combine prepared series into the four legacy KSG spaces."""
    if target.embedding != source.embedding:
        raise ValueError("Embedding settings must match")

    if len(target.xk) != len(source.lag):
        raise ValueError("Prepared series must have matching lengths")

    xky = np.column_stack((target.xk, source.lag))
    ky = np.column_stack((target.k, source.lag))

    return xky, ky, target.xk, target.k, len(target.xk)


def count_tied_observations(values):
    """Count observations belonging to repeated-value groups."""
    arr = np.asarray(values)

    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]

    if arr.ndim != 1:
        raise ValueError("Expected a one-dimensional series")

    _, counts = np.unique(arr, return_counts=True)

    return int(np.sum(counts[counts > 1]))

class KSGTieWarning(UserWarning):
    """Warn about potential KSG unreliability on tied data."""


@dataclass(frozen=True)
class KSGTieStatistics:
    """Exact-tie diagnostics for one input series."""

    n_observations: int
    tied_count: int
    largest_group: int
    adjacent_fraction: float

    @property
    def tie_fraction(self):
        return self.tied_count / self.n_observations

    def concentration_score(self, k):
        return float(
            self.tie_fraction
            * np.log1p((self.largest_group - 1) / k)
        )


def ksg_tie_statistics(values):
    """Calculate statistics for a validated nonempty series."""

    _, counts = np.unique(values, return_counts=True)

    return KSGTieStatistics(
        n_observations=len(values),
        tied_count=int(np.sum(counts[counts > 1])),
        largest_group=int(counts.max()),
        adjacent_fraction=float(
            np.mean(values[1:] == values[:-1])
        ),
    )


def warn_ksg_ties(source_stats, target_stats, k):
    """Apply the empirical KSG tie-warning heuristic."""

    source_score = source_stats.concentration_score(k)
    target_score = target_stats.concentration_score(k)

    reasons = []

    if source_score >= 0.13:
        reasons.append(
            f"source concentration score={source_score:.4f}"
        )

    if target_score >= 0.13:
        reasons.append(
            f"target concentration score={target_score:.4f}"
        )

    if target_stats.adjacent_fraction >= 0.009:
        reasons.append(
            "adjacent target tie fraction="
            f"{target_stats.adjacent_fraction:.2%}"
        )

    if reasons:
        warnings.warn(
            "KSG estimates may be unreliable with repeated "
            "or stale observations "
            f"(k={k}; {'; '.join(reasons)}). "
            "Consider the Mesner-Shalizi estimator "
            "(estimator='ms').",
            KSGTieWarning,
            stacklevel=3,
        )

def ksg_needs_scaling(X, Y):
    """Identify extreme magnitudes requiring common scaling."""

    if not all(
        values.dtype.kind in "iuf"
        for values in (X, Y)
    ):
        return False

    maximum = max(
        abs(float(X.min())),
        abs(float(X.max())),
        abs(float(Y.min())),
        abs(float(Y.max())),
    )

    return maximum != 0 and (
        maximum > 2.0**400
        or maximum < 2.0**-400
    )
