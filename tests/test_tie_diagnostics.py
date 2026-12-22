import numpy as np
import pytest

from PyIF import estimate_te
from PyIF.config import KSGConfig, MSConfig


@pytest.mark.parametrize("estimator,config,column_input", [
    ("ksg", KSGConfig(k_neighbors=4), False),
    ("ksg", KSGConfig(k_neighbors=4), True),
    ("ms", MSConfig(k_neighbors=4), False),
])
def test_tie_fractions(estimator, config, column_input):
    rng = np.random.default_rng(2026)

    source = rng.normal(size=64)
    target = rng.normal(size=64)

    # Two repeated-value groups in the source.
    source[:5] = 0.0
    source[5:7] = 1.0

    # One repeated-value group in the target.
    target[:3] = 0.0

    if column_input:
        source = source.reshape(-1, 1)
        target = target.reshape(-1, 1)

    result = estimate_te(
        source=source,
        target=target,
        estimator=estimator,
        config=config,
    )

    assert result.tie_counts == {
        "source": 7,
        "target": 3,
    }

    assert result.tie_fractions == pytest.approx({
        "source": 7 / 64,
        "target": 3 / 64,
    })


@pytest.mark.parametrize("estimator,config", [
    ("ksg", KSGConfig(k_neighbors=4)),
    ("ms", MSConfig(k_neighbors=4)),
])
def test_tie_fractions_without_duplicates(estimator, config):
    rng = np.random.default_rng(2026)

    result = estimate_te(
        source=rng.normal(size=64),
        target=rng.normal(size=64),
        estimator=estimator,
        config=config,
    )

    assert result.tie_counts == {
        "source": 0,
        "target": 0,
    }

    assert result.tie_fractions == {
        "source": 0.0,
        "target": 0.0,
    }


def test_constant_series_tie_fraction():
    rng = np.random.default_rng(2026)

    result = estimate_te(
        source=rng.normal(size=64),
        target=np.zeros(64),
        config=KSGConfig(k_neighbors=4),
    )

    assert result.raw_te == 0.0

    assert result.tie_fractions == {
        "source": 0.0,
        "target": 1.0,
    }

def test_ms_column_input_rejected():
    rng = np.random.default_rng(2026)

    source = rng.normal(size=64).reshape(-1, 1)
    target = rng.normal(size=64).reshape(-1, 1)

    with pytest.raises(
        ValueError, match="MS estimation requires 1D series"
    ):
        estimate_te(
            source=source,
            target=target,
            estimator="ms",
            config=MSConfig(k_neighbors=4),
        )