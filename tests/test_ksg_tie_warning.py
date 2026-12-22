import warnings

import numpy as np
import pytest

from PyIF import estimate_te
from PyIF.config import KSGConfig, MSConfig
from PyIF.te_compute import te_compute
from PyIF.workspace import TEWorkspace
from PyIF.preprocessing import KSGTieWarning


def run_ksg(path, source, target, k=4):
    if path == "legacy":
        return te_compute(
            target, source, k=k, embedding=1
        )

    if path == "public":
        return estimate_te(
            source=source,
            target=target,
            config=KSGConfig(k_neighbors=k),
        ).raw_te

    workspace = TEWorkspace({
        "source": source,
        "target": target,
    })

    return workspace.estimate_ksg(
        "source", "target", k=k, embedding=1
    )


@pytest.mark.parametrize(
    "path", ["legacy", "public", "workspace"]
)
@pytest.mark.parametrize(
    "placement", ["source", "target", "both"]
)
def test_discrete_input_warns(path, placement):
    rng = np.random.default_rng(2026)

    source = rng.normal(size=256)
    target = rng.normal(size=256)

    if placement in ("source", "both"):
        source = rng.integers(0, 8, size=256)

    if placement in ("target", "both"):
        target = rng.integers(0, 8, size=256)

    with pytest.warns(KSGTieWarning) as recorded:
        result = run_ksg(path, source, target)

    assert np.isfinite(result)
    assert len(recorded) == 1


@pytest.mark.parametrize(
    "path", ["legacy", "public", "workspace"]
)
@pytest.mark.parametrize(
    "kind", ["continuous", "minor_ties", "constant"]
)
def test_safe_configurations_do_not_warn(path, kind):
    rng = np.random.default_rng(2026)

    source = rng.normal(size=256)
    target = rng.normal(size=256)

    if kind == "minor_ties":
        target[100] = target[0]

    if kind == "constant":
        target[:] = 0.0

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        result = run_ksg(path, source, target)

    assert not any(
        item.category is KSGTieWarning
        for item in recorded
    )

    if kind == "constant":
        assert result == 0.0


def test_concentration_warning_depends_on_k():
    rng = np.random.default_rng(2026)

    source = rng.normal(size=1000)
    target = rng.normal(size=1000)

    # Five percent of observations share a value,
    # without consecutive repeated observations.
    target[::20] = 0.0

    with pytest.warns(KSGTieWarning):
        run_ksg("legacy", source, target, k=1)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        run_ksg("legacy", source, target, k=16)

    assert not any(
        item.category is KSGTieWarning
        for item in recorded
    )


def test_adjacent_ties_trigger_warning():
    rng = np.random.default_rng(2026)

    source = rng.normal(size=1000)
    target = rng.normal(size=1000)

    target[100:120] = target[100]

    with pytest.warns(
        KSGTieWarning,
        match="adjacent target tie fraction",
    ):
        run_ksg("legacy", source, target, k=16)


def test_mesner_shalizi_does_not_emit_ksg_warning():
    rng = np.random.default_rng(2026)

    source = rng.integers(0, 8, size=256)
    target = rng.integers(0, 8, size=256)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")

        estimate_te(
            source=source,
            target=target,
            estimator="ms",
            config=MSConfig(k_neighbors=4),
        )

    assert not any(
        item.category is KSGTieWarning
        for item in recorded
    )


def test_workspace_scaling_fallback_warns_once():
    rng = np.random.default_rng(2026)

    source = np.ldexp(
        rng.normal(size=256), 600
    )

    target = np.ldexp(
        rng.integers(0, 8, size=256).astype(float),
        600,
    )

    with pytest.warns(KSGTieWarning) as recorded:
        run_ksg("workspace", source, target)

    assert len(recorded) == 1