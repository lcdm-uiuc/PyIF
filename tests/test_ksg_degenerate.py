import numpy as np
import pytest

from PyIF import estimate_te
from PyIF.config import KSGConfig
from PyIF.te_compute import te_compute
from PyIF.workspace import TEWorkspace


@pytest.mark.parametrize(
    "interface", ["legacy", "public", "workspace"]
)
@pytest.mark.parametrize(
    "kind", ["constant_target", "constant_source", "both"]
)
@pytest.mark.parametrize("embedding", [1, 3])
@pytest.mark.parametrize("k", [1, 16])
def test_constant_series_zero_te(
    interface, kind, embedding, k
):
    rng = np.random.default_rng(2026)

    X = rng.normal(size=64)
    Y = rng.normal(size=64)

    if kind in ("constant_target", "both"):
        X = np.full(64, 3.5)

    if kind in ("constant_source", "both"):
        Y = np.full(64, -2.5)

    if interface == "legacy":
        actual = te_compute(
            X, Y, k=k, embedding=embedding
        )

    elif interface == "public":
        actual = estimate_te(
            source=Y,
            target=X,
            estimator="ksg",
            target_history=embedding,
            config=KSGConfig(k_neighbors=k),
        ).raw_te

    else:
        workspace = TEWorkspace({
            "target": X,
            "source": Y,
        })

        actual = workspace.estimate_ksg(
            "source",
            "target",
            k=k,
            embedding=embedding,
        )

    assert actual == 0.0


def test_constant_input_does_not_bypass_validation():
    X = np.ones(8)
    Y = np.ones(8)

    with pytest.raises(ValueError):
        te_compute(X, Y, k=8, embedding=1)

    with pytest.raises(ValueError):
        te_compute(X, Y, k=1, embedding=8)

    Y[0] = np.nan

    with pytest.raises(ValueError):
        te_compute(X, Y, k=1, embedding=1)


def test_constant_input_preserves_legacy_safety_check():
    X = np.ones(8)
    Y = np.ones(8)

    assert te_compute(
        X, Y, safetyCheck=True
    ) is None

@pytest.mark.parametrize(
    "kind", ["constant_target", "constant_source", "both"]
)
@pytest.mark.parametrize("embedding", [1, 3])
@pytest.mark.parametrize("k", [1, 16])
def test_gpu_constant_series_zero_te(kind, embedding, k):
    from unittest.mock import patch

    rng = np.random.default_rng(2026)

    X = rng.normal(size=64)
    Y = rng.normal(size=64)

    if kind in ("constant_target", "both"):
        X = np.full(64, 3.5)

    if kind in ("constant_source", "both"):
        Y = np.full(64, -2.5)

    with patch("PyIF.GPU_TE.compute") as gpu_compute:
        actual = te_compute(
            X,
            Y,
            k=k,
            embedding=embedding,
            GPU=True,
        )

        assert actual == 0.0
        gpu_compute.assert_not_called()