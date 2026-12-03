import warnings

import numpy as np
import pytest

from PyIF.te_compute import te_compute


def make_test_series():
    rng = np.random.default_rng(2026)

    X = rng.uniform(-0.875, 0.875, size=48)
    Y = rng.uniform(-0.875, 0.875, size=48)

    X[0] = -0.875
    X[-1] = 0.875

    return X, Y


@pytest.mark.parametrize("embedding", [1, 3])
@pytest.mark.parametrize("k", [1, 4, 8])
@pytest.mark.parametrize(
    "power", [-1020, -600, 600, 1020, 1024]
)
def test_ksg_common_scale_invariance(
    embedding, k, power
):
    X, Y = make_test_series()

    baseline = te_compute(
        X, Y, k=k, embedding=embedding
    )

    X_scaled = np.ldexp(X, power)
    Y_scaled = np.ldexp(Y, power)

    assert np.all(np.isfinite(X_scaled))
    assert np.all(np.isfinite(Y_scaled))

    np.testing.assert_array_equal(
        np.ldexp(X_scaled, -power), X
    )
    np.testing.assert_array_equal(
        np.ldexp(Y_scaled, -power), Y
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        actual = te_compute(
            X_scaled,
            Y_scaled,
            k=k,
            embedding=embedding,
        )

    assert np.isfinite(actual)

    np.testing.assert_allclose(
        actual, baseline, rtol=0, atol=1e-12
    )

def test_ksg_rejects_lossy_common_scaling():
    X, Y = make_test_series()

    X = np.ldexp(X, 1024)
    Y = np.ldexp(Y, 1024)

    # This value would be lost during downscaling.
    Y[0] = np.nextafter(0.0, 1.0)

    with pytest.raises(
        ValueError, match="Common scaling loses information"
    ):
        te_compute(X, Y, k=4, embedding=1)


def test_public_ksg_extreme_scaling():
    from PyIF import estimate_te
    from PyIF.config import KSGConfig

    X, Y = make_test_series()

    expected = te_compute(X, Y, k=8, embedding=3)

    result = estimate_te(
        source=np.ldexp(Y, 1024),
        target=np.ldexp(X, 1024),
        estimator="ksg",
        target_history=3,
        config=KSGConfig(k_neighbors=8),
    )

    np.testing.assert_allclose(
        result.raw_te, expected, rtol=0, atol=1e-12
    )


def test_workspace_ksg_extreme_scaling():
    from PyIF.workspace import TEWorkspace

    X, Y = make_test_series()

    expected = te_compute(X, Y, k=8, embedding=3)

    workspace = TEWorkspace({
        "target": np.ldexp(X, 1024),
        "source": np.ldexp(Y, 1024),
    })

    actual = workspace.estimate_ksg(
        "source",
        "target",
        k=8,
        embedding=3,
    )

    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12
    )


def test_gpu_ksg_extreme_scaling():
    import os
    import subprocess
    import sys

    script = """
import warnings
import numpy as np
from PyIF.te_compute import te_compute

rng = np.random.default_rng(2026)

X = rng.uniform(-0.875, 0.875, size=48)
Y = rng.uniform(-0.875, 0.875, size=48)

X[0] = -0.875
X[-1] = 0.875

for embedding in [1, 3]:
    for k in [1, 4, 8]:
        expected = te_compute(
            X, Y, k=k, embedding=embedding,
            GPU=False
        )

        for power in [-1020, 600, 1024]:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "error", RuntimeWarning
                )

                actual = te_compute(
                    np.ldexp(X, power),
                    np.ldexp(Y, power),
                    k=k,
                    embedding=embedding,
                    GPU=True,
                )

            np.testing.assert_allclose(
                actual, expected,
                rtol=0, atol=1e-12
            )
"""

    subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "NUMBA_ENABLE_CUDASIM": "1",
            "NUMBA_NUM_THREADS": "2",
        },
        check=True,
        timeout=180,
    )