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

def make_integer_series():
    rng = np.random.default_rng(2026)

    X = rng.choice(
        256, size=48, replace=False
    ).astype(np.int64)

    Y = rng.choice(
        256, size=48, replace=False
    ).astype(np.int64)

    return X, Y


def estimate_integer_case(X, Y, interface):
    if interface == "legacy":
        return te_compute(
            X, Y, k=4, embedding=1
        )

    if interface == "public":
        from PyIF import estimate_te
        from PyIF.config import KSGConfig

        return estimate_te(
            source=Y,
            target=X,
            estimator="ksg",
            config=KSGConfig(k_neighbors=4),
        ).raw_te

    if interface == "workspace":
        from PyIF.workspace import TEWorkspace

        workspace = TEWorkspace({
            "target": X,
            "source": Y,
        })

        return workspace.estimate_ksg(
            "source",
            "target",
            k=4,
            embedding=1,
        )

    raise ValueError("Unknown interface")


@pytest.mark.parametrize(
    "interface", ["legacy", "public", "workspace"]
)
@pytest.mark.parametrize(
    "shift", ["target", "source", "both"]
)
@pytest.mark.parametrize(
    "offset", [2**62, -(2**62)]
)
def test_ksg_large_integer_translation(
    interface, shift, offset
):
    X, Y = make_integer_series()

    expected = estimate_integer_case(
        X.astype(float),
        Y.astype(float),
        interface,
    )

    if shift in ("target", "both"):
        X = X + offset

    if shift in ("source", "both"):
        Y = Y + offset

    original_X = X.copy()
    original_Y = Y.copy()

    actual = estimate_integer_case(
        X, Y, interface
    )

    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12
    )

    # The original inputs must not be modified.
    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(Y, original_Y)


@pytest.mark.parametrize(
    "interface", ["legacy", "public", "workspace"]
)
def test_ksg_rejects_unpreservable_integer_range(
    interface
):
    X, Y = make_integer_series()

    X[0] = 0
    X[1] = 2**62 + 1

    with pytest.raises(
        ValueError,
        match="integer range cannot be preserved exactly",
    ):
        estimate_integer_case(X, Y, interface)


@pytest.mark.parametrize(
    "interface", ["legacy", "public", "workspace"]
)
def test_ksg_ordinary_integer_inputs(interface):
    X, Y = make_integer_series()

    expected = estimate_integer_case(
        X.astype(float),
        Y.astype(float),
        interface,
    )

    actual = estimate_integer_case(
        X, Y, interface
    )

    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "interface", ["legacy", "public", "workspace"]
)
def test_ksg_unsigned_integer_translation(interface):
    X, Y = make_integer_series()

    expected = estimate_integer_case(
        X.astype(float),
        Y.astype(float),
        interface,
    )

    X = X.astype(np.uint64) + np.uint64(2**63)
    Y = Y.astype(np.uint64) + np.uint64(2**63)

    actual = estimate_integer_case(
        X, Y, interface
    )

    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12
    )

def test_ksg_integer_provenance():
    from hashlib import sha256
    from PyIF import estimate_te
    from PyIF.config import KSGConfig

    X, Y = make_integer_series()

    X = X + 2**62
    Y = Y + 2**62

    result = estimate_te(
        source=Y,
        target=X,
        estimator="ksg",
        config=KSGConfig(k_neighbors=4),
    )

    def expected_hash(values):
        data = np.ascontiguousarray(values)
        header = f"{data.shape}|{data.dtype.str}".encode()

        return sha256(
            header + b"\0" + data.tobytes()
        ).hexdigest()

    assert result.data_hashes == {
        "source": expected_hash(Y),
        "target": expected_hash(X),
    }

    assert result.tie_counts == {
        "source": 0,
        "target": 0,
    }


def test_gpu_ksg_large_integer_translation():
    import os
    import subprocess
    import sys

    script = """
import numpy as np
from PyIF.te_compute import te_compute

rng = np.random.default_rng(2026)

X = rng.choice(
    256, size=48, replace=False
).astype(np.int64)

Y = rng.choice(
    256, size=48, replace=False
).astype(np.int64)

expected = te_compute(
    X.astype(float),
    Y.astype(float),
    k=4,
    embedding=1,
    GPU=False,
)

for offset in [2**62, -(2**62)]:
    for target, source in [
        (X + offset, Y),
        (X, Y + offset),
        (X + offset, Y + offset),
    ]:
        actual = te_compute(
            target,
            source,
            k=4,
            embedding=1,
            GPU=True,
        )

        np.testing.assert_allclose(
            actual, expected,
            rtol=0, atol=1e-12,
        )

target = X.astype(np.uint64) + np.uint64(2**63)
source = Y.astype(np.uint64) + np.uint64(2**63)

actual = te_compute(
    target,
    source,
    k=4,
    embedding=1,
    GPU=True,
)

np.testing.assert_allclose(
    actual, expected, rtol=0, atol=1e-12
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