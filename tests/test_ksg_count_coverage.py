import numpy as np
import pytest

from PyIF import CPU_TE, helper
from PyIF.te_compute import te_compute


@pytest.mark.parametrize("embedding", [1, 2, 5])
def test_counts_cover_all_embedded_observations(embedding):
    X = np.arange(10, dtype=float)
    Y = X ** 2

    xky_pts, _, _, _, n_pts = helper.make_spaces(
        X, Y, embedding=embedding
    )

    counts_xky = np.full(n_pts, -1.0)
    counts_xk = np.full(n_pts, -1.0)

    radii = np.full(n_pts, np.ptp(X))

    CPU_TE.countsInKD(
        counts_xky,
        counts_xk,
        radii,
        radii,
        xky_pts,
        embedding,
        X,
    )

    expected = np.full(n_pts, n_pts - 1.0)

    np.testing.assert_array_equal(counts_xky, expected)
    np.testing.assert_array_equal(counts_xk, expected)


@pytest.mark.parametrize("embedding", [4, 5])
def test_large_valid_embedding(embedding):
    rng = np.random.default_rng(2026)
    X = rng.normal(size=8)
    Y = rng.normal(size=8)

    result = te_compute(
        X, Y, k=1, embedding=embedding
    )

    assert np.isfinite(result)


@pytest.mark.parametrize("embedding", [1, 4, 5])
def test_sorted_counting_matches_corrected_cpu(embedding):
    from sklearn.neighbors import KDTree

    rng = np.random.default_rng(2026)
    X = rng.normal(size=8)
    Y = rng.normal(size=8)

    spaces = helper.make_spaces(X, Y, embedding)
    trees = [
        KDTree(points, metric="chebyshev")
        for points in spaces[:4]
    ]

    expected = te_compute(X, Y, k=1, embedding=embedding)

    actual = CPU_TE.compute(
        *trees,
        *spaces,
        X,
        embedding=embedding,
        k=1,
        sorted_target=np.sort(X[embedding:]),
    )

    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12
    )


def test_gpu_count_coverage():
    import os
    import subprocess
    import sys

    script = """
import numpy as np
from PyIF.te_compute import te_compute

rng = np.random.default_rng(2026)

for N, embedding in [
    (32, 1), (33, 1), (34, 1),
    (64, 2), (8, 4), (8, 5),
]:
    X = rng.normal(size=N)
    Y = rng.normal(size=N)

    for k in [1, 4, 8]:
        if k >= N - embedding:
            continue

        cpu = te_compute(
            X, Y, k=k, embedding=embedding, GPU=False
        )
        gpu = te_compute(
            X, Y, k=k, embedding=embedding, GPU=True
        )

        np.testing.assert_allclose(
            cpu, gpu, rtol=0, atol=1e-12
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