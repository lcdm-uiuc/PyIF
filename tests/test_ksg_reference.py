import numpy as np
import pytest
from scipy.special import digamma
from sklearn.neighbors import KDTree

from PyIF import CPU_TE, helper
from PyIF.te_compute import te_compute


def reference_mi_ksg2(A, B, k, tie_break=None):
    """Brute-force KSG-2 mutual information reference."""
    N = len(A)

    dist_a = np.max(
        np.abs(A[:, None, :] - A[None, :, :]),
        axis=2,
    )

    dist_b = np.max(
        np.abs(B[:, None, :] - B[None, :, :]),
        axis=2,
    )

    joint_dist = np.maximum(dist_a, dist_b)

    np.fill_diagonal(joint_dist, np.inf)

    sorted_dist = np.sort(joint_dist, axis=1)

    if tie_break is None:
        # Require an unambiguous set of k nearest neighbors.
        assert not np.any(
            sorted_dist[:, k - 1] == sorted_dist[:, k]
        ), "Unexpected tie at the kth neighbor boundary"

        neighbors = np.argsort(
            joint_dist, axis=1
        )[:, :k]

    else:
        # Resolve equal distances using observation indices.
        order = np.arange(N)

        if tie_break == "descending":
            order = -order
        elif tie_break != "ascending":
            raise ValueError("Unknown tie-breaking convention")

        neighbors = np.lexsort(
            (
                np.broadcast_to(order, joint_dist.shape),
                joint_dist,
            ),
            axis=1,
        )[:, :k]

    rows = np.arange(N)[:, None]

    radius_a = np.max(
        dist_a[rows, neighbors], axis=1
    )

    radius_b = np.max(
        dist_b[rows, neighbors], axis=1
    )

    count_a = np.sum(
        dist_a <= radius_a[:, None], axis=1
    ) - 1

    count_b = np.sum(
        dist_b <= radius_b[:, None], axis=1
    ) - 1

    assert np.all(count_a >= k)
    assert np.all(count_b >= k)

    return (
        digamma(k)
        - 1.0 / k
        + digamma(N)
        - np.mean(
            digamma(count_a) + digamma(count_b)
        )
    )


def reference_te(X, Y, k, embedding, tie_break=None):
    """TE as the difference of two KSG-2 MI estimates."""
    N = len(X)

    future = X[embedding:, None]

    target_past = np.column_stack([
        X[embedding - j:N - j]
        for j in range(1, embedding + 1)
    ])

    source_past = Y[embedding - 1:N - 1, None]

    combined_past = np.column_stack([
        target_past, source_past
    ])

    return (
        reference_mi_ksg2(
            future, combined_past, k, tie_break
        )
        - reference_mi_ksg2(
            future, target_past, k, tie_break
        )
    )


@pytest.mark.parametrize("embedding", [1, 3])
@pytest.mark.parametrize("k", [1, 4, 8])
def test_ksg_matches_independent_reference(embedding, k):
    rng = np.random.default_rng(2034)

    X = rng.normal(size=48)
    Y = rng.normal(size=48)

    expected = reference_te(X, Y, k, embedding)

    actual = te_compute(
        X, Y, k=k, embedding=embedding
    )

    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12
    )


def test_projected_radii_use_all_neighbors():
    points = np.array([
        [0.0, 0.0],
        [2.0, 0.5],
        [1.0, 3.0],
        [5.0, 5.0],
    ])

    tree = KDTree(points, metric="chebyshev")

    radius_x, radius_past = (
        helper.projected_neighbor_radii(
            tree, points, k=2
        )
    )

    assert radius_x[0] == 2.0
    assert radius_past[0] == 3.0


@pytest.mark.parametrize("embedding", [1, 3])
@pytest.mark.parametrize("k", [1, 4, 8])
def test_sorted_ksg_matches_independent_reference(
    embedding, k
):
    rng = np.random.default_rng(2034)

    X = rng.normal(size=48)
    Y = rng.normal(size=48)

    spaces = helper.make_spaces(X, Y, embedding)

    trees = [
        KDTree(points, metric="chebyshev")
        for points in spaces[:4]
    ]

    actual = CPU_TE.compute(
        *trees,
        *spaces,
        X,
        embedding=embedding,
        k=k,
        sorted_target=np.sort(X[embedding:]),
    )

    expected = reference_te(X, Y, k, embedding)

    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12
    )


def test_ksg_with_boundary_distance_tie():
    rng = np.random.default_rng(2026)

    X = rng.normal(size=48)
    Y = rng.normal(size=48)

    # This dataset has two candidates tied for the
    # fourth neighbor of one embedded observation.
    expected = [
        reference_te(
            X, Y, k=4, embedding=3,
            tie_break="ascending",
        ),
        reference_te(
            X, Y, k=4, embedding=3,
            tie_break="descending",
        ),
    ]

    # The choice of neighbor affects the estimate.
    assert not np.isclose(
        expected[0], expected[1],
        rtol=0, atol=1e-12,
    )

    actual = te_compute(
        X, Y, k=4, embedding=3
    )

    # Either valid neighbor selection is acceptable.
    assert np.any(
        np.isclose(
            actual, expected,
            rtol=0, atol=1e-12,
        )
    )

@pytest.mark.parametrize("k", [1, 2, 5])
def test_joint_neighbors_explicitly_exclude_self(k):
    points = np.zeros((6, 2))

    tree = KDTree(points, metric="chebyshev")

    neighbors = helper.joint_neighbor_indices(
        tree, points, k
    )

    assert neighbors.shape == (len(points), k)

    for i, row in enumerate(neighbors):
        assert i not in row
        assert len(np.unique(row)) == k


@pytest.mark.parametrize("k", [1, 2, 5])
def test_self_exclusion_preserves_projected_radii(k):
    datasets = [
        np.zeros((6, 2)),
        np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 2.0],
            [1.0, 2.0],
            [3.0, 1.0],
            [4.0, 5.0],
        ]),
        np.random.default_rng(2026).normal(
            size=(6, 2)
        ),
    ]

    for points in datasets:
        tree = KDTree(points, metric="chebyshev")

        _, indices = tree.query(points, k=k + 1)

        # Previous neighbor-selection convention.
        old_neighbors = indices[:, 1:]

        differences = np.abs(
            points[:, None, :] - points[old_neighbors]
        )

        expected_x = np.max(
            differences[:, :, 0], axis=1
        )

        expected_past = np.max(
            differences[:, :, 1:], axis=(1, 2)
        )

        actual_x, actual_past = (
            helper.projected_neighbor_radii(
                tree, points, k
            )
        )

        np.testing.assert_array_equal(
            actual_x, expected_x
        )

        np.testing.assert_array_equal(
            actual_past, expected_past
        )

@pytest.mark.parametrize("backend", ["cpu", "sorted"])
def test_marginal_counts_exclude_only_self(backend):
    from PyIF.counting import counts_sorted

    X = np.array([
        99.0, 1.0, 1.0, 2.0, 1.0, 3.0
    ])

    Y = np.arange(len(X), dtype=float)

    embedding = 1

    xky, _, _, _, n_points = helper.make_spaces(
        X, Y, embedding
    )

    radii_xky = np.array([
        0.0, 1.0, 1.0, 0.0, 1.0
    ])

    radii_xk = np.array([
        1.0, 0.0, 1.0, 1.0, 2.0
    ])

    counts_xky = np.zeros(n_points)
    counts_xk = np.zeros(n_points)

    if backend == "cpu":
        CPU_TE.countsInKD(
            counts_xky,
            counts_xk,
            radii_xky,
            radii_xk,
            xky,
            embedding,
            X,
        )
    else:
        counts_sorted(
            counts_xky,
            counts_xk,
            radii_xky,
            radii_xk,
            xky,
            np.sort(X[embedding:]),
        )

    np.testing.assert_array_equal(
        counts_xky,
        [2, 3, 4, 2, 1],
    )

    np.testing.assert_array_equal(
        counts_xk,
        [3, 2, 4, 3, 4],
    )

def test_gpu_marginal_counts_exclude_only_self():
    import os
    import subprocess
    import sys

    script = """
import numpy as np

from PyIF import GPU_TE, helper
from PyIF.te_compute import te_compute

X = np.array([
    99.0, 1.0, 1.0, 2.0, 1.0, 3.0
])

Y = np.arange(len(X), dtype=float)

embedding = 1

xky, _, _, _, n_points = helper.make_spaces(
    X, Y, embedding
)

radii_xky = np.array([
    0.0, 1.0, 1.0, 0.0, 1.0
])

radii_xk = np.array([
    1.0, 0.0, 1.0, 1.0, 2.0
])

counts_xky = np.zeros(n_points)
counts_xk = np.zeros(n_points)

GPU_TE.countsInKD[1, 32](
    counts_xky,
    counts_xk,
    X,
    xky,
    radii_xky,
    radii_xk,
    embedding,
)

np.testing.assert_array_equal(
    counts_xky, [2, 3, 4, 2, 1]
)

np.testing.assert_array_equal(
    counts_xk, [3, 2, 4, 3, 4]
)

for k in [1, 2, 4]:
    cpu = te_compute(
        X, Y, k=k, embedding=1, GPU=False
    )

    gpu = te_compute(
        X, Y, k=k, embedding=1, GPU=True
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