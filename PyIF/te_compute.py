import numpy as np
from sklearn.neighbors import KDTree  # to compute distance

from . import helper
from . import GPU_TE as gte
from . import CPU_TE as cte

from .preprocessing import (
    ksg_needs_scaling,
    ksg_tie_statistics,
    warn_ksg_ties,
)

from .ms.numerics import (
    prepare_collection,
    checked_series,
)

def te_compute(X, Y, k=1, embedding=1, safetyCheck=False, GPU=False):
    '''
    Parameters
    ----------
    X: numpy array
    Y: numpy array
    k: number of nearest neighbors
    embedding: integer containing number of lag periods to consider
    safetyCheck: Boolean value when True, will check for unique values
                 and abort estimation if duplicate values are found
    GPU: Boolean value that when set to true will use CUDA compatiable GPUs

    Returns
    -------
    TE: Floating point value
    '''

    if k < 1:
        raise AssertionError("K should be greater than or equal to 1")

    if embedding < 1:
        raise AssertionError(
            "The embedding must be greater than or equal to 1"
        )

    if type(X) is not np.ndarray:
        raise AssertionError("X should be a numpy array")

    if type(Y) is not np.ndarray:
        raise AssertionError("Y should be a numpy array")

    if X.ndim == 2 and X.shape[1] == 1:
        X = X[:, 0]
    elif X.ndim != 1:
        raise ValueError(
            "X must be one-dimensional or have shape (N, 1)"
        )

    if Y.ndim == 2 and Y.shape[1] == 1:
        Y = Y[:, 0]
    elif Y.ndim != 1:
        raise ValueError(
            "Y must be one-dimensional or have shape (N, 1)"
        )

    if len(X) != len(Y):
        raise AssertionError("The length of X & Y are not equal")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")

    if not np.all(np.isfinite(Y)):
        raise ValueError("Y must contain only finite values")

    if embedding >= len(X):
        raise ValueError(
            "embedding must be less than the length of the input arrays"
        )

    n_points = len(X) - embedding

    if k >= n_points:
        raise ValueError(
            "k must be less than the number of usable samples "
            "(len(X) - embedding)"
        )

    if safetyCheck and (not helper.safetyCheck(X,Y)):
        print("Safety check failed. There are duplicates in the data.")
        return None

    # Preserve integer information before constructing float64 spaces.
    if np.issubdtype(X.dtype, np.integer):
        X, _ = checked_series(X, "target")

    if np.issubdtype(Y.dtype, np.integer):
        Y, _ = checked_series(Y, "source")

    # Rescale extreme inputs together before distance calculations.
    if ksg_needs_scaling(X, Y):
        prepared, _ = prepare_collection({
            "target": X,
            "source": Y,
        })

        X = prepared["target"]
        Y = prepared["source"]

    # Constant series contain no transferable information.
    if np.all(X == X[0]) or np.all(Y == Y[0]):
        return 0.0

    # X is the target and Y is the source.
    warn_ksg_ties(
        ksg_tie_statistics(Y),
        ksg_tie_statistics(X),
        k,
    )

    # Make Spaces
    xkyPts, kyPts, xkPts, kPts, nPts = helper.make_spaces(X, Y,
     embedding=embedding)

    # Make Trees
    xkykdTree = KDTree(xkyPts, metric="chebyshev")
    kykdTree = KDTree(kyPts, metric="chebyshev")
    xkkdTree = KDTree(xkPts, metric="chebyshev")
    kkdTree = KDTree(kPts, metric="chebyshev")

    if GPU:
        TE = gte.compute(xkykdTree, kykdTree, xkkdTree, kkdTree,
        xkyPts, kyPts, xkPts, kPts, nPts, X, embedding=embedding, k=k)

    else:
        TE = cte.compute(xkykdTree, kykdTree, xkkdTree, kkdTree,
        xkyPts, kyPts, xkPts, kPts, nPts, X, embedding=embedding, k=k)


    return TE
