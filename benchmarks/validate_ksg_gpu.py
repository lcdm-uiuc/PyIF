"""Compare corrected CPU and physical CUDA KSG estimates."""

import platform
import subprocess
import warnings

import numpy as np
import scipy
import sklearn
import numba

from numba import cuda, config

from PyIF import estimate_te
from PyIF.config import KSGConfig
from PyIF.te_compute import te_compute
from PyIF.preprocessing import KSGTieWarning
from PyIF.provenance import get_git_provenance


def cases():
    rng = np.random.default_rng(2026)

    # Embedded sample counts around CUDA block boundaries.
    for n, embedding in [
        (32, 1),
        (33, 1),
        (34, 1),
        (64, 1),
        (65, 1),
        (66, 1),
        (8, 4),
        (8, 5),
    ]:
        yield (
            f"block_boundary_N{n}_e{embedding}",
            rng.normal(size=n),
            rng.normal(size=n),
            1,
            embedding,
        )

    # Ordinary continuous and tied observations.
    for kind in ["continuous", "tied"]:
        for embedding in [1, 3]:
            for k in [1, 4, 8]:
                if kind == "continuous":
                    target = rng.normal(size=48)
                    source = rng.normal(size=48)
                else:
                    target = rng.integers(
                        0, 8, size=48
                    ).astype(float)
                    source = rng.integers(
                        0, 8, size=48
                    ).astype(float)

                yield (
                    f"{kind}_e{embedding}_k{k}",
                    target,
                    source,
                    k,
                    embedding,
                )

    # Constant and nearly constant inputs.
    for kind in ["constant", "near_constant"]:
        for placement in ["source", "target", "both"]:
            for k in [1, 4]:
                target = rng.normal(size=128)
                source = rng.normal(size=128)

                if placement in ("target", "both"):
                    target[:] = 0.0
                    if kind == "near_constant":
                        target[64] = 1.0

                if placement in ("source", "both"):
                    source[:] = 0.0
                    if kind == "near_constant":
                        source[64] = 1.0

                yield (
                    f"{kind}_{placement}_k{k}",
                    target,
                    source,
                    k,
                    1,
                )

    # Extreme binary scaling.
    target = rng.uniform(-0.875, 0.875, size=48)
    source = rng.uniform(-0.875, 0.875, size=48)

    target[0] = -0.875
    target[-1] = 0.875

    for exponent in [-1020, -600, 600, 1020, 1024]:
        for embedding in [1, 3]:
            for k in [1, 4, 8]:
                yield (
                    f"scale_{exponent}_e{embedding}_k{k}",
                    np.ldexp(target, exponent),
                    np.ldexp(source, exponent),
                    k,
                    embedding,
                )

    # Large signed and unsigned integer observations.
    target = rng.choice(
        256, size=48, replace=False
    ).astype(np.int64)

    source = rng.choice(
        256, size=48, replace=False
    ).astype(np.int64)

    for offset in [2**62, -(2**62), 2**63]:
        for placement in ["target", "source", "both"]:
            x = target.copy()
            y = source.copy()

            if offset == 2**63:
                if placement in ("target", "both"):
                    x = x.astype(np.uint64) + np.uint64(offset)

                if placement in ("source", "both"):
                    y = y.astype(np.uint64) + np.uint64(offset)

            else:
                if placement in ("target", "both"):
                    x = x + np.int64(offset)

                if placement in ("source", "both"):
                    y = y + np.int64(offset)

            yield (
                f"integer_{offset}_{placement}",
                x,
                y,
                4,
                1,
            )


def calculate(target, source, k, embedding, gpu):
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", KSGTieWarning)

        result = te_compute(
            target,
            source,
            k=k,
            embedding=embedding,
            GPU=gpu,
        )

    if gpu:
        cuda.synchronize()

    tie_warnings = [
        str(item.message)
        for item in recorded
        if item.category is KSGTieWarning
    ]

    return result, tie_warnings


def main():
    assert not config.ENABLE_CUDASIM
    assert cuda.is_available()

    revision, dirty = get_git_provenance()

    print("Physical GPU validation")
    print("Commit:", revision)
    print("Working tree dirty:", dirty)
    print("Python:", platform.python_version())
    print("NumPy:", np.__version__)
    print("SciPy:", scipy.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("Numba:", numba.__version__)
    print("CUDA simulator:", config.ENABLE_CUDASIM)
    print("CUDA device:", cuda.current_context().device)

    print(subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip())

    maximum_difference = 0.0
    n_passed = 0
    n_shortcuts = 0

    for name, target, source, k, embedding in cases():
        print(f"Testing {name}", flush=True)

        cpu, cpu_warnings = calculate(
            target, source, k, embedding, False
        )

        gpu, gpu_warnings = calculate(
            target, source, k, embedding, True
        )

        np.testing.assert_allclose(
            cpu,
            gpu,
            rtol=0,
            atol=1e-12,
        )

        assert cpu_warnings == gpu_warnings

        difference = abs(cpu - gpu)

        maximum_difference = max(
            maximum_difference, difference
        )

        shortcut = (
            np.all(target == target[0])
            or np.all(source == source[0])
        )

        if shortcut:
            n_shortcuts += 1

        n_passed += 1

        print(
            f"  CPU={cpu:.12f}, "
            f"GPU={gpu:.12f}, "
            f"delta={difference:.3e}, "
            f"warnings={len(gpu_warnings)}, PASS",
            flush=True,
        )

    # Public API smoke test with the physical GPU backend.
    rng = np.random.default_rng(2026)

    source = rng.normal(size=256)
    target = rng.normal(size=256)

    cpu = estimate_te(
        source=source,
        target=target,
        config=KSGConfig(k_neighbors=4, backend="cpu"),
    )

    gpu = estimate_te(
        source=source,
        target=target,
        config=KSGConfig(k_neighbors=4, backend="gpu"),
    )

    np.testing.assert_allclose(
        cpu.raw_te,
        gpu.raw_te,
        rtol=0,
        atol=1e-12,
    )

    print()
    print("Public API CPU/GPU comparison: PASS")
    print("Legacy configurations passed:", n_passed)
    print("Constant shortcuts:", n_shortcuts)
    print("Nonconstant configurations:", n_passed - n_shortcuts)
    print(
        "Maximum legacy absolute difference:",
        maximum_difference,
    )
    print("Physical GPU validation: PASS")


if __name__ == "__main__":
    main()