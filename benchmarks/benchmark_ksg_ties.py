"""Investigate KSG bias on independent series with controlled ties."""

import argparse
import csv
from pathlib import Path

import numpy as np

from PyIF.workspace import TEWorkspace
from PyIF.te_compute import te_compute
from PyIF.provenance import get_git_provenance


K_VALUES = [1, 4, 16]
TIE_FRACTIONS = [0.01, 0.025, 0.05, 0.10, 0.20]

PATTERNS = [
    "single",
    "pairs",
    "random5",
    "random20",
    "stale5",
    "stale20",
]

PLACEMENTS = ["source", "target", "both"]


def introduce_ties(values, fraction, pattern, rng):
    """Introduce controlled repeated-value groups."""

    result = values.copy()
    n = len(result)
    requested = int(round(n * fraction))

    if pattern == "single":
        indices = rng.choice(
            n, size=requested, replace=False
        )
        result[indices] = 0.0
        return result

    group_size = {
        "pairs": 2,
        "random5": 5,
        "random20": 20,
        "stale5": 5,
        "stale20": 20,
    }[pattern]

    n_groups = requested // group_size

    if pattern.startswith("stale"):
        starts = rng.choice(
            n // group_size,
            size=n_groups,
            replace=False,
        ) * group_size

        indices = (
            starts[:, None]
            + np.arange(group_size)[None, :]
        )

    else:
        indices = rng.choice(
            n,
            size=n_groups * group_size,
            replace=False,
        ).reshape(n_groups, group_size)

    result[indices] = result[indices[:, :1]]

    return result


def tie_statistics(values, k):
    """Measure the amount and concentration of exact ties."""

    _, counts = np.unique(values, return_counts=True)

    return {
        "tie_fraction": (
            np.sum(counts[counts > 1]) / len(values)
        ),
        "largest_group_fraction": (
            counts.max() / len(values)
        ),
        "k_group_fraction": (
            np.sum(counts[counts >= k + 1]) / len(values)
        ),
        "adjacent_tie_fraction": np.mean(
            values[1:] == values[:-1]
        ),
    }


def generate_series(rng, n, model):
    innovations = rng.normal(size=n)

    if model == "iid":
        return innovations

    values = innovations.copy()
    for i in range(1, n):
        values[i] = (
            0.5 * values[i - 1]
            + np.sqrt(0.75) * innovations[i]
        )

    return values


def workspace_estimates(source, target, k_values):
    workspace = TEWorkspace({
        "source": source,
        "target": target,
    })

    return {
        k: workspace.estimate_ksg(
            "source",
            "target",
            k=k,
            embedding=1,
        )
        for k in k_values
    }


def verify_legacy(source, target, estimates):
    for k in estimates:
        legacy = te_compute(
            target,
            source,
            k=k,
            embedding=1,
            GPU=False,
        )

        np.testing.assert_allclose(
            estimates[k],
            legacy,
            rtol=0,
            atol=1e-12,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=K_VALUES,
    )
    parser.add_argument(
        "--model",
        choices=["iid", "ar"],
        default="iid",
    )

    parser.add_argument(
        "--output",
        default="validation/results/ksg_ties_pilot.csv",
    )

    args = parser.parse_args()

    revision, dirty = get_git_provenance()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Commit: {revision}")
    print(f"Working tree dirty: {dirty}")
    print(f"N: {args.n}")
    print(f"Trials per configuration: {args.seeds}")

    with output.open("w", newline="") as handle:
        writer = None

        for seed in range(args.seed_start, args.seed_start + args.seeds):
            rng = np.random.default_rng(seed)

            source = generate_series(rng, args.n, args.model)
            target = generate_series(rng, args.n, args.model)

            baseline = workspace_estimates(source, target, args.k_values)

            if seed == args.seed_start:
                verify_legacy(source, target, baseline)

            for fi, fraction in enumerate(TIE_FRACTIONS):
                for pi, pattern in enumerate(PATTERNS):

                    tied_source = introduce_ties(
                        source,
                        fraction,
                        pattern,
                        np.random.default_rng(
                            [seed, fi, pi, 0]
                        ),
                    )

                    tied_target = introduce_ties(
                        target,
                        fraction,
                        pattern,
                        np.random.default_rng(
                            [seed, fi, pi, 1]
                        ),
                    )

                    for placement in PLACEMENTS:
                        s = (
                            tied_source
                            if placement in ("source", "both")
                            else source
                        )

                        t = (
                            tied_target
                            if placement in ("target", "both")
                            else target
                        )

                        estimates = workspace_estimates(s, t, args.k_values)

                        if (
                            seed == args.seed_start
                            and fraction == 0.10
                            and pattern in ("single", "stale20")
                            and placement == "both"
                        ):
                            verify_legacy(s, t, estimates)

                        for k, estimate in estimates.items():
                            s_stats = tie_statistics(s, k)
                            t_stats = tie_statistics(t, k)

                            row = {
                                "commit": revision,
                                "dirty": dirty,
                                "seed": seed,
                                "N": args.n,
                                "model": args.model,
                                "embedding": 1,
                                "k": k,
                                "pattern": pattern,
                                "placement": placement,
                                "requested_fraction": fraction,
                                "baseline_te": baseline[k],
                                "estimated_te": estimate,
                                "delta_te": estimate - baseline[k],
                                **{
                                    f"source_{key}": value
                                    for key, value in s_stats.items()
                                },
                                **{
                                    f"target_{key}": value
                                    for key, value in t_stats.items()
                                },
                            }

                            if writer is None:
                                writer = csv.DictWriter(
                                    handle,
                                    fieldnames=list(row),
                                )
                                writer.writeheader()

                            writer.writerow(row)

            handle.flush()
            print(
                f"Completed seed {seed - args.seed_start + 1}/{args.seeds}",
                flush=True,
            )

    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()