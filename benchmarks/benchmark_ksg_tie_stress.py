"""Stress-test the proposed KSG tie-warning criterion."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from PyIF.provenance import get_git_provenance

from benchmarks.benchmark_ksg_ties import (
    workspace_estimates,
    tie_statistics,
    verify_legacy,
)


K_VALUES = [1, 4, 8, 16]
PLACEMENTS = ["source", "target", "both"]


def transform(values, case, fraction, rng):
    result = values.copy()
    n = len(result)

    if case == "integer50":
        return np.minimum(
            np.floor(50 * ndtr(values)), 49
        )

    if case == "binary":
        return (values >= 0).astype(float)

    if case == "constant":
        return np.zeros_like(values)

    if case == "near_constant":
        index = rng.integers(n)
        result[:] = 0.0
        result[index] = values[index]
        return result

    group_size = int(
        case.replace("stale", "").replace("random", "")
    )

    n_groups = int(n * fraction) // group_size

    if case.startswith("stale"):
        starts = rng.choice(
            n // group_size,
            size=n_groups,
            replace=False,
        ) * group_size

        indices = (
            starts[:, None]
            + np.arange(group_size)
        )

    else:
        indices = rng.choice(
            n,
            size=n_groups * group_size,
            replace=False,
        ).reshape(n_groups, group_size)

    result[indices] = result[indices[:, :1]]

    return result


def concentration_score(stats, n, k):
    largest_group = round(
        stats["largest_group_fraction"] * n
    )

    return float(
        stats["tie_fraction"]
        * np.log1p(max(0, largest_group - 1) / k)
    )


def evaluate(source, target, baseline, truth, metadata):
    estimates = workspace_estimates(
        source, target, K_VALUES
    )

    constant_case = (
        np.all(source == source[0])
        or np.all(target == target[0])
    )

    rows = []

    for k, estimate in estimates.items():
        s = tie_statistics(source, k)
        t = tie_statistics(target, k)

        source_score = concentration_score(
            s, len(source), k
        )

        target_score = concentration_score(
            t, len(target), k
        )

        warning = not constant_case and (
            target_score >= 0.13
            or t["adjacent_tie_fraction"] >= 0.009
        )

        rows.append({
            **metadata,
            "k": k,
            "population_te": truth,
            "estimated_te": estimate,
            "error": estimate - truth,
            "baseline_te": (
                baseline[k] if baseline is not None else None
            ),
            "delta_te": (
                estimate - baseline[k]
                if baseline is not None else None
            ),
            "source_score": source_score,
            "target_score": target_score,
            "source_tie_fraction": s["tie_fraction"],
            "target_tie_fraction": t["tie_fraction"],
            "source_adjacent_fraction": (
                s["adjacent_tie_fraction"]
            ),
            "target_adjacent_fraction": (
                t["adjacent_tie_fraction"]
            ),
            "constant_shortcut": constant_case,
            "candidate_warning": warning,
        })

    return rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=4000)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    revision, dirty = get_git_provenance()

    cases = [
        ("integer50", 1.0),
        ("binary", 1.0),
        ("constant", 1.0),
        ("near_constant", 1.0),
    ]

    for pattern in [
        "random10",
        "random50",
        "stale2",
        "stale10",
        "stale50",
    ]:
        for fraction in [0.01, 0.03, 0.075]:
            cases.append((pattern, fraction))

    rows = []

    for seed in range(
        args.seed_start,
        args.seed_start + args.seeds,
    ):
        rng = np.random.default_rng(seed)

        source = rng.normal(size=args.n)
        target = rng.normal(size=args.n)

        baseline = workspace_estimates(
            source, target, K_VALUES
        )

        if seed == args.seed_start:
            verify_legacy(source, target, baseline)

        metadata = {
            "commit": revision,
            "dirty": dirty,
            "seed": seed,
            "N": args.n,
            "embedding": 1,
        }

        rows.extend(evaluate(
            source,
            target,
            baseline,
            0.0,
            {
                **metadata,
                "case": "continuous",
                "placement": "none",
                "requested_fraction": 0.0,
            },
        ))

        for ci, (case, fraction) in enumerate(cases):
            tied_source = transform(
                source,
                case,
                fraction,
                np.random.default_rng([seed, ci, 0]),
            )

            tied_target = transform(
                target,
                case,
                fraction,
                np.random.default_rng([seed, ci, 1]),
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

                rows.extend(evaluate(
                    s,
                    t,
                    baseline,
                    0.0,
                    {
                        **metadata,
                        "case": case,
                        "placement": placement,
                        "requested_fraction": fraction,
                    },
                ))

        # Known nonzero population TE: a binary symmetric
        # channel with independent Bernoulli source.
        for noise_probability in [0.10, 0.25]:
            s = rng.integers(0, 2, size=args.n)
            t = np.empty(args.n, dtype=int)

            t[0] = rng.integers(0, 2)
            flips = (
                rng.random(args.n - 1)
                < noise_probability
            ).astype(int)

            t[1:] = s[:-1] ^ flips

            q = noise_probability

            truth = (
                np.log(2)
                + q * np.log(q)
                + (1 - q) * np.log(1 - q)
            )

            rows.extend(evaluate(
                s.astype(float),
                t.astype(float),
                None,
                truth,
                {
                    **metadata,
                    "case": f"binary_link_{q}",
                    "placement": "both",
                    "requested_fraction": 1.0,
                },
            ))

        print(
            f"Completed seed "
            f"{seed - args.seed_start + 1}/{args.seeds}",
            flush=True,
        )

    output = Path(args.output)
    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Total estimates: {len(rows)}")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()