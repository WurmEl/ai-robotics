"""Compare map-relative and training-scale goal normalization results."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def avg(rows: list[dict[str, str]], key: str) -> float:
    return mean(float(row[key]) for row in rows)


def summary(rows: list[dict[str, str]], size: int, seed: int, mode: str) -> dict[str, object]:
    successes = [row for row in rows if row["success"] == "True"]
    failures = [row for row in rows if row["success"] != "True"]
    return {
        "map_size": size,
        "agent_seed": seed,
        "normalization": mode,
        "episodes": len(rows),
        "success_rate": len(successes) / len(rows),
        "timeout_rate": len(failures) / len(rows),
        "mean_success_steps": avg(successes, "steps") if successes else math.nan,
        "mean_path_ratio": mean(
            float(row["path_length"]) / float(row["optimal_path_length"]) for row in successes
        )
        if successes
        else math.nan,
        "mean_revisits": avg(rows, "revisit_count"),
        "mean_failure_revisits": avg(failures, "revisit_count") if failures else math.nan,
        "mean_unique_position_ratio": avg(rows, "unique_position_ratio"),
        "mean_failure_unique_position_ratio": (
            avg(failures, "unique_position_ratio") if failures else math.nan
        ),
        "mean_decision_ms": 1000 * avg(rows, "mean_decision_time"),
        "clipping_fraction": sum(row["goal_scale_clipped"] == "True" for row in rows) / len(rows),
        "mean_abs_delta_row": mean(abs(int(row["initial_delta_row"])) for row in rows),
        "mean_abs_delta_col": mean(abs(int(row["initial_delta_col"])) for row in rows),
        "mean_goal_vector_norm": avg(rows, "initial_goal_vector_norm"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unclipped-output", type=Path, required=True)
    parser.add_argument("--distribution-output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--sizes", nargs="+", type=int, default=[10, 15, 20])
    args = parser.parse_args()

    per_seed: list[dict[str, object]] = []
    unclipped: list[dict[str, object]] = []
    distributions: list[dict[str, object]] = []
    aggregate: list[dict[str, object]] = []
    path_bins: list[dict[str, object]] = []

    for size in args.sizes:
        for seed in args.seeds:
            mode_rows: dict[str, list[dict[str, str]]] = {}
            for mode in ("map", "training-scale"):
                path = args.results_dir / f"local5-seed{seed}-{size}x{size}-{mode}.csv"
                rows = read(path)
                if len(rows) != 500:
                    raise ValueError(f"{path} contains {len(rows)} rows, expected 500")
                mode_rows[mode] = rows
                per_seed.append(summary(rows, size, seed, mode))
                for lower, upper in ((5, 7), (8, 10), (11, 15)):
                    bin_rows = [
                        row for row in rows if lower <= int(row["optimal_path_length"]) <= upper
                    ]
                    path_bins.append(
                        {
                            "map_size": size,
                            "agent_seed": seed,
                            "normalization": mode,
                            "path_bin": f"{lower}-{upper}",
                            "episodes": len(bin_rows),
                            "success_rate": sum(row["success"] == "True" for row in bin_rows)
                            / len(bin_rows),
                        }
                    )

            map_rows = mode_rows["map"]
            training_rows = mode_rows["training-scale"]
            if [
                (row["map_id"], row["initial_delta_row"], row["initial_delta_col"])
                for row in map_rows
            ] != [
                (row["map_id"], row["initial_delta_row"], row["initial_delta_col"])
                for row in training_rows
            ]:
                raise ValueError(
                    f"task mismatch between normalization modes for {size} seed {seed}"
                )

            selected = [
                index
                for index, row in enumerate(map_rows)
                if abs(int(row["initial_delta_row"])) <= 9
                and abs(int(row["initial_delta_col"])) <= 9
            ]
            for mode in ("map", "training-scale"):
                rows = [mode_rows[mode][index] for index in selected]
                successes = sum(row["success"] == "True" for row in rows)
                unclipped.append(
                    {
                        "map_size": size,
                        "agent_seed": seed,
                        "normalization": mode,
                        "episodes": len(rows),
                        "success_rate": successes / len(rows),
                    }
                )

        for mode in ("map", "training-scale"):
            selected = [
                row for row in per_seed if row["map_size"] == size and row["normalization"] == mode
            ]
            success_rates = [float(row["success_rate"]) for row in selected]
            aggregate.append(
                {
                    "map_size": size,
                    "normalization": mode,
                    "seeds": len(selected),
                    "mean_success_rate": mean(success_rates),
                    "sample_std_success_rate": stdev(success_rates),
                    "mean_path_ratio": avg(selected, "mean_path_ratio"),
                    "mean_failure_revisits": avg(selected, "mean_failure_revisits"),
                    "mean_unique_position_ratio": avg(selected, "mean_unique_position_ratio"),
                    "mean_clipping_fraction": avg(selected, "clipping_fraction"),
                }
            )

    for size in args.sizes:
        for mode in ("map", "training-scale"):
            rows = [
                row for row in per_seed if row["map_size"] == size and row["normalization"] == mode
            ]
            distributions.append(
                {
                    "map_size": size,
                    "normalization": mode,
                    "mean_abs_delta_row": avg(rows, "mean_abs_delta_row"),
                    "mean_abs_delta_col": avg(rows, "mean_abs_delta_col"),
                    "mean_goal_vector_norm": avg(rows, "mean_goal_vector_norm"),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (args.output, per_seed),
        (args.unclipped_output, unclipped),
        (args.distribution_output, distributions),
    ):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with args.output.with_name("normalization-aggregate.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    with args.output.with_name("normalization-path-bins.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(path_bins[0]))
        writer.writeheader()
        writer.writerows(path_bins)

    for row in aggregate:
        print(
            f"{row['map_size']}x{row['map_size']} {row['normalization']}: "
            f"success={float(row['mean_success_rate']):.1%} +/- "
            f"{float(row['sample_std_success_rate']):.1%}, "
            f"clipped={float(row['mean_clipping_fraction']):.1%}"
        )


if __name__ == "__main__":
    main()
