"""Summarize zero-shot local-policy evaluation across map sizes."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def average(rows: list[dict[str, str]], key: str) -> float:
    return mean(float(row[key]) for row in rows)


def summarize(rows: list[dict[str, str]], size: int, seed: int) -> dict[str, object]:
    successes = [row for row in rows if row["success"] == "True"]
    failures = [row for row in rows if row["success"] != "True"]
    return {
        "map_size": size,
        "agent_seed": seed,
        "episodes": len(rows),
        "success_rate": len(successes) / len(rows),
        "timeout_rate": len(failures) / len(rows),
        "mean_success_steps": average(successes, "steps") if successes else math.nan,
        "mean_path_ratio": mean(
            float(row["path_length"]) / float(row["optimal_path_length"]) for row in successes
        )
        if successes
        else math.nan,
        "mean_revisits": average(rows, "revisit_count"),
        "mean_failure_revisits": average(failures, "revisit_count") if failures else math.nan,
        "mean_unique_position_ratio": average(rows, "unique_position_ratio"),
        "mean_failure_unique_position_ratio": (
            average(failures, "unique_position_ratio") if failures else math.nan
        ),
        "mean_decision_ms": 1000 * average(rows, "mean_decision_time"),
        "min_path_length": min(int(row["optimal_path_length"]) for row in rows),
        "max_path_length": max(int(row["optimal_path_length"]) for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bins-output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--sizes", nargs="+", type=int, default=[10, 15, 20])
    args = parser.parse_args()

    per_seed = []
    bins = []
    for size in args.sizes:
        for seed in args.seeds:
            path = args.results_dir / f"local5-seed{seed}-{size}x{size}.csv"
            rows = read(path)
            if len(rows) != 500:
                raise ValueError(f"{path} contains {len(rows)} rows, expected 500")
            per_seed.append(summarize(rows, size, seed))
            for name, low, high in (("5-7", 5, 7), ("8-10", 8, 10), ("11-15", 11, 15)):
                selected = [row for row in rows if low <= int(row["optimal_path_length"]) <= high]
                if not selected:
                    raise ValueError(f"{path} has no tasks in path bin {name}")
                bins.append(
                    {
                        "map_size": size,
                        "agent_seed": seed,
                        "path_bin": name,
                        "episodes": len(selected),
                        "success_rate": sum(row["success"] == "True" for row in selected)
                        / len(selected),
                    }
                )

    aggregates = []
    for size in args.sizes:
        selected = [row for row in per_seed if row["map_size"] == size]
        successes = [float(row["success_rate"]) for row in selected]
        aggregates.append(
            {
                "map_size": size,
                "seeds": len(selected),
                "mean_success_rate": mean(successes),
                "sample_std_success_rate": stdev(successes),
                "mean_path_ratio": average(selected, "mean_path_ratio"),
                "mean_failure_revisits": average(selected, "mean_failure_revisits"),
                "mean_unique_position_ratio": average(selected, "mean_unique_position_ratio"),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_seed[0]))
        writer.writeheader()
        writer.writerows(per_seed)
    with args.output.with_name("size-generalization-aggregate.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    with args.bins_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(bins[0]))
        writer.writeheader()
        writer.writerows(bins)

    for row in aggregates:
        print(
            f"{row['map_size']}x{row['map_size']}: "
            f"success={float(row['mean_success_rate']):.1%} +/- "
            f"{float(row['sample_std_success_rate']):.1%}, "
            f"path/opt={float(row['mean_path_ratio']):.3f}, "
            f"failure_revisits={float(row['mean_failure_revisits']):.2f}"
        )


if __name__ == "__main__":
    main()
