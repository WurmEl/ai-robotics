"""Compare visited-memory Local 5x5 models with the existing baseline."""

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


def summarize(
    rows: list[dict[str, str]], label: str, seed: int, path_range: str
) -> dict[str, object]:
    successes = [row for row in rows if row["success"] == "True"]
    failures = [row for row in rows if row["success"] != "True"]
    if label == "visited" and any(
        row["any_goal_scale_clipped"] != "False" or int(row["clipped_observation_steps"]) != 0
        for row in rows
    ):
        raise ValueError(f"Goal clipping detected in {label}, seed {seed}, range {path_range}.")
    return {
        "model": label,
        "agent_seed": seed,
        "path_range": path_range,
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visited-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-horizon-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    args = parser.parse_args()

    per_seed: list[dict[str, object]] = []
    for seed in args.seeds:
        visited_normal = read(args.visited_dir / f"local5-visited-cnn-seed{seed}-test.csv")
        baseline_normal = read(args.baseline_dir / f"local5-cnn-seed{seed}-test.csv")
        per_seed.extend(
            (
                summarize(visited_normal, "visited", seed, "normal-5-15"),
                summarize(baseline_normal, "memoryless", seed, "normal-5-15"),
            )
        )
        for lower, upper in ((5, 15), (16, 20)):
            visited_rows = read(
                args.visited_dir / f"local5-visited-cnn-seed{seed}-horizon-{lower}-{upper}.csv"
            )
            baseline_rows = read(
                args.baseline_horizon_dir
                / f"local5-seed{seed}-10x10-{lower}-{upper}-training-scale.csv"
            )
            path_range = f"horizon-{lower}-{upper}"
            per_seed.extend(
                (
                    summarize(visited_rows, "visited", seed, path_range),
                    summarize(baseline_rows, "memoryless", seed, path_range),
                )
            )

    aggregate: list[dict[str, object]] = []
    for model in ("memoryless", "visited"):
        for path_range in ("normal-5-15", "horizon-5-15", "horizon-16-20"):
            selected = [
                row for row in per_seed if row["model"] == model and row["path_range"] == path_range
            ]
            rates = [float(row["success_rate"]) for row in selected]
            aggregate.append(
                {
                    "model": model,
                    "path_range": path_range,
                    "seeds": len(selected),
                    "mean_success_rate": mean(rates),
                    "sample_std_success_rate": stdev(rates),
                    "mean_timeout_rate": average(selected, "timeout_rate"),
                    "mean_success_steps": average(selected, "mean_success_steps"),
                    "mean_path_ratio": average(selected, "mean_path_ratio"),
                    "mean_revisits": average(selected, "mean_revisits"),
                    "mean_failure_revisits": average(selected, "mean_failure_revisits"),
                    "mean_unique_position_ratio": average(selected, "mean_unique_position_ratio"),
                    "mean_failure_unique_position_ratio": average(
                        selected, "mean_failure_unique_position_ratio"
                    ),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_seed[0]))
        writer.writeheader()
        writer.writerows(per_seed)
    aggregate_path = args.output.with_name("visited-memory-aggregate.csv")
    with aggregate_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    for row in aggregate:
        print(
            f"{row['model']} {row['path_range']}: "
            f"{float(row['mean_success_rate']):.1%} +/- "
            f"{float(row['sample_std_success_rate']):.1%}"
        )


if __name__ == "__main__":
    main()
