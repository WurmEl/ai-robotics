"""Summarize the unclipped 10x10 horizon-control benchmark."""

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


def summarize(rows: list[dict[str, str]], path_range: str, seed: int) -> dict[str, object]:
    successes = [row for row in rows if row["success"] == "True"]
    failures = [row for row in rows if row["success"] != "True"]
    if any(
        row["initial_goal_scale_clipped"] != "False"
        or row["any_goal_scale_clipped"] != "False"
        or int(row["clipped_observation_steps"]) != 0
        or float(row["clipped_observation_fraction"]) != 0.0
        for row in rows
    ):
        raise ValueError(f"Clipping invariant failed for {path_range}, seed {seed}.")
    return {
        "path_range": path_range,
        "map_size": 10,
        "agent_seed": seed,
        "task_count": len(rows),
        "success_rate": len(successes) / len(rows),
        "timeout_rate": len(failures) / len(rows),
        "mean_success_steps": average(successes, "steps") if successes else math.nan,
        "mean_success_path_ratio": mean(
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
        "mean_manhattan_distance": average(rows, "manhattan_distance"),
        "mean_detour_ratio": average(rows, "detour_ratio"),
        "mean_clipped_observation_fraction": average(rows, "clipped_observation_fraction"),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detour-output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--ranges", nargs="+", default=["5-15", "16-20"])
    args = parser.parse_args()

    per_seed: list[dict[str, object]] = []
    detour_rows: list[dict[str, object]] = []
    for path_range in args.ranges:
        lower, upper = (int(value) for value in path_range.split("-", maxsplit=1))
        for seed in args.seeds:
            path = args.results_dir / f"local5-seed{seed}-10x10-{lower}-{upper}-training-scale.csv"
            rows = read(path)
            if len(rows) != 500:
                raise ValueError(f"{path} contains {len(rows)} rows, expected 500.")
            per_seed.append(summarize(rows, path_range, seed))
            for label, predicate in (
                ("1.0-1.2", lambda ratio: 1.0 <= ratio < 1.2),
                ("1.2-1.5", lambda ratio: 1.2 <= ratio <= 1.5),
                (">1.5", lambda ratio: ratio > 1.5),
            ):
                subset = [row for row in rows if predicate(float(row["detour_ratio"]))]
                detour_rows.append(
                    {
                        "path_range": path_range,
                        "agent_seed": seed,
                        "detour_bin": label,
                        "task_count": len(subset),
                        "success_rate": (
                            sum(row["success"] == "True" for row in subset) / len(subset)
                            if subset
                            else math.nan
                        ),
                        "mean_optimal_path": (
                            average(subset, "optimal_path_length") if subset else math.nan
                        ),
                    }
                )

    aggregate: list[dict[str, object]] = []
    for path_range in args.ranges:
        selected = [row for row in per_seed if row["path_range"] == path_range]
        success_rates = [float(row["success_rate"]) for row in selected]
        aggregate.append(
            {
                "path_range": path_range,
                "map_size": 10,
                "seeds": len(selected),
                "task_count_per_seed": selected[0]["task_count"],
                "mean_success_rate": mean(success_rates),
                "sample_std_success_rate": stdev(success_rates),
                "mean_timeout_rate": average(selected, "timeout_rate"),
                "mean_success_steps": average(selected, "mean_success_steps"),
                "mean_success_path_ratio": average(selected, "mean_success_path_ratio"),
                "mean_revisits": average(selected, "mean_revisits"),
                "mean_failure_revisits": average(selected, "mean_failure_revisits"),
                "mean_unique_position_ratio": average(selected, "mean_unique_position_ratio"),
                "mean_failure_unique_position_ratio": average(
                    selected, "mean_failure_unique_position_ratio"
                ),
                "mean_manhattan_distance": average(selected, "mean_manhattan_distance"),
                "mean_detour_ratio": average(selected, "mean_detour_ratio"),
                "mean_clipped_observation_fraction": average(
                    selected, "mean_clipped_observation_fraction"
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, per_seed)
    write_csv(args.detour_output, detour_rows)
    write_csv(args.output.with_name("horizon-control-aggregate.csv"), aggregate)
    for row in aggregate:
        print(
            f"{row['path_range']}: success={float(row['mean_success_rate']):.1%} +/- "
            f"{float(row['sample_std_success_rate']):.1%}, "
            f"detour={float(row['mean_detour_ratio']):.3f}"
        )


if __name__ == "__main__":
    main()
