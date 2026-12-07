"""Summarize zero-shot navigation performance beyond the training horizon."""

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


def episode_summary(rows: list[dict[str, str]], path_range: str, seed: int) -> dict[str, object]:
    successes = [row for row in rows if row["success"] == "True"]
    failures = [row for row in rows if row["success"] != "True"]
    return {
        "path_range": path_range,
        "map_size": 20,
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
        "initial_clipping_fraction": mean(
            row["initial_goal_scale_clipped"] == "True" for row in rows
        ),
        "any_clipping_fraction": mean(row["any_goal_scale_clipped"] == "True" for row in rows),
        "mean_clipped_observation_fraction": average(rows, "clipped_observation_fraction"),
        "mean_clipped_observation_steps": average(rows, "clipped_observation_steps"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clipping-output", type=Path, required=True)
    parser.add_argument("--outcome-output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument(
        "--ranges",
        nargs="+",
        default=["5-15", "16-20", "21-25", "26-30"],
    )
    args = parser.parse_args()

    per_seed: list[dict[str, object]] = []
    clipping: list[dict[str, object]] = []
    outcomes: list[dict[str, object]] = []

    for path_range in args.ranges:
        lower, upper = (int(value) for value in path_range.split("-", maxsplit=1))
        for seed in args.seeds:
            path = args.results_dir / f"local5-seed{seed}-20x20-{lower}-{upper}-training-scale.csv"
            rows = read(path)
            if len(rows) != 500:
                raise ValueError(f"{path} contains {len(rows)} rows, expected 500")
            per_seed.append(episode_summary(rows, path_range, seed))
            clipping.append(
                {
                    "path_range": path_range,
                    "agent_seed": seed,
                    "episodes": len(rows),
                    "initial_clipping_fraction": mean(
                        row["initial_goal_scale_clipped"] == "True" for row in rows
                    ),
                    "any_clipping_fraction": mean(
                        row["any_goal_scale_clipped"] == "True" for row in rows
                    ),
                    "mean_clipped_observation_steps": average(rows, "clipped_observation_steps"),
                    "mean_goal_observation_steps": average(rows, "goal_observation_steps"),
                    "mean_clipped_observation_fraction": average(
                        rows, "clipped_observation_fraction"
                    ),
                }
            )
            for clipped in (False, True):
                subset = [row for row in rows if row["any_goal_scale_clipped"] == str(clipped)]
                successes = sum(row["success"] == "True" for row in subset)
                outcomes.append(
                    {
                        "path_range": path_range,
                        "agent_seed": seed,
                        "clipping_group": "ever-clipped" if clipped else "never-clipped",
                        "episodes": len(subset),
                        "success_rate": successes / len(subset) if subset else math.nan,
                    }
                )

    aggregate: list[dict[str, object]] = []
    for path_range in args.ranges:
        selected = [row for row in per_seed if row["path_range"] == path_range]
        success_rates = [float(row["success_rate"]) for row in selected]
        aggregate.append(
            {
                "path_range": path_range,
                "map_size": 20,
                "seeds": len(selected),
                "mean_success_rate": mean(success_rates),
                "sample_std_success_rate": stdev(success_rates),
                "mean_timeout_rate": average(selected, "timeout_rate"),
                "mean_success_steps": average(selected, "mean_success_steps"),
                "mean_path_ratio": average(selected, "mean_path_ratio"),
                "mean_revisits": average(selected, "mean_revisits"),
                "mean_failure_revisits": average(selected, "mean_failure_revisits"),
                "mean_unique_position_ratio": average(selected, "mean_unique_position_ratio"),
                "mean_failure_unique_position_ratio": average(
                    selected, "mean_failure_unique_position_ratio"
                ),
                "mean_initial_clipping_fraction": average(selected, "initial_clipping_fraction"),
                "mean_any_clipping_fraction": average(selected, "any_clipping_fraction"),
                "mean_clipped_observation_fraction": average(
                    selected, "mean_clipped_observation_fraction"
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (args.output, per_seed),
        (args.clipping_output, clipping),
        (args.outcome_output, outcomes),
    ):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    aggregate_path = args.output.with_name("path-generalization-aggregate.csv")
    with aggregate_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)

    for row in aggregate:
        print(
            f"{row['path_range']}: success={float(row['mean_success_rate']):.1%} +/- "
            f"{float(row['sample_std_success_rate']):.1%}, "
            f"ever-clipped={float(row['mean_any_clipping_fraction']):.1%}"
        )


if __name__ == "__main__":
    main()
