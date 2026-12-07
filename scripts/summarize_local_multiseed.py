"""Aggregate local-observation benchmark results across agent seeds."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import torch


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _avg(rows: list[dict[str, str]], key: str) -> float:
    return mean(float(row[key]) for row in rows)


def _best_validation(training: list[dict[str, str]]) -> dict[str, str]:
    best: dict[str, str] | None = None
    best_success = -1.0
    for row in training:
        if not row.get("validation_success_rate"):
            continue
        success = float(row["validation_success_rate"])
        if success > best_success:
            best = row
            best_success = success
    if best is None:
        raise ValueError("training log contains no validation rows")
    return best


def _parameters(path: Path) -> int:
    checkpoint = torch.load(path, map_location="cpu")
    return sum(value.numel() for value in checkpoint["q_network"].values())


def summarize_run(
    results_dir: Path,
    models_dir: Path,
    window: int,
    seed: int,
    architecture: str,
) -> dict[str, object]:
    suffix = "-pooled" if architecture == "pooled" else ""
    prefix = f"local{window}{suffix}-cnn-seed{seed}"
    evaluation = _read(results_dir / f"{prefix}-test.csv")
    training = _read(results_dir / f"{prefix}-training.csv")
    if len(evaluation) != 500:
        raise ValueError(f"{prefix} evaluation has {len(evaluation)} rows, expected 500")
    successes = [row for row in evaluation if row["success"] == "True"]
    failures = [row for row in evaluation if row["success"] != "True"]
    best = _best_validation(training)
    learning = {
        f"validation_success_{episode}": next(
            (
                float(row["validation_success_rate"])
                for row in training
                if row.get("episode") == str(episode) and row.get("validation_success_rate")
            ),
            math.nan,
        )
        for episode in (500, 1000, 1500, 2000)
    }
    checkpoint = torch.load(models_dir / f"{prefix}-best.pt", map_location="cpu")
    if (
        checkpoint.get("observation_mode") != "local"
        or int(checkpoint.get("local_window_size", -1)) != window
        or checkpoint.get("local_architecture", "standard") != architecture
    ):
        raise ValueError(f"{prefix} checkpoint metadata is incompatible")
    return {
        "window": window,
        "architecture": architecture,
        "seed": seed,
        "success_rate": len(successes) / len(evaluation),
        "timeout_rate": len(failures) / len(evaluation),
        "mean_success_steps": (_avg(successes, "steps") if successes else math.nan),
        "mean_path_ratio": mean(
            float(row["path_length"]) / float(row["optimal_path_length"]) for row in successes
        )
        if successes
        else math.nan,
        "mean_revisits": _avg(evaluation, "revisit_count"),
        "mean_failure_revisits": _avg(failures, "revisit_count") if failures else math.nan,
        "mean_unique_position_ratio": _avg(evaluation, "unique_position_ratio"),
        "mean_failure_unique_position_ratio": (
            _avg(failures, "unique_position_ratio") if failures else math.nan
        ),
        "environment_steps": int(float(training[-1]["environment_steps"])),
        "gradient_updates": int(float(training[-1]["gradient_updates"])),
        "trainable_parameters": _parameters(models_dir / f"{prefix}-best.pt"),
        "best_validation_success": float(best["validation_success_rate"]),
        "best_validation_episode": int(best["episode"]),
        "best_validation_timeout": float(best["validation_timeout_rate"]),
        "best_validation_path_ratio": float(best["validation_mean_path_ratio"]),
        **learning,
    }


def paired_counts(results_dir: Path, seed: int, architecture: str) -> dict[str, int]:
    suffix = "-pooled" if architecture == "pooled" else ""
    five = _read(results_dir / f"local5{suffix}-cnn-seed{seed}-test.csv")
    seven = _read(results_dir / f"local7{suffix}-cnn-seed{seed}-test.csv")
    if len(five) != len(seven) or [row["map_id"] for row in five] != [
        row["map_id"] for row in seven
    ]:
        raise ValueError(f"paired task IDs differ for seed {seed}")
    return {
        "seed": seed,
        "both_succeed": sum(
            a["success"] == "True" and b["success"] == "True"
            for a, b in zip(five, seven, strict=True)
        ),
        "both_fail": sum(
            a["success"] != "True" and b["success"] != "True"
            for a, b in zip(five, seven, strict=True)
        ),
        "five_only_succeeds": sum(
            a["success"] == "True" and b["success"] != "True"
            for a, b in zip(five, seven, strict=True)
        ),
        "seven_only_succeeds": sum(
            a["success"] != "True" and b["success"] == "True"
            for a, b in zip(five, seven, strict=True)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-output", type=Path, required=True)
    parser.add_argument("--architecture", choices=("standard", "pooled"), default="standard")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    args = parser.parse_args()

    runs = [
        summarize_run(args.results_dir, args.models_dir, window, seed, args.architecture)
        for window in (5, 7)
        for seed in args.seeds
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)

    aggregates = []
    for window in (5, 7):
        selected = [row for row in runs if row["window"] == window]
        successes = [float(row["success_rate"]) for row in selected]
        aggregates.append(
            {
                "architecture": args.architecture,
                "window": window,
                "seeds": len(selected),
                "mean_success_rate": mean(successes),
                "sample_std_success_rate": stdev(successes) if len(successes) > 1 else math.nan,
                "mean_timeout_rate": _avg(selected, "timeout_rate"),
                "mean_path_ratio": _avg(selected, "mean_path_ratio"),
                "mean_failure_revisits": _avg(selected, "mean_failure_revisits"),
                "mean_unique_position_ratio": _avg(selected, "mean_unique_position_ratio"),
                "mean_environment_steps": _avg(selected, "environment_steps"),
                "mean_gradient_updates": _avg(selected, "gradient_updates"),
            }
        )
    aggregate_path = args.output.with_name(
        args.output.stem.replace("summary", "aggregate") + args.output.suffix
    )
    with aggregate_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)

    paired = [paired_counts(args.results_dir, seed, args.architecture) for seed in args.seeds]
    with args.paired_output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)

    print("Per-seed results")
    for row in runs:
        print(
            f"{row['window']}x{row['window']} seed {row['seed']}: "
            f"success={float(row['success_rate']):.1%} "
            f"timeout={float(row['timeout_rate']):.1%} "
            f"path/opt={float(row['mean_path_ratio']):.3f} "
            f"failure_revisits={float(row['mean_failure_revisits']):.2f} "
            f"unique={float(row['mean_unique_position_ratio']):.3f} "
            f"steps={row['environment_steps']} updates={row['gradient_updates']} "
            f"best_validation={float(row['best_validation_success']):.1%} "
            f"best_episode={row['best_validation_episode']}"
        )
    print("Aggregate results")
    for row in aggregates:
        print(
            f"{row['window']}x{row['window']}: "
            f"mean_success={float(row['mean_success_rate']):.1%} "
            f"std={float(row['sample_std_success_rate']):.1%} "
            f"mean_path/opt={float(row['mean_path_ratio']):.3f} "
            f"mean_failure_revisits={float(row['mean_failure_revisits']):.2f}"
        )
    print("Paired task results")
    for row in paired:
        print(row)


if __name__ == "__main__":
    main()
