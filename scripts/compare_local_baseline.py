"""Compare full-map and local-observation benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch


def _number(rows: list[dict[str, str]], name: str) -> float:
    values = [float(row[name]) for row in rows if row.get(name, "") != ""]
    return mean(values) if values else float("nan")


def summarize(
    evaluation_path: Path,
    training_path: Path,
    model_path: Path,
    label: str,
) -> dict[str, float | str]:
    with evaluation_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with training_path.open(newline="", encoding="utf-8") as file:
        training_rows = list(csv.DictReader(file))
    successes = [row for row in rows if row["success"] == "True"]
    failures = [row for row in rows if row["success"] != "True"]
    path_ratios = [
        float(row["path_length"]) / float(row["optimal_path_length"]) for row in successes
    ]
    checkpoint = torch.load(model_path, map_location="cpu")
    trainable_parameters = sum(value.numel() for value in checkpoint["q_network"].values())
    return {
        "configuration": label,
        "success_rate": len(successes) / len(rows),
        "timeout_rate": len(failures) / len(rows),
        "mean_success_steps": _number(successes, "steps") if successes else float("nan"),
        "mean_path_ratio": mean(path_ratios) if path_ratios else float("nan"),
        "mean_collisions": _number(rows, "collisions"),
        "mean_failure_collisions": _number(failures, "collisions") if failures else float("nan"),
        "mean_revisits": _number(rows, "revisit_count"),
        "mean_failure_revisits": (_number(failures, "revisit_count") if failures else float("nan")),
        "mean_success_revisits": (
            _number(successes, "revisit_count") if successes else float("nan")
        ),
        "mean_unique_position_ratio": _number(rows, "unique_position_ratio"),
        "mean_success_unique_position_ratio": (
            _number(successes, "unique_position_ratio") if successes else float("nan")
        ),
        "mean_failure_unique_position_ratio": (
            _number(failures, "unique_position_ratio") if failures else float("nan")
        ),
        "mean_decision_ms": 1000.0 * _number(rows, "mean_decision_time"),
        "environment_steps": int(float(training_rows[-1]["environment_steps"])),
        "gradient_updates": int(float(training_rows[-1].get("gradient_updates", "0") or 0)),
        "trainable_parameters": trainable_parameters,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-evaluation", type=Path, required=True)
    parser.add_argument("--full-training", type=Path, required=True)
    parser.add_argument("--full-model", type=Path, required=True)
    parser.add_argument("--local-evaluation", type=Path, required=True)
    parser.add_argument("--local-training", type=Path, required=True)
    parser.add_argument("--local-model", type=Path, required=True)
    parser.add_argument("--local-label", default="Local 7x7 CNN")
    parser.add_argument("--additional-evaluation", type=Path, default=None)
    parser.add_argument("--additional-training", type=Path, default=None)
    parser.add_argument("--additional-model", type=Path, default=None)
    parser.add_argument("--additional-label", default="Local CNN")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        summarize(args.full_evaluation, args.full_training, args.full_model, "Full CNN"),
        summarize(args.local_evaluation, args.local_training, args.local_model, args.local_label),
    ]
    additional = (
        args.additional_evaluation,
        args.additional_training,
        args.additional_model,
    )
    if any(value is not None for value in additional):
        if not all(value is not None for value in additional):
            parser.error("additional evaluation, training, and model paths are required together")
        rows.append(
            summarize(
                args.additional_evaluation,
                args.additional_training,
                args.additional_model,
                args.additional_label,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"{'Configuration':<16}{'Success':>10}{'Timeout':>10}"
        f"{'Success steps':>15}{'Path/opt':>10}{'Revisits':>10}"
        f"{'Failure rev.':>13}{'Unique ratio':>14}{'Parameters':>14}"
    )
    for row in rows:
        print(
            f"{row['configuration']:<16}{row['success_rate']:>10.1%}"
            f"{row['timeout_rate']:>10.1%}{row['mean_success_steps']:>15.2f}"
            f"{row['mean_path_ratio']:>10.3f}{row['mean_revisits']:>10.2f}"
            f"{row['mean_failure_revisits']:>13.2f}"
            f"{row['mean_unique_position_ratio']:>14.3f}"
            f"{row['trainable_parameters']:>14,.0f}"
        )
        print(
            f"  {row['configuration']}: environment_steps={row['environment_steps']} "
            f"gradient_updates={row['gradient_updates']} "
            f"mean_collisions={row['mean_collisions']:.2f} "
            f"decision_ms={row['mean_decision_ms']:.3f} "
            f"success_revisits={row['mean_success_revisits']:.2f} "
            f"failure_revisits={row['mean_failure_revisits']:.2f} "
            f"success_unique_ratio={row['mean_success_unique_position_ratio']:.3f} "
            f"failure_unique_ratio={row['mean_failure_unique_position_ratio']:.3f}"
        )
    print(f"Saved comparison report to {args.output}")


if __name__ == "__main__":
    main()
