"""Create a four-row standard-versus-pooled capacity comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--pooled", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    for architecture, path in (("standard", args.standard), ("pooled", args.pooled)):
        with path.open(newline="", encoding="utf-8") as file:
            aggregate = list(csv.DictReader(file))
        for row in aggregate:
            rows.append(
                {
                    "architecture": architecture,
                    "window": row["window"],
                    "parameters": (
                        "224516"
                        if architecture == "pooled"
                        else ("224516" if row["window"] == "5" else "421124")
                    ),
                    "seeds": row["seeds"],
                    "mean_success_rate": row["mean_success_rate"],
                    "sample_std_success_rate": row["sample_std_success_rate"],
                    "mean_path_ratio": row["mean_path_ratio"],
                    "mean_failure_revisits": row["mean_failure_revisits"],
                    "mean_unique_position_ratio": row["mean_unique_position_ratio"],
                    "mean_environment_steps": row["mean_environment_steps"],
                    "mean_gradient_updates": row["mean_gradient_updates"],
                }
            )

    rows.sort(key=lambda row: (row["architecture"], int(row["window"])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['architecture']} {row['window']}x{row['window']}: "
            f"success={float(row['mean_success_rate']):.1%} +/- "
            f"{float(row['sample_std_success_rate']):.1%}, "
            f"parameters={row['parameters']}"
        )


if __name__ == "__main__":
    main()
