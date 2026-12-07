"""Generate the dedicated 10x10 horizon-control layout benchmark."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from navigation.env.map_generator import load_layout_dataset, random_start_goal

DATASET_SEED = 20261208
LAYOUT_COUNT = 500
SIZE = 10
OBSTACLE_PROBABILITY = 0.1


def validate(path: Path) -> None:
    layouts = load_layout_dataset(path)
    if len(layouts) != LAYOUT_COUNT:
        raise ValueError(f"{path} contains {len(layouts)} layouts, expected {LAYOUT_COUNT}.")
    for grid in layouts:
        if grid.shape != (SIZE, SIZE) or not np.isin(grid, (0, 1)).all():
            raise ValueError(f"{path} contains an invalid {SIZE}x{SIZE} layout.")
    obstacle_rate = sum(int(grid.sum()) for grid in layouts) / (LAYOUT_COUNT * SIZE * SIZE)
    if not 0.06 <= obstacle_rate <= 0.14:
        raise ValueError(f"{path} obstacle rate {obstacle_rate:.4f} is unexpected.")
    for range_seed, (lower, upper) in enumerate(((5, 15), (16, 20)), start=1):
        rng = np.random.default_rng(DATASET_SEED + range_seed)
        for index, grid in enumerate(layouts):
            try:
                random_start_goal(
                    grid,
                    min_path_length=lower,
                    max_path_length=upper,
                    rng=rng,
                )
            except ValueError as error:
                raise ValueError(
                    f"layout {index} does not support {lower}-{upper} paths"
                ) from error
    print(
        f"{path}: layouts={LAYOUT_COUNT} shape=({SIZE}, {SIZE}) "
        f"obstacle_rate={obstacle_rate:.4f} dataset_seed={DATASET_SEED}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/horizon-control/10x10/layouts.pkl"),
    )
    args = parser.parse_args()
    if not args.output.exists():
        rng = np.random.default_rng(DATASET_SEED)
        layouts = [
            (rng.random((SIZE, SIZE)) < OBSTACLE_PROBABILITY).astype(np.int8)
            for _ in range(LAYOUT_COUNT)
        ]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb") as file:
            pickle.dump(layouts, file)
    validate(args.output)


if __name__ == "__main__":
    main()
