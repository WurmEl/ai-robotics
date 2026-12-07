"""Create and validate frozen layout datasets for size generalization."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from navigation.env.map_generator import generate_layout_dataset, load_layout_dataset

DATASET_SEEDS = {10: 1010, 15: 1515, 20: 2020}


def validate(path: Path, size: int) -> None:
    layouts = load_layout_dataset(path)
    if len(layouts) != 500:
        raise ValueError(f"{path} contains {len(layouts)} layouts, expected 500")
    for grid in layouts:
        if grid.shape != (size, size) or not np.isin(grid, (0, 1)).all():
            raise ValueError(f"{path} contains an invalid {size}x{size} layout")
    obstacle_rate = sum(int(grid.sum()) for grid in layouts) / (500 * size * size)
    if not 0.06 <= obstacle_rate <= 0.14:
        raise ValueError(f"{path} obstacle rate {obstacle_rate:.4f} is unexpected")
    print(
        f"{path}: layouts=500 shape=({size}, {size}) "
        f"obstacle_rate={obstacle_rate:.4f} seed={DATASET_SEEDS[size]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("data/size-generalization"))
    args = parser.parse_args()
    for size, seed in DATASET_SEEDS.items():
        path = args.output_root / f"{size}x{size}" / "layouts.pkl"
        if not path.exists():
            generate_layout_dataset(
                500,
                size,
                size,
                obstacle_probability=0.1,
                min_path_length=5,
                max_path_length=15,
                save_path=path,
                seed=seed,
            )
        validate(path, size)


if __name__ == "__main__":
    main()
