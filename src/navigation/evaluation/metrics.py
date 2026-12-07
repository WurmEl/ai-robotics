"""Small episode-metrics record and CSV writer."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


def compute_trajectory_statistics(
    positions: list[tuple[int, int]],
) -> tuple[int, int, float]:
    """Return revisits, unique positions, and unique-position ratio."""
    if not positions:
        return 0, 0, 0.0
    visited = {positions[0]}
    revisits = 0
    path_length = 0
    for previous, current in zip(positions, positions[1:], strict=False):
        if current == previous:
            continue
        path_length += abs(current[0] - previous[0]) + abs(current[1] - previous[1])
        if current in visited:
            revisits += 1
        visited.add(current)
    return revisits, len(visited), len(visited) / max(1, path_length + 1)


@dataclass
class EpisodeMetrics:
    map_id: str
    seed: int | None
    height: int
    width: int
    obstacle_probability: float
    optimal_path_length: int
    agent: str
    episode: int
    success: bool
    collisions: int
    steps: int
    path_length: float
    episode_runtime: float
    mean_decision_time: float
    cumulative_reward: float
    revisit_count: int = 0
    unique_positions: int = 0
    unique_position_ratio: float = 0.0
    training_episodes: int | None = None
    training_runtime: float | None = None
    agent_seed: int | None = None
    task_seed: int | None = None
    goal_normalization: str = "map"
    goal_scale_clipped: bool = False
    initial_goal_scale_clipped: bool = False
    any_goal_scale_clipped: bool = False
    clipped_observation_steps: int = 0
    goal_observation_steps: int = 0
    clipped_observation_fraction: float = 0.0
    initial_delta_row: int | None = None
    initial_delta_col: int | None = None
    initial_goal_vector_row: float | None = None
    initial_goal_vector_col: float | None = None
    initial_goal_vector_norm: float | None = None
    manhattan_distance: int | None = None
    detour_ratio: float | None = None


def save_metrics_csv(
    metrics: Iterable[EpisodeMetrics],
    path: str | Path,
) -> None:
    """Write episode results to a CSV file, replacing any existing file."""
    rows = [asdict(item) for item in metrics]
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(EpisodeMetrics.__dataclass_fields__)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
