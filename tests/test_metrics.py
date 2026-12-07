import csv
import runpy
import subprocess
import sys

import numpy as np

from navigation.agents.observation import LocalObservationEncoder
from navigation.env.grid_world import Action
from navigation.evaluation.metrics import (
    EpisodeMetrics,
    compute_trajectory_statistics,
    save_metrics_csv,
)

evaluate_episode = runpy.run_path("scripts/evaluate.py")["evaluate_episode"]


def test_metrics_csv_includes_experimental_conditions_and_episode_results(tmp_path):
    metrics = EpisodeMetrics(
        map_id="map_00001",
        seed=31,
        height=4,
        width=6,
        obstacle_probability=0.2,
        optimal_path_length=7,
        agent="astar",
        episode=1,
        success=True,
        collisions=0,
        steps=7,
        path_length=7.0,
        episode_runtime=0.01,
        mean_decision_time=0.001,
        cumulative_reward=0.93,
    )
    output_path = tmp_path / "evaluation.csv"

    save_metrics_csv([metrics], output_path)

    with output_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        row = next(reader)

    assert reader.fieldnames is not None
    assert {
        "seed",
        "map_id",
        "height",
        "width",
        "obstacle_probability",
        "optimal_path_length",
        "agent",
        "episode",
        "success",
        "collisions",
        "steps",
        "path_length",
        "episode_runtime",
        "mean_decision_time",
        "cumulative_reward",
    }.issubset(reader.fieldnames)
    assert row["map_id"] == "map_00001"
    assert row["optimal_path_length"] == "7"


def test_trajectory_statistics_detects_ab_loop_without_counting_collisions():
    revisits, unique_positions, ratio = compute_trajectory_statistics(
        [(0, 0), (0, 1), (0, 0), (0, 1), (0, 1)]
    )

    assert revisits == 2
    assert unique_positions == 2
    assert ratio == 2 / 4


def test_summary_reports_missing_loop_metrics_as_nan(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text(
        "agent,success,collisions,steps,path_length,optimal_path_length,"
        "mean_decision_time,cumulative_reward\n"
        "dqn,True,0,3,3,3,0.1,1\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "scripts/summarize_results.py", "--input", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "nan" in result.stdout.lower()


def test_evaluation_tracks_clipping_over_the_full_trajectory():
    grid = np.zeros((20, 20), dtype=np.int8)
    encoder = LocalObservationEncoder(
        (20, 20),
        5,
        goal_normalization="training-scale",
        normalization_map_shape=(10, 10),
    )

    def choose_action(env):
        return Action.LEFT if env.position == (10, 10) else Action.RIGHT

    result = evaluate_episode(
        agent_name="dqn",
        episode=1,
        map_id="map_00001",
        seed=None,
        map_data=(grid, (10, 10), (10, 19)),
        obstacle_probability=0.1,
        choose_action=choose_action,
        max_steps=2,
        agent_seed=7,
        task_seed=1001,
        goal_normalization="training-scale",
        local_encoder=encoder,
    )

    assert not result.initial_goal_scale_clipped
    assert result.any_goal_scale_clipped
    assert result.clipped_observation_steps == 1
    assert result.goal_observation_steps == 2
    assert result.clipped_observation_fraction == 0.5
    assert result.manhattan_distance == 9
    assert result.detour_ratio == 1.0
