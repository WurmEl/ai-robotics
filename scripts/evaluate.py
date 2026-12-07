"""Evaluate A* and/or DQN on the same generated static maps."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from functools import partial

import numpy as np
import torch

from navigation.agents.astar_agent import AStarAgent
from navigation.agents.dqn_agent import DQNAgent
from navigation.agents.imitation_agent import ImitationAgent
from navigation.agents.observation import LocalObservation, LocalObservationEncoder
from navigation.env.grid_world import Action, GridWorldEnv, GridWorldState
from navigation.env.map_generator import (
    MapData,
    bfs_distance,
    generate_grid,
    load_layout_dataset,
    random_start_goal,
)
from navigation.evaluation.metrics import (
    EpisodeMetrics,
    compute_trajectory_statistics,
    save_metrics_csv,
)


def _choose_astar_action(agent: AStarAgent, env: GridWorldEnv) -> Action | None:
    return agent.select_action(env.grid, env.position, env.goal)


def _choose_dqn_action(agent: DQNAgent, env: GridWorldEnv) -> Action:
    return agent.select_action(env.get_state(), explore=False)


def _choose_imitation_action(agent: ImitationAgent, env: GridWorldEnv) -> Action:
    return agent.select_action(env.get_state())


def evaluate_episode(
    agent_name: str,
    episode: int,
    map_id: str,
    seed: int | None,
    map_data: MapData,
    obstacle_probability: float,
    choose_action: Callable[[GridWorldEnv], Action | None],
    max_steps: int,
    *,
    agent_seed: int | None = None,
    task_seed: int | None = None,
    goal_normalization: str = "map",
    local_encoder: LocalObservationEncoder | None = None,
    observation_provider: Callable[[GridWorldState], LocalObservation] | None = None,
) -> EpisodeMetrics:
    grid, start, goal = map_data
    optimal_path_length = bfs_distance(grid, start, goal)
    if optimal_path_length is None:
        raise ValueError(f"Evaluation map {map_id} has no valid path from start to goal.")

    env = GridWorldEnv(grid, start, goal, max_steps=max_steps)
    manhattan_distance = abs(goal[0] - start[0]) + abs(goal[1] - start[1])
    state = env.reset()

    def encode_local(current_state: GridWorldState) -> LocalObservation | None:
        if observation_provider is not None:
            return observation_provider(current_state)
        if local_encoder is not None:
            return local_encoder.encode(current_state)
        return None

    initial_observation = encode_local(state)
    clipped_observation_steps = 0
    goal_observation_steps = 0
    decision_times: list[float] = []
    path_length = 0.0
    positions = [state.position]
    cumulative_reward = 0.0
    episode_started = time.perf_counter()

    while not env.done:
        current_observation = encode_local(state)
        if current_observation is not None:
            goal_observation_steps += 1
            clipped_observation_steps += int(current_observation.goal_scale_clipped)
        decision_started = time.perf_counter()
        action = choose_action(env)
        decision_times.append(time.perf_counter() - decision_started)
        if action is None:
            break
        previous_position = state.position
        state, reward, _, _ = env.step(action)
        if state.position != previous_position:
            positions.append(state.position)
        path_length += abs(state.position[0] - previous_position[0])
        path_length += abs(state.position[1] - previous_position[1])
        cumulative_reward += reward

    episode_runtime = time.perf_counter() - episode_started
    revisit_count, unique_positions, unique_position_ratio = compute_trajectory_statistics(
        positions
    )
    return EpisodeMetrics(
        map_id=map_id,
        seed=seed,
        height=int(grid.shape[0]),
        width=int(grid.shape[1]),
        obstacle_probability=obstacle_probability,
        optimal_path_length=optimal_path_length,
        agent=agent_name,
        episode=episode,
        success=state.position == goal,
        collisions=env.collisions,
        steps=state.steps,
        path_length=path_length,
        episode_runtime=episode_runtime,
        mean_decision_time=(sum(decision_times) / len(decision_times) if decision_times else 0.0),
        cumulative_reward=cumulative_reward,
        revisit_count=revisit_count,
        unique_positions=unique_positions,
        unique_position_ratio=unique_position_ratio,
        agent_seed=agent_seed,
        task_seed=task_seed,
        goal_normalization=goal_normalization,
        goal_scale_clipped=(
            initial_observation.goal_scale_clipped if initial_observation is not None else False
        ),
        initial_goal_scale_clipped=(
            initial_observation.goal_scale_clipped if initial_observation is not None else False
        ),
        any_goal_scale_clipped=clipped_observation_steps > 0,
        clipped_observation_steps=clipped_observation_steps,
        goal_observation_steps=goal_observation_steps,
        clipped_observation_fraction=(
            clipped_observation_steps / goal_observation_steps if goal_observation_steps else 0.0
        ),
        initial_delta_row=goal[0] - start[0],
        initial_delta_col=goal[1] - start[1],
        initial_goal_vector_row=(
            float(initial_observation.goal_vector[0]) if initial_observation is not None else None
        ),
        initial_goal_vector_col=(
            float(initial_observation.goal_vector[1]) if initial_observation is not None else None
        ),
        initial_goal_vector_norm=(
            float(np.linalg.norm(initial_observation.goal_vector))
            if initial_observation is not None
            else None
        ),
        manhattan_distance=manhattan_distance,
        detour_ratio=optimal_path_length / max(1, manhattan_distance),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("astar", "dqn", "imitation", "both"), default="both")
    parser.add_argument("--height", type=int, default=10)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--obstacle-probability", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--data-seed", type=int, default=None)
    parser.add_argument("--agent-seed", type=int, default=None)
    parser.add_argument(
        "--task-seed",
        type=int,
        default=None,
        help="seed for start/goal sampling when --layouts-path is used",
    )
    parser.add_argument("--model-path", default="models/dqn.pt")
    parser.add_argument("--network", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--observation", choices=("full", "local"), default="full")
    parser.add_argument("--local-architecture", choices=("standard", "pooled"), default="standard")
    parser.add_argument("--local-memory", choices=("none", "visited"), default="none")
    parser.add_argument(
        "--local-goal-normalization",
        choices=("map", "training-scale"),
        default="map",
    )
    parser.add_argument("--local-window-size", type=int, default=7)
    parser.add_argument("--double-dqn", action="store_true")
    parser.add_argument("--dueling", action="store_true")
    parser.add_argument("--output", default="results/evaluation.csv")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--min-path-length", type=int, default=2)
    parser.add_argument("--max-path-length", type=int, default=None)
    parser.add_argument(
        "--layouts-path",
        default=None,
        help="evaluate saved obstacle layouts instead of generating new maps",
    )
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive.")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive.")
    if args.min_path_length <= 0:
        parser.error("--min-path-length must be positive.")
    if args.max_path_length is not None and args.max_path_length < args.min_path_length:
        parser.error("--max-path-length must be at least --min-path-length.")
    if args.local_window_size <= 0 or args.local_window_size % 2 == 0:
        parser.error("--local-window-size must be a positive odd integer.")

    data_seed = args.data_seed if args.data_seed is not None else args.seed
    agent_seed = args.agent_seed if args.agent_seed is not None else args.seed
    task_seed = args.task_seed if args.task_seed is not None else args.seed
    rng = np.random.default_rng(data_seed)
    if args.layouts_path is not None:
        layouts = load_layout_dataset(args.layouts_path)
        if not layouts:
            parser.error("--layouts-path contains no layouts.")
        task_rng = np.random.default_rng(task_seed)
        maps = [
            (
                grid,
                *random_start_goal(
                    grid,
                    min_path_length=args.min_path_length,
                    max_path_length=args.max_path_length,
                    rng=task_rng,
                ),
            )
            for grid in layouts[: args.episodes]
        ]
    else:
        maps = [
            generate_grid(
                args.height,
                args.width,
                obstacle_probability=args.obstacle_probability,
                rng=rng,
            )
            for _ in range(args.episodes)
        ]
    selected_agents = ("astar", "dqn") if args.agent == "both" else (args.agent,)
    dqn: DQNAgent | None = None
    imitation: ImitationAgent | None = None
    if "dqn" in selected_agents:
        checkpoint_map_shape = None
        if args.local_goal_normalization == "training-scale":
            checkpoint_map_shape = tuple(
                torch.load(args.model_path, map_location="cpu")["map_shape"]
            )
        dqn = DQNAgent(
            (args.height, args.width),
            seed=agent_seed,
            network=args.network,
            double_dqn=args.double_dqn,
            dueling=args.dueling,
            observation_mode=args.observation,
            local_window_size=args.local_window_size,
            local_architecture=args.local_architecture,
            local_memory=args.local_memory,
            local_goal_normalization=args.local_goal_normalization,
            local_goal_map_shape=checkpoint_map_shape,
        )
        dqn.load(args.model_path)
    if "imitation" in selected_agents:
        if args.network != "cnn":
            parser.error("--network must be cnn when --agent imitation is selected.")
        imitation = ImitationAgent((args.height, args.width))
        imitation.load(args.model_path)

    results: list[EpisodeMetrics] = []
    for agent_name in selected_agents:
        astar = AStarAgent() if agent_name == "astar" else None
        if astar is not None:
            choose_action = partial(_choose_astar_action, astar)
        elif agent_name == "dqn":
            assert dqn is not None
            choose_action = partial(_choose_dqn_action, dqn)
        else:
            assert imitation is not None
            choose_action = partial(_choose_imitation_action, imitation)

        for episode, map_data in enumerate(maps, start=1):
            result = evaluate_episode(
                agent_name=agent_name,
                episode=episode,
                map_id=f"map_{episode:05d}",
                seed=args.seed,
                map_data=map_data,
                obstacle_probability=args.obstacle_probability,
                choose_action=choose_action,
                max_steps=(
                    args.max_steps if args.max_steps is not None else args.height * args.width * 4
                ),
                agent_seed=agent_seed,
                task_seed=task_seed,
                goal_normalization=args.local_goal_normalization,
                local_encoder=None,
                observation_provider=(
                    dqn.get_observation if dqn is not None and args.observation == "local" else None
                ),
            )
            results.append(result)
            print(
                f"{agent_name} episode {episode}: success={result.success}, "
                f"steps={result.steps}, collisions={result.collisions}"
            )

    save_metrics_csv(results, args.output)
    print(f"Saved evaluation metrics to {args.output}")


if __name__ == "__main__":
    main()
