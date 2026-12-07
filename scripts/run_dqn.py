"""Run a trained DQN greedily on one evaluation task and visualize its trajectory."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image

import argparse

import matplotlib.pyplot as plt
import numpy as np

from navigation.agents.dqn_agent import DQNAgent
from navigation.env.grid_world import GridWorldEnv
from navigation.env.map_generator import (
    generate_grid,
    load_layout_dataset,
    random_start_goal,
)
from navigation.visualization.plot_grid import plot_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--height", type=int, default=10)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--obstacle-probability", type=float, default=0.2)

    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--task-seed", type=int, default=None)

    parser.add_argument(
        "--map-index",
        type=int,
        default=1,
        help="1-based evaluation episode/task index",
    )

    parser.add_argument(
        "--layouts-path",
        default=None,
        help="saved obstacle-layout dataset used by evaluate.py",
    )

    parser.add_argument(
        "--network",
        choices=("mlp", "cnn"),
        default="mlp",
    )

    parser.add_argument("--double-dqn", action="store_true")
    parser.add_argument("--dueling", action="store_true")

    parser.add_argument(
        "--model-path",
        default="models/dqn.pt",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=0.05,
        help="seconds between animation frames",
    )

    parser.add_argument(
        "--save-path",
        default=None,
        help="save final frame instead of opening animation",
    )

    parser.add_argument(
        "--gif-path",
        default=None,
        help="save the full episode animation as a GIF",
    )

    args = parser.parse_args()

    if args.map_index <= 0:
        parser.error("--map-index must be positive.")

    # ========================================================
    # Reconstruct the exact evaluation task
    # ========================================================

    if args.layouts_path is not None:

        layouts = load_layout_dataset(args.layouts_path)

        if args.map_index > len(layouts):
            parser.error(
                f"--map-index {args.map_index} exceeds "
                f"dataset size {len(layouts)}."
            )

        task_seed = (
            args.task_seed
            if args.task_seed is not None
            else args.seed
        )

        task_rng = np.random.default_rng(task_seed)

        # Reproduce evaluate.py's start/goal generation order.
        grid = None
        start = None
        goal = None

        for index in range(args.map_index):
            grid = layouts[index]
            start, goal = random_start_goal(
                grid,
                min_path_length=2,
                rng=task_rng,
            )

        assert grid is not None
        assert start is not None
        assert goal is not None

        grid = grid.copy()

    else:

        # Original behavior: regenerate random maps in order.
        rng = np.random.default_rng(args.seed)

        for _ in range(args.map_index):
            grid, start, goal = generate_grid(
                args.height,
                args.width,
                obstacle_probability=args.obstacle_probability,
                rng=rng,
            )

    # ========================================================
    # Load agent
    # ========================================================

    agent = DQNAgent(
        (args.height, args.width),
        seed=args.seed,
        network=args.network,
        double_dqn=args.double_dqn,
        dueling=args.dueling,
    )

    agent.load(args.model_path)

    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else args.height * args.width * 4
    )

    env = GridWorldEnv(
        grid,
        start,
        goal,
        max_steps=max_steps,
    )

    state = env.reset()

    # ========================================================
    # Visualization
    # ========================================================

    trail = [state.position]

    if args.save_path is not None and args.gif_path is not None:
        parser.error("Use either --save-path or --gif-path, not both.")

    animate = args.save_path is None and args.gif_path is None

    visualizer = plot_grid(state, trail)

    gif_frames: list[Image.Image] = []


    def capture_frame() -> None:
        buffer = BytesIO()
        visualizer.figure.savefig(
            buffer,
            format="png",
            dpi=120,
            bbox_inches="tight",
        )
        buffer.seek(0)

        with Image.open(buffer) as image:
            gif_frames.append(image.convert("RGB").copy())


    # Capture initial state.
    if args.gif_path is not None:
        visualizer.figure.canvas.draw()
        capture_frame()


    while not env.done:

        action = agent.select_action(
            env.get_state(),
            explore=False,
        )

        state, _, _, _ = env.step(action)

        if state.position != trail[-1]:
            trail.append(state.position)

        visualizer.update(state, trail)

        if args.gif_path is not None:
            visualizer.figure.canvas.draw()
            capture_frame()

        elif animate:
            plt.pause(args.pause)


    success = state.position == goal

    visualizer.ax.set_title(
        f"DQN {'REACHED GOAL' if success else 'FAILED'} | "
        f"steps={state.steps} | "
        f"collisions={state.collisions}"
    )

    visualizer.figure.canvas.draw()


    print()
    print(f"Map/task index: {args.map_index}")
    print(f"Start: {start}")
    print(f"Goal: {goal}")
    print(f"Success: {success}")
    print(f"Steps: {state.steps}")
    print(f"Collisions: {state.collisions}")


    if args.gif_path is not None:

        # Replace the final normal frame with the final titled frame.
        capture_frame()

        gif_path = Path(args.gif_path)
        gif_path.parent.mkdir(parents=True, exist_ok=True)

        duration_ms = max(1, int(args.pause * 1000))

        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=duration_ms,
            loop=0,
        )

        print(f"Saved GIF: {gif_path}")

    elif animate:
        plt.show()

    else:
        visualizer.figure.savefig(
            args.save_path,
            dpi=150,
            bbox_inches="tight",
        )
        print(f"Saved: {args.save_path}")

    visualizer = plot_grid(state, trail)

    while not env.done:

        action = agent.select_action(
            env.get_state(),
            explore=False,
        )

        state, _, _, _ = env.step(action)

        if state.position != trail[-1]:
            trail.append(state.position)

        if animate:
            visualizer.update(state, trail)
            plt.pause(args.pause)

    visualizer.update(state, trail)

    success = state.position == goal

    visualizer.ax.set_title(
        f"DQN {'REACHED GOAL' if success else 'FAILED'} | "
        f"steps={state.steps} | "
        f"collisions={state.collisions}"
    )

    print()
    print(f"Map/task index: {args.map_index}")
    print(f"Start: {start}")
    print(f"Goal: {goal}")
    print(f"Success: {success}")
    print(f"Steps: {state.steps}")
    print(f"Collisions: {state.collisions}")

    if animate:
        plt.show()
    else:
        visualizer.figure.savefig(
            args.save_path,
            dpi=150,
            bbox_inches="tight",
        )
        print(f"Saved: {args.save_path}")


if __name__ == "__main__":
    main()
