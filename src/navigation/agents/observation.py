"""Convert shared environment state into DQN observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navigation.env.grid_world import GridWorldState


@dataclass(frozen=True)
class LocalObservation:
    """Local spatial channels and normalized relative goal vector."""

    occupancy: NDArray[np.float32]
    goal_vector: NDArray[np.float32]
    goal_scale_clipped: bool = False


class FullMapObservationEncoder:
    """Encode the full current map as obstacle, robot, and goal channels."""

    def __init__(self, map_shape: tuple[int, int]) -> None:
        if len(map_shape) != 2 or any(size <= 0 for size in map_shape):
            raise ValueError("map_shape must contain positive height and width.")
        self.map_shape = map_shape

    def encode(self, state: GridWorldState) -> NDArray[np.float32]:
        """Return a binary ``(3, height, width)`` observation.

        Channel order is obstacle, robot, goal. The state contains only the
        current environment; no future obstacle information is encoded.
        """
        grid = state.grid
        if grid.shape != self.map_shape:
            raise ValueError(f"Expected map shape {self.map_shape}, received {grid.shape}.")
        observation = np.zeros((3, *self.map_shape), dtype=np.float32)
        observation[0] = grid == 1
        observation[1, state.position[0], state.position[1]] = 1.0
        observation[2, state.goal[0], state.goal[1]] = 1.0
        return observation


class LocalObservationEncoder:
    """Encode a fixed obstacle window centered on the robot."""

    def __init__(
        self,
        map_shape: tuple[int, int],
        window_size: int = 7,
        *,
        goal_normalization: str = "map",
        normalization_map_shape: tuple[int, int] | None = None,
        local_memory: str = "none",
    ) -> None:
        if len(map_shape) != 2 or any(size <= 0 for size in map_shape):
            raise ValueError("map_shape must contain positive height and width.")
        if window_size <= 0 or window_size % 2 == 0:
            raise ValueError("local window size must be a positive odd integer.")
        if goal_normalization not in ("map", "training-scale"):
            raise ValueError("goal_normalization must be 'map' or 'training-scale'.")
        if local_memory not in ("none", "visited"):
            raise ValueError("local_memory must be 'none' or 'visited'.")
        if normalization_map_shape is not None and (
            len(normalization_map_shape) != 2 or any(size <= 1 for size in normalization_map_shape)
        ):
            raise ValueError("normalization_map_shape must contain dimensions greater than one.")
        self.map_shape = map_shape
        self.window_size = window_size
        self.goal_normalization = goal_normalization
        self.normalization_map_shape = normalization_map_shape or map_shape
        self.local_memory = local_memory

    def encode(
        self,
        state: GridWorldState,
        visited_positions: set[tuple[int, int]] | None = None,
    ) -> LocalObservation:
        """Return local channels and normalized relative goal features."""
        if state.grid.shape != self.map_shape:
            raise ValueError(f"Expected map shape {self.map_shape}, received {state.grid.shape}.")
        if self.local_memory == "visited":
            if visited_positions is None:
                raise ValueError("visited_positions is required when local_memory='visited'.")
            visible_visited_positions = visited_positions
        else:
            visible_visited_positions = set()
        half = self.window_size // 2
        channels = 2 if self.local_memory == "visited" else 1
        occupancy = np.ones((channels, self.window_size, self.window_size), dtype=np.float32)
        if self.local_memory == "visited":
            occupancy[1] = 0.0
        row, col = state.position
        for local_row in range(self.window_size):
            global_row = row - half + local_row
            for local_col in range(self.window_size):
                global_col = col - half + local_col
                if 0 <= global_row < self.map_shape[0] and 0 <= global_col < self.map_shape[1]:
                    occupancy[0, local_row, local_col] = float(
                        state.grid[global_row, global_col] == 1
                    )
                    if self.local_memory == "visited":
                        occupancy[1, local_row, local_col] = float(
                            (global_row, global_col) in visible_visited_positions
                        )
        denominator_shape = (
            self.map_shape if self.goal_normalization == "map" else self.normalization_map_shape
        )
        raw_goal_vector = np.asarray(
            [
                (state.goal[0] - row) / max(1, denominator_shape[0] - 1),
                (state.goal[1] - col) / max(1, denominator_shape[1] - 1),
            ],
            dtype=np.float32,
        )
        clipped_goal_vector = np.clip(raw_goal_vector, -1.0, 1.0)
        return LocalObservation(
            occupancy=occupancy,
            goal_vector=clipped_goal_vector.astype(np.float32),
            goal_scale_clipped=bool(not np.array_equal(raw_goal_vector, clipped_goal_vector)),
        )
