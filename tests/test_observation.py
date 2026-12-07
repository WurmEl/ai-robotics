import numpy as np
import pytest

from navigation.agents.observation import LocalObservationEncoder
from navigation.env.grid_world import GridWorldEnv


def test_local_encoder_center_crop_and_goal_vector():
    grid = np.zeros((9, 9), dtype=np.int8)
    grid[3, 5] = 1
    env = GridWorldEnv(grid, (4, 4), (8, 0))

    observation = LocalObservationEncoder((9, 9), 7).encode(env.get_state())

    assert observation.occupancy.shape == (1, 7, 7)
    assert observation.occupancy[0, 3, 3] == 0.0
    assert observation.occupancy[0, 2, 4] == 1.0
    np.testing.assert_allclose(observation.goal_vector, [0.5, -0.5])


def test_local_encoder_boundary_is_padded_with_obstacles():
    grid = np.zeros((5, 5), dtype=np.int8)
    env = GridWorldEnv(grid, (0, 0), (4, 4))

    observation = LocalObservationEncoder((5, 5), 5).encode(env.get_state())

    assert np.all(observation.occupancy[0, :2, :] == 1.0)
    assert np.all(observation.occupancy[0, :, :2] == 1.0)
    assert observation.occupancy[0, 2, 2] == 0.0
    np.testing.assert_allclose(observation.goal_vector, [1.0, 1.0])


def test_local_encoder_does_not_expose_obstacles_outside_window():
    grid = np.zeros((11, 11), dtype=np.int8)
    grid[0, 0] = 1
    env = GridWorldEnv(grid, (5, 5), (5, 6))

    observation = LocalObservationEncoder((11, 11), 5).encode(env.get_state())

    assert float(observation.occupancy.sum()) == 0.0


@pytest.mark.parametrize("window_size", [0, 4, 6])
def test_local_encoder_rejects_nonpositive_or_even_window(window_size):
    with pytest.raises(ValueError, match="positive odd integer"):
        LocalObservationEncoder((5, 5), window_size)
