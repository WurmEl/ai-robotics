import numpy as np
import pytest
import torch

from navigation.agents.dqn_agent import DQNAgent, compute_dqn_targets, select_next_values
from navigation.agents.observation import FullMapObservationEncoder
from navigation.env.grid_world import GridWorldEnv
from navigation.rl.network import (
    DuelingCNNQNetwork,
    LocalCNNQNetwork,
    PooledLocalCNNQNetwork,
)
from navigation.rl.replay_buffer import ReplayBuffer, Transition


def _parameters_equal(first: DQNAgent, second: DQNAgent) -> bool:
    return all(
        torch.equal(value, second.q_network.state_dict()[name])
        for name, value in first.q_network.state_dict().items()
    )


def test_dqn_initialization_is_reproducible_for_equal_seeds():
    first = DQNAgent((2, 2), seed=19)
    second = DQNAgent((2, 2), seed=19)

    assert _parameters_equal(first, second)


def test_training_scale_matches_map_scale_on_10x10_q_values_and_action():
    grid = np.zeros((10, 10), dtype=np.int8)
    env = GridWorldEnv(grid, (2, 3), (8, 7))
    map_agent = DQNAgent(
        (10, 10),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
        seed=11,
    )
    training_scale_agent = DQNAgent(
        (10, 10),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
        local_goal_normalization="training-scale",
        local_goal_map_shape=(10, 10),
        seed=12,
    )
    training_scale_agent.q_network.load_state_dict(map_agent.q_network.state_dict())

    np.testing.assert_allclose(
        map_agent.q_values(env.get_state()),
        training_scale_agent.q_values(env.get_state()),
    )
    assert map_agent.select_action(
        env.get_state(), explore=False
    ) == training_scale_agent.select_action(env.get_state(), explore=False)


def test_full_map_encoder_returns_obstacle_robot_goal_channels():
    grid = np.array([[0, 1], [0, 0]], dtype=np.int8)
    env = GridWorldEnv(grid, (1, 0), (1, 1))
    observation = FullMapObservationEncoder((2, 2)).encode(env.get_state())

    assert observation.shape == (3, 2, 2)
    assert observation.dtype == np.float32
    assert observation[0, 0, 1] == 1.0
    assert observation[1, 1, 0] == 1.0
    assert observation[2, 1, 1] == 1.0


def test_dqn_selects_valid_action_and_learns_from_replay(tmp_path):
    env = GridWorldEnv(np.zeros((2, 2), dtype=np.int8), (0, 0), (1, 1))
    agent = DQNAgent(
        (2, 2),
        batch_size=2,
        replay_capacity=4,
        target_update_interval=1,
        seed=5,
    )
    initial_state = env.get_state()
    action = agent.select_action(initial_state, explore=False)
    assert int(action) in range(4)

    next_state, reward, done, _ = env.step(1)
    agent.observe(initial_state, action, reward, next_state, done)
    agent.observe(initial_state, action, reward, next_state, done)
    loss = agent.learn()

    assert loss is not None
    assert np.isfinite(loss)
    assert agent.q_network(torch.zeros((1, 3, 2, 2), dtype=torch.float32)).shape == (1, 4)

    model_path = tmp_path / "models" / "dqn.pt"
    agent.save(model_path)
    restored = DQNAgent((2, 2), batch_size=2, seed=6)
    restored.load(model_path)
    assert restored.updates == agent.updates
    assert restored.exploration_steps == agent.exploration_steps
    assert restored.epsilon == agent.epsilon
    for key, value in agent.q_network.state_dict().items():
        torch.testing.assert_close(restored.q_network.state_dict()[key], value)


def test_dqn_rejects_observations_with_different_map_size():
    env = GridWorldEnv(np.zeros((2, 3), dtype=np.int8), (0, 0), (1, 2))
    agent = DQNAgent((2, 2), seed=1)

    with pytest.raises(ValueError, match="Expected map shape"):
        agent.select_action(env.get_state(), explore=False)


def test_epsilon_decays_linearly_on_exploratory_selections_only():
    env = GridWorldEnv(np.zeros((2, 2), dtype=np.int8), (0, 0), (1, 1))
    agent = DQNAgent(
        (2, 2),
        epsilon_start=1.0,
        epsilon_end=0.2,
        epsilon_decay_steps=4,
        seed=3,
    )

    assert agent.epsilon == 1.0
    agent.select_action(env.get_state(), explore=False)
    assert agent.exploration_steps == 0
    assert agent.epsilon == 1.0

    for expected_step in range(1, 6):
        agent.select_action(env.get_state(), explore=True)
        assert agent.exploration_steps == expected_step
        assert agent.epsilon == pytest.approx(max(0.2, 1.0 - 0.2 * expected_step))


def test_epsilon_schedule_rejects_nonpositive_decay_steps():
    with pytest.raises(ValueError, match="epsilon_decay_steps must be positive"):
        DQNAgent((2, 2), epsilon_decay_steps=0)


def test_target_network_starts_equal_to_policy_network():
    agent = DQNAgent((2, 2), seed=12)

    for name, value in agent.q_network.state_dict().items():
        torch.testing.assert_close(agent.target_network.state_dict()[name], value)


def test_replay_buffer_copies_observations():
    observation = np.zeros((3, 2, 2), dtype=np.float32)
    next_observation = np.ones((3, 2, 2), dtype=np.float32)
    buffer = ReplayBuffer(capacity=2, seed=1)
    buffer.add(
        Transition(
            observation=observation,
            action=0,
            reward=1.0,
            next_observation=next_observation,
            done=False,
        )
    )

    observation[0, 0, 0] = 9.0
    next_observation[0, 0, 0] = 9.0
    stored = buffer.sample(1)[0]

    assert stored.observation[0, 0, 0] == 0.0
    assert stored.next_observation[0, 0, 0] == 1.0


def test_cnn_network_trains_and_round_trips_checkpoint(tmp_path):
    env = GridWorldEnv(np.zeros((5, 5), dtype=np.int8), (0, 0), (4, 4))
    agent = DQNAgent(
        (5, 5),
        network="cnn",
        batch_size=2,
        replay_capacity=4,
        target_update_interval=1,
        seed=8,
    )
    initial_state = env.get_state()
    action = agent.select_action(initial_state, explore=False)
    next_state, reward, done, _ = env.step(action)
    agent.observe(initial_state, action, reward, next_state, done)
    agent.observe(initial_state, action, reward, next_state, done)

    assert agent.learn() is not None
    assert agent.q_network(torch.zeros((2, 3, 5, 5), dtype=torch.float32)).shape == (2, 4)

    path = tmp_path / "cnn.pt"
    agent.save(path)
    restored = DQNAgent((5, 5), network="cnn", seed=9)
    restored.load(path)
    assert restored.network == "cnn"


def test_dqn_bootstraps_truncation_but_not_termination():
    rewards = torch.tensor([1.0, 1.0])
    next_values = torch.tensor([5.0, 5.0])
    terminated = torch.tensor([1.0, 0.0])

    targets = compute_dqn_targets(rewards, next_values, terminated, gamma=0.9)

    assert targets.tolist() == pytest.approx([1.0, 5.5])


class _FixedQNetwork(torch.nn.Module):
    def __init__(self, values: list[float]) -> None:
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.values.expand(observations.shape[0], -1)


def test_vanilla_next_values_take_maximum_from_target_network():
    observations = torch.zeros((1, 3, 2, 2))
    target = _FixedQNetwork([2.0, 5.0, 1.0, 4.0])

    values = select_next_values(target, observations)

    assert values.tolist() == [5.0]


def test_double_dqn_uses_online_action_and_target_value():
    observations = torch.zeros((1, 3, 2, 2))
    online = _FixedQNetwork([1.0, 7.0, 5.0, 0.0])
    target = _FixedQNetwork([9.0, 2.0, 6.0, 3.0])

    values = select_next_values(
        target,
        observations,
        double_dqn=True,
        online_network=online,
    )

    assert values.tolist() == [2.0]


def test_dueling_cnn_returns_one_q_value_per_action_and_aggregates_heads():
    network = DuelingCNNQNetwork((3, 5, 5))
    observations = torch.zeros((2, 3, 5, 5))

    with torch.no_grad():
        hidden = network.shared(network.features(observations).flatten(start_dim=1))
        values = network.value_head(hidden)
        advantages = network.advantage_head(hidden)
        expected = values + advantages - advantages.mean(dim=1, keepdim=True)

    actual = network(observations)

    assert actual.shape == (2, 4)
    torch.testing.assert_close(actual, expected)


def test_dueling_agent_and_checkpoint_round_trip(tmp_path):
    agent = DQNAgent((5, 5), network="cnn", dueling=True, seed=4)
    path = tmp_path / "dueling.pt"
    agent.save(path)

    restored = DQNAgent((5, 5), network="cnn", dueling=True, seed=9)
    restored.load(path)

    assert restored.dueling is True
    for key, value in agent.q_network.state_dict().items():
        torch.testing.assert_close(restored.q_network.state_dict()[key], value)


def test_dueling_is_rejected_for_mlp():
    with pytest.raises(ValueError, match="only supported with network='cnn'"):
        DQNAgent((2, 2), network="mlp", dueling=True)


def test_legacy_checkpoint_defaults_new_metadata_to_vanilla(tmp_path):
    agent = DQNAgent((2, 2), seed=4)
    path = tmp_path / "legacy.pt"
    checkpoint = {
        "map_shape": agent.map_shape,
        "q_network": agent.q_network.state_dict(),
        "target_network": agent.target_network.state_dict(),
        "epsilon": agent.epsilon,
        "exploration_steps": agent.exploration_steps,
        "updates": agent.updates,
        "network": "mlp",
    }
    torch.save(checkpoint, path)

    restored = DQNAgent((2, 2), seed=9)
    restored.load(path)

    assert restored.double_dqn is False
    assert restored.dueling is False


def test_checkpoint_rejects_mismatched_double_dqn_setting(tmp_path):
    agent = DQNAgent((2, 2), double_dqn=True, seed=4)
    path = tmp_path / "double.pt"
    agent.save(path)

    restored = DQNAgent((2, 2), double_dqn=False, seed=9)
    with pytest.raises(ValueError, match="double_dqn=True"):
        restored.load(path)


def test_checkpoint_save_preserves_training_metadata(tmp_path):
    agent = DQNAgent((2, 2), seed=4)
    path = tmp_path / "metadata.pt"

    agent.save(
        path,
        metadata={
            "episode": 100,
            "environment_steps": 250,
            "gradient_updates": 50,
            "validation_success_rate": 0.75,
            "validation_timeout_rate": 0.25,
            "validation_path_ratio": 1.1,
        },
    )

    checkpoint = torch.load(path, map_location="cpu")
    assert checkpoint["episode"] == 100
    assert checkpoint["environment_steps"] == 250
    assert checkpoint["gradient_updates"] == 50
    assert checkpoint["validation_success_rate"] == 0.75


def test_local_dqn_batches_replay_and_round_trips_checkpoint(tmp_path):
    env = GridWorldEnv(np.zeros((5, 5), dtype=np.int8), (0, 0), (4, 4))
    agent = DQNAgent(
        (5, 5),
        network="cnn",
        observation_mode="local",
        local_window_size=7,
        double_dqn=True,
        batch_size=2,
        replay_capacity=4,
        target_update_interval=1,
        seed=8,
    )
    initial_state = env.get_state()
    action = agent.select_action(initial_state, explore=False)
    next_state, reward, done, info = env.step(action)
    agent.observe(initial_state, action, reward, next_state, done, bool(info["terminated"]))
    agent.observe(initial_state, action, reward, next_state, done, bool(info["terminated"]))

    assert agent.learn() is not None
    assert isinstance(agent.q_network, LocalCNNQNetwork)
    assert int(agent.select_action(initial_state, explore=False)) in range(4)

    path = tmp_path / "local.pt"
    agent.save(path)
    restored = DQNAgent(
        (5, 5),
        network="cnn",
        observation_mode="local",
        local_window_size=7,
        double_dqn=True,
        seed=9,
    )
    restored.load(path)
    assert restored.observation_mode == "local"
    assert restored.local_window_size == 7


def test_visited_memory_updates_resets_and_replay_preserves_channels():
    grid = np.zeros((5, 5), dtype=np.int8)
    env = GridWorldEnv(grid, (2, 2), (4, 4))
    agent = DQNAgent(
        (5, 5),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
        local_memory="visited",
        seed=8,
    )

    state = env.reset()
    action = agent.select_action(state, explore=False)
    initial = agent._last_observation
    next_state, reward, done, info = env.step(3)
    agent.observe(state, action, reward, next_state, done, bool(info["terminated"]))

    assert initial is not None
    assert initial.occupancy.shape == (2, 5, 5)
    stored = agent.replay_buffer.sample(1)[0]
    assert stored.observation.occupancy[1, 2, 2] == 1.0
    assert stored.next_observation.occupancy[1, 2, 1] == 1.0
    assert stored.next_observation.occupancy[1, 2, 2] == 1.0

    agent.reset_episode(state)
    reset_observation = agent.get_observation(state)
    assert reset_observation.occupancy[1, 2, 3] == 0.0


def test_visited_memory_network_and_checkpoint_mode_validation(tmp_path):
    memoryless = DQNAgent(
        (5, 5),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
    )
    visited = DQNAgent(
        (5, 5),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
        local_memory="visited",
    )
    assert sum(parameter.numel() for parameter in memoryless.q_network.parameters()) == 224516
    assert sum(parameter.numel() for parameter in visited.q_network.parameters()) == 224804
    assert visited.q_network(torch.zeros(2, 2, 5, 5), torch.zeros(2, 2)).shape == (2, 4)

    path = tmp_path / "visited.pt"
    visited.save(path)
    with pytest.raises(ValueError, match="local_memory='visited'"):
        memoryless.load(path)


def test_pooled_local_networks_have_equal_capacity_and_valid_shapes():
    five = PooledLocalCNNQNetwork(5)
    seven = PooledLocalCNNQNetwork(7)
    five_output = five(torch.zeros(2, 1, 5, 5), torch.zeros(2, 2))
    seven_output = seven(torch.zeros(2, 1, 7, 7), torch.zeros(2, 2))

    assert five_output.shape == (2, 4)
    assert seven_output.shape == (2, 4)
    assert sum(parameter.numel() for parameter in five.parameters()) == sum(
        parameter.numel() for parameter in seven.parameters()
    )


def test_local_checkpoint_rejects_mismatched_architecture(tmp_path):
    path = tmp_path / "pooled.pt"
    pooled = DQNAgent(
        (5, 5),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
        local_architecture="pooled",
    )
    pooled.save(path)

    standard = DQNAgent(
        (5, 5),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
    )
    with pytest.raises(ValueError, match="local_architecture='pooled'"):
        standard.load(path)


def test_local_checkpoint_loads_across_map_sizes_but_full_map_does_not(tmp_path):
    local_path = tmp_path / "local.pt"
    local = DQNAgent(
        (10, 10),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
    )
    local.save(local_path)
    larger_local = DQNAgent(
        (20, 20),
        network="cnn",
        observation_mode="local",
        local_window_size=5,
    )
    larger_local.load(local_path)

    full_path = tmp_path / "full.pt"
    full = DQNAgent((10, 10), network="cnn")
    full.save(full_path)
    larger_full = DQNAgent((20, 20), network="cnn")
    with pytest.raises(ValueError, match="map shape"):
        larger_full.load(full_path)


def test_local_observation_rejects_mlp_and_invalid_windows():
    with pytest.raises(ValueError, match="requires network='cnn'"):
        DQNAgent((5, 5), network="mlp", observation_mode="local")
    with pytest.raises(ValueError, match="positive odd integer"):
        DQNAgent((5, 5), network="cnn", observation_mode="local", local_window_size=6)
