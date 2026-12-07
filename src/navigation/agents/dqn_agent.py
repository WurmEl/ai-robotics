"""DQN agent using full-map or local observations."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from navigation.agents.observation import (
    FullMapObservationEncoder,
    LocalObservation,
    LocalObservationEncoder,
)
from navigation.env.grid_world import Action, GridWorldState
from navigation.rl.network import (
    CNNQNetwork,
    DuelingCNNQNetwork,
    DuelingLocalCNNQNetwork,
    LocalCNNQNetwork,
    PooledLocalCNNQNetwork,
    QNetwork,
)
from navigation.rl.replay_buffer import ReplayBuffer, Transition


def compute_dqn_targets(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Bootstrap through truncation, but not through true termination."""
    return rewards + gamma * next_values * (1.0 - terminated)


def select_next_values(
    target_network: nn.Module,
    next_observations: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    double_dqn: bool = False,
    online_network: nn.Module | None = None,
) -> torch.Tensor:
    """Select target next-state values using vanilla or Double DQN logic."""

    def forward(network: nn.Module) -> torch.Tensor:
        if isinstance(next_observations, tuple):
            return network(*next_observations)
        return network(next_observations)

    target_values = forward(target_network)
    if not double_dqn:
        return target_values.max(dim=1).values
    if online_network is None:
        raise ValueError("online_network is required for Double DQN.")
    next_actions = forward(online_network).argmax(dim=1)
    return target_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)


class DQNAgent:
    """Epsilon-greedy DQN with selectable full-map or local observations."""

    def __init__(
        self,
        map_shape: tuple[int, int],
        *,
        hidden_sizes: tuple[int, ...] = (128, 128),
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 64,
        replay_capacity: int = 10_000,
        target_update_interval: int = 100,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 10_000,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        network: str = "mlp",
        double_dqn: bool = False,
        dueling: bool = False,
        observation_mode: str = "full",
        local_window_size: int = 7,
        local_architecture: str = "standard",
        local_memory: str = "none",
        local_goal_normalization: str = "map",
        local_goal_map_shape: tuple[int, int] | None = None,
    ) -> None:
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if batch_size <= 0 or target_update_interval <= 0:
            raise ValueError("batch_size and target_update_interval must be positive.")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
            raise ValueError("Epsilon values must satisfy 0 <= end <= start <= 1.")
        if epsilon_decay_steps <= 0:
            raise ValueError("epsilon_decay_steps must be positive.")
        if network not in ("mlp", "cnn"):
            raise ValueError("network must be 'mlp' or 'cnn'.")
        if dueling and network != "cnn":
            raise ValueError("dueling=True is only supported with network='cnn'.")
        if observation_mode not in ("full", "local"):
            raise ValueError("observation_mode must be 'full' or 'local'.")
        if observation_mode == "local" and network != "cnn":
            raise ValueError("observation_mode='local' requires network='cnn'.")
        if local_architecture not in ("standard", "pooled"):
            raise ValueError("local_architecture must be 'standard' or 'pooled'.")
        if local_memory not in ("none", "visited"):
            raise ValueError("local_memory must be 'none' or 'visited'.")
        if observation_mode != "local" and local_memory != "none":
            raise ValueError("local_memory requires observation_mode='local'.")
        if local_memory == "visited" and (local_architecture != "standard" or dueling):
            raise ValueError("visited memory requires the standard local CNN architecture.")
        if observation_mode != "local" and local_architecture != "standard":
            raise ValueError("local_architecture='pooled' requires observation_mode='local'.")
        if local_window_size <= 0 or local_window_size % 2 == 0:
            raise ValueError("local window size must be a positive odd integer.")
        if seed is not None:
            torch.manual_seed(seed)

        self.encoder = (
            FullMapObservationEncoder(map_shape)
            if observation_mode == "full"
            else LocalObservationEncoder(
                map_shape,
                local_window_size,
                goal_normalization=local_goal_normalization,
                normalization_map_shape=local_goal_map_shape,
                local_memory=local_memory,
            )
        )
        self.map_shape = map_shape
        self.observation_shape = (3, *map_shape)
        self.observation_mode = observation_mode
        self.local_window_size = local_window_size
        self.local_architecture = local_architecture
        self.local_memory = local_memory
        self._visited_positions: set[tuple[int, int]] = set()
        self._last_observation: np.ndarray | LocalObservation | None = None
        observation_size = int(np.prod(self.observation_shape))
        self.device = torch.device(device)

        def build_network() -> nn.Module:
            if network == "mlp":
                return QNetwork(observation_size, hidden_sizes=hidden_sizes)
            if observation_mode == "local":
                if dueling:
                    if local_architecture == "pooled":
                        raise ValueError("pooled local architecture does not support dueling.")
                    return DuelingLocalCNNQNetwork(
                        local_window_size,
                        hidden_size=hidden_sizes[0],
                    )
                if local_architecture == "pooled":
                    return PooledLocalCNNQNetwork(
                        local_window_size,
                        hidden_size=hidden_sizes[0],
                    )
                return LocalCNNQNetwork(
                    local_window_size,
                    hidden_size=hidden_sizes[0],
                    input_channels=2 if local_memory == "visited" else 1,
                )
            if dueling:
                return DuelingCNNQNetwork(self.observation_shape, hidden_size=hidden_sizes[0])
            return CNNQNetwork(self.observation_shape, hidden_size=hidden_sizes[0])

        self.q_network = build_network().to(self.device)
        self.target_network = build_network().to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        self.optimizer = Adam(self.q_network.parameters(), lr=learning_rate)
        self.loss_function = nn.SmoothL1Loss()

        self.gamma = gamma
        self.network = network
        self.double_dqn = double_dqn
        self.dueling = dueling
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.exploration_steps = 0
        self.updates = 0
        self.replay_buffer = ReplayBuffer(replay_capacity, seed=seed)
        self._rng = np.random.default_rng(seed)

    def _encode(self, state: GridWorldState) -> np.ndarray | LocalObservation:
        if self.observation_mode == "full":
            return self.encoder.encode(state)
        if not isinstance(self.encoder, LocalObservationEncoder):
            raise TypeError("Local observation mode requires a local observation encoder.")
        if state.steps == 0 or not self._visited_positions:
            self._visited_positions = {state.position}
        elif self.local_memory == "visited":
            self._visited_positions.add(state.position)
        return self.encoder.encode(
            state,
            self._visited_positions if self.local_memory == "visited" else None,
        )

    def reset_episode(self, state: GridWorldState) -> None:
        """Reset agent-side visited memory for a new episode."""
        self._visited_positions = {state.position}
        self._last_observation = None

    def get_observation(self, state: GridWorldState) -> np.ndarray | LocalObservation:
        """Encode the current state using the agent's episode memory."""
        return self._encode(state)

    def _batch_observations(
        self,
        observations: list[np.ndarray | LocalObservation],
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.observation_mode == "full":
            return torch.as_tensor(
                np.stack(observations),
                dtype=torch.float32,
                device=self.device,
            )
        local_observations = [
            observation for observation in observations if isinstance(observation, LocalObservation)
        ]
        if len(local_observations) != len(observations):
            raise ValueError("Local DQN received a non-local observation.")
        return (
            torch.as_tensor(
                np.stack([observation.occupancy for observation in local_observations]),
                dtype=torch.float32,
                device=self.device,
            ),
            torch.as_tensor(
                np.stack([observation.goal_vector for observation in local_observations]),
                dtype=torch.float32,
                device=self.device,
            ),
        )

    def _q_values(
        self, observations: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(observations, tuple):
            return self.q_network(*observations)
        return self.q_network(observations)

    def _target_values(
        self,
        observations: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if isinstance(observations, tuple):
            return self.target_network(*observations)
        return self.target_network(observations)

    def select_action(self, state: GridWorldState, *, explore: bool = True) -> Action:
        """Select an action from the configured full-map or local observation."""
        observation = self._encode(state)
        self._last_observation = observation
        if explore:
            choose_randomly = self._rng.random() < self.epsilon
            self.exploration_steps += 1
            progress = min(self.exploration_steps / self.epsilon_decay_steps, 1.0)
            self.epsilon = self.epsilon_start + progress * (self.epsilon_end - self.epsilon_start)
            if choose_randomly:
                return Action(int(self._rng.integers(len(Action))))

        batched_observation = self._batch_observations([observation])
        with torch.no_grad():
            action_index = int(self._q_values(batched_observation).argmax(dim=1).item())
        return Action(action_index)

    def q_values(self, state: GridWorldState) -> np.ndarray:
        """Return greedy-network Q-values for one state without exploration."""
        observation = self._batch_observations([self._encode(state)])
        with torch.no_grad():
            return self._q_values(observation).squeeze(0).cpu().numpy()

    def observe(
        self,
        state: GridWorldState,
        action: Action | int,
        reward: float,
        next_state: GridWorldState,
        done: bool,
        terminated: bool | None = None,
    ) -> None:
        """Encode and store one transition from the shared environment."""
        observation = self._last_observation
        if observation is None:
            observation = self._encode(state)
        next_observation = self._encode(next_state)
        self.replay_buffer.add(
            Transition(
                observation=observation,
                action=int(action),
                reward=float(reward),
                next_observation=next_observation,
                done=bool(done),
                terminated=bool(done) if terminated is None else bool(terminated),
            )
        )

    def learn(self) -> float | None:
        """Run one minibatch update, or return ``None`` until a batch is ready."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size)
        observations = self._batch_observations([item.observation for item in batch])
        actions = torch.as_tensor(
            [item.action for item in batch],
            dtype=torch.int64,
            device=self.device,
        )
        rewards = torch.as_tensor(
            [item.reward for item in batch],
            dtype=torch.float32,
            device=self.device,
        )
        next_observations = self._batch_observations([item.next_observation for item in batch])
        terminations = torch.as_tensor(
            [item.terminated if item.terminated is not None else item.done for item in batch],
            dtype=torch.float32,
            device=self.device,
        )

        predicted_values = self._q_values(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_values = select_next_values(
                self.target_network,
                next_observations,
                double_dqn=self.double_dqn,
                online_network=self.q_network,
            )
            target_values = compute_dqn_targets(rewards, next_values, terminations, self.gamma)

        loss = self.loss_function(predicted_values, target_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.updates += 1
        if self.updates % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        return float(loss.item())

    def save(
        self,
        path: str | Path,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Save network parameters and the fixed map shape."""
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "map_shape": self.map_shape,
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "epsilon": self.epsilon,
            "exploration_steps": self.exploration_steps,
            "updates": self.updates,
            "network": self.network,
            "double_dqn": self.double_dqn,
            "dueling": self.dueling,
            "observation_mode": self.observation_mode,
            "local_window_size": self.local_window_size,
            "local_architecture": self.local_architecture,
            "local_memory": self.local_memory,
        }
        if metadata is not None:
            checkpoint.update(metadata)
        torch.save(checkpoint, model_path)

    def load(self, path: str | Path) -> None:
        """Load a saved model, rejecting checkpoints for different map sizes."""
        checkpoint = torch.load(path, map_location=self.device)
        checkpoint_observation_mode = checkpoint.get("observation_mode", "full")
        checkpoint_window_size = int(checkpoint.get("local_window_size", 7))
        checkpoint_architecture = checkpoint.get("local_architecture", "standard")
        checkpoint_memory = checkpoint.get("local_memory", "none")
        if checkpoint_observation_mode != self.observation_mode:
            raise ValueError(
                f"checkpoint observation_mode={checkpoint_observation_mode!r} does not match "
                f"agent observation_mode={self.observation_mode!r}."
            )
        if checkpoint_window_size != self.local_window_size:
            raise ValueError(
                f"checkpoint local_window_size={checkpoint_window_size} does not match "
                f"agent local_window_size={self.local_window_size}."
            )
        if checkpoint_architecture != self.local_architecture:
            raise ValueError(
                f"checkpoint local_architecture={checkpoint_architecture!r} does not match "
                f"agent local_architecture={self.local_architecture!r}."
            )
        if checkpoint_memory != self.local_memory:
            raise ValueError(
                f"checkpoint local_memory={checkpoint_memory!r} does not match "
                f"agent local_memory={self.local_memory!r}."
            )
        if self.observation_mode == "full" and tuple(checkpoint["map_shape"]) != self.map_shape:
            raise ValueError(
                f"Checkpoint map shape {checkpoint['map_shape']} does not match "
                f"agent map shape {self.map_shape}."
            )
        checkpoint_network = checkpoint.get("network", "mlp")
        if checkpoint_network != self.network:
            raise ValueError(
                f"Checkpoint network {checkpoint_network!r} does not match "
                f"agent network {self.network!r}."
            )
        checkpoint_dueling = bool(checkpoint.get("dueling", False))
        if checkpoint_dueling != self.dueling:
            raise ValueError(
                f"Checkpoint dueling={checkpoint_dueling} does not match "
                f"agent dueling={self.dueling}."
            )
        checkpoint_double_dqn = bool(checkpoint.get("double_dqn", False))
        if checkpoint_double_dqn != self.double_dqn:
            raise ValueError(
                f"checkpoint double_dqn={checkpoint_double_dqn} does not match "
                f"agent double_dqn={self.double_dqn}."
            )
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.epsilon = float(checkpoint["epsilon"])
        self.exploration_steps = int(checkpoint["exploration_steps"])
        self.updates = int(checkpoint["updates"])
