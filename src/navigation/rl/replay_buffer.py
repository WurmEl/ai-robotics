"""A compact FIFO replay buffer for DQN transitions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from navigation.agents.observation import LocalObservation

Observation = NDArray[np.float32] | LocalObservation


@dataclass(frozen=True)
class Transition:
    observation: Observation
    action: int
    reward: float
    next_observation: Observation
    done: bool
    terminated: bool | None = None


class ReplayBuffer:
    """Store transitions and sample uniformly without replacement."""

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        self._transitions: deque[Transition] = deque(maxlen=capacity)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._transitions)

    def add(self, transition: Transition) -> None:
        def copy_observation(observation: Observation) -> Observation:
            if isinstance(observation, LocalObservation):
                return LocalObservation(
                    occupancy=observation.occupancy.copy(),
                    goal_vector=observation.goal_vector.copy(),
                    goal_scale_clipped=observation.goal_scale_clipped,
                )
            return observation.copy()

        self._transitions.append(
            Transition(
                observation=copy_observation(transition.observation),
                action=transition.action,
                reward=transition.reward,
                next_observation=copy_observation(transition.next_observation),
                done=transition.done,
                terminated=transition.terminated,
            )
        )

    def sample(self, batch_size: int) -> list[Transition]:
        """Return a random batch; batch size must fit the current buffer."""
        if not 0 < batch_size <= len(self._transitions):
            raise ValueError("batch_size must be positive and no larger than the buffer.")
        indices = self._rng.choice(len(self._transitions), size=batch_size, replace=False)
        transitions = list(self._transitions)
        return [transitions[int(index)] for index in indices]
