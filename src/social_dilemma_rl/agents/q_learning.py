"""Tabular, epsilon-greedy independent Q-learning.

Each agent is a fully independent learner: it has no access to any other
agent's Q-values, rewards, or policy -- only to its own observation,
action, and reward stream. This is deliberate. It is the "naive" baseline
that sequential-social-dilemma research (Leibo et al., 2017) uses to show
that cooperative equilibria can fail to emerge even when they exist and
are mutually beneficial, because each agent is only ever optimising its
own return.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Hashable, List


class QLearningAgent:
    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 10_000,
        seed: int | None = None,
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = max(1, epsilon_decay_steps)
        self.q: dict = defaultdict(lambda: [0.0] * n_actions)
        self._step = 0
        self.rng = random.Random(seed)

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self._step / self.epsilon_decay_steps)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def _argmax(self, values: List[float]) -> int:
        best = max(values)
        best_actions = [a for a, v in enumerate(values) if v == best]
        return self.rng.choice(best_actions)

    def act(self, state: Hashable) -> int:
        """Epsilon-greedy action selection; also advances the epsilon schedule."""
        self._step += 1
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        return self._argmax(self.q[state])

    def greedy_act(self, state: Hashable) -> int:
        """Greedy action selection with no exploration and no schedule update."""
        return self._argmax(self.q[state])

    def update(self, state: Hashable, action: int, reward: float, next_state: Hashable, done: bool) -> None:
        target = reward
        if not done:
            target += self.gamma * max(self.q[next_state])
        self.q[state][action] += self.alpha * (target - self.q[state][action])
