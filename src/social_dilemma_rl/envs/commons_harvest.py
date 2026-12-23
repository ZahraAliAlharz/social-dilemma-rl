"""A simplified spatial commons-harvest gridworld.

Apples regrow stochastically based on the local density of other apples, so
harvesting a patch bare can drive it to local extinction with no way back.
This is a lightweight reimplementation of the spatial "tragedy of the
commons" dilemma used by Leibo et al. (2017, AAMAS) and Perolat et al.
(2017) to study sequential social dilemmas: individually rational
harvesting can destroy the shared resource that every agent depends on.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

ACTIONS = ["up", "down", "left", "right", "stay", "fine"]
_MOVES = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
    4: (0, 0),
    5: (0, 0),  # fine/dummy: never moves, whether or not it does anything else
}
PUNISHMENT_MODES = ("off", "dummy", "fine")


class CommonsHarvestEnv:
    """N agents move on a grid and harvest apples for individual reward.

    An empty cell regrows an apple with a probability that increases with
    the number of apples within ``regrowth_radius`` of it. A cell with no
    apple neighbours essentially never regrows, so a fully-harvested
    neighbourhood is a point of no return within an episode.
    """

    def __init__(
        self,
        height: int = 10,
        width: int = 10,
        n_agents: int = 4,
        initial_apple_density: float = 0.3,
        regrowth_radius: int = 2,
        regrowth_rate: float = 0.05,
        view_radius: int = 2,
        episode_len: int = 300,
        agent_visibility: bool = False,
        punishment_mode: str = "off",
        fine_cost_self: float = 1.0,
        fine_cost_target: float = 50.0,
        seed: int | None = None,
    ):
        if punishment_mode not in PUNISHMENT_MODES:
            raise ValueError(f"punishment_mode must be one of {PUNISHMENT_MODES}, got {punishment_mode!r}.")
        self.height = height
        self.width = width
        self.n_agents = n_agents
        self.initial_apple_density = initial_apple_density
        self.regrowth_radius = regrowth_radius
        self.regrowth_rate = regrowth_rate
        self.view_radius = view_radius
        self.episode_len = episode_len
        self.agent_visibility = agent_visibility
        self.punishment_mode = punishment_mode
        self.fine_cost_self = fine_cost_self
        self.fine_cost_target = fine_cost_target
        self.n_actions = 6 if punishment_mode != "off" else 5
        self.rng = np.random.default_rng(seed)
        self.apples: np.ndarray | None = None
        self.positions: List[Tuple[int, int]] = []
        self._t = 0

    def reset(self) -> List[tuple]:
        self.apples = self.rng.random((self.height, self.width)) < self.initial_apple_density
        n_cells = self.height * self.width
        cells = self.rng.choice(n_cells, size=self.n_agents, replace=False)
        self.positions = [(int(c // self.width), int(c % self.width)) for c in cells]
        self._t = 0
        return [self._obs(i) for i in range(self.n_agents)]

    def _obs(self, agent_idx: int) -> tuple:
        r, c = self.positions[agent_idx]
        vr = self.view_radius
        patch = np.zeros((2 * vr + 1, 2 * vr + 1), dtype=np.int8)
        for dr in range(-vr, vr + 1):
            for dc in range(-vr, vr + 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.height and 0 <= cc < self.width:
                    patch[dr + vr, dc + vr] = 1 if self.apples[rr, cc] else 0
        obs = tuple(int(x) for x in patch.flatten())
        if self.agent_visibility:
            obs = obs + (self._nearby_agent_bucket(agent_idx),)
        return obs

    def _nearby_agent_bucket(self, agent_idx: int) -> int:
        """Coarse count of other agents within view_radius: 0, 1, or 2 (meaning "2+").

        Deliberately coarse (3 buckets, not an exact count or positions) so the
        state space grows by a constant factor rather than scaling with
        n_agents -- see "What I'd do next" in the README for the reasoning.
        """
        r, c = self.positions[agent_idx]
        vr = self.view_radius
        count = 0
        for j, (rr, cc) in enumerate(self.positions):
            if j != agent_idx and abs(rr - r) <= vr and abs(cc - c) <= vr:
                count += 1
        return min(count, 2)

    def _visible_apple_count(self, agent_idx: int) -> int:
        """Count of apples within the agent's view_radius patch.

        Kept separate from `_obs` so it stays correct regardless of
        `agent_visibility`'s effect on the observation format -- used by the
        proxy sustainability bonus in train.py.
        """
        r, c = self.positions[agent_idx]
        vr = self.view_radius
        count = 0
        for dr in range(-vr, vr + 1):
            for dc in range(-vr, vr + 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.height and 0 <= cc < self.width and self.apples[rr, cc]:
                    count += 1
        return count

    def _regrow(self) -> None:
        assert self.apples is not None
        new_apples = self.apples.copy()
        empty_r, empty_c = np.where(~self.apples)
        if len(empty_r) == 0:
            return
        rr = self.regrowth_radius
        for r, c in zip(empty_r, empty_c):
            r0, r1 = max(0, r - rr), min(self.height, r + rr + 1)
            c0, c1 = max(0, c - rr), min(self.width, c + rr + 1)
            neighbours = int(self.apples[r0:r1, c0:c1].sum())
            if neighbours == 0:
                continue
            p = 1 - (1 - self.regrowth_rate) ** neighbours
            if self.rng.random() < p:
                new_apples[r, c] = True
        self.apples = new_apples

    def _nearest_agent_in_range(self, agent_idx: int) -> int | None:
        """Index of the nearest other agent within view_radius (Chebyshev,
        matching the square neighbourhood used elsewhere in this env), or
        None if nobody is in range. Ties for nearest are broken by this
        env's own RNG, so outcomes stay reproducible given a fixed seed.
        """
        r, c = self.positions[agent_idx]
        vr = self.view_radius
        candidates = []
        best_dist = None
        for j, (rr, cc) in enumerate(self.positions):
            if j == agent_idx:
                continue
            dr, dc = abs(rr - r), abs(cc - c)
            if dr > vr or dc > vr:
                continue
            dist = max(dr, dc)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                candidates = [j]
            elif dist == best_dist:
                candidates.append(j)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        return int(self.rng.choice(candidates))

    def step(self, actions: List[int]):
        if len(actions) != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} actions, got {len(actions)}.")
        rewards = [0.0] * self.n_agents
        new_positions = []
        for i, a in enumerate(actions):
            dr, dc = _MOVES[a]
            r, c = self.positions[i]
            nr = min(max(0, r + dr), self.height - 1)
            nc = min(max(0, c + dc), self.width - 1)
            new_positions.append((nr, nc))
        self.positions = new_positions
        for i, (r, c) in enumerate(self.positions):
            if self.apples[r, c]:
                self.apples[r, c] = False
                rewards[i] = 1.0

        fine_adjustments = [0.0] * self.n_agents
        fines_attempted = 0
        fines_hit = 0
        if self.punishment_mode == "fine":
            # Resolved against pre-move positions' nearest-neighbour relationships
            # as of this step's new positions -- fines happen after movement,
            # same as harvesting above, so a fine can't be dodged by the move
            # that triggered it (the fining agent itself never moves anyway).
            for i, a in enumerate(actions):
                if a != 5:
                    continue
                fines_attempted += 1
                target = self._nearest_agent_in_range(i)
                if target is None:
                    continue
                fines_hit += 1
                fine_adjustments[i] -= self.fine_cost_self
                fine_adjustments[target] -= self.fine_cost_target
        elif self.punishment_mode == "dummy":
            fines_attempted = sum(1 for a in actions if a == 5)

        self._regrow()
        self._t += 1
        done = self._t >= self.episode_len
        obs = [self._obs(i) for i in range(self.n_agents)]
        info = {
            "total_apples": int(self.apples.sum()),
            "fines_attempted": fines_attempted,
            "fines_hit": fines_hit,
            "fine_adjustments": fine_adjustments,
        }
        return obs, rewards, done, info
