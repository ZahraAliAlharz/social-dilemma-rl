"""Iterated matrix-game environments: Prisoner's Dilemma, Stag Hunt, and Chicken.

Two agents repeatedly choose to cooperate (0) or defect (1). The payoff
structure determines whether individually rational play collides with
collectively rational play -- the defining feature of a social dilemma.
"""
from __future__ import annotations

from typing import Dict, Tuple

COOPERATE = 0
DEFECT = 1

Payoff = Dict[Tuple[int, int], Tuple[float, float]]

GAMES: Dict[str, Payoff] = {
    # Mutual cooperation beats mutual defection, but each player is
    # individually better off defecting regardless of what the other does.
    "prisoners_dilemma": {
        (COOPERATE, COOPERATE): (3.0, 3.0),
        (COOPERATE, DEFECT): (0.0, 5.0),
        (DEFECT, COOPERATE): (5.0, 0.0),
        (DEFECT, DEFECT): (1.0, 1.0),
    },
    # Mutual cooperation is the best outcome for both, but cooperating is
    # risky: if your partner defects you do worse than if you had defected
    # too. Coordination, not temptation, is the obstacle here.
    "stag_hunt": {
        (COOPERATE, COOPERATE): (4.0, 4.0),
        (COOPERATE, DEFECT): (0.0, 3.0),
        (DEFECT, COOPERATE): (3.0, 0.0),
        (DEFECT, DEFECT): (2.0, 2.0),
    },
    # An anti-coordination game: both defecting is the worst outcome for
    # both, so there is pressure to avoid mutual defection, but whoever
    # cooperates while the other defects is exploited.
    "chicken": {
        (COOPERATE, COOPERATE): (3.0, 3.0),
        (COOPERATE, DEFECT): (1.0, 4.0),
        (DEFECT, COOPERATE): (4.0, 1.0),
        (DEFECT, DEFECT): (0.0, 0.0),
    },
}


class IteratedMatrixGameEnv:
    """A two-player repeated matrix game with a bounded action-history state.

    Each agent observes the joint action played over the last
    ``history_len`` rounds, so a tabular Q-learner can condition its policy
    on recent play (e.g. tit-for-tat-style strategies) without needing
    function approximation over an unbounded history.
    """

    def __init__(self, game: str = "prisoners_dilemma", history_len: int = 1, episode_len: int = 200):
        if game not in GAMES:
            raise ValueError(f"Unknown game '{game}'. Choose from {list(GAMES)}.")
        self.game = game
        self.payoffs = GAMES[game]
        self.history_len = history_len
        self.episode_len = episode_len
        self.n_agents = 2
        self.n_actions = 2
        self._history: Tuple[Tuple[int, int], ...] = ()
        self._t = 0

    def reset(self) -> Tuple[tuple, tuple]:
        self._history = ((COOPERATE, COOPERATE),) * self.history_len
        self._t = 0
        obs = self._obs()
        return obs, obs

    def _obs(self) -> tuple:
        return self._history

    def step(self, action_0: int, action_1: int):
        if action_0 not in (COOPERATE, DEFECT) or action_1 not in (COOPERATE, DEFECT):
            raise ValueError("Actions must be 0 (cooperate) or 1 (defect).")
        r0, r1 = self.payoffs[(action_0, action_1)]
        if self.history_len > 0:
            self._history = (*self._history[1:], (action_0, action_1))
        self._t += 1
        done = self._t >= self.episode_len
        obs = self._obs()
        info = {"mutual_cooperation": action_0 == COOPERATE and action_1 == COOPERATE}
        return (obs, obs), (r0, r1), done, info
