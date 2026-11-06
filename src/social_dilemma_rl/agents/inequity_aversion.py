"""Inequity-averse reward shaping (Hughes et al., NeurIPS 2018).

Wraps a vector of raw per-agent rewards and returns a shaped reward that
penalises an agent both for falling behind other agents (envy / "disadvantageous
inequity") and for getting ahead of them (guilt / "advantageous inequity"),
measured against a temporally-smoothed running trace of each agent's reward
rather than the instantaneous reward. This is what lets independent,
self-interested learners sustain cooperation in intertemporal social
dilemmas where naive reward-maximisation collapses it -- e.g. it keeps a
commons-harvest population from racing each other to deplete the resource.
"""
from __future__ import annotations

from typing import List


class InequityAversion:
    def __init__(self, n_agents: int, alpha: float = 5.0, beta: float = 0.05, smoothing: float = 0.01):
        if n_agents < 2:
            raise ValueError("Inequity aversion requires at least 2 agents to compare.")
        self.n_agents = n_agents
        self.alpha = alpha  # weight on disadvantageous inequity (envy)
        self.beta = beta  # weight on advantageous inequity (guilt)
        self.smoothing = smoothing
        self.traces = [0.0] * n_agents

    def reset(self) -> None:
        self.traces = [0.0] * self.n_agents

    def shape(self, rewards: List[float]) -> List[float]:
        for i, r in enumerate(rewards):
            self.traces[i] += self.smoothing * (r - self.traces[i])

        shaped = []
        n_others = self.n_agents - 1
        for i in range(self.n_agents):
            envy = sum(max(0.0, self.traces[j] - self.traces[i]) for j in range(self.n_agents) if j != i)
            guilt = sum(max(0.0, self.traces[i] - self.traces[j]) for j in range(self.n_agents) if j != i)
            penalty = (self.alpha * envy + self.beta * guilt) / n_others
            shaped.append(rewards[i] - penalty)
        return shaped
