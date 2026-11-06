"""Shared metrics for analysing multi-agent training runs."""
from __future__ import annotations

from typing import Sequence


def gini(values: Sequence[float]) -> float:
    """Gini coefficient of a set of per-agent totals.

    0 means every agent collected exactly the same amount (perfect
    equality); it approaches 1 as one agent collects everything and the
    rest collect nothing.
    """
    values = sorted(values)
    n = len(values)
    total = sum(values)
    if n == 0 or total == 0:
        return 0.0
    weighted_sum = sum(i * v for i, v in enumerate(values, start=1))
    return (2 * weighted_sum) / (n * total) - (n + 1) / n


def cooperation_rate(joint_actions: Sequence[tuple]) -> float:
    """Fraction of rounds in which both players chose to cooperate (action 0)."""
    if not joint_actions:
        return 0.0
    mutual = sum(1 for a0, a1 in joint_actions if a0 == 0 and a1 == 0)
    return mutual / len(joint_actions)
