"""Shared metrics for analysing multi-agent training runs."""
from __future__ import annotations

import random
import statistics
from typing import Callable, Sequence, Tuple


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


def iqm(values: Sequence[float]) -> float:
    """Interquartile mean: the mean of the middle 50% of values.

    Follows the windowed-overlap definition from Agarwal et al. (2021),
    "Deep Reinforcement Learning at the Edge of the Statistical
    Precipice" (rliable) -- each sorted value is weighted by how much its
    unit-width bucket overlaps [0.25n, 0.75n], so values straddling the
    quartile boundary count partially rather than being dropped outright.
    More robust to the occasional outlier seed than a plain mean, without
    needing as many seeds as a full median/CI comparison would.
    """
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return 0.0
    lo, hi = 0.25 * n, 0.75 * n
    weighted_total = 0.0
    weight_sum = 0.0
    for i, x in enumerate(xs):
        overlap = max(0.0, min(i + 1, hi) - max(i, lo))
        weighted_total += overlap * x
        weight_sum += overlap
    return weighted_total / weight_sum if weight_sum > 0 else statistics.mean(xs)


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = statistics.mean,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int | None = None,
) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for ``statistic`` over ``values``.

    Resamples ``values`` with replacement ``n_resamples`` times, recomputes
    ``statistic`` on each resample, and returns the percentile interval of
    the resulting distribution. Works for any statistic (mean, iqm, ...),
    which a parametric CI formula would not.
    """
    xs = list(values)
    n = len(xs)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    estimates = sorted(statistic([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo_idx = int((1 - confidence) / 2 * n_resamples)
    hi_idx = min(int((1 + confidence) / 2 * n_resamples), n_resamples - 1)
    return (estimates[lo_idx], estimates[hi_idx])
