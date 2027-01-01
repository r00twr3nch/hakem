"""How sure we can be. Standard library only, and the same input gives the same output."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

RESAMPLES = 10_000
SEED = 20240229


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    @property
    def includes_zero(self) -> bool:
        return self.low <= 0 <= self.high


def bootstrap(values: Sequence[float], resamples: int = RESAMPLES) -> Interval:
    """A 95% percentile interval for the mean, resampling whole questions."""
    if not values:
        raise ValueError("nothing to resample")
    rng = random.Random(SEED)
    size = len(values)
    means = sorted(sum(rng.choices(values, k=size)) / size for _ in range(resamples))
    cut = int(resamples * 0.025)
    return Interval(sum(values) / size, means[cut], means[resamples - 1 - cut])


def sign_test(wins: int, losses: int) -> float:
    """Chance of a split at least this uneven if each side were equally likely to win."""
    decided = wins + losses
    if not decided:
        return 1.0
    tail = sum(comb(decided, k) for k in range(max(wins, losses), decided + 1))
    return min(1.0, 2 * tail / 2**decided)


def kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa. None when chance alone explains everything, so it is undefined."""
    if not pairs:
        return None
    size = len(pairs)
    observed = sum(one == two for one, two in pairs)
    # Kept in whole numbers so that a constant rater gives exactly zero below the line.
    expected = sum(
        sum(one == label for one, _ in pairs) * sum(two == label for _, two in pairs)
        for label in {label for pair in pairs for label in pair}
    )
    if expected == size * size:
        return None
    return (observed * size - expected) / (size * size - expected)
