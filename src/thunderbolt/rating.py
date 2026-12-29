"""From match results to Elo, with uncertainty at the level of the pair.

The formulas are those of docs/METHODOLOGY.md section 2. The unit is the
pair, two games from one opening with colours swapped, because the two
games are correlated. An instrument (INV-5): pure, and fixed by its seed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_Z95 = NormalDist().inv_cdf(0.975)


def expected_score(elo: float) -> float:
    """The score fraction an Elo difference predicts."""
    return 1 / (1 + 10 ** (-elo / 400))


def elo_difference(score: float) -> float:
    """The Elo difference a score fraction implies; infinite at 0 and 1."""
    if not 0 <= score <= 1:
        raise ValueError(f"not a score fraction: {score}")
    if score in (0, 1):
        return math.inf if score else -math.inf
    return 400 * math.log10(score / (1 - score))


@dataclass(frozen=True)
class Estimate:
    """One player's result against another. Intervals are 95%.

    A score of exactly 0 or 1 puts no bound on the Elo difference: ``elo``
    is then infinite and both Elo intervals are None. The match was too
    one-sided to measure, and the score interval is all there is.
    """

    pairs: int
    score: float
    score_interval: tuple[float, float]
    elo: float
    elo_interval: tuple[float, float] | None  # delta method
    elo_bootstrap: tuple[float, float] | None  # percentiles over resampled pairs


def estimate(pair_scores: Sequence[float], *, resamples: int = 2000, seed: int = 0) -> Estimate:
    """Score and Elo difference from the mean score of each pair.

    The two Elo intervals are meant to be read together: where they
    disagree materially, neither is reported before the reason is known.
    """
    pairs = np.asarray(pair_scores, dtype=float)
    n = len(pairs)
    if n < 2:
        raise ValueError("an interval needs at least two pairs")
    score = float(pairs.mean())
    se = float(pairs.std(ddof=1)) / math.sqrt(n)
    score_interval = (max(0.0, score - _Z95 * se), min(1.0, score + _Z95 * se))
    elo = elo_difference(score)
    if math.isinf(elo):
        return Estimate(n, score, score_interval, elo, None, None)
    se_elo = se * 400 / (math.log(10) * score * (1 - score))
    means = pairs[np.random.default_rng(seed).integers(n, size=(resamples, n))].mean(axis=1)
    # Elo rises with the score, so its percentiles are those of the mean
    low, high = (elo_difference(float(q)) for q in np.quantile(means, [0.025, 0.975]))
    return Estimate(
        n, score, score_interval, elo, (elo - _Z95 * se_elo, elo + _Z95 * se_elo), (low, high)
    )


def games_needed(elo: float, sigma_game: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Games for a two-sided test to detect ``elo`` near an even score.

    ``sigma_game`` is the standard deviation of one game's score; it
    depends on the draw rate and has to be measured.
    """
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return math.ceil((z * sigma_game / (elo * math.log(10) / 1600)) ** 2)
