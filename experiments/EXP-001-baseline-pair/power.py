"""How many seeds EXP-001 needs: the plan's analysis on simulated trainings.

    uv run python experiments/EXP-001-baseline-pair/power.py

Every training has its own true Elo, spread by ``tau`` around its arm's.
Assumes sigma_game = 0.4 (A-001) and Elo differences that add up.
"""

from math import log, sqrt

import numpy as np

T95 = {3: 4.303, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}  # Student's t, S - 1 degrees
GAMES, SIGMA_GAME, HOURS, MATCHES = 1000, 0.4, 1.77, 50_000


def main() -> None:
    rng = np.random.default_rng(1)
    noise = SIGMA_GAME / sqrt(GAMES) * 1600 / log(10)  # Elo, one match of 500 pairs
    print("seeds hours tau | adopt: gain 0, 10, 20 | below 20 shown at gain 5 | half | H2 shown")
    for seeds, t in T95.items():
        low = np.quantile(rng.chisquare(seeds - 1, 400_000), 0.025)
        for tau in (3, 5, 10, 15):

            def bounds(
                gain: float, seeds: int = seeds, tau: int = tau, t: float = t
            ) -> tuple[np.ndarray, np.ndarray]:
                found = rng.normal(gain, sqrt(2 * tau**2 + noise**2), (MATCHES, seeds))
                half = t * found.std(1, ddof=1) / sqrt(seeds)
                return found.mean(1) - half, found.mean(1) + half

            adopt = [(bounds(gain)[0] > 0).mean() for gain in (0, 10, 20)]
            lower, upper = bounds(5)
            # a round robin leaves noise^2 / seeds in the variance of the ratings
            left = noise**2 / seeds
            total = (tau**2 + left) * rng.chisquare(seeds - 1, MATCHES) / low
            shown = (np.sqrt(np.maximum(total - left, 0)) <= 7.2).mean()
            print(
                f"{seeds:5} {(2 * seeds + 0.75) * HOURS:5.0f} {tau:3} |",
                *(f"{share:.2f}" for share in adopt),
                f"| {(upper < 20).mean():.2f} | {(upper - lower).mean() / 2:.0f} | {shown:.2f}",
            )


if __name__ == "__main__":
    main()
