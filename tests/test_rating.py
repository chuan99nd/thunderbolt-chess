"""The rating pipeline against known answers (INV-5, docs/METHODOLOGY.md section 3)."""

import math

import numpy as np
import pytest

from thunderbolt import arena, rating


def test_elo_of_known_scores() -> None:
    # by the definition in docs/GLOSSARY.md: a difference d predicts 1 / (1 + 10^(-d/400))
    assert rating.elo_difference(0.5) == 0
    assert rating.elo_difference(10 / 11) == pytest.approx(400)  # ten to one is 400 Elo
    assert rating.elo_difference(0.75) == pytest.approx(400 * math.log10(3))
    assert rating.elo_difference(0.25) == pytest.approx(-400 * math.log10(3))
    assert rating.expected_score(400) == pytest.approx(10 / 11)
    assert rating.expected_score(0) == 0.5
    for elo in (-700, -35, 0, 12.5, 250):
        assert rating.elo_difference(rating.expected_score(elo)) == pytest.approx(elo)
    assert rating.elo_difference(1) == math.inf and rating.elo_difference(0) == -math.inf
    with pytest.raises(ValueError):
        rating.elo_difference(1.01)


def test_the_interval_of_a_hand_computed_match() -> None:
    # pairs 1, 0.5, 0.5, 0: mean 0.5; sample variance (0.25 + 0 + 0 + 0.25) / 3;
    # se = sqrt(1/6) / 2; delta method: se * 400 / (ln 10 * 0.5 * 0.5)
    found = rating.estimate([1, 0.5, 0.5, 0])
    se = math.sqrt(1 / 6) / 2
    half = 1.959964 * se * 400 / (math.log(10) * 0.25)
    assert (found.pairs, found.score, found.elo) == (4, 0.5, 0)
    assert found.score_interval == pytest.approx((0.5 - 1.959964 * se, 0.5 + 1.959964 * se))
    assert found.elo_interval == pytest.approx((-half, half))
    assert half == pytest.approx(278.0, abs=0.05)  # the same sum on paper


def test_the_pair_is_the_unit_not_the_game() -> None:
    # the same games paired differently: wins and losses inside each pair cancel
    cancelling = rating.estimate([0.5] * 10)
    split = rating.estimate([1, 0] * 5)
    assert cancelling.score == split.score == 0.5
    assert cancelling.elo_interval == (0, 0)
    # sample sd sqrt(2.5 / 9), se = sd / sqrt(10), times 400 / (ln 10 * 0.25), times 1.96
    assert split.elo_interval[1] == pytest.approx(227.0, abs=0.05)


def test_a_one_sided_match_has_no_elo_interval() -> None:
    won = rating.estimate([1, 1, 1])
    assert (won.elo, won.elo_interval, won.elo_bootstrap) == (math.inf, None, None)
    assert won.score_interval == (1, 1)
    assert rating.estimate([0, 0]).elo == -math.inf
    with pytest.raises(ValueError, match="two pairs"):
        rating.estimate([0.5])


def test_the_bootstrap_is_fixed_by_its_seed() -> None:
    pairs = [1, 0.75, 0.5, 0.5, 0.25, 1, 0.75, 0.5]
    assert rating.estimate(pairs, seed=1) == rating.estimate(pairs, seed=1)
    assert (
        rating.estimate(pairs, seed=1).elo_bootstrap != rating.estimate(pairs, seed=2).elo_bootstrap
    )


def simulated_pairs(
    rng: np.random.Generator, elo: float, matches: int, pairs: int, opening_sd: float = 0
) -> tuple[np.ndarray, float]:
    """Pair scores of ``matches`` matches between players ``elo`` apart, and the true Elo.

    Each game is drawn 40% of the time and the first mover is worth 60 Elo,
    so the two games of a pair pull opposite ways, as real ones do. With
    ``opening_sd``, every opening also favours its first mover by a normal
    number of Elo with that spread, the same in both games of its pair:
    the correlation that makes the pair the unit.
    """
    draw, first_move = 0.4, 60

    def expected(side: np.ndarray) -> np.ndarray:
        return 1 / (1 + 10 ** (-(elo + side) / 400))

    def games(expected: np.ndarray) -> np.ndarray:
        u = rng.random((matches, pairs))
        # fewer draws where one side is nearly sure to win, so the mean stays ``expected``
        half = np.minimum(draw / 2, np.minimum(expected, 1 - expected))
        return np.where(u < expected - half, 1.0, np.where(u < expected + half, 0.5, 0.0))

    red = np.full((matches, pairs), float(first_move))
    if opening_sd:
        red += rng.normal(0, opening_sd, (matches, pairs))
        # the true score averages over openings: a fresh, large sample of them
        mean = first_move + np.random.default_rng(0).normal(0, opening_sd, 2_000_000)
    else:
        mean = np.array([float(first_move)])
    truth = rating.elo_difference(float((expected(mean) + expected(-mean)).mean() / 2))
    return (games(expected(red)) + games(expected(-red))) / 2, truth


@pytest.mark.parametrize("elo", [0, 100])
def test_known_strengths_are_recovered_at_the_stated_coverage(elo: float) -> None:
    # 2,000 matches of 200 pairs: a 95% interval should hold the truth in
    # 95% of them; the count has a standard error of 0.5%, so allow 93-97%
    matches, truth = simulated_pairs(np.random.default_rng(20261229), elo, 2000, 200)
    found = [rating.estimate(pairs, resamples=1) for pairs in matches]
    covered = np.mean([e.elo_interval[0] <= truth <= e.elo_interval[1] for e in found])
    assert 0.93 <= covered <= 0.97
    assert np.mean([e.elo for e in found]) == pytest.approx(truth, abs=2)
    # and the interval is no wider than it has to be: its width matches the spread
    width = np.mean([e.elo_interval[1] - e.elo_interval[0] for e in found])
    assert width == pytest.approx(2 * 1.96 * np.std([e.elo for e in found]), rel=0.05)


def test_the_interval_holds_when_the_games_of_a_pair_are_correlated() -> None:
    # openings worth up to a few hundred Elo to their first mover: what one
    # player gains from an opening as Red it gives back as Black
    matches, truth = simulated_pairs(np.random.default_rng(20261229), 100, 2000, 200, 250)
    found = [rating.estimate(pairs, resamples=1) for pairs in matches]
    covered = np.mean([e.elo_interval[0] <= truth <= e.elo_interval[1] for e in found])
    assert 0.93 <= covered <= 0.97
    assert np.mean([e.elo for e in found]) == pytest.approx(truth, abs=2)
    width = np.mean([e.elo_interval[1] - e.elo_interval[0] for e in found])
    assert width == pytest.approx(2 * 1.96 * np.std([e.elo for e in found]), rel=0.05)


def test_the_bootstrap_interval_agrees_with_the_delta_method() -> None:
    # 300 matches: the coverage count has a standard error of 1.3%
    matches, truth = simulated_pairs(np.random.default_rng(7), 100, 300, 200)
    found = [rating.estimate(pairs, resamples=1000, seed=i) for i, pairs in enumerate(matches)]
    covered = np.mean([e.elo_bootstrap[0] <= truth <= e.elo_bootstrap[1] for e in found])
    assert 0.91 <= covered <= 0.99
    for e in found[:50]:
        assert e.elo_bootstrap == pytest.approx(e.elo_interval, abs=6)


def test_an_a_a_match_through_the_arena_is_indistinguishable_from_zero() -> None:
    # two random movers differ only in their seed
    players = [arena.RandomPlayer(1), arena.RandomPlayer(2)]
    openings = arena.random_openings(count=100, plies=4, seed=5)
    games = arena.play_match(players, openings, max_plies=300)
    found = rating.estimate(arena.pair_scores(games, 0, 1))
    assert found.pairs == 100
    assert found.elo_interval[0] <= 0 <= found.elo_interval[1]
    assert found.elo_bootstrap[0] <= 0 <= found.elo_bootstrap[1]
    assert found.elo_interval[1] - found.elo_interval[0] < 200  # it did measure something


def test_games_needed_reproduces_the_methodology_table() -> None:
    # docs/METHODOLOGY.md section 2, sigma_game 0.4, 5% significance, 80% power:
    # 50 Elo about 240 games, 20 about 1,500, 10 about 6,000
    assert rating.games_needed(50, 0.4) == pytest.approx(240, rel=0.02)
    assert rating.games_needed(20, 0.4) == pytest.approx(1500, rel=0.02)
    assert rating.games_needed(10, 0.4) == pytest.approx(6000, rel=0.02)
    assert rating.games_needed(10, 0.4, power=0.9) > rating.games_needed(10, 0.4)
