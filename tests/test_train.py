"""The training step against its definition, and every execution setting against the plain one."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from thunderbolt import models, monitor, rules, train
from thunderbolt.rules import Outcome, Position

CONTROL = "board-transformer/1.0.0"
CONFIG = train.Config(steps=100, batch_size=16, learning_rate=1e-3, warmup=10)


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load(CONTROL)


def batches(size: int, seed: int = 0, repeat: bool = False):
    """Batches shaped like a recipe's, from random games under the rules engine."""
    rng = np.random.default_rng(seed)
    while True:
        rows = []
        while len(rows) < size:
            position = Position()
            for _ in range(int(rng.integers(0, 60))):
                moves = position.legal_moves()
                if not moves or position.outcome()[0]:
                    break
                position.push(moves[rng.integers(len(moves))])
            if moves := position.legal_moves():
                board, turn = models.arrays(position)
                rows.append((board[0], turn[0], moves[rng.integers(len(moves))]))
        boards, turns, played = (np.array(column) for column in zip(*rows, strict=True))
        batch = {
            "board": boards,
            "turn": turns.astype(np.uint8),
            "move": played.astype(np.uint16),
            "outcome": rng.integers(Outcome.RED_WINS, Outcome.DRAW + 1, size).astype(np.uint8),
        }
        while repeat:
            yield batch
        yield batch


def test_batch_legal_moves_equal_the_position_class_along_random_games() -> None:
    # Position.legal_moves is checked against the reference engine in test_rules.py
    rng, boards, turns, expected = np.random.default_rng(3), [], [], []
    for _ in range(10):
        position = Position()
        for _ in range(80):
            moves = position.legal_moves()
            board, turn = models.arrays(position)
            boards.append(board[0])
            turns.append(turn[0])
            expected.append(moves)
            if not moves:
                break
            position.push(moves[rng.integers(len(moves))])
    found = rules.legal_moves(np.array(boards), np.array(turns))
    assert [row[row != 65535].tolist() for row in found] == expected
    with pytest.raises(ValueError, match="board 1 "):
        rules.legal_moves(np.stack([boards[0], np.zeros(90, np.uint8)]), np.zeros(2, np.uint8))


def test_the_loss_is_the_softmax_over_legal_moves_written_out(version) -> None:
    raw = next(batches(8))
    network = version.build(0).double()
    policy, value = train.losses(network, train.prepare(version, raw))
    with torch.no_grad():
        tables, results = network(version.encode(raw["board"], raw["turn"]))
    by_hand = [0.0, 0.0]
    for i, turn in enumerate(raw["turn"]):
        # the board, the moves and the result as the mover sees them (D-030)
        def seen(move: int, turn: int = turn) -> tuple[int, int]:
            origin, target = divmod(int(move), 90)
            return (89 - origin, 89 - target) if turn else (origin, target)

        legal = [m for m in rules.legal_moves(raw["board"][i : i + 1], raw["turn"][i : i + 1])[0]]
        scores = [tables[i][seen(m)].item() for m in legal if m != 65535]
        total = math.log(sum(math.exp(score) for score in scores))
        by_hand[0] += total - tables[i][seen(raw["move"][i])].item()
        outcome = raw["outcome"][i]
        won = outcome == (Outcome.BLACK_WINS if turn else Outcome.RED_WINS)
        place = 1 if outcome == Outcome.DRAW else 0 if won else 2
        by_hand[1] += -F.log_softmax(results[i], 0)[place].item()
    assert policy.item() == pytest.approx(by_hand[0], rel=1e-9)
    assert value.item() == pytest.approx(by_hand[1], rel=1e-9)


def test_an_illegal_move_is_refused(version) -> None:
    raw = next(batches(4))
    raw["move"][2] = 0
    with pytest.raises(ValueError, match="not legal"):
        train.prepare(version, raw)


def test_the_learning_rate_warms_up_and_falls_to_zero() -> None:
    rates = [CONFIG.rate(step) for step in range(101)]
    assert rates[0] == pytest.approx(1e-4) and max(rates) == rates[9] == pytest.approx(1e-3)
    assert rates[55] == pytest.approx(5e-4)  # half way down the cosine
    assert rates[100] == pytest.approx(0, abs=1e-12)


def test_only_the_matrices_of_linear_layers_decay(version) -> None:
    training = train.Training(version, batches(16), CONFIG, train.Execution(), seed=0)
    decayed = {id(p) for p in training.optimizer.param_groups[0]["params"]}
    names = {n for n, p in training.network.named_parameters() if id(p) in decayed}
    assert len(names) == 6 * 6 + 3  # per layer 4 of attention and 2 of feed-forward; the outputs
    assert not any("norm" in n or "bias" in n or "embedding" in n for n in names)


EXECUTIONS = {
    "micro_batch": {"micro_batch": 4},
    "uneven_micro_batch": {"micro_batch": 5},
}


@pytest.mark.parametrize("name", EXECUTIONS)
def test_an_execution_setting_leaves_the_weights_as_they_were(version, name) -> None:
    # double precision, so that what is left is the arithmetic and not its rounding
    def weights(execution: train.Execution) -> torch.Tensor:
        training = train.Training(version, batches(16), CONFIG, execution, seed=0)
        training.network.double()
        for _ in range(3):
            training.step()
        return torch.cat([p.detach().flatten() for p in training.network.parameters()])

    start = torch.cat([p.detach().flatten() for p in version.build(0).double().parameters()])
    plain = weights(train.Execution())
    changed = weights(replace(train.Execution(), **EXECUTIONS[name]))
    moved = (plain - start).norm()
    assert moved > 0
    assert (changed - plain).norm() / moved < 1e-9


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac's GPU")
def test_tiled_attention_gives_the_gradient_of_the_plain_step(version) -> None:
    # single precision: read against double, and against the error of the plain step
    batch = train.prepare(version, next(batches(16)))

    def gradient(execution: train.Execution, dtype: torch.dtype) -> torch.Tensor:
        network = version.build(0).to(execution.device, dtype)
        train.accumulate(network, batch, execution)
        return torch.cat([p.grad.flatten().cpu().double() for p in network.parameters()])

    exact = gradient(train.Execution(), torch.float64)
    plain = gradient(train.Execution(device="mps"), torch.float32)
    tiled = train.Execution(device="mps", micro_batch=4, tiled_attention=True)
    ours = gradient(tiled, torch.float32)
    assert (ours - exact).norm() <= 2 * (plain - exact).norm()


def test_scores_are_the_losses_and_measures_written_out(version) -> None:
    raw = next(batches(12))
    batch, network = train.prepare(version, raw), version.build(0).double()
    halves = [train.prepare(version, {k: v[i : i + 6] for k, v in raw.items()}) for i in (0, 6)]
    scores = train.score(network, halves, "cpu")
    with torch.no_grad():
        policy, value = train.losses(network, batch)
        tables, results = network(batch.tokens)
    assert scores["policy_loss"].sum() == pytest.approx(policy.item())
    assert scores["value_loss"].sum() == pytest.approx(value.item())
    for i in range(12):
        chance, legal = tables[i].flatten().softmax(0), batch.legal[i][~batch.unused[i]]
        assert scores["legal_mass"][i] == pytest.approx(chance[legal].sum().item())
        assert scores["top1"][i] == (chance[legal].argmax().item() == batch.played[i].item())
        win, draw, _ = results[i].softmax(0).tolist()
        points = {0: 1.0, 1: 0.5, 2: 0.0}[batch.result[i].item()]
        assert scores["value_error"][i] == pytest.approx(abs(win + draw / 2 - points))


def test_mean_by_game_resamples_games() -> None:
    game = np.repeat(np.arange(200), 50)
    values = np.repeat(np.random.default_rng(0).normal(size=200), 50)  # one number per game
    n, mean, low, high = train.mean_by_game(values, game)
    assert n == 200 and mean == pytest.approx(values.mean())
    # the width of 200 independent numbers, not of 10,000
    assert high - low == pytest.approx(2 * 1.96 * values.std() / math.sqrt(200), rel=0.1)


def fitted(version, record, **changes):
    config = replace(CONFIG, steps=6, warmup=2, **changes)
    training = train.Training(version, batches(16), config, train.Execution(), seed=0)
    held = {"validation": [train.prepare(version, next(batches(8, seed=5)))]}
    scores = train.fit(training, record, held, report_every=2, score_every=3, snapshots=[3, 6])
    return training, held, scores


def test_fit_keeps_the_history_and_the_weights(version, tmp_path) -> None:
    factors = dict.fromkeys(monitor.FACTORS)
    with monitor.start_run(tmp_path, "train", config={}, factors=factors, exploratory=True) as run:
        training, held, scores = fitted(version, run)
    metrics = {}
    for sample in monitor.read_run(run.directory).metrics:
        metrics.setdefault(sample["name"], {})[sample["step"]] = sample["value"]
    assert list(metrics["train/validation_policy_loss"]) == [0, 3, 6]
    assert list(metrics["train/policy_loss"]) == [2, 3, 5, 6]  # cut short by the scoring
    assert metrics["train/samples_seen"] == {0: 0, 3: 48, 6: 96}
    assert metrics["train/learning_rate"][2] == pytest.approx(training.config.rate(1))
    assert metrics["train/validation_policy_loss"][6] == pytest.approx(
        scores["validation"]["policy_loss"].mean()
    )
    # what is kept is the network that was scored last
    network = version.build(1)
    network.load_state_dict(torch.load(run.directory / "final.pt", weights_only=True))
    again = train.score(network, held["validation"], "cpu")
    assert again["policy_loss"] == pytest.approx(scores["validation"]["policy_loss"])
    saved = torch.load(run.directory / "checkpoint-000003.pt", weights_only=True)
    assert saved["step"] == 3 and saved["optimizer"]["state"]
    network.load_state_dict(saved["network"])
    halfway = train.score(network, held["validation"], "cpu")["policy_loss"].mean()
    assert halfway == pytest.approx(metrics["train/validation_policy_loss"][3])


def test_a_training_that_was_stopped_ends_as_if_it_had_not(version, tmp_path) -> None:
    config = replace(CONFIG, steps=9, warmup=2)
    start = {"config": {}, "factors": dict.fromkeys(monitor.FACTORS)}
    held = {"validation": [train.prepare(version, next(batches(8, seed=5)))]}

    def go(record, stop_at: int | None = None, save=None) -> dict[str, torch.Tensor]:
        def read():
            for number, batch in enumerate(batches(16)):
                if number == stop_at:
                    raise KeyboardInterrupt
                yield batch

        with record:
            training = train.Training(version, read(), config, train.Execution(), seed=0)
            if save:
                training.restore(save)
            train.fit(training, record, held, report_every=2, score_every=4, snapshots=[])
        return torch.load(record.directory / "final.pt", weights_only=True)

    whole = monitor.start_run(tmp_path / "a", "train", **start, exploratory=True)
    expected = go(whole)
    part = monitor.start_run(tmp_path / "b", "train", **start, exploratory=True)
    with pytest.raises(KeyboardInterrupt):
        go(part, stop_at=7)  # in step 8; the last save is of step 4
    assert not (part.directory / "final.pt").exists()
    found = go(monitor.resume_run(part.directory, **start, step=4), save=part.directory / "last.pt")

    assert all(torch.equal(found[name], expected[name]) for name in expected)
    timing = ("train/samples_per_second", "train/data_wait_share")
    histories = [
        {(m["name"], m["step"]): m["value"] for m in monitor.read_metrics(run.directory)}
        for run in (whole, part)
    ]
    one, two = ({k: v for k, v in h.items() if k[0] not in timing} for h in histories)
    assert one == two and ("train/policy_loss", 9) in one


def test_fit_stops_when_a_loss_is_not_a_number(version, tmp_path) -> None:
    factors = dict.fromkeys(monitor.FACTORS)
    with (
        pytest.raises(FloatingPointError, match="not finite"),
        monitor.start_run(tmp_path, "train", config={}, factors=factors, exploratory=True) as run,
    ):
        fitted(version, run, learning_rate=float("inf"))
    assert monitor.read_run(run.directory).run["status"] == "failed"
    assert not (run.directory / "final.pt").exists()


@pytest.mark.slow
@pytest.mark.parametrize("tiled", [False, True])
def test_the_control_can_fit_256_positions(version, tiled) -> None:
    # A-030, INV-9: policy loss under 0.05 nats on a fixed batch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if tiled and device == "cpu":
        pytest.skip("needs a Mac's GPU")
    config = train.Config(steps=600, batch_size=256, learning_rate=1e-3, warmup=20)
    execution = train.Execution(device=device, tiled_attention=tiled)
    training = train.Training(version, batches(256, repeat=True), config, execution, seed=0)
    for _ in range(config.steps):
        metrics = training.step()
    assert metrics["train/policy_loss"].item() < 0.05
