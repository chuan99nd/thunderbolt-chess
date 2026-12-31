"""The training step against its definition, and every execution setting against the plain one."""

import hashlib
import importlib.util
import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml
from torch.nn import functional as F

from thunderbolt import models, monitor, rules, train
from thunderbolt.rules import Outcome, Position

CONTROL = "board-transformer/1.0.0"
REPLY = "board-transformer/1.3.0"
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


# The loss on the opponent's reply (EXP-002, H-016)


@pytest.fixture(scope="module")
def reply_version() -> models.Version:
    return models.load(REPLY)


def with_replies(source, seed: int = 0):
    """The batches of ``source``, each move answered by a random legal one where there is one."""
    rng = np.random.default_rng(seed)
    for batch in source:
        rows, boards = np.arange(len(batch["move"])), batch["board"].copy()
        origin, target = np.divmod(batch["move"].astype(int), 90)
        boards[rows, target] = boards[rows, origin]
        boards[rows, origin] = 0
        legal = rules.legal_moves(boards, batch["turn"] ^ 1)
        replies = [rng.choice(row[row != 65535]) if row[0] != 65535 else 65535 for row in legal]
        yield batch | {"reply_move": np.array(replies, np.uint16)}


def replies_with_one_missing(size: int) -> dict[str, np.ndarray]:
    raw = next(with_replies(batches(size)))
    raw["reply_move"][1] = 65535
    assert set(raw["turn"]) == {0, 1} and (raw["reply_move"] != 65535).sum() == size - 1
    return raw


def test_the_reply_loss_is_the_softmax_over_the_whole_table_written_out(reply_version) -> None:
    raw = replies_with_one_missing(6)
    network, batch = reply_version.build(0).double(), train.prepare(reply_version, raw)
    policy, value, reply = train.losses(network, batch, reply=True)
    table = network(batch.tokens, auxiliary=True)[2]
    by_hand = 0.0
    for i, (move, turn) in enumerate(zip(raw["reply_move"], raw["turn"], strict=True)):
        if move == 65535:
            continue
        origin, target = divmod(int(move), 90)
        if turn:  # the view of the player to move now, not of the one who replies
            origin, target = 89 - origin, 89 - target
        total = math.log(sum(math.exp(score) for score in table[i].flatten().tolist()))
        by_hand += total - table[i][origin][target].item()
    assert reply.item() == pytest.approx(by_hand, rel=1e-9)
    assert [policy.item(), value.item()] == [x.item() for x in train.losses(network, batch)]

    # the step's loss: the reply counts 0.15, and the divisor is the batch, not the replies
    ((policy + value + 0.15 * reply) / 6).backward()
    expected = [p.grad.clone() for p in network.parameters()]
    network.zero_grad()
    means = train.accumulate(network, batch, train.Execution(micro_batch=4), reply_weight=0.15)
    assert means[2].item() == pytest.approx(by_hand / 6, rel=1e-9)
    for parameter, gradient in zip(network.parameters(), expected, strict=True):
        assert torch.allclose(parameter.grad, gradient, rtol=1e-9, atol=1e-12)


def test_reply_scores_leave_out_positions_without_a_reply(reply_version) -> None:
    raw = replies_with_one_missing(6)
    network, batch = reply_version.build(0).double(), train.prepare(reply_version, raw)
    scores = train.score(network, [batch], "cpu", reply=True)
    total = train.losses(network, batch, reply=True)[2].item()
    assert scores["reply_loss"].mean() == pytest.approx(total / 5)  # five replies, not six
    best = network(batch.tokens, auxiliary=True)[2].flatten(1).argmax(1)
    kept = [i for i in range(6) if i != 1]
    hits = [float(best[i] == batch.reply[i]) for i in kept]
    assert scores["reply_top1"].compressed().tolist() == hits
    games, mean, *_ = train.mean_by_game(scores["reply_loss"], np.array([0, 9, 0, 1, 1, 2]))
    assert games == 3 and mean == pytest.approx(total / 5)
    # the other measures are those of a scoring that does not ask for the reply
    plain = train.score(network, [batch], "cpu")
    assert set(scores) - set(plain) == {"reply_loss", "reply_top1"}
    assert all((scores[name] == plain[name]).all() for name in plain)


def test_a_training_on_replies_logs_and_lowers_their_loss(reply_version, tmp_path) -> None:
    config = replace(CONFIG, steps=12, warmup=2, reply_weight=0.15)
    source = with_replies(batches(16, repeat=True))
    training = train.Training(reply_version, source, config, train.Execution(), seed=0)
    raw = next(with_replies(batches(8, seed=5)))
    held = {"validation": [train.prepare(reply_version, raw)]}
    factors = dict.fromkeys(monitor.FACTORS)
    with monitor.start_run(tmp_path, "train", config={}, factors=factors, exploratory=True) as run:
        train.fit(training, run, held, report_every=1, score_every=6, snapshots=[])
    logged = {}
    for sample in monitor.read_run(run.directory).metrics:
        logged.setdefault(sample["name"], []).append(sample["value"])
    assert len(logged["train/reply_loss"]) == 12
    assert logged["train/reply_loss"][-1] < logged["train/reply_loss"][0] - 1
    assert len(logged["train/validation_reply_loss"]) == 3
    assert len(logged["train/validation_reply_top1"]) == 3


def test_a_training_on_replies_is_saved_and_restored(reply_version, tmp_path) -> None:
    config = replace(CONFIG, reply_weight=0.15)

    def start(config: train.Config) -> train.Training:
        source = with_replies(batches(16))
        return train.Training(reply_version, source, config, train.Execution(), seed=0)

    whole = start(config)
    for number in range(4):
        if number == 2:
            whole.save(tmp_path / "last.pt")
        whole.step()
    again = start(config)
    again.restore(tmp_path / "last.pt")
    for _ in range(2):
        again.step()
    expected = whole.network.state_dict()
    assert all(torch.equal(v, expected[n]) for n, v in again.network.state_dict().items())
    with pytest.raises(ValueError, match="not of this training"):
        start(CONFIG).restore(tmp_path / "last.pt")


def test_a_reply_loss_without_a_head_or_without_replies_is_refused(version, reply_version) -> None:
    config = replace(CONFIG, reply_weight=0.15)
    with pytest.raises(ValueError, match="1.0.0 has no reply head"):
        train.Training(version, with_replies(batches(4)), config, train.Execution(), seed=0)
    training = train.Training(reply_version, batches(4), config, train.Execution(), seed=0)
    with pytest.raises(ValueError, match="no reply_move"):
        training.step()


def test_replies_in_the_batch_change_nothing_when_they_have_no_weight(version) -> None:
    def weights(source) -> dict[str, torch.Tensor]:
        training = train.Training(version, source, CONFIG, train.Execution(), seed=0)
        for _ in range(3):
            metrics = training.step()
        assert list(metrics) == ["train/policy_loss", "train/value_loss", "train/gradient_norm"]
        return training.network.state_dict()

    plain, given = weights(batches(16)), weights(with_replies(batches(16)))
    assert all(torch.equal(plain[name], given[name]) for name in plain)


# scripts/train.py


@pytest.fixture(scope="module")
def script():
    path = monitor.REPO / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def experiment(name: str) -> dict:
    return yaml.safe_load((monitor.REPO / "experiments" / name / "config.yaml").read_text())


def test_the_record_of_a_training_without_replies_is_what_it_was(script) -> None:
    # written out from the run of EXP-001 that commit 8356aad started, seed 1 of `plain`
    recorded = {
        "steps": 24000, "batch_size": 1024, "learning_rate": 0.003, "warmup": 1000,
        "weight_decay": 0.01, "betas": [0.9, 0.999], "clip": 1.0,
    }  # fmt: skip
    for arm in ("plain", "mirror"):
        model, config, execution = script.resolve(experiment("EXP-001-baseline-pair"), arm)
        assert model == CONTROL
        assert json.dumps(config.record()) == json.dumps(recorded)
        settings = json.dumps(config.record(), sort_keys=True).encode()
        assert hashlib.sha256(settings).hexdigest()[:12] == "ef57ba1e1eae"
        assert vars(execution) == {"device": "mps", "micro_batch": 256, "tiled_attention": True}
    assert replace(config, reply_weight=0.15).record() == recorded | {"reply_weight": 0.15}


def test_an_arm_overrides_the_experiment_it_belongs_to(script) -> None:
    spec = experiment("EXP-002-input-and-attention-arms")
    expected = {  # plan.md section 3: version, steps, reply weight, our kernels
        "planes": ("board-transformer/2.0.0", 24000, 0.0, True),
        "bias-table": ("board-transformer/1.1.0", 24000, 0.0, False),
        "bias-generated": ("board-transformer/1.2.0", 24000, 0.0, False),
        "reply": ("board-transformer/1.3.0", 23729, 0.15, True),
    }
    assert set(spec["arms"]) == set(expected)
    before = json.dumps(spec)
    for arm, (version, steps, weight, tiled) in expected.items():
        model, config, execution = script.resolve(spec, arm, rate=0.003)
        assert model == version
        assert config == train.Config(
            steps=steps, batch_size=1024, learning_rate=0.003, warmup=1000,
            betas=[0.9, 0.999], reply_weight=weight,
        )  # fmt: skip
        assert execution == train.Execution("mps", micro_batch=256, tiled_attention=tiled)
    assert json.dumps(spec) == before  # an arm's settings do not leak into the next
    _, tuning, _ = script.resolve(spec, "reply", rate=0.01, steps=3000)
    assert (tuning.steps, tuning.warmup, tuning.reply_weight) == (3000, 126, 0.15)
    spec["arms"]["reply"]["learning_rate"] = None
    with pytest.raises(SystemExit, match="no learning rate"):
        script.resolve(spec, "reply")


@pytest.mark.parametrize("arm", ["plain", "reply"])
def test_the_script_trains_an_arm_and_counts_what_it_cost(
    script, arm, tmp_path, monkeypatch
) -> None:
    spec = {
        "experiment": "EXP-000",
        "model": CONTROL,
        "arms": {
            "plain": {"recipe": "REC-001@764ebd6b8e5a", "learning_rate": 0.001},
            "reply": {
                "model": REPLY,
                "recipe": "REC-001@764ebd6b8e5a",
                "learning_rate": 0.001,
                "training": {"steps": 3, "reply_weight": 0.15},
            },
        },
        "training": {"steps": 4, "batch_size": 16, "warmup": 2},
        "execution": {"device": "cpu", "micro_batch": 8},
        "scoring": {"positions": 20, "seed": 9, "every": 2, "report_every": 1, "snapshots": [1]},
        "seeds": [1],
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(spec))
    command = f"train.py {tmp_path}/config.yaml {arm} --seed 1 --exploratory --runs {tmp_path}/runs"
    monkeypatch.setattr("sys.argv", command.split())
    script.main()
    (directory,) = (tmp_path / "runs").glob("*-train-*")
    run = monitor.read_run(directory)
    names = {sample["name"] for sample in run.metrics} | set(run.summary)
    replies = {name for name in names if "reply" in name}
    flops = run.summary["budget/training_flops"]["value"]
    if arm == "plain":
        assert not replies and "reply_weight" not in run.run["config"]["training"]
        assert flops == 3 * 174_413_568 * 4 * 16
    else:
        measures = ("subset_reply_loss", "subset_reply_top1")
        measures += ("validation_reply_loss", "validation_reply_top1", "reply_loss")
        assert replies == {f"train/{name}" for name in measures}
        assert run.run["config"]["training"]["reply_weight"] == 0.15
        assert run.run["factors"]["model_config"].startswith(REPLY)
        assert flops == 3 * 176_406_528 * 3 * 16
