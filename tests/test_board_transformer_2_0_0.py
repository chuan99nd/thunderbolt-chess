"""board-transformer 2.0.0, the control with planes from the rules, against its specification.

The expected values are written out here from the plan of EXP-002, section 3,
not read from the version's metadata or its code.
"""

import random

import numpy as np
import pytest
import torch

from conftest import after
from thunderbolt import compute, models
from thunderbolt.data import augment
from thunderbolt.rules import Position

CONTROL = "board-transformer/1.0.0"
PLANES = "board-transformer/2.0.0"
KING, ADVISOR, ELEPHANT, HORSE, ROOK, CANNON, PAWN = range(1, 8)
OPPONENT = 7  # added to a piece type: the opponent's plane of that type


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load(PLANES)


@pytest.fixture(scope="module")
def control() -> models.Version:
    return models.load(CONTROL)


def batch_of(*positions: Position) -> tuple[np.ndarray, np.ndarray]:
    pairs = [models.arrays(position) for position in positions]
    boards, turns = (np.concatenate(part) for part in zip(*pairs, strict=True))
    return boards, turns


def some_positions() -> list[Position]:
    checked = Position("3k5/9/9/9/9/9/9/9/5K2r/9 w - - 0 1")
    return [Position(), after("h2e2"), after("b2e2", "b9c7"), checked]


def points(plane: torch.Tensor) -> str:
    """The points a plane marks, as text in the order of the squares: 'd0 d1'."""
    return " ".join(f"{'abcdefghi'[int(s) % 9]}{int(s) // 9}" for s in plane.nonzero()[:, 0])


def test_every_weight_has_the_specified_shape(version) -> None:
    def linear(name: str, out: int, into: int) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (out, into), f"{name}.bias": (out,)}

    def norm(name: str) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (128,), f"{name}.bias": (128,)}

    expected = {"embedding.piece.weight": (15, 128), "embedding.point.weight": (90, 128)}
    expected |= {"embedding.planes.weight": (128, 14)}  # the one new weight; no bias
    for i in range(6):
        expected |= norm(f"layers.{i}.attention_norm") | norm(f"layers.{i}.feed_forward_norm")
        for name in ("query", "key", "value", "out"):
            expected |= linear(f"layers.{i}.attention.{name}", 128, 128)
        expected |= linear(f"layers.{i}.feed_forward.0", 256, 128)
        expected |= linear(f"layers.{i}.feed_forward.2", 128, 256)
    expected |= norm("norm") | linear("policy.origin", 128, 128) | linear("policy.target", 128, 128)
    expected |= linear("value.out", 3, 128)
    network = version.build(seed=0)
    assert {name: tuple(p.shape) for name, p in network.named_parameters()} == expected
    assert not list(network.buffers())


def test_it_costs_what_the_plan_worked_out_by_hand(version) -> None:
    card = compute.version_card(version)
    assert card["parameters"] == 843_779
    assert card["flops_per_evaluation"] == 174_736_128
    assert card["blocks"]["embedding"] == {"parameters": 15_232, "flops": 322_560}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_at_step_0_it_is_the_control_with_the_same_seed(version, control, seed) -> None:
    network, base = version.build(seed), control.build(seed)
    weights, shared = network.state_dict(), base.state_dict()
    assert set(weights) - set(shared) == {"embedding.planes.weight"}
    assert not weights["embedding.planes.weight"].any()
    assert all(torch.equal(weights[name], shared[name]) for name in shared)
    position = batch_of(*some_positions())
    with torch.no_grad():
        found, expected = network(version.encode(*position)), base(control.encode(*position))
    assert torch.equal(found[0], expected[0]) and torch.equal(found[1], expected[1])


def test_the_input_is_the_controls_piece_codes_and_14_planes(version, control) -> None:
    position = batch_of(*some_positions())
    tokens = version.encode(*position)
    assert tokens.shape == (4, 90, 15) and tokens.dtype == torch.uint8
    assert torch.equal(tokens[..., 0].long(), control.encode(*position))
    assert tokens[..., 1:].max() == 1


# Red to move, so that the view is the board. Worked out by hand on the board, for the
# planes named; "" says that no piece of that type can move.
BY_HAND = {
    "start": (
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        {
            KING: "e1",
            ADVISOR: "e1",
            ELEPHANT: "a2 e2 i2",
            HORSE: "a2 c2 g2 i2",
            ROOK: "a1 i1 a2 i2",
            PAWN: "a4 c4 e4 g4 i4",
            OPPONENT + PAWN: "a5 c5 e5 g5 i5",
            OPPONENT + HORSE: "a7 c7 g7 i7",
        },
    ),
    "horse with a piece on its upper leg": (  # d6 and f6 are missing
        "3k5/9/9/9/4p4/4N4/9/9/9/5K3 w - - 0 1",
        {HORSE: "d2 f2 c3 g3 c5 g5", OPPONENT + PAWN: "e4"},
    ),
    "cannon with a screen": (  # over the soldier on c4 to the rook on c6; not c4, not c5
        "3k5/9/9/2r6/9/2P6/9/2C6/9/5K3 w - - 0 1",
        {CANNON: "c0 c1 a2 b2 d2 e2 f2 g2 h2 i2 c3 c6", PAWN: "c5"},
    ),
    "mover in check from a rook": (  # the general's point f1 is among the rook's
        "3k5/9/9/9/9/9/9/9/5K2r/9 w - - 0 1",
        {
            KING: "f0 f2",
            OPPONENT + ROOK: "i0 f1 g1 h1 i2 i3 i4 i5 i6 i7 i8 i9",
            OPPONENT + KING: "d8 e9",
        },
    ),
    # Intended (EXP-002 plan, section 3, "Corrected the same day"): the rook on d2 checks f2
    # but is pinned to its own general on d9, so taking f2 is not legal and f2 stays 0.
    "mover in check from a pinned rook": (
        "3k5/9/9/9/9/9/9/3r1K3/9/3R5 w - - 0 1",
        {OPPONENT + ROOK: "d0 d1 d3 d4 d5 d6 d7 d8", OPPONENT + KING: "d8 e9"},
    ),
}


@pytest.mark.parametrize("name", BY_HAND)
def test_the_planes_are_those_worked_out_by_hand(version, name) -> None:
    fen, planes = BY_HAND[name]
    board, turn = models.arrays(Position(fen))
    image = augment.boards(augment.COLOR_SWAP, board, turn)
    for tokens in (version.encode(board, turn)[0], version.encode(*image)[0]):
        for channel, expected in planes.items():
            assert points(tokens[:, channel]) == expected, channel


def changed_turn(position: Position) -> Position:
    placement, side, *rest = position.fen().split()
    return Position(" ".join([placement, "b" if side == "w" else "w", *rest]))


def planes_of(mover: Position, turned: bool) -> torch.Tensor:
    """90 by 7: where each piece type of the side to move can go, ``turned`` to the other side."""
    planes = torch.zeros(90, 7, dtype=torch.uint8)
    for origin, target in (divmod(move, 90) for move in mover.legal_moves()):
        planes[89 - target if turned else target, (mover.piece_at(origin) & 7) - 1] = 1
    return planes


def test_the_planes_are_the_moves_of_each_side_played_one_at_a_time(version) -> None:
    # Position.legal_moves is checked against the reference engine in test_rules.py
    rng, positions, checks = random.Random(5), [Position(fen) for fen, _ in BY_HAND.values()], 0
    for _ in range(10):
        position = Position()
        for _ in range(80):
            moves = position.legal_moves()
            if not moves:
                break
            position.push(rng.choice(moves))
            positions.append(position.copy())
    tokens = version.encode(*batch_of(*positions))
    for position, found in zip(positions, tokens, strict=True):
        turned = position.turn == 1  # the view is the board turned half a circle
        assert torch.equal(found[:, 1:8], planes_of(position, turned))
        if position.in_check():  # Position refuses the changed turn; see BY_HAND
            checks += 1
        else:
            assert torch.equal(found[:, 8:], planes_of(changed_turn(position), turned))
    assert checks > 10


def test_the_opponents_planes_are_the_movers_seen_from_the_other_side(version) -> None:
    positions = [Position(), after("h2e2"), after("h2e2", "h9g7", "h0g2")]
    here = version.encode(*batch_of(*positions))
    there = version.encode(*batch_of(*(changed_turn(p) for p in positions))).flip(1)
    assert torch.equal(here[..., 8:], there[..., 1:8])
    assert torch.equal(here[..., 1:8], there[..., 8:])


def test_a_position_and_its_colour_swapped_image_are_the_same_input(version) -> None:
    # D-030, the planes included
    boards, turn = batch_of(*some_positions(), *(Position(fen) for fen, _ in BY_HAND.values()))
    image, other = augment.boards(augment.COLOR_SWAP, boards, turn)
    assert (other != turn).all()
    assert torch.equal(version.encode(boards, turn), version.encode(image, other))


def test_the_planes_add_one_linear_term_to_the_embedding(version, control) -> None:
    network, base = version.build(seed=1).double(), control.build(seed=1).double()
    position = batch_of(*some_positions())
    tokens = version.encode(*position)
    before = network(tokens)
    weight = network.embedding.planes.weight
    with torch.no_grad():
        weight.normal_(generator=torch.Generator().manual_seed(0))
        term = tokens[..., 1:].double() @ weight.T
        expected = base.embedding(control.encode(*position)) + term
        assert torch.allclose(network.embedding(tokens), expected)
        policy, value = network(tokens)
    assert not torch.allclose(policy, before[0]) and not torch.allclose(value, before[1])


def test_outputs_have_the_agreed_shapes_and_every_weight_learns(version) -> None:
    network = version.build(seed=1)  # the new weight still at zero: it must be able to leave it
    policy, value = network(version.encode(*batch_of(Position(), after("h2e2"))))
    assert policy.shape == (2, 90, 90) and value.shape == (2, 3)
    (policy.logsumexp((1, 2)).sum() + value.logsumexp(1).sum() + value[:, 0].sum()).backward()
    assert not [n for n, p in network.named_parameters() if p.grad is None or not p.grad.any()]


def test_a_position_is_answered_alike_alone_and_in_a_batch(version) -> None:
    network = version.build(seed=1).double().train()
    with torch.no_grad():
        network.embedding.planes.weight.normal_(generator=torch.Generator().manual_seed(0))
        boards, turn = batch_of(*some_positions())
        tokens = version.encode(boards, turn)
        policy, value = network(tokens)
        for i in range(len(turn)):
            alone = version.encode(boards[i : i + 1], turn[i : i + 1])
            assert torch.equal(alone[0], tokens[i])
            one_policy, one_value = network(alone)
            assert torch.allclose(policy[i], one_policy[0])
            assert torch.allclose(value[i], one_value[0])
