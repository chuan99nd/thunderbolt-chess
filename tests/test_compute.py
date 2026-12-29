"""The FLOP counter against sums done by hand (INV-5)."""

import pytest
import torch
import yaml

from thunderbolt import compute, model_store, models

CONTROL = "board-transformer/1.0.0"


def test_a_tiny_network_costs_what_a_hand_calculation_gives() -> None:
    # 1 layer, width 4, 2 heads, feed-forward 8, on 90 points; 2 FLOPs per multiply-add.
    card = compute.version_card(models.load(CONTROL), layers=1, width=4, heads=2, feed_forward=8)
    # four 4x4 layers on 90 tokens; then 90x90 scores of depth 2 for 2 heads, twice
    attention = 2 * 4 * 16 * 90 + 2 * (2 * 90 * 90 * 2) * 2
    blocks = {
        "embedding": (15 * 4 + 90 * 4, 0),
        "layers.attention_norm": (8, 0),
        "layers.attention": (4 * (16 + 4), attention),
        "layers.feed_forward_norm": (8, 0),
        "layers.feed_forward": (4 * 8 + 8 + 8 * 4 + 4, 2 * (32 + 32) * 90),
        "norm": (8, 0),
        "policy": (2 * (16 + 4), 2 * 2 * 16 * 90 + 2 * 90 * 90 * 4),
        "value": (4 * 3 + 3, 2 * 4 * 3),
    }
    assert {k: (v["parameters"], v["flops"]) for k, v in card["blocks"].items()} == blocks
    assert card["parameters"] == sum(p for p, _ in blocks.values())
    assert card["flops_per_evaluation"] == sum(f for _, f in blocks.values())


def test_work_outside_every_block_is_refused() -> None:
    class Leaky(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = torch.nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x) @ x.T

    with pytest.raises(ValueError, match="outside its blocks"):
        compute.card(Leaky(), torch.ones(2, 4))


def test_the_measured_budgets_in_the_metadata_are_what_the_code_costs() -> None:
    root = model_store.REPO / "models"
    for path in root.glob("*/*/metadata.yaml"):
        measured = yaml.safe_load(path.read_text())["budget"]["measured"]
        if measured is not None:
            ref = path.parent.relative_to(root).as_posix()
            assert measured == compute.version_card(models.load(ref)), ref
