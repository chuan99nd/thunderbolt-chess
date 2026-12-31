"""Counting what a network costs: parameters and FLOPs, per block (docs/COMPUTE.md).

One multiply-add is 2 FLOPs. Matrix products are counted, attention's
included; additions, norms, activations, softmax and table lookups are not,
as in the estimates of docs/COMPUTE.md section 7.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode

from thunderbolt import models
from thunderbolt.rules import Position


def _block(path: str) -> str | None:
    """The block a dotted path inside a network belongs to; None above the blocks.

    A block is a child of the network. The members of a numbered list of
    layers are opened up and added together: ``layers.0.attention.query``
    and ``layers.5.attention`` are both ``layers.attention``.
    """
    parts = path.split(".")
    if len(parts) > 1 and parts[1].isdigit():
        return f"{parts[0]}.{parts[2]}" if len(parts) > 2 else None
    return parts[0]


def card(network: torch.nn.Module, example: torch.Tensor, **options: Any) -> dict[str, Any]:
    """Parameters and FLOPs of one forward pass on ``example``, in all and per block.

    With an example of one position this is the cost of one evaluation.
    ``options`` go to the network's ``forward``.
    Raises if a counted operation happens outside every block.
    """
    blocks: dict[str, dict[str, int]] = {}
    for name, parameter in network.named_parameters():
        entry = blocks.setdefault(_block(name), {"parameters": 0, "flops": 0})
        entry["parameters"] += parameter.numel()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        network(example, **options)
    root = type(network).__name__
    for name, counts in counter.get_flop_counts().items():
        path = name.removeprefix(f"{root}.")
        block = _block(path)
        # a block's own row holds everything beneath it
        if name in ("Global", root) or block is None or path.count(".") != 2 * block.count("."):
            continue
        entry = blocks.setdefault(block, {"parameters": 0, "flops": 0})
        entry["flops"] += sum(counts.values())
    total = counter.get_total_flops()
    if sum(entry["flops"] for entry in blocks.values()) != total:
        raise ValueError(f"{root} multiplies matrices outside its blocks")
    parameters = sum(entry["parameters"] for entry in blocks.values())
    return {
        "parameters": parameters,
        "bytes_float32": 4 * parameters,
        "flops_per_evaluation": total,
        "blocks": blocks,
    }


def version_card(
    version: models.Version, *, auxiliary: bool = False, **changes: Any
) -> dict[str, Any]:
    """The :func:`card` of a model version, or of one with other hyperparameters.

    Built without memory for its weights, so any size can be asked for. With
    ``auxiliary`` the outputs that only training computes are counted too.
    """
    with torch.device("meta"):
        network = version.build(0, **changes)
    example = version.encode(*models.arrays(Position())).to("meta")
    return card(network, example, **({"auxiliary": True} if auxiliary else {}))
