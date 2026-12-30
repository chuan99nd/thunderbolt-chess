"""One training step, for every model version (docs/METHODOLOGY.md section 9).

What a training computes and how it is executed are kept apart.
:class:`Config` holds what decides the result: the samples, the loss, the
optimizer. :class:`Execution` holds what may only change speed and memory: a
setting belongs there when the weights after a step are the same up to
rounding, which ``tests/test_train.py`` checks for each (docs/OPTIMIZATION.md).

Not built yet: checkpoints, validation and the loss history.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from thunderbolt import models, rules

NO_MOVE = 65535


@dataclass(frozen=True)
class Config:
    """What is computed. Two trainings that differ here are different trainings."""

    steps: int
    batch_size: int
    learning_rate: float  # the peak, after the warmup
    warmup: int
    weight_decay: float = 0.01  # on the matrices of linear layers only
    betas: tuple[float, float] = (0.9, 0.999)
    clip: float = 1.0  # global gradient norm

    def rate(self, step: int) -> float:
        """The learning rate of step ``step``, from 0: a linear warmup, then a cosine to zero."""
        if step < self.warmup:
            return self.learning_rate * (step + 1) / self.warmup
        done = (step - self.warmup) / max(1, self.steps - self.warmup)
        return self.learning_rate * 0.5 * (1 + math.cos(math.pi * min(1.0, done)))


@dataclass(frozen=True)
class Execution:
    """How it is computed. The defaults are the plain reference."""

    device: str = "cpu"
    micro_batch: int | None = None  # samples per pass; their gradients add up to the batch's
    prefetch: int = 0  # batches prepared ahead by a second thread
    fused: bool = False  # the optimizer's update as one kernel


@dataclass(frozen=True)
class Batch:
    """A batch as the loss needs it, in the mover's view (D-030)."""

    tokens: torch.Tensor
    legal: torch.Tensor  # n by 128 indices into the 90 x 90 table; unused places are 0
    unused: torch.Tensor  # n by 128, true where ``legal`` holds no move
    played: torch.Tensor  # the place of the move played in its row of ``legal``
    result: torch.Tensor

    def part(self, start: int, stop: int, device: str) -> Batch:
        return Batch(*(value[start:stop].to(device) for value in vars(self).values()))


def prepare(version: models.Version, batch: Mapping[str, np.ndarray]) -> Batch:
    """What a recipe's reader yields, made ready for the loss; on the CPU."""
    turn = batch["turn"]
    legal = models.mover_moves(rules.legal_moves(batch["board"], turn), turn[:, None])
    played = legal == models.mover_moves(batch["move"], turn)[:, None]
    if not (played.sum(axis=1) == 1).all():
        raise ValueError("a move played is not legal in its position")
    unused = legal == NO_MOVE
    return Batch(
        tokens=version.encode(batch["board"], turn),
        legal=torch.from_numpy(np.where(unused, 0, legal).astype(np.int64)),
        unused=torch.from_numpy(unused),
        played=torch.from_numpy(played.argmax(axis=1)),
        result=torch.from_numpy(models.mover_result(batch["outcome"], turn).astype(np.int64)),
    )


def losses(network: torch.nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Policy and value cross-entropy summed over the batch (D-031, D-035, D-036).

    The policy's softmax runs over the legal moves only.
    """
    policy, value = network(batch.tokens)
    logits = policy.flatten(1).gather(1, batch.legal).masked_fill(batch.unused, -torch.inf)
    return (
        F.cross_entropy(logits, batch.played, reduction="sum"),
        F.cross_entropy(value, batch.result, reduction="sum"),
    )


class Training:
    """A network in training. ``batches`` yields what :meth:`Recipe.batches` does."""

    def __init__(
        self,
        version: models.Version,
        batches: Iterator[Mapping[str, np.ndarray]],
        config: Config,
        execution: Execution,
        seed: int,
    ) -> None:
        self.config, self.execution, self.step_count = config, execution, 0
        self.network = version.build(seed).to(execution.device).train()
        matrices = {
            id(module.weight)
            for module in self.network.modules()
            if isinstance(module, torch.nn.Linear)
        }
        decayed, rest = [], []
        for parameter in self.network.parameters():
            (decayed if id(parameter) in matrices else rest).append(parameter)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decayed, "weight_decay": config.weight_decay},
                {"params": rest, "weight_decay": 0.0},
            ],
            lr=config.learning_rate,
            betas=config.betas,
            fused=execution.fused or None,
        )
        self._batches = _prepared(version, batches, execution.prefetch)

    def step(self) -> dict[str, torch.Tensor]:
        """One update. The metrics stay on the device: reading one waits for it."""
        config, device = self.config, self.execution.device
        batch, size = next(self._batches), config.batch_size
        micro = self.execution.micro_batch or size
        policy_sum = value_sum = 0.0
        for start in range(0, size, micro):
            policy, value = losses(self.network, batch.part(start, start + micro, device))
            ((policy + value) / size).backward()
            policy_sum, value_sum = policy_sum + policy.detach(), value_sum + value.detach()
        norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), config.clip)
        for group in self.optimizer.param_groups:
            group["lr"] = config.rate(self.step_count)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.step_count += 1
        return {
            "train/policy_loss": policy_sum / size,
            "train/value_loss": value_sum / size,
            "train/gradient_norm": norm,
        }


def _prepared(
    version: models.Version, batches: Iterator[Mapping[str, Any]], ahead: int
) -> Iterator[Batch]:
    """The batches in their order, prepared here or, ``ahead`` of need, by one other thread."""
    if not ahead:
        for batch in batches:
            yield prepare(version, batch)
        return
    batches = iter(batches)
    with ThreadPoolExecutor(1) as worker:

        def one() -> Batch | None:
            batch = next(batches, None)
            return None if batch is None else prepare(version, batch)

        waiting = [worker.submit(one) for _ in range(ahead)]
        while (batch := waiting.pop(0).result()) is not None:
            waiting.append(worker.submit(one))
            yield batch
