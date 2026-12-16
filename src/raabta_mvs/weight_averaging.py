"""Exponential moving average of the model weights, used for validation, test and the saved best checkpoint.

Pipeline position: training.run_training builds it when training.weight_averaging is exponential_moving_average.
train_one_epoch updates it after every optimizer step. Validation, the sealed test and best.pt / periodic
checkpoints use the averaged weights (`averaged_weights` swaps them in and back); last.pt keeps the raw weights so a
resume continues training exactly, and the average itself is saved next to it (last_weight_average.pt).
Evaluation and inference need no change: best.pt simply holds the averaged weights.

decay: the weight of the old average per step. With about 320 steps per epoch, 0.999 averages roughly the last
3 epochs. Early steps use min(decay, (1 + steps) / (10 + steps)) so the average does not hold on to the random start.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import torch


class ExponentialMovingAverage:
    def __init__(self, model: torch.nn.Module, decay: float):
        if not 0 < decay < 1:
            raise ValueError("training.weight_averaging_decay must be in (0, 1)")
        self.decay, self.updates = float(decay), 0
        self.shadow = {name: value.detach().clone() for name, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for name, value in model.state_dict().items():
            shadow = self.shadow[name]
            if shadow.is_floating_point():
                shadow.lerp_(value.detach().to(shadow.dtype), 1.0 - decay)
            else:
                shadow.copy_(value)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "updates": self.updates, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        self.decay, self.updates = float(state["decay"]), int(state["updates"])
        for name, value in state["shadow"].items():
            self.shadow[name].copy_(value)

    def save(self, path: Path) -> None:
        temporary = Path(path).with_name(f".{Path(path).name}.writing")
        torch.save(self.state_dict(), temporary)
        temporary.replace(path)


def build_weight_average(model: torch.nn.Module, training: dict) -> ExponentialMovingAverage | None:
    mode = training.get("weight_averaging", "none")
    if mode == "none":
        return None
    if mode != "exponential_moving_average":
        raise ValueError(f"training.weight_averaging must be none or exponential_moving_average, not {mode!r}")
    return ExponentialMovingAverage(model, training["weight_averaging_decay"])


@contextlib.contextmanager
def averaged_weights(model: torch.nn.Module, average: ExponentialMovingAverage | None):
    """Inside the block the model holds the averaged weights; the raw weights come back afterwards (no-op for None)."""
    if average is None:
        yield model
        return
    raw = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(average.shadow)
    try:
        yield model
    finally:
        model.load_state_dict(raw)
