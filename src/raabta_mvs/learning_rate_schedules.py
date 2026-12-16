"""Learning-rate schedules beside ReduceLROnPlateau (training.scheduler).

Pipeline position: training.build_scheduler builds the scheduler; training.run_training calls `step_scheduler` once
per epoch. ReduceLROnPlateau steps only on validated epochs (it needs the validation WER); the others step every epoch.

cosine_with_warmup: linear warm-up from learning_rate / warmup_epochs to learning_rate over training.warmup_epochs
epochs (the last warm-up epoch runs at the full rate), then a cosine decay that runs the LAST epoch of the phase at
training.minimum_learning_rate. Example, 30 epochs and 5 warm-up epochs: epochs 1-5 use 1/5..5/5 of the rate, epoch 30
uses the minimum. With early stopping the
run can end before the decay finishes; patience should then be long (the v3 configs use 30 of 150 epochs).
"""

from __future__ import annotations

import math

import torch


def compute_cosine_with_warmup_factor(epoch: int, total_epochs: int, warmup_epochs: int, minimum_factor: float) -> float:
    """Multiplier of the base learning rate for the epoch about to run (epoch counts from 0)."""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    peak = max(warmup_epochs - 1, 0)                 # the epoch that runs at the full rate
    progress = min(1.0, (epoch - peak) / max(1, total_epochs - 1 - peak))
    return minimum_factor + (1.0 - minimum_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_cosine_with_warmup_scheduler(optimizer, total_epochs: int, warmup_epochs: int, minimum_learning_rate: float):
    factors = []
    for group in optimizer.param_groups:
        minimum_factor = min(1.0, minimum_learning_rate / group["lr"]) if group["lr"] > 0 else 0.0
        factors.append(lambda epoch, floor=minimum_factor: compute_cosine_with_warmup_factor(epoch, total_epochs, warmup_epochs, floor))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factors)


def step_scheduler(scheduler, validation_word_error_rate: float | None) -> None:
    """Plateau schedulers step on validated epochs with the WER; epoch schedulers step every epoch."""
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        if validation_word_error_rate is not None:
            scheduler.step(validation_word_error_rate)
    else:
        scheduler.step()
