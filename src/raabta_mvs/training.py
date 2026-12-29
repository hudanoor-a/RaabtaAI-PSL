"""Plain-PyTorch training loop for RaabtaMVS (one or more phases), with CTC, AMP, accumulation and checkpoints.

Pipeline position: experiment_pipeline.py builds the data, model and phases and calls `run_training`.

Per optimizer update: forward -> CTC loss in float32 (the model returns float32 log-probabilities even under
autocast) -> backward with the loss divided by the size of ITS accumulation group (the last, incomplete group of an
epoch is divided by its real size) -> unscale (FP16) -> clip gradients -> skip the step if the gradient norm is not
finite -> optimizer step. Samples whose output length is too short for their target (output_length < target_length
+ adjacent repeats) are counted as invalid alignments and EXCLUDED from the loss; zero_infinity=True is only a
safety net, never the way invalid samples are hidden. A batch with a non-finite loss is skipped and counted.

Validation every epoch: CTC loss, greedy-decoded corpus WER, closed-set sentence accuracy (argmax of CTC sentence
likelihood over the sentence bank, when a bank is given) and exact gloss-sequence accuracy. Training WER is measured
on a deterministic subset. The scheduler (ReduceLROnPlateau) and early stopping follow validation WER; the best
checkpoint is chosen by validation WER, ties (within early_stopping_minimum_delta) broken by validation CTC loss —
never by training loss. Logs: logs/training_history.csv and .jsonl; plots in plots/.

Phases: `scratch` (one phase), or transfer `head_warmup` (encoder frozen, only the new head trained) followed by
`full_finetuning` (encoder and head with separate learning rates). Each phase gets a NEW optimizer and scheduler.

Kaggle sessions: when the next epoch would not finish before the session deadline, last.pt is written and the run
stops with status `stopped_for_session_deadline`; `--resume-checkpoint last.pt` continues exactly (optimizer,
scheduler, scaler, RNG states, early-stopping state, phase and epoch).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as functional

from raabta_mvs.checkpointing import restore_random_states, save_checkpoint
from raabta_mvs.ctc_decoding import compute_ctc_log_likelihoods, count_required_ctc_frames, greedy_decode
from raabta_mvs.hyper_gcn_mti import HYPER_GCN_MTI
from raabta_mvs.metrics import compute_corpus_word_error_rate
from raabta_mvs.vocabulary import BLANK_INDEX

LOGGER = logging.getLogger("raabta_mvs")
OUT_OF_MEMORY_ADVICE = ("CUDA ran out of memory. Resume explicitly with a revised configuration, e.g. "
                        "--resume-checkpoint <experiment>/checkpoints/last.pt data.batch_size=8 training.gradient_accumulation_steps=2 "
                        "(same effective batch of 16), or lower preprocessing.sequence_length.maximum_sequence_frames.")


@dataclass
class TrainingPhase:
    name: str
    maximum_epochs: int
    encoder_learning_rate: float | None      # None = encoder frozen
    classifier_learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    scheduler_patience: int
    early_stopping_patience: int | None       # None = no early stopping in this phase


@dataclass
class EarlyStoppingState:
    best_validation_wer: float = math.inf
    best_validation_loss: float = math.inf
    best_epoch: int | None = None
    epochs_without_improvement: int = 0


@dataclass
class TrainingContext:
    model: torch.nn.Module
    train_loader: object
    train_dataset: object
    train_sampler: object
    validation_loader: object
    training_wer_loader: object | None
    vocabulary: object
    sentence_bank: object | None
    configuration: dict
    output_folder: Path
    device: torch.device
    metadata: dict
    session_deadline_at: float | None = None
    history: list = field(default_factory=list)
    failed_validation_references: list = field(default_factory=list)


def select_device(setting: str) -> torch.device:
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(setting)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device is cuda but no GPU is available (enable a GPU accelerator, or use device: cpu for a smoke test).")
    return device


def native_bf16_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        try:
            return torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # PyTorch versions that predate the including_emulation argument.
            return bool(torch.version.hip) or torch.cuda.get_device_capability()[0] >= 8


def select_mixed_precision(setting: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """(autocast dtype or None, use a gradient scaler)."""
    if device.type != "cuda" or setting == "none":
        return None, False
    if setting == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("mixed_precision bf16 requested but this GPU does not support bfloat16.")
        return torch.bfloat16, False
    if setting == "auto" and native_bf16_supported(device):
        return torch.bfloat16, False
    return torch.float16, True


def create_gradient_scaler(enabled: bool, saved_state: dict | None = None):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=enabled)
    if enabled and saved_state:
        scaler.load_state_dict(saved_state)
    return scaler


def build_optimizer(model: torch.nn.Module, phase: TrainingPhase, training: dict) -> torch.optim.Optimizer:
    groups = []
    if phase.name in ("hand_warmup", "hand_finetune"):
        warmup = phase.name == "hand_warmup"
        hand = model.encoder.hand_branch
        model.requires_grad_(not warmup)
        hand.requires_grad_(True)
        old = [p for name, p in model.named_parameters() if not name.startswith("encoder.hand_branch.")]
        groups.append({"params": list(hand.parameters()), "lr": 3e-4 if warmup else 1e-4, "name": "hands"})
        if not warmup:
            groups.append({"params": old, "lr": phase.encoder_learning_rate, "name": "pretrained"})
        return torch.optim.AdamW(groups, betas=tuple(training["adam_betas"]), eps=training["adam_epsilon"],
                                 weight_decay=phase.weight_decay)
    encoder_parameters = list(model.encoder.parameters())
    for parameter in encoder_parameters:
        parameter.requires_grad = phase.encoder_learning_rate is not None
    if phase.encoder_learning_rate is not None:
        groups.append({"params": encoder_parameters, "lr": phase.encoder_learning_rate, "name": "encoder"})
    groups.append({"params": list(model.classifier.parameters()), "lr": phase.classifier_learning_rate, "name": "classifier"})
    return torch.optim.AdamW(groups, betas=tuple(training["adam_betas"]), eps=training["adam_epsilon"], weight_decay=phase.weight_decay)


def build_scheduler(optimizer, phase: TrainingPhase, training: dict):
    if training["scheduler"] == "none":
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=training["scheduler_factor"],
                                                      patience=phase.scheduler_patience, min_lr=training["minimum_learning_rate"])


def compute_ctc_loss(log_probabilities: torch.Tensor, output_lengths: torch.Tensor, batch: dict) -> tuple[torch.Tensor | None, int, int]:
    """(mean loss over VALID samples or None, valid count, invalid-alignment count). PyTorch 'mean' semantics:
    each sample's loss divided by its target length, then averaged."""
    feasible = [length >= count_required_ctc_frames(target) and len(target) > 0
                for length, target in zip(output_lengths.tolist(), batch["target_sequences"])]
    valid = sum(feasible)
    invalid = len(feasible) - valid
    if not valid:
        return None, 0, invalid
    target_lengths = batch["target_lengths"].to(log_probabilities.device, non_blocking=True)
    losses = functional.ctc_loss(log_probabilities.float(), batch["flattened_ctc_targets"].to(log_probabilities.device, non_blocking=True),
                                 output_lengths, target_lengths, blank=BLANK_INDEX, reduction="none", zero_infinity=True)
    per_sample = losses / target_lengths.clamp(min=1).float()
    if invalid:
        feasible_mask = torch.tensor(feasible, device=per_sample.device)
        per_sample = per_sample.masked_fill(~feasible_mask, 0)
    return per_sample.sum() / valid, valid, invalid


def evaluate_loader(model: torch.nn.Module, loader, vocabulary, sentence_bank, device: torch.device, autocast_dtype,
                    failed_references=()) -> dict:
    """Validation pass without augmentation: loss, greedy WER, sentence accuracy."""
    model.eval()
    total_loss, counted, invalid = 0.0, 0, 0
    references, hypotheses, sentence_hits, sentence_total = [], [], 0, 0
    with torch.no_grad():
        for batch in loader:
            features, lengths = batch["features"].to(device), batch["input_lengths"].to(device)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                log_probabilities, output_lengths = model(features, lengths)
            loss, valid, bad = compute_ctc_loss(log_probabilities, output_lengths, batch)
            invalid += bad
            if loss is not None and torch.isfinite(loss):
                total_loss += float(loss) * valid
                counted += valid
            decoded = greedy_decode(log_probabilities, output_lengths)
            for index, tokens in enumerate(decoded):
                references.append(list(batch["reference_gloss_sequences"][index]))
                hypotheses.append(vocabulary.decode(tokens))
                if sentence_bank is not None:
                    ranked = sentence_bank.score(log_probabilities[:, index].cpu(), int(output_lengths[index]))
                    sentence_hits += bool(ranked and math.isfinite(ranked[0]["log_probability"])
                                          and ranked[0]["sentence_id"] == str(batch["sentence_ids"][index]))
                    sentence_total += 1
    references.extend(failed_references)
    hypotheses.extend([] for _ in failed_references)
    wer = compute_corpus_word_error_rate(references, hypotheses)
    return {"ctc_loss": total_loss / counted if counted else math.nan, "word_error_rate": wer["word_error_rate"],
            "exact_gloss_sequence_accuracy": wer["exact_gloss_sequence_accuracy"],
            "sentence_accuracy": sentence_hits / sentence_total if sentence_total else None, "invalid_alignments": invalid,
            "clips": len(references)}


def train_one_epoch(context: TrainingContext, optimizer, scaler, autocast_dtype, phase: TrainingPhase, global_step: int) -> tuple[dict, int]:
    model, device = context.model, context.device
    accumulation = context.configuration["training"]["gradient_accumulation_steps"]
    model.train()
    if phase.encoder_learning_rate is None:
        model.encoder.eval()   # frozen encoder: no dropout noise, no updates
    if phase.name == "hand_warmup":
        model.eval()
        model.encoder.hand_branch.train()
    batches = len(context.train_loader)
    total_loss, counted, invalid, nonfinite, skipped = 0.0, 0, 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(context.train_loader):
        group_start = (batch_index // accumulation) * accumulation
        group_size = min(accumulation, batches - group_start)
        features, lengths = batch["features"].to(device, non_blocking=True), batch["input_lengths"].to(device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            log_probabilities, output_lengths = model(features, lengths)
        loss, valid, bad = compute_ctc_loss(log_probabilities, output_lengths, batch)
        invalid += bad
        if loss is not None and not torch.isfinite(loss):
            nonfinite += 1
            loss = None
        if loss is not None:
            scaler.scale(loss / group_size).backward()
            total_loss += float(loss.detach()) * valid
            counted += valid
        if batch_index - group_start + 1 == group_size:
            parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            if parameters:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, phase.gradient_clip_norm)
                if torch.isfinite(norm):
                    scaler.step(optimizer)
                    global_step += 1
                else:
                    skipped += 1
                scaler.update()
            else:
                skipped += 1
            optimizer.zero_grad(set_to_none=True)
    return {"training_ctc_loss": total_loss / counted if counted else math.nan, "invalid_ctc_alignment_count": invalid,
            "nonfinite_loss_batches": nonfinite, "skipped_optimizer_steps": skipped}, global_step


def is_better_checkpoint(validation: dict, state: EarlyStoppingState, minimum_delta: float) -> tuple[bool, bool]:
    """(better checkpoint, WER improved enough to reset patience)."""
    wer, loss = validation["word_error_rate"], validation["ctc_loss"]
    if wer is None:
        return False, False
    improved = wer < state.best_validation_wer - minimum_delta
    tie = abs(wer - state.best_validation_wer) <= minimum_delta and (loss if math.isfinite(loss) else math.inf) < state.best_validation_loss
    return improved or tie, improved


def append_history(output_folder: Path, row: dict) -> None:
    logs = output_folder / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "training_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    csv_file = logs / "training_history.csv"
    new = not csv_file.exists()
    with csv_file.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_training(context: TrainingContext, phases: list[TrainingPhase], resume: dict | None = None) -> dict:
    """Train through the phases; returns the run summary (status, best epoch and WER, checkpoint paths)."""
    configuration, training, device = context.configuration, context.configuration["training"], context.device
    autocast_dtype, use_scaler = select_mixed_precision(training["mixed_precision"], device)
    LOGGER.info("training precision: %s, gradient scaling: %s", autocast_dtype or torch.float32, use_scaler)
    checkpoints = context.output_folder / "checkpoints"
    state, global_step, epoch, start_phase, start_epoch_in_phase = EarlyStoppingState(), 0, 0, 0, 0
    if resume is not None:
        metadata = resume["metadata"]
        state = EarlyStoppingState(**metadata["early_stopping_state"])
        global_step, epoch = resume["global_step"], resume["epoch"]
        start_phase, start_epoch_in_phase = metadata["phase_index"], metadata["epoch_in_phase"]
        restore_random_states(resume["random_number_generator_states"], metadata["python_random_states"])
    status, started = "completed", time.time()
    for phase_index in range(start_phase, len(phases)):
        phase = phases[phase_index]
        optimizer = build_optimizer(context.model, phase, training)
        scheduler = build_scheduler(optimizer, phase, training)
        saved_scaler = resume.get("gradient_scaler_state_dict") if resume is not None and phase_index == start_phase else None
        scaler = create_gradient_scaler(use_scaler, saved_scaler)
        phase_epoch = start_epoch_in_phase if phase_index == start_phase else 0
        phase_state = EarlyStoppingState()   # patience is counted per phase; `state` tracks the best checkpoint over all phases
        if resume is not None and phase_index == start_phase:
            optimizer.load_state_dict(resume["optimizer_state_dict"])
            if scheduler is not None and "scheduler_state_dict" in resume:
                scheduler.load_state_dict(resume["scheduler_state_dict"])
            phase_state = EarlyStoppingState(**resume["metadata"].get("phase_early_stopping_state", asdict(phase_state)))
        LOGGER.info("phase %s: epochs %d..%d", phase.name, phase_epoch + 1, phase.maximum_epochs)
        while phase_epoch < phase.maximum_epochs:
            epoch_started = time.time()
            if context.session_deadline_at is not None and epoch_started >= context.session_deadline_at:
                if global_step == 0:
                    raise RuntimeError("The session deadline expired before the first epoch. Increase the session budget.")
                status = "stopped_for_session_deadline"
                LOGGER.warning("session deadline reached before starting epoch %d", epoch + 1)
                break
            context.train_dataset.set_epoch(epoch)
            context.train_sampler.set_epoch(epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                training_result, global_step = train_one_epoch(context, optimizer, scaler, autocast_dtype, phase, global_step)
            except torch.cuda.OutOfMemoryError as error:
                raise RuntimeError(OUT_OF_MEMORY_ADVICE) from error
            training_seconds = time.time() - epoch_started
            validation_started = time.time()
            validation = evaluate_loader(context.model, context.validation_loader, context.vocabulary, context.sentence_bank, device, autocast_dtype,
                                         context.failed_validation_references)
            validation_seconds = time.time() - validation_started
            training_wer = (evaluate_loader(context.model, context.training_wer_loader, context.vocabulary, None, device, autocast_dtype)["word_error_rate"]
                            if context.training_wer_loader is not None else None)
            epoch += 1
            phase_epoch += 1
            if scheduler is not None and validation["word_error_rate"] is not None:
                scheduler.step(validation["word_error_rate"])
            # CSLR saves the lowest observed WER. The tolerance controls early stopping only.
            checkpoint_delta = 0 if context.metadata.get("model_family") == HYPER_GCN_MTI else training["early_stopping_minimum_delta"]
            better, _ = is_better_checkpoint(validation, state, checkpoint_delta)
            if better:
                state.best_validation_wer, state.best_validation_loss, state.best_epoch = validation["word_error_rate"], validation["ctc_loss"], epoch
            _, phase_improved = is_better_checkpoint(validation, phase_state, training["early_stopping_minimum_delta"])
            if phase_improved:
                phase_state.best_validation_wer, phase_state.best_validation_loss, phase_state.epochs_without_improvement = \
                    validation["word_error_rate"], validation["ctc_loss"], 0
            else:
                phase_state.epochs_without_improvement += 1
            row = {"epoch": epoch, "phase": phase.name, "epoch_in_phase": phase_epoch, **training_result,
                   "validation_ctc_loss": validation["ctc_loss"], "training_wer": training_wer, "validation_wer": validation["word_error_rate"],
                   "validation_sentence_accuracy": validation["sentence_accuracy"],
                   "validation_exact_gloss_sequence_accuracy": validation["exact_gloss_sequence_accuracy"],
                   "validation_invalid_ctc_alignment_count": validation["invalid_alignments"],
                   "learning_rate": max(group["lr"] for group in optimizer.param_groups),
                   "learning_rates": json.dumps({group.get("name", str(i)): group["lr"] for i, group in enumerate(optimizer.param_groups)}),
                   "epoch_duration_seconds": round(time.time() - epoch_started, 2),
                   "peak_gpu_memory": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                   "best_checkpoint_updated": better}
            append_history(context.output_folder, row)
            context.history.append(row)
            LOGGER.info("epoch %d (%s %d): train loss %.4f | val loss %.4f | val WER %s | sentence acc %s | lr %.2e | %.0f s (train %.0f s, validation %.0f s)", epoch, phase.name,
                        phase_epoch, row["training_ctc_loss"], row["validation_ctc_loss"], row["validation_wer"],
                        row["validation_sentence_accuracy"], row["learning_rate"], row["epoch_duration_seconds"], training_seconds, validation_seconds)
            stop_early = phase.early_stopping_patience is not None and phase_state.epochs_without_improvement >= phase.early_stopping_patience
            # an early stop finishes the phase; reaching maximum_epochs does not (a resume with more epochs continues it)
            next_phase_index, next_epoch_in_phase = (phase_index + 1, 0) if stop_early else (phase_index, phase_epoch)
            metadata = dict(context.metadata, early_stopping_state=asdict(state), phase_early_stopping_state=asdict(phase_state),
                            phase_index=next_phase_index, epoch_in_phase=next_epoch_in_phase, best_validation_wer=state.best_validation_wer,
                            last_validation=validation, phase_name=phase.name)
            arguments = dict(optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch, global_step=global_step)
            if better and configuration["checkpointing"]["save_best"]:
                save_checkpoint(checkpoints / "best.pt", context.model, dict(metadata, checkpoint_kind="best"), **arguments)
            if configuration["checkpointing"]["save_last"]:
                save_checkpoint(checkpoints / "last.pt", context.model, dict(metadata, checkpoint_kind="last"), **arguments)
            every = configuration["checkpointing"]["save_every_n_epochs"]
            if every and epoch % every == 0:
                save_checkpoint(checkpoints / f"epoch_{epoch:04d}.pt", context.model, dict(metadata, checkpoint_kind="periodic"), **arguments)
                periodic = sorted(checkpoints.glob("epoch_*.pt"))
                for old in periodic[:-configuration["checkpointing"]["keep_periodic_checkpoints"]]:
                    old.unlink()
            if stop_early:
                LOGGER.info("early stopping in phase %s after %d epochs without validation-WER improvement", phase.name,
                            phase_state.epochs_without_improvement)
                break
            remaining_epochs = phase.maximum_epochs - phase_epoch + sum(item.maximum_epochs for item in phases[phase_index + 1:])
            if remaining_epochs and context.session_deadline_at is not None:
                typical_seconds = median(item["epoch_duration_seconds"] for item in context.history[-3:])
                available_seconds = context.session_deadline_at - time.time()
                if len(context.history) in (1, 3) or len(context.history) % 5 == 0:
                    projected_minutes = remaining_epochs * typical_seconds / 60
                    log = LOGGER.warning if projected_minutes * 60 > available_seconds else LOGGER.info
                    log("ETA to epoch %d: %.1f min, session budget left: %.1f min (recent median %.0f s/epoch)",
                        epoch + remaining_epochs, projected_minutes, available_seconds / 60, typical_seconds)
                if 1.2 * max(typical_seconds, row["epoch_duration_seconds"]) > available_seconds:
                    status = "stopped_for_session_deadline"
                    LOGGER.warning("session deadline: last.pt saved at epoch %d; resume with --resume-checkpoint", epoch)
                    break
        if status != "completed":
            break
        start_epoch_in_phase = 0
    summary = {"status": status, "epochs_run": epoch, "global_step": global_step, "best_epoch": state.best_epoch,
               "best_validation_wer": None if state.best_validation_wer == math.inf else state.best_validation_wer,
               "best_validation_ctc_loss": None if state.best_validation_loss == math.inf else state.best_validation_loss,
               "training_seconds": round(time.time() - started, 1), "mixed_precision": str(autocast_dtype),
               "best_checkpoint": str(checkpoints / "best.pt"), "last_checkpoint": str(checkpoints / "last.pt")}
    write_training_plots(context.output_folder)
    return summary


def write_training_plots(output_folder: Path) -> list[str]:
    """Loss, WER, learning rate and sentence accuracy per epoch, from the full history file (resumed runs included)."""
    history_file = output_folder / "logs" / "training_history.jsonl"
    if not history_file.exists():
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOGGER.warning("matplotlib not installed: plots skipped")
        return []
    rows = [json.loads(line) for line in history_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    plots = output_folder / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    written = []
    for name, keys in (("loss", ("training_ctc_loss", "validation_ctc_loss")), ("wer", ("training_wer", "validation_wer")),
                       ("learning_rate", ("learning_rate",)), ("sentence_accuracy", ("validation_sentence_accuracy", "validation_exact_gloss_sequence_accuracy"))):
        figure, axis = plt.subplots(figsize=(6, 4))
        for key in keys:
            points = [(row["epoch"], row[key]) for row in rows if row.get(key) is not None and not (isinstance(row[key], float) and math.isnan(row[key]))]
            if points:
                axis.plot(*zip(*points), marker="o", markersize=2, label=key)
        axis.set_xlabel("epoch")
        axis.set_title(name)
        if name == "learning_rate":
            axis.set_yscale("log")
        axis.legend(fontsize=7)
        figure.tight_layout()
        path = plots / f"{name}.png"
        figure.savefig(path, dpi=100)
        plt.close(figure)
        written.append(str(path))
    return written
