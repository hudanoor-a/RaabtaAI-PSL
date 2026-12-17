"""Plain-PyTorch training loop for RaabtaMVS (one or more phases), with CTC, AMP, accumulation and checkpoints.

Pipeline position: experiment_pipeline.py builds the data, model and phases and calls `run_training`.

Per optimizer update: forward -> CTC loss in float32 (the model returns float32 log-probabilities even under
autocast) -> backward with the loss divided by the size of ITS accumulation group (the last, incomplete group of an
epoch is divided by its real size) -> unscale (FP16) -> clip gradients -> skip the step if the gradient norm is not
finite -> optimizer step. Samples whose output length is too short for their target (output_length < target_length
+ adjacent repeats) are counted as invalid alignments and EXCLUDED from the loss; zero_infinity=True is only a
safety net, never the way invalid samples are hidden. A batch with a non-finite loss is skipped and counted.

Validation every epoch: CTC loss, greedy-decoded corpus WER (annotated validation clips that could not be prepared
count as failed inputs with an empty hypothesis, as in evaluation.py), closed-set sentence accuracy (argmax of CTC sentence
likelihood over the sentence bank, when a bank is given) and exact gloss-sequence accuracy. Training WER is measured
on a deterministic subset. The scheduler (ReduceLROnPlateau) and early stopping follow validation WER; the best
checkpoint is chosen by validation WER, ties (within early_stopping_minimum_delta) broken by validation CTC loss —
never by training loss. Logs: logs/training_history.csv and .jsonl; plots in plots/. Every epoch also logs the
validation WER per signer and, when a label exclusion list is set, the "verified only" validation WER.

Sealed test log (training.sealed_test_monitoring): after the epoch's checkpoint decisions are made, the test partition
is evaluated with the SAME function as validation (evaluate_loader) and written to logs/sealed_test_history.{csv,jsonl}
only. Nothing reads it back during training: not the scheduler, not early stopping, not best.pt. It exists to measure
how optimistic the best validation epoch is (selection bias), inside cross-validation folds only.

Checks: an empty loader or batch, non-finite input features, an epoch without one finite training loss, more than
training.maximum_nonfinite_batch_fraction non-finite loss batches, non-finite weights after an epoch, or a validation
pass without clips all stop the run with a clear error.

Speed switch training.validation_every_n_epochs (default 1): validation (and the sealed test) run every N-th epoch of a
phase and at its last epoch. The scheduler, early stopping and best.pt only act on validated epochs, so their
patience then counts validation passes, not epochs. training.sealed_test_every_n_epochs logs the sealed test every
N epochs and at every epoch that writes a new best.pt (so the chosen epoch always has a sealed test number).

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

import torch
import torch.nn.functional as functional

from raabta_mvs.checkpointing import restore_random_states, save_checkpoint
from raabta_mvs.ctc_decoding import compute_ctc_log_likelihoods, count_required_ctc_frames, greedy_decode
from raabta_mvs.learning_rate_schedules import build_cosine_with_warmup_scheduler, step_scheduler
from raabta_mvs.metrics import compute_corpus_word_error_rate
from raabta_mvs.vocabulary import BLANK_INDEX
from raabta_mvs.weight_averaging import averaged_weights, build_weight_average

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
    validation_failed_entries: list = field(default_factory=list)   # manifest entries of failed validation inputs
    test_loader: object | None = None                               # sealed per-epoch test monitoring (never used for decisions)
    test_failed_entries: list = field(default_factory=list)
    flagged_clip_ids: set = field(default_factory=set)              # label exclusion list clips (validation/test)
    weight_average: object | None = None                            # set by run_training (training.weight_averaging)


SKIPPED_VALIDATION = {"ctc_loss": None, "word_error_rate": None, "exact_gloss_sequence_accuracy": None, "sentence_accuracy": None,
                      "invalid_alignments": None, "failed_inputs": None, "clips": 0, "skipped": "training.validation_every_n_epochs"}


def select_device(setting: str) -> torch.device:
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(setting)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device is cuda but no GPU is available (enable a GPU accelerator, or use device: cpu for a smoke test).")
    return device


def select_mixed_precision(setting: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """(autocast dtype or None, use a gradient scaler)."""
    if device.type != "cuda" or setting == "none":
        return None, False
    # is_bf16_supported() includes emulation on recent PyTorch versions.
    # Check the selected CUDA device. A T4 (7.5) has native FP16 only.
    if setting == "auto" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16, False
    if setting == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("mixed_precision bf16 requested but this GPU does not support bfloat16.")
        return torch.bfloat16, False
    return torch.float16, True


def create_gradient_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_optimizer(model: torch.nn.Module, phase: TrainingPhase, training: dict) -> torch.optim.Optimizer:
    groups = []
    encoder_parameters = list(model.encoder.parameters())
    for parameter in encoder_parameters:
        parameter.requires_grad = phase.encoder_learning_rate is not None
    if phase.encoder_learning_rate is not None:
        groups.append({"params": encoder_parameters, "lr": phase.encoder_learning_rate, "name": "encoder"})
    groups.append({"params": list(model.classifier.parameters()), "lr": phase.classifier_learning_rate, "name": "classifier"})
    return torch.optim.AdamW(groups, betas=tuple(training["adam_betas"]), eps=training["adam_epsilon"], weight_decay=phase.weight_decay,
                             fused=True if training.get("fused_adamw") else None)


def build_scheduler(optimizer, phase: TrainingPhase, training: dict):
    if training["scheduler"] == "none":
        return None
    if training["scheduler"] == "cosine_with_warmup":
        return build_cosine_with_warmup_scheduler(optimizer, phase.maximum_epochs, training["warmup_epochs"], training["minimum_learning_rate"])
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=training["scheduler_factor"],
                                                      patience=phase.scheduler_patience, min_lr=training["minimum_learning_rate"])


def compute_ctc_loss(log_probabilities: torch.Tensor, output_lengths: torch.Tensor, batch: dict) -> tuple[torch.Tensor | None, int, int]:
    """(mean loss over VALID samples or None, valid count, invalid-alignment count). PyTorch 'mean' semantics:
    each sample's loss divided by its target length, then averaged."""
    device = log_probabilities.device
    output_lengths = output_lengths.cpu()
    target_lengths = batch["target_lengths"].cpu()
    valid_indices = [i for i, (length, target) in enumerate(zip(output_lengths.tolist(), batch["target_sequences"]))
                     if target and length >= count_required_ctc_frames(target)]
    valid = len(valid_indices)
    invalid = len(output_lengths) - valid
    if not valid:
        return None, 0, invalid
    targets = batch["flattened_ctc_targets"].to(device, non_blocking=True)
    losses = functional.ctc_loss(log_probabilities.float(), targets, output_lengths, target_lengths,
                                 blank=BLANK_INDEX, reduction="none", zero_infinity=True)
    per_sample = losses / target_lengths.to(device, non_blocking=True).clamp(min=1).float()
    if invalid:
        per_sample = per_sample.index_select(0, torch.tensor(valid_indices, device=device))
    return per_sample.mean(), valid, invalid


def compute_wer_by_signer(signers: list, references: list, hypotheses: list) -> dict:
    by_signer: dict = {}
    for signer, reference, hypothesis in zip(signers, references, hypotheses):
        by_signer.setdefault(str(signer), ([], []))
        by_signer[str(signer)][0].append(reference)
        by_signer[str(signer)][1].append(hypothesis)
    return {signer: compute_corpus_word_error_rate(*values)["word_error_rate"] for signer, values in sorted(by_signer.items())}


def evaluate_loader(model: torch.nn.Module, loader, vocabulary, sentence_bank, device: torch.device, autocast_dtype,
                    failed_entries: list | None = None, flagged_clip_ids: set | None = None) -> dict:
    """Evaluation pass without augmentation (per-epoch validation, sealed test, training-WER subset): loss, greedy
    WER (all clips, per signer, and without `flagged_clip_ids`), sentence accuracy. `failed_entries` are manifest
    entries of clips that could not be prepared: each counts with an empty hypothesis and no sentence (as in evaluation.py)."""
    model.eval()
    total_loss, counted, invalid = 0.0, 0, 0
    references, hypotheses, sentence_hits, sentence_total = [], [], 0, 0
    signers, clip_ids = [], []
    with torch.no_grad():
        for batch in loader:
            features, lengths = batch["features"].to(device, non_blocking=True), batch["input_lengths"]
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                log_probabilities, output_lengths = model(features, lengths)
            loss, valid, bad = compute_ctc_loss(log_probabilities, output_lengths, batch)
            invalid += bad
            value = float(loss) if loss is not None else math.nan
            if math.isfinite(value):
                total_loss += value * valid
                counted += valid
            decoded = greedy_decode(log_probabilities, output_lengths)
            ranked_batch = sentence_bank.score_batch(log_probabilities, output_lengths) if sentence_bank is not None else None
            for index, tokens in enumerate(decoded):
                references.append(list(batch["reference_gloss_sequences"][index]))
                hypotheses.append(vocabulary.decode(tokens))
                signers.append(batch["signer_ids"][index])
                clip_ids.append(batch["clip_ids"][index])
                if sentence_bank is not None:
                    ranked = ranked_batch[index]
                    sentence_hits += bool(ranked and math.isfinite(ranked[0]["log_probability"])
                                          and ranked[0]["sentence_id"] == str(batch["sentence_ids"][index]))
                    sentence_total += 1
    failed_entries = list(failed_entries or [])
    references.extend(list(entry["gloss_sequence"]) for entry in failed_entries)
    hypotheses.extend([] for _ in failed_entries)
    signers.extend(entry["signer_id"] for entry in failed_entries)
    clip_ids.extend(entry["clip_id"] for entry in failed_entries)
    if sentence_bank is not None:
        sentence_total += len(failed_entries)
    if not references:
        raise RuntimeError("evaluation pass without any clip: the loader is empty.")
    wer = compute_corpus_word_error_rate(references, hypotheses)
    result = {"ctc_loss": total_loss / counted if counted else math.nan, "word_error_rate": wer["word_error_rate"],
              "exact_gloss_sequence_accuracy": wer["exact_gloss_sequence_accuracy"],
              "sentence_accuracy": sentence_hits / sentence_total if sentence_total else None, "invalid_alignments": invalid,
              "clips": len(references), "failed_inputs": len(failed_entries),
              "word_error_rate_by_signer": compute_wer_by_signer(signers, references, hypotheses)}
    if flagged_clip_ids is not None:
        kept = [index for index, clip in enumerate(clip_ids) if clip not in flagged_clip_ids]
        result["verified_word_error_rate"] = compute_corpus_word_error_rate([references[i] for i in kept], [hypotheses[i] for i in kept])["word_error_rate"]
        result["verified_clips"] = len(kept)
    return result


def train_one_epoch(context: TrainingContext, optimizer, scaler, autocast_dtype, phase: TrainingPhase, global_step: int) -> tuple[dict, int]:
    model, device = context.model, context.device
    accumulation = context.configuration["training"]["gradient_accumulation_steps"]
    model.train()
    if phase.encoder_learning_rate is None:
        model.encoder.eval()   # frozen encoder: no dropout noise, no updates
    batches = len(context.train_loader)
    if batches == 0:
        raise RuntimeError("the training loader has no batches.")
    total_loss, counted, invalid, nonfinite, skipped = 0.0, 0, 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(context.train_loader):
        group_start = (batch_index // accumulation) * accumulation
        group_size = min(accumulation, batches - group_start)
        features, lengths = batch["features"].to(device, non_blocking=True), batch["input_lengths"]   # lengths stay on the CPU
        if features.size(0) == 0 or int(lengths.min()) < 1:
            raise RuntimeError(f"empty training batch or empty clip in batch {batch_index}: {batch['clip_ids']}")
        if not bool(torch.isfinite(features).all()):
            raise RuntimeError(f"non-finite input features in training batch {batch_index}: {batch['clip_ids']}")
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            log_probabilities, output_lengths = model(features, lengths)
        loss, valid, bad = compute_ctc_loss(log_probabilities, output_lengths, batch)
        invalid += bad
        value = float(loss.detach()) if loss is not None else math.nan
        if loss is not None and not math.isfinite(value):
            nonfinite += 1
            loss = None
        if loss is not None:
            scaler.scale(loss / group_size).backward()
            total_loss += value * valid
            counted += valid
        if batch_index - group_start + 1 == group_size:
            parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            # GradScaler requires a backward pass before unscale and update.
            if not parameters:
                skipped += 1
                continue
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, phase.gradient_clip_norm)
            if torch.isfinite(norm):
                scaler.step(optimizer)
                global_step += 1
                if context.weight_average is not None:
                    context.weight_average.update(model)
            else:
                skipped += 1
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
    if counted == 0:
        raise RuntimeError("no batch of this epoch gave a finite training loss (NaN or infeasible CTC alignments everywhere).")
    limit = context.configuration["training"]["maximum_nonfinite_batch_fraction"]
    if nonfinite > limit * batches:
        raise RuntimeError(f"{nonfinite} of {batches} training batches had a non-finite loss (limit {limit:.0%}).")
    if any(not bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
        raise RuntimeError("non-finite model weights after the epoch; last.pt from the previous epoch is still valid.")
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


def append_history(output_folder: Path, row: dict, name: str = "training_history") -> None:
    logs = output_folder / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"{name}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    csv_file = logs / f"{name}.csv"
    new = not csv_file.exists()
    fieldnames = list(row)
    if not new:   # a resumed run keeps the columns of its existing file (new keys stay in the .jsonl history)
        with csv_file.open(newline="", encoding="utf-8") as handle:
            fieldnames = next(csv.reader(handle), fieldnames)
    with csv_file.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_training(context: TrainingContext, phases: list[TrainingPhase], resume: dict | None = None) -> dict:
    """Train through the phases; returns the run summary (status, best epoch and WER, checkpoint paths)."""
    configuration, training, device = context.configuration, context.configuration["training"], context.device
    autocast_dtype, use_scaler = select_mixed_precision(training["mixed_precision"], device)
    context.model.encoder.skip_graph_padding = training.get("skip_graph_padding", False)
    if training["compile_spatial_encoder"]:
        # Compile only the spatial operations with variable frame counts.
        # Module.compile keeps state dict keys unchanged for checkpoint reuse.
        # Use the same dropout generator as eager PyTorch when comparing seeded runs.
        options = {"fallback_random": True} if training.get("compile_eager_random") else None
        context.model.encoder.spatial_encoder.compile(dynamic=True, options=options)
    checkpoints = context.output_folder / "checkpoints"
    average = context.weight_average = build_weight_average(context.model, training)
    if average is not None and resume is not None:
        restore_weight_average(average, resume)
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
        scaler = create_gradient_scaler(use_scaler)
        phase_epoch = start_epoch_in_phase if phase_index == start_phase else 0
        phase_state = EarlyStoppingState()   # patience is counted per phase; `state` tracks the best checkpoint over all phases
        if resume is not None and phase_index == start_phase:
            optimizer.load_state_dict(resume["optimizer_state_dict"])
            if scheduler is not None and "scheduler_state_dict" in resume:
                scheduler.load_state_dict(resume["scheduler_state_dict"])
            # A BF16 or CPU checkpoint has an empty scaler state.
            if use_scaler and resume.get("gradient_scaler_state_dict"):
                scaler.load_state_dict(resume["gradient_scaler_state_dict"])
            phase_state = EarlyStoppingState(**resume["metadata"].get("phase_early_stopping_state", asdict(phase_state)))
        LOGGER.info("phase %s: epochs %d..%d", phase.name, phase_epoch + 1, phase.maximum_epochs)
        while phase_epoch < phase.maximum_epochs:
            epoch_started = time.time()
            # the rates this epoch trains with (the scheduler steps after the epoch)
            rates_used = {group.get("name", str(i)): group["lr"] for i, group in enumerate(optimizer.param_groups)}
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
            validate_now = (phase_epoch + 1) % training["validation_every_n_epochs"] == 0 or phase_epoch + 1 >= phase.maximum_epochs
            validation, training_wer, better = SKIPPED_VALIDATION, None, False
            interval = training["sentence_accuracy_every_n_epochs"]
            bank = context.sentence_bank if interval and (epoch + 1) % interval == 0 else None
            if validate_now:
                flagged = context.flagged_clip_ids if context.flagged_clip_ids else None
                with averaged_weights(context.model, average):
                    validation = evaluate_loader(context.model, context.validation_loader, context.vocabulary, bank, device,
                                                 autocast_dtype, context.validation_failed_entries, flagged)
                    training_wer = (evaluate_loader(context.model, context.training_wer_loader, context.vocabulary, None, device, autocast_dtype)["word_error_rate"]
                                    if context.training_wer_loader is not None else None)
                if validation["word_error_rate"] is None or not validation["clips"]:
                    raise RuntimeError("validation produced no WER (no reference glosses).")
            epoch += 1
            phase_epoch += 1
            step_scheduler(scheduler, validation["word_error_rate"] if validate_now else None)
            if validate_now:
                better, improved = is_better_checkpoint(validation, state, training["early_stopping_minimum_delta"])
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
                   "validation_failed_inputs": validation["failed_inputs"],
                   "validation_wer_verified": validation.get("verified_word_error_rate"),
                   "validation_verified_clips": validation.get("verified_clips"),
                   "validation_wer_by_signer": json.dumps(validation["word_error_rate_by_signer"]) if validate_now else None,
                   "learning_rate": max(rates_used.values()),
                   "learning_rates": json.dumps(rates_used),
                   "epoch_duration_seconds": round(time.time() - epoch_started, 2),
                   "peak_gpu_memory": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                   "best_checkpoint_updated": better}
            append_history(context.output_folder, row)
            context.history.append(row)
            LOGGER.info("epoch %d (%s %d): train loss %.4f | val loss %s | val WER %s | sentence acc %s | lr %.2e | %.0f s", epoch, phase.name,
                        phase_epoch, row["training_ctc_loss"], row["validation_ctc_loss"], row["validation_wer"],
                        row["validation_sentence_accuracy"], row["learning_rate"], row["epoch_duration_seconds"])
            if validate_now:
                LOGGER.info("epoch %d validation WER by signer %s | verified-only %s", epoch, row["validation_wer_by_signer"],
                            row["validation_wer_verified"])
            stop_early = phase.early_stopping_patience is not None and phase_state.epochs_without_improvement >= phase.early_stopping_patience
            # an early stop finishes the phase; reaching maximum_epochs does not (a resume with more epochs continues it)
            next_phase_index, next_epoch_in_phase = (phase_index + 1, 0) if stop_early else (phase_index, phase_epoch)
            metadata = dict(context.metadata, early_stopping_state=asdict(state), phase_early_stopping_state=asdict(phase_state),
                            phase_index=next_phase_index, epoch_in_phase=next_epoch_in_phase, best_validation_wer=state.best_validation_wer,
                            last_validation=validation, phase_name=phase.name)
            arguments = dict(optimizer=optimizer, scheduler=scheduler, scaler=scaler, epoch=epoch, global_step=global_step)
            weights = {"model_weights": "exponential_moving_average" if average is not None else "raw"}
            if better and configuration["checkpointing"]["save_best"]:
                with averaged_weights(context.model, average):
                    save_checkpoint(checkpoints / "best.pt", context.model, dict(metadata, checkpoint_kind="best", **weights), **arguments)
            if configuration["checkpointing"]["save_last"]:
                save_checkpoint(checkpoints / "last.pt", context.model, dict(metadata, checkpoint_kind="last", model_weights="raw"), **arguments,
                                weight_average_state=average.state_dict() if average is not None else None)
            every = configuration["checkpointing"]["save_every_n_epochs"]
            if every and epoch % every == 0:
                with averaged_weights(context.model, average):
                    save_checkpoint(checkpoints / f"epoch_{epoch:04d}.pt", context.model, dict(metadata, checkpoint_kind="periodic", **weights),
                                    **arguments)
                periodic = sorted(checkpoints.glob("epoch_*.pt"))
                for old in periodic[:-configuration["checkpointing"]["keep_periodic_checkpoints"]]:
                    old.unlink()
            sealed_every = training["sealed_test_every_n_epochs"]
            if context.test_loader is not None and validate_now and (better or epoch % sealed_every == 0):
                # sealed: written to its own log after every decision of this epoch (every N epochs and at each new best.pt)
                with averaged_weights(context.model, average):
                    write_sealed_test_epoch(context, epoch, autocast_dtype, validation["word_error_rate"], bank)
            if stop_early:
                LOGGER.info("early stopping in phase %s after %d epochs without validation-WER improvement", phase.name,
                            phase_state.epochs_without_improvement)
                break
            more_epochs = phase_epoch < phase.maximum_epochs or phase_index + 1 < len(phases)
            if more_epochs and context.session_deadline_at is not None and time.time() + 1.2 * row["epoch_duration_seconds"] > context.session_deadline_at:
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


def restore_weight_average(average, resume: dict) -> None:
    """Resume the average only from the raw last.pt of the same run: same file, same optimizer step count."""
    kind = resume["metadata"].get("checkpoint_kind")
    state = resume.get("weight_average_state_dict")
    if kind != "last" or resume["metadata"].get("model_weights") != "raw":
        raise RuntimeError(f"resume with weight averaging needs last.pt (raw weights); this is a {kind!r} checkpoint "
                           "holding averaged weights. Use it for scoring only, or start fresh.")
    if state is None:
        raise RuntimeError("last.pt has no weight average (it was trained without training.weight_averaging). "
                           "Resume with weight_averaging none, or start fresh.")
    if int(state["updates"]) != int(resume["global_step"]):
        raise RuntimeError(f"the saved weight average has {state['updates']} updates but last.pt is at optimizer step "
                           f"{resume['global_step']}: they come from different runs. Start fresh.")
    average.load_state_dict(state)


def write_sealed_test_epoch(context: TrainingContext, epoch: int, autocast_dtype, validation_wer: float, bank) -> None:
    flagged = context.flagged_clip_ids if context.flagged_clip_ids else None
    test = evaluate_loader(context.model, context.test_loader, context.vocabulary, bank, context.device, autocast_dtype,
                           context.test_failed_entries, flagged)
    append_history(context.output_folder, {"epoch": epoch, "sealed_test_wer": test["word_error_rate"],
                                           "sealed_test_wer_verified": test.get("verified_word_error_rate"),
                                           "sealed_test_ctc_loss": test["ctc_loss"], "sealed_test_failed_inputs": test["failed_inputs"],
                                           "sealed_test_clips": test["clips"], "sealed_test_sentence_accuracy": test["sentence_accuracy"],
                                           "sealed_test_wer_by_signer": json.dumps(test["word_error_rate_by_signer"]),
                                           "validation_wer": validation_wer}, "sealed_test_history")


def read_history(output_folder: Path, name: str) -> list[dict]:
    path = output_folder / "logs" / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_signer_curves(plt, rows: list[dict], key: str, title: str, path: Path) -> bool:
    series: dict = {}
    for row in rows:
        for signer, value in json.loads(row.get(key) or "{}").items():
            if value is not None:
                series.setdefault(signer, []).append((row["epoch"], value))
    if not series:
        return False
    figure, axis = plt.subplots(figsize=(6, 4))
    for signer, points in sorted(series.items(), key=lambda item: int(item[0]) if item[0].isdigit() else item[0]):
        axis.plot(*zip(*points), marker="o", markersize=2, label=f"signer {signer}")
    axis.set_xlabel("epoch")
    axis.set_ylabel("WER")
    axis.set_title(title)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return True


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
    if plot_signer_curves(plt, rows, "validation_wer_by_signer", "validation WER per signer", plots / "validation_wer_by_signer.png"):
        written.append(str(plots / "validation_wer_by_signer.png"))
    sealed = read_history(output_folder, "sealed_test_history")
    if sealed:
        figure, axis = plt.subplots(figsize=(6, 4))
        validation = {row["epoch"]: row for row in rows}
        for label, points in (("validation WER (selection)", [(r["epoch"], r["validation_wer"]) for r in rows if r.get("validation_wer") is not None]),
                              ("validation WER, verified clips", [(r["epoch"], r["validation_wer_verified"]) for r in rows if r.get("validation_wer_verified") is not None]),
                              ("sealed test WER", [(r["epoch"], r["sealed_test_wer"]) for r in sealed if r.get("sealed_test_wer") is not None]),
                              ("sealed test WER, verified clips", [(r["epoch"], r["sealed_test_wer_verified"]) for r in sealed if r.get("sealed_test_wer_verified") is not None])):
            if points:
                axis.plot(*zip(*points), marker="o", markersize=2, label=label)
        best = [row["epoch"] for row in validation.values() if row.get("best_checkpoint_updated")]
        if best:
            axis.axvline(best[-1], color="grey", linestyle="--", linewidth=1, label=f"best.pt (epoch {best[-1]})")
        axis.set_xlabel("epoch")
        axis.set_ylabel("WER")
        axis.set_title("sealed test WER (never used for selection)")
        axis.legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(plots / "sealed_test_wer.png", dpi=100)
        plt.close(figure)
        written.append(str(plots / "sealed_test_wer.png"))
        if plot_signer_curves(plt, sealed, "sealed_test_wer_by_signer", "sealed test WER per signer", plots / "sealed_test_wer_by_signer.png"):
            written.append(str(plots / "sealed_test_wer_by_signer.png"))
    return written
