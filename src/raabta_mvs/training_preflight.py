"""Preflight checks on the REAL configuration and data before a full training run.

Pipeline position: notebooks/validation_before_mvs/validate_training_pipeline.ipynb and scripts/preflight_training.py, run before Save &
Run All of a training notebook. Each check records PASS, WARN or FAIL with details; a failing check does not hide the
others (unless a later check depends on its output). Nothing here writes into the experiment folder that training
will use: outputs go to <output_folder> (default <output_root>/<experiment>_preflight).

Checks: environment and GPU; manifest and split integrity (leakage); data readiness and exclusions; vocabulary and
out-of-vocabulary validation glosses; CTC feasibility after the temporal strides; feature dimension; standardisation
statistics; one real batch (shapes, padding mask, flattened targets without blanks); model forward (finite
log-probabilities, output lengths), parameter count; backward + optimizer step; padding invariance in evaluation mode;
a short overfit on a few real training clips; checkpoint save -> load -> identical outputs; throughput, peak GPU memory
and an epoch-time estimate against the session budget; sentence bank ambiguity and coverage.
"""

from __future__ import annotations

import json
import math
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from raabta_mvs.batch_collation import collate_batch
from raabta_mvs.checkpointing import load_checkpoint, save_checkpoint
from raabta_mvs.ctc_decoding import greedy_decode
from raabta_mvs.ctc_decoding import greedy_decode
from raabta_mvs.dataset import MVSDataset, fit_standardizer
from raabta_mvs.experiment_pipeline import (MinimumInputFrames, build_data_loader, build_sentence_bank, check_ctc_feasibility,
                                            prepare_experiment_data, set_seeds)
from raabta_mvs.model import RaabtaMVS, count_trainable_parameters
from raabta_mvs.training import TrainingPhase, build_optimizer, compute_ctc_loss, select_device, select_mixed_precision
from raabta_mvs.vocabulary import BLANK_INDEX, build_vocabulary, measure_out_of_vocabulary


class PreflightReport:
    def __init__(self):
        self.checks = []

    def record(self, name: str, status: str, details) -> None:
        self.checks.append({"check": name, "status": status, "details": details})
        print(f"[{status}] {name}: {json.dumps(details, default=str)[:400]}")

    @property
    def passed(self) -> bool:
        return all(check["status"] != "FAIL" for check in self.checks)

    def describe(self) -> dict:
        return {"passed": self.passed, "counts": {status: sum(c["status"] == status for c in self.checks) for status in ("PASS", "WARN", "FAIL")},
                "checks": self.checks}


def run_check(report: PreflightReport, name: str, function):
    try:
        status, details, value = function()
        report.record(name, status, details)
        return value
    except Exception as error:  # noqa: BLE001 - a preflight records every failure and continues where it can
        report.record(name, "FAIL", {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-1500:]})
        return None


def run_preflight(configuration: dict, output_folder: str | Path, overfit_clips: int = 8, overfit_steps: int = 60,
                  session_budget_hours: float = 11.5) -> dict:
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    report = PreflightReport()
    set_seeds(configuration["experiment"]["seed"], configuration["experiment"]["deterministic"])

    def environment():
        device = select_device(configuration["training"]["device"])
        details = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "device": str(device),
                   "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            details.update(gpu=torch.cuda.get_device_name(0), gpu_memory_free_gb=round(free / 1e9, 2), gpu_memory_total_gb=round(total / 1e9, 2),
                           bf16_supported=torch.cuda.is_bf16_supported(),
                           autocast=str(select_mixed_precision(configuration["training"]["mixed_precision"], device)))
        return ("PASS" if device.type == "cuda" else "WARN"), details, device

    device = run_check(report, "environment and accelerator", environment) or torch.device("cpu")
    data = run_check(report, "manifest, split and data readiness", lambda: (
        lambda d: ("PASS" if d.summary["training_clips"] and d.summary["validation_clips"] else "FAIL", d.summary, d))(prepare_experiment_data(configuration, ("train", "validation"))))
    if data is None:
        return finish(report, output_folder)

    def vocabulary_check():
        vocabulary = build_vocabulary(configuration["data"]["dataset_name"], [e["gloss_sequence"] for e in data.training_entries])
        oov = measure_out_of_vocabulary(vocabulary, [e["gloss_sequence"] for e in data.validation_entries])
        return ("WARN" if oov["out_of_vocabulary_glosses"] else "PASS"), {"size_including_blank": vocabulary.size_including_blank,
                                                                         "validation_out_of_vocabulary": oov}, vocabulary

    vocabulary = run_check(report, "vocabulary (training annotations only)", vocabulary_check)
    if vocabulary is None:
        return finish(report, output_folder)
    model_configuration = configuration["model"]
    minimum = MinimumInputFrames(model_configuration["temporal_kernel_sizes"], model_configuration["temporal_strides"])

    def feasibility():
        feasible, details = check_ctc_feasibility(data.training_entries, vocabulary, minimum, configuration["data"]["maximum_invalid_alignment_fraction"])
        return ("WARN" if details["infeasible"] else "PASS"), details, feasible

    training_entries = run_check(report, "CTC alignment feasibility after temporal strides", feasibility) or data.training_entries
    standardizer = run_check(report, "standardisation statistics (training clips only)", lambda: (
        lambda s: ("PASS" if np.isfinite(s.mean).all() and np.isfinite(s.standard_deviation).all() else "FAIL",
                   {"dimension": data.schema.dimension, "expected_dimension": data.schema.dimension, "feature_schema": data.schema.name,
                    "columns_without_valid_values": int(((s.count == 0) & ~data.schema.binary_columns()).sum())}, s))(
        fit_standardizer(training_entries[:500], data.store, data.schema, configuration["standardization"])))
    if standardizer is None:
        return finish(report, output_folder)
    augmentation = configuration["augmentation"] if configuration["augmentation"]["enabled"] else None
    train_dataset = MVSDataset(training_entries, data.store, data.schema, standardizer, vocabulary, augmentation, configuration["experiment"]["seed"], minimum)
    loader, _ = build_data_loader(train_dataset, configuration["data"]["batch_size"], True, configuration, device)

    def batch_check():
        batch = next(iter(loader))
        details = {"features": list(batch["features"].shape), "input_lengths": batch["input_lengths"].tolist(),
                   "padding_positions": int(batch["padding_mask"].sum()), "target_lengths": batch["target_lengths"].tolist(),
                   "targets_contain_blank": bool((batch["flattened_ctc_targets"] == BLANK_INDEX).any()),
                   "features_finite": bool(torch.isfinite(batch["features"]).all())}
        ok = (batch["features"].shape[2] == data.schema.dimension and not details["targets_contain_blank"] and details["features_finite"]
              and int(batch["target_lengths"].sum()) == batch["flattened_ctc_targets"].numel())
        return ("PASS" if ok else "FAIL"), details, batch

    batch = run_check(report, "real batch collation", batch_check)
    def build_model():
        return RaabtaMVS(data.schema.dimension, vocabulary.size_including_blank, model_configuration, data.schema.describe()).to(device)

    model = run_check(report, "model configuration and feature schema", lambda: (
        "PASS", {"spatial_encoder": model_configuration["spatial_encoder"]}, build_model()))
    def build_model():
        return RaabtaMVS(data.schema.dimension, vocabulary.size_including_blank, model_configuration, data.schema.describe()).to(device)

    model = run_check(report, "model configuration and feature schema", lambda: (
        "PASS", {"spatial_encoder": model_configuration["spatial_encoder"]}, build_model()))
    autocast_dtype, use_scaler = select_mixed_precision(configuration["training"]["mixed_precision"], device)
    if batch is None or model is None:
    if batch is None or model is None:
        return finish(report, output_folder)

    def forward_backward():
        model.train()
        features, lengths = batch["features"].to(device), batch["input_lengths"].to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            log_probabilities, output_lengths = model(features, lengths)
        loss, valid, invalid = compute_ctc_loss(log_probabilities, output_lengths, batch)
        optimizer = build_optimizer(model, TrainingPhase("gradient_check", 1, 1e-4, 1e-4, 0.0, 1.0, 1, None), configuration["training"])
        scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        optimizer = build_optimizer(model, TrainingPhase("gradient_check", 1, 1e-4, 1e-4, 0.0, 1.0, 1, None), configuration["training"])
        scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        seconds = time.perf_counter() - started
        expected = model.compute_output_lengths(lengths)
        details = {"log_probabilities": list(log_probabilities.shape), "finite": bool(torch.isfinite(log_probabilities).all()),
                   "output_lengths_match_formula": bool(torch.equal(expected, output_lengths)), "loss": float(loss.detach()), "invalid_alignments": invalid,
                   "gradient_norm": float(norm), "trainable_parameters": count_trainable_parameters(model), "seconds_per_batch": round(seconds, 4),
                   "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else None}
        if torch.isfinite(norm):
            scaler.step(optimizer)
        scaler.update()
        if torch.isfinite(norm):
            scaler.step(optimizer)
        scaler.update()
        model.zero_grad(set_to_none=True)
        ok = details["finite"] and details["output_lengths_match_formula"] and math.isfinite(details["loss"]) and math.isfinite(details["gradient_norm"])
        return ("PASS" if ok and valid > 0 and invalid == 0 else "FAIL"), details, details
        return ("PASS" if ok and valid > 0 and invalid == 0 else "FAIL"), details, details

    forward = run_check(report, "model forward, CTC loss and backward", forward_backward)

    def padding_invariance():
        model.eval()
        sample = train_dataset[0]
        single = collate_batch([sample])
        padded = collate_batch([sample, max((train_dataset[i] for i in range(min(8, len(train_dataset)))), key=lambda s: s["features"].shape[0])])
        with torch.no_grad():
            alone, length_alone = model(single["features"].to(device), single["input_lengths"].to(device))
            together, lengths = model(padded["features"].to(device), padded["input_lengths"].to(device))
        steps = int(length_alone[0])
        difference = float((alone[:steps, 0] - together[:steps, 0]).abs().max())
        return ("PASS" if difference < 1e-4 else "FAIL"), {"maximum_difference": difference, "steps_compared": steps}, None

    run_check(report, "padding invariance (evaluation mode)", padding_invariance)

    def overfit():
        subset = MVSDataset(training_entries[:overfit_clips], data.store, data.schema, standardizer, vocabulary, None, configuration["experiment"]["seed"])
        tiny = collate_batch([subset[i] for i in range(len(subset))])
        test_model = build_model()
        test_model = build_model()
        optimizer = build_optimizer(test_model, TrainingPhase("overfit", 1, 1e-3, 1e-3, 0.0, 1.0, 1, None), configuration["training"])
        losses = []
        test_model.train()
        for _ in range(overfit_steps):
            log_probabilities, output_lengths = test_model(tiny["features"].to(device), tiny["input_lengths"].to(device))
            loss, _, _ = compute_ctc_loss(log_probabilities, output_lengths, tiny)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(test_model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        test_model.eval()
        with torch.no_grad():
            probabilities, lengths = test_model(tiny["features"].to(device), tiny["input_lengths"].to(device))
        predictions = [vocabulary.decode(tokens) for tokens in greedy_decode(probabilities, lengths)]
        references = tiny["reference_gloss_sequences"]
        exact_matches = sum(prediction == list(reference) for prediction, reference in zip(predictions, references))
        if not all(math.isfinite(loss) for loss in losses) or losses[0] <= 0:
            return "FAIL", {"reason": "overfit loss is nonfinite or starts at zero", "losses": losses}, None
        reduction = 1 - losses[-1] / losses[0]
        return ("PASS" if reduction > 0.5 and exact_matches else "WARN"), {"clips": len(subset), "steps": overfit_steps, "first_loss": round(losses[0], 4),
                                                         "last_loss": round(losses[-1], 4), "relative_reduction": round(reduction, 4),
                                                         "exact_matches": exact_matches, "decoded_glosses": predictions, "reference_glosses": references}, None

    run_check(report, "short overfit on real training clips", overfit)

    def checkpoint_round_trip():
        path = output_folder / "preflight_checkpoint.pt"
        optimizer = build_optimizer(model, TrainingPhase("check", 1, 1e-4, 1e-4, 0.0, 1.0, 1, None), configuration["training"])
        save_checkpoint(path, model, {"note": "preflight", "feature_schema": data.schema.describe()}, optimizer=optimizer, epoch=1, global_step=1)
        loaded = load_checkpoint(path, device)
        copy = build_model()
        copy = build_model()
        copy.load_state_dict(loaded["model_state_dict"])
        model.eval()
        copy.eval()
        with torch.no_grad():
            first = model(batch["features"].to(device), batch["input_lengths"].to(device))[0]
            second = copy(batch["features"].to(device), batch["input_lengths"].to(device))[0]
        path.unlink()
        identical = bool(torch.equal(first, second))
        return ("PASS" if identical and "optimizer_state_dict" in loaded else "FAIL"), {"identical_outputs": identical, "weights_only_load": True}, None

    run_check(report, "checkpoint save -> safe load -> identical outputs", checkpoint_round_trip)

    def throughput():
        if not forward:
            return "WARN", {"reason": "forward check failed"}, None
        batches = math.ceil(len(training_entries) / configuration["data"]["batch_size"])
        seconds = forward["seconds_per_batch"] * 3 * batches   # forward+backward measured once; x3 margin for data loading and validation
        hours = seconds * configuration["training"]["maximum_epochs"] / 3600
        details = {"training_batches_per_epoch": batches, "estimated_epoch_minutes": round(seconds / 60, 1),
                   "estimated_hours_for_maximum_epochs": round(hours, 2), "session_budget_hours": session_budget_hours,
                   "note": "rough estimate from one batch; real epochs are logged in training_history.csv"}
        return ("PASS" if hours <= session_budget_hours else "WARN"), details, None

    run_check(report, "runtime estimate against the session budget", throughput)

    def sentence_bank_check():
        bank, entries, source = build_sentence_bank(configuration, data, vocabulary)
        if bank is None:
            return "WARN", {"reason": source}, None
        description = bank.describe()
        status = "WARN" if description["indistinguishable_gloss_sequences"] or description["candidates_with_out_of_vocabulary_glosses"] else "PASS"
        return status, dict(description, source=source), None

    run_check(report, "sentence bank", sentence_bank_check)
    return finish(report, output_folder)


def finish(report: PreflightReport, output_folder: Path) -> dict:
    result = report.describe()
    (output_folder / "preflight_report.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    lines = ["# Training preflight report", "", f"Overall: {'PASSED' if result['passed'] else 'FAILED'} {result['counts']}", "",
             "| check | status |", "| --- | --- |"] + [f"| {c['check']} | {c['status']} |" for c in report.checks]
    (output_folder / "preflight_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
