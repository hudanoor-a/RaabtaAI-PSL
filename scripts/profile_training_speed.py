"""Measure where a PSL training epoch's time goes (real fold data, real model) and time speed variants.

Run on a Kaggle GPU with the repository attached as a dataset, the PSL poses and the saved PSL prep output.
Each variant trains a fresh, identically seeded model for whole epochs with the production `train_one_epoch`
and times the production `evaluate_loader`. GPU use (nvidia-smi) and CPU use (all cores) are sampled every 0.5 s.
Results: printed as JSON lines ("RESULT ...") and written to <output>/speed_profile.json.

Local check on CPU (tiny):  python scripts/profile_training_speed.py --smoke --manifest M --split S --bank B
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPOSITORY / "src"), str(REPOSITORY / "scripts")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from raabta_mvs.configuration import apply_overrides, load_training_configuration  # noqa: E402
from raabta_mvs.ctc_decoding import greedy_decode  # noqa: E402
from raabta_mvs.dataset import MVSDataset, fit_standardizer  # noqa: E402
from raabta_mvs.experiment_pipeline import (MinimumInputFrames, build_data_loader, build_sentence_bank,  # noqa: E402
                                            check_ctc_feasibility, prepare_experiment_data)
from raabta_mvs.model import RaabtaMVS  # noqa: E402
from raabta_mvs.training import (TrainingContext, build_optimizer, compute_ctc_loss, create_gradient_scaler,  # noqa: E402
                                 evaluate_loader, select_mixed_precision, train_one_epoch)
from raabta_mvs.transfer_learning import build_scratch_phases  # noqa: E402
from raabta_mvs.vocabulary import build_vocabulary  # noqa: E402

RESULTS: dict = {"variants": [], "notes": []}


def emit(kind: str, payload: dict) -> None:
    print("RESULT", kind, json.dumps(payload, default=str), flush=True)


class Monitor(threading.Thread):
    """GPU utilisation / memory (nvidia-smi) and whole-machine CPU use, every `interval` seconds."""

    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval, self.samples, self.running = interval, [], True
        self.has_gpu = torch.cuda.is_available()

    def cpu_times(self):
        with open("/proc/stat") as handle:
            values = [int(v) for v in handle.readline().split()[1:]]
        return sum(values), values[3] + values[4]

    def run(self):
        total, idle = self.cpu_times()
        while self.running:
            time.sleep(self.interval)
            gpu, memory = math.nan, math.nan
            if self.has_gpu:
                try:
                    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                                         capture_output=True, text=True, timeout=5).stdout.strip().split(",")
                    gpu, memory = float(out[0]), float(out[1])
                except Exception:
                    pass
            new_total, new_idle = self.cpu_times()
            busy = 1 - (new_idle - idle) / max(new_total - total, 1)
            total, idle = new_total, new_idle
            self.samples.append((time.time(), gpu, memory, busy * (os.cpu_count() or 1)))

    def window(self, start: float, end: float) -> dict:
        rows = [s for s in self.samples if start <= s[0] <= end]
        if not rows:
            return {}
        array = np.array([r[1:] for r in rows], dtype=float)
        return {"gpu_utilisation_percent": round(float(np.nanmean(array[:, 0])), 1),
                "gpu_memory_used_mb_max": round(float(np.nanmax(array[:, 1])), 0) if not np.all(np.isnan(array[:, 1])) else None,
                "cpu_cores_busy": round(float(np.mean(array[:, 2])), 2), "samples": len(rows)}


MONITOR = Monitor()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def set_determinism(deterministic: bool, benchmark: bool) -> None:
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


class Bundle:
    """Everything a variant needs that does not depend on the variant (data, vocabulary, statistics, bank)."""

    def __init__(self, configuration: dict, device: torch.device):
        started = time.time()
        self.data = prepare_experiment_data(configuration, ("train", "validation"))
        self.prepare_seconds = time.time() - started
        self.vocabulary = build_vocabulary(configuration["data"]["dataset_name"], [e["gloss_sequence"] for e in self.data.training_entries])
        model = configuration["model"]
        self.minimum = MinimumInputFrames(model["temporal_kernel_sizes"], model["temporal_strides"])
        self.training_entries, _ = check_ctc_feasibility(self.data.training_entries, self.vocabulary, self.minimum,
                                                         configuration["data"]["maximum_invalid_alignment_fraction"])
        started = time.time()
        self.standardizer = fit_standardizer(self.training_entries, self.data.store, self.data.schema, configuration["standardization"])
        self.standardizer_seconds = time.time() - started
        self.bank, _, _ = build_sentence_bank(configuration, self.data, self.vocabulary)
        self.device = device

    def preload(self, enabled: bool) -> float:
        """Switch the store's RAM copy on (filled now, in this process, before workers start) or off. Seconds spent."""
        store = self.data.store
        if not enabled:
            store.keep_in_memory, store.memory = False, {}
            return 0.0
        if store.keep_in_memory and store.memory:
            return 0.0
        store.keep_in_memory, store.memory = True, {}
        started = time.time()
        for entry in self.training_entries + self.data.validation_entries:
            store.prepare(entry)
        return time.time() - started

    def loaders(self, configuration: dict):
        data, seed = configuration["data"], configuration["experiment"]["seed"]
        augmentation = configuration["augmentation"] if configuration["augmentation"]["enabled"] else None
        train = MVSDataset(self.training_entries, self.data.store, self.data.schema, self.standardizer, self.vocabulary, augmentation, seed, self.minimum)
        validation = MVSDataset(self.data.validation_entries, self.data.store, self.data.schema, self.standardizer, self.vocabulary, None, seed)
        subset = sorted(self.training_entries, key=lambda e: e["clip_id"])[:data["training_wer_subset_size"]]
        training_wer = MVSDataset(subset, self.data.store, self.data.schema, self.standardizer, self.vocabulary, None, seed)
        train_loader, train_sampler = build_data_loader(train, data["batch_size"], True, configuration, self.device)
        validation_loader, _ = build_data_loader(validation, data["validation_batch_size"], False, configuration, self.device)
        training_wer_loader, _ = build_data_loader(training_wer, data["validation_batch_size"], False, configuration, self.device)
        return train, train_loader, train_sampler, validation_loader, training_wer_loader

    def model(self, configuration: dict) -> RaabtaMVS:
        torch.manual_seed(configuration["experiment"]["seed"])
        return RaabtaMVS(self.data.schema.dimension, self.vocabulary.size_including_blank, configuration["model"],
                         self.data.schema.describe()).to(self.device)


def configure(base: dict, overrides: list[str]) -> dict:
    configuration = copy.deepcopy(base)
    for key, value in apply_overrides({}, overrides).items():
        for inner, item in value.items():
            configuration[key][inner] = item
    return configuration


def instrumented_steps(context: TrainingContext, optimizer, scaler, autocast_dtype, phase, steps: int) -> dict:
    """Per-step split with a GPU sync between parts: loader wait, host->GPU copy, model forward, CTC loss, backward, optimizer."""
    model, device = context.model, context.device
    model.train()
    parts = {name: [] for name in ("loader_wait", "to_gpu", "forward", "ctc_loss", "backward", "optimizer")}
    iterator = iter(context.train_loader)
    for _ in range(steps):
        t0 = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            break
        t1 = time.perf_counter()
        features, lengths = batch["features"].to(device, non_blocking=True), batch["input_lengths"].to(device)
        sync()
        t2 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            log_probabilities, output_lengths = model(features, lengths)
        sync()
        t3 = time.perf_counter()
        loss, _, _ = compute_ctc_loss(log_probabilities, output_lengths, batch)
        sync()
        t4 = time.perf_counter()
        scaler.scale(loss).backward()
        sync()
        t5 = time.perf_counter()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], phase.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        float(loss.detach())
        sync()
        t6 = time.perf_counter()
        for name, value in zip(parts, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
            parts[name].append(value)
    del iterator
    count = len(parts["forward"])
    summary = {f"{name}_ms_per_step": round(1000 * float(np.mean(values[3:] or values)), 2) for name, values in parts.items()}
    summary["steps"] = count
    summary["total_ms_per_step"] = round(sum(v for k, v in summary.items() if k.endswith("_ms_per_step")), 2)
    return summary


def loader_only(loader, batches: int) -> dict:
    started = time.perf_counter()
    first = None
    count = 0
    for batch in loader:
        count += 1
        if first is None:
            first = time.perf_counter() - started
        if count >= batches:
            break
    total = time.perf_counter() - started
    return {"batches": count, "first_batch_seconds": round(first or 0, 3), "ms_per_batch_after_first": round(1000 * (total - (first or 0)) / max(count - 1, 1), 2)}


def time_evaluation(context: TrainingContext, autocast_dtype) -> dict:
    out = {}
    for name, loader, bank in (("validation_with_sentence_bank", context.validation_loader, context.sentence_bank),
                               ("validation_without_sentence_bank", context.validation_loader, None),
                               ("training_wer_subset", context.training_wer_loader, None)):
        sync()
        started = time.time()
        result = evaluate_loader(context.model, loader, context.vocabulary, bank, context.device, autocast_dtype)
        sync()
        out[f"{name}_seconds"] = round(time.time() - started, 2)
        out[f"{name}_wer"] = result["word_error_rate"]
        if bank is not None:
            out["validation_sentence_accuracy"] = result["sentence_accuracy"]
        out.update({f"{name}_{k}": v for k, v in MONITOR.window(started, time.time()).items() if k != "samples"})
    started = time.time()
    loader_only(context.validation_loader, 10**9)
    out["validation_loader_only_seconds"] = round(time.time() - started, 2)
    return out


def compare_sentence_scoring(context: TrainingContext, autocast_dtype, batches: int) -> dict:
    """Per-clip SentenceBank.score (current) vs batched score_batch: time and identical results."""
    model, bank = context.model, context.sentence_bank
    if bank is None:
        return {"skipped": "no sentence bank"}
    model.eval()
    collected = []
    with torch.no_grad():
        for index, batch in enumerate(context.validation_loader):
            if index >= batches:
                break
            with torch.autocast(device_type=context.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                log_probabilities, output_lengths = model(batch["features"].to(context.device), batch["input_lengths"].to(context.device))
            collected.append((log_probabilities, output_lengths))
    sync()
    started = time.time()
    single = [[bank.score(lp[:, i].cpu(), int(ol[i])) for i in range(lp.size(1))] for lp, ol in collected]
    single_seconds = time.time() - started
    started = time.time()
    batched = [bank.score_batch(lp, ol) for lp, ol in collected]
    batched_seconds = time.time() - started
    clips = sum(len(b) for b in single)
    same_top = sum(a[0]["sentence_id"] == b[0]["sentence_id"] for x, y in zip(single, batched) for a, b in zip(x, y))
    differences = [abs(ra["log_probability"] - rb["log_probability"]) for x, y in zip(single, batched) for a, b in zip(x, y)
                   for ra, rb in zip(a, b) if math.isfinite(ra["log_probability"]) and math.isfinite(rb["log_probability"])]
    identical = all([(r["sentence_id"], r["log_probability"]) for r in a] == [(r["sentence_id"], r["log_probability"]) for r in b]
                    for x, y in zip(single, batched) for a, b in zip(x, y))
    return {"clips": clips, "per_clip_seconds": round(single_seconds, 3), "batched_seconds": round(batched_seconds, 3),
            "per_clip_ms_per_clip": round(1000 * single_seconds / max(clips, 1), 3),
            "batched_ms_per_clip": round(1000 * batched_seconds / max(clips, 1), 3),
            "same_best_sentence": same_top, "rankings_bitwise_identical": identical,
            "max_abs_score_difference": max(differences) if differences else 0.0}


def module_breakdown(bundle: Bundle, configuration: dict, autocast_dtype, batches: list, encoder: str) -> dict:
    """Forward+backward time of the whole model with a given spatial encoder on the same cached GPU batches."""
    configuration = configure(configuration, [f"model.spatial_encoder={encoder}"])
    model = bundle.model(configuration)
    model.train()
    scaler = create_gradient_scaler(autocast_dtype == torch.float16)
    times = []
    for index, (features, lengths, batch) in enumerate(batches):
        sync()
        started = time.perf_counter()
        with torch.autocast(device_type=bundle.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            log_probabilities, output_lengths = model(features, lengths)
        loss, _, _ = compute_ctc_loss(log_probabilities, output_lengths, batch)
        scaler.scale(loss).backward()
        model.zero_grad(set_to_none=True)
        sync()
        if index >= 3:
            times.append(time.perf_counter() - started)
    return {"spatial_encoder": encoder, "dtype": str(autocast_dtype), "forward_backward_ms_per_batch": round(1000 * float(np.mean(times)), 2)}


def torch_profile(bundle: Bundle, configuration: dict, autocast_dtype, batches: list, label: str) -> str:
    from torch.profiler import ProfilerActivity, profile
    model = bundle.model(configuration)
    model.train()
    scaler = create_gradient_scaler(autocast_dtype == torch.float16)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    for features, lengths, batch in batches[:3]:   # warm-up
        with torch.autocast(device_type=bundle.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            lp, ol = model(features, lengths)
        scaler.scale(compute_ctc_loss(lp, ol, batch)[0]).backward()
        model.zero_grad(set_to_none=True)
    sync()
    with profile(activities=activities) as profiler:
        for features, lengths, batch in batches[3:15]:
            with torch.autocast(device_type=bundle.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                lp, ol = model(features, lengths)
            scaler.scale(compute_ctc_loss(lp, ol, batch)[0]).backward()
            model.zero_grad(set_to_none=True)
        sync()
    key = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
    table = profiler.key_averages().table(sort_by=key, row_limit=25, max_name_column_width=60)
    print(f"==== torch profiler {label} (12 steps, sorted by {key}) ====\n{table}", flush=True)
    return table


def run_variant(name: str, bundle: Bundle, base: dict, overrides: list[str], *, epochs: int = 1, deterministic: bool = True,
                benchmark: bool = False, preload: bool = False, instrument: int = 0, evaluation: bool = False,
                step_limit: int | None = None, note: str = "") -> dict:
    configuration = configure(base, overrides)
    set_determinism(deterministic, benchmark)
    preload_seconds = bundle.preload(preload)
    train, train_loader, train_sampler, validation_loader, training_wer_loader = bundle.loaders(configuration)
    model = bundle.model(configuration)
    phase = build_scratch_phases(configuration["training"])[0]
    optimizer = build_optimizer(model, phase, configuration["training"])
    autocast_dtype, use_scaler = select_mixed_precision(configuration["training"]["mixed_precision"], bundle.device)
    scaler = create_gradient_scaler(use_scaler)
    context = TrainingContext(model, train_loader, train, train_sampler, validation_loader, training_wer_loader, bundle.vocabulary,
                              bundle.bank, configuration, Path("/tmp/speed_profile_unused"), bundle.device, {})
    record = {"variant": name, "overrides": overrides, "deterministic": deterministic, "cudnn_benchmark": benchmark,
              "preload_prepared_sequences": preload, "preload_seconds": round(preload_seconds, 1), "autocast_dtype": str(autocast_dtype),
              "gradient_scaler": use_scaler, "batch_size": configuration["data"]["batch_size"], "steps_per_epoch": len(train_loader),
              "learning_rate": configuration["training"]["learning_rate"], "note": note, "epochs": []}
    if instrument:
        record["step_breakdown"] = instrumented_steps(context, optimizer, scaler, autocast_dtype, phase, instrument)
        emit("step_breakdown", {"variant": name, **record["step_breakdown"]})
        model = bundle.model(configuration)        # fresh weights and optimizer for the timed epochs
        context.model = model
        optimizer = build_optimizer(model, phase, configuration["training"])
        scaler = create_gradient_scaler(use_scaler)
    global_step = 0
    for epoch in range(epochs):
        train.set_epoch(epoch)
        train_sampler.set_epoch(epoch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if step_limit:
            context.train_loader = LimitedLoader(train_loader, step_limit)
        sync()
        started = time.time()
        result, global_step = train_one_epoch(context, optimizer, scaler, autocast_dtype, phase, global_step)
        sync()
        seconds = time.time() - started
        steps = min(step_limit or len(train_loader), len(train_loader))
        row = {"epoch": epoch + 1, "train_seconds": round(seconds, 2), "steps": steps, "ms_per_step": round(1000 * seconds / steps, 1),
               "projected_full_epoch_train_seconds": round(seconds / steps * len(train_loader), 1),
               "training_ctc_loss": round(result["training_ctc_loss"], 4), "skipped_optimizer_steps": result["skipped_optimizer_steps"],
               "nonfinite_loss_batches": result["nonfinite_loss_batches"],
               "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
               **MONITOR.window(started, time.time())}
        record["epochs"].append(row)
        emit("epoch", {"variant": name, **row})
    if evaluation:
        record["evaluation"] = time_evaluation(context, autocast_dtype)
        emit("evaluation", {"variant": name, **record["evaluation"]})
    RESULTS["variants"].append(record)
    del context, train_loader, validation_loader, training_wer_loader, model, optimizer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return record


class LimitedLoader:
    def __init__(self, loader, steps):
        self.loader, self.steps = loader, steps

    def __len__(self):
        return min(self.steps, len(self.loader))

    def __iter__(self):
        for index, batch in enumerate(self.loader):
            if index >= self.steps:
                break
            yield batch


def guarded(label: str, function, *arguments, **keywords):
    try:
        return function(*arguments, **keywords)
    except Exception as error:   # one failing measurement must not lose the others
        message = f"{label} failed: {type(error).__name__}: {error}"
        print(message, traceback.format_exc(), sep="\n", flush=True)
        RESULTS["notes"].append(message)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest")
    parser.add_argument("--split")
    parser.add_argument("--bank")
    parser.add_argument("--cache-folder", default="/kaggle/working/raabta_mvs/cache")
    parser.add_argument("--output", default="/kaggle/working")
    parser.add_argument("--smoke", action="store_true", help="tiny CPU check of this script")
    parser.add_argument("--override", action="append", default=[], help="extra section.key=value (repeatable)")
    parsed = parser.parse_args()
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout, force=True)
    if not parsed.manifest:
        from psl_baseline_inputs import discover_prepared_psl_inputs, restore_psl_archive_if_needed
        parsed.manifest, parsed.split, parsed.bank = discover_prepared_psl_inputs()
        restore_psl_archive_if_needed(parsed.manifest)
    overrides = [f"data.manifest_path={parsed.manifest}", f"data.split_manifest_path={parsed.split}", f"data.sentence_bank_path={parsed.bank}",
                 "data.fold_index=0", f"data.cache_folder={parsed.cache_folder}", "model.spatial_encoder=ctr_gcn_stja",
                 "experiment.output_root=/tmp/speed_profile_unused"]
    overrides += parsed.override
    if parsed.smoke:
        overrides += ["data.clip_limit_per_partition=24", "data.num_workers=0", "data.batch_size=4", "data.validation_batch_size=4",
                      "training.device=cpu", "data.training_wer_subset_size=8"]
    base = load_training_configuration(REPOSITORY / "configs" / "mvs_training.yaml", overrides)
    device = torch.device("cuda" if torch.cuda.is_available() and not parsed.smoke else "cpu")
    environment = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "cpu_count": os.cpu_count(),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "gpu_count": torch.cuda.device_count(),
                   "compute_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
                   "is_bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None,
                   "auto_mixed_precision_selects": str(select_mixed_precision("auto", device)[0])}
    try:
        environment["is_bf16_supported_native"] = torch.cuda.is_bf16_supported(including_emulation=False) if torch.cuda.is_available() else None
    except TypeError:
        pass
    RESULTS["environment"] = environment
    emit("environment", environment)
    MONITOR.start()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)
    started = time.time()
    bundle = Bundle(base, device)
    RESULTS["startup"] = {"prepare_experiment_data_seconds": round(bundle.prepare_seconds, 1),
                          "fit_standardizer_seconds": round(bundle.standardizer_seconds, 1),
                          "training_clips": len(bundle.training_entries), "validation_clips": len(bundle.data.validation_entries),
                          "training_frames": int(sum(e["prepared_frames"] for e in bundle.training_entries)),
                          "cache_files": len(list(Path(bundle.data.store.cache_folder).glob("*.npz"))) if bundle.data.store.cache_folder else None,
                          **MONITOR.window(started, time.time())}
    emit("startup", RESULTS["startup"])

    # 1. data loading alone (no GPU work): can the CPU feed the GPU?
    loader_results = []
    for workers, preload, persistent in ((0, False, False), (2, False, False), (4, False, False), (2, True, False), (4, True, True)):
        if parsed.smoke and workers:
            continue
        configuration = configure(base, [f"data.num_workers={workers}", f"data.persistent_workers={str(persistent).lower()}"]
                                  + (["data.prefetch_factor=4"] if workers else []))
        bundle.preload(preload)
        _, train_loader, _, _, _ = bundle.loaders(configuration)
        started = time.time()
        row = guarded("loader", loader_only, train_loader, 8 if parsed.smoke else 120)
        if row:
            row.update(workers=workers, preload_prepared_sequences=preload, persistent_workers=persistent, **MONITOR.window(started, time.time()))
            loader_results.append(row)
            emit("loader_only", row)
        del train_loader
    RESULTS["loader_only"] = loader_results
    bundle.preload(False)

    # 2. cached GPU batches for model-level measurements
    configuration = configure(base, ["data.num_workers=0"])
    _, train_loader, train_sampler, _, _ = bundle.loaders(configuration)
    batches = []
    for index, batch in enumerate(train_loader):
        if index >= (6 if parsed.smoke else 30):
            break
        batches.append((batch["features"].to(device), batch["input_lengths"].to(device), batch))
    del train_loader
    dtypes = [None] if device.type == "cpu" else [torch.bfloat16, torch.float16, None]
    RESULTS["module_breakdown"] = []
    for deterministic in (True, False):
        set_determinism(deterministic, False)
        for dtype in dtypes:
            for encoder in ("linear_projection", "ctr_gcn", "ctr_gcn_stja"):
                row = guarded("module", module_breakdown, bundle, base, dtype, batches, encoder)
                if row:
                    row["deterministic"] = deterministic
                    RESULTS["module_breakdown"].append(row)
                    emit("module", row)
    set_determinism(True, False)
    for dtype in dtypes:
        guarded("profile", torch_profile, bundle, base, dtype, batches, f"deterministic {dtype}")
    set_determinism(False, False)
    if device.type == "cuda":
        guarded("profile", torch_profile, bundle, base, torch.float16, batches, "not deterministic fp16")
    del batches

    # 3. whole-epoch variants (production train_one_epoch), fresh identically seeded model each
    epochs = 1
    limit = 6 if parsed.smoke else None
    plan = [
        ("A_baseline_team_settings", [], dict(deterministic=True, instrument=4 if parsed.smoke else 120, evaluation=True)),
        ("B_fp16", ["training.mixed_precision=fp16"], dict(deterministic=True, instrument=4 if parsed.smoke else 120, evaluation=True)),
        ("C_fp32", ["training.mixed_precision=none"], dict(deterministic=True)),
        ("D_fp16_not_deterministic", ["training.mixed_precision=fp16"], dict(deterministic=False)),
        ("E_fp16_not_deterministic_benchmark", ["training.mixed_precision=fp16"], dict(deterministic=False, benchmark=True)),
        ("F_bf16_not_deterministic", [], dict(deterministic=False)),
        ("G_fp16_workers4_persistent", ["training.mixed_precision=fp16", "data.num_workers=4", "data.persistent_workers=true",
                                        "data.prefetch_factor=4"], dict(deterministic=True)),
        ("H_fp16_workers4_persistent_memory", ["training.mixed_precision=fp16", "data.num_workers=4", "data.persistent_workers=true",
                                               "data.prefetch_factor=4"], dict(deterministic=True, preload=True, evaluation=True, instrument=4 if parsed.smoke else 120)),
        ("I_fp16_workers4_memory_not_deterministic", ["training.mixed_precision=fp16", "data.num_workers=4", "data.persistent_workers=true",
                                                      "data.prefetch_factor=4"], dict(deterministic=False, preload=True)),
        ("J_batch32_lr_x1.41", ["training.mixed_precision=fp16", "data.num_workers=4", "data.persistent_workers=true", "data.prefetch_factor=4",
                                "data.batch_size=32", "data.validation_batch_size=32", f"training.learning_rate={0.0003 * 2 ** 0.5:.6f}"],
         dict(deterministic=True, preload=True, evaluation=True)),
        ("K_batch64_lr_x2", ["training.mixed_precision=fp16", "data.num_workers=4", "data.persistent_workers=true", "data.prefetch_factor=4",
                             "data.batch_size=64", "data.validation_batch_size=64", "training.learning_rate=0.0006"],
         dict(deterministic=True, preload=True)),
    ]
    if parsed.smoke:   # the CPU check keeps the main-process loader (num_workers 0 from the smoke overrides)
        plan = [(n, [x for x in o if not x.startswith(("data.persistent", "data.prefetch", "data.num_workers"))], k) for n, o, k in plan]
    for name, extra, options in plan:
        guarded(name, run_variant, name, bundle, base, extra, epochs=epochs, step_limit=limit, **options)
    # same settings, second epoch: are later epochs the same speed (persistent workers already started)?
    guarded("H2", run_variant, "H2_fp16_workers4_persistent_memory_2_epochs", bundle, base,
            ["training.mixed_precision=fp16", "data.num_workers=0" if parsed.smoke else "data.num_workers=4"]
            + ([] if parsed.smoke else ["data.persistent_workers=true", "data.prefetch_factor=4"]),
            epochs=2, preload=True, step_limit=limit)

    # 4. sentence-bank scoring: per clip (current) vs batched (same values?)
    configuration = configure(base, ["training.mixed_precision=fp16"])
    _, _, _, validation_loader, _ = bundle.loaders(configuration)
    model = bundle.model(configuration)
    context = TrainingContext(model, None, None, None, validation_loader, None, bundle.vocabulary, bundle.bank, configuration,
                              Path("/tmp"), device, {})
    RESULTS["sentence_scoring"] = guarded("sentence scoring", compare_sentence_scoring, context,
                                          select_mixed_precision("fp16", device)[0], 4 if parsed.smoke else 40)
    emit("sentence_scoring", RESULTS["sentence_scoring"] or {})

    MONITOR.running = False
    output = Path(parsed.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "speed_profile.json").write_text(json.dumps(RESULTS, indent=1, default=str), encoding="utf-8")
    print("WROTE", output / "speed_profile.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
