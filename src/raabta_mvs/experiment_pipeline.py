"""One experiment end to end: data -> vocabulary -> features -> model -> training phases -> artifacts.

Pipeline position: scripts/train_mvs.py and the training notebooks call `run_experiment`; scripts/preflight_training.py,
evaluate_mvs.py and inference reuse `prepare_experiment_data`, `build_data_loader` and `MinimumInputFrames`.

Experiment folder (<output_root>/<experiment name>/): resolved_config.yaml, run_metadata.json, dataset_summary.json,
vocabulary.json, feature_schema.json, normalization_statistics.json, split_manifest.json, sentence_bank.jsonl,
checkpoints/{best,last}.pt, logs/training_history.{csv,jsonl}, evaluation/, plots/.

Data rules: training uses clips that are available, have a verified annotation, a quality tier in
data.allowed_training_quality_tiers, a reliable normalisation (unless disabled) and a length inside the policy;
validation uses every annotated clip of the validation signers (all tiers); an annotated validation clip that cannot
be prepared (unavailable, unreadable, length policy) is a failed input with an empty hypothesis, exactly as in
evaluation.py, so the WER that selects best.pt is the same metric that is reported on test. Every exclusion is counted
with its reason in dataset_summary.json. data.label_exclusion_list_path (configs/psl_label_exclusions.csv) removes
known wrong labels from TRAINING only; validation and test keep those clips and also report a "verified only" WER.
Train, validation and test signers are checked to be disjoint on the loaded clips themselves, not only in the split.
With training.sealed_test_monitoring the test partition is also prepared, so training.py can log a sealed per-epoch
test WER (never used for any decision). Before training, every training clip's CTC feasibility (output frames after
the temporal strides >= target length + repeats) is checked; above data.maximum_invalid_alignment_fraction the run
stops with remedies instead of silently dropping data.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from raabta_mvs.annotation_loading import load_sentence_bank
from raabta_mvs.batch_collation import LengthBucketBatchSampler, collate_batch
from raabta_mvs.checkpointing import compute_checkpoint_identity, load_checkpoint, transfer_encoder_weights
from raabta_mvs.configuration import save_configuration
from raabta_mvs.ctc_decoding import count_required_ctc_frames
from raabta_mvs.dataset import MVSDataset, PreparedSequenceStore, fit_standardizer
from raabta_mvs.dataset_manifest import check_extraction_version_consistency, compute_manifest_hash, load_manifest, remap_pose_paths
from raabta_mvs.dataset_splitting import load_split_manifest, select_fold
from raabta_mvs.feature_extraction import FeatureStandardizer, build_feature_schema
from raabta_mvs.label_exclusions import load_label_exclusions
from raabta_mvs.model import RaabtaMVS, count_trainable_parameters
from raabta_mvs.run_provenance import collect_run_provenance, compute_json_hash
from raabta_mvs.sentence_matching import SentenceBank
from raabta_mvs.training import TrainingContext, run_training, select_device
from raabta_mvs.transfer_learning import build_scratch_phases, build_transfer_phases, check_transfer_source
from raabta_mvs.vocabulary import GlossVocabulary, build_vocabulary, check_vocabulary_compatibility, measure_out_of_vocabulary

LOGGER = logging.getLogger("raabta_mvs")


class ExperimentDataError(ValueError):
    """The data cannot support the requested experiment (the reason and remedies are in the message)."""


class MinimumInputFrames:
    """Smallest input length whose output length (after the temporal strides) fits a CTC target. Picklable."""

    def __init__(self, kernel_sizes: list[int], strides: list[int]):
        self.kernel_sizes, self.strides = list(kernel_sizes), list(strides)

    def output_length(self, length: int) -> int:
        for kernel, stride in zip(self.kernel_sizes, self.strides):
            length = (length + 2 * (kernel // 2) - kernel) // stride + 1
        return length

    def __call__(self, targets: list[int]) -> int:
        required = count_required_ctc_frames(targets)
        length = required
        while self.output_length(length) < required:
            length += 1
        return length


@dataclass
class ExperimentData:
    partitions: dict              # partition -> list of manifest entries (all intended clips)
    ready: dict                   # partition -> entries ready for the model (with prepared_frames)
    training_entries: list
    validation_entries: list
    store: PreparedSequenceStore
    schema: object
    split_manifest: dict
    fold: dict
    manifest_hash: str
    summary: dict
    validation_failed_entries: list = field(default_factory=list)   # annotated validation clips that could not be prepared
    test_entries: list = field(default_factory=list)                # only when the test partition was requested
    test_failed_entries: list = field(default_factory=list)
    flagged_clip_ids: set = field(default_factory=set)              # validation/test clips on the label exclusion list


def check_disjoint_signers(partitions: dict, fold: dict) -> dict:
    """Signers of the LOADED clips per partition; raises if any signer is in two partitions or outside its fold group."""
    signers = {name: {entry["signer_id"] for entry in values} for name, values in partitions.items()}
    problems = []
    names = sorted(signers)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            shared = signers[first] & signers[second]
            if shared:
                problems.append(f"signers {sorted(shared)} in both {first} and {second}")
    for name, values in signers.items():
        outside = values - set(fold["signers"][name])
        if outside:
            problems.append(f"{name} clips from signers {sorted(outside)} that the fold does not assign to {name}")
    if problems:
        raise ExperimentDataError("signer leakage: " + "; ".join(problems))
    return {name: sorted(values) for name, values in signers.items()}


def collect_ready_partition(name: str, partitions: dict, ready: dict, reasons: dict) -> tuple[list, list]:
    """(verified ready entries, verified entries that could not be prepared = failed inputs) of an evaluation partition."""
    entries = [entry for entry in ready.get(name, []) if entry["annotation_status"] == "verified"]
    reasons.setdefault(name, Counter())["excluded:no_verified_annotation"] += len(ready.get(name, [])) - len(entries)
    ready_ids = {entry["clip_id"] for entry in ready.get(name, [])}
    failed = [entry for entry in partitions.get(name, []) if entry["clip_id"] not in ready_ids and entry.get("annotation_status") == "verified"]
    return entries, failed


def prepare_experiment_data(configuration: dict, partitions_needed: tuple = ("train", "validation", "test")) -> ExperimentData:
    data = configuration["data"]
    if not data["manifest_path"] or not data["split_manifest_path"]:
        raise ExperimentDataError("data.manifest_path and data.split_manifest_path are required (scripts/build_dataset_manifest.py, "
                                  "scripts/create_dataset_splits.py).")
    all_entries = load_manifest(data["manifest_path"])
    entries = remap_pose_paths([entry for entry in all_entries if entry["dataset_name"] == data["dataset_name"]], data["pose_path_remapping"])
    if not entries:
        raise ExperimentDataError(f"the manifest has no {data['dataset_name']} clips.")
    check_extraction_version_consistency(entries, data["allow_mixed_extraction_versions"])
    split = load_split_manifest(data["split_manifest_path"], entries)
    if split["dataset_name"] != data["dataset_name"]:
        raise ExperimentDataError(f"split manifest is for {split['dataset_name']}, not {data['dataset_name']}.")
    fold = select_fold(split, data["fold_index"])
    by_id = {entry["clip_id"]: entry for entry in entries}
    partitions = {name: [dict(by_id[clip]) for clip in fold["clips"][name]] for name in partitions_needed}
    if data["clip_limit_per_partition"]:
        partitions = {name: values[:int(data["clip_limit_per_partition"])] for name, values in partitions.items()}
    loaded_signers = check_disjoint_signers(partitions, fold)
    LOGGER.info("signers (checked disjoint): %s", loaded_signers)
    intended = {name: len(values) for name, values in partitions.items()}
    exclusions = load_label_exclusions(data["label_exclusion_list_path"])
    exclusion_report, flagged_clip_ids = None, set()
    if exclusions is not None:
        expected = [entry for entry in partitions.get("train", []) if exclusions.is_excluded(entry, training=True)]
        kept = [entry for entry in partitions.get("train", []) if not exclusions.is_excluded(entry, training=True)]
        if "train" in partitions:
            partitions["train"] = kept
        if len(kept) + len(expected) != intended.get("train", 0) or any(exclusions.is_excluded(entry, training=True) for entry in kept):
            raise ExperimentDataError("label exclusion list was not applied completely to the training clips.")
        flagged_clip_ids = {entry["clip_id"] for name in ("validation", "test") for entry in partitions.get(name, []) if exclusions.is_excluded(entry)}
        exclusion_report = dict(exclusions.describe(), training_clips_excluded=len(expected),
                                training_clips_excluded_by_signer=dict(Counter(str(e["signer_id"]) for e in expected)),
                                training_clips_excluded_by_reason=dict(Counter(r for e in expected for r in exclusions.reasons(e, training=True))),
                                flagged_evaluation_clips={name: sum(e["clip_id"] in flagged_clip_ids for e in partitions.get(name, []))
                                                          for name in ("validation", "test") if name in partitions})
        LOGGER.info("label exclusion list %s (%d rules): %d training clips excluded %s; flagged but kept for evaluation: %s",
                    exclusions.source, len(exclusions.rules), len(expected), exclusion_report["training_clips_excluded_by_signer"],
                    exclusion_report["flagged_evaluation_clips"])
    schema = build_feature_schema(data["feature_schema"])
    store = PreparedSequenceStore(dict(configuration["preprocessing"], joint_selection=schema.joint_selection,
                                       coordinate_dimensions=schema.coordinate_dimensions), data["cache_folder"], schema.use_recovered_hands,
                                  data["preload_prepared_sequences"])
    reasons: dict = {name: Counter() for name in partitions}
    if exclusion_report is not None and "train" in partitions:
        reasons["train"]["excluded:label_exclusion_list"] = exclusion_report["training_clips_excluded"]
    ready: dict = {name: [] for name in partitions}
    time_bases = Counter()
    for name, values in partitions.items():
        for entry in values:
            sequence, information = store.prepare(entry) if entry["status"] == "available" else (None, {"status": entry["status"]})
            if sequence is None:
                reasons[name][f"not_ready:{information['status']}"] += 1
                continue
            entry["prepared_frames"] = sequence.frame_count
            entry["normalization_reliable"] = sequence.normalization_reliable
            time_bases[information.get("time_base", "unknown").split(";")[0]] += 1
            ready[name].append(entry)
    training_entries = []
    for entry in ready.get("train", []):
        if entry["annotation_status"] != "verified":
            reasons["train"]["excluded:no_verified_annotation"] += 1
        elif entry.get("quality_tier") not in data["allowed_training_quality_tiers"]:
            reasons["train"][f"excluded:quality_tier_{entry.get('quality_tier')}"] += 1
        elif data["exclude_unreliable_normalization"] and not entry["normalization_reliable"]:
            reasons["train"]["excluded:unreliable_normalization"] += 1
        else:
            training_entries.append(entry)
    validation_entries, validation_failed_entries = collect_ready_partition("validation", partitions, ready, reasons)
    test_entries, test_failed_entries = collect_ready_partition("test", partitions, ready, reasons) if "test" in partitions else ([], [])
    if not training_entries:
        raise ExperimentDataError(f"no usable training clips: {dict(reasons['train'])}")
    summary = {"dataset_name": data["dataset_name"], "fold_index": data["fold_index"], "split_protocol": split["protocol"],
               "split_hash": split["split_hash"], "manifest_hash": compute_manifest_hash(entries),
               "intended_clips": intended,
               "ready_clips": {name: len(values) for name, values in ready.items()},
               "training_clips": len(training_entries), "validation_clips": len(validation_entries),
               "validation_failed_inputs": len(validation_failed_entries),
               "training_frames": int(sum(entry["prepared_frames"] for entry in training_entries)),
               "training_signers": sorted({entry["signer_id"] for entry in training_entries}),
               "validation_signers": sorted({entry["signer_id"] for entry in validation_entries}),
               "loaded_signers_checked_disjoint": loaded_signers, "label_exclusions": exclusion_report,
               "exclusions": {name: dict(counter) for name, counter in reasons.items()},
               "temporal_sampling": dict(time_bases), "feature_schema": schema.name, "feature_dimension": schema.dimension,
               "preprocessing_configuration_hash": store.configuration_hash,
               "extraction_versions": sorted({f"{e['extraction_label']}/{e['layout']}" for e in entries if e['status'] == 'available'})}
    if test_entries or test_failed_entries:
        summary.update(test_clips=len(test_entries), test_failed_inputs=len(test_failed_entries),
                       test_signers=sorted({entry["signer_id"] for entry in test_entries}))
    return ExperimentData(partitions, ready, training_entries, validation_entries, store, schema, split, fold, summary["manifest_hash"], summary,
                          validation_failed_entries, test_entries, test_failed_entries, flagged_clip_ids)


def check_ctc_feasibility(entries: list[dict], vocabulary: GlossVocabulary, minimum: MinimumInputFrames, maximum_fraction: float) -> tuple[list, dict]:
    """(feasible entries, report). Raises when the infeasible fraction exceeds the configured maximum."""
    feasible, infeasible = [], []
    for entry in entries:
        targets = vocabulary.encode(entry["gloss_sequence"])
        if minimum.output_length(entry["prepared_frames"]) >= count_required_ctc_frames(targets):
            feasible.append(entry)
        else:
            infeasible.append({"clip_id": entry["clip_id"], "frames": entry["prepared_frames"], "glosses": len(targets),
                               "required_output_frames": count_required_ctc_frames(targets)})
    fraction = len(infeasible) / max(len(entries), 1)
    report = {"checked": len(entries), "infeasible": len(infeasible), "infeasible_fraction": round(fraction, 5), "examples": infeasible[:20]}
    if fraction > maximum_fraction:
        raise ExperimentDataError(f"{len(infeasible)} of {len(entries)} training clips are too short for their CTC targets after the "
                                  f"temporal strides ({fraction:.1%} > {maximum_fraction:.1%}). Remedies: model.temporal_strides=[1,1], "
                                  "a higher preprocessing.temporal.target_frames_per_second, or correct the annotations. "
                                  f"Examples: {infeasible[:5]}")
    return feasible, report


def build_data_loader(dataset: MVSDataset, batch_size: int, shuffle: bool, configuration: dict, device: torch.device):
    """(loader, sampler). With data.persistent_workers the sampler passes the epoch with every index (include_epoch),
    so persistent workers cannot freeze the augmentation at the epoch they started in."""
    data = configuration["data"]
    cache = (data["device_batches"] or data.get("cache_evaluation_batches", False)) and not shuffle and dataset.augmentation is None
    persistent = data["num_workers"] > 0 and data["persistent_workers"] and not data["device_batches"] and not cache
    # Keep worker startup draws separate from model dropout on resume.
    generator = torch.Generator().manual_seed(configuration["experiment"]["seed"]) if persistent else None
    sampler = LengthBucketBatchSampler(dataset.lengths(), batch_size, shuffle, configuration["experiment"]["seed"],
                                       data["bucket_size_multiplier"], data["length_bucketing"], include_epoch=persistent)
    if cache:
        # Reuse fixed inputs, never model outputs. Every epoch still evaluates its own weights.
        batches = []
        for indices in sampler:
            batch = collate_batch([dataset[i] for i in indices])
            for key in ("features", "flattened_ctc_targets"):
                batch[key] = batch[key].to(device, non_blocking=True)
            batches.append(batch)
        return batches, sampler
    if data["device_batches"]:
        from raabta_mvs.device_batches import DeviceBatches
        return DeviceBatches(dataset, sampler, device), sampler
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_batch, num_workers=data["num_workers"],
                                         generator=generator, persistent_workers=persistent,
                                         prefetch_factor=data["prefetch_factor"] if data["num_workers"] else None,
                                         pin_memory=bool(data["pin_memory"] and device.type == "cuda"))
    return loader, sampler


def build_sentence_bank(configuration: dict, data: ExperimentData, vocabulary: GlossVocabulary) -> tuple[SentenceBank | None, list[dict], str]:
    path = configuration["data"]["sentence_bank_path"]
    if path:
        entries = load_sentence_bank(path)
        return SentenceBank(entries, vocabulary), entries, f"file {path}"
    derived: dict = {}
    for entry in data.training_entries + data.validation_entries:
        if entry.get("urdu_text") and entry.get("gloss_sequence"):
            derived[(entry["sentence_id"], tuple(entry["gloss_sequence"]))] = entry["urdu_text"]
    if not derived:
        return None, [], "none (no Urdu text in the annotations)"
    entries = [{"sentence_id": sentence, "variant_id": f"v{index}", "gloss_sequence": list(glosses), "urdu_text": urdu}
               for index, ((sentence, glosses), urdu) in enumerate(sorted(derived.items()))]
    return SentenceBank(entries, vocabulary), entries, "derived from verified manifest annotations of training/validation clips"


def set_seeds(seed: int, deterministic: bool, cudnn_benchmark: bool = True) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)   # CUDA CTC has no deterministic kernel: warned, not fatal
    else:   # A search for each distinct clip length can cost more than it saves.
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = cudnn_benchmark


def run_experiment(configuration: dict, resume_checkpoint_path: str | None = None, initialize_from_checkpoint_path: str | None = None,
                   session_deadline_at: float | None = None) -> dict:
    experiment, data_configuration = configuration["experiment"], configuration["data"]
    deadline = session_deadline_at
    if deadline is None and configuration["training"]["session_deadline_minutes"]:
        deadline = time.time() + 60 * configuration["training"]["session_deadline_minutes"]
    set_seeds(experiment["seed"], experiment["deterministic"], configuration["training"]["cudnn_benchmark"])
    device = select_device(configuration["training"]["device"])
    output_folder = Path(experiment["output_root"]) / experiment["name"]
    output_folder.mkdir(parents=True, exist_ok=True)
    mode = experiment["training_mode"]
    resume = load_checkpoint(resume_checkpoint_path, device) if resume_checkpoint_path else None
    source = None
    if mode in ("psl_transfer", "isharah_intermediate") and resume is None:
        source = load_checkpoint(configuration["transfer"]["source_checkpoint_path"], "cpu")
    sealed_test = bool(configuration["training"]["sealed_test_monitoring"])
    data = prepare_experiment_data(configuration, ("train", "validation", "test") if sealed_test else ("train", "validation"))
    if sealed_test and not data.test_entries:
        raise ExperimentDataError("training.sealed_test_monitoring needs test clips, but the fold has none ready.")
    schema_description = data.schema.describe()
    if resume is not None:
        if (resume["metadata"]["split_manifest_hash"], resume["metadata"]["fold_index"]) != (
                data.split_manifest["split_hash"], data_configuration["fold_index"]):
            raise ExperimentDataError("resume requires the checkpoint's frozen split and fold.")
        vocabulary = GlossVocabulary.from_description(resume["metadata"]["vocabulary"])
        check_vocabulary_compatibility(build_vocabulary(data_configuration["dataset_name"], [e["gloss_sequence"] for e in data.training_entries]), vocabulary)
    else:
        vocabulary = build_vocabulary(data_configuration["dataset_name"], [entry["gloss_sequence"] for entry in data.training_entries])
    model_configuration = dict(source["metadata"]["model_configuration"]) if source else dict(configuration["model"])
    if source:
        check_transfer_source(source["metadata"], schema_description)
    if resume is not None:
        model_configuration = resume["metadata"]["model_configuration"]
    minimum = MinimumInputFrames(model_configuration["temporal_kernel_sizes"], model_configuration["temporal_strides"])
    training_entries, feasibility = check_ctc_feasibility(data.training_entries, vocabulary, minimum,
                                                          data_configuration["maximum_invalid_alignment_fraction"])
    if resume is not None:
        standardizer = FeatureStandardizer.from_description(resume["metadata"]["normalization_statistics"], data.schema)
        statistics_source = "resumed checkpoint"
    elif source is not None and configuration["transfer"]["normalization_statistics"] == "source":
        standardizer = FeatureStandardizer.from_description(source["metadata"]["normalization_statistics"], data.schema)
        statistics_source = "transfer source checkpoint (kept unchanged during target fine-tuning)"
    else:
        standardizer = fit_standardizer(training_entries, data.store, data.schema, configuration["standardization"])
        statistics_source = "fitted on this experiment's training clips only"
    model = RaabtaMVS(data.schema.dimension, vocabulary.size_including_blank, model_configuration, schema_description).to(device)
    transfer_report = None
    if resume is not None:
        model.load_state_dict(resume["model_state_dict"])
    elif source is not None:
        transfer_report = transfer_encoder_weights(source["model_state_dict"], model)
        transfer_report.update(source_checkpoint=configuration["transfer"]["source_checkpoint_path"],
                               source_checkpoint_identity=compute_checkpoint_identity(configuration["transfer"]["source_checkpoint_path"]),
                               source_dataset=source["metadata"]["vocabulary"]["dataset_name"],
                               source_training_data=source["metadata"].get("training_data_summary"),
                               source_training_seconds=source["metadata"].get("training_seconds_so_far"))
    elif initialize_from_checkpoint_path:
        initial = load_checkpoint(initialize_from_checkpoint_path, device)
        check_vocabulary_compatibility(vocabulary, GlossVocabulary.from_description(initial["metadata"]["vocabulary"]))
        check_transfer_source(initial["metadata"], schema_description)
        model.load_state_dict(initial["model_state_dict"])
    augmentation = configuration["augmentation"] if configuration["augmentation"]["enabled"] else None
    train_dataset = MVSDataset(training_entries, data.store, data.schema, standardizer, vocabulary, augmentation, experiment["seed"], minimum)
    validation_dataset = MVSDataset(data.validation_entries, data.store, data.schema, standardizer, vocabulary, None, experiment["seed"])
    subset = sorted(training_entries, key=lambda e: e["clip_id"])[:data_configuration["training_wer_subset_size"]]
    training_wer_dataset = MVSDataset(subset, data.store, data.schema, standardizer, vocabulary, None, experiment["seed"]) if subset else None
    train_loader, train_sampler = build_data_loader(train_dataset, data_configuration["batch_size"], True, configuration, device)
    validation_loader, _ = build_data_loader(validation_dataset, data_configuration["validation_batch_size"], False, configuration, device)
    training_wer_loader = build_data_loader(training_wer_dataset, data_configuration["validation_batch_size"], False, configuration, device)[0] \
        if training_wer_dataset else None
    if not data.validation_entries:
        raise ExperimentDataError("no validation clips: checkpoint selection on validation WER is impossible.")
    test_loader = None
    if sealed_test:
        test_dataset = MVSDataset(data.test_entries, data.store, data.schema, standardizer, vocabulary, None, experiment["seed"])
        test_loader, _ = build_data_loader(test_dataset, data_configuration["validation_batch_size"], False, configuration, device)
    sentence_bank, bank_entries, bank_source = build_sentence_bank(configuration, data, vocabulary)
    write_experiment_files(output_folder, configuration, data, vocabulary, standardizer, bank_entries, feasibility, statistics_source)
    metadata = {
        "experiment_name": experiment["name"], "training_mode": mode, "model_configuration": model_configuration,
        "input_dimension": data.schema.dimension, "class_count_including_blank": vocabulary.size_including_blank,
        "feature_schema": schema_description, "vocabulary": vocabulary.describe(), "normalization_statistics": standardizer.describe(),
        "preprocessing_configuration": data.store.configuration, "dataset_manifest_hash": data.manifest_hash,
        "split_manifest_hash": data.split_manifest["split_hash"], "fold_index": data_configuration["fold_index"],
        "extraction_versions": data.summary["extraction_versions"], "training_configuration": configuration,
        "training_configuration_hash": compute_json_hash(configuration), "sentence_bank": bank_entries, "sentence_bank_source": bank_source,
        "rejection": configuration["rejection"], "transfer": transfer_report, "training_data_summary": data.summary,
        "trainable_parameters": count_trainable_parameters(model), "provenance": collect_run_provenance(configuration),
    }
    if resume is not None:
        metadata["resumed_from"] = {"path": resume_checkpoint_path, "identity": compute_checkpoint_identity(resume_checkpoint_path),
                                    "configuration_changes": describe_configuration_changes(resume["metadata"]["training_configuration"], configuration)}
    phases = (build_transfer_phases(configuration["transfer"], configuration["training"]) if source is not None or
              (resume is not None and mode in ("psl_transfer", "isharah_intermediate")) else build_scratch_phases(configuration["training"]))
    if initialize_from_checkpoint_path:
        metadata["initialized_from"] = {"path": initialize_from_checkpoint_path, "identity": compute_checkpoint_identity(initialize_from_checkpoint_path)}
    LOGGER.info("%s: %d training clips, %d validation clips, %d features, %d classes, %d trainable parameters, device %s",
                experiment["name"], len(training_entries), len(data.validation_entries), data.schema.dimension, vocabulary.size_including_blank,
                metadata["trainable_parameters"], device)
    context = TrainingContext(model, train_loader, train_dataset, train_sampler, validation_loader, training_wer_loader, vocabulary,
                              sentence_bank, configuration, output_folder, device, metadata, deadline,
                              validation_failed_entries=data.validation_failed_entries, test_loader=test_loader,
                              test_failed_entries=data.test_failed_entries, flagged_clip_ids=data.flagged_clip_ids)
    summary = run_training(context, phases, resume)
    run_metadata = {"experiment": experiment["name"], "training_mode": mode, "summary": summary, "phases": [phase.__dict__ for phase in phases],
                    "transfer": transfer_report, "ctc_feasibility": feasibility, "trainable_parameters": metadata["trainable_parameters"],
                    "normalization_statistics_source": statistics_source, "sentence_bank_source": bank_source,
                    "provenance": metadata["provenance"], "resumed_from": metadata.get("resumed_from"),
                    "configuration_hash": metadata["training_configuration_hash"], "dataset_manifest_hash": data.manifest_hash,
                    "split_manifest_hash": data.split_manifest["split_hash"]}
    (output_folder / "run_metadata.json").write_text(json.dumps(run_metadata, indent=1, default=str), encoding="utf-8")
    return run_metadata


def describe_configuration_changes(previous: dict, current: dict, prefix: str = "") -> list[str]:
    changes = []
    for key in sorted(set(previous) | set(current)):
        old, new = previous.get(key), current.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            changes.extend(describe_configuration_changes(old, new, f"{prefix}{key}."))
        elif old != new:
            changes.append(f"{prefix}{key}: {old!r} -> {new!r}")
    return changes


def write_experiment_files(output_folder: Path, configuration: dict, data: ExperimentData, vocabulary: GlossVocabulary,
                           standardizer: FeatureStandardizer, bank_entries: list[dict], feasibility: dict, statistics_source: str) -> None:
    save_configuration(configuration, output_folder / "resolved_config.yaml")
    validation_oov = measure_out_of_vocabulary(vocabulary, [e["gloss_sequence"] for e in data.validation_entries])
    summary = dict(data.summary, ctc_feasibility=feasibility, validation_out_of_vocabulary=validation_oov,
                   normalization_statistics_source=statistics_source,
                   temporal_sampling_note="PSL with a container frame rate is resampled to preprocessing.temporal.target_frames_per_second; "
                                          "datasets with an unknown frame rate (Isharah frame folders) keep their original frame indices.")
    (output_folder / "dataset_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    vocabulary.save(output_folder / "vocabulary.json")
    (output_folder / "feature_schema.json").write_text(json.dumps(data.schema.describe(), indent=1), encoding="utf-8")
    standardizer.save(output_folder / "normalization_statistics.json")
    shutil.copyfile(configuration["data"]["split_manifest_path"], output_folder / "split_manifest.json")
    (output_folder / "sentence_bank.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in bank_entries), encoding="utf-8")
