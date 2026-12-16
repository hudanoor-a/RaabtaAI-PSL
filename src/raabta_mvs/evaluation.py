"""Evaluate a checkpoint on a split partition: recognition, closed-set sentence, Urdu text, robustness, computation.

Pipeline position: scripts/evaluate_mvs.py and notebooks/evaluation/evaluate_mvs.ipynb, after training.

Protocol: the checkpoint's own preprocessing, feature schema, normalisation statistics and vocabulary are used (never
rebuilt). EVERY intended clip of the partition is evaluated: a clip whose extraction failed, is unreadable or violates
the length policy is a failed input (empty gloss hypothesis, no sentence), so it counts in WER and end-to-end
accuracy. Rejection thresholds are calibrated on the VALIDATION partition only (`--calibrate-rejection`) and applied
unchanged to test. Test is meant to be evaluated once, after model and settings are final.

With `label_exclusion_list_path` (configs/psl_label_exclusions.csv) every clip is still evaluated and counted in the
main numbers; metrics.json also gets `verified_only`: the same WERs (greedy, beam, per signer) without the clips on the
list. Validation and test go through this same function with the same arguments.

Outputs (<experiment>/evaluation/<partition>/): metrics.json, predictions.jsonl, per_signer_metrics.csv,
per_sentence_metrics.csv, confusion_matrix.csv, robustness.csv, plots/, and rejection_calibration.json (validation).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from raabta_mvs.bank_matcher import HARD_REJECTION_REASONS, HandShapeTemplates, describe_clip, summarise_rows
from raabta_mvs.checkpointing import compute_checkpoint_identity, load_checkpoint
from raabta_mvs.ctc_decoding import greedy_decode, prefix_beam_search
from raabta_mvs.dataset import PreparedSequenceStore
from raabta_mvs.dataset_manifest import load_manifest, remap_pose_paths
from raabta_mvs.dataset_splitting import load_split_manifest, select_fold
from raabta_mvs.feature_extraction import FeatureSchema, FeatureStandardizer, extract_features, rebuild_feature_schema
from raabta_mvs.label_exclusions import load_label_exclusions
from raabta_mvs.metrics import (
    bootstrap_signer_word_error_rate,
    build_confusion_matrix,
    compute_corpus_word_error_rate,
    compute_grouped_word_error_rate,
    compute_sentence_metrics,
    compute_urdu_text_metrics,
)
from raabta_mvs.model import RaabtaMVS, count_trainable_parameters
from raabta_mvs.pose_loading import PoseClipRecord, read_pose_clip
from raabta_mvs.run_provenance import collect_run_provenance
from raabta_mvs.sentence_matching import SentenceBank, calibrate_rejection_thresholds, match_sentence, save_rejection_calibration
from raabta_mvs.vocabulary import GlossVocabulary, measure_out_of_vocabulary

LOGGER = logging.getLogger("raabta_mvs")


@dataclass
class ModelBundle:
    model: RaabtaMVS
    schema: FeatureSchema
    standardizer: FeatureStandardizer
    vocabulary: GlossVocabulary
    preprocessing: dict
    sentence_bank_entries: list
    rejection: dict
    metadata: dict
    device: torch.device
    checkpoint_identity: str


def load_model_bundle(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> ModelBundle:
    """Everything inference needs, from the checkpoint alone (no training configuration has to be rebuilt)."""
    device = torch.device(device)
    checkpoint = load_checkpoint(checkpoint_path, device)
    metadata = checkpoint["metadata"]
    description = metadata["feature_schema"]
    schema = rebuild_feature_schema(description)
    if schema.identity != description["identity"]:
        raise ValueError("feature schema in the checkpoint does not match this code version's schema definition.")
    vocabulary = GlossVocabulary.from_description(metadata["vocabulary"])
    model = RaabtaMVS(metadata["input_dimension"], metadata["class_count_including_blank"], metadata["model_configuration"], description).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return ModelBundle(model, schema, FeatureStandardizer.from_description(metadata["normalization_statistics"], schema), vocabulary,
                       metadata["preprocessing_configuration"], metadata.get("sentence_bank") or [], metadata.get("rejection") or {},
                       metadata, device, compute_checkpoint_identity(checkpoint_path))


def change_speed(sequence, factor: float):
    """The clip played `factor` times faster (nearest frames; factor < 1 = slower, more frames). Same rule as the
    training augmentation temporal_speed."""
    from raabta_mvs.pose_preprocessing import NormalizedSequence
    if factor == 1.0:
        return sequence
    length = max(1, int(round(sequence.frame_count / factor)))
    indices = np.clip(np.round(np.linspace(0, sequence.frame_count - 1, length)).astype(int), 0, sequence.frame_count - 1)
    return NormalizedSequence(sequence.positions[indices], sequence.joint_mask[indices], sequence.observed_joint_mask[indices],
                              sequence.part_mask[indices], sequence.hand_source[indices], None, sequence.source_frame_indices[indices],
                              sequence.normalization_reliable, sequence.joint_selection, list(sequence.notes))


def combine_speed_outputs(outputs: list[tuple[float, torch.Tensor, int]], mode: str) -> tuple[torch.Tensor, int]:
    """Test-time speed combination of per-speed CTC outputs [(speed, log_probabilities [T', C], output length)].
    average: probabilities of every speed resampled in time (linear) to the speed-1.0 output length, averaged, logged.
    most_confident: the output of the speed with the highest mean per-frame top log-probability. No labels are used."""
    if len(outputs) == 1:
        return outputs[0][1], outputs[0][2]
    if mode == "most_confident":
        best = max(outputs, key=lambda item: float(item[1][:item[2]].max(dim=-1).values.mean()))
        return best[1], best[2]
    if mode != "average":
        raise ValueError(f"test-time speed combination must be average or most_confident, not {mode!r}")
    reference = next((item for item in outputs if item[0] == 1.0), outputs[len(outputs) // 2])
    length = reference[2]
    probabilities = []
    for _, log_probabilities, output_length in outputs:
        values = log_probabilities[:output_length].exp().T[None]          # [1, C, T']
        if output_length != length:
            values = torch.nn.functional.interpolate(values, size=length, mode="linear", align_corners=True) if output_length > 1 \
                else values.expand(-1, -1, length)
        probabilities.append(values[0].T)
    return torch.stack(probabilities).mean(0).clamp_min(1e-12).log(), length


def run_model_at_speeds(bundle: "ModelBundle", sequence, speeds: list[float], mode: str) -> tuple[torch.Tensor, int, float]:
    outputs, seconds = [], 0.0
    for speed in speeds:
        log_probabilities, output_length, used = run_model_on_sequence(bundle, change_speed(sequence, speed))
        outputs.append((speed, log_probabilities, output_length))
        seconds += used
    combined, length = combine_speed_outputs(outputs, mode)
    return combined, length, seconds


def run_model_on_sequence(bundle: ModelBundle, sequence) -> tuple[torch.Tensor, int, float]:
    """(log_probabilities [T', C] on CPU, output length, model seconds)."""
    features, valid = extract_features(sequence, bundle.schema)
    features = bundle.standardizer.apply(features, valid)
    tensor = torch.from_numpy(features)[None].to(bundle.device)
    lengths = torch.tensor([features.shape[0]], device=bundle.device)
    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
    started = time.perf_counter()
    with torch.no_grad():
        log_probabilities, output_lengths = bundle.model(tensor, lengths)
    if bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)
    return log_probabilities[:, 0].cpu(), int(output_lengths[0]), time.perf_counter() - started


def bin_value(value, edges: tuple) -> str:
    if value is None:
        return "unknown"
    for low, high in zip(edges[:-1], edges[1:]):
        if low <= value < high or (high == edges[-1] and value == high):
            return f"[{low}, {high}]"
    return "other"


def evaluate_partition(checkpoint_path: str | Path, manifest_path: str | Path, split_manifest_path: str | Path, partition: str,
                       output_folder: str | Path, sentence_bank_path: str | Path | None = None, rejection_settings: dict | None = None,
                       device: str = "cpu", use_beam_search: bool = True, beam_width: int = 10, token_pruning_top_k: int = 20,
                       calibrate_rejection: bool = False, latency_warmup_runs: int = 3, cache_folder: str | None = None,
                       pose_path_remapping: dict | None = None, label_exclusion_list_path: str | Path | None = None,
                       maximum_clips: int | None = None, test_time_speeds: list[float] | None = None,
                       test_time_combination: str = "average", bank_matcher_templates_path: str | Path | None = None,
                       bank_matcher_settings: dict | None = None) -> dict:
    """`maximum_clips` (pipeline smoke checks only) evaluates the first clips of the partition. `test_time_speeds`
    (for example [0.75, 1.0, 1.33]) runs every clip at those speeds and combines the outputs (combine_speed_outputs)."""
    speeds = [float(speed) for speed in (test_time_speeds or [1.0])]
    from raabta_mvs.annotation_loading import load_sentence_bank
    bundle = load_model_bundle(checkpoint_path, device)
    metadata = bundle.metadata
    entries = remap_pose_paths([e for e in load_manifest(manifest_path) if e["dataset_name"] == metadata["vocabulary"]["dataset_name"]],
                               pose_path_remapping)
    split = load_split_manifest(split_manifest_path, entries)
    if split["split_hash"] != metadata["split_manifest_hash"]:
        LOGGER.warning("split manifest differs from the one the checkpoint was trained with (%s vs %s)", split["split_hash"], metadata["split_manifest_hash"])
    fold = select_fold(split, metadata["fold_index"])
    by_id = {entry["clip_id"]: entry for entry in entries}
    intended = [by_id[clip] for clip in fold["clips"][partition]][:maximum_clips]
    exclusions = load_label_exclusions(label_exclusion_list_path)
    bank_entries = load_sentence_bank(sentence_bank_path) if sentence_bank_path else bundle.sentence_bank_entries
    bank = SentenceBank(bank_entries, bundle.vocabulary) if bank_entries else None
    # Optional bank matcher (bank_matcher.py): hand-shape templates of the fold's training signers, fused with the bank
    # ranking. An extra score next to the model's own; the model's predictions and WER are unchanged.
    templates = HandShapeTemplates.load(bank_matcher_templates_path) if bank_matcher_templates_path and bank is not None else None
    if templates is not None and bank_matcher_settings:
        templates.settings = dict(templates.settings, **bank_matcher_settings)
    rejection = dict(bundle.rejection, **(rejection_settings or {}))
    store = PreparedSequenceStore(bundle.preprocessing, cache_folder, bundle.schema.use_recovered_hands)
    output_folder = Path(output_folder) / partition
    output_folder.mkdir(parents=True, exist_ok=True)
    rows, model_seconds, matching_seconds, end_to_end_seconds, warmup = [], [], [], [], latency_warmup_runs
    for entry in intended:
        started = time.perf_counter()
        sequence, information = store.prepare(entry) if entry["status"] == "available" else (None, {"status": entry["status"], "reason": entry.get("failure_reason")})
        quality = entry.get("quality") or {}
        row = {"clip_id": entry["clip_id"], "signer_id": entry["signer_id"], "reference_sentence_id": entry["sentence_id"],
               "reference_glosses": entry.get("gloss_sequence") or [], "reference_urdu_text": entry.get("urdu_text") or "",
               "annotated": entry.get("annotation_status") == "verified", "quality_tier": entry.get("quality_tier"),
               "extraction_settings_used": entry.get("extraction_settings_used"), "frames_per_second_known": entry.get("frames_per_second") is not None,
               "face_covered": entry.get("face_covered"), "face_coverage": quality.get("face_coverage"),
               "left_hand_coverage": quality.get("left_hand_coverage"), "right_hand_coverage": quality.get("right_hand_coverage"),
               "hand_slot_coverage": quality.get("hand_slot_coverage"), "recovered_hand_slot_fraction": quality.get("recovered_hand_slot_fraction"),
               "duration_seconds": quality.get("duration_seconds"), "frame_count": entry.get("frame_count"),
               "label_exclusion_reasons": exclusions.reasons(entry) if exclusions is not None else []}
        if sequence is None:
            row.update(status="failed_input", failure_reason=f"{information.get('status')}: {information.get('reason')}", predicted_glosses=[],
                       beam_glosses=[], predicted_sentence_id=None, predicted_urdu_text="", ranked_sentence_ids=[])
            rows.append(row)
            continue
        log_probabilities, output_length, seconds = run_model_at_speeds(bundle, sequence, speeds, test_time_combination)
        if warmup > 0:
            warmup -= 1
        else:
            model_seconds.append(seconds)
        greedy = bundle.vocabulary.decode(greedy_decode(log_probabilities[:, None, :], torch.tensor([output_length]))[0])
        beam = (bundle.vocabulary.decode(prefix_beam_search(log_probabilities[:output_length].numpy(), beam_width, token_pruning_top_k)[0][0])
                if use_beam_search else None)
        row.update(predicted_glosses=greedy, beam_glosses=beam)
        if bank is not None:
            matching_started = time.perf_counter()
            result = match_sentence(bank, log_probabilities, output_length, rejection, entry.get("quality_tier"), sequence.notes,
                                    sequence.normalization_reliable)
            matching_seconds.append(time.perf_counter() - matching_started)
            if templates is not None:
                raw = read_pose_clip(PoseClipRecord.from_dictionary(entry), bundle.preprocessing["minimum_body_joint_visibility"]).landmarks
                row["bank_matcher"] = describe_clip(templates, raw, result["ranked_sentence_ids"], result["signals"].get("top_two_score_margin"),
                                                    result["status"] == "accepted", result["rejection_reason"] in HARD_REJECTION_REASONS)
            row.update(status=result["status"], predicted_sentence_id=result["sentence_id"], predicted_urdu_text=result["urdu_text"] or "",
                       ranked_sentence_ids=result["ranked_sentence_ids"], rejection_reason=result["rejection_reason"], signals=result["signals"],
                       best_candidate_sentence_id=result["best_candidate_sentence_id"])
        else:
            row.update(status="no_sentence_bank", predicted_sentence_id=None, predicted_urdu_text="", ranked_sentence_ids=[])
        end_to_end_seconds.append(time.perf_counter() - started)
        rows.append(row)
    annotated = [row for row in rows if row["annotated"]]
    known_sentences = {entry["sentence_id"] for entry in bank_entries}
    for row in rows:
        row["is_known_sentence"] = row["reference_sentence_id"] in known_sentences
    recognition = compute_corpus_word_error_rate([r["reference_glosses"] for r in annotated], [r["predicted_glosses"] for r in annotated])
    in_vocabulary = [r for r in annotated if all(bundle.vocabulary.contains(g) for g in r["reference_glosses"])]
    metrics = {
        "scope": "vocabulary-constrained continuous recognition + closed-set Urdu sentence retrieval (not open translation)",
        "checkpoint": str(checkpoint_path), "checkpoint_identity": bundle.checkpoint_identity, "partition": partition,
        "fold_index": metadata["fold_index"], "split_hash": split["split_hash"], "intended_clips": len(rows),
        "failed_inputs": sum(r["status"] == "failed_input" for r in rows), "annotated_clips": len(annotated),
        "recognition_greedy": recognition,
        "recognition_beam_search": (compute_corpus_word_error_rate([r["reference_glosses"] for r in annotated],
                                                                   [r["beam_glosses"] or [] for r in annotated]) if use_beam_search else None),
        "recognition_in_vocabulary_subset": compute_corpus_word_error_rate([r["reference_glosses"] for r in in_vocabulary],
                                                                           [r["predicted_glosses"] for r in in_vocabulary]),
        "out_of_vocabulary": measure_out_of_vocabulary(bundle.vocabulary, [r["reference_glosses"] for r in annotated]),
        "signer_bootstrap_wer_interval": bootstrap_signer_word_error_rate(annotated),
        "verified_only": describe_verified_only(annotated, exclusions, use_beam_search),
        "rejection_settings": rejection, "rejection_thresholds_calibrated": bool(rejection.get("thresholds_calibrated")),
        "test_time_speeds": speeds, "test_time_combination": test_time_combination if len(speeds) > 1 else None,
    }
    sentence_rows = [r for r in annotated if r["is_known_sentence"]]
    if bank is not None and sentence_rows:
        metrics["sentence"] = compute_sentence_metrics(sentence_rows)
        metrics["urdu_text"] = compute_urdu_text_metrics([r["reference_urdu_text"] for r in sentence_rows],
                                                         [r["predicted_urdu_text"] for r in sentence_rows])
        metrics["sentence_bank"] = bank.describe()
        metrics["unknown_sentence_inputs"] = sum(1 for r in annotated if not r["is_known_sentence"])
        columns, matrix = build_confusion_matrix(sentence_rows)
        with (output_folder / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["reference \\ predicted"] + columns)
            writer.writerows(matrix)
    metrics["robustness"] = compute_robustness(annotated)
    if templates is not None:
        bank_glosses = {}
        for entry in bank_entries:
            bank_glosses.setdefault(str(entry["sentence_id"]), list(entry["gloss_sequence"]))
        metrics["bank_matcher"] = dict(summarise_rows([r for r in annotated if r["is_known_sentence"]], templates.settings, bank_glosses),
                                       templates=str(bank_matcher_templates_path), template_provenance=templates.provenance)
    metrics["computation"] = {
        "trainable_parameters": count_trainable_parameters(bundle.model), "device": str(bundle.device),
        "model_latency_seconds_median": round(float(np.median(model_seconds)), 5) if model_seconds else None,
        "sentence_matching_latency_seconds_median": round(float(np.median(matching_seconds)), 5) if matching_seconds else None,
        "pose_to_result_latency_seconds_median": round(float(np.median(end_to_end_seconds)), 5) if end_to_end_seconds else None,
        "latency_note": f"complete-clip offline inference; {latency_warmup_runs} warm-up clips excluded; MediaPipe extraction time is NOT "
                        "included (see the extraction reports); GPU timing synchronised",
        "raw_pose_storage_bytes": int(sum(Path(e["landmark_path"]).stat().st_size for e in intended if e.get("landmark_path") and Path(e["landmark_path"]).exists())),
        "hardware": collect_run_provenance()["hardware"]}
    if calibrate_rejection:
        if partition != "validation":
            raise ValueError("rejection thresholds may only be calibrated on the validation partition.")
        report = calibrate_rejection_thresholds([{"signals": r["signals"], "best_is_correct": r.get("best_candidate_sentence_id") == r["reference_sentence_id"],
                                                  "is_known_sentence": r["is_known_sentence"]} for r in annotated if r.get("signals")])
        save_rejection_calibration(report, output_folder / "rejection_calibration.json",
                                   {"checkpoint_identity": bundle.checkpoint_identity, "split_hash": split["split_hash"], "partition": partition})
        metrics["rejection_calibration"] = report
    write_evaluation_outputs(output_folder, rows, annotated, metrics)
    return metrics


def describe_verified_only(annotated: list[dict], exclusions, use_beam_search: bool) -> dict | None:
    """The same WERs without the clips on the label exclusion list (a second number; the full-partition WER stays main)."""
    if exclusions is None:
        return None
    kept = [row for row in annotated if not row["label_exclusion_reasons"]]
    removed = [row for row in annotated if row["label_exclusion_reasons"]]
    references = [r["reference_glosses"] for r in kept]
    return {"exclusion_list": exclusions.describe(), "clips": len(kept), "removed_clips": len(removed),
            "removed_by_signer": {str(signer): sum(r["signer_id"] == signer for r in removed) for signer in sorted({r["signer_id"] for r in removed})},
            "failed_inputs": sum(r["status"] == "failed_input" for r in kept),
            "recognition_greedy": compute_corpus_word_error_rate(references, [r["predicted_glosses"] for r in kept]),
            "recognition_beam_search": (compute_corpus_word_error_rate(references, [r["beam_glosses"] or [] for r in kept]) if use_beam_search else None),
            "per_signer_greedy": {signer: values["word_error_rate"] for signer, values in compute_grouped_word_error_rate(kept, "signer_id").items()},
            "removed_clips_greedy": compute_corpus_word_error_rate([r["reference_glosses"] for r in removed], [r["predicted_glosses"] for r in removed])}


def compute_robustness(rows: list[dict]) -> dict:
    groups = {"signer": lambda r: r["signer_id"], "quality_tier": lambda r: r["quality_tier"],
              "face_covered_metadata": lambda r: r["face_covered"], "face_coverage": lambda r: bin_value(r["face_coverage"], (0, 0.2, 0.9, 1)),
              "left_hand_coverage": lambda r: bin_value(r["left_hand_coverage"], (0, 0.3, 0.6, 0.9, 1)),
              "right_hand_coverage": lambda r: bin_value(r["right_hand_coverage"], (0, 0.3, 0.6, 0.9, 1)),
              "hand_slot_coverage": lambda r: bin_value(r["hand_slot_coverage"], (0, 0.25, 0.5, 0.75, 1)),
              "recovered_hand_slot_fraction": lambda r: bin_value(r["recovered_hand_slot_fraction"], (0, 0.01, 0.1, 0.3, 1)),
              "duration_seconds": lambda r: bin_value(r["duration_seconds"], (0, 2, 4, 8, 1000)),
              "extraction_pass": lambda r: r["extraction_settings_used"], "frame_rate_known": lambda r: r["frames_per_second_known"]}
    result = {}
    for name, key in groups.items():
        for row in rows:
            row[f"group_{name}"] = str(key(row))
        result[name] = compute_grouped_word_error_rate(rows, f"group_{name}")
        for group, values in result[name].items():
            subset = [r for r in rows if r[f"group_{name}"] == group and r["status"] != "no_sentence_bank"]
            if subset:
                values["end_to_end_sentence_accuracy"] = round(sum(r.get("predicted_sentence_id") == r["reference_sentence_id"]
                                                                   and r["status"] == "accepted" for r in subset) / len(subset), 6)
    result["note"] = "groupings describe association, not causation"
    return result


def write_evaluation_outputs(folder: Path, rows: list[dict], annotated: list[dict], metrics: dict) -> None:
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({k: v for k, v in row.items() if not k.startswith("group_")}, ensure_ascii=False, default=str) + "\n")
    per_signer = metrics["robustness"]["signer"]
    with (folder / "per_signer_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["signer_id", "word_error_rate", "substitutions", "deletions", "insertions", "reference_glosses", "sequences",
                         "exact_gloss_sequence_accuracy", "end_to_end_sentence_accuracy"])
        for signer, values in per_signer.items():
            writer.writerow([signer] + [values.get(k) for k in ("word_error_rate", "substitutions", "deletions", "insertions", "reference_glosses",
                                                                "sequences", "exact_gloss_sequence_accuracy", "end_to_end_sentence_accuracy")])
    per_sentence = compute_grouped_word_error_rate(annotated, "reference_sentence_id")
    with (folder / "per_sentence_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sentence_id", "word_error_rate", "sequences"])
        for sentence, values in per_sentence.items():
            writer.writerow([sentence, values["word_error_rate"], values["sequences"]])
    with (folder / "robustness.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["grouping", "group", "word_error_rate", "sequences", "end_to_end_sentence_accuracy"])
        for grouping, groups in metrics["robustness"].items():
            if isinstance(groups, dict):
                for group, values in groups.items():
                    writer.writerow([grouping, group, values.get("word_error_rate"), values.get("sequences"), values.get("end_to_end_sentence_accuracy")])
    write_evaluation_plots(folder, metrics)


def write_evaluation_plots(folder: Path, metrics: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plots = folder / "plots"
    plots.mkdir(exist_ok=True)
    for grouping in ("signer", "quality_tier"):
        groups = metrics["robustness"][grouping]
        labels = list(groups)
        values = [groups[label]["word_error_rate"] if groups[label]["word_error_rate"] is not None else math.nan for label in labels]
        figure, axis = plt.subplots(figsize=(max(4, 0.6 * len(labels)), 3.5))
        axis.bar(range(len(labels)), values)
        axis.set_xticks(range(len(labels)), [str(label) for label in labels], rotation=45)
        axis.set_ylabel("corpus WER")
        axis.set_title(f"WER by {grouping}")
        figure.tight_layout()
        figure.savefig(plots / f"wer_by_{grouping}.png", dpi=100)
        plt.close(figure)
