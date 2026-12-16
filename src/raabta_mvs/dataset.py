"""Lazy, cached clip preparation and the torch Dataset used for training and evaluation.

Pipeline position: experiment_pipeline.py builds a PreparedSequenceStore and MVSDataset objects per partition.

PreparedSequenceStore turns a manifest entry into a NormalizedSequence (read -> normalise -> resample -> length
policy). Raw pose arrays are memory-mapped and never all held in RAM. The result can be cached on disk as a compact
.npz (selected joints only). The cache key covers the source file identity (path, size, modification time),
the preprocessing configuration hash and PREPROCESSING_VERSION, so an incompatible cache entry is never reused.
Standardisation and augmentation are applied on the fly AFTER the cache, so the normalisation statistics and the
split are not part of the cache key (they never change cached content).
With keep_in_memory (data.preload_prepared_sequences) every prepared sequence also stays in RAM after its first
preparation (experiment_pipeline prepares all clips up front), so epochs read no files; DataLoader workers
started by fork share that memory. About 1.5 GB for the 8,333 PSL clips.

MVSDataset yields standardised single-stream feature arrays plus CTC targets and evaluation metadata. Training
samples are augmented with a generator seeded by (seed, epoch, index); evaluation samples never are. An index may
also be an (epoch, index) pair (LengthBucketBatchSampler include_epoch): the epoch then travels with the request,
which keeps augmentation correct in persistent DataLoader workers (their dataset copy never sees set_epoch).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

from raabta_mvs.data_augmentation import augment_sequence, create_augmentation_generator
from raabta_mvs.feature_extraction import FeatureSchema, FeatureStandardizer, extract_features
from raabta_mvs.pose_loading import PoseClipRecord, PoseDataError, read_pose_clip
from raabta_mvs.pose_preprocessing import (OPTIONAL_PREPROCESSING_STEPS, NormalizedSequence, merge_preprocessing_configuration,
                                          normalise_pose_clip)
from raabta_mvs.run_provenance import compute_json_hash
from raabta_mvs.temporal_resampling import SequenceLengthError, apply_sequence_length_policy, resample_to_frame_rate, trim_rest_frames
from raabta_mvs.vocabulary import GlossVocabulary

LOGGER = logging.getLogger("raabta_mvs")
PREPROCESSING_VERSION = "mvs_preprocessing_v1"


class PreparedSequenceStore:
    def __init__(self, preprocessing_configuration: dict, cache_folder: str | Path | None = None, use_recovered_hands: bool = True,
                 keep_in_memory: bool = False):
        configuration = merge_preprocessing_configuration(preprocessing_configuration)
        configuration["use_recovered_hands"] = bool(configuration["use_recovered_hands"] and use_recovered_hands)
        self.configuration = configuration
        hashed = {key: value for key, value in configuration.items() if key not in OPTIONAL_PREPROCESSING_STEPS or value.get("enabled")}
        self.configuration_hash = compute_json_hash({"configuration": hashed, "version": PREPROCESSING_VERSION})[:16]
        self.cache_folder = Path(cache_folder) / self.configuration_hash if cache_folder else None
        if self.cache_folder:
            self.cache_folder.mkdir(parents=True, exist_ok=True)
            (self.cache_folder / "preprocessing_configuration.json").write_text(json.dumps(configuration, indent=1), encoding="utf-8")
        self.information: dict = {}
        self.keep_in_memory = bool(keep_in_memory)
        self.memory: dict = {}

    def cache_key(self, entry: dict) -> str:
        path = Path(entry["landmark_path"])
        status = path.stat()
        return compute_json_hash({"path": str(path), "size": status.st_size, "modified": int(status.st_mtime),
                                  "hand_source": entry.get("hand_source_path"), "fps": entry.get("frames_per_second"),
                                  "frame_size": [entry.get("frame_width_in_pixels"), entry.get("frame_height_in_pixels")],
                                  "configuration": self.configuration_hash})[:24]

    def prepare(self, entry: dict) -> tuple[NormalizedSequence | None, dict]:
        """(sequence or None, information {status, reason, time_base, frames, notes})."""
        if entry.get("status") != "available" or not entry.get("landmark_path"):
            return None, {"status": "unavailable", "reason": entry.get("failure_reason") or entry.get("status")}
        memory_key = (entry["dataset_name"], entry["clip_id"], entry["landmark_path"])
        if memory_key in self.memory:
            return self.memory[memory_key]
        result = self.prepare_from_disk(entry)
        if self.keep_in_memory:
            self.memory[memory_key] = result
        return result

    def prepare_from_disk(self, entry: dict) -> tuple[NormalizedSequence | None, dict]:
        cache_file = self.cache_folder / f"{entry['dataset_name']}_{entry['clip_id']}_{self.cache_key(entry)}.npz" if self.cache_folder else None
        if cache_file is not None and cache_file.exists():
            with np.load(cache_file) as stored:
                information = json.loads(str(stored["information"]))
                if information["status"] != "ready":
                    return None, information
                arrays = {key: stored[key] for key in stored.files if key != "information"}
            return NormalizedSequence.from_arrays(arrays, self.configuration["joint_selection"], information["notes"]), information
        sequence, information = self.prepare_without_cache(entry)
        if cache_file is not None:
            arrays = sequence.to_arrays() if sequence is not None else {}
            temporary = cache_file.with_name(f".{cache_file.stem}.{os.getpid()}.npz")
            np.savez_compressed(temporary, information=np.array(json.dumps(information)), **arrays)
            os.replace(temporary, cache_file)
        return sequence, information

    def prepare_without_cache(self, entry: dict) -> tuple[NormalizedSequence | None, dict]:
        record = PoseClipRecord.from_dictionary(entry)
        try:
            clip = read_pose_clip(record, self.configuration["minimum_body_joint_visibility"])
        except (PoseDataError, OSError, ValueError) as error:
            return None, {"status": "unreadable", "reason": str(error), "notes": []}
        sequence = normalise_pose_clip(clip, self.configuration)
        sequence, trim_note = trim_rest_frames(sequence, self.configuration["rest_trimming"])
        if trim_note:
            sequence.notes = sequence.notes + [trim_note]
        sequence, time_base = resample_to_frame_rate(sequence, record.frames_per_second, self.configuration["temporal"])
        try:
            sequence, length_note = apply_sequence_length_policy(sequence, self.configuration["sequence_length"])
        except SequenceLengthError as error:
            return None, {"status": "length_policy", "reason": str(error), "notes": sequence.notes, "time_base": time_base}
        notes = sequence.notes + ([length_note] if length_note else [])
        sequence.notes = notes
        return sequence, {"status": "ready", "reason": None, "time_base": time_base, "frames": sequence.frame_count,
                          "normalization_reliable": sequence.normalization_reliable, "notes": notes,
                          "masks_inferred": clip.masks_inferred, "hand_source_inferred": clip.hand_source_inferred}


class MVSDataset:
    """torch-style Dataset (no torch import needed here) over READY entries."""

    def __init__(self, entries: list[dict], store: PreparedSequenceStore, schema: FeatureSchema, standardizer: FeatureStandardizer | None,
                 vocabulary: GlossVocabulary | None, augmentation: dict | None, seed: int, minimum_input_frames=None):
        self.entries, self.store, self.schema, self.standardizer = entries, store, schema, standardizer
        self.vocabulary, self.augmentation, self.seed = vocabulary, augmentation, seed
        self.minimum_input_frames = minimum_input_frames
        self.epoch = 0
        self.part_of_joint = np.asarray(schema.selection.part_of_joint)

    def __len__(self) -> int:
        return len(self.entries)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def lengths(self) -> list[int]:
        return [int(entry["prepared_frames"]) for entry in self.entries]

    def prepared_sample(self, index: int):
        entry = self.entries[index]
        sequence, information = self.store.prepare(entry)
        if sequence is None:
            raise PoseDataError(f"{entry['clip_id']} is not ready: {information}")
        targets = self.vocabulary.encode(entry["gloss_sequence"]) if self.vocabulary is not None and entry.get("gloss_sequence") \
            and all(self.vocabulary.contains(g) for g in entry["gloss_sequence"]) else []
        return entry, sequence, targets

    def __getitem__(self, index: int | tuple[int, int]) -> dict:
        # Persistent workers keep their own dataset copy, which never sees set_epoch. The sampler then sends the
        # current epoch with each index (include_epoch) so the per-clip augmentation seed stays right.
        epoch, index = (int(index[0]), int(index[1])) if isinstance(index, tuple) else (self.epoch, index)
        entry, sequence, targets = self.prepared_sample(index)
        applied = []
        if self.augmentation:
            generator = create_augmentation_generator(self.seed, epoch, index)
            minimum = self.minimum_input_frames(targets) if self.minimum_input_frames and targets else 1
            sequence, applied = augment_sequence(sequence, self.augmentation, generator, self.part_of_joint, minimum,
                                                 self.schema.selection.bone_edges)
        features, valid = extract_features(sequence, self.schema)
        if self.standardizer is not None:
            features = self.standardizer.apply(features, valid)
        return {"features": features, **sample_metadata(entry, sequence, targets, applied)}


def sample_metadata(entry, sequence, targets, applied):
    return {"targets": targets, "clip_id": entry["clip_id"], "signer_id": entry["signer_id"],
            "sentence_id": entry["sentence_id"], "reference_gloss_sequence": entry.get("gloss_sequence") or [],
            "reference_urdu_text": entry.get("urdu_text"),
            "quality_metadata": {"quality_tier": entry.get("quality_tier"),
                                 "normalization_reliable": sequence.normalization_reliable, "augmentations": applied}}


def fit_standardizer(entries: list[dict], store: PreparedSequenceStore, schema: FeatureSchema, settings: dict) -> FeatureStandardizer:
    """Statistics from the given TRAINING entries only (unaugmented, valid entries only)."""
    standardizer = FeatureStandardizer(schema, settings["minimum_standard_deviation"], settings["clipping_standard_deviations"], settings["enabled"])
    for entry in entries:
        sequence, _ = store.prepare(entry)
        if sequence is not None:
            standardizer.accumulate(*extract_features(sequence, schema))
    standardizer.finalise({"clips": len(entries), "clip_ids_hash": compute_json_hash(sorted(e["clip_id"] for e in entries))[:16],
                           "signers": sorted({e["signer_id"] for e in entries})})
    return standardizer
