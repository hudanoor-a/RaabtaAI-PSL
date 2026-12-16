"""Batch collation with dynamic padding, flattened CTC targets, and deterministic length-bucketed batching.

Pipeline position: DataLoader collate_fn and batch_sampler built by experiment_pipeline.py.

Feature arrays are zero-padded to the longest clip of the batch; `padding_mask` (True = padded step) is kept
separately. CTC targets are concatenated WITHOUT padding (the blank index is never used as padding).
Length bucketing: an epoch-seeded shuffle, then chunks of batch_size x bucket_size_multiplier clips sorted by
length and cut into batches, then the batch order shuffled. It groups by LENGTH only, never by signer, and the
same (seed, epoch) always gives the same batches. EpochTaggedBatchSampler wraps it and yields (epoch, index) pairs,
so a persistent DataLoader worker (whose dataset copy never sees set_epoch) still augments with the right epoch.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def collate_batch(samples: list[dict]) -> dict:
    lengths = torch.tensor([sample["features"].shape[0] for sample in samples], dtype=torch.long)
    dimension = samples[0]["features"].shape[1]
    features = torch.zeros(len(samples), int(lengths.max()), dimension, dtype=torch.float32)
    for index, sample in enumerate(samples):
        features[index, :sample["features"].shape[0]] = torch.from_numpy(np.ascontiguousarray(sample["features"]))
    padding_mask = torch.arange(features.size(1))[None, :] >= lengths[:, None]
    targets = [token for sample in samples for token in sample["targets"]]
    return {"features": features, "input_lengths": lengths, "padding_mask": padding_mask,
            "flattened_ctc_targets": torch.tensor(targets, dtype=torch.long),
            "target_lengths": torch.tensor([len(sample["targets"]) for sample in samples], dtype=torch.long),
            "target_sequences": [sample["targets"] for sample in samples],
            "clip_ids": [sample["clip_id"] for sample in samples], "signer_ids": [sample["signer_id"] for sample in samples],
            "sentence_ids": [sample["sentence_id"] for sample in samples],
            "reference_gloss_sequences": [sample["reference_gloss_sequence"] for sample in samples],
            "reference_urdu_texts": [sample["reference_urdu_text"] for sample in samples],
            "quality_metadata": [sample["quality_metadata"] for sample in samples]}


class LengthBucketBatchSampler:
    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool, seed: int, bucket_size_multiplier: int = 50,
                 use_buckets: bool = True):
        self.lengths, self.batch_size, self.shuffle, self.seed = list(lengths), batch_size, shuffle, seed
        self.bucket_size_multiplier, self.use_buckets = bucket_size_multiplier, use_buckets
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def build_batches(self) -> list[list[int]]:
        indices = list(range(len(self.lengths)))
        generator = random.Random(f"{self.seed}-batches-{self.epoch}")
        if self.shuffle:
            generator.shuffle(indices)
        if self.use_buckets:
            chunk = self.batch_size * self.bucket_size_multiplier
            ordered = []
            for start in range(0, len(indices), chunk):
                ordered.extend(sorted(indices[start:start + chunk], key=lambda index: self.lengths[index]))
            indices = ordered
        batches = [indices[start:start + self.batch_size] for start in range(0, len(indices), self.batch_size)]
        if self.shuffle:
            generator.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self.build_batches())

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class EpochTaggedBatchSampler:
    """Same batches as the wrapped sampler, each index paired with the sampler's current epoch: [(epoch, index), ...]."""

    def __init__(self, sampler: LengthBucketBatchSampler):
        self.sampler = sampler

    def set_epoch(self, epoch: int) -> None:
        self.sampler.set_epoch(epoch)

    def __iter__(self):
        epoch = self.sampler.epoch
        return iter([[(epoch, index) for index in batch] for batch in self.sampler.build_batches()])

    def __len__(self) -> int:
        return len(self.sampler)
