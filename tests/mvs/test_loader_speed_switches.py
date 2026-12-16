"""Speed switches must not change what the model sees: persistent workers keep the per-epoch augmentation,
the RAM preload returns the same arrays, and batched sentence scoring gives the same scores. SYNTHETIC data."""

import numpy as np
import pytest
import torch

from raabta_mvs.batch_collation import LengthBucketBatchSampler, collate_batch
from raabta_mvs.configuration import TrainingConfigurationError, load_training_configuration
from raabta_mvs.ctc_decoding import compute_ctc_log_likelihoods, compute_ctc_log_likelihoods_for_batch
from raabta_mvs.data_augmentation import DEFAULT_AUGMENTATION
from raabta_mvs.dataset import MVSDataset
from raabta_mvs.feature_extraction import build_feature_schema
from raabta_mvs.pose_preprocessing import NormalizedSequence


class StandInStore:
    def __init__(self, lengths):
        generator = np.random.default_rng(0)
        self.sequences = {}
        for index, length in enumerate(lengths):
            mask = np.ones((length, 89), dtype=bool)
            self.sequences[str(index)] = NormalizedSequence(generator.normal(size=(length, 89, 2)).astype(np.float32), mask, mask.copy(),
                                                            np.ones((length, 4), dtype=bool), np.ones((length, 2), dtype=np.uint8), None,
                                                            np.arange(length), True, "compact_89_landmarks")

    def prepare(self, entry):
        return self.sequences[entry["clip_id"]], {"status": "ready"}


def build_dataset(lengths):
    entries = [{"clip_id": str(i), "signer_id": 1, "sentence_id": "1", "prepared_frames": n} for i, n in enumerate(lengths)]
    always = {key: (dict(value, probability=1.0) if isinstance(value, dict) and "probability" in value else value)
              for key, value in DEFAULT_AUGMENTATION.items()}
    return MVSDataset(entries, StandInStore(lengths), build_feature_schema("mvs_core"), None, None, always, seed=7)


def epoch_features(loader, sampler, dataset, epoch):
    sampler.set_epoch(epoch)
    dataset.set_epoch(epoch)
    return {tuple(batch["clip_ids"]): batch["features"].clone() for batch in loader}


def test_persistent_workers_augment_with_the_current_epoch():
    lengths = [30, 34, 38, 42, 46, 50]
    dataset = build_dataset(lengths)
    sampler = LengthBucketBatchSampler(lengths, 2, True, seed=3)
    reference = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_batch)
    expected = [epoch_features(reference, sampler, dataset, epoch) for epoch in (0, 1)]
    assert any(not torch.equal(expected[0][key], expected[1][key]) for key in expected[0] if key in expected[1]) or expected[0].keys() != expected[1].keys()

    tagged = LengthBucketBatchSampler(lengths, 2, True, seed=3, include_epoch=True)
    persistent = torch.utils.data.DataLoader(build_dataset(lengths), batch_sampler=tagged, collate_fn=collate_batch, num_workers=1,
                                             persistent_workers=True, prefetch_factor=2)
    for epoch in (0, 1):
        tagged.set_epoch(epoch)       # the workers' dataset copy is never told the epoch: it travels with each index
        observed = {tuple(batch["clip_ids"]): batch["features"] for batch in persistent}
        assert observed.keys() == expected[epoch].keys()
        assert all(torch.equal(observed[key], expected[epoch][key]) for key in observed)


def test_tagged_sampler_keeps_the_batches_of_the_wrapped_sampler():
    lengths = list(range(10, 60, 3))
    inner = LengthBucketBatchSampler(lengths, 4, True, seed=5, bucket_size_multiplier=2)
    tagged = LengthBucketBatchSampler(lengths, 4, True, seed=5, bucket_size_multiplier=2, include_epoch=True)
    inner.set_epoch(4)
    tagged.set_epoch(4)
    batches = list(tagged)
    assert len(tagged) == len(inner) and [[i for _, i in batch] for batch in batches] == inner.build_batches()
    assert {epoch for batch in batches for epoch, _ in batch} == {4}


def test_batched_sentence_scores_equal_per_sequence_scores():
    generator = torch.Generator().manual_seed(0)
    log_probabilities = torch.log_softmax(torch.randn(40, 5, 9, generator=generator), dim=-1)
    lengths = torch.tensor([40, 31, 12, 3, 25])
    targets = [[1, 2, 3], [4, 4], [5, 6, 7, 8, 1, 2], [], [2]]
    batched = compute_ctc_log_likelihoods_for_batch(log_probabilities, lengths, targets)
    for index, length in enumerate(lengths.tolist()):
        assert batched[index] == compute_ctc_log_likelihoods(log_probabilities[:, index], length, targets)


def test_loader_switches_are_validated():
    configuration = load_training_configuration(None, ["data.persistent_workers=true", "data.prefetch_factor=4", "data.preload_prepared_sequences=true"])
    assert configuration["data"]["persistent_workers"] and configuration["data"]["prefetch_factor"] == 4
    with pytest.raises(TrainingConfigurationError):
        load_training_configuration(None, ["data.prefetch_factor=0"])
