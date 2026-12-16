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


def build_dataset(lengths, preset="mvs_core"):
    entries = [{"clip_id": str(i), "signer_id": 1, "sentence_id": "1", "prepared_frames": n} for i, n in enumerate(lengths)]
    # every transform the device path covers; the v3 arm shift and low framing are refused there and stay off
    always = {key: (dict(value, probability=1.0) if isinstance(value, dict) and "probability" in value
                    and key not in ("arm_position_shift", "low_framing") else value)
              for key, value in DEFAULT_AUGMENTATION.items()}
    return MVSDataset(entries, StandInStore(lengths), build_feature_schema(preset), None, None, always, seed=7)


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
    with pytest.raises(TrainingConfigurationError, match="compile_spatial_encoder"):
        load_training_configuration(None, ["training.compile_eager_random=true"])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("preset", ["mvs_core", "mvs_core_hand_shape"])
def test_packed_augmentation_matches_numpy(device, preset):
    from raabta_mvs.device_batches import DeviceBatches
    from raabta_mvs.dataset import fit_standardizer

    lengths = [2, 8, 20, 45, 60, 72, 79]
    dataset = build_dataset(lengths, preset)
    left, right = dataset.schema.hand_positions()
    for number, seq in enumerate(dataset.store.sequences.values()):
        seq.joint_mask[::2, 15] = False
        seq.joint_mask[::3, 27:48] = False
        seq.part_mask[::3, 1] = False
        seq.joint_mask[::5, right[number % 21]] = False        # one missing finger joint hides that frame's right-hand shape
        if number == 3:
            seq.joint_mask[:, left[7]] = False                  # a hand never complete: no shape for the whole clip
        if number == 4:
            seq.positions[:, right, :] = seq.positions[:, right[:1], :]   # palm length 0: no shape for the whole clip
    fold = load_training_configuration("configs/mvs_training_folds.yaml")
    dataset.standardizer = fit_standardizer(dataset.entries, dataset.store, dataset.schema, fold["standardization"])
    sampler = LengthBucketBatchSampler(lengths, 3, True, seed=3)
    loader = DeviceBatches(dataset, sampler, torch.device(device))
    for epoch, settings in enumerate([dataset.augmentation, fold["augmentation"], None]):
        dataset.set_epoch(epoch)
        dataset.augmentation = settings
        sampler.set_epoch(epoch)
        seen = []
        for batch in loader:
            seen.extend(batch["clip_ids"])
            reference = collate_batch([dataset[int(index)] for index in batch["clip_ids"]])
            for key in reference:
                if torch.is_tensor(reference[key]):
                    torch.testing.assert_close(batch[key].cpu(), reference[key], atol=1e-6, rtol=1e-6)
                else:
                    assert batch[key] == reference[key]
        assert sorted(seen) == list(map(str, range(len(lengths))))


@pytest.mark.parametrize("preset", ["mvs_core", "mvs_core_hand_shape"])
def test_device_batches_use_original_order_and_cache_validation(preset):
    from raabta_mvs.experiment_pipeline import build_data_loader

    cfg = load_training_configuration(None, ["data.device_batches=true", "data.persistent_workers=true"])
    dataset = build_dataset([8, 13, 17, 21, 33], preset)
    for shuffle in (True, False):
        if not shuffle:
            dataset.augmentation = None
        batches, sampler = build_data_loader(dataset, 2, shuffle, cfg, torch.device("cpu"))
        for epoch in (0, 1):
            dataset.set_epoch(epoch)
            sampler.set_epoch(epoch)
            actual = list(batches)
            assert len(actual) == len(sampler)
            for indices, batch in zip(sampler, actual):
                expected = collate_batch([dataset[index] for index in indices])
                assert batch["clip_ids"] == expected["clip_ids"]
                torch.testing.assert_close(batch["features"], expected["features"])
        if not shuffle:
            assert actual[0]["features"] is next(iter(batches))["features"]
    with pytest.raises(TrainingConfigurationError, match="device_batches"):
        load_training_configuration(None, ["data.device_batches=1"])


def test_device_batches_respect_ctc_minimum_and_speed_cap():
    from raabta_mvs.device_batches import DeviceBatches
    from raabta_mvs.vocabulary import GlossVocabulary

    dataset = build_dataset([11, 20])
    dataset.vocabulary = GlossVocabulary("psl", ("a", "b"))
    dataset.minimum_input_frames = lambda targets: 10
    for entry in dataset.entries:
        entry["gloss_sequence"] = ["a", "b", "b"]
    sampler = LengthBucketBatchSampler(dataset.lengths(), 2, False, seed=3)
    loader = DeviceBatches(dataset, sampler, torch.device("cpu"))
    for speed, expected in ((2., [11, 10]), (0.5, [18, 20])):
        dataset.augmentation["temporal_speed"] = dict(probability=1., minimum=speed, maximum=speed, maximum_output_frames=18)
        actual = next(iter(loader))
        reference = collate_batch([dataset[0], dataset[1]])
        assert actual["input_lengths"].tolist() == expected
        for key in ("features", "input_lengths", "target_lengths", "flattened_ctc_targets"):
            torch.testing.assert_close(actual[key], reference[key])
    dataset.augmentation["unknown_transform"] = {"probability": 0.1}
    with pytest.raises(ValueError, match="unknown_transform"):
        DeviceBatches(dataset, sampler, torch.device("cpu"))


def test_hand_scale_uses_complete_frames_per_clip_before_padding():
    from raabta_mvs.device_batches import DeviceBatches

    dataset = build_dataset([4, 2, 3], "mvs_core_hand_shape")
    dataset.augmentation = None
    left, right = dataset.schema.hand_positions()
    for sequence in dataset.store.sequences.values():
        sequence.positions[:] = 0
        sequence.positions[:, left[9], 0] = [1, 3, 4, 8][:sequence.frame_count]
        sequence.positions[:, right[9], 0] = 1e-7
    dataset.store.sequences["0"].joint_mask[2:, left[20]] = False
    dataset.store.sequences["2"].joint_mask[:, left[1]] = False
    sampler = LengthBucketBatchSampler(dataset.lengths(), 3, False, 7, use_buckets=False)
    loader = DeviceBatches(dataset, sampler, torch.device("cpu"))
    actual = next(iter(loader))["features"]
    expected = collate_batch([dataset[i] for i in range(3)])["features"]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert actual[0, :, -2].tolist() == [1, 1, 0, 0]
    assert actual[0, :, 271 + 16].tolist() == [-0.5, -1.5, 0, 0]
    assert not actual[:, :, -1].any() and not actual[2, :, 271:].any()
    assert not actual[1, 2:].any()


def test_cache_evaluation_keeps_worker_training_and_only_reuses_fixed_inputs():
    from raabta_mvs.experiment_pipeline import build_data_loader

    cfg = load_training_configuration(None, ["data.cache_evaluation_batches=true", "data.persistent_workers=true"])
    dataset = build_dataset([11, 14, 17], "mvs_core_hand_shape")
    training, _ = build_data_loader(dataset, 2, True, cfg, torch.device("cpu"))
    assert isinstance(training, torch.utils.data.DataLoader) and training.persistent_workers
    augmented, _ = build_data_loader(dataset, 2, False, cfg, torch.device("cpu"))
    assert isinstance(augmented, torch.utils.data.DataLoader)
    dataset.augmentation = None
    state = torch.get_rng_state()
    cached, sampler = build_data_loader(dataset, 2, False, cfg, torch.device("cpu"))
    assert isinstance(cached, list)
    for batch, indices in zip(cached, sampler):
        ref = collate_batch([dataset[i] for i in indices])
        assert torch.equal(batch["features"], ref["features"])
    assert torch.equal(torch.get_rng_state(), state)
