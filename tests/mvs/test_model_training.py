"""RaabtaMVS model, CTC loss handling, accumulation, checkpoints, resume, transfer and a synthetic overfit test."""

import math

import pytest

torch = pytest.importorskip("torch")

from raabta_mvs.batch_collation import LengthBucketBatchSampler, collate_batch  # noqa: E402
from raabta_mvs.checkpointing import load_checkpoint, restore_random_states, save_checkpoint, transfer_encoder_weights  # noqa: E402
from raabta_mvs.ctc_decoding import count_required_ctc_frames, greedy_decode  # noqa: E402
from raabta_mvs.experiment_pipeline import MinimumInputFrames  # noqa: E402
from raabta_mvs.feature_extraction import FeatureSchemaError, build_feature_schema, check_feature_schema_compatibility  # noqa: E402
from raabta_mvs.model import RaabtaMVS, count_trainable_parameters  # noqa: E402
from raabta_mvs.training import TrainingPhase, build_optimizer, compute_ctc_loss  # noqa: E402
from raabta_mvs.vocabulary import VocabularyError, build_vocabulary, check_vocabulary_compatibility  # noqa: E402

DIMENSION = 271


def make_batch(lengths, targets, dimension=DIMENSION, seed=0):
    generator = torch.Generator().manual_seed(seed)
    samples = [{"features": torch.randn(length, dimension, generator=generator).numpy(), "targets": target, "clip_id": f"c{i}",
                "signer_id": 1, "sentence_id": "1", "reference_gloss_sequence": [], "reference_urdu_text": "", "quality_metadata": {}}
               for i, (length, target) in enumerate(zip(lengths, targets))]
    return collate_batch(samples)


def test_default_model_shapes_lengths_and_parameter_count():
    model = RaabtaMVS(DIMENSION, 101)
    batch = make_batch([20, 13, 8], [[1, 2], [3], [4]])
    log_probabilities, output_lengths = model(batch["features"], batch["input_lengths"])
    assert log_probabilities.shape == (10, 3, 101) and output_lengths.tolist() == [10, 7, 4]
    assert torch.allclose(log_probabilities.exp().sum(-1), torch.ones(10, 3), atol=1e-4)
    parameters = count_trainable_parameters(model)
    assert 1_000_000 <= parameters <= 2_000_000
    assert MinimumInputFrames([5, 5], [1, 2]).output_length(13) == 7


def test_padding_does_not_change_valid_outputs_in_evaluation_mode():
    model = RaabtaMVS(DIMENSION, 11).eval()
    batch = make_batch([9, 25], [[1], [2]])
    alone = make_batch([9], [[1]])
    with torch.no_grad():
        together, _ = model(batch["features"], batch["input_lengths"])
        single, length = model(alone["features"], alone["input_lengths"])
    assert torch.allclose(together[:int(length[0]), 0], single[:, 0], atol=1e-5)


def test_ctc_alignment_rule_counts_repeats_and_invalid_samples_are_excluded():
    assert count_required_ctc_frames([1, 1, 2, 2, 2]) == 8 and count_required_ctc_frames([1, 2, 3]) == 3
    model = RaabtaMVS(DIMENSION, 6)
    batch = make_batch([20, 8], [[1, 2, 3], [1, 1, 1, 1, 1]])   # second: 4 output frames < 5 + 4 repeats
    log_probabilities, output_lengths = model(batch["features"], batch["input_lengths"])
    loss, valid, invalid = compute_ctc_loss(log_probabilities, output_lengths, batch)
    assert valid == 1 and invalid == 1 and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert not (batch["flattened_ctc_targets"] == 0).any() and batch["flattened_ctc_targets"].numel() == 8


def test_backward_and_optimizer_step_change_weights_and_a_frozen_encoder_stays_fixed():
    model = RaabtaMVS(DIMENSION, 6)
    batch = make_batch([20, 16], [[1, 2], [3]])
    training = {"adam_betas": [0.9, 0.999], "adam_epsilon": 1e-8}
    encoder_before = model.encoder.spatial_encoder.projection.weight.detach().clone()
    head_before = model.classifier.weight.detach().clone()
    optimizer = build_optimizer(model, TrainingPhase("warmup", 1, None, 1e-2, 0.0, 1.0, 1, None), training)
    loss, _, _ = compute_ctc_loss(*model(batch["features"], batch["input_lengths"]), batch)
    loss.backward()
    optimizer.step()
    assert torch.equal(encoder_before, model.encoder.spatial_encoder.projection.weight) and not torch.equal(head_before, model.classifier.weight)
    optimizer = build_optimizer(model, TrainingPhase("full", 1, 1e-3, 1e-3, 0.0, 1.0, 1, None), training)
    loss, _, _ = compute_ctc_loss(*model(batch["features"], batch["input_lengths"]), batch)
    loss.backward()
    optimizer.step()
    assert not torch.equal(encoder_before, model.encoder.spatial_encoder.projection.weight)


def test_gradient_accumulation_matches_one_large_batch():
    torch.manual_seed(0)
    reference = RaabtaMVS(DIMENSION, 6, {"projection_dropout": 0.0, "temporal_dropout": 0.0, "lstm_dropout": 0.0, "classifier_dropout": 0.0})
    copy = RaabtaMVS(DIMENSION, 6, reference.configuration)
    copy.load_state_dict(reference.state_dict())
    whole = make_batch([16, 16, 16, 16], [[1, 2], [3], [4, 5], [1]], seed=3)
    loss, _, _ = compute_ctc_loss(*reference(whole["features"], whole["input_lengths"]), whole)
    loss.backward()
    for half in (slice(0, 2), slice(2, 4)):
        targets = whole["target_sequences"][half]
        part = make_batch([16, 16], targets, seed=3)
        part["features"] = whole["features"][half]
        part_loss, _, _ = compute_ctc_loss(*copy(part["features"], part["input_lengths"]), part)
        (part_loss / 2).backward()
    for first, second in zip(reference.parameters(), copy.parameters()):
        assert torch.allclose(first.grad, second.grad, atol=1e-5)


def test_checkpoint_round_trip_is_safe_and_restores_random_states(tmp_path):
    model = RaabtaMVS(DIMENSION, 6)
    optimizer = torch.optim.AdamW(model.parameters())
    path = save_checkpoint(tmp_path / "best.pt", model, {"note": "test", "values": [1, 2]}, optimizer=optimizer, epoch=3, global_step=7)
    expected = torch.rand(3)
    loaded = load_checkpoint(path)
    assert loaded["epoch"] == 3 and loaded["metadata"]["values"] == [1, 2] and "optimizer_state_dict" in loaded
    restore_random_states(loaded["random_number_generator_states"], loaded["metadata"]["python_random_states"])
    assert torch.equal(torch.rand(3), expected)
    copy = RaabtaMVS(DIMENSION, 6)
    copy.load_state_dict(loaded["model_state_dict"])
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), copy.state_dict().values()))
    assert not list(tmp_path.glob(".*writing"))


def test_encoder_transfer_replaces_the_head_and_checks_compatibility():
    source = RaabtaMVS(DIMENSION, 40)
    target = RaabtaMVS(DIMENSION, 12)
    head = target.classifier.weight.detach().clone()
    report = transfer_encoder_weights(source.state_dict(), target)
    assert torch.equal(target.encoder.recurrent_encoder.weight_ih_l0, source.encoder.recurrent_encoder.weight_ih_l0)
    assert torch.equal(target.classifier.weight, head) and target.classifier.out_features == 12 and "classifier" in report["not_transferred"]
    with pytest.raises(ValueError, match="do not match"):
        transfer_encoder_weights(RaabtaMVS(664, 12).state_dict(), target)
    with pytest.raises(FeatureSchemaError):
        check_feature_schema_compatibility(build_feature_schema("mvs_core").describe(), build_feature_schema("mvs_enhanced").describe())
    with pytest.raises(VocabularyError, match="mismatch"):
        check_vocabulary_compatibility(build_vocabulary("psl", [["A"]]), build_vocabulary("psl", [["A", "B"]]))


def test_length_bucketing_is_deterministic_per_epoch_and_covers_every_clip():
    sampler = LengthBucketBatchSampler([5, 9, 3, 7, 11, 2, 8], 3, True, seed=1, bucket_size_multiplier=2)
    sampler.set_epoch(4)
    first = sampler.build_batches()
    assert first == sampler.build_batches() and sorted(i for batch in first for i in batch) == list(range(7))
    sampler.set_epoch(5)
    assert sampler.build_batches() != first or len(first) == 1


def test_synthetic_overfit_learns_the_sequences():
    """Implementation check only (synthetic data), not PSL recognition quality."""
    torch.manual_seed(0)
    model = RaabtaMVS(8, 4, {"projection_dimension": 32, "temporal_channels": 32, "lstm_hidden_dimension": 16, "projection_dropout": 0.0,
                             "temporal_dropout": 0.0, "lstm_dropout": 0.0, "classifier_dropout": 0.0})
    samples, targets = [], [[1, 2], [2, 3], [3, 1, 2], [1, 3]]
    for target in targets:
        frames = []
        for token in target:
            frame = [0.0] * 8
            frame[token] = 1.0
            frames += [frame] * 6
        samples.append({"features": torch.tensor(frames).numpy(), "targets": target, "clip_id": "x", "signer_id": 0, "sentence_id": "0",
                        "reference_gloss_sequence": [], "reference_urdu_text": "", "quality_metadata": {}})
    batch = collate_batch(samples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    first = None
    for _ in range(150):
        loss, _, _ = compute_ctc_loss(*model(batch["features"], batch["input_lengths"]), batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        first = first if first is not None else float(loss.detach())
    model.eval()
    with torch.no_grad():
        decoded = greedy_decode(*model(batch["features"], batch["input_lengths"]))
    assert float(loss.detach()) < 0.2 * first and decoded == targets and math.isfinite(float(loss.detach()))


def test_auto_uses_native_cuda_precision_even_when_bf16_emulation_is_available(monkeypatch):
    from raabta_mvs.training import select_mixed_precision

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: [(7, 5), (8, 0)][device.index])
    assert select_mixed_precision("auto", torch.device("cuda:0")) == (torch.float16, True)
    assert select_mixed_precision("auto", torch.device("cuda:1")) == (torch.bfloat16, False)
    assert select_mixed_precision("bf16", torch.device("cuda:0")) == (torch.bfloat16, False)
    assert select_mixed_precision("auto", torch.device("cpu")) == (None, False)
