"""Regression checks for the fixed PSL protocol and structured CSLR encoder."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from raabta_mvs.batch_collation import collate_batch
from raabta_mvs.dataset_splitting import (PARTITIONS, PSL_SIGNER_FOLDS, PSL_SIX_FOLD, SplitError,
                                          compute_split_hash, create_split_manifest, load_split_manifest, write_split_manifest)
from raabta_mvs.experiment_pipeline import MinimumInputFrames
from raabta_mvs.feature_extraction import (HYPER_GCN_FEATURE_SCHEMA, FeatureStandardizer, build_feature_schema, extract_features)
from raabta_mvs.hyper_gcn_mti import HYPER_GCN_MTI, WIDTH, CycleFC
from raabta_mvs.model import RaabtaMVS
from raabta_mvs.pose_loading import read_pose_file
from raabta_mvs.pose_preprocessing import normalise_pose_clip
from raabta_mvs.synthetic_data import synthetic_gloss_name, write_synthetic_pose_dataset
from raabta_mvs.training import compute_ctc_loss


def test_fixed_folds_and_rehashed_signer_mismatch(tmp_path):
    inventory = [{"clip_id": str(i), "dataset_name": "psl", "signer_id": i, "sentence_id": "1",
                  "status": "extraction_failed" if i == 12 else "available"} for i in range(1, 13)]
    split = create_split_manifest(inventory, "psl", PSL_SIX_FOLD, 0)
    path = tmp_path / "split.json"
    write_split_manifest(split, path)
    assert load_split_manifest(path, inventory) == split
    assert [fold["fold_index"] for fold in split["folds"]] == list(range(6))
    for fold, expected in zip(split["folds"], PSL_SIGNER_FOLDS):
        assert [tuple(fold["signers"][part]) for part in PARTITIONS] == list(expected)
        assert list(fold["clip_counts"].values()) == [8, 2, 2]
    assert sorted(signer for fold in split["folds"] for signer in fold["signers"]["test"]) == list(range(1, 13))
    clips = split["folds"][0]["clips"]
    clips["train"][0], clips["test"][0] = clips["test"][0], clips["train"][0]
    split["split_hash"] = compute_split_hash(split)
    write_split_manifest(split, path)
    with pytest.raises(SplitError, match="clips do not match"):
        load_split_manifest(path, inventory)


def test_structured_feature_masks_and_training_only_statistics(tmp_path):
    schema = build_feature_schema(HYPER_GCN_FEATURE_SCHEMA)
    path, = write_synthetic_pose_dataset(tmp_path, "psl", [1], {"1": [synthetic_gloss_name(0)]}, 2,
                                         missing_left_hand_fraction=0)
    raw = np.load(path)
    raw[1, 132:195:3] = -0.01  # left hand is outside the frame but inside the legacy pose tolerance
    np.save(path, raw)
    sequence = normalise_pose_clip(read_pose_file(path), {"strict_hand_frame_bounds": True})
    left = schema.hand_positions()[0]
    assert sequence.joint_mask[0, left].all() and not sequence.joint_mask[1, left].any()
    observed = sequence.observed_joint_mask.copy()
    observed[2, left[0]] = False  # simulate interpolation of the wrist
    features, valid = extract_features(replace(sequence, observed_joint_mask=observed), schema)
    joints = features.reshape(-1, 89, 10)
    assert not joints[0, :, 5:6].any() and not joints[0, :, 9].any()
    assert not joints[1, left].any()
    assert not joints[2, left, 8:].any()
    assert list(joints[2, left[0], 6:8]) == [0, 1]
    scaler = FeatureStandardizer(schema)
    scaler.accumulate(features[:2], valid[:2])
    scaler.finalise({"partition": "train"})
    np.testing.assert_array_equal(scaler.count, valid[:2].sum(axis=0))
    standardized = scaler.apply(features, valid)
    assert not standardized[~valid].any()
    np.testing.assert_array_equal(standardized[:, schema.binary_columns()], features[:, schema.binary_columns()])


def test_cycle_fc_centered_offsets_do_not_wrap_or_use_masked_sources():
    cycle = CycleFC(5)
    with torch.no_grad():
        cycle.project.weight.copy_(torch.eye(WIDTH))
        cycle.project.bias.zero_()
    values = torch.arange(1, 5, dtype=torch.float32).view(1, 4, 1, 1).expand(1, 4, 2, WIDTH)
    usable = torch.ones(1, 4, 2, dtype=torch.bool)
    usable[0, 1, 0] = False
    shifted = cycle(values, usable)
    assert shifted[0, 0, 0, :5].tolist() == [0, 0, 1, 0, 3]
    assert shifted[0, 0, 1, :5].tolist() == [0, 0, 1, 2, 3]
    assert shifted[0, -1, 1, :5].tolist() == [2, 3, 4, 0, 0]


def test_model_time_padding_empty_frame_and_ctc_backward():
    torch.manual_seed(3)
    schema = build_feature_schema(HYPER_GCN_FEATURE_SCHEMA)
    cfg = {"family": HYPER_GCN_MTI, "hyper_gcn_frame_chunk_size": 4}
    model = RaabtaMVS(schema.dimension, 3, cfg, schema.describe()).eval()
    features = torch.randn(3, 6, 89, 10)
    features[..., 6:8] = 1  # padded frames deliberately have apparent observations
    features[0, 1, :, 6:8] = 0
    features[1, :, 27:69, 6:8] = 0
    lengths = torch.tensor([3, 6, 2])
    flat = features.flatten(2)
    with torch.no_grad():
        batched, actual_lengths = model(flat, lengths)
        single, _ = model(flat[:1, :3], lengths[:1])
        encoded, _ = model.encoder(flat, lengths)
    torch.testing.assert_close(batched[:3, 0], single[:, 0], atol=1e-5, rtol=1e-5)
    assert batched.shape == (6, 3, 3) and batched.dtype == torch.float32
    assert not encoded[0, 1].any() and not encoded[0, 3:].any()
    assert torch.equal(lengths, actual_lengths) and torch.equal(lengths, model.compute_output_lengths(lengths))
    assert MinimumInputFrames.from_model_configuration(cfg)([1, 1]) == 3

    targets = [[1, 1], [], [1, 1]]
    samples = [{"features": flat[i, :length].numpy(), "targets": targets[i], "clip_id": str(i), "signer_id": i,
                "sentence_id": "1", "reference_gloss_sequence": [], "reference_urdu_text": "", "quality_metadata": {}}
               for i, length in enumerate(lengths)]
    model.train()
    batch = collate_batch(samples)
    log_probs, lengths = model(batch["features"], batch["input_lengths"])
    loss, valid, invalid = compute_ctc_loss(log_probs, lengths, batch)
    assert (valid, invalid) == (1, 2) and loss.isfinite()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
