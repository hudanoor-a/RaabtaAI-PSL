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
from raabta_mvs.graph_encoder import build_compact_adjacency
from raabta_mvs.hyper_gcn_mti import (HYPER_GCN_MTI, VERTEX_TOPK, WIDTH, CycleFC, HyperGCNBlock, MTIBlock,
                                      mean_hypergraph_messages, nearest_memberships)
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


def test_incidence_uses_vertex_choices_and_both_degree_normalizers():
    relations = torch.tensor([[[[0.0], [1.0], [3.0], [3.1]]]])
    eligible = torch.tensor([[True, True, True, False]])
    incidence = nearest_memberships(relations, eligible, torch.eye(4, dtype=torch.bool), neighbors=2)[0, 0]
    weights = torch.softmax(torch.tensor([0.0, -1.0]), dim=0)
    far_weights = torch.softmax(torch.tensor([0.0, -2.0]), dim=0)
    expected = torch.tensor([[weights[0], weights[1], 0, 0],
                             [weights[1], weights[0], 0, 0],
                             [0, far_weights[1], far_weights[0], 0],
                             [0, 0, 0, 0]])
    torch.testing.assert_close(incidence, expected)
    assert not torch.equal(incidence, incidence.T)

    values = torch.tensor([[2.0], [4.0], [10.0], [1000.0]])
    valid = expected[:3, :3]
    reference = torch.linalg.inv(torch.diag(valid.sum(1))) @ valid @ torch.linalg.inv(torch.diag(valid.sum(0))) @ valid.T
    messages = mean_hypergraph_messages(incidence, values)
    torch.testing.assert_close(messages[:3], reference @ values[:3])
    assert messages[3].item() == 0


def test_spatial_block_wrist_bridges_and_virtual_connections():
    selection = build_feature_schema(HYPER_GCN_FEATURE_SCHEMA).selection
    adjacency = build_compact_adjacency(selection)
    index = selection.joint_indices.index
    assert adjacency[index(15), index(33)] == adjacency[index(16), index(54)] == 1
    assert adjacency[index(15), index(54)] == adjacency[index(16), index(33)] == 0
    block = HyperGCNBlock(adjacency, VERTEX_TOPK).eval()
    assert not block.topology[89:, :89].any()
    torch.testing.assert_close(block.topology[89:, 89:], torch.eye(4))
    with torch.no_grad():
        block.relations.weight.zero_()
        block.relations.bias.zero_()
    inputs = torch.zeros(2, 89, WIDTH)
    usable = torch.zeros(2, 89, dtype=torch.bool)
    usable[0, index(15)] = True  # the only physical vertex attends to itself and the four eligible virtual vertices
    output = block(inputs, usable)
    assert output.shape == inputs.shape and not output[~usable].any()
    output[0, index(15), 0].backward()
    assert block.virtual.grad.abs().sum() > 0


def test_cycle_fc_centered_offsets_do_not_wrap_or_use_masked_sources():
    cycle = CycleFC(5)
    with torch.no_grad():
        cycle.project.weight.copy_(torch.eye(WIDTH))
        cycle.project.bias.zero_()
    values = torch.arange(1, 5, dtype=torch.float32).view(1, 4, 1, 1).expand(1, 4, 2, WIDTH)
    usable = torch.ones(1, 4, 2, dtype=torch.bool)
    usable[0, 1, 0] = False
    values = values.clone()
    values[:, :, 1] += 100
    shifted = cycle(values, usable)
    assert shifted[0, 0, 0, :5].tolist() == [0, 0, 1, 0, 3]
    assert shifted[0, 0, 1, :5].tolist() == [0, 0, 101, 102, 103]
    assert shifted[0, -1, 1, :5].tolist() == [102, 103, 104, 0, 0]


def test_model_time_padding_empty_frame_and_ctc_backward():
    torch.manual_seed(3)
    schema = build_feature_schema(HYPER_GCN_FEATURE_SCHEMA)
    cfg = {"family": HYPER_GCN_MTI, "hyper_gcn_frame_chunk_size": 4, "hyper_gcn_incidence": VERTEX_TOPK}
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


@pytest.mark.parametrize("width", [1, 3, 5])
@pytest.mark.parametrize("time", [1, 6])
def test_cycle_fc_matches_shift_and_projection_reference_including_gradients(width, time):
    torch.manual_seed(42)
    block = CycleFC(width)
    values = torch.randn(2, time, 3, WIDTH, requires_grad=True)
    usable = torch.rand(2, time, 3) > 0.25
    expected_inputs = torch.zeros_like(values)
    for t in range(time):
        for channel in range(WIDTH):
            source = t + channel % width - width // 2
            if 0 <= source < time:
                expected_inputs[:, t, :, channel] = values[:, source, :, channel].masked_fill(~usable[:, source], 0)
    actual = block(values, usable)
    expected = block.project(expected_inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    probe = torch.randn_like(actual)
    actual_gradient, = torch.autograd.grad(actual, values, grad_outputs=probe)
    expected_gradient, = torch.autograd.grad(expected, values, grad_outputs=probe)
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_auto_precision_uses_native_bf16_and_old_disabled_scalers_can_resume(monkeypatch):
    from raabta_mvs import training

    device = torch.device("cuda")
    monkeypatch.setattr(training, "native_bf16_supported", lambda _: False)
    assert training.select_mixed_precision("auto", device) == (torch.float16, True)
    monkeypatch.setattr(training, "native_bf16_supported", lambda _: True)
    assert training.select_mixed_precision("auto", device) == (torch.bfloat16, False)

    class Scaler:
        def __init__(self, device, enabled):
            self.loaded = None

        def load_state_dict(self, values):
            assert values
            self.loaded = values

    monkeypatch.setattr(torch.amp, "GradScaler", Scaler)
    assert training.create_gradient_scaler(True, {}).loaded is None
    assert training.create_gradient_scaler(True, {"scale": 128}).loaded == {"scale": 128}


@pytest.mark.parametrize("time", [1, 7])
def test_fused_mti_matches_three_cycle_branches_including_parameter_gradients(time):
    torch.manual_seed(22)
    block = MTIBlock()
    joints = torch.randn(2, time, 3, WIDTH, requires_grad=True)
    usable = torch.rand(2, time, 3) > 0.2
    reference = sum(branch(joints, usable) for branch in block.branches)
    fused = block.fused_projection(joints.masked_fill(~usable[..., None], 0))
    torch.testing.assert_close(fused, reference, atol=2e-6, rtol=1e-5)
    probe = torch.randn_like(fused)
    inputs = (joints, *(parameter for branch in block.branches for parameter in branch.parameters()))
    reference_gradients = torch.autograd.grad(reference, inputs, grad_outputs=probe)
    fused_gradients = torch.autograd.grad(fused, inputs, grad_outputs=probe)
    for actual, expected in zip(fused_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-5)


def test_mixed_precision_messages_match_fp32_with_empty_rows_and_rare_edges():
    incidence = torch.tensor([[[[0.8, 0.2, 0, 0], [0.9, 0, 0.1, 0],
                                [0, 0, 1e-6, 0], [0, 0, 0, 0]]]], requires_grad=True)
    values = torch.randn(1, 1, 4, 16, generator=torch.Generator().manual_seed(11), requires_grad=True)
    actual = mean_hypergraph_messages(incidence, values, torch.float16)
    expected = mean_hypergraph_messages(incidence, values)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    actual.square().sum().backward()
    assert torch.isfinite(incidence.grad).all()
    assert torch.isfinite(values.grad).all()
