"""v3 accuracy switches: part tokens, hand-shape branch, hand-path centring, arm position and low-framing augmentation,
weight averaging, cosine schedule and the v3 configs. SYNTHETIC data only, CPU, fast."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from raabta_mvs.batch_collation import collate_batch
from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.data_augmentation import DEFAULT_AUGMENTATION, augment_sequence, create_augmentation_generator
from raabta_mvs.feature_extraction import (HAND_SHAPE_WIDTH, FeatureStandardizer, build_feature_schema, compute_hand_shape,
                                           extract_features, rebuild_feature_schema)
from raabta_mvs.graph_encoder import PartTokenReadout
from raabta_mvs.landmark_schema import JOINT_SELECTIONS
from raabta_mvs.learning_rate_schedules import build_cosine_with_warmup_scheduler, compute_cosine_with_warmup_factor, step_scheduler
from raabta_mvs.model import RaabtaMVS
from raabta_mvs.pose_preprocessing import NormalizedSequence
from raabta_mvs.weight_averaging import ExponentialMovingAverage, averaged_weights, build_weight_average

REPOSITORY = Path(__file__).resolve().parents[2]
SELECTION = JOINT_SELECTIONS["compact_89_landmarks"]
PARTS = np.asarray(SELECTION.part_of_joint)
LEFT_HAND, RIGHT_HAND = SELECTION.positions_of_part("left_hand"), SELECTION.positions_of_part("right_hand")
SMALL = {"graph_channels": [8, 12], "projection_dimension": 16, "temporal_channels": 16, "lstm_hidden_dimension": 8,
         "part_token_dimension": 8, "hand_shape_dimension": 8, "graph_dropout": 0.0}


def make_sequence(frames=30, seed=0):
    """Random skeleton below the shoulders (y grows downwards), every joint valid."""
    generator = np.random.default_rng(seed)
    positions = generator.normal(0, 0.4, size=(frames, len(PARTS), 2))
    positions[:, :, 1] = np.abs(positions[:, :, 1])
    positions[:, [11, 12]] = [[0.5, 0.0], [-0.5, 0.0]]
    for hand, wrist in ((LEFT_HAND, 15), (RIGHT_HAND, 16)):
        positions[:, hand] = positions[:, [wrist]] + generator.normal(0, 0.1, size=(frames, 21, 2))
        positions[:, hand[0]] = positions[:, wrist]
    mask = np.ones((frames, len(PARTS)), dtype=bool)
    return NormalizedSequence(positions.astype(np.float32), mask, mask.copy(), np.ones((frames, 4), dtype=bool),
                              np.ones((frames, 2), dtype=np.uint8), None, np.arange(frames), True, SELECTION.name)


def make_features(schema, batch=2, frames=9, seed=0):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(batch, frames, schema["dimension"], generator=generator)
    for group in ("joint_validity", "part_validity", "hand_shape_validity"):
        if group in schema["group_column_ranges"]:
            start, end = schema["group_column_ranges"][group]
            features[..., start:end] = 1
    return features


# ---- 1. part tokens ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("readout", ["part_concat", "part_attention"])
def test_part_readout_ignores_padding_and_invalid_joints_and_trains(readout):
    schema = build_feature_schema("mvs_core").describe()
    configuration = dict(SMALL, spatial_encoder="ctr_gcn_stja", graph_readout=readout, part_dropout=0.2)
    model = RaabtaMVS(schema["dimension"], 5, configuration, schema).eval()
    spatial = model.encoder.spatial_encoder
    features = make_features(schema)
    left_hand_validity = [spatial.validity.start + int(joint) for joint in LEFT_HAND]
    features[..., left_hand_validity] = 0                    # the left hand is lost
    lengths = torch.tensor([5, 9])
    original, output_lengths = model(features, lengths)
    modified = features.clone()
    for joint in LEFT_HAND:                                  # values of invalid joints and padded frames never matter
        modified[..., 2 * int(joint):2 * int(joint) + 2] = float("nan")
    modified[0, 5:] = float("nan")
    torch.testing.assert_close(model(modified, lengths)[0], original)
    assert output_lengths.tolist() == [3, 5]
    model.train()
    model(features, lengths)[0].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_a_lost_hand_leaves_the_other_part_tokens_unchanged_and_part_dropout_zeroes_whole_tokens():
    readout = PartTokenReadout(PARTS, 3, 4, 16, "part_concat")
    readout.output = torch.nn.Identity()                      # expose [4 tokens x 4 values, 4 presence flags]
    joints = torch.randn(2, 6, len(PARTS), 3)
    valid = torch.ones(2, 6, len(PARTS), dtype=torch.bool)
    full = readout(joints, valid)
    lost = valid.clone()
    lost[..., torch.as_tensor(LEFT_HAND)] = False
    partial = readout(joints.masked_fill(~lost.unsqueeze(-1), 0), lost)
    tokens, partial_tokens = full[..., :16].unflatten(-1, (4, 4)), partial[..., :16].unflatten(-1, (4, 4))
    torch.testing.assert_close(partial_tokens[:, :, [0, 2, 3]], tokens[:, :, [0, 2, 3]])
    assert torch.count_nonzero(partial_tokens[:, :, 1]) == 0 and partial[..., 16 + 1].eq(0).all() and full[..., 16 + 1].eq(1).all()
    keep = torch.tensor([[True, False, True, False], [True, True, True, True]])
    dropped = readout(joints, valid, keep)[..., :16].unflatten(-1, (4, 4))
    assert torch.count_nonzero(dropped[0, :, [1, 3]]) == 0 and torch.count_nonzero(dropped[1]) > 0


def test_part_dropout_never_runs_in_evaluation_and_drops_hands_and_face_in_training():
    schema = build_feature_schema("mvs_core_hand_shape").describe()
    configuration = dict(SMALL, spatial_encoder="ctr_gcn", graph_readout="part_concat", part_dropout=0.999, hand_shape_branch=True)
    spatial = RaabtaMVS(schema["dimension"], 5, configuration, schema).encoder.spatial_encoder
    captured = []
    spatial.readout.register_forward_hook(lambda module, inputs, output: captured.append(inputs[2]))
    features, padding = make_features(schema, frames=4), torch.zeros(2, 4, dtype=torch.bool)
    spatial.eval()(features, padding)
    spatial.train()(features, padding)
    assert captured[0] is None
    assert captured[1][:, 0].all() and not captured[1][:, 1:].any()   # body kept; hands and face dropped


def test_new_layers_do_not_change_the_initial_weights_of_the_shared_layers():
    schema = build_feature_schema("mvs_core_hand_shape").describe()
    torch.manual_seed(7)
    baseline = RaabtaMVS(schema["dimension"], 5, dict(SMALL, spatial_encoder="ctr_gcn_stja"), schema).state_dict()
    torch.manual_seed(7)
    v3 = RaabtaMVS(schema["dimension"], 5, dict(SMALL, spatial_encoder="ctr_gcn_stja", graph_readout="part_attention",
                                                hand_shape_branch=True), schema).state_dict()
    shared = [key for key in baseline if key in v3]
    assert any(key.startswith("encoder.recurrent_encoder") for key in shared) and "classifier.weight" in shared
    for key in shared:
        torch.testing.assert_close(v3[key], baseline[key])


def test_v3_switches_are_refused_where_they_cannot_work():
    core = build_feature_schema("mvs_core").describe()
    with pytest.raises(ValueError, match="part readout"):
        RaabtaMVS(core["dimension"], 5, dict(SMALL, spatial_encoder="ctr_gcn", part_dropout=0.1), core)
    with pytest.raises(ValueError, match="hand_shape groups"):
        RaabtaMVS(core["dimension"], 5, dict(SMALL, spatial_encoder="ctr_gcn", hand_shape_branch=True), core)
    with pytest.raises(ValueError, match="graph spatial_encoder"):
        RaabtaMVS(core["dimension"], 5, dict(SMALL, graph_readout="part_concat"), core)
    with pytest.raises(ValueError, match="graph_readout"):
        RaabtaMVS(core["dimension"], 5, dict(SMALL, spatial_encoder="ctr_gcn", graph_readout="max"), core)


# ---- 2. hand shape ----------------------------------------------------------------------------------------------

def test_hand_shape_is_wrist_relative_palm_scaled_and_mirrors_the_left_hand():
    schema = build_feature_schema("mvs_core_hand_shape")
    assert schema.dimension == 271 + 2 * HAND_SHAPE_WIDTH + 2 == 391 and HAND_SHAPE_WIDTH == 59
    sequence = make_sequence()
    # right hand = left hand mirrored about the body midline, then moved and scaled: the shape must be identical
    mirrored = sequence.positions[:, LEFT_HAND] * [-1.0, 1.0]
    sequence.positions[:, RIGHT_HAND] = (mirrored - mirrored[:, :1]) * 1.7 + [0.3, 0.9]
    shape, valid = compute_hand_shape(sequence, schema)
    assert valid.all() and np.allclose(shape[:, 0], shape[:, 1], atol=1e-5)
    assert np.abs(shape[..., 40:]).max() <= 1.0                               # angles in units of pi
    sequence.joint_mask[3, LEFT_HAND[5]] = False
    shape, valid = compute_hand_shape(sequence, schema)
    assert not valid[3, 0] and valid[3, 1] and np.count_nonzero(shape[3, 0]) == 0
    features, value_valid = extract_features(sequence, schema)
    start, end = schema.describe()["group_column_ranges"]["hand_shape_validity"]
    assert features[3, start:end].tolist() == [0.0, 1.0] and features.shape == (30, 391)


def test_hand_shape_is_not_standardised_and_older_schemas_keep_their_identity():
    schema = build_feature_schema("mvs_core_hand_shape")
    sequence = make_sequence()
    standardizer = FeatureStandardizer(schema)
    standardizer.accumulate(*extract_features(sequence, schema))
    standardizer.finalise({"clips": 1})
    features, valid = extract_features(sequence, schema)
    start, end = schema.describe()["group_column_ranges"]["hand_shape"]
    np.testing.assert_allclose(standardizer.apply(features, valid)[:, start:end], np.clip(features[:, start:end], -5, 5))
    # identities measured on 77517ae (before v3): caches and checkpoints of older presets stay valid
    assert build_feature_schema("mvs_core").identity == "6e50ded3b47f702c"
    assert build_feature_schema("r3").identity == "84be7367a8103da6"
    names = ("mvs_core", "mvs_core_centered", "mvs_core_hand_shape", "mvs_core_hand_shape_centered")
    assert len({build_feature_schema(name).identity for name in names}) == 4
    for name in names:   # evaluation rebuilds the schema from the checkpoint description
        assert rebuild_feature_schema(build_feature_schema(name).describe()) == build_feature_schema(name)


def test_hand_shape_branch_ignores_missing_hands_and_trains():
    schema = build_feature_schema("mvs_core_hand_shape").describe()
    model = RaabtaMVS(schema["dimension"], 5, dict(SMALL, spatial_encoder="ctr_gcn_stja", hand_shape_branch=True), schema).eval()
    features = make_features(schema)
    start, _ = schema["group_column_ranges"]["hand_shape_validity"]
    features[1, :, start] = 0                                   # left hand missing in clip 1
    lengths = torch.tensor([9, 9])
    original, _ = model(features, lengths)
    modified = features.clone()
    shape_start, _ = schema["group_column_ranges"]["hand_shape"]
    modified[1, :, shape_start:shape_start + HAND_SHAPE_WIDTH] = float("nan")
    torch.testing.assert_close(model(modified, lengths)[0], original)
    changed = features.clone()
    changed[0, :, shape_start:shape_start + HAND_SHAPE_WIDTH] += 1.0
    assert not torch.allclose(model(changed, lengths)[0][:, 0], original[:, 0])   # the branch is used
    model.train()(features, lengths)[0].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


# ---- 4. per-clip hand-path centring -----------------------------------------------------------------------------

def test_hand_path_centring_removes_the_mean_wrist_position_and_keeps_fingers_and_elbows():
    plain, centered = build_feature_schema("mvs_core"), build_feature_schema("mvs_core_centered")
    sequence = make_sequence()
    raw = extract_features(sequence, plain)[0][:, :178].reshape(30, -1, 2)
    moved = extract_features(sequence, centered)[0][:, :178].reshape(30, -1, 2)
    assert np.allclose(moved[:, 15].mean(axis=0), 0, atol=1e-5) and np.allclose(moved[:, 16].mean(axis=0), 0, atol=1e-5)
    assert np.allclose(moved[:, LEFT_HAND] - moved[:, [15]], raw[:, LEFT_HAND] - raw[:, [15]], atol=1e-5)   # finger shape kept
    assert np.allclose(moved[:, [11, 12, 13, 14, 0]], raw[:, [11, 12, 13, 14, 0]])                         # body not moved
    higher = make_sequence()
    for joints in (LEFT_HAND, RIGHT_HAND, [15, 16, 17, 18, 19, 20, 21, 22]):
        higher.positions[:, joints, 1] -= 0.15                                                               # hands held higher
    shifted = extract_features(higher, centered)[0][:, :178].reshape(30, -1, 2)
    hand_path = [15, 16, *LEFT_HAND, *RIGHT_HAND]
    assert np.allclose(shifted[:, hand_path], moved[:, hand_path], atol=1e-5)


# ---- 3. arm position and low framing ----------------------------------------------------------------------------

def augment(settings, seed=3, sequence=None):
    sequence = sequence if sequence is not None else make_sequence()
    base = {key: (dict(value, probability=0.0) if isinstance(value, dict) and "probability" in value else value)
            for key, value in DEFAULT_AUGMENTATION.items()}
    return sequence, *augment_sequence(sequence, dict(base, **settings), create_augmentation_generator(seed, 0, 0), PARTS, 1,
                                       SELECTION.bone_edges)


def test_arm_position_shift_moves_arms_and_hands_but_keeps_hand_shape_and_torso():
    shift = dict(DEFAULT_AUGMENTATION["arm_position_shift"], probability=1.0)
    sequence, shifted, applied = augment({"arm_position_shift": shift})
    assert applied == ["arm_position_shift"] and np.array_equal(shifted.joint_mask, sequence.joint_mask)
    fixed = [0, 11, 12, 23, 24]
    assert np.allclose(shifted.positions[:, fixed], sequence.positions[:, fixed])
    assert not np.allclose(shifted.positions[:, [15, 16]], sequence.positions[:, [15, 16]])
    for hand, wrist in ((LEFT_HAND, 15), (RIGHT_HAND, 16)):
        assert np.allclose(shifted.positions[:, hand] - shifted.positions[:, [wrist]], sequence.positions[:, hand] - sequence.positions[:, [wrist]],
                           atol=1e-5)
    again = augment({"arm_position_shift": shift})[1]
    assert np.array_equal(again.positions, shifted.positions)


def test_low_framing_drops_one_whole_arm_or_everything_below_the_edge():
    framing = dict(DEFAULT_AUGMENTATION["low_framing"], probability=1.0, arm_drop_share=1.0, left_share=1.0, whole_clip_probability=1.0)
    sequence, dropped, applied = augment({"low_framing": framing})
    left_arm = [13, 15, 17, 19, 21, *LEFT_HAND]
    assert applied == ["low_framing_arm"] and not dropped.joint_mask[:, left_arm].any() and not dropped.part_mask[:, 1].any()
    assert dropped.joint_mask[:, [11, 12, 14, 16, *RIGHT_HAND]].all() and np.all(dropped.positions[:, left_arm] == 0)
    edge = dict(framing, arm_drop_share=0.0, bottom_edge_minimum=0.5, bottom_edge_maximum=0.5)
    sequence, cut, applied = augment({"low_framing": edge})
    assert applied == ["low_framing_edge"]
    below = sequence.positions[:, :, 1] > 0.5
    body = PARTS == 0
    assert not cut.joint_mask[:, body][below[:, body]].any() and cut.joint_mask[:, body][~below[:, body]].all()
    for side, hand in enumerate((LEFT_HAND, RIGHT_HAND)):
        lost = below[:, hand[0]]
        assert not cut.joint_mask[lost][:, hand].any() and cut.joint_mask[~lost][:, hand].all()
        assert np.array_equal(cut.part_mask[:, 1 + side], ~lost)


def test_new_augmentations_off_by_default_keep_older_random_streams():
    sequence = make_sequence()
    older = {key: value for key, value in DEFAULT_AUGMENTATION.items() if key not in ("arm_position_shift", "low_framing")}
    first = augment_sequence(sequence, DEFAULT_AUGMENTATION, create_augmentation_generator(1, 2, 3), PARTS, 1, SELECTION.bone_edges)
    second = augment_sequence(sequence, older, create_augmentation_generator(1, 2, 3), PARTS, 1, SELECTION.bone_edges)
    assert first[1] == second[1] and np.array_equal(first[0].positions, second[0].positions)


def test_new_augmentations_switched_on_leave_every_older_transform_unchanged():
    sequence = make_sequence(frames=60)
    v2 = dict(DEFAULT_AUGMENTATION, temporal_speed={"probability": 0.5, "minimum": 0.6, "maximum": 1.6, "distribution": "log_uniform"},
              hand_segment_dropout=dict(DEFAULT_AUGMENTATION["hand_segment_dropout"], probability=0.5))
    v3 = dict(v2, arm_position_shift=dict(DEFAULT_AUGMENTATION["arm_position_shift"], probability=1.0),
              low_framing=dict(DEFAULT_AUGMENTATION["low_framing"], probability=1.0))
    new = {"arm_position_shift", "low_framing_arm", "low_framing_edge"}
    for clip in range(40):
        old, old_applied = augment_sequence(sequence, v2, create_augmentation_generator(1, 0, clip), PARTS, 1, SELECTION.bone_edges)
        both, both_applied = augment_sequence(sequence, v3, create_augmentation_generator(1, 0, clip), PARTS, 1, SELECTION.bone_edges)
        assert [name for name in both_applied if name not in new] == old_applied and both.frame_count == old.frame_count
        torso = [0, 11, 12, 23, 24]
        assert np.array_equal(both.positions[:, torso][both.joint_mask[:, torso]], old.positions[:, torso][both.joint_mask[:, torso]])


# ---- 5. weight averaging and cosine schedule --------------------------------------------------------------------

def test_exponential_moving_average_tracks_swaps_in_and_restores():
    model = torch.nn.Linear(2, 1)
    with pytest.raises(ValueError):
        build_weight_average(model, {"weight_averaging": "exponential_moving_average", "weight_averaging_decay": 1.0})
    assert build_weight_average(model, {"weight_averaging": "none"}) is None
    average = build_weight_average(model, {"weight_averaging": "exponential_moving_average", "weight_averaging_decay": 0.5})
    start = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    average.update(model)                                   # first step: decay min(0.5, 2 / 11)
    expected = start + (1 - 2 / 11)
    torch.testing.assert_close(average.shadow["weight"], expected)
    with averaged_weights(model, average):
        torch.testing.assert_close(model.weight.detach(), expected)
    torch.testing.assert_close(model.weight.detach(), start + 1.0)
    copy = ExponentialMovingAverage(torch.nn.Linear(2, 1), 0.9)
    copy.load_state_dict(average.state_dict())
    assert copy.updates == 1 and copy.decay == 0.5 and torch.equal(copy.shadow["weight"], average.shadow["weight"])


def test_cosine_with_warmup_peaks_at_the_last_warmup_epoch_and_ends_at_the_minimum():
    factors = [compute_cosine_with_warmup_factor(epoch, 30, 5, 0.01) for epoch in range(30)]
    assert factors[:5] == [0.2, 0.4, 0.6, 0.8, 1.0]                      # epochs 1-5 warm up; epoch 5 runs at the full rate
    assert factors[5] < 1.0 and all(a > b for a, b in zip(factors[4:], factors[5:]))
    assert math.isclose(factors[29], 0.01)                               # epoch 30 (the last) runs at the minimum
    assert math.isclose(compute_cosine_with_warmup_factor(0, 10, 0, 0.0), 1.0) and math.isclose(compute_cosine_with_warmup_factor(9, 10, 0, 0.0), 0.0)
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([parameter], lr=0.1)
    scheduler = build_cosine_with_warmup_scheduler(optimizer, 10, 2, 0.001)
    used = []
    for _ in range(10):
        used.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        step_scheduler(scheduler, None)                     # epoch schedules step every epoch, validated or not
    assert math.isclose(used[0], 0.05) and math.isclose(used[1], 0.1) and used[2] < 0.1 and math.isclose(used[9], 0.001)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0)
    step_scheduler(plateau, None)
    assert plateau.last_epoch == 0


def train_tiny(folder, epochs, phase_epochs, extra=(), resume=None):
    """run_training on 3 synthetic batches of 2 clips (CPU, seconds)."""
    from raabta_mvs.checkpointing import load_checkpoint
    from raabta_mvs.training import TrainingContext, TrainingPhase, run_training
    from raabta_mvs.vocabulary import GlossVocabulary

    configuration = load_training_configuration(None, ["training.weight_averaging=exponential_moving_average", "training.weight_averaging_decay=0.9",
                                                       f"training.maximum_epochs={epochs}", "checkpointing.save_every_n_epochs=0", *extra])
    vocabulary = GlossVocabulary("psl", ("a", "b", "c"))
    generator = torch.Generator().manual_seed(0)

    def item(index):
        glosses = [["a", "b"], ["b", "c"], ["c", "a"]][index % 3]
        return {"features": torch.randn(12, 6, generator=generator).numpy(), "targets": vocabulary.encode(glosses), "clip_id": f"c{index}",
                "signer_id": index % 2, "sentence_id": str(index % 3), "reference_gloss_sequence": glosses, "reference_urdu_text": None,
                "quality_metadata": {}}

    batches = [collate_batch([item(2 * index), item(2 * index + 1)]) for index in range(3)]

    class Epochs:
        def set_epoch(self, epoch):
            pass

    torch.manual_seed(0)
    model = RaabtaMVS(6, vocabulary.size_including_blank, {"projection_dimension": 8, "temporal_channels": 8, "lstm_hidden_dimension": 4,
                                                             "temporal_strides": [1, 1]})
    checkpoint = load_checkpoint(resume) if resume else None
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    context = TrainingContext(model, batches, Epochs(), Epochs(), batches[:2], None, vocabulary, None, configuration, Path(folder),
                              torch.device("cpu"), {})
    summary = run_training(context, [TrainingPhase("train", phase_epochs, 0.01, 0.01, 0.0, 1.0, 4, None)], checkpoint)
    return context, summary


def test_run_training_evaluates_and_saves_the_averaged_weights(tmp_path):
    from raabta_mvs.checkpointing import load_checkpoint
    context, summary = train_tiny(tmp_path, 3, 3, ["training.scheduler=cosine_with_warmup", "training.warmup_epochs=1"])
    assert summary["epochs_run"] == 3 and context.weight_average.updates == 9
    rates = [row["learning_rate"] for row in context.history]           # the rate each epoch trained with
    assert math.isclose(rates[0], 0.01) and rates[1] < rates[0] and math.isclose(rates[2], 1e-6)
    last = load_checkpoint(tmp_path / "checkpoints" / "last.pt")
    for name, value in context.model.state_dict().items():             # the raw weights are back in the model and in last.pt
        torch.testing.assert_close(last["model_state_dict"][name], value)
    assert last["metadata"]["model_weights"] == "raw" and last["weight_average_state_dict"]["updates"] == 9 == last["global_step"]
    for name, value in context.weight_average.shadow.items():
        torch.testing.assert_close(last["weight_average_state_dict"]["shadow"][name], value)
    best = load_checkpoint(tmp_path / "checkpoints" / "best.pt")
    assert best["metadata"]["model_weights"] == "exponential_moving_average"
    if best["epoch"] == 3:
        for name, value in context.weight_average.shadow.items():
            torch.testing.assert_close(best["model_state_dict"][name], value)


def test_a_resume_restores_the_average_from_last_pt_and_refuses_anything_else(tmp_path):
    import shutil
    from raabta_mvs.checkpointing import load_checkpoint
    from raabta_mvs.training import restore_weight_average
    whole, _ = train_tiny(tmp_path / "whole", 3, 3)
    train_tiny(tmp_path / "split", 2, 2)
    shutil.copy(tmp_path / "split" / "checkpoints" / "best.pt", tmp_path / "best_of_split.pt")
    resumed, _ = train_tiny(tmp_path / "split", 3, 3, resume=tmp_path / "split" / "checkpoints" / "last.pt")
    assert resumed.weight_average.updates == whole.weight_average.updates == 9
    for name, value in whole.weight_average.shadow.items():              # same average as one uninterrupted run
        torch.testing.assert_close(resumed.weight_average.shadow[name], value)
    for name, value in whole.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], value)
    average = ExponentialMovingAverage(resumed.model, 0.9)
    with pytest.raises(RuntimeError, match="scoring only"):
        restore_weight_average(average, load_checkpoint(tmp_path / "best_of_split.pt"))
    last = load_checkpoint(tmp_path / "split" / "checkpoints" / "last.pt")
    with pytest.raises(RuntimeError, match="different runs"):
        restore_weight_average(average, dict(last, global_step=last["global_step"] + 3))
    last.pop("weight_average_state_dict")
    with pytest.raises(RuntimeError, match="has no weight average"):
        restore_weight_average(average, last)


# ---- 6. configs -------------------------------------------------------------------------------------------------

def flatten(values, prefix=""):
    flat = {}
    for key, value in values.items():
        if isinstance(value, dict) and value and key not in ("pose_path_remapping",):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


ABLATIONS = {   # row: (parent row, settings that differ from the parent)
    "a1_part_tokens": ("a0_baseline", {"model.graph_readout"}),
    "a1b_part_dropout": ("a1_part_tokens", {"model.part_dropout"}),
    "a2_hand_shape": ("a0_baseline", {"data.feature_schema", "model.hand_shape_branch"}),
    "a3_position_shift": ("a0_baseline", {"augmentation.arm_position_shift.probability"}),
    # one transform; its own inactive parameters are also set (left share, whole-clip chance, segments)
    "a3b_low_framing": ("a0_baseline", {"augmentation.low_framing.probability", "augmentation.low_framing.left_share",
                                        "augmentation.low_framing.whole_clip_probability", "augmentation.low_framing.maximum_segments"}),
    "a4_hand_centering": ("a0_baseline", {"data.feature_schema"}),
    "a5_weight_average": ("a0_baseline", {"training.weight_averaging"}),
    "a6_cosine_schedule": ("a0_baseline", {"training.scheduler", "training.warmup_epochs"}),
}


def test_v3_and_ablation_configs_load_and_each_ablation_changes_one_thing():
    v2 = flatten(load_training_configuration(REPOSITORY / "configs" / "mvs_training_folds.yaml"))
    baseline = flatten(load_training_configuration(REPOSITORY / "configs" / "v3_ablations" / "mvs_v3_a0_baseline.yaml"))
    assert {key for key in v2 if v2[key] != baseline[key]} == {"training.maximum_epochs", "training.early_stopping_patience"}
    assert baseline["training.maximum_epochs"] == 150
    rows = {name: flatten(load_training_configuration(REPOSITORY / "configs" / "v3_ablations" / f"mvs_v3_{name}.yaml"))
            for name in ["a0_baseline", *ABLATIONS]}
    assert sorted(path.stem for path in (REPOSITORY / "configs" / "v3_ablations").glob("*.yaml")) == sorted(f"mvs_v3_{name}" for name in rows)
    for name, (parent, expected) in ABLATIONS.items():
        assert {key for key in rows[parent] if rows[parent][key] != rows[name][key]} == expected, name
    v3 = flatten(load_training_configuration(REPOSITORY / "configs" / "mvs_training_folds_v3.yaml"))
    changed = {key for key in baseline if baseline[key] != v3[key]}
    assert changed == set().union(*(ABLATIONS[name][1] for name in ABLATIONS if name != "a4_hand_centering"))
    assert v3["data.feature_schema"] == "mvs_core_hand_shape" and v3["model.graph_readout"] == "part_concat"
    schema = build_feature_schema(v3["data.feature_schema"]).describe()
    model_configuration = {key.split(".", 1)[1]: value for key, value in v3.items() if key.startswith("model.")}
    RaabtaMVS(schema["dimension"], 10, model_configuration, schema)      # the v3 model builds from its config


def test_device_batches_refuse_v3_feature_schemas():
    import types
    from raabta_mvs.device_batches import DeviceBatches
    for preset in ("mvs_core_centered", "mvs_core_hand_shape_centered"):    # hand shape alone is supported (test_loader_speed_switches)
        stand_in = types.SimpleNamespace(schema=build_feature_schema(preset), augmentation=None)
        with pytest.raises(ValueError, match="device_batches requires"):
            DeviceBatches(stand_in, None, torch.device("cpu"))
