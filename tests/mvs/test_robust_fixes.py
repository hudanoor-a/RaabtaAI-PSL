"""Robustness fixes (.helm-research/robustness-opus.md): mirror augmentation, temporal smoothing of pose points, and
the bank matcher's safety switches. Synthetic, CPU."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from raabta_mvs import bank_matcher as matcher
from raabta_mvs.configuration import TrainingConfigurationError, load_training_configuration
from raabta_mvs.data_augmentation import (DEFAULT_AUGMENTATION, augment_sequence, create_augmentation_generator, mirror_only_augmentation,
                                          mirror_sequence)
from raabta_mvs.dataset import PREPROCESSING_VERSION, PreparedSequenceStore
from raabta_mvs.feature_extraction import build_feature_schema, compute_hand_shape, extract_features
from raabta_mvs.landmark_schema import BODY, FACE, JOINT_SELECTIONS, mirror_joint_permutation, mirror_raw_joint_index
from raabta_mvs.model import RaabtaMVS
from raabta_mvs.pose_preprocessing import DEFAULT_PREPROCESSING, NormalizedSequence, normalise_pose_clip, smooth_positions
from raabta_mvs.run_provenance import compute_json_hash

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_small_test as small  # noqa: E402
from test_preprocessing_features import make_clip  # noqa: E402

SELECTION = JOINT_SELECTIONS["compact_89_landmarks"]
PARTS = np.asarray(SELECTION.part_of_joint)
LEFT_HAND, RIGHT_HAND = SELECTION.positions_of_part("left_hand"), SELECTION.positions_of_part("right_hand")
SMALL = {"graph_channels": [8, 12], "projection_dimension": 16, "temporal_channels": 16, "lstm_hidden_dimension": 8,
         "part_token_dimension": 8, "hand_shape_dimension": 8, "graph_dropout": 0.0}


def make_sequence(frames=30, seed=0):
    """Random skeleton below the shoulders with different left and right hands; the left hand is missing in frames 3-5."""
    generator = np.random.default_rng(seed)
    positions = generator.normal(0, 0.4, size=(frames, len(PARTS), 2))
    positions[:, :, 1] = np.abs(positions[:, :, 1])
    positions[:, [11, 12]] = [[0.5, 0.0], [-0.5, 0.0]]
    for hand, wrist in ((LEFT_HAND, 15), (RIGHT_HAND, 16)):
        positions[:, hand] = positions[:, [wrist]] + generator.normal(0, 0.1, size=(frames, 21, 2))
        positions[:, hand[0]] = positions[:, wrist]
    mask = np.ones((frames, len(PARTS)), dtype=bool)
    part_mask = np.ones((frames, 4), dtype=bool)
    hand_source = np.ones((frames, 2), dtype=np.uint8)
    hand_source[:, 1] = 2
    mask[3:6, LEFT_HAND] = False
    part_mask[3:6, 1] = False
    hand_source[3:6, 0] = 0
    positions[~mask] = 0.0
    return NormalizedSequence(positions.astype(np.float32), mask, mask.copy(), part_mask, hand_source, None, np.arange(frames), True,
                              SELECTION.name)


# ---- 1. mirror augmentation -------------------------------------------------------------------------------------

def test_mirror_partners_swap_hands_body_and_face_pairs_and_keep_the_middle_line():
    partner = mirror_raw_joint_index()
    assert np.array_equal(partner[partner], np.arange(543))                          # an involution
    assert partner[BODY.first_joint + 11] == BODY.first_joint + 12 and partner[BODY.first_joint + 0] == BODY.first_joint + 0
    assert partner[FACE.first_joint + 61] == FACE.first_joint + 291 and partner[FACE.first_joint + 13] == FACE.first_joint + 13
    permutation = mirror_joint_permutation(SELECTION)
    assert np.array_equal(permutation[permutation], np.arange(SELECTION.joint_count))
    assert np.array_equal(permutation[LEFT_HAND], RIGHT_HAND) and np.array_equal(permutation[RIGHT_HAND], LEFT_HAND)
    # every compact face point has its partner in the selection: the face is mirrored exactly
    face = SELECTION.positions_of_part("face")
    assert set(permutation[face]) == set(face)


def test_mirror_sequence_flips_x_about_the_body_centre_and_swaps_every_left_right_array():
    sequence = make_sequence()
    mirrored = mirror_sequence(sequence)
    permutation = mirror_joint_permutation(SELECTION)
    np.testing.assert_allclose(mirrored.positions[..., 0], -sequence.positions[:, permutation, 0])
    np.testing.assert_allclose(mirrored.positions[..., 1], sequence.positions[:, permutation, 1])
    np.testing.assert_allclose(mirrored.positions[:, 11], sequence.positions[:, 12] * [-1, 1])   # shoulders swap places
    assert not mirrored.joint_mask[3:6, RIGHT_HAND].any() and mirrored.joint_mask[3:6, LEFT_HAND].all()
    assert not mirrored.part_mask[3:6, 2].any() and mirrored.part_mask[:, 1].all()
    assert (mirrored.hand_source[:, 0] == 2).all() and (mirrored.hand_source[3:6, 1] == 0).all()
    twice = mirror_sequence(mirrored)
    np.testing.assert_allclose(twice.positions, sequence.positions)
    assert np.array_equal(twice.joint_mask, sequence.joint_mask) and np.array_equal(twice.hand_source, sequence.hand_source)


def test_mirror_swaps_the_two_hand_shapes_exactly_and_the_hand_shape_branch_runs():
    schema = build_feature_schema("mvs_core_hand_shape")
    sequence = make_sequence()
    shape, valid = compute_hand_shape(sequence, schema)
    mirrored_shape, mirrored_valid = compute_hand_shape(mirror_sequence(sequence), schema)
    # the feature already mirrors the left hand, so a mirrored signer's left hand reads like the original right hand
    np.testing.assert_allclose(mirrored_shape[:, 0], shape[:, 1], atol=1e-5)
    np.testing.assert_allclose(mirrored_shape[:, 1], shape[:, 0], atol=1e-5)
    assert np.array_equal(mirrored_valid, valid[:, ::-1])
    features, _ = extract_features(mirror_sequence(sequence), schema)
    description = schema.describe()
    model = RaabtaMVS(description["dimension"], 5, dict(SMALL, spatial_encoder="ctr_gcn_stja", hand_shape_branch=True), description).eval()
    log_probabilities, _ = model(torch.tensor(features[None], dtype=torch.float32), torch.tensor([features.shape[0]]))
    assert torch.isfinite(log_probabilities).all()


def test_flip_is_off_by_default_and_when_on_it_is_drawn_last_and_applied_last():
    sequence = make_sequence(frames=40)
    settings = dict(DEFAULT_AUGMENTATION, rotation={"probability": 1.0, "maximum_degrees": 5.0},
                    temporal_speed={"probability": 1.0, "minimum": 0.8, "maximum": 1.2})
    assert DEFAULT_AUGMENTATION["horizontal_flip"]["enabled"] is False
    plain, applied = augment_sequence(sequence, settings, create_augmentation_generator(4, 1, 7), PARTS, 1)
    off, _ = augment_sequence(sequence, dict(settings, horizontal_flip={"enabled": False, "probability": 1.0}),
                              create_augmentation_generator(4, 1, 7), PARTS, 1)
    np.testing.assert_array_equal(off.positions, plain.positions)
    flipped, flipped_applied = augment_sequence(sequence, dict(settings, horizontal_flip={"enabled": True, "probability": 1.0}),
                                                create_augmentation_generator(4, 1, 7), PARTS, 1)
    assert flipped_applied == applied + ["horizontal_flip"]
    expected = mirror_sequence(plain)
    np.testing.assert_allclose(flipped.positions, expected.positions, atol=1e-6)
    assert np.array_equal(flipped.joint_mask, expected.joint_mask) and np.array_equal(flipped.part_mask, expected.part_mask)
    never, never_applied = augment_sequence(sequence, dict(settings, horizontal_flip={"enabled": True, "probability": 0.0}),
                                            create_augmentation_generator(4, 1, 7), PARTS, 1)
    np.testing.assert_array_equal(never.positions, plain.positions)
    assert "horizontal_flip" not in never_applied
    share = np.mean([("horizontal_flip" in augment_sequence(sequence, dict(DEFAULT_AUGMENTATION, horizontal_flip={"enabled": True, "probability": 0.5}),
                                                             create_augmentation_generator(0, 0, clip), PARTS, 1)[1]) for clip in range(200)])
    assert 0.4 < share < 0.6


def test_mirror_only_augmentation_changes_nothing_but_the_side():
    sequence = make_sequence()
    mirrored, applied = augment_sequence(sequence, mirror_only_augmentation(), create_augmentation_generator(0, 0, 0), PARTS, 1)
    assert applied == ["horizontal_flip"]
    np.testing.assert_allclose(mirrored.positions, mirror_sequence(sequence).positions)


# ---- 2. temporal smoothing --------------------------------------------------------------------------------------

def test_smoothing_averages_only_usable_frames_and_never_fills_missing_points():
    frames = 12
    positions = np.zeros((frames, 2, 2), dtype=np.float32)
    positions[:, 0, 0] = np.arange(frames)                    # a straight line stays a straight line inside
    positions[:, 1, 0] = 10.0
    mask = np.ones((frames, 2), dtype=bool)
    mask[5:8, 1] = False                                      # joint 1 missing in frames 5-7
    positions[5:8, 1] = 0.0
    smoothed = smooth_positions(positions, mask, 5)
    np.testing.assert_allclose(smoothed[2:-2, 0, 0], np.arange(2, frames - 2))
    assert smoothed[0, 0, 0] == pytest.approx(1.0)            # edge: mean of frames 0, 1, 2
    assert np.all(smoothed[5:8, 1] == 0.0)                     # missing stays missing (and 0)
    np.testing.assert_allclose(smoothed[mask[:, 1], 1, 0], 10.0)   # the zeros of the gap never leak into valid frames
    np.testing.assert_array_equal(smooth_positions(positions, mask, 1), positions)
    with pytest.raises(ValueError, match="odd"):
        smooth_positions(positions, mask, 4)


def test_smoothing_in_normalisation_removes_shoulder_jitter_and_is_off_by_default():
    clip = make_clip(frames=40)
    generator = np.random.default_rng(0)
    body = clip.landmarks[:, :132].reshape(40, 33, 4)
    body[:, [11, 12], :2] += generator.normal(0, 0.01, size=(40, 2, 2)).astype(np.float32)
    clip.landmarks[:, :132] = body.reshape(40, -1)
    plain = normalise_pose_clip(clip)
    np.testing.assert_array_equal(plain.positions, normalise_pose_clip(clip, {"temporal_smoothing": {"enabled": False, "window_frames": 5}}).positions)
    smoothed = normalise_pose_clip(clip, {"temporal_smoothing": {"enabled": True, "window_frames": 5}})
    wrist = list(SELECTION.joint_indices).index(15)
    assert np.std(np.diff(smoothed.positions[:, wrist, 0])) < 0.5 * np.std(np.diff(plain.positions[:, wrist, 0]))
    assert np.array_equal(smoothed.joint_mask, plain.joint_mask) and np.all(smoothed.positions[~smoothed.joint_mask] == 0)
    assert any("temporal smoothing" in note for note in smoothed.notes)


def test_smoothing_off_keeps_the_old_cache_identity_and_on_changes_it(tmp_path):
    store = PreparedSequenceStore(DEFAULT_PREPROCESSING)
    older = {key: value for key, value in store.configuration.items() if key not in ("rest_trimming", "temporal_smoothing")}
    assert store.configuration_hash == compute_json_hash({"configuration": older, "version": PREPROCESSING_VERSION})[:16]
    smoothed = PreparedSequenceStore(dict(DEFAULT_PREPROCESSING, temporal_smoothing={"enabled": True, "window_frames": 5}))
    assert smoothed.configuration_hash != store.configuration_hash


# ---- configuration and small-test variants ------------------------------------------------------------------------

def flatten(values, prefix=""):
    out = {}
    for key, value in values.items():
        if isinstance(value, dict) and value:
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def variant_configuration(name):
    settings = small.read_settings()
    recipe = settings["variants"][name]
    overrides = [small.as_override(key, value) for key, value in {**settings["fixed_overrides"], **(recipe.get("overrides") or {})}.items()]
    return flatten(load_training_configuration(REPOSITORY / recipe["config"], overrides))


def test_robustness_variants_change_one_thing_against_a2():
    base = variant_configuration("a2_hand_shape")
    changes = {}
    for name in ("a2_mirror", "a2_smooth5", "a2_mirror_smooth5"):
        values = variant_configuration(name)
        changes[name] = {key for key in base if base[key] != values[key]}
    assert changes["a2_mirror"] == {"augmentation.horizontal_flip.enabled"}
    assert changes["a2_smooth5"] == {"preprocessing.temporal_smoothing.enabled"}
    assert changes["a2_mirror_smooth5"] == changes["a2_mirror"] | changes["a2_smooth5"]
    assert small.read_settings()["mirrored_validation_score"] is True


def test_configuration_refuses_bad_smoothing_and_flip_on_device_batches():
    with pytest.raises(TrainingConfigurationError, match="window_frames"):
        load_training_configuration(None, ["preprocessing.temporal_smoothing={enabled: true, window_frames: 4}"])
    with pytest.raises(TrainingConfigurationError, match="device_batches"):
        load_training_configuration(None, ["augmentation.horizontal_flip={enabled: true, probability: 0.5}", "data.device_batches=true"])
    with pytest.raises(TrainingConfigurationError, match="horizontal_flip"):
        load_training_configuration(None, ["augmentation.horizontal_flip={enabled: true, probability: 2}"])


# ---- 3. bank matcher safety switches --------------------------------------------------------------------------------

DISTANCES = {"1": 5.0, "2": 1.0, "3": 3.0}


def settings(**changes):
    return dict(matcher.DEFAULT_BANK_MATCHER, maximum_model_margin=8.0, candidates=3, **changes)


def test_margin_floor_keeps_the_model_answer_when_the_model_is_lost():
    ranked = ["1", "2", "3"]
    assert matcher.fuse_sentence_choice(ranked, 0.5, DISTANCES, settings())["sentence_id"] == "2"            # old: matcher acts
    lost = matcher.fuse_sentence_choice(ranked, 0.5, DISTANCES, settings(minimum_model_margin=2.0))
    assert lost["decided_by"] == "model" and lost["sentence_id"] == "1" and not lost["changed"]
    unsure = matcher.fuse_sentence_choice(ranked, 3.0, DISTANCES, settings(minimum_model_margin=2.0))
    assert unsure["decided_by"] == "matcher" and unsure["sentence_id"] == "2"
    assert matcher.fuse_sentence_choice(ranked, 9.0, DISTANCES, settings(minimum_model_margin=2.0))["decided_by"] == "model"


def test_low_or_unknown_right_hand_coverage_keeps_the_model_answer():
    ranked = ["1", "2", "3"]
    limit = settings(minimum_right_hand_coverage=0.5)
    assert matcher.fuse_sentence_choice(ranked, 1.0, DISTANCES, limit, 0.4)["decided_by"] == "model"
    assert matcher.fuse_sentence_choice(ranked, 1.0, DISTANCES, limit, None)["decided_by"] == "model"
    assert matcher.fuse_sentence_choice(ranked, 1.0, DISTANCES, limit, 0.6)["sentence_id"] == "2"
    assert matcher.fuse_sentence_choice(ranked, 1.0, DISTANCES, settings(), None)["sentence_id"] == "2"     # off: as before


def test_coverage_is_measured_on_the_raw_clip_and_travels_through_rows_and_tuning():
    from test_bank_matcher import make_raw
    raw = make_raw(frames=40, hand_frames=range(10))
    assert matcher.compute_right_hand_coverage(raw) == pytest.approx(0.25)
    assert matcher.compute_right_hand_coverage(raw[:0]) == 0.0
    templates = matcher.HandShapeTemplates.build([(2, "1", matcher.compute_hand_signature(raw)),
                                                  (3, "2", matcher.compute_hand_signature(make_raw(seed=5)))],
                                                 settings(minimum_right_hand_coverage=0.5))
    block = matcher.describe_clip(templates, raw, ["2", "1"], 1.0, True)
    assert block["right_hand_coverage"] == pytest.approx(0.25) and block["choice"]["decided_by"] == "model"
    assert block["choice"]["sentence_id"] == "2" and block["accepted"]
    row = {"signer_id": 9, "reference_sentence_id": "1", "reference_glosses": ["a"], "bank_matcher": block}
    record = matcher.records_from_rows([row])[0]
    assert record["right_hand_coverage"] == pytest.approx(0.25)
    assert matcher.choose([record], templates.settings)[0]["decided_by"] == "model"
    assert matcher.choose([record], dict(templates.settings, minimum_right_hand_coverage=None))[0]["sentence_id"] == "1"
