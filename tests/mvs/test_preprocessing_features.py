"""Normalisation, masks, interpolation provenance, resampling, length policy, features, standardisation, augmentation."""

import numpy as np
import pytest

from raabta_mvs.data_augmentation import DEFAULT_AUGMENTATION, augment_sequence, create_augmentation_generator
from raabta_mvs.feature_extraction import FEATURE_PRESETS, FeatureStandardizer, build_feature_schema, extract_features
from raabta_mvs.landmark_schema import JOINT_SELECTIONS
from raabta_mvs.pose_loading import PoseClip, PoseClipRecord, compute_observation_masks, infer_hand_source
from raabta_mvs.pose_preprocessing import merge_preprocessing_configuration, normalise_pose_clip
from raabta_mvs.temporal_resampling import SequenceLengthError, apply_sequence_length_policy, resample_to_frame_rate

SELECTION = JOINT_SELECTIONS["compact_89_landmarks"]


def make_clip(frame_size=(1280, 720), frames=10, frames_per_second=30.0, missing_shoulders=(), missing_left_hand=(), hand_x_pixels=None):
    """Body with shoulders 200 px apart around (640, 360) in PIXELS, converted to normalised x, y for the frame size."""
    width, height = frame_size
    raw = np.zeros((frames, 1662), dtype=np.float32)
    for frame in range(frames):
        body = np.zeros((33, 4))
        body[:, 3] = 1.0
        body[:, :2] = [width / 2, height / 2]
        body[11, :2] = [width / 2 + 100, height / 2]
        body[12, :2] = [width / 2 - 100, height / 2]
        body[15, :2] = [width / 2 + 150 + (hand_x_pixels or 0) * frame, height / 2 + 150]
        if frame in missing_shoulders:
            body[11:13] = 0.0
        raw[frame, :132] = np.concatenate([body[:, :2] / [width, height], np.zeros((33, 1)), body[:, 3:]], axis=1).reshape(-1)
        if frame not in missing_left_hand:
            hand = np.tile(body[15, :2], (21, 1)) + np.arange(21)[:, None] * [2.0, -3.0]
            raw[frame, 132:195] = np.concatenate([hand / [width, height], np.zeros((21, 1))], axis=1).reshape(-1)
        raw[frame, 195:258] = raw[frame, 132:195]
        raw[frame, 258:] = 0.5
    hand_source = infer_hand_source(raw)
    part_mask, joint_mask = compute_observation_masks(raw, hand_source)
    record = PoseClipRecord("psl", "01_01", 1, "1", None, "available", "raabta_clip_folder", "test", None,
                            frames_per_second=frames_per_second, frame_width_in_pixels=width, frame_height_in_pixels=height)
    return PoseClip(record, raw, hand_source, part_mask, joint_mask, None, True, True, {})


def test_normalisation_is_aspect_ratio_invariant():
    landscape = normalise_pose_clip(make_clip((1280, 720)))
    portrait = normalise_pose_clip(make_clip((720, 1280)))
    assert np.allclose(landscape.positions, portrait.positions, atol=1e-4)
    right_shoulder_position = list(SELECTION.joint_indices).index(12)
    assert np.allclose(landscape.positions[0, right_shoulder_position], [-0.5, 0.0], atol=1e-5)


def test_missing_shoulders_do_not_enter_the_statistics_and_hand_location_is_body_relative():
    clip = make_clip(missing_shoulders={0, 1, 2})
    sequence = normalise_pose_clip(clip)
    reference = normalise_pose_clip(make_clip())
    assert sequence.normalization_reliable and np.allclose(sequence.positions[5], reference.positions[5], atol=1e-5)
    left_wrist = list(SELECTION.joint_indices).index(33)
    assert np.allclose(sequence.positions[5, left_wrist], [0.75, 0.75], atol=1e-4)   # 150 px right/down of the origin / 200 px
    assert not sequence.joint_mask[0, list(SELECTION.joint_indices).index(11)]
    unreliable = normalise_pose_clip(make_clip(missing_shoulders=set(range(7))))
    assert not unreliable.normalization_reliable


def test_short_gap_interpolation_marks_provenance_and_keeps_observed_masks():
    configuration = merge_preprocessing_configuration({"interpolation": {"enabled": True, "maximum_gap_in_frames": 2}})
    sequence = normalise_pose_clip(make_clip(missing_left_hand={4, 5}, frames_per_second=None), configuration)
    left = np.asarray(SELECTION.part_of_joint) == 1
    assert sequence.joint_mask[4, left].all() and not sequence.observed_joint_mask[4, left].any()
    assert sequence.hand_source[4, 0] == 3 and sequence.hand_source[3, 0] == 1
    long_gap = normalise_pose_clip(make_clip(missing_left_hand={3, 4, 5}, frames_per_second=None), configuration)
    assert not long_gap.joint_mask[4, left].any()


def test_unknown_frame_rate_keeps_frame_indices_and_known_rate_resamples_without_inventing():
    temporal = merge_preprocessing_configuration(None)["temporal"]
    unknown = normalise_pose_clip(make_clip(frames_per_second=None))
    same, description = resample_to_frame_rate(unknown, None, temporal)
    assert same is unknown and "unknown frame rate" in description
    sequence = normalise_pose_clip(make_clip(frames=30, missing_left_hand={10, 11}))
    resampled, description = resample_to_frame_rate(sequence, 30.0, temporal)
    assert resampled.frame_count == 20 and "resampled to 20 fps" in description
    assert np.all(np.diff(resampled.source_frame_indices) >= 0)
    for row, source in enumerate(resampled.source_frame_indices):
        assert np.array_equal(resampled.joint_mask[row], sequence.joint_mask[source])


def test_length_policy_never_truncates():
    length = merge_preprocessing_configuration(None)["sequence_length"]
    with pytest.raises(SequenceLengthError, match="fewer than"):
        apply_sequence_length_policy(normalise_pose_clip(make_clip(frames=5)), length)
    long = normalise_pose_clip(make_clip(frames=40))
    with pytest.raises(SequenceLengthError, match="more than"):
        apply_sequence_length_policy(long, dict(length, maximum_sequence_frames=30))
    downsampled, note = apply_sequence_length_policy(long, dict(length, maximum_sequence_frames=30, above_maximum_policy="downsample"))
    assert downsampled.frame_count == 30 and "downsampled" in note


@pytest.mark.parametrize("preset,dimension", [("mvs_core", 271), ("mvs_enhanced", 664), ("r1", 178), ("r3", 397), ("r5", 871),
                                              ("r6_xyz", 360), ("r7_no_face", 211)])
def test_feature_dimensions_come_from_the_schema(preset, dimension):
    schema = build_feature_schema(preset)
    assert schema.dimension == dimension
    configuration = merge_preprocessing_configuration({"joint_selection": schema.joint_selection, "coordinate_dimensions": schema.coordinate_dimensions})
    features, valid = extract_features(normalise_pose_clip(make_clip(), configuration), schema)
    assert features.shape == (10, dimension) and valid.shape == features.shape


def test_motion_is_masked_across_missing_frames():
    schema = build_feature_schema("mvs_enhanced")
    sequence = normalise_pose_clip(make_clip(missing_left_hand={4}, hand_x_pixels=5))
    features, valid = extract_features(sequence, schema)
    start, end = schema.describe()["group_column_ranges"]["motion_validity"]
    left_wrist = list(SELECTION.joint_indices).index(33)
    motion_valid = features[:, start:end].astype(bool)
    assert not motion_valid[0].any() and not motion_valid[4, left_wrist] and not motion_valid[5, left_wrist] and motion_valid[6, left_wrist]
    motion_start = schema.describe()["group_column_ranges"]["motion"][0]
    assert features[5, motion_start + 2 * left_wrist] == 0.0
    assert features[6, motion_start + 2 * left_wrist] == pytest.approx(5 / 200, abs=1e-5)


def test_standardisation_uses_valid_training_values_and_leaves_masks_alone():
    schema = build_feature_schema("mvs_core")
    sequence = normalise_pose_clip(make_clip(missing_left_hand={2}))
    standardizer = FeatureStandardizer(schema)
    standardizer.accumulate(*extract_features(sequence, schema))
    standardizer.finalise({"clips": 1})
    features, valid = extract_features(sequence, schema)
    standardised = standardizer.apply(features, valid)
    binary = schema.binary_columns()
    assert np.array_equal(standardised[:, binary], features[:, binary])
    assert np.all(standardised[~valid] == 0.0) and np.abs(standardised).max() <= 5.0


def test_augmentation_is_deterministic_consistent_and_respects_the_minimum_length():
    sequence = normalise_pose_clip(make_clip(frames=40))
    parts = np.asarray(SELECTION.part_of_joint)
    settings = dict(DEFAULT_AUGMENTATION, temporal_speed={"probability": 1.0, "minimum": 1.15, "maximum": 1.15})
    first, applied = augment_sequence(sequence, settings, create_augmentation_generator(1, 2, 3), parts, minimum_frames=1)
    second, _ = augment_sequence(sequence, settings, create_augmentation_generator(1, 2, 3), parts, minimum_frames=1)
    assert np.array_equal(first.positions, second.positions) and "temporal_speed" in applied and first.frame_count < 40
    assert np.all(first.positions[~first.joint_mask] == 0)
    kept, applied = augment_sequence(sequence, settings, create_augmentation_generator(1, 2, 3), parts, minimum_frames=40)
    assert kept.frame_count == 40 and "temporal_speed" not in applied
    with pytest.raises(ValueError, match="horizontal_flip"):
        augment_sequence(sequence, dict(settings, horizontal_flip={"enabled": True, "probability": 1.5}), create_augmentation_generator(0, 0, 0), parts, 1)
    assert set(FEATURE_PRESETS) >= {"r1", "r2", "r3", "r4", "r5", "r6_xyz", "r7_no_face", "r8_no_recovery"}
