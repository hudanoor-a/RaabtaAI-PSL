"""Clip quality, pose outliers, retry rule, reference comparison and dataset gates."""

import numpy as np

from raabta_pose_extraction.quality_validation import (
    aggregate_by_signer,
    check_clip_integrity,
    compare_with_reference,
    evaluate_dataset_gates,
    find_pose_outlier_frames,
    list_retry_reasons,
    measure_clip_quality,
)
from synthetic_hand_clips import make_clip

OUTLIER_SETTINGS = {"maximum_shoulder_midpoint_offset_in_shoulder_widths": 1.0, "shoulder_width_ratio_range": [0.6, 1.6]}
RETRY = {"minimum_pose_frame_percent": 90.0, "maximum_pose_outlier_frame_percent": 2.0}
GATES = {"minimum_pose_frame_percent": 95.0, "maximum_pose_outlier_frame_percent": 1.0,
         "minimum_any_hand_in_signing_span_percent": 80.0, "maximum_clips_without_any_hand_percent": 1.0,
         "minimum_face_frame_percent": 90.0, "face_covered_below_face_frame_percent": 20.0,
         "reference_any_hand_must_not_drop": True, "minimum_overall_any_hand_gain_in_points": 5.0,
         "maximum_median_wrist_offset_from_reference_in_shoulder_widths": 0.10,
         "minimum_frame_count_match_with_reference_percent": 99.0, "minimum_clips_with_reference_percent": 99.0,
         "maximum_unwritten_clip_percent": 1.0}


def with_face(clip):
    clip = clip.copy()
    clip[:, 258:] = 0.5
    return clip


def test_a_jump_to_another_body_is_an_outlier_and_triggers_a_retry():
    clip = with_face(make_clip(40))
    clip[30, 44:52] += np.array([0.5, 0, 0, 0, 0.5, 0, 0, 0], dtype=np.float32)   # shoulders 11 and 12 move 2.5 widths right
    outliers = find_pose_outlier_frames(clip, 1.0, (0.6, 1.6))
    assert outliers.tolist().count(True) == 1 and outliers[30]
    quality = measure_clip_quality(clip, None, OUTLIER_SETTINGS)
    assert quality["pose_outlier_frame_percent"] == 2.5 and list_retry_reasons(quality, RETRY) == ["pose_outliers_high"]


def test_quality_percentages_and_integrity():
    clip = with_face(make_clip(40, left_missing=set(range(20)), right_missing=set(range(20)), pose_missing={39}))
    quality = measure_clip_quality(clip, None, OUTLIER_SETTINGS)
    assert quality["pose_frame_percent"] == 97.5 and quality["any_hand_frame_percent"] == round(100 * 19 / 39, 2)
    # hands lowered for the first 20 frames: the signing span is frames 20-38, all with a hand
    assert quality["signing_span_frames"] == 19 and quality["any_hand_in_signing_span_percent"] == 100.0
    assert list_retry_reasons(quality, RETRY) == []          # few hands is not a retry reason
    broken = clip.copy()
    broken[0, 0] = np.nan
    assert check_clip_integrity(broken) == ["NaN or infinite values"] and check_clip_integrity(np.zeros((3, 10))) != []


def test_gates_with_and_without_reference():
    good = with_face(make_clip(40))
    reference = with_face(make_clip(40, left_missing=set(range(10)), right_missing=set(range(10))))
    reports = [{"signer_folder_name": "signer00", "quality": measure_clip_quality(good, None, OUTLIER_SETTINGS),
                "reference_comparison": compare_with_reference(good, reference, OUTLIER_SETTINGS)}]
    summary = aggregate_by_signer(reports)
    assert summary["all"]["reference_any_hand_frame_percent"] == 75.0 and summary["all"]["any_hand_frame_percent"] == 100.0
    assert summary["all"]["median_wrist_offset_from_reference_in_shoulder_widths"] == 0.0
    assert evaluate_dataset_gates(summary, GATES, has_reference=True)["passed"]
    worse = with_face(make_clip(40, left_missing=set(range(5, 35)), right_missing=set(range(5, 35))))   # hands lost mid-signing
    summary = aggregate_by_signer([{"signer_folder_name": "signer00", "quality": measure_clip_quality(worse, None, OUTLIER_SETTINGS)}])
    gates = evaluate_dataset_gates(summary, GATES, has_reference=False)
    assert summary["signer00"]["any_hand_in_signing_span_percent"] == 25.0
    assert not gates["passed"] and [g["gate"] for g in gates["results"] if not g["passed"]] == ["any_hand_in_signing_span_percent"]
    assert gates["signer_passed"] == {"signer00": False}


def test_a_face_covered_signer_is_reported_not_failed():
    clip = make_clip(40)   # no face values
    summary = aggregate_by_signer([{"signer_folder_name": "signer06", "quality": measure_clip_quality(clip, None, OUTLIER_SETTINGS)}])
    gates = evaluate_dataset_gates(summary, GATES, has_reference=False)
    assert gates["face_covered_signers"] == ["signer06"] and gates["passed"]


def test_one_failing_signer_does_not_fail_the_others():
    good, bad = with_face(make_clip(40)), with_face(make_clip(40, left_missing=set(range(5, 35)), right_missing=set(range(5, 35))))
    summary = aggregate_by_signer([{"signer_folder_name": "signer00", "quality": measure_clip_quality(good, None, OUTLIER_SETTINGS)},
                                   {"signer_folder_name": "signer01", "quality": measure_clip_quality(bad, None, OUTLIER_SETTINGS)}])
    gates = evaluate_dataset_gates(summary, GATES, has_reference=False)
    assert gates["signer_passed"] == {"signer00": True, "signer01": False} and not gates["passed"]


def test_reference_gates_catch_a_missing_reference_and_a_wrong_mapping():
    good = with_face(make_clip(40))
    no_reference = aggregate_by_signer([{"signer_folder_name": "signer03", "quality": measure_clip_quality(good, None, OUTLIER_SETTINGS)}])
    gates = evaluate_dataset_gates(no_reference, GATES, has_reference=True)
    assert [g["gate"] for g in gates["results"] if not g["passed"]] == ["clips_with_reference_percent", "frame_count_match_with_reference_percent"]
    shorter_reference = with_face(make_clip(35))     # another clip's poses: the frame count differs
    summary = aggregate_by_signer([{"signer_folder_name": "signer03", "quality": measure_clip_quality(good, None, OUTLIER_SETTINGS),
                                    "reference_comparison": compare_with_reference(good, shorter_reference, OUTLIER_SETTINGS)}])
    assert summary["signer03"]["frame_count_match_with_reference_percent"] == 0.0
    assert not evaluate_dataset_gates(summary, GATES, has_reference=True)["signer_passed"]["signer03"]


def test_a_partly_attached_reference_fails_the_signer():
    good = with_face(make_clip(40))
    compared = {"signer_folder_name": "signer04", "quality": measure_clip_quality(good, None, OUTLIER_SETTINGS),
                "reference_comparison": compare_with_reference(good, good, OUTLIER_SETTINGS)}
    uncompared = {"signer_folder_name": "signer04", "quality": measure_clip_quality(good, None, OUTLIER_SETTINGS)}
    gates = evaluate_dataset_gates(aggregate_by_signer([compared, uncompared]), GATES, has_reference=True)
    assert [g["gate"] for g in gates["results"] if not g["passed"] and g["blocking"]] == ["clips_with_reference_percent"]
    assert evaluate_dataset_gates(aggregate_by_signer([compared, compared]), GATES, has_reference=True)["signer_passed"]["signer04"]


def test_resting_hands_at_the_clip_ends_do_not_fail_the_hand_gate():
    """Signer 00's pattern: hands lowered at the start and end of each clip, present while signing."""
    resting = set(range(12)) | set(range(28, 40))
    clip = with_face(make_clip(40, left_missing=resting, right_missing=resting))
    summary = aggregate_by_signer([{"signer_folder_name": "signer00", "quality": measure_clip_quality(clip, None, OUTLIER_SETTINGS)}])
    gates = evaluate_dataset_gates(summary, GATES, has_reference=False)
    assert summary["signer00"]["any_hand_frame_percent"] == 40.0 and summary["signer00"]["any_hand_in_signing_span_percent"] == 100.0
    assert gates["signer_passed"] == {"signer00": True}
    reported = [g for g in gates["results"] if g["gate"] == "any_hand_frame_percent_whole_clip"]
    assert reported[0]["value"] == 40.0 and not reported[0]["blocking"]


def test_a_clip_with_no_hand_at_all_is_counted_and_can_fail_the_signer():
    every = set(range(40))
    clips = [with_face(make_clip(40)) for _ in range(9)] + [with_face(make_clip(40, left_missing=every, right_missing=every))]
    quality = [measure_clip_quality(clip, None, OUTLIER_SETTINGS) for clip in clips]
    assert quality[-1]["signing_span_frames"] == 0 and quality[-1]["any_hand_in_signing_span_percent"] == 0.0
    summary = aggregate_by_signer([{"signer_folder_name": "signer03", "quality": q} for q in quality])
    gates = evaluate_dataset_gates(summary, GATES, has_reference=False)
    assert summary["signer03"]["any_hand_in_signing_span_percent"] == 100.0      # the hand-less clip adds no span ...
    assert summary["signer03"]["clips_without_any_hand_percent"] == 10.0          # ... but is counted here
    assert [g["gate"] for g in gates["results"] if not g["passed"]] == ["clips_without_any_hand_percent"]
