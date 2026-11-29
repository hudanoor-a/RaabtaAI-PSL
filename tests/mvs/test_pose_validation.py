"""Extraction validation metrics and the previous-vs-improved comparison (SYNTHETIC data)."""

import csv
import json

import numpy as np

from raabta_mvs.pose_extraction_comparison import assign_quality_tier, compare_paired_clips, measure_clip_metrics, measure_runs
from raabta_mvs.pose_loading import PoseClip, PoseClipRecord, compute_observation_masks, discover_pose_clips, read_pose_clip
from raabta_mvs.pose_validation_runner import run_pose_validation
from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_pose_dataset


def clip_from_rows(raw, hand_source=None, frame_size=(1280, 720)):
    inferred = hand_source is None
    hand_source = hand_source if hand_source is not None else (np.stack([np.any(raw[:, 132:195] != 0, axis=1), np.any(raw[:, 195:258] != 0, axis=1)], axis=1)).astype(np.uint8)
    part_mask, joint_mask = compute_observation_masks(raw, hand_source)
    record = PoseClipRecord("psl", "01_01", 1, "1", None, "available", "raabta_clip_folder", "test", None,
                            frames_per_second=25.0, frame_width_in_pixels=frame_size[0], frame_height_in_pixels=frame_size[1])
    return PoseClip(record, raw, hand_source, part_mask, joint_mask, None, True, inferred, {})


def synthetic_rows(frames=20, swap_at=None, missing_left=()):
    raw = np.zeros((frames, 1662), dtype=np.float32)
    for frame in range(frames):
        body = np.zeros((33, 4), dtype=np.float32)
        body[:, :2], body[:, 3] = 0.5, 1.0
        body[11, :2], body[12, :2] = (0.6, 0.4), (0.4, 0.4)
        body[15, :2], body[16, :2] = (0.7, 0.7), (0.3, 0.7)
        raw[frame, :132] = body.reshape(-1)
        left = np.tile([0.7, 0.7, 0.0], (21, 1)) + np.linspace(0, 0.05, 21)[:, None] * [0, -1, 0]
        right = np.tile([0.3, 0.7, 0.0], (21, 1)) + np.linspace(0, 0.05, 21)[:, None] * [0, -1, 0]
        if swap_at is not None and frame >= swap_at:
            left, right = right, left
        if frame not in missing_left:
            raw[frame, 132:195] = left.reshape(-1)
        raw[frame, 195:258] = right.reshape(-1)
        raw[frame, 258:] = 0.5
    return raw


def test_runs_and_coverage_metrics_use_all_frames():
    assert measure_runs(np.array([0, 1, 1, 0, 1, 1, 1], dtype=bool)) == (3, 2)
    hand_source = np.ones((20, 2), dtype=np.uint8)
    hand_source[[3, 4, 5], 0] = 0
    hand_source[[6], 0] = 2
    metrics = measure_clip_metrics(clip_from_rows(synthetic_rows(missing_left={3, 4, 5}), hand_source))
    assert metrics["left_hand_coverage"] == 0.85 and metrics["hand_slot_coverage"] == 0.925
    assert metrics["longest_left_hand_missing_gap_in_frames"] == 3 and metrics["recovered_hand_slot_fraction"] == 0.025
    assert metrics["hand_slot_matches_expected_pose_wrist_fraction"] == 1.0 and metrics["geometry"] == "aspect_ratio_corrected_pixels"
    assert assign_quality_tier(metrics)["tier"] == "A"


def test_provenance_metrics_are_unavailable_without_hand_source_and_swaps_are_detected():
    metrics = measure_clip_metrics(clip_from_rows(synthetic_rows(swap_at=10)))
    assert metrics["recovered_hand_slot_fraction"] is None and "hand provenance not recorded" in metrics["unavailable_metrics"]["recovered_hand_slot_fraction"]
    assert metrics["suspected_hand_identity_swap_rate"] > 0 and metrics["hand_slot_matches_expected_pose_wrist_fraction"] == 0.5


def test_paired_comparison_counts_gains_and_refuses_unaligned_frames():
    previous = clip_from_rows(synthetic_rows(missing_left={2, 3}))
    sources = np.ones((20, 2), dtype=np.uint8)
    sources[[2, 3], 0] = 2
    improved = clip_from_rows(synthetic_rows(), sources)
    comparison = compare_paired_clips(previous, improved, measure_clip_metrics(previous), measure_clip_metrics(improved))
    assert comparison["left_hand_frames_gained"] == 2 and comparison["left_hand_frames_gained_by_recovery"] == 2
    assert comparison["left_hand_frames_lost"] == 0 and comparison["pose_wrist_offset_median_in_shoulder_widths"] == 0.0
    shorter = clip_from_rows(synthetic_rows(frames=18))
    unaligned = compare_paired_clips(shorter, improved, measure_clip_metrics(shorter), measure_clip_metrics(improved))
    assert not unaligned["frame_count_matches"] and "left_hand_frames_gained" not in unaligned


def test_validation_run_writes_per_clip_signer_dataset_and_combined_reports(tmp_path):
    sentences = build_synthetic_sentences(2, 4, seed=0)
    write_synthetic_pose_dataset(tmp_path / "improved", "psl", [1, 2], sentences, 4, seed=1)
    write_synthetic_pose_dataset(tmp_path / "previous", "psl", [1, 2], sentences, 4, seed=1, legacy_flat=True)
    write_synthetic_pose_dataset(tmp_path / "isharah_improved", "isharah", [3], sentences, 4, seed=2, frames_per_second=None)
    result = run_pose_validation({"output_folder": str(tmp_path / "report"), "visual_examples_per_kind": 1, "datasets": {
        "psl": {"previous_roots": [str(tmp_path / "previous")], "improved_roots": [str(tmp_path / "improved")]},
        "isharah": {"improved_roots": [str(tmp_path / "isharah_improved")]}}})
    for filename in ("summary.json", "dataset_comparison.csv", "per_clip_metrics.csv", "per_signer_metrics.csv",
                     "failed_samples.csv", "regression_samples.csv", "quality_gate_report.json"):
        assert (tmp_path / "report" / filename).is_file()
    assert result["per_dataset"]["psl"]["integrity"]["matched_ids"] == 4
    assert result["per_dataset"]["psl"]["pairing"]["paired_clips"] == 4
    paired = list(csv.DictReader((tmp_path / "report" / "psl" / "psl_paired_per_clip.csv").open(encoding="utf-8")))
    assert all(row["frame_count_matches"] == "True" and float(row["pose_wrist_offset_median_in_shoulder_widths"]) < 1e-6 for row in paired)
    for name in ("psl_per_clip.csv", "psl_per_signer.csv", "psl_dataset_level.csv", "psl_summary.json", "integrity.json"):
        assert (tmp_path / "report" / "psl" / name).exists()
    assert list((tmp_path / "report" / "psl" / "visual_comparisons").glob("*.png"))
    combined = json.loads((tmp_path / "report" / "combined" / "combined_summary.json").read_text(encoding="utf-8"))
    assert combined["datasets"] == ["psl", "isharah"]
    records, _ = discover_pose_clips([tmp_path / "isharah_improved"], "isharah", "improved", identifier_widths={"signer": 2, "sentence": 4})
    assert records[0].clip_id.endswith("_0001") or records[0].clip_id.count("_") == 1
    assert read_pose_clip(records[0]).record.frames_per_second is None
