"""Validate extracted poses and compare a PREVIOUS extraction with an IMPROVED one (PSL, ArabSign, Isharah).

Pipeline position: notebooks/pose_extraction/validate_pose_extraction.ipynb and scripts/compare_pose_extractions.py. Reads
only extracted pose files (pose_loading.py); never runs or modifies the extraction. numpy (+ matplotlib for
the optional figures).

Per clip (measure_clip_metrics), every metric states its denominator; a metric whose inputs are missing is
None and the reason is listed in `unavailable_metrics` — nothing is estimated in its place:
  integrity         frames, all-zero frames, non-finite values, schema compatibility
  detection         coverage over ALL frames of body, face, left hand, right hand, both, any, hand slots
  provenance        detected (Holistic) / recovered (secondary detector) / interpolated hand slots — only when a
                    hand_source file exists; otherwise None ("hand provenance not recorded")
  missing frames    longest gaps and number of gap segments per part; frames with nothing detected
  anatomy           robust coefficient of variation (MAD / median) of shoulder width and forearm length, hand size
                    in shoulder widths, distance of each hand slot's wrist to its pose wrist
  temporal          wrist jitter (median second difference) and large-jump rate, in shoulder widths
  hand identity     fraction of hand-slot wrists nearer the expected pose wrist (left slot -> pose 15), suspected
                    left/right swaps between consecutive frames
  body outliers     shoulder midpoint > 1 shoulder width from the clip median, or width outside 0.6-1.6 x median
Distances use aspect-ratio-corrected pixels when the frame size is known (raabta clip folders), otherwise
normalised coordinates (flagged `geometry: normalised_frame_size_unknown`).

Paired comparison (compare_paired_clips): clips matched by (dataset, signer, sentence, repetition). Frame-level
comparisons (gained / lost detections, landmark agreement, identity disagreement) are computed only when both
versions have the same frame count; otherwise only clip-level deltas are reported.

Quality tiers are provisional heuristics (configurable), not validated PSL thresholds.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from raabta_mvs.landmark_schema import (
    BODY_LEFT_SHOULDER,
    BODY_LEFT_WRIST,
    BODY_RIGHT_SHOULDER,
    BODY_RIGHT_WRIST,
    HAND_MIDDLE_FINGER_MCP,
    HAND_SOURCE_HOLISTIC,
    HAND_SOURCE_INTERPOLATED,
    HAND_SOURCE_RECOVERED,
    HAND_WRIST,
    read_body_landmarks,
    read_hand_slot,
)
from raabta_mvs.pose_loading import PoseClip, PoseClipRecord, PoseDataError, read_pose_clip

BODY_LEFT_ELBOW, BODY_RIGHT_ELBOW = 13, 14
DEFAULT_TIER_SETTINGS = {
    "tier_a": {"minimum_pose_coverage": 0.95, "maximum_pose_outlier_rate": 0.01, "minimum_any_hand_coverage": 0.80,
               "minimum_hand_slot_coverage": 0.50},
    "tier_b": {"minimum_pose_coverage": 0.70, "maximum_pose_outlier_rate": 0.10, "minimum_any_hand_coverage": 0.30},
}
LARGE_JUMP_IN_SHOULDER_WIDTHS_PER_FRAME = 0.5
HAND_FAR_FROM_POSE_WRIST_IN_SHOULDER_WIDTHS = 0.5


# ---- small vectorised helpers --------------------------------------------------------------------

def measure_runs(flags: np.ndarray) -> tuple[int, int]:
    """(longest run of True, number of runs)."""
    if flags.size == 0 or not flags.any():
        return 0, 0
    padded = np.concatenate([[False], flags, [False]]).astype(np.int8)
    changes = np.diff(padded)
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return int((ends - starts).max()), int(starts.size)


def robust_coefficient_of_variation(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    if values.size < 3:
        return None
    median = float(np.median(values))
    return round(float(np.median(np.abs(values - median))) / median, 5) if median > 0 else None


def median_or_none(values: np.ndarray, digits: int = 5) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return round(float(np.median(values)), digits) if values.size else None


def fraction(numerator, denominator, digits: int = 5) -> float | None:
    return round(float(numerator) / float(denominator), digits) if denominator else None


class ClipGeometry:
    """Aspect-corrected coordinates and per-frame shoulder widths of one clip."""

    def __init__(self, clip: PoseClip, frame_size: tuple[int, int] | None = None):
        size = frame_size or clip.frame_size
        self.scale = np.array([float(size[0]), float(size[1])]) if size else np.ones(2)
        self.geometry = "aspect_ratio_corrected_pixels" if size else "normalised_frame_size_unknown"
        landmarks = clip.landmarks
        self.body = read_body_landmarks(landmarks)[:, :, :2].astype(np.float64) * self.scale
        self.body_valid = clip.joint_mask[:, :33]
        self.hands = np.stack([read_hand_slot(landmarks, name)[:, :, :2] for name in ("left_hand", "right_hand")], axis=1).astype(np.float64) * self.scale
        self.hand_present = clip.part_mask[:, 1:3]
        shoulders_valid = self.body_valid[:, BODY_LEFT_SHOULDER] & self.body_valid[:, BODY_RIGHT_SHOULDER]
        widths = np.linalg.norm(self.body[:, BODY_LEFT_SHOULDER] - self.body[:, BODY_RIGHT_SHOULDER], axis=1)
        minimum = 1e-3 * float(self.scale.max())
        self.shoulder_widths = np.where(shoulders_valid & (widths > minimum), widths, np.nan)
        self.width_valid = np.isfinite(self.shoulder_widths)


# ---- per-clip metrics ----------------------------------------------------------------------------

def measure_clip_metrics(clip: PoseClip) -> dict:
    """Metrics of one clip (see the module docstring)."""
    frames = clip.frame_count
    geometry = ClipGeometry(clip)
    part = clip.part_mask
    hands = geometry.hand_present
    unavailable = {}
    metrics: dict = {
        "frame_count": frames, "frames_per_second": clip.record.frames_per_second,
        "duration_seconds": round(frames / clip.record.frames_per_second, 3) if clip.record.frames_per_second else None,
        "geometry": geometry.geometry, "masks_inferred": clip.masks_inferred, "hand_source_recorded": not clip.hand_source_inferred,
        "non_finite_values_masked": any("non-finite" in note for note in clip.notes),
        "all_zero_frames": int((~part.any(axis=1)).sum()),
        "pose_coverage": fraction(part[:, 0].sum(), frames), "face_coverage": fraction(part[:, 3].sum(), frames),
        "left_hand_coverage": fraction(hands[:, 0].sum(), frames), "right_hand_coverage": fraction(hands[:, 1].sum(), frames),
        "both_hands_coverage": fraction(hands.all(axis=1).sum(), frames), "any_hand_coverage": fraction(hands.any(axis=1).sum(), frames),
        "hand_slot_coverage": fraction(hands.sum(), 2 * frames),
        "any_hand_coverage_given_pose": fraction((hands.any(axis=1) & part[:, 0]).sum(), part[:, 0].sum()),
        "denominators": "coverage: all frames; *_given_pose: frames with a body pose; hand_slot_coverage: 2 x frames",
    }
    if clip.hand_source_inferred:
        for name in ("holistic_hand_slot_fraction", "recovered_hand_slot_fraction", "interpolated_hand_slot_fraction"):
            metrics[name] = None
            unavailable[name] = "hand provenance not recorded in this extraction (no hand_source.npy)"
    else:
        for name, value in (("holistic", HAND_SOURCE_HOLISTIC), ("recovered", HAND_SOURCE_RECOVERED), ("interpolated", HAND_SOURCE_INTERPOLATED)):
            metrics[f"{name}_hand_slot_fraction"] = fraction((clip.hand_source == value).sum(), 2 * frames)
    for name, flags in (("pose", ~part[:, 0]), ("face", ~part[:, 3]), ("left_hand", ~hands[:, 0]), ("right_hand", ~hands[:, 1]),
                        ("both_hands", ~hands.any(axis=1))):
        longest, segments = measure_runs(flags)
        metrics[f"longest_{name}_missing_gap_in_frames"] = longest
        metrics[f"{name}_missing_gap_segments"] = segments
    widths = geometry.shoulder_widths
    metrics["shoulder_width_valid_frames"] = int(geometry.width_valid.sum())
    metrics["shoulder_width_robust_cv"] = robust_coefficient_of_variation(widths)
    forearms = []
    for elbow, wrist in ((BODY_LEFT_ELBOW, BODY_LEFT_WRIST), (BODY_RIGHT_ELBOW, BODY_RIGHT_WRIST)):
        valid = geometry.body_valid[:, elbow] & geometry.body_valid[:, wrist] & geometry.width_valid
        forearms.append(np.where(valid, np.linalg.norm(geometry.body[:, elbow] - geometry.body[:, wrist], axis=1) / widths, np.nan))
    metrics["forearm_length_robust_cv"] = robust_coefficient_of_variation(np.concatenate(forearms))
    expected_wrist = (BODY_LEFT_WRIST, BODY_RIGHT_WRIST)
    slot_names = ("left_hand", "right_hand")
    convention_hits = convention_total = 0
    for slot, name in enumerate(slot_names):
        usable = hands[:, slot] & geometry.width_valid
        size = np.linalg.norm(geometry.hands[:, slot, HAND_MIDDLE_FINGER_MCP] - geometry.hands[:, slot, HAND_WRIST], axis=1) / widths
        metrics[f"{name}_size_in_shoulder_widths_median"] = median_or_none(np.where(usable, size, np.nan))
        metrics[f"{name}_size_robust_cv"] = robust_coefficient_of_variation(np.where(usable, size, np.nan))
        both_pose_wrists = geometry.body_valid[:, BODY_LEFT_WRIST] & geometry.body_valid[:, BODY_RIGHT_WRIST]
        near = usable & geometry.body_valid[:, expected_wrist[slot]]
        offset = np.linalg.norm(geometry.hands[:, slot, HAND_WRIST] - geometry.body[:, expected_wrist[slot]], axis=1) / widths
        metrics[f"{name}_wrist_to_pose_wrist_median_in_shoulder_widths"] = median_or_none(np.where(near, offset, np.nan))
        metrics[f"{name}_far_from_pose_wrist_fraction"] = fraction((near & (offset > HAND_FAR_FROM_POSE_WRIST_IN_SHOULDER_WIDTHS)).sum(), near.sum())
        check = usable & both_pose_wrists
        to_expected = np.linalg.norm(geometry.hands[:, slot, HAND_WRIST] - geometry.body[:, expected_wrist[slot]], axis=1)
        to_other = np.linalg.norm(geometry.hands[:, slot, HAND_WRIST] - geometry.body[:, expected_wrist[1 - slot]], axis=1)
        convention_hits += int((check & (to_expected < to_other)).sum())
        convention_total += int(check.sum())
    metrics["hand_slot_matches_expected_pose_wrist_fraction"] = fraction(convention_hits, convention_total)
    if not convention_total:
        unavailable["hand_slot_matches_expected_pose_wrist_fraction"] = "no frame with a hand and both pose wrists visible"
    jitters, jumps, steps = [], 0, 0
    for slot in range(2):
        wrist = geometry.hands[:, slot, HAND_WRIST]
        valid = hands[:, slot] & geometry.width_valid
        if frames >= 3:
            triple = valid[:-2] & valid[1:-1] & valid[2:]
            second = np.linalg.norm(wrist[2:] - 2 * wrist[1:-1] + wrist[:-2], axis=1) / widths[1:-1]
            jitters.append(second[triple])
        if frames >= 2:
            pair = valid[:-1] & valid[1:]
            step = np.linalg.norm(wrist[1:] - wrist[:-1], axis=1) / widths[1:]
            jumps += int((pair & (step > LARGE_JUMP_IN_SHOULDER_WIDTHS_PER_FRAME)).sum())
            steps += int(pair.sum())
    all_jitter = np.concatenate(jitters) if jitters else np.zeros(0)
    metrics["wrist_jitter_median_in_shoulder_widths"] = median_or_none(all_jitter)
    metrics["wrist_large_jump_rate"] = fraction(jumps, steps)
    both = hands.all(axis=1) & geometry.width_valid
    pairs = both[:-1] & both[1:] if frames >= 2 else np.zeros(0, dtype=bool)
    if pairs.any():
        left, right = geometry.hands[:, 0, HAND_WRIST], geometry.hands[:, 1, HAND_WRIST]
        keep = np.linalg.norm(left[1:] - left[:-1], axis=1) + np.linalg.norm(right[1:] - right[:-1], axis=1)
        swap = np.linalg.norm(left[1:] - right[:-1], axis=1) + np.linalg.norm(right[1:] - left[:-1], axis=1)
        suspected = pairs & (keep / widths[1:] > 0.5) & (swap < 0.5 * keep)
        metrics["suspected_hand_identity_swap_rate"] = fraction(suspected.sum(), pairs.sum())
    else:
        metrics["suspected_hand_identity_swap_rate"] = None
        unavailable["suspected_hand_identity_swap_rate"] = "no consecutive frames with both hands"
    metrics["body_outlier_rate"] = measure_body_outlier_rate(geometry, part[:, 0])
    metrics["unavailable_metrics"] = unavailable
    return metrics


def measure_body_outlier_rate(geometry: ClipGeometry, pose_present: np.ndarray) -> float | None:
    valid = geometry.width_valid
    if valid.sum() < 3:
        return None
    midpoints = (geometry.body[:, BODY_LEFT_SHOULDER] + geometry.body[:, BODY_RIGHT_SHOULDER]) / 2
    median_midpoint = np.median(midpoints[valid], axis=0)
    median_width = float(np.median(geometry.shoulder_widths[valid]))
    offsets = np.linalg.norm(midpoints - median_midpoint, axis=1) / median_width
    ratios = geometry.shoulder_widths / median_width
    outliers = valid & ((offsets > 1.0) | (ratios < 0.6) | (ratios > 1.6))
    return fraction(outliers.sum(), pose_present.sum())


def assign_quality_tier(metrics: dict, tier_settings: dict | None = None) -> dict:
    """Provisional tiers: A reliable, B partial, C unusable. A missing outlier rate (too few shoulder frames) fails A."""
    tier_settings = tier_settings or DEFAULT_TIER_SETTINGS

    def failures(settings: dict) -> list[str]:
        found = []
        outliers = metrics.get("body_outlier_rate")
        checks = (("pose_coverage", "minimum_pose_coverage", 1), ("any_hand_coverage", "minimum_any_hand_coverage", 1),
                  ("hand_slot_coverage", "minimum_hand_slot_coverage", 1))
        for metric, setting, _ in checks:
            if setting in settings and (metrics.get(metric) or 0.0) < settings[setting]:
                found.append(f"{metric} {metrics.get(metric)} < {settings[setting]}")
        if outliers is None or outliers > settings["maximum_pose_outlier_rate"]:
            found.append(f"body_outlier_rate {outliers} > {settings['maximum_pose_outlier_rate']} (None = too few shoulder frames)")
        return found

    if not metrics.get("frame_count"):
        return {"tier": "C", "reasons": ["empty clip"]}
    tier_a = failures(tier_settings["tier_a"])
    if not tier_a:
        return {"tier": "A", "reasons": []}
    tier_b = failures(tier_settings["tier_b"])
    return {"tier": "B", "reasons": tier_a} if not tier_b else {"tier": "C", "reasons": tier_b}


# ---- paired comparison ---------------------------------------------------------------------------

def compare_paired_clips(previous: PoseClip, improved: PoseClip, previous_metrics: dict, improved_metrics: dict) -> dict:
    """Clip-level deltas always; frame-level comparisons only when the frame counts match."""
    comparison = {"previous_frame_count": previous.frame_count, "improved_frame_count": improved.frame_count,
                  "frame_count_matches": previous.frame_count == improved.frame_count}
    for name in ("pose_coverage", "face_coverage", "left_hand_coverage", "right_hand_coverage", "both_hands_coverage",
                 "any_hand_coverage", "hand_slot_coverage", "wrist_jitter_median_in_shoulder_widths", "suspected_hand_identity_swap_rate",
                 "body_outlier_rate", "hand_slot_matches_expected_pose_wrist_fraction"):
        before, after = previous_metrics.get(name), improved_metrics.get(name)
        comparison[f"delta_{name}"] = round(after - before, 5) if before is not None and after is not None else None
    if not comparison["frame_count_matches"]:
        comparison["frame_level_comparison"] = "not computed: frame counts differ (frames cannot be aligned without guessing)"
        return comparison
    previous_fps, improved_fps = previous.record.frames_per_second, improved.record.frames_per_second
    if previous_fps and improved_fps and not np.isclose(previous_fps, improved_fps, atol=0.01, rtol=0):
        comparison["frame_level_comparison"] = "not computed: known frame rates differ by more than 0.01 fps"
        return comparison
    comparison["frame_level_comparison"] = (
        "frame index fallback: equal counts and reported frame rates within 0.01 fps"
        if previous_fps and improved_fps else "frame index fallback: equal counts; frame rate missing for at least one version"
    )
    comparison["frame_alignment_available"] = True
    for slot, name in enumerate(("left_hand", "right_hand")):
        before, after = previous.part_mask[:, 1 + slot], improved.part_mask[:, 1 + slot]
        gained = ~before & after
        comparison[f"{name}_frames_gained"] = int(gained.sum())
        comparison[f"{name}_frames_lost"] = int((before & ~after).sum())
        if not improved.hand_source_inferred:
            comparison[f"{name}_frames_gained_by_recovery"] = int((gained & (improved.hand_source[:, slot] == HAND_SOURCE_RECOVERED)).sum())
            comparison[f"{name}_frames_gained_by_holistic"] = int((gained & (improved.hand_source[:, slot] == HAND_SOURCE_HOLISTIC)).sum())
    for name, index in (("body", 0), ("face", 3)):
        comparison[f"{name}_frames_gained"] = int((~previous.part_mask[:, index] & improved.part_mask[:, index]).sum())
        comparison[f"{name}_frames_lost"] = int((previous.part_mask[:, index] & ~improved.part_mask[:, index]).sum())
    shared_size = improved.frame_size or previous.frame_size   # one coordinate system for both versions of the same recording
    old, new = ClipGeometry(previous, shared_size), ClipGeometry(improved, shared_size)
    comparison["paired_geometry"] = old.geometry
    widths = np.where(old.width_valid, old.shoulder_widths, new.shoulder_widths)
    wrists_valid = old.body_valid[:, [BODY_LEFT_WRIST, BODY_RIGHT_WRIST]] & new.body_valid[:, [BODY_LEFT_WRIST, BODY_RIGHT_WRIST]] & np.isfinite(widths)[:, None]
    offset = np.linalg.norm(old.body[:, [BODY_LEFT_WRIST, BODY_RIGHT_WRIST]] - new.body[:, [BODY_LEFT_WRIST, BODY_RIGHT_WRIST]], axis=2) / widths[:, None]
    comparison["pose_wrist_offset_median_in_shoulder_widths"] = median_or_none(offset[wrists_valid])
    hand_distances, identity_disagreements, identity_checked = [], 0, 0
    for slot in range(2):
        both = old.hand_present[:, slot] & new.hand_present[:, slot] & np.isfinite(widths)
        palm = np.linalg.norm(old.hands[:, slot, HAND_MIDDLE_FINGER_MCP] - old.hands[:, slot, HAND_WRIST], axis=1)
        distance = np.linalg.norm(old.hands[:, slot] - new.hands[:, slot], axis=2).mean(axis=1) / np.where(palm > 0, palm, np.nan)
        hand_distances.append(distance[both])
        other_present = new.hand_present[:, 1 - slot]
        check = both & other_present & old.hand_present[:, 1 - slot]
        same = np.linalg.norm(old.hands[:, slot, HAND_WRIST] - new.hands[:, slot, HAND_WRIST], axis=1)
        crossed = np.linalg.norm(old.hands[:, slot, HAND_WRIST] - new.hands[:, 1 - slot, HAND_WRIST], axis=1)
        identity_disagreements += int((check & (crossed < same)).sum())
        identity_checked += int(check.sum())
    distances = np.concatenate(hand_distances)
    comparison["hand_landmark_distance_median_in_palm_lengths"] = median_or_none(distances)
    comparison["hand_identity_disagreement_rate"] = fraction(identity_disagreements, identity_checked)
    return comparison


# ---- dataset-level runs --------------------------------------------------------------------------

def sample_records(records: list[PoseClipRecord], maximum_clips_per_signer: int | None, seed: int) -> list[PoseClipRecord]:
    if not maximum_clips_per_signer:
        return records
    by_signer: dict = defaultdict(list)
    for record in records:
        by_signer[(record.dataset_name, record.signer_id)].append(record)
    chosen = []
    for key, group in sorted(by_signer.items()):
        group = sorted(group, key=lambda r: r.clip_id)
        chosen.extend(random.Random(f"{seed}-{key}").sample(group, min(maximum_clips_per_signer, len(group))))
    return chosen


def measure_extraction(records: list[PoseClipRecord], minimum_body_joint_visibility: float = 0.5,
                       tier_settings: dict | None = None) -> list[dict]:
    """One row per record: identity, status, metrics, tier, storage and timing (when recorded)."""
    rows = []
    for record in records:
        row = {"dataset_name": record.dataset_name, "extraction_label": record.extraction_label, "clip_id": record.clip_id,
               "signer_id": record.signer_id, "sentence_id": record.sentence_id, "repetition_id": record.repetition_id,
               "status": record.status, "layout": record.layout, "failure_reason": record.failure_reason,
               "signer_failed_validation": record.signer_failed_validation, "extraction_settings_used": record.extraction_settings_used}
        if record.status == "available":
            try:
                clip = read_pose_clip(record, minimum_body_joint_visibility)
            except PoseDataError as error:
                row.update(status="incompatible_or_corrupt", failure_reason=str(error), quality_tier="C")
                rows.append(row)
                continue
            metrics = measure_clip_metrics(clip)
            row.update(metrics)
            row["quality_tier"] = assign_quality_tier(metrics, tier_settings)["tier"]
            row["storage_bytes"] = Path(record.landmark_path).stat().st_size
            row["storage_bytes_per_frame"] = round(row["storage_bytes"] / clip.frame_count, 1)
            report = clip.report
            row["extraction_seconds"] = report.get("seconds")
            row["extraction_seconds_per_frame"] = (round(report["seconds"] / report["frames_read"], 5)
                                                   if report.get("seconds") and report.get("frames_read") else None)
            row["recovered_hands_reported"] = (report.get("quality") or {}).get("recovered_hands")
        else:
            row["quality_tier"] = "C"
        rows.append(row)
    return rows


AGGREGATED_FRACTIONS = ("pose_coverage", "face_coverage", "left_hand_coverage", "right_hand_coverage", "both_hands_coverage",
                        "any_hand_coverage", "hand_slot_coverage", "holistic_hand_slot_fraction", "recovered_hand_slot_fraction",
                        "interpolated_hand_slot_fraction")
AGGREGATED_MEDIANS = ("shoulder_width_robust_cv", "forearm_length_robust_cv", "wrist_jitter_median_in_shoulder_widths",
                      "wrist_large_jump_rate", "suspected_hand_identity_swap_rate", "body_outlier_rate",
                      "hand_slot_matches_expected_pose_wrist_fraction", "left_hand_wrist_to_pose_wrist_median_in_shoulder_widths",
                      "right_hand_wrist_to_pose_wrist_median_in_shoulder_widths", "longest_both_hands_missing_gap_in_frames",
                      "extraction_seconds_per_frame", "storage_bytes_per_frame")


def aggregate_rows(rows: list[dict], group_keys: tuple[str, ...]) -> list[dict]:
    """Frame-weighted coverage fractions and medians of clip metrics per group."""
    groups: dict = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in group_keys)].append(row)
    summary = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0])):
        available = [row for row in group if row["status"] == "available"]
        frames = sum(row["frame_count"] for row in available)
        entry = dict(zip(group_keys, key))
        entry.update(intended_clips=len(group), available_clips=len(available), failed_or_unreadable_clips=len(group) - len(available),
                     total_frames=frames,
                     quality_tier_counts=json.dumps({tier: sum(row.get("quality_tier") == tier for row in group) for tier in "ABC"}))
        for name in AGGREGATED_FRACTIONS:
            weighted = [(row[name], row["frame_count"]) for row in available if row.get(name) is not None]
            entry[name] = round(sum(value * weight for value, weight in weighted) / sum(w for _, w in weighted), 5) if weighted else None
        for name in AGGREGATED_MEDIANS:
            values = [row[name] for row in available if row.get(name) is not None]
            entry[f"median_{name}"] = round(float(np.median(values)), 5) if values else None
        seconds = [row["extraction_seconds"] for row in available if row.get("extraction_seconds")]
        entry["extraction_seconds_total"] = round(float(np.sum(seconds)), 1) if seconds else None
        entry["enhanced_pass_clips"] = sum(row.get("extraction_settings_used") == "enhanced" for row in available)
        summary.append(entry)
    return summary


def compare_extractions(previous_records: list[PoseClipRecord], improved_records: list[PoseClipRecord], minimum_body_joint_visibility: float = 0.5,
                        tier_settings: dict | None = None) -> dict:
    """Per-clip metrics of both versions plus paired comparisons. Records are matched on identity_key."""
    previous_rows = measure_extraction(previous_records, minimum_body_joint_visibility, tier_settings)
    improved_rows = measure_extraction(improved_records, minimum_body_joint_visibility, tier_settings)
    previous_by_key = {record.identity_key: (record, row) for record, row in zip(previous_records, previous_rows)}
    improved_by_key = {record.identity_key: (record, row) for record, row in zip(improved_records, improved_rows)}
    paired_rows = []
    for key in sorted(set(previous_by_key) & set(improved_by_key), key=lambda item: tuple(str(part) for part in item)):
        (previous_record, previous_row), (improved_record, improved_row) = previous_by_key[key], improved_by_key[key]
        row = {"dataset_name": key[0], "signer_id": key[1], "sentence_id": key[2], "repetition_id": key[3], "clip_id": improved_record.clip_id,
               "previous_status": previous_row["status"], "improved_status": improved_row["status"],
               "previous_quality_tier": previous_row.get("quality_tier"), "improved_quality_tier": improved_row.get("quality_tier")}
        if previous_row["status"] == "available" and improved_row["status"] == "available":
            row.update(compare_paired_clips(read_pose_clip(previous_record, minimum_body_joint_visibility),
                                            read_pose_clip(improved_record, minimum_body_joint_visibility), previous_row, improved_row))
        paired_rows.append(row)
    pairing = {"paired_clips": len(paired_rows), "only_in_previous": sorted(str(k) for k in set(previous_by_key) - set(improved_by_key))[:200],
               "only_in_improved": sorted(str(k) for k in set(improved_by_key) - set(previous_by_key))[:200],
               "only_in_previous_count": len(set(previous_by_key) - set(improved_by_key)),
               "only_in_improved_count": len(set(improved_by_key) - set(previous_by_key))}
    return {"previous_rows": previous_rows, "improved_rows": improved_rows, "paired_rows": paired_rows, "pairing": pairing}


def summarise_paired_rows(paired_rows: list[dict], group_keys: tuple[str, ...]) -> list[dict]:
    groups: dict = defaultdict(list)
    for row in paired_rows:
        groups[tuple(row.get(key) for key in group_keys)].append(row)
    summary = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0])):
        entry = dict(zip(group_keys, key))
        aligned = [row for row in group if row.get("frame_alignment_available")]
        entry.update(paired_clips=len(group), frame_aligned_clips=len(aligned),
                     frame_count_mismatches=sum(row.get("frame_count_matches") is False for row in group),
                     tier_improved=sum((row.get("improved_quality_tier") or "C") < (row.get("previous_quality_tier") or "C") for row in group),
                     tier_worsened=sum((row.get("improved_quality_tier") or "C") > (row.get("previous_quality_tier") or "C") for row in group))
        for name in sorted({k for row in group for k in row if k.startswith("delta_")}):
            values = [row[name] for row in group if row.get(name) is not None]
            entry[f"mean_{name}"] = round(float(np.mean(values)), 5) if values else None
        for name in ("left_hand_frames_gained", "left_hand_frames_lost", "right_hand_frames_gained", "right_hand_frames_lost",
                     "left_hand_frames_gained_by_recovery", "right_hand_frames_gained_by_recovery", "body_frames_gained", "body_frames_lost",
                     "face_frames_gained", "face_frames_lost"):
            values = [row[name] for row in aligned if row.get(name) is not None]
            entry[f"total_{name}"] = int(np.sum(values)) if values else None
        for name in ("pose_wrist_offset_median_in_shoulder_widths", "hand_landmark_distance_median_in_palm_lengths", "hand_identity_disagreement_rate"):
            values = [row[name] for row in aligned if row.get(name) is not None]
            entry[f"median_{name}"] = round(float(np.median(values)), 5) if values else None
        summary.append(entry)
    return summary


# ---- reports and figures -------------------------------------------------------------------------

def write_rows_csv(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row}, key=lambda name: (name not in ("dataset_name", "extraction_label", "signer_id", "clip_id"), name))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def choose_visual_examples(paired_rows: list[dict], count_per_kind: int, seed: int) -> list[tuple[str, dict]]:
    aligned = [row for row in paired_rows if row.get("frame_alignment_available")]
    def gain(row):
        return (row.get("left_hand_frames_gained") or 0) + (row.get("right_hand_frames_gained") or 0)
    def loss(row):
        return (row.get("left_hand_frames_lost") or 0) + (row.get("right_hand_frames_lost") or 0)
    kinds = [("largest_hand_gain", sorted(aligned, key=gain, reverse=True)), ("largest_hand_loss", sorted(aligned, key=loss, reverse=True)),
             ("identity_disagreement", sorted(aligned, key=lambda r: r.get("hand_identity_disagreement_rate") or 0, reverse=True)),
             ("random", random.Random(seed).sample(aligned, len(aligned)))]
    chosen, seen = [], set()
    for kind, ordered in kinds:
        taken = 0
        for row in ordered:
            key = (row["dataset_name"], row["clip_id"])
            if key in seen:
                continue
            seen.add(key)
            chosen.append((kind, row))
            taken += 1
            if taken >= count_per_kind:
                break
    return chosen


def draw_skeleton(axis, clip: PoseClip, frame_index: int, title: str) -> None:
    """Skeleton of one frame in normalised image coordinates (y down). Holistic hands green/orange, recovered red,
    interpolated purple, missing parts listed in the title."""
    from raabta_mvs.landmark_schema import HAND_CONNECTIONS, POSE_CONNECTIONS
    landmarks = clip.landmarks[frame_index]
    body = landmarks[:132].reshape(33, 4)
    valid = clip.joint_mask[frame_index]
    for first, second in POSE_CONNECTIONS:
        if first < 25 and second < 25 and valid[first] and valid[second]:
            axis.plot(body[[first, second], 0], body[[first, second], 1], color="black", linewidth=1.5)
    colours = {HAND_SOURCE_HOLISTIC: ("tab:green", "tab:orange"), HAND_SOURCE_RECOVERED: ("tab:red", "tab:red"),
               HAND_SOURCE_INTERPOLATED: ("tab:purple", "tab:purple")}
    missing = []
    for slot, name in enumerate(("left_hand", "right_hand")):
        if not clip.part_mask[frame_index, 1 + slot]:
            missing.append(name)
            continue
        hand = landmarks[132 + 63 * slot:195 + 63 * slot].reshape(21, 3)
        source = int(clip.hand_source[frame_index, slot])
        colour = colours.get(source, ("gray", "gray"))[slot]
        for first, second in HAND_CONNECTIONS:
            axis.plot(hand[[first, second], 0], hand[[first, second], 1], color=colour, linewidth=1.2)
        axis.text(hand[0, 0], hand[0, 1], "L" if slot == 0 else "R", color=colour, fontsize=8)
    if clip.part_mask[frame_index, 3]:
        face = landmarks[258:].reshape(468, 3)
        axis.scatter(face[::6, 0], face[::6, 1], s=0.5, color="gray")
    else:
        missing.append("face")
    if not clip.part_mask[frame_index, 0]:
        missing.append("body")
    provenance = "" if clip.hand_source_inferred else " (red = recovered)"
    axis.set_title(f"{title}\nframe {frame_index}; missing: {', '.join(missing) or 'none'}{provenance}", fontsize=7)
    axis.set_xlim(0, 1)
    axis.set_ylim(1, 0)
    axis.set_aspect("equal" if clip.frame_size is None else clip.frame_size[1] / clip.frame_size[0])
    axis.set_xticks([])
    axis.set_yticks([])


def write_visual_comparisons(paired_rows: list[dict], previous_records: list[PoseClipRecord], improved_records: list[PoseClipRecord],
                             output_folder: Path, count_per_kind: int = 3, frames_per_clip: int = 3, seed: int = 20261125) -> list[str]:
    """PNG per chosen clip: previous (top) vs improved (bottom) skeletons on the same frames (no video needed)."""
    if count_per_kind == 0:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    previous_by_key = {(r.dataset_name, r.clip_id): r for r in previous_records}
    improved_by_key = {(r.dataset_name, r.clip_id): r for r in improved_records}
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    written = []
    for kind, row in choose_visual_examples(paired_rows, count_per_kind, seed):
        key = (row["dataset_name"], row["clip_id"])
        if key not in previous_by_key or key not in improved_by_key:
            continue
        previous, improved = read_pose_clip(previous_by_key[key]), read_pose_clip(improved_by_key[key])
        changed = np.flatnonzero((previous.part_mask != improved.part_mask).any(axis=1))
        candidates = changed if changed.size else np.arange(improved.frame_count)
        frames = sorted(random.Random(f"{seed}-{key}").sample(list(candidates), min(frames_per_clip, len(candidates))))
        figure, axes = plt.subplots(2, len(frames), figsize=(3 * len(frames), 6), squeeze=False)
        for column, frame in enumerate(frames):
            draw_skeleton(axes[0, column], previous, frame, f"previous {row['clip_id']}")
            draw_skeleton(axes[1, column], improved, frame, f"improved {row['clip_id']}")
        figure.suptitle(f"{row['dataset_name']} {row['clip_id']} ({kind})", fontsize=9)
        path = output_folder / f"{row['dataset_name']}_{row['clip_id']}_{kind}.png"
        figure.tight_layout()
        figure.savefig(path, dpi=110)
        plt.close(figure)
        written.append(str(path))
    return written


def write_comparison_reports(result: dict, output_folder: Path, dataset_label: str) -> dict:
    """CSV + JSON: per clip (both versions), paired per clip, per signer, dataset-level."""
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    write_rows_csv(result["previous_rows"] + result["improved_rows"], output_folder / f"{dataset_label}_per_clip.csv")
    write_rows_csv(result["paired_rows"], output_folder / f"{dataset_label}_paired_per_clip.csv")
    rows = result["previous_rows"] + result["improved_rows"]
    per_signer = aggregate_rows(rows, ("dataset_name", "extraction_label", "signer_id"))
    per_dataset = aggregate_rows(rows, ("dataset_name", "extraction_label"))
    paired_signer = summarise_paired_rows(result["paired_rows"], ("dataset_name", "signer_id"))
    paired_dataset = summarise_paired_rows(result["paired_rows"], ("dataset_name",))
    write_rows_csv(per_signer, output_folder / f"{dataset_label}_per_signer.csv")
    write_rows_csv(paired_signer, output_folder / f"{dataset_label}_paired_per_signer.csv")
    write_rows_csv(per_dataset + paired_dataset, output_folder / f"{dataset_label}_dataset_level.csv")
    summary = {"dataset_label": dataset_label, "per_dataset": per_dataset, "paired_per_dataset": paired_dataset, "pairing": result["pairing"],
               "notes": ["Holistic hands are a pseudo-reference, not ground truth: coverage gains are not accuracy gains.",
                         "Metrics that the data cannot support are None; see unavailable_metrics in the per-clip CSV."]}
    (output_folder / f"{dataset_label}_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary
