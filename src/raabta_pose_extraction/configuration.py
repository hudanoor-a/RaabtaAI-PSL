"""Load configs/pose_extraction.yaml and refuse it when a required key is missing or misspelled."""

from __future__ import annotations

from pathlib import Path

import yaml

REQUIRED_KEYS = {
    "naming": {"isharah", "psl", "arsl"},
    "holistic": {"primary", "enhanced"},
    "hand_recovery": {"enabled", "detector", "calibration_clips_per_signer", "neighbour_window_in_frames"},
    "quality": {"clip_retry", "pose_outlier", "dataset_gates"},
    "review": {"clips_per_signer", "frames_per_clip"},
    "runtime": {"worker_processes", "clip_timeout_in_seconds", "seed"},
}
QUALITY_KEYS = {
    "clip_retry": {"minimum_pose_frame_percent", "maximum_pose_outlier_frame_percent"},
    "pose_outlier": {"maximum_shoulder_midpoint_offset_in_shoulder_widths", "shoulder_width_ratio_range"},
    "dataset_gates": {"minimum_pose_frame_percent", "maximum_pose_outlier_frame_percent",
                      "minimum_any_hand_in_signing_span_percent", "maximum_clips_without_any_hand_percent",
                      "minimum_face_frame_percent", "face_covered_below_face_frame_percent",
                      "reference_any_hand_must_not_drop", "minimum_overall_any_hand_gain_in_points",
                      "maximum_median_wrist_offset_from_reference_in_shoulder_widths", "maximum_unwritten_clip_percent",
                      "minimum_clips_with_reference_percent", "minimum_frame_count_match_with_reference_percent"},
}
HOLISTIC_KEYS = {"static_image_mode", "model_complexity", "smooth_landmarks", "refine_face_landmarks",
                 "min_detection_confidence", "min_tracking_confidence", "upscale_short_side_below_pixels"}


class ConfigurationError(ValueError):
    """The extraction configuration is incomplete or has unknown keys."""


def load_extraction_configuration(configuration_file: str | Path) -> dict:
    with Path(configuration_file).open("r", encoding="utf-8") as handle:
        configuration = yaml.safe_load(handle)
    for section, keys in REQUIRED_KEYS.items():
        if section not in configuration:
            raise ConfigurationError(f"Missing section '{section}'.")
        missing = keys - set(configuration[section])
        if missing:
            raise ConfigurationError(f"Section '{section}' is missing {sorted(missing)}.")
    for name, expected in QUALITY_KEYS.items():   # exact: an old or misspelled threshold must not be ignored
        keys = set(configuration["quality"][name])
        if keys != expected:
            raise ConfigurationError(f"quality.{name} keys must be exactly {sorted(expected)}; "
                                     f"missing {sorted(expected - keys)}, unknown {sorted(keys - expected)}.")
    for name in ("primary", "enhanced"):
        keys = set(configuration["holistic"][name])
        if keys != HOLISTIC_KEYS:
            raise ConfigurationError(f"holistic.{name} keys must be exactly {sorted(HOLISTIC_KEYS)}; "
                                     f"missing {sorted(HOLISTIC_KEYS - keys)}, unknown {sorted(keys - HOLISTIC_KEYS)}.")
    return configuration
