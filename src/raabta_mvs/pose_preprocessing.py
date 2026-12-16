"""Global body-relative normalisation of one clip, with explicit masks and optional short-gap interpolation.

Pipeline position: dataset.py (training/evaluation) and inference.py turn a PoseClip into a
NormalizedSequence here, then temporal_resampling.py, data_augmentation.py and feature_extraction.py
work on it. One global skeleton: every selected joint is expressed in the same body frame.

Normalisation (offline, complete clip):
  1. x, y (and optionally z) to aspect-ratio-corrected pixels: x * width, y * height (z * width, see below);
     unknown frame size -> unchanged and noted (square assumption);
  2. reliable shoulder frames: both shoulders observed with visibility >= minimum_shoulder_visibility and a
     width above epsilon x the frame's longer side;
  3. scale = median reliable shoulder width (clip level); origin = shoulder midpoint of the frame, or of the
     nearest reliable frame within maximum_origin_fill_gap_in_frames, or the clip median midpoint;
  4. normalised_joint = (joint - origin) / scale for VALID joints; invalid joints are 0 and masked.
  Zero-filled missing coordinates never enter the statistics. With fewer than minimum_valid_shoulder_frames
  reliable frames the clip is marked `normalization_reliable = False` (training excludes it by default; inference
  rejects it); with none at all the frame centre and a quarter of the longer side are used and flagged.
  Hands keep their body-relative location (no independent wrist centring here; hand-local features are an
  additional, optional feature group). No rotation normalisation by default (orientation can be linguistic).
z (ablation R6 only): each component's z is scaled like x but pose, hand and face z have different origins, so
the XYZ variant is NOT a unified 3D skeleton.

Temporal smoothing (optional, `temporal_smoothing`, off by default): after normalisation (and interpolation), a centred
moving average over `window_frames` frames of every joint's coordinates, at the clip's own frame rate, before rest
trimming, resampling and features. Only frames where that joint is usable enter the average and only usable frames are
changed, so a missing point is never smeared into a valid one and stays missing. It sits inside normalise_pose_clip, so
training, evaluation, the stress test and the app all smooth the same way. Reason: shaky shoulders and body points
took WER from 14.9% to 39.3% in the stress test; a 5-frame filter brought it back to 15.2% with no loss on clean clips.

Masks kept separately: `observed_joint_mask` (detector observations), `joint_mask` (usable after optional
interpolation); sequence padding is added later by the collation. hand_source 3 marks interpolated hands.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raabta_mvs.landmark_schema import (
    BODY_LEFT_SHOULDER,
    BODY_RIGHT_SHOULDER,
    COMPONENTS,
    HAND_SOURCE_INTERPOLATED,
    HAND_SOURCE_RECOVERED,
    JOINT_SELECTIONS,
    JointSelection,
    read_body_landmarks,
    read_xyz_joints,
)
from raabta_mvs.pose_loading import PoseClip

DEFAULT_PREPROCESSING = {
    "joint_selection": "compact_89_landmarks",
    "coordinate_dimensions": 2,
    "minimum_body_joint_visibility": 0.5,
    "use_recovered_hands": True,
    "normalization": {"origin": "shoulder_midpoint", "scale": "median_valid_shoulder_width", "minimum_shoulder_visibility": 0.5,
                      "minimum_valid_shoulder_frames": 5, "epsilon": 0.000001, "maximum_origin_fill_gap_in_frames": 15},
    "interpolation": {"enabled": False, "maximum_gap_in_frames": 2, "maximum_gap_in_seconds": 0.10,
                      "maximum_hand_endpoint_distance_in_shoulder_widths": 1.0},
    "temporal": {"target_frames_per_second": 20, "unknown_frame_rate_policy": "preserve_frame_indices", "resampling_method": "nearest",
                 "use_container_frame_rate_when_timestamps_missing": True},
    "sequence_length": {"minimum_sequence_frames": 8, "maximum_sequence_frames": 600, "above_maximum_policy": "reject"},
    # Off by default; when off it is left out of the cache hash (dataset.PreparedSequenceStore), so older caches still match.
    "rest_trimming": {"enabled": False, "margin_frames": 4, "raised_level_in_shoulder_widths": 0.75, "maximum_trimmed_fraction": 0.5},
    # Off by default and then left out of the cache hash too (the same rule as rest_trimming).
    "temporal_smoothing": {"enabled": False, "window_frames": 5},
}
OPTIONAL_PREPROCESSING_STEPS = ("rest_trimming", "temporal_smoothing")   # hashed only when enabled


@dataclass
class NormalizedSequence:
    positions: np.ndarray            # (T, J, C) float32 body-relative, in shoulder widths; invalid = 0
    joint_mask: np.ndarray           # (T, J) bool usable (after optional interpolation)
    observed_joint_mask: np.ndarray  # (T, J) bool detector observations
    part_mask: np.ndarray            # (T, 4) bool usable: body, left_hand, right_hand, face
    hand_source: np.ndarray          # (T, 2) uint8 (3 = interpolated in this derived artifact)
    frame_times_in_seconds: np.ndarray | None
    source_frame_indices: np.ndarray  # (T,) int
    normalization_reliable: bool
    joint_selection: str
    notes: list[str] = field(default_factory=list)

    @property
    def frame_count(self) -> int:
        return int(self.positions.shape[0])

    def to_arrays(self) -> dict:
        arrays = {"positions": self.positions, "joint_mask": self.joint_mask, "observed_joint_mask": self.observed_joint_mask,
                  "part_mask": self.part_mask, "hand_source": self.hand_source, "source_frame_indices": self.source_frame_indices,
                  "normalization_reliable": np.array(self.normalization_reliable)}
        if self.frame_times_in_seconds is not None:
            arrays["frame_times_in_seconds"] = self.frame_times_in_seconds
        return arrays

    @classmethod
    def from_arrays(cls, arrays, joint_selection: str, notes: list[str]) -> "NormalizedSequence":
        return cls(arrays["positions"], arrays["joint_mask"], arrays["observed_joint_mask"], arrays["part_mask"], arrays["hand_source"],
                   arrays["frame_times_in_seconds"] if "frame_times_in_seconds" in arrays else None, arrays["source_frame_indices"],
                   bool(arrays["normalization_reliable"]), joint_selection, list(notes))


def merge_preprocessing_configuration(overrides: dict | None) -> dict:
    """Defaults updated with a (possibly partial) configuration, nested one level."""
    merged = {key: (dict(value) if isinstance(value, dict) else value) for key, value in DEFAULT_PREPROCESSING.items()}
    for key, value in (overrides or {}).items():
        if key not in merged:
            raise ValueError(f"unknown preprocessing key {key!r}")
        if isinstance(merged[key], dict):
            unknown = set(value) - set(merged[key])
            if unknown:
                raise ValueError(f"unknown preprocessing.{key} keys {sorted(unknown)}")
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def compute_reference_frames(clip: PoseClip, scale_xy: np.ndarray, normalization: dict) -> tuple[np.ndarray, float, bool, list[str]]:
    """(origin per frame (T, 2) pixels, scale in pixels, reliable, notes)."""
    body = read_body_landmarks(clip.landmarks)
    shoulders = body[:, [BODY_LEFT_SHOULDER, BODY_RIGHT_SHOULDER], :2].astype(np.float64) * scale_xy
    visible = (clip.joint_mask[:, [BODY_LEFT_SHOULDER, BODY_RIGHT_SHOULDER]].all(axis=1)
               & (body[:, [BODY_LEFT_SHOULDER, BODY_RIGHT_SHOULDER], 3].min(axis=1) >= normalization["minimum_shoulder_visibility"]))
    widths = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    reliable = visible & (widths > normalization["epsilon"] * float(scale_xy.max()))
    midpoints = shoulders.mean(axis=1)
    notes = []
    if not reliable.any():
        notes.append("no reliable shoulder frame: frame centre and a quarter of the longer side used; normalization unreliable")
        centre = scale_xy / 2.0
        return np.tile(centre, (clip.frame_count, 1)), float(scale_xy.max()) / 4.0, False, notes
    scale = float(np.median(widths[reliable]))
    origin = midpoints.copy()
    reliable_frames = np.flatnonzero(reliable)
    median_midpoint = np.median(midpoints[reliable], axis=0)
    for frame in np.flatnonzero(~reliable):
        nearest = reliable_frames[np.argmin(np.abs(reliable_frames - frame))]
        origin[frame] = midpoints[nearest] if abs(nearest - frame) <= normalization["maximum_origin_fill_gap_in_frames"] else median_midpoint
    count = int(reliable.sum())
    is_reliable = count >= normalization["minimum_valid_shoulder_frames"]
    if not is_reliable:
        notes.append(f"only {count} reliable shoulder frames (< {normalization['minimum_valid_shoulder_frames']}): normalization unreliable")
    return origin, scale, is_reliable, notes


def normalise_pose_clip(clip: PoseClip, configuration: dict | None = None) -> NormalizedSequence:
    """PoseClip -> NormalizedSequence of the configured joint selection (see the module docstring)."""
    configuration = merge_preprocessing_configuration(configuration)
    selection: JointSelection = JOINT_SELECTIONS[configuration["joint_selection"]]
    dimensions = int(configuration["coordinate_dimensions"])
    if dimensions not in (2, 3):
        raise ValueError("coordinate_dimensions must be 2 (XY, default) or 3 (XYZ ablation).")
    notes = list(clip.notes)
    size = clip.frame_size
    scale_xy = np.array([float(size[0]), float(size[1])]) if size else np.ones(2)
    if not size:
        notes.append("frame size unknown: x and y used as normalised (square assumption)")
    hand_source = clip.hand_source.copy()
    joint_mask_all = clip.joint_mask.copy()
    part_mask = clip.part_mask.copy()
    if not configuration["use_recovered_hands"]:
        for slot in range(2):
            recovered = hand_source[:, slot] == HAND_SOURCE_RECOVERED
            part_mask[recovered, 1 + slot] = False
            joint_mask_all[recovered, COMPONENTS[1 + slot].joint_slice] = False
            hand_source[recovered, slot] = 0
    origin, scale, reliable, reference_notes = compute_reference_frames(clip, scale_xy, configuration["normalization"])
    notes.extend(reference_notes)
    joints = read_xyz_joints(clip.landmarks)[:, list(selection.joint_indices), :dimensions].astype(np.float64)
    joints[:, :, :2] = (joints[:, :, :2] * scale_xy - origin[:, None, :]) / scale
    if dimensions == 3:
        joints[:, :, 2] = joints[:, :, 2] * scale_xy[0] / scale
    mask = joint_mask_all[:, list(selection.joint_indices)]
    joints[~mask] = 0.0
    sequence = NormalizedSequence(joints.astype(np.float32), mask.copy(), mask.copy(), part_mask, hand_source, clip.timestamps_in_seconds,
                                  np.arange(clip.frame_count), reliable, selection.name, notes)
    if configuration["interpolation"]["enabled"]:
        interpolate_short_gaps(sequence, selection, configuration["interpolation"], clip.record.frames_per_second)
    if configuration["temporal_smoothing"]["enabled"]:
        window = configuration["temporal_smoothing"]["window_frames"]
        sequence.positions = smooth_positions(sequence.positions, sequence.joint_mask, window)
        sequence.notes.append(f"temporal smoothing: centred {window}-frame moving average of usable points")
    return sequence


def smooth_positions(positions: np.ndarray, joint_mask: np.ndarray, window_frames: int) -> np.ndarray:
    """Centred moving average over `window_frames` (odd) frames, per joint, over the frames where that joint is usable.
    Unusable entries stay exactly as they are (0); a usable entry averages only the usable entries in its window."""
    window = int(window_frames)
    if window < 1 or window % 2 == 0:
        raise ValueError("preprocessing.temporal_smoothing.window_frames must be an odd positive integer")
    if window == 1 or positions.shape[0] == 0:
        return positions.copy()
    half = window // 2
    weight = joint_mask.astype(np.float64)
    values = np.where(joint_mask[..., None], positions.astype(np.float64), 0.0)

    def window_sum(array: np.ndarray) -> np.ndarray:
        padded = np.concatenate([np.zeros((half + 1,) + array.shape[1:]), array, np.zeros((half,) + array.shape[1:])])
        total = np.cumsum(padded, axis=0)
        return total[window:] - total[:-window]

    counts = window_sum(weight)
    averaged = window_sum(values) / np.maximum(counts, 1.0)[..., None]
    return np.where(joint_mask[..., None], averaged, positions).astype(positions.dtype)


def find_gaps(valid: np.ndarray) -> list[tuple[int, int]]:
    """(first missing, last missing) of every interior gap (valid on both sides)."""
    gaps, frame, count = [], 0, valid.size
    while frame < count:
        if not valid[frame]:
            start = frame
            while frame < count and not valid[frame]:
                frame += 1
            if start > 0 and frame < count:
                gaps.append((start, frame - 1))
        frame += 1
    return gaps


def interpolate_short_gaps(sequence: NormalizedSequence, selection: JointSelection, settings: dict, frames_per_second: float | None) -> None:
    """Linear interpolation over gaps of at most maximum_gap_in_frames (and maximum_gap_in_seconds when the time base is
    known) with valid endpoints. Hands as a unit with identity consistency (both endpoints detected, wrists within
    maximum_hand_endpoint_distance_in_shoulder_widths); body and face joints individually. Observed masks unchanged;
    interpolated hands get hand_source 3."""
    maximum_frames = int(settings["maximum_gap_in_frames"])
    if frames_per_second:
        maximum_frames = min(maximum_frames, int(np.floor(settings["maximum_gap_in_seconds"] * frames_per_second)))
    if maximum_frames < 1:
        return
    parts = np.asarray(selection.part_of_joint)
    filled = 0
    for slot in (1, 2):
        positions = np.flatnonzero(parts == slot)
        if positions.size == 0:
            continue
        for start, end in find_gaps(sequence.part_mask[:, slot]):
            if end - start + 1 > maximum_frames:
                continue
            before, after = start - 1, end + 1
            wrist = positions[0]
            if np.linalg.norm(sequence.positions[before, wrist] - sequence.positions[after, wrist]) > settings["maximum_hand_endpoint_distance_in_shoulder_widths"]:
                continue
            if not (sequence.joint_mask[before, positions].all() and sequence.joint_mask[after, positions].all()):
                continue
            for frame in range(start, end + 1):
                weight = (frame - before) / (after - before)
                sequence.positions[frame, positions] = (1 - weight) * sequence.positions[before, positions] + weight * sequence.positions[after, positions]
            sequence.joint_mask[start:end + 1, positions] = True
            sequence.part_mask[start:end + 1, slot] = True
            sequence.hand_source[start:end + 1, slot - 1] = HAND_SOURCE_INTERPOLATED
            filled += end - start + 1
    for position in np.flatnonzero((parts == 0) | (parts == 3)):
        for start, end in find_gaps(sequence.joint_mask[:, position]):
            if end - start + 1 > maximum_frames:
                continue
            before, after = start - 1, end + 1
            for frame in range(start, end + 1):
                weight = (frame - before) / (after - before)
                sequence.positions[frame, position] = (1 - weight) * sequence.positions[before, position] + weight * sequence.positions[after, position]
            sequence.joint_mask[start:end + 1, position] = True
    if filled:
        sequence.notes.append(f"{filled} hand frames interpolated (hand_source 3)")
