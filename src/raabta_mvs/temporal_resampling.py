"""Time base, resampling to a common frame rate, and the explicit sequence-length policy.

Pipeline position: after pose_preprocessing.normalise_pose_clip, before augmentation and features.

Time base, in order of preference:
  1. per-frame timestamps (none of the current extractions store them; kept for future artifacts);
  2. the container frame rate recorded by the extraction (PSL/ArabSign videos), assuming a constant frame rate
     (noted as `time base: container frame rate, constant rate assumed`);
  3. unknown (Isharah frame folders): policy `preserve_frame_indices` keeps the original frames and their indices.
     No 25 or 30 FPS is invented. Cross-lingual transfer therefore mixes a resampled PSL time base with Isharah's
     original frame indices; this difference is written into every dataset summary.
Resampling targets target_frames_per_second (default 20; 15 and 30 are the documented alternatives).
`nearest` (default) picks the nearest source frame for each target time, so no landmark is invented and every
mask is preserved exactly; `linear_within_valid` interpolates a joint only when both neighbouring source frames
observe it, otherwise it falls back to the nearest frame. Frame order is always preserved.

Length policy: fewer than minimum_sequence_frames -> rejected; more than maximum_sequence_frames -> `reject`
(default, with a reason), `downsample` (uniform nearest-frame subsampling to the maximum, recorded) or `allow`.
A sequence is never truncated while keeping its full gloss target.
"""

from __future__ import annotations

import numpy as np

from raabta_mvs.pose_preprocessing import NormalizedSequence


class SequenceLengthError(ValueError):
    """A sequence violates the explicit length policy (the reason is in the message)."""


def decide_time_base(sequence: NormalizedSequence, frames_per_second: float | None, temporal: dict) -> tuple[np.ndarray | None, str]:
    if sequence.frame_times_in_seconds is not None:
        return sequence.frame_times_in_seconds, "timestamps"
    if frames_per_second and temporal.get("use_container_frame_rate_when_timestamps_missing", True):
        return sequence.source_frame_indices / float(frames_per_second), "container frame rate, constant rate assumed"
    return None, "unknown frame rate: original frame indices preserved"


def select_frames(sequence: NormalizedSequence, indices: np.ndarray, times: np.ndarray | None) -> NormalizedSequence:
    return NormalizedSequence(sequence.positions[indices], sequence.joint_mask[indices], sequence.observed_joint_mask[indices],
                              sequence.part_mask[indices], sequence.hand_source[indices], times,
                              sequence.source_frame_indices[indices], sequence.normalization_reliable, sequence.joint_selection,
                              list(sequence.notes))


def resample_to_frame_rate(sequence: NormalizedSequence, frames_per_second: float | None, temporal: dict) -> tuple[NormalizedSequence, str]:
    """(resampled sequence, description of the time base used)."""
    times, description = decide_time_base(sequence, frames_per_second, temporal)
    if times is None:
        if temporal["unknown_frame_rate_policy"] != "preserve_frame_indices":
            raise ValueError("unknown_frame_rate_policy must be preserve_frame_indices (no frame rate is invented).")
        return sequence, description
    target = float(temporal["target_frames_per_second"])
    duration = float(times[-1] - times[0])
    target_times = times[0] + np.arange(int(np.floor(duration * target + 1e-9)) + 1) / target
    right = np.clip(np.searchsorted(times, target_times), 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    nearest = np.where(np.abs(times[left] - target_times) <= np.abs(times[right] - target_times), left, right)
    resampled = select_frames(sequence, nearest, target_times)
    if temporal["resampling_method"] == "linear_within_valid":
        span = np.where(times[right] > times[left], times[right] - times[left], 1.0)
        weight = np.clip((target_times - times[left]) / span, 0, 1)
        both = sequence.joint_mask[left] & sequence.joint_mask[right]
        interpolated = (1 - weight)[:, None, None] * sequence.positions[left] + weight[:, None, None] * sequence.positions[right]
        resampled.positions = np.where(both[:, :, None], interpolated, resampled.positions).astype(np.float32)
    elif temporal["resampling_method"] != "nearest":
        raise ValueError("resampling_method must be nearest or linear_within_valid.")
    return resampled, f"{description}; resampled to {target:g} fps ({temporal['resampling_method']})"


def apply_sequence_length_policy(sequence: NormalizedSequence, length: dict) -> tuple[NormalizedSequence, str | None]:
    """(sequence, note) or SequenceLengthError."""
    frames = sequence.frame_count
    if frames < length["minimum_sequence_frames"]:
        raise SequenceLengthError(f"sequence has {frames} frames, fewer than minimum_sequence_frames={length['minimum_sequence_frames']}")
    maximum = length["maximum_sequence_frames"]
    if frames <= maximum:
        return sequence, None
    policy = length["above_maximum_policy"]
    if policy == "allow":
        return sequence, f"{frames} frames above maximum {maximum} allowed by policy"
    if policy == "downsample":
        indices = np.round(np.linspace(0, frames - 1, maximum)).astype(int)
        times = sequence.frame_times_in_seconds[indices] if sequence.frame_times_in_seconds is not None else None
        return select_frames(sequence, indices, times), f"downsampled from {frames} to {maximum} frames (uniform nearest-frame)"
    raise SequenceLengthError(f"sequence has {frames} frames, more than maximum_sequence_frames={maximum} (policy reject; "
                              "raise the maximum, use above_maximum_policy: downsample, or a smaller batch)")
