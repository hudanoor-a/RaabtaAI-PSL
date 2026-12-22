"""Conservative, sign-language-aware augmentation of a NormalizedSequence (TRAINING ONLY).

Pipeline position: dataset.py applies it to training clips after normalisation and resampling and BEFORE
feature extraction, so hand-local, motion and bone features are derived from the same augmented skeleton
(no feature group is perturbed on its own). Geometric transforms act on the whole global skeleton about the
body origin; every mask is updated. Deterministic: the random generator is seeded by (seed, epoch, clip index).
Validation, test and inference never augment.

Defaults are initial experimental hyperparameters (not tuned): scale 0.9-1.1 (p 0.5), translation <= 0.03
shoulder widths (p 0.3), in-plane rotation <= 5 degrees (p 0.3), coordinate noise sd 0.005 shoulder widths (p 0.3),
temporal speed 0.85-1.15 (p 0.4; never below the frames the CTC target needs), face modality dropout (p 0.15),
short hand dropout of at most 2 frames (p 0.10). Horizontal flipping is OFF: handedness and spatial orientation
may be linguistically meaningful.
"""

from __future__ import annotations

import numpy as np

from raabta_mvs.pose_preprocessing import NormalizedSequence

DEFAULT_AUGMENTATION = {
    "enabled": True,
    "spatial_scale": {"probability": 0.5, "minimum": 0.90, "maximum": 1.10},
    "spatial_translation": {"probability": 0.3, "maximum_in_shoulder_widths": 0.03},
    "rotation": {"probability": 0.3, "maximum_degrees": 5.0},
    "coordinate_noise": {"probability": 0.3, "standard_deviation_in_shoulder_widths": 0.005},
    "temporal_speed": {"probability": 0.4, "minimum": 0.85, "maximum": 1.15},
    "face_modality_dropout": {"probability": 0.15},
    "short_hand_dropout": {"probability": 0.10, "maximum_gap_in_frames": 2},
    "horizontal_flip": {"enabled": False},
}


def create_augmentation_generator(seed: int, epoch: int, clip_index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(epoch), int(clip_index)])


def augment_sequence(sequence: NormalizedSequence, settings: dict, generator: np.random.Generator, part_of_joint: np.ndarray,
                     minimum_frames: int, maximum_frames: int | None = None) -> tuple[NormalizedSequence, list[str]]:
    """A NEW augmented sequence (the input is not modified) and the list of applied transforms."""
    if not settings.get("enabled", True):
        return sequence, []
    if settings.get("horizontal_flip", {}).get("enabled"):
        raise ValueError("horizontal_flip is not implemented: left/right hand identity and orientation may be linguistic.")
    positions = sequence.positions.copy().astype(np.float64)
    joint_mask, part_mask, hand_source = sequence.joint_mask.copy(), sequence.part_mask.copy(), sequence.hand_source.copy()
    applied = []
    if generator.random() < settings["spatial_scale"]["probability"]:
        positions *= generator.uniform(settings["spatial_scale"]["minimum"], settings["spatial_scale"]["maximum"])
        applied.append("spatial_scale")
    if generator.random() < settings["rotation"]["probability"]:
        angle = np.deg2rad(generator.uniform(-1, 1) * settings["rotation"]["maximum_degrees"])
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        positions[:, :, :2] = positions[:, :, :2] @ rotation.T
        applied.append("rotation")
    if generator.random() < settings["spatial_translation"]["probability"]:
        limit = settings["spatial_translation"]["maximum_in_shoulder_widths"]
        positions[:, :, :2] += generator.uniform(-limit, limit, size=2)
        applied.append("spatial_translation")
    if generator.random() < settings["coordinate_noise"]["probability"]:
        positions += generator.normal(0, settings["coordinate_noise"]["standard_deviation_in_shoulder_widths"], size=positions.shape)
        applied.append("coordinate_noise")
    if generator.random() < settings["face_modality_dropout"]["probability"]:
        face = part_of_joint == 3
        if face.any():
            joint_mask[:, face] = False
            part_mask[:, 3] = False
            applied.append("face_modality_dropout")
    if generator.random() < settings["short_hand_dropout"]["probability"] and sequence.frame_count > 2:
        slot = int(generator.integers(0, 2))
        length = int(generator.integers(1, settings["short_hand_dropout"]["maximum_gap_in_frames"] + 1))
        start = int(generator.integers(0, max(1, sequence.frame_count - length)))
        hand = part_of_joint == 1 + slot
        joint_mask[start:start + length][:, hand] = False
        part_mask[start:start + length, 1 + slot] = False
        hand_source[start:start + length, slot] = 0
        applied.append("short_hand_dropout")
    positions[~joint_mask] = 0.0
    indices = np.arange(sequence.frame_count)
    if generator.random() < settings["temporal_speed"]["probability"]:
        factor = generator.uniform(settings["temporal_speed"]["minimum"], settings["temporal_speed"]["maximum"])
        new_length = int(round(sequence.frame_count / factor))
        if new_length >= max(minimum_frames, 1) and (maximum_frames is None or new_length <= maximum_frames):
            indices = np.clip(np.round(np.linspace(0, sequence.frame_count - 1, new_length)).astype(int), 0, sequence.frame_count - 1)
            applied.append("temporal_speed")
    times = sequence.frame_times_in_seconds
    augmented = NormalizedSequence(positions[indices].astype(np.float32), joint_mask[indices], (sequence.observed_joint_mask & joint_mask)[indices],
                                   part_mask[indices], hand_source[indices], None if times is None or "temporal_speed" in applied else times[indices],
                                   sequence.source_frame_indices[indices], sequence.normalization_reliable, sequence.joint_selection,
                                   list(sequence.notes))
    return augmented, applied
