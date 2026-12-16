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

Optional transforms (off unless configured, so older configurations give the same augmented clips):
  temporal_speed.distribution     "uniform" (default) or "log_uniform" (equal odds of slower and faster);
  temporal_speed.maximum_output_frames  slower clips are never stretched past this length (memory guard).
  bone_length_jitter              per-clip body proportions: every bone of the skeleton tree is rescaled about its
                                  parent joint. One factor per body part (arms, hands, head and face) plus a small
                                  per-bone jitter. Shoulders and hips (the normalisation frame) are never rescaled.
                                  Children follow their parent, so a hand moves with its wrist.
  hand_segment_dropout            long missing-hand stretches, like real tracking loss: 1 to maximum_segments
                                  segments of one hand, each up to maximum_segment_fraction of the clip; with
                                  whole_clip_probability one hand is removed for the whole clip. Optional left_hand_share:
                                  chance that the dropped hand is the left one (default: even odds).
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
    "temporal_speed": {"probability": 0.4, "minimum": 0.85, "maximum": 1.15, "distribution": "uniform", "maximum_output_frames": None},
    "face_modality_dropout": {"probability": 0.15},
    "short_hand_dropout": {"probability": 0.10, "maximum_gap_in_frames": 2},
    "horizontal_flip": {"enabled": False},
    "bone_length_jitter": {"probability": 0.0, "part_scale_maximum": 0.12, "per_bone_standard_deviation": 0.03},
    "hand_segment_dropout": {"probability": 0.0, "maximum_segments": 2, "maximum_segment_fraction": 0.4, "whole_clip_probability": 0.1,
                             "left_hand_share": None},
}
BODY_LEFT_SHOULDER, BODY_RIGHT_SHOULDER, BODY_LEFT_WRIST, BODY_RIGHT_WRIST, BODY_NOSE = 11, 12, 15, 16, 0
TORSO_BODY_LANDMARKS = {11, 12, 23, 24}


def create_augmentation_generator(seed: int, epoch: int, clip_index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(epoch), int(clip_index)])


def build_skeleton_tree(part_of_joint: np.ndarray, bone_edges) -> tuple[list[int], np.ndarray, np.ndarray]:
    """(joint order root-first, parent of each joint or -1, bone group of each joint's parent bone).

    Bone groups: 0 fixed (torso and links that only carry a part along), 1 arm, 2 hand, 3 head and face.
    Positions follow the compact schemas: body joints are MediaPipe pose landmarks 0..26 in order, then the left and
    right hands (21 each, wrist first), then face points. Hands hang from the pose wrists, face points from the nose."""
    part_of_joint = np.asarray(part_of_joint)
    count = len(part_of_joint)
    neighbours: dict = {joint: [] for joint in range(count)}
    for first, second in bone_edges:
        neighbours[first].append(second)
        neighbours[second].append(first)
    body = np.flatnonzero(part_of_joint == 0)
    hands = [np.flatnonzero(part_of_joint == part) for part in (1, 2)]
    face = np.flatnonzero(part_of_joint == 3)
    parent = np.full(count, -1)
    group = np.zeros(count, dtype=int)
    links = {}
    if len(body) > BODY_RIGHT_WRIST:
        for hand, wrist in zip(hands, (BODY_LEFT_WRIST, BODY_RIGHT_WRIST)):
            if len(hand):
                links[int(hand[0])] = int(body[wrist])
        for point in face:
            links[int(point)] = int(body[BODY_NOSE])
    roots = [int(body[BODY_LEFT_SHOULDER])] if len(body) > BODY_LEFT_SHOULDER else []
    roots += [int(body[BODY_NOSE])] if len(body) else []
    roots += [int(hand[0]) for hand in hands if len(hand)]
    order, seen = [], set()

    def visit(root: int) -> None:
        queue = [root]
        seen.add(root)
        while queue:
            joint = queue.pop(0)
            order.append(joint)
            children = sorted(neighbours[joint]) + sorted(child for child, owner in links.items() if owner == joint)
            for child in children:
                if child not in seen:
                    seen.add(child)
                    parent[child] = joint
                    queue.append(child)

    for root in roots:
        if root not in seen:
            visit(root)
    for joint in range(count):
        if joint not in seen:
            visit(joint)
    body_landmark = {int(position): landmark for landmark, position in enumerate(body)}
    for joint in range(count):
        owner = parent[joint]
        if owner < 0 or links.get(joint) == owner and part_of_joint[joint] in (1, 2):
            continue
        part = part_of_joint[joint]
        if part in (1, 2):
            group[joint] = 2
        elif part == 3:
            group[joint] = 3
        elif body_landmark.get(joint, -1) <= 10:
            group[joint] = 3
        elif body_landmark[joint] in TORSO_BODY_LANDMARKS and body_landmark.get(int(owner), -1) in TORSO_BODY_LANDMARKS:
            group[joint] = 0
        elif body_landmark[joint] >= 23:
            group[joint] = 0
        else:
            group[joint] = 1
    return order, parent, group


def jitter_bone_lengths(positions: np.ndarray, joint_mask: np.ndarray, tree, factors: np.ndarray) -> np.ndarray:
    """Rescale every bone (joint minus parent) by factors[joint]. A joint whose parent is missing in a frame moves
    with the parent's displacement only, so missing joints never create new geometry."""
    order, parent, _ = tree
    result = positions.copy()
    displacement = np.zeros_like(positions)
    for joint in order:
        owner = parent[joint]
        if owner < 0:
            continue
        both = joint_mask[:, joint] & joint_mask[:, owner]
        moved = displacement[:, owner].copy()
        bone = positions[:, joint] - positions[:, owner]
        moved[both] += (factors[joint] - 1.0) * bone[both]
        displacement[:, joint] = moved
    result += displacement
    return result


def augment_sequence(sequence: NormalizedSequence, settings: dict, generator: np.random.Generator, part_of_joint: np.ndarray,
                     minimum_frames: int, bone_edges=None) -> tuple[NormalizedSequence, list[str]]:
    """A NEW augmented sequence (the input is not modified) and the list of applied transforms.
    `bone_edges` (the joint selection's bone list) is needed only for bone_length_jitter."""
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
    bones = settings.get("bone_length_jitter") or {}
    if bones.get("probability", 0) > 0 and generator.random() < bones["probability"]:
        if bone_edges is None:
            raise ValueError("bone_length_jitter needs the joint selection's bone_edges.")
        tree = build_skeleton_tree(part_of_joint, bone_edges)
        limit = bones["part_scale_maximum"]
        part_factor = np.concatenate([[1.0], generator.uniform(1 - limit, 1 + limit, size=3)])   # fixed, arm, hand, head
        factors = part_factor[tree[2]] * np.exp(generator.normal(0, bones["per_bone_standard_deviation"], size=len(part_of_joint)))
        factors[tree[2] == 0] = 1.0
        positions = jitter_bone_lengths(positions, joint_mask, tree, factors)
        applied.append("bone_length_jitter")
    segments = settings.get("hand_segment_dropout") or {}
    if segments.get("probability", 0) > 0 and generator.random() < segments["probability"] and sequence.frame_count > 2:
        share = segments.get("left_hand_share")
        pick = (lambda: 0 if generator.random() < share else 1) if share is not None else (lambda: int(generator.integers(0, 2)))
        if generator.random() < segments["whole_clip_probability"]:
            spans = [(pick(), 0, sequence.frame_count)]
        else:
            longest = max(1, int(segments["maximum_segment_fraction"] * sequence.frame_count))
            spans = []
            for _ in range(int(generator.integers(1, segments["maximum_segments"] + 1))):
                length = int(generator.integers(1, longest + 1))
                spans.append((pick(), int(generator.integers(0, max(1, sequence.frame_count - length + 1))), length))
        for slot, start, length in spans:
            hand = part_of_joint == 1 + slot
            joint_mask[start:start + length][:, hand] = False
            part_mask[start:start + length, 1 + slot] = False
            hand_source[start:start + length, slot] = 0
        applied.append("hand_segment_dropout")
    positions[~joint_mask] = 0.0
    indices = np.arange(sequence.frame_count)
    speed = settings["temporal_speed"]
    if generator.random() < speed["probability"]:
        if speed.get("distribution", "uniform") == "log_uniform":
            factor = float(np.exp(generator.uniform(np.log(speed["minimum"]), np.log(speed["maximum"]))))
        elif speed.get("distribution", "uniform") == "uniform":
            factor = generator.uniform(speed["minimum"], speed["maximum"])
        else:
            raise ValueError(f"temporal_speed.distribution must be uniform or log_uniform, not {speed['distribution']!r}")
        new_length = int(round(sequence.frame_count / factor))
        if speed.get("maximum_output_frames"):
            new_length = min(new_length, max(int(speed["maximum_output_frames"]), sequence.frame_count))
        if new_length >= max(minimum_frames, 1):
            indices = np.clip(np.round(np.linspace(0, sequence.frame_count - 1, new_length)).astype(int), 0, sequence.frame_count - 1)
            applied.append("temporal_speed")
    times = sequence.frame_times_in_seconds
    augmented = NormalizedSequence(positions[indices].astype(np.float32), joint_mask[indices], sequence.observed_joint_mask[indices],
                                   part_mask[indices], hand_source[indices], None if times is None or "temporal_speed" in applied else times[indices],
                                   sequence.source_frame_indices[indices], sequence.normalization_reliable, sequence.joint_selection,
                                   list(sequence.notes))
    return augmented, applied
