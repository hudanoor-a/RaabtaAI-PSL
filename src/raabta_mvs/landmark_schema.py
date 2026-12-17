"""Versioned definition of the canonical raw 1,662-value MediaPipe Holistic row.

Pipeline position: the downstream (training, validation, inference) definition of the raw row written by
`raabta_pose_extraction` (faacf89 and the ad5771e version merged into main both
write this layout; that package keeps its own constants and is not modified here). Every downstream module uses these constants instead
of hardcoded slices. numpy only; never imports MediaPipe.

Storage order was read from `mediapipe_models.flatten_holistic_results` (not assumed):

    component    landmarks  values/landmark  values  first value  first joint
    body (pose)  33         4 (x, y, z, v)   132     0            0
    left_hand    21         3 (x, y, z)      63      132          33
    right_hand   21         3 (x, y, z)      63      195          54
    face         468        3 (x, y, z)      1404    258          75
    total        543                         1662

Part order for the (T, 4) part mask is the storage order: body, left_hand, right_hand, face.

Left/right convention. MediaPipe Pose names its landmarks from the SUBJECT's point of view
(landmark 15 = the signer's left wrist). Holistic crops each hand from the corresponding pose wrist,
so `left_hand` is the signer's anatomical left hand when the input frame is not mirrored. The
extraction measures this per run (missing_hand_recovery.measure_hand_slot_to_pose_wrist_convention)
instead of trusting it; the pose-extraction validation report re-checks it on the extracted data.

x and y are normalised to the frame width and height (so they are NOT in a common unit for
non-square frames); z of pose, hands and face have different origins and scales and must never be
combined into one metric 3D distance.

Face refinement: `refine_face_landmarks: true` yields 478 points; points 468-477 (irises) are
dropped, so the first 468 are stored and the layout is identical with or without refinement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RAW_LANDMARK_SCHEMA_VERSION = "raw_holistic_1662_v1"
MEDIAPIPE_VERSION_USED_FOR_SCHEMA = "0.10.21"
FACE_REFINEMENT_BEHAVIOUR = "refine_face_landmarks=true gives 478 points; points 468-477 (irises) are dropped"
RAW_VALUES_PER_FRAME = 1662
RAW_JOINT_COUNT = 543
PART_NAMES = ("body", "left_hand", "right_hand", "face")
HAND_SLOT_NAMES = ("left_hand", "right_hand")

HAND_SOURCE_EMPTY = 0
HAND_SOURCE_HOLISTIC = 1
HAND_SOURCE_RECOVERED = 2
HAND_SOURCE_INTERPOLATED = 3   # reserved: derived preprocessing artifacts only, never canonical observations
CANONICAL_HAND_SOURCE_VALUES = (HAND_SOURCE_EMPTY, HAND_SOURCE_HOLISTIC, HAND_SOURCE_RECOVERED)

BODY_LANDMARK_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
)
HAND_LANDMARK_NAMES = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_finger_mcp", "index_finger_pip",
    "index_finger_dip", "index_finger_tip", "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip",
    "middle_finger_tip", "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip", "pinky_mcp",
    "pinky_pip", "pinky_dip", "pinky_tip",
)

BODY_NOSE, BODY_LEFT_SHOULDER, BODY_RIGHT_SHOULDER = 0, 11, 12
BODY_LEFT_WRIST, BODY_RIGHT_WRIST = 15, 16
HAND_WRIST, HAND_MIDDLE_FINGER_MCP = 0, 9


@dataclass(frozen=True)
class LandmarkComponent:
    """One block of the raw row."""

    name: str
    landmark_count: int
    values_per_landmark: int
    coordinate_names: tuple[str, ...]
    first_value: int
    first_joint: int

    @property
    def value_count(self) -> int:
        return self.landmark_count * self.values_per_landmark

    @property
    def value_slice(self) -> slice:
        return slice(self.first_value, self.first_value + self.value_count)

    @property
    def joint_slice(self) -> slice:
        return slice(self.first_joint, self.first_joint + self.landmark_count)


BODY = LandmarkComponent("body", 33, 4, ("x", "y", "z", "visibility"), 0, 0)
LEFT_HAND = LandmarkComponent("left_hand", 21, 3, ("x", "y", "z"), 132, 33)
RIGHT_HAND = LandmarkComponent("right_hand", 21, 3, ("x", "y", "z"), 195, 54)
FACE = LandmarkComponent("face", 468, 3, ("x", "y", "z"), 258, 75)
COMPONENTS = (BODY, LEFT_HAND, RIGHT_HAND, FACE)
COMPONENT_BY_NAME = {component.name: component for component in COMPONENTS}

assert sum(component.value_count for component in COMPONENTS) == RAW_VALUES_PER_FRAME
assert sum(component.landmark_count for component in COMPONENTS) == RAW_JOINT_COUNT


def list_joint_names() -> list[str]:
    """543 names, in joint order: body_<name>, left_hand_<name>, right_hand_<name>, face_mesh_<index>."""
    return ([f"body_{name}" for name in BODY_LANDMARK_NAMES]
            + [f"left_hand_{name}" for name in HAND_LANDMARK_NAMES]
            + [f"right_hand_{name}" for name in HAND_LANDMARK_NAMES]
            + [f"face_mesh_{index}" for index in range(FACE.landmark_count)])


def describe_raw_landmark_schema() -> dict:
    """JSON description written next to every extraction (feature_schema / landmark_schema records)."""
    return {
        "schema_version": RAW_LANDMARK_SCHEMA_VERSION,
        "values_per_frame": RAW_VALUES_PER_FRAME,
        "joint_count": RAW_JOINT_COUNT,
        "dtype": "float32",
        "components": [{"name": c.name, "landmark_count": c.landmark_count, "values_per_landmark": c.values_per_landmark,
                        "coordinate_names": list(c.coordinate_names), "first_value": c.first_value,
                        "first_joint": c.first_joint} for c in COMPONENTS],
        "part_mask_order": list(PART_NAMES),
        "hand_source_values": {"0": "missing", "1": "holistic_detection", "2": "secondary_hand_detector_recovery",
                               "3": "short_gap_interpolation (derived artifacts only)"},
        "left_right_convention": "anatomical (signer's) left/right; left_hand is cropped from pose landmark 15 (left_wrist); "
                                 "measured per extraction run",
        "missing_value_convention": "a part that was not detected is stored as zeros; validity is given by the masks",
        "coordinate_convention": "x, y normalised to frame width and height; z per component, not comparable across components",
        "mediapipe_version": MEDIAPIPE_VERSION_USED_FOR_SCHEMA,
        "face_refinement": FACE_REFINEMENT_BEHAVIOUR,
    }


def check_raw_clip_shape(raw_clip: np.ndarray) -> None:
    if raw_clip.ndim != 2 or raw_clip.shape[1] != RAW_VALUES_PER_FRAME:
        raise ValueError(f"Expected a (T, {RAW_VALUES_PER_FRAME}) raw clip, got shape {raw_clip.shape}.")


def read_component(raw_clip: np.ndarray, component_name: str) -> np.ndarray:
    """(T, 1662) -> (T, landmarks, values_per_landmark) view of one component."""
    component = COMPONENT_BY_NAME[component_name]
    return raw_clip[:, component.value_slice].reshape(raw_clip.shape[0], component.landmark_count,
                                                      component.values_per_landmark)


def read_body_landmarks(raw_clip: np.ndarray) -> np.ndarray:
    """(T, 33, 4): x, y, z, visibility."""
    return read_component(raw_clip, "body")


def read_hand_slot(raw_clip: np.ndarray, slot_name: str) -> np.ndarray:
    """(T, 21, 3) for one hand slot."""
    return read_component(raw_clip, slot_name)


def write_hand_slot(raw_clip: np.ndarray, frame_index: int, slot_name: str, hand: np.ndarray) -> None:
    """Write one (21, 3) hand into a raw clip, in place."""
    raw_clip[frame_index, COMPONENT_BY_NAME[slot_name].value_slice] = np.asarray(hand, dtype=np.float32).reshape(-1)


def clear_hand_slot(raw_clip: np.ndarray, frame_indices: np.ndarray, slot_name: str) -> None:
    raw_clip[frame_indices, COMPONENT_BY_NAME[slot_name].value_slice] = 0.0


def find_present_parts(raw_clip: np.ndarray) -> np.ndarray:
    """(T, 4) bool in PART_NAMES order: the part block is not all zeros (the storage convention for 'detected')."""
    return np.stack([np.any(raw_clip[:, component.value_slice] != 0, axis=1) for component in COMPONENTS], axis=1)


def read_xy_joints(raw_clip: np.ndarray) -> np.ndarray:
    """(T, 543, 2) normalised x, y of every joint in joint order."""
    return np.concatenate([read_component(raw_clip, component.name)[:, :, :2] for component in COMPONENTS], axis=1)


def read_xyz_joints(raw_clip: np.ndarray) -> np.ndarray:
    """(T, 543, 3) x, y, z of every joint (z NOT comparable across components)."""
    return np.concatenate([read_component(raw_clip, component.name)[:, :, :3] for component in COMPONENTS], axis=1)


def convert_normalised_xy_to_pixels(xy: np.ndarray, frame_width_in_pixels: float | None,
                                    frame_height_in_pixels: float | None) -> np.ndarray:
    """Aspect-ratio-corrected coordinates: x * width, y * height. Unknown size -> unchanged (square assumption)."""
    if not frame_width_in_pixels or not frame_height_in_pixels:
        return np.asarray(xy, dtype=np.float64)
    scale = np.array([float(frame_width_in_pixels), float(frame_height_in_pixels)])
    return np.asarray(xy, dtype=np.float64) * scale


# ---- compact joint schemas for the single-stream model -------------------------------------------------

POSE_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15),
                    (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23),
                    (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32))
HAND_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
                    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))

# PROVISIONAL compact schema (not an existing project decision: the repository holds no 89-joint index list).
# Body: MediaPipe pose 0-26 (everything except ankles, heels and foot indices 27-32); knees 25-26 are usually
# out of frame and are then masked by the visibility threshold. Face: 20 points derived from the 22 points the
# repository's overlay_rendering.py marks as the training face schema, minus forehead (10) and chin (152), which
# are anchors that a covered face does not provide:
#   mouth 6:   61 left corner, 291 right corner, 0 upper-lip top, 17 lower-lip bottom, 13 inner upper lip, 14 inner lower lip
#   eyes 8:    33 / 133 right-eye outer / inner corner, 159 / 145 right upper / lower lid,
#              263 / 362 left-eye outer / inner corner, 386 / 374 left upper / lower lid
#   brows 6:   70, 105, 107 right eyebrow (outer -> inner), 300, 334, 336 left eyebrow (outer -> inner)
COMPACT_BODY_LANDMARKS = tuple(range(27))
COMPACT_FACE_MESH_POINTS = (61, 291, 0, 17, 13, 14, 33, 133, 159, 145, 263, 362, 386, 374, 70, 105, 107, 300, 334, 336)
COMPACT_FACE_MESH_POINT_MEANINGS = {
    61: "mouth corner (image left)", 291: "mouth corner (image right)", 0: "upper lip top", 17: "lower lip bottom",
    13: "inner upper lip", 14: "inner lower lip", 33: "right eye outer corner", 133: "right eye inner corner",
    159: "right eye upper lid", 145: "right eye lower lid", 263: "left eye outer corner", 362: "left eye inner corner",
    386: "left eye upper lid", 374: "left eye lower lid", 70: "right eyebrow outer", 105: "right eyebrow middle",
    107: "right eyebrow inner", 300: "left eyebrow outer", 334: "left eyebrow middle", 336: "left eyebrow inner"}
COMPACT_SCHEMA_STATUS = "provisional (defined in this repository for the MVS; replace when the project fixes its 89-joint list)"


@dataclass(frozen=True)
class JointSelection:
    """An ordered subset of the 543 raw joints, with the part each selected joint belongs to."""

    name: str
    joint_indices: tuple[int, ...]       # indices into the 543-joint order
    part_of_joint: tuple[int, ...]       # 0 body, 1 left_hand, 2 right_hand, 3 face
    bone_edges: tuple[tuple[int, int], ...]   # (parent, child) as positions in joint_indices
    status: str

    @property
    def joint_count(self) -> int:
        return len(self.joint_indices)

    def positions_of_part(self, part_name: str) -> np.ndarray:
        return np.flatnonzero(np.asarray(self.part_of_joint) == PART_NAMES.index(part_name))

    def describe(self) -> dict:
        names = list_joint_names()
        return {"name": self.name, "joint_count": self.joint_count, "joint_indices": list(self.joint_indices),
                "joint_names": [names[index] for index in self.joint_indices], "part_of_joint": list(self.part_of_joint),
                "bone_edges": [list(edge) for edge in self.bone_edges], "status": self.status,
                "raw_schema_version": RAW_LANDMARK_SCHEMA_VERSION}


def build_joint_selection(name: str, body: tuple[int, ...], include_hands: bool, face_points: tuple[int, ...], status: str) -> JointSelection:
    indices, parts = [], []
    for landmark in body:
        indices.append(BODY.first_joint + landmark)
        parts.append(0)
    if include_hands:
        for part_index, component in ((1, LEFT_HAND), (2, RIGHT_HAND)):
            indices.extend(range(component.first_joint, component.first_joint + component.landmark_count))
            parts.extend([part_index] * component.landmark_count)
    for point in face_points:
        indices.append(FACE.first_joint + point)
        parts.append(3)
    position = {joint: index for index, joint in enumerate(indices)}
    edges = []
    for first, second in POSE_CONNECTIONS:
        if BODY.first_joint + first in position and BODY.first_joint + second in position:
            edges.append((position[BODY.first_joint + first], position[BODY.first_joint + second]))
    for component in (LEFT_HAND, RIGHT_HAND):
        for first, second in HAND_CONNECTIONS:
            if component.first_joint + first in position and component.first_joint + second in position:
                edges.append((position[component.first_joint + first], position[component.first_joint + second]))
    return JointSelection(name, tuple(indices), tuple(parts), tuple(edges), status)


# Left-right mirror partners (a left-handed signer, a mirrored camera image): MediaPipe pose landmark pairs, and the pairs
# among the 20 compact face points (0, 17, 13 and 14 lie on the middle line). Face points outside COMPACT_FACE_MESH_POINTS
# have no partner here. Same tables as the mirror augmentation on helm/robust-fixes (a69df42).
BODY_MIRROR_PAIRS = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
                     (23, 24), (25, 26), (27, 28), (29, 30), (31, 32))
FACE_MIRROR_PAIRS = ((61, 291), (33, 263), (133, 362), (159, 386), (145, 374), (70, 300), (105, 334), (107, 336))


def mirror_raw_joint_index() -> np.ndarray:
    """(543,) raw joint index of each joint's mirror partner: body pairs, left hand <-> right hand, compact face pairs;
    every other joint is its own partner."""
    partner = np.arange(RAW_JOINT_COUNT)
    for first, second in BODY_MIRROR_PAIRS:
        partner[BODY.first_joint + first], partner[BODY.first_joint + second] = BODY.first_joint + second, BODY.first_joint + first
    for landmark in range(LEFT_HAND.landmark_count):
        partner[LEFT_HAND.first_joint + landmark] = RIGHT_HAND.first_joint + landmark
        partner[RIGHT_HAND.first_joint + landmark] = LEFT_HAND.first_joint + landmark
    for first, second in FACE_MIRROR_PAIRS:
        partner[FACE.first_joint + first], partner[FACE.first_joint + second] = FACE.first_joint + second, FACE.first_joint + first
    return partner


def mirror_joint_permutation(selection: "JointSelection") -> np.ndarray:
    """(J,) for each position of the selection, the position of its mirror partner (itself when the partner is not
    selected). Mirrored positions = positions[:, permutation] with x negated."""
    partner = mirror_raw_joint_index()
    position = {joint: index for index, joint in enumerate(selection.joint_indices)}
    return np.array([position.get(int(partner[joint]), index) for index, joint in enumerate(selection.joint_indices)], dtype=int)


JOINT_SELECTIONS = {
    "compact_89_landmarks": build_joint_selection("compact_89_landmarks", COMPACT_BODY_LANDMARKS, True, COMPACT_FACE_MESH_POINTS,
                                                  COMPACT_SCHEMA_STATUS),
    "full_543_landmarks": build_joint_selection("full_543_landmarks", tuple(range(33)), True, tuple(range(468)), "all raw joints"),
    "hands_and_body": build_joint_selection("hands_and_body", COMPACT_BODY_LANDMARKS, True, (), "compact body + both hands, no face"),
    "hands_only": build_joint_selection("hands_only", (), True, (), "both hands only"),
}
assert JOINT_SELECTIONS["compact_89_landmarks"].joint_count == 89
