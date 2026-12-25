"""Single-stream frame features: configurable feature groups concatenated into ONE vector per frame.

Pipeline position: dataset.py and inference.py call `extract_features(sequence, schema)` after normalisation,
resampling and (training only) augmentation, then `FeatureStandardizer.apply`. The model input dimension is
`FeatureSchema.dimension`, computed here — never hardcoded elsewhere.

Groups (J joints of the selection, C = 2 for XY or 3 for XYZ):
  global_coordinates        J x C   body-relative, shoulder widths
  joint_validity            J       usable joint mask
  part_validity             4       body, left_hand, right_hand, face
  hand_local_coordinates    42 x 2  (joint - wrist) / clip-median palm length (wrist -> middle MCP), per hand; only
                                    when the hand and its wrist are valid and a palm length exists
  hand_local_validity       42
  motion                    J x C   position[t] - position[t-1] (displacement per SAMPLED frame), only when the joint is
                                    valid in both frames; frame 0 has zero motion and an invalid motion mask
  motion_validity           J
  bone_vectors              E x C   child - parent on the documented MediaPipe pose/hand edges (no face edges)
  bone_validity             E
Presets (compact 89-joint selection unless noted):
  r1  global XY                                   178        r2 = mvs_core  r1 + joint + part validity   271
  r3  r2 + hand-local XY + hand-local validity    397        r4 = mvs_enhanced  r3 + motion + motion mask 664
  r5  r4 + bones + bone validity                  871        r6_xyz  r2 with XYZ                          360
  r7_no_face  r2 on hands_and_body (69 joints)    211        r8_no_recovery: r2 with recovered hands masked out (preprocessing)
The groups are not separate learned streams: one shared spatial projection sees the whole vector.

Standardisation: mean and standard deviation per non-binary column, fitted on TRAINING clips over VALID entries
only; masks are never standardised; values are clipped to +-5 standard deviations and invalid entries are reset
to 0 after standardisation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from raabta_mvs.landmark_schema import HAND_MIDDLE_FINGER_MCP, HAND_WRIST, JOINT_SELECTIONS, PART_NAMES
from raabta_mvs.pose_preprocessing import NormalizedSequence
from raabta_mvs.run_provenance import compute_json_hash

HYPER_GCN_FEATURE_SCHEMA = "hyper_gcn_mti_89x10_v1"
PALM_FEATURE_SCHEMA = "hyper_gcn_mti_89x10_palm_v1"
HYPER_GCN_SCHEMAS = (HYPER_GCN_FEATURE_SCHEMA, PALM_FEATURE_SCHEMA)
JOINT_CHANNELS = ("global_x", "global_y", "wrist_relative_x", "wrist_relative_y",
                  "displacement_x", "displacement_y", "observed", "usable", "relative_valid", "displacement_valid")
FEATURE_GROUPS = ("structured_joint_features", "global_coordinates", "joint_validity", "part_validity", "hand_local_coordinates", "hand_local_validity",
                  "motion", "motion_validity", "bone_vectors", "bone_validity")
FEATURE_SCHEMA_VERSION = "mvs_feature_schema_v1"
CORE_GROUPS = ("global_coordinates", "joint_validity", "part_validity")
FEATURE_PRESETS = {
    PALM_FEATURE_SCHEMA: {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2,
                          "groups": ("structured_joint_features",)},
    HYPER_GCN_FEATURE_SCHEMA: {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2,
                               "groups": ("structured_joint_features",)},
    "r1": {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2, "groups": ("global_coordinates",)},
    "mvs_core": {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2, "groups": CORE_GROUPS},
    "r3": {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2,
           "groups": CORE_GROUPS + ("hand_local_coordinates", "hand_local_validity")},
    "mvs_enhanced": {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2,
                     "groups": CORE_GROUPS + ("hand_local_coordinates", "motion", "motion_validity", "hand_local_validity")},
    "r5": {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2,
           "groups": CORE_GROUPS + ("hand_local_coordinates", "motion", "motion_validity", "hand_local_validity", "bone_vectors", "bone_validity")},
    "r6_xyz": {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 3, "groups": CORE_GROUPS},
    "r7_no_face": {"joint_selection": "hands_and_body", "coordinate_dimensions": 2, "groups": CORE_GROUPS},
    "r8_no_recovery": {"joint_selection": "compact_89_landmarks", "coordinate_dimensions": 2, "groups": CORE_GROUPS,
                       "use_recovered_hands": False},
    "full_543": {"joint_selection": "full_543_landmarks", "coordinate_dimensions": 2, "groups": CORE_GROUPS},
    "hands_only": {"joint_selection": "hands_only", "coordinate_dimensions": 2, "groups": CORE_GROUPS},
}
FEATURE_PRESETS["r2"] = FEATURE_PRESETS["mvs_core"]
FEATURE_PRESETS["r4"] = FEATURE_PRESETS["mvs_enhanced"]
BINARY_GROUPS = {"joint_validity", "part_validity", "hand_local_validity", "motion_validity", "bone_validity"}


class FeatureSchemaError(ValueError):
    """Unknown preset or incompatible feature schemas."""


@dataclass(frozen=True)
class FeatureSchema:
    name: str
    joint_selection: str
    coordinate_dimensions: int
    groups: tuple[str, ...]
    use_recovered_hands: bool = True

    def __post_init__(self) -> None:
        unknown = set(self.groups) - set(FEATURE_GROUPS)
        if unknown:
            raise FeatureSchemaError(f"unknown feature groups {sorted(unknown)}")
        if self.joint_selection not in JOINT_SELECTIONS:
            raise FeatureSchemaError(f"unknown joint selection {self.joint_selection!r}")

    @property
    def selection(self):
        return JOINT_SELECTIONS[self.joint_selection]

    def hand_positions(self) -> list[np.ndarray]:
        return [self.selection.positions_of_part("left_hand"), self.selection.positions_of_part("right_hand")]

    def group_widths(self) -> dict:
        joints, dimensions, edges = self.selection.joint_count, self.coordinate_dimensions, len(self.selection.bone_edges)
        hand_joints = sum(len(positions) for positions in self.hand_positions())
        widths = {"structured_joint_features": joints * len(JOINT_CHANNELS), "global_coordinates": joints * dimensions, "joint_validity": joints, "part_validity": len(PART_NAMES),
                  "hand_local_coordinates": hand_joints * 2, "hand_local_validity": hand_joints, "motion": joints * dimensions,
                  "motion_validity": joints, "bone_vectors": edges * dimensions, "bone_validity": edges}
        return {group: widths[group] for group in self.groups}

    @property
    def dimension(self) -> int:
        return int(sum(self.group_widths().values()))

    def binary_columns(self) -> np.ndarray:
        if self.name in HYPER_GCN_SCHEMAS:
            return np.tile([False] * 6 + [True] * 4, self.selection.joint_count)
        flags = []
        for group, width in self.group_widths().items():
            flags.extend([group in BINARY_GROUPS] * width)
        return np.asarray(flags, dtype=bool)

    def describe(self) -> dict:
        offsets, start = {}, 0
        for group, width in self.group_widths().items():
            offsets[group] = [start, start + width]
            start += width
        description = {"format_version": FEATURE_SCHEMA_VERSION, "name": self.name, "joint_selection": self.selection.describe(),
                       "coordinate_dimensions": self.coordinate_dimensions, "groups": list(self.groups), "group_column_ranges": offsets,
                       "dimension": self.dimension, "use_recovered_hands": self.use_recovered_hands,
                       "global_coordinate_layout": "joint-major: column = joint * coordinate_dimensions + coordinate (for graph encoders)",
                       "motion_definition": "displacement per sampled frame"}
        description["identity"] = compute_json_hash({key: description[key] for key in ("name", "coordinate_dimensions", "groups",
                                                                                         "use_recovered_hands")}
                                                    | {"joints": list(self.selection.joint_indices)})[:16]
        if self.name in HYPER_GCN_SCHEMAS:
            description.update(format_version=self.name, joint_channels=list(JOINT_CHANNELS),
                               region_order=list(PART_NAMES), global_coordinate_layout="joint-major: joint * 10 + channel")
            if self.name == PALM_FEATURE_SCHEMA:
                description["hand_scale"] = "per-hand clip median usable wrist to middle MCP distance, epsilon 1e-6"
            description["identity"] = compute_json_hash(description)[:16]
        return description

    @property
    def identity(self) -> str:
        return self.describe()["identity"]


def build_feature_schema(preset: str) -> FeatureSchema:
    if preset not in FEATURE_PRESETS:
        raise FeatureSchemaError(f"unknown feature schema {preset!r}; choose one of {sorted(FEATURE_PRESETS)}")
    values = FEATURE_PRESETS[preset]
    return FeatureSchema(preset, values["joint_selection"], values["coordinate_dimensions"], tuple(values["groups"]),
                         values.get("use_recovered_hands", True))


def check_feature_schema_compatibility(expected: dict, found: dict) -> None:
    if expected["identity"] != found["identity"] or expected["dimension"] != found["dimension"]:
        raise FeatureSchemaError(f"feature schema mismatch: {found['name']} ({found['dimension']}, {found['identity']}) vs "
                                 f"{expected['name']} ({expected['dimension']}, {expected['identity']}); weights cannot be transferred.")


# ---- extraction ----------------------------------------------------------------------------------

def compute_hand_local_coordinates(sequence: NormalizedSequence, schema: FeatureSchema) -> tuple[np.ndarray, np.ndarray]:
    """(T, 42, 2) wrist-relative coordinates / clip-median palm length, and (T, 42) validity."""
    frames = sequence.frame_count
    values, valid = [], []
    for positions in schema.hand_positions():
        if positions.size == 0:
            continue
        hand = sequence.positions[:, positions, :2].astype(np.float64)
        mask = sequence.joint_mask[:, positions]
        wrist_ok = mask[:, HAND_WRIST] & mask[:, HAND_MIDDLE_FINGER_MCP]
        palm = np.linalg.norm(hand[:, HAND_MIDDLE_FINGER_MCP] - hand[:, HAND_WRIST], axis=1)
        palm_scale = float(np.median(palm[wrist_ok])) if wrist_ok.any() else 0.0
        if palm_scale <= 1e-6:
            values.append(np.zeros((frames, positions.size, 2)))
            valid.append(np.zeros((frames, positions.size), dtype=bool))
            continue
        local_valid = mask & mask[:, [HAND_WRIST]]
        local = (hand - hand[:, [HAND_WRIST]]) / palm_scale
        values.append(np.where(local_valid[:, :, None], local, 0.0))
        valid.append(local_valid)
    if not values:
        return np.zeros((frames, 0, 2)), np.zeros((frames, 0), dtype=bool)
    return np.concatenate(values, axis=1), np.concatenate(valid, axis=1)


def extract_structured_joint_features(sequence: NormalizedSequence, schema: FeatureSchema) -> tuple[np.ndarray, np.ndarray]:
    positions = sequence.positions[..., :2]
    usable = sequence.joint_mask
    observed = sequence.observed_joint_mask
    relative = np.zeros_like(positions)
    relative_valid = np.zeros_like(usable)
    for hand in schema.hand_positions():
        wrist = hand[HAND_WRIST]
        relative[:, hand] = positions[:, hand] - positions[:, wrist:wrist + 1]
        relative_valid[:, hand] = usable[:, hand] & usable[:, wrist:wrist + 1] & observed[:, wrist:wrist + 1]
    if schema.name == PALM_FEATURE_SCHEMA:
        # Preserve the original observed-wrist requirement and only change local XY units.
        hands = np.concatenate(schema.hand_positions())
        local, scaled_valid = compute_hand_local_coordinates(sequence, schema)
        relative[:, hands] = local
        relative_valid[:, hands] &= scaled_valid
    displacement = np.zeros_like(positions)
    displacement[1:] = positions[1:] - positions[:-1]
    displacement_valid = np.zeros_like(usable)
    displacement_valid[1:] = usable[1:] & usable[:-1]
    features = np.concatenate((positions, relative, displacement, observed[..., None], usable[..., None],
                               relative_valid[..., None], displacement_valid[..., None]), axis=-1)
    valid = np.concatenate((np.repeat(np.stack((usable, relative_valid, displacement_valid), axis=-1), 2, axis=-1),
                            np.ones((*usable.shape, 4), dtype=bool)), axis=-1)
    return (np.where(valid, features, 0).reshape(sequence.frame_count, schema.dimension).astype(np.float32),
            valid.reshape(sequence.frame_count, schema.dimension))


def extract_features(sequence: NormalizedSequence, schema: FeatureSchema) -> tuple[np.ndarray, np.ndarray]:
    """(features (T, D) float32, value_valid (T, D) bool). Binary columns are always 'valid'."""
    if schema.name in HYPER_GCN_SCHEMAS:
        return extract_structured_joint_features(sequence, schema)
    frames = sequence.frame_count
    dimensions = schema.coordinate_dimensions
    positions = sequence.positions[:, :, :dimensions].astype(np.float64)
    if positions.shape[2] != dimensions:
        raise FeatureSchemaError(f"sequence has {positions.shape[2]} coordinates, schema needs {dimensions}")
    mask = sequence.joint_mask
    blocks, valid_blocks = [], []

    def add(values: np.ndarray, valid: np.ndarray) -> None:
        blocks.append(values.reshape(frames, -1))
        valid_blocks.append(valid.reshape(frames, -1))

    for group in schema.groups:
        if group == "global_coordinates":
            add(np.where(mask[:, :, None], positions, 0.0), np.repeat(mask[:, :, None], dimensions, axis=2))
        elif group == "joint_validity":
            add(mask.astype(np.float64), np.ones_like(mask))
        elif group == "part_validity":
            add(sequence.part_mask.astype(np.float64), np.ones_like(sequence.part_mask))
        elif group in ("hand_local_coordinates", "hand_local_validity"):
            local, local_valid = compute_hand_local_coordinates(sequence, schema)
            if group == "hand_local_coordinates":
                add(local, np.repeat(local_valid[:, :, None], 2, axis=2))
            else:
                add(local_valid.astype(np.float64), np.ones_like(local_valid))
        elif group in ("motion", "motion_validity"):
            motion = np.zeros_like(positions)
            motion_valid = np.zeros_like(mask)
            if frames > 1:
                motion_valid[1:] = mask[1:] & mask[:-1]
                motion[1:] = np.where(motion_valid[1:, :, None], positions[1:] - positions[:-1], 0.0)
            if group == "motion":
                add(motion, np.repeat(motion_valid[:, :, None], dimensions, axis=2))
            else:
                add(motion_valid.astype(np.float64), np.ones_like(motion_valid))
        elif group in ("bone_vectors", "bone_validity"):
            edges = np.asarray(schema.selection.bone_edges, dtype=int).reshape(-1, 2)
            bone_valid = mask[:, edges[:, 0]] & mask[:, edges[:, 1]]
            bones = np.where(bone_valid[:, :, None], positions[:, edges[:, 1]] - positions[:, edges[:, 0]], 0.0)
            if group == "bone_vectors":
                add(bones, np.repeat(bone_valid[:, :, None], dimensions, axis=2))
            else:
                add(bone_valid.astype(np.float64), np.ones_like(bone_valid))
    features = np.concatenate(blocks, axis=1).astype(np.float32)
    valid = np.concatenate(valid_blocks, axis=1).astype(bool)
    if features.shape[1] != schema.dimension:
        raise FeatureSchemaError(f"extracted {features.shape[1]} features, schema says {schema.dimension}")
    return features, valid


# ---- standardisation -----------------------------------------------------------------------------

class FeatureStandardizer:
    """Per-column statistics over valid entries of TRAINING clips; binary columns pass through."""

    def __init__(self, schema: FeatureSchema, minimum_standard_deviation: float = 1e-4, clipping_standard_deviations: float = 5.0,
                 enabled: bool = True):
        self.schema_identity = schema.identity
        self.minimum_variance_samples = 1 if schema.name in HYPER_GCN_SCHEMAS else 2
        self.binary = schema.binary_columns()
        self.minimum_standard_deviation = minimum_standard_deviation
        self.clipping_standard_deviations = clipping_standard_deviations
        self.enabled = enabled
        dimension = schema.dimension
        self.count = np.zeros(dimension)
        self.total = np.zeros(dimension)
        self.total_squares = np.zeros(dimension)
        self.mean = np.zeros(dimension, dtype=np.float32)
        self.standard_deviation = np.ones(dimension, dtype=np.float32)
        self.fitted = False
        self.fitted_on = None

    def accumulate(self, features: np.ndarray, valid: np.ndarray) -> None:
        values = np.where(valid, features.astype(np.float64), 0.0)
        self.count += valid.sum(axis=0)
        self.total += values.sum(axis=0)
        self.total_squares += (values ** 2).sum(axis=0)

    def finalise(self, fitted_on: dict) -> None:
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(self.count > 0, self.total / np.maximum(self.count, 1), 0.0)
            variance = np.where(self.count >= self.minimum_variance_samples, self.total_squares / np.maximum(self.count, 1) - mean ** 2, 1.0)
        deviation = np.sqrt(np.clip(variance, 0, None))
        self.mean = np.where(self.binary, 0.0, mean).astype(np.float32)
        self.standard_deviation = np.where(self.binary, 1.0, np.maximum(deviation, self.minimum_standard_deviation)).astype(np.float32)
        self.fitted, self.fitted_on = True, fitted_on

    def apply(self, features: np.ndarray, valid: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return np.where(valid | self.binary, features, 0.0).astype(np.float32)
        if not self.fitted:
            raise RuntimeError("FeatureStandardizer.apply before fitting on training data.")
        standardised = (features - self.mean) / self.standard_deviation
        limit = self.clipping_standard_deviations
        standardised = np.clip(standardised, -limit, limit)
        standardised = np.where(self.binary, features, standardised)
        return np.where(valid | self.binary, standardised, 0.0).astype(np.float32)

    def describe(self) -> dict:
        return {"schema_identity": self.schema_identity, "enabled": self.enabled, "fitted": self.fitted, "fitted_on": self.fitted_on,
                "minimum_standard_deviation": self.minimum_standard_deviation,
                "clipping_standard_deviations": self.clipping_standard_deviations, "mean": self.mean.tolist(),
                "standard_deviation": self.standard_deviation.tolist(), "valid_counts": self.count.astype(int).tolist(),
                "identity": compute_json_hash([self.mean.round(6).tolist(), self.standard_deviation.round(6).tolist()])[:16]}

    @classmethod
    def from_description(cls, values: dict, schema: FeatureSchema) -> "FeatureStandardizer":
        if values["schema_identity"] != schema.identity:
            raise FeatureSchemaError("normalisation statistics belong to another feature schema")
        standardizer = cls(schema, values["minimum_standard_deviation"], values["clipping_standard_deviations"], values["enabled"])
        standardizer.mean = np.asarray(values["mean"], dtype=np.float32)
        standardizer.standard_deviation = np.asarray(values["standard_deviation"], dtype=np.float32)
        standardizer.count = np.asarray(values.get("valid_counts", np.zeros(schema.dimension)), dtype=np.float64)
        standardizer.fitted, standardizer.fitted_on = values["fitted"], values.get("fitted_on")
        return standardizer

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.describe()), encoding="utf-8")
