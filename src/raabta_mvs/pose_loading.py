"""Find and read extracted pose clips from one or more pose roots (attached Kaggle datasets or local folders).

Pipeline position: first step of the downstream pipeline (manifest building, extraction validation,
training, evaluation, inference). numpy only.

Supported layouts (detected per file, several roots and datasets may be mixed in one call):
  raabta_clip_folder  output of raabta_pose_extraction (commit faacf89 and later):
                      .../<dataset>[ _FAILED_VALIDATION]/signer<SS>/<clip_id>/<clip_id>.npy
                      + hand_source.npy (0 empty, 1 Holistic, 2 recovered) + extraction_report.json
                      (frame rate, frame size, signer/sentence/repetition numbers, quality, settings used);
                      failed clips are listed in the dataset folder's clip_reports.jsonl.
  flat_npy            earlier extractions: any <name>.npy holding a (T, 1662) float array, identity parsed
                      from the relative path (default patterns below, or an explicit regex with named groups
                      `signer`, `sentence` and optionally `repetition`).
Nothing is assumed about a layout that is not described here: an incompatible array is reported, not read.

Masks. Neither layout stores masks, so they are INFERRED conservatively and flagged (`masks_inferred`):
a part is observed when its block is not all zeros and finite (hand slots also need hand_source != 0
when hand_source exists); a joint is valid when its part is observed, its values are finite, x and y lie
within 0.5 frame sizes of the frame, and — body joints only — MediaPipe visibility >= threshold. No
per-landmark confidence is invented for hands or face. Sequence-padding masks are created later by the
batch collation; usable-derived masks (after optional interpolation) by pose_preprocessing.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from raabta_mvs.landmark_schema import (
    BODY,
    COMPONENTS,
    HAND_SOURCE_EMPTY,
    HAND_SOURCE_HOLISTIC,
    RAW_JOINT_COUNT,
    RAW_VALUES_PER_FRAME,
    find_present_parts,
)

LAYOUT_RAABTA_CLIP_FOLDER = "raabta_clip_folder"
LAYOUT_FLAT_NPY = "flat_npy"
HAND_SOURCE_FILE_NAME = "hand_source.npy"
REPORT_FILE_NAME = "extraction_report.json"
CLIP_REPORTS_FILE_NAME = "clip_reports.jsonl"
MAXIMUM_COORDINATE_DISTANCE_OUTSIDE_FRAME = 0.5
DEFAULT_IDENTITY_PATTERNS = (
    r"(?:^|/)(?P<signer>\d+)_(?P<sentence>\d+)(?:_(?P<repetition>\d+))?$",
    r"(?:^|/)(?P<signer>\d+)/(?P<sentence>\d+)$",
    r"(?i)(?:^|/)signer[ _-]?(?P<signer>\d+)/(?:.*/)?(?:sentence[ _-]?)?(?P<sentence>\d+)$",
    r"(?:^|/)(?P<signer>\d+)/(?P<sentence>\d+)/(?P<repetition>\d+)$",
)
IGNORED_FOLDER_NAMES = {"run_summaries", "review_frames", "primary", "enhanced", "started_clips"}


class PoseDataError(ValueError):
    """Pose files cannot be read without guessing, or are incompatible with the 1,662-value schema."""


def normalise_identifier(value) -> str:
    """'007' -> '7' (numbers compare as numbers across datasets that pad differently); other text is stripped."""
    text = str(value).strip()
    return str(int(text)) if text.isdigit() else text


def format_clip_identifier(signer: int, sentence: str, repetition: int | None, widths: dict | None = None) -> str:
    widths = widths or {"signer": 2, "sentence": 2}
    sentence_text = f"{int(sentence):0{widths.get('sentence', 2)}d}" if str(sentence).isdigit() else str(sentence)
    identifier = f"{signer:0{widths.get('signer', 2)}d}_{sentence_text}"
    return identifier + (f"_{repetition:02d}" if repetition is not None else "")


@dataclass
class PoseClipRecord:
    """One clip in the inventory (available or failed)."""

    dataset_name: str
    clip_id: str
    signer_id: int
    sentence_id: str                    # normalised (see normalise_identifier)
    repetition_id: int | None
    status: str                         # "available" | "extraction_failed"
    layout: str | None
    extraction_label: str               # e.g. "previous" or "improved"
    landmark_path: str | None
    hand_source_path: str | None = None
    report_path: str | None = None
    frames_per_second: float | None = None
    frame_width_in_pixels: int | None = None
    frame_height_in_pixels: int | None = None
    frame_count: int | None = None
    signer_failed_validation: bool = False
    extraction_settings_used: str | None = None
    failure_reason: str | None = None
    face_covered: bool | None = None
    source_checksum: str | None = None

    @property
    def identity_key(self) -> tuple:
        return (self.dataset_name, self.signer_id, self.sentence_id, self.repetition_id)

    def to_dictionary(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dictionary(cls, values: dict) -> "PoseClipRecord":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in values.items() if key in known})


@dataclass
class PoseClip:
    record: PoseClipRecord
    landmarks: np.ndarray               # (T, 1662) float32, invalid values zeroed
    hand_source: np.ndarray             # (T, 2) uint8
    part_mask: np.ndarray               # (T, 4) bool  detector observations: body, left_hand, right_hand, face
    joint_mask: np.ndarray              # (T, 543) bool
    timestamps_in_seconds: np.ndarray | None
    masks_inferred: bool
    hand_source_inferred: bool
    report: dict
    notes: list[str] = field(default_factory=list)

    @property
    def frame_count(self) -> int:
        return int(self.landmarks.shape[0])

    @property
    def frame_size(self) -> tuple[int, int] | None:
        width, height = self.record.frame_width_in_pixels, self.record.frame_height_in_pixels
        return (int(width), int(height)) if width and height else None


# ---- masks ---------------------------------------------------------------------------------------

def compute_observation_masks(landmarks: np.ndarray, hand_source: np.ndarray | None,
                              minimum_body_joint_visibility: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """(part_mask (T, 4), joint_mask (T, 543)) from detection availability, finite values, frame bounds and, for
    body joints only, MediaPipe visibility."""
    frame_count = landmarks.shape[0]
    present = find_present_parts(np.nan_to_num(landmarks, nan=0.0, posinf=0.0, neginf=0.0))
    if hand_source is not None:
        present[:, 1:3] &= np.asarray(hand_source) != HAND_SOURCE_EMPTY
    joint_mask = np.zeros((frame_count, RAW_JOINT_COUNT), dtype=bool)
    margin = MAXIMUM_COORDINATE_DISTANCE_OUTSIDE_FRAME
    for part_index, component in enumerate(COMPONENTS):
        block = landmarks[:, component.value_slice].reshape(frame_count, component.landmark_count, component.values_per_landmark)
        with np.errstate(invalid="ignore"):
            inside = ((block[:, :, :2] >= -margin) & (block[:, :, :2] <= 1 + margin)).all(axis=2)
            valid = present[:, part_index][:, None] & np.isfinite(block).all(axis=2) & inside
            if component is BODY:
                valid &= block[:, :, 3] >= minimum_body_joint_visibility
        joint_mask[:, component.joint_slice] = valid
    return present, joint_mask


def infer_hand_source(landmarks: np.ndarray) -> np.ndarray:
    """Without hand_source.npy: a non-zero hand block is ASSUMED to be a Holistic detection (flagged)."""
    present = find_present_parts(np.nan_to_num(landmarks, nan=0.0))
    return np.where(present[:, 1:3], HAND_SOURCE_HOLISTIC, HAND_SOURCE_EMPTY).astype(np.uint8)


# ---- discovery -----------------------------------------------------------------------------------

def parse_identity(relative_name: str, patterns: list[str]) -> dict | None:
    for pattern in patterns:
        match = re.search(pattern, relative_name)
        if match and match.groupdict().get("signer") is not None and match.groupdict().get("sentence") is not None:
            repetition = match.groupdict().get("repetition")
            return {"signer": int(match.group("signer")), "sentence": normalise_identifier(match.group("sentence")),
                    "repetition": int(repetition) if repetition is not None else None}
    return None


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def discover_pose_clips(pose_roots: list[str | Path], dataset_name: str, extraction_label: str,
                        clip_name_pattern: str | None = None, identifier_widths: dict | None = None,
                        include_failed_clips: bool = True) -> tuple[list[PoseClipRecord], list[str]]:
    """Every pose clip under the roots, plus every problem found (unparseable names, duplicate identities, missing
    roots). Duplicates are reported, never silently resolved."""
    patterns = [clip_name_pattern] if clip_name_pattern else list(DEFAULT_IDENTITY_PATTERNS)
    records: list[PoseClipRecord] = []
    problems: list[str] = []
    for root in [Path(root) for root in pose_roots]:
        if not root.is_dir():
            problems.append(f"pose root {root} is not a folder")
            continue
        for path in sorted(root.rglob("*.npy")):
            relative = path.relative_to(root)
            if path.name == HAND_SOURCE_FILE_NAME or path.name.startswith(".") or IGNORED_FOLDER_NAMES & set(relative.parts[:-1]):
                continue
            folder_layout = path.parent.name == path.stem
            report_file = path.parent / REPORT_FILE_NAME if folder_layout else None
            report = read_json(report_file) if report_file and report_file.is_file() else None
            if report and report.get("signer_number") is not None:
                identity = {"signer": int(report["signer_number"]), "sentence": normalise_identifier(report["sentence_number"]),
                            "repetition": report.get("repetition_number")}
            else:
                identity = parse_identity(relative.with_suffix("").as_posix(), patterns)
            if identity is None:
                problems.append(f"{path}: clip identity not readable with patterns {patterns}")
                continue
            hand_source_file = path.parent / HAND_SOURCE_FILE_NAME if folder_layout else None
            report = report or {}
            records.append(PoseClipRecord(
                dataset_name=dataset_name,
                clip_id=format_clip_identifier(identity["signer"], identity["sentence"], identity["repetition"], identifier_widths),
                signer_id=identity["signer"], sentence_id=identity["sentence"], repetition_id=identity["repetition"],
                status="available", layout=LAYOUT_RAABTA_CLIP_FOLDER if report else LAYOUT_FLAT_NPY,
                extraction_label=extraction_label, landmark_path=str(path),
                hand_source_path=str(hand_source_file) if hand_source_file and hand_source_file.is_file() else None,
                report_path=str(report_file) if report else None,
                frames_per_second=report.get("frames_per_second"), frame_width_in_pixels=report.get("frame_width_in_pixels"),
                frame_height_in_pixels=report.get("frame_height_in_pixels"),
                frame_count=(report.get("quality") or {}).get("frame_count"),
                signer_failed_validation=any(part.endswith("_FAILED_VALIDATION") for part in relative.parts),
                extraction_settings_used=report.get("settings_used")))
        if include_failed_clips:
            records.extend(read_failed_clip_records(root, dataset_name, extraction_label, identifier_widths))
    return records, problems + find_duplicate_identities(records)


def read_failed_clip_records(root: Path, dataset_name: str, extraction_label: str, identifier_widths: dict | None) -> list[PoseClipRecord]:
    """Clips listed in clip_reports.jsonl with a status other than 'written' (the extraction could not write them)."""
    failed = {}
    for reports_file in sorted(root.rglob(CLIP_REPORTS_FILE_NAME)):
        for line in reports_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            report = json.loads(line)
            if report.get("status") == "written" or report.get("signer_number") is None:
                continue
            identity = (int(report["signer_number"]), normalise_identifier(report["sentence_number"]), report.get("repetition_number"))
            failed[identity] = PoseClipRecord(
                dataset_name=dataset_name, clip_id=format_clip_identifier(*identity, identifier_widths), signer_id=identity[0],
                sentence_id=identity[1], repetition_id=identity[2], status="extraction_failed", layout=None,
                extraction_label=extraction_label, landmark_path=None,
                failure_reason=str(report.get("error") or report.get("integrity_problems") or report.get("status")))
    return list(failed.values())


def find_duplicate_identities(records: list[PoseClipRecord]) -> list[str]:
    seen: dict = {}
    for record in records:
        seen.setdefault(record.identity_key, []).append(record)
    problems = []
    for key, group in seen.items():
        available = [record for record in group if record.status == "available"]
        if len(available) > 1:
            problems.append(f"duplicate clip identity {key}: {[record.landmark_path for record in available]}")
    return problems


def drop_failures_that_were_later_written(records: list[PoseClipRecord]) -> list[PoseClipRecord]:
    """A clip that failed in one run and was written in another is kept once, as available."""
    available = {record.identity_key for record in records if record.status == "available"}
    return [record for record in records if record.status == "available" or record.identity_key not in available]


# ---- reading -------------------------------------------------------------------------------------

def read_pose_clip(record: PoseClipRecord, minimum_body_joint_visibility: float = 0.5, memory_map: bool = True) -> PoseClip:
    """Read one available clip; validate its shape; zero and mask non-finite values (noted)."""
    if record.status != "available" or not record.landmark_path:
        raise PoseDataError(f"{record.clip_id}: not available ({record.failure_reason}).")
    raw = np.load(record.landmark_path, mmap_mode="r" if memory_map else None, allow_pickle=False)
    return build_pose_clip(record, raw, minimum_body_joint_visibility, record.landmark_path)


def build_pose_clip(record: PoseClipRecord, raw: np.ndarray, minimum_body_joint_visibility: float = 0.5,
                    source_name: str | None = None) -> PoseClip:
    """A PoseClip from one (T, 1662) array: validate its shape; zero and mask non-finite values (noted). The hand
    source and the report come from the record's sidecar paths when it has them; otherwise the hand source is inferred."""
    if raw.ndim != 2 or raw.shape[1] != RAW_VALUES_PER_FRAME or raw.shape[0] == 0:
        raise PoseDataError(f"{source_name or record.clip_id}: shape {raw.shape} is not (T > 0, {RAW_VALUES_PER_FRAME}); "
                            "this file is not compatible with the 1,662-value schema.")
    landmarks = np.asarray(raw, dtype=np.float32)
    notes = []
    finite = np.isfinite(landmarks)
    if not finite.all():
        notes.append(f"{int((~finite).sum())} non-finite values set to zero and masked")
        landmarks = np.where(finite, landmarks, 0.0).astype(np.float32)
    hand_source_inferred = record.hand_source_path is None
    hand_source = infer_hand_source(landmarks) if hand_source_inferred else np.load(record.hand_source_path).astype(np.uint8)
    if hand_source.shape != (landmarks.shape[0], 2):
        raise PoseDataError(f"{record.clip_id}: hand_source shape {hand_source.shape} does not match {landmarks.shape[0]} frames.")
    if hand_source_inferred:
        notes.append("hand_source inferred: non-zero hand blocks assumed to be Holistic detections")
    landmarks_for_masks = np.where(finite, raw, np.nan) if not finite.all() else landmarks
    part_mask, joint_mask = compute_observation_masks(landmarks_for_masks, hand_source, minimum_body_joint_visibility)
    report = read_json(Path(record.report_path)) if record.report_path else {}
    return PoseClip(record, landmarks, hand_source, part_mask, joint_mask, None, True, hand_source_inferred, report, notes)


def read_pose_file(path: str | Path, frames_per_second: float | None = None, frame_size: tuple[int, int] | None = None,
                   minimum_body_joint_visibility: float = 0.5, *, use_sidecars: bool = True) -> PoseClip:
    """A single pose file (inference): the raabta clip-folder sidecars are used when present."""
    path = Path(path)
    report_file = path.parent / REPORT_FILE_NAME
    report = read_json(report_file) if use_sidecars and path.parent.name == path.stem and report_file.is_file() else {}
    hand_source_file = path.parent / HAND_SOURCE_FILE_NAME
    record = PoseClipRecord(
        dataset_name="inference", clip_id=path.stem, signer_id=-1, sentence_id="unknown", repetition_id=None, status="available",
        layout=LAYOUT_RAABTA_CLIP_FOLDER if report else LAYOUT_FLAT_NPY, extraction_label="inference", landmark_path=str(path),
        hand_source_path=str(hand_source_file) if report and hand_source_file.is_file() else None,
        report_path=str(report_file) if report else None,
        frames_per_second=report.get("frames_per_second", frames_per_second),
        frame_width_in_pixels=report.get("frame_width_in_pixels", frame_size[0] if frame_size else None),
        frame_height_in_pixels=report.get("frame_height_in_pixels", frame_size[1] if frame_size else None))
    return read_pose_clip(record, minimum_body_joint_visibility, memory_map=False)


def mirror_pose_clip(clip: PoseClip, minimum_body_joint_visibility: float = 0.5) -> PoseClip:
    """The clip flipped left to right, as if filmed in a mirror (manual "mirror input" switch: a left-handed signer, or a
    front camera that gives a mirror image). In the raw 1,662-value rows: every joint takes its mirror partner's values
    (left and right hand blocks swapped, body pairs and the compact face pairs swapped, landmark_schema.mirror_raw_joint_index),
    and x becomes 1 - x for detected joints (x is a fraction of the frame width). Missing joints stay all zero. The hand
    source columns are swapped and the masks recomputed. After normalisation around the shoulder midpoint this equals
    the mirror augmentation of helm/robust-fixes (x -> -x, partners swapped)."""
    from raabta_mvs.landmark_schema import COMPONENTS, mirror_raw_joint_index
    frames = clip.landmarks.shape[0]
    joints = []
    for component in COMPONENTS:                       # storage order; per joint, padded to 4 values
        block = clip.landmarks[:, component.first_value:component.first_value + component.value_count]
        block = block.reshape(frames, component.landmark_count, component.values_per_landmark)
        joints.append(np.pad(block, ((0, 0), (0, 0), (0, 4 - component.values_per_landmark))))
    values = np.concatenate(joints, axis=1)[:, mirror_raw_joint_index()]          # (T, 543, 4)
    detected = np.any(values != 0, axis=2)
    values[..., 0] = np.where(detected, 1.0 - values[..., 0], 0.0)
    mirrored = np.empty_like(clip.landmarks)
    for component in COMPONENTS:
        block = values[:, component.first_joint:component.first_joint + component.landmark_count, :component.values_per_landmark]
        mirrored[:, component.first_value:component.first_value + component.value_count] = block.reshape(frames, -1)
    hand_source = clip.hand_source[:, [1, 0]].copy()
    part_mask, joint_mask = compute_observation_masks(mirrored, hand_source, minimum_body_joint_visibility)
    return PoseClip(clip.record, mirrored.astype(np.float32), hand_source, part_mask, joint_mask, clip.timestamps_in_seconds,
                    clip.masks_inferred, clip.hand_source_inferred, clip.report, list(clip.notes) + ["mirrored left to right (mirror input switch)"])


def pose_clip_from_array(landmarks, clip_id: str = "inference", frames_per_second: float | None = None,
                         minimum_body_joint_visibility: float = 0.5) -> PoseClip:
    """A PoseClip from landmarks held in memory (for example sent by an app): a (T, 1662) array or nested list in the
    storage order of landmark_schema (body 33 x 4, left hand 21 x 3, right hand 21 x 3, face 468 x 3), all-zero blocks
    for parts that were not detected. Read exactly like a flat .npy file (hand source inferred, no sidecars)."""
    try:
        raw = np.asarray(landmarks, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise PoseDataError(f"landmarks are not a numeric (T, {RAW_VALUES_PER_FRAME}) array: {error}") from error
    record = PoseClipRecord(dataset_name="inference", clip_id=clip_id, signer_id=-1, sentence_id="unknown", repetition_id=None,
                            status="available", layout=LAYOUT_FLAT_NPY, extraction_label="inference", landmark_path=None,
                            frames_per_second=frames_per_second)
    return build_pose_clip(record, raw, minimum_body_joint_visibility, "landmark array")
