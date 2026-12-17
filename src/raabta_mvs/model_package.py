"""Model package: one folder (or its zip) with everything inference needs, and a translator that loads it once.

Pipeline position: built by scripts/build_model_package.py from a finished run; loaded by inference.run_inference,
scripts/run_inference.py, scripts/run_demo.py and scripts/serve_api.py (backends use SignLanguageTranslator).

Package folder:
    model_package.json                 manifest: format, model name, defaults (no-match rule file, bank matcher),
                                       input notes (values per frame, frame rate), training facts, file checksums
    best.pt                            the checkpoint (weights plus every inference setting, see checkpointing.py)
    rejection_calibration_stable.json  the "no match" rule (scripts/stable_rejection.py), optional
    rejection_calibration_stable_fixes.json
                                       the "no match" rule fitted with the two input fixes on (input_fixes.py),
                                       optional; used while shoulder leveling is on
    resolved_config.yaml, normalization_statistics.json, vocabulary.json, sentence_bank.jsonl, feature_schema.json
                                       readable copies of what best.pt already holds (inference reads best.pt)
    README.md

Defaults a package sets (a caller can still override them): the package's no-match rule file, the bank matcher
OFF (the stable rule was chosen and tested without it), and extraction sidecars ignored for video input so a clip
is read like the flat training poses. A package whose manifest says so (handshape-v1.1) also turns on the two input
fixes, frame fill and shoulder leveling (input_fixes.py), and then uses the no-match rule fitted with them on. Older
packages (handshape-v1) and plain checkpoints keep the fixes off. Nothing here reads training data.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from raabta_mvs.landmark_schema import RAW_VALUES_PER_FRAME
from raabta_mvs.run_provenance import compute_file_sha256

PACKAGE_FORMAT_VERSION = "raabta_model_package_v1"
PACKAGE_MANIFEST_FILE_NAME = "model_package.json"
CHECKPOINT_FILE_NAME = "best.pt"
REJECTION_FILE_NAME = "rejection_calibration_stable.json"
REJECTION_WITH_FIXES_FILE_NAME = "rejection_calibration_stable_fixes.json"
FRAME_RATE_TOLERANCE = 0.15        # a known frame rate within 15% of the training rate is used as it is
UNPACKED_ZIP_FOLDERS: dict = {}     # (zip path, modification time, target) -> folder, so a zip is unpacked once per process


class ModelPackageError(ValueError):
    """The path is not a usable model package (missing manifest or file, or a changed checkpoint)."""


@dataclass
class ModelPackage:
    folder: Path
    manifest: dict

    @property
    def checkpoint_path(self) -> Path:
        return self.folder / self.manifest["checkpoint_file"]

    @property
    def rejection_calibration_file(self) -> Path | None:
        name = self.manifest.get("defaults", {}).get("rejection_calibration_file")
        return self.folder / name if name else None

    @property
    def input_fix_defaults(self) -> dict:
        """{"frame_fill", "shoulder_leveling"}: on only when the manifest turns them on (off for handshape-v1)."""
        defaults = self.manifest.get("defaults", {})
        return {"frame_fill": bool(defaults.get("frame_fill", False)), "shoulder_leveling": bool(defaults.get("shoulder_leveling", False))}

    def rule_file_for(self, shoulder_leveling: bool) -> Path | None:
        """The no-match rule for this setting: the one fitted with the fixes on while shoulder leveling is on (frame fill
        changes no clip without missing frames, so it does not change the cutoff), else the plain one."""
        name = self.manifest.get("defaults", {}).get("rejection_calibration_file_with_fixes")
        return self.folder / name if shoulder_leveling and name else self.rejection_calibration_file

    @property
    def bank_matcher_templates(self) -> str | None:
        """None (off) unless the manifest names a templates file inside the package."""
        name = self.manifest.get("defaults", {}).get("bank_matcher_templates_file")
        return str(self.folder / name) if name else None

    @property
    def ignore_extraction_sidecars(self) -> bool:
        return bool(self.manifest.get("defaults", {}).get("ignore_extraction_sidecars", False))

    @property
    def expected_frames_per_second(self) -> float | None:
        return self.manifest.get("input", {}).get("expected_frames_per_second")


def find_package_folder(path: str | Path) -> Path | None:
    """The folder holding model_package.json: the path itself or its only subfolder (a zip unpacked as one folder)."""
    path = Path(path)
    if not path.is_dir():
        return None
    if (path / PACKAGE_MANIFEST_FILE_NAME).is_file():
        return path
    folders = [child for child in path.iterdir() if child.is_dir()]
    if len(folders) == 1 and (folders[0] / PACKAGE_MANIFEST_FILE_NAME).is_file():
        return folders[0]
    return None


def is_model_package(path: str | Path | None) -> bool:
    if path is None:
        return False
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            return any(Path(name).name == PACKAGE_MANIFEST_FILE_NAME for name in archive.namelist())
    return find_package_folder(path) is not None


def load_model_package(path: str | Path, verify_checksums: bool = True, unpack_folder: str | Path | None = None) -> ModelPackage:
    """A package folder, or a package zip (unpacked into unpack_folder or a new temporary folder)."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        key = (str(path.resolve()), path.stat().st_mtime_ns, str(unpack_folder))
        if key not in UNPACKED_ZIP_FOLDERS or not UNPACKED_ZIP_FOLDERS[key].is_dir():
            target = Path(unpack_folder or tempfile.mkdtemp(prefix="raabta_model_package_"))
            with zipfile.ZipFile(path) as archive:
                archive.extractall(target)
            UNPACKED_ZIP_FOLDERS[key] = target
        path = UNPACKED_ZIP_FOLDERS[key]
    folder = find_package_folder(path)
    if folder is None:
        raise ModelPackageError(f"{path}: no {PACKAGE_MANIFEST_FILE_NAME} (not a model package folder or zip)")
    manifest = json.loads((folder / PACKAGE_MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
    if manifest.get("format_version") != PACKAGE_FORMAT_VERSION:
        raise ModelPackageError(f"{folder}: package format {manifest.get('format_version')!r}, expected {PACKAGE_FORMAT_VERSION}")
    for name, expected in (manifest.get("files") or {}).items():
        file = folder / name
        if not file.is_file():
            raise ModelPackageError(f"{folder}: the package file {name} is missing")
        if verify_checksums and name == manifest["checkpoint_file"] and compute_file_sha256(file) != expected:
            raise ModelPackageError(f"{file}: checksum differs from the manifest (a changed or broken download)")
    return ModelPackage(folder, manifest)


def resolve_input_fixes(checkpoint: str | Path, frame_fill: bool | None = None, shoulder_leveling: bool | None = None) -> dict:
    """{"frame_fill", "shoulder_leveling", "training_frames_per_second"}. None means the default: the package's
    (on for handshape-v1.1, off for handshape-v1), off for a plain checkpoint. True or False always wins."""
    package = load_model_package(checkpoint) if is_model_package(checkpoint) else None
    defaults = package.input_fix_defaults if package else {"frame_fill": False, "shoulder_leveling": False}
    return {"frame_fill": defaults["frame_fill"] if frame_fill is None else bool(frame_fill),
            "shoulder_leveling": defaults["shoulder_leveling"] if shoulder_leveling is None else bool(shoulder_leveling),
            "training_frames_per_second": package.expected_frames_per_second if package else None}


def package_inference_defaults(checkpoint: str | Path, rejection_calibration_file, bank_matcher_templates, video_as_flat_pose: bool,
                               shoulder_leveling: bool | None = None):
    """(checkpoint file, rejection file, bank matcher templates, video_as_flat_pose) after applying a package's defaults.
    The package's rule file is the one fitted with the input fixes when shoulder leveling is on (None: the package
    default). A plain checkpoint passes through unchanged, so older models keep their old behaviour."""
    if not is_model_package(checkpoint):
        return checkpoint, rejection_calibration_file, bank_matcher_templates, video_as_flat_pose
    package = load_model_package(checkpoint)
    if bank_matcher_templates == "auto":
        bank_matcher_templates = package.bank_matcher_templates
    leveling = package.input_fix_defaults["shoulder_leveling"] if shoulder_leveling is None else bool(shoulder_leveling)
    return (package.checkpoint_path, rejection_calibration_file or package.rule_file_for(leveling), bank_matcher_templates,
            video_as_flat_pose or package.ignore_extraction_sidecars)


# ---- the answer a backend sees -------------------------------------------------------------------------------------

def summarise_answer(result: dict, model_version: str | None = None) -> dict:
    """The small, stable answer for apps: no_match, sentence_id, urdu_text, glosses, confidence, reason, message, timing.
    confidence = exp(best sentence log-probability per output frame), between 0 and 1. It is a model score, not a
    calibrated probability; the stable no-match rule compares the same number with its cutoff."""
    per_frame = (result.get("signals") or {}).get("best_candidate_log_probability_per_output_frame")
    no_match = result.get("status") != "accepted"
    return {"status": result.get("status"), "no_match": no_match, "sentence_id": result.get("sentence_id"),
            "urdu_text": result.get("urdu_text"), "glosses": list(result.get("predicted_glosses") or []),
            "confidence": round(math.exp(per_frame), 4) if per_frame is not None and math.isfinite(per_frame) else None,
            "no_match_reason": result.get("rejection_reason") if no_match else None,
            "message_urdu": result.get("user_message_urdu") if no_match else None,
            "quality_warnings": list(result.get("quality_warnings") or []),
            "seconds": (result.get("timing_in_seconds") or {}).get("pose_to_result_seconds"),
            "mirror_input": bool(result.get("mirror_input", False)), "input_fixes": compact_input_fixes(result.get("input_fixes")),
            "model_version": model_version}


def compact_input_fixes(info: dict | None) -> dict:
    """What the app sees about the two input fixes: each switch, and whether frames were filled."""
    info = info or {}
    return {"frame_fill": bool(info.get("frame_fill", False)), "frames_filled": bool(info.get("frame_fill_applied", False)),
            "shoulder_leveling": bool(info.get("shoulder_leveling", False))}


def change_frame_rate(landmarks: np.ndarray, frames_per_second: float, target_frames_per_second: float) -> np.ndarray:
    """Nearest-frame resampling of raw (T, 1662) rows from one frame rate to another (same rule as change_speed)."""
    length = max(1, int(round(landmarks.shape[0] * target_frames_per_second / frames_per_second)))
    indices = np.clip(np.round(np.linspace(0, landmarks.shape[0] - 1, length)).astype(int), 0, landmarks.shape[0] - 1)
    return landmarks[indices]


class SignLanguageTranslator:
    """Load a model package once, then translate many clips (one sentence per clip). Thread-safe for reading only:
    use one translator per worker process.

        translator = SignLanguageTranslator("RaabtaAI-PSL-handshape-model")       # folder or .zip
        answer = translator.translate_landmarks(frames, frames_per_second=30)     # frames: (T, 1662)

    frame_fill, shoulder_leveling: the input fixes (input_fixes.py) for every call; None = the package default (on for
    handshape-v1.1, off for handshape-v1). A single call can still override them.
    """

    def __init__(self, package_path: str | Path, device: str = "cpu", threads: int | None = None,
                 frame_fill: bool | None = None, shoulder_leveling: bool | None = None):
        import torch

        from raabta_mvs.bank_matcher import HandShapeTemplates
        from raabta_mvs.evaluation import load_model_bundle
        from raabta_mvs.sentence_matching import SentenceBank, load_rejection_settings
        if threads:
            torch.set_num_threads(int(threads))
        self.package = load_model_package(package_path)
        started = time.perf_counter()
        self.bundle = load_model_bundle(self.package.checkpoint_path, device)
        self.sentence_bank = SentenceBank(self.bundle.sentence_bank_entries, self.bundle.vocabulary)
        defaults = self.package.input_fix_defaults
        self.frame_fill = defaults["frame_fill"] if frame_fill is None else bool(frame_fill)
        self.shoulder_leveling = defaults["shoulder_leveling"] if shoulder_leveling is None else bool(shoulder_leveling)
        self.rejection_by_leveling = {}
        for leveling in (False, True):
            rule_file = self.package.rule_file_for(leveling)
            self.rejection_by_leveling[leveling] = dict(self.bundle.rejection, **load_rejection_settings(rule_file)) if rule_file \
                else dict(self.bundle.rejection, thresholds_calibrated=False)
        self.rejection = self.rejection_by_leveling[self.shoulder_leveling]
        templates = self.package.bank_matcher_templates
        self.templates = HandShapeTemplates.load(templates) if templates else None
        self.model_version = self.package.manifest.get("model_version")
        self.load_seconds = round(time.perf_counter() - started, 3)

    def sentences(self) -> list[dict]:
        """The 65 sentences this model can answer: sentence_id, urdu_text, glosses."""
        return [{"sentence_id": entry["sentence_id"], "urdu_text": entry["urdu_text"], "glosses": list(entry["gloss_sequence"])}
                for entry in self.bundle.sentence_bank_entries]

    def translate_landmarks(self, landmarks, frames_per_second: float | None = None, include_details: bool = False,
                            mirror_input: bool = False, *, frame_timestamps=None, frame_fill: bool | None = None,
                            shoulder_leveling: bool | None = None) -> dict:
        """landmarks: (T, 1662) MediaPipe Holistic values per frame (see pose_loading.pose_clip_from_array for the order).
        frames_per_second / frame_timestamps (seconds, one per frame): the video timing if known. With frame fill on,
        a clip whose timing shows missing frames (a camera slower than the training rate, or dropped frames) is filled
        back to the training rate by straight-line blending; without timing, or with no missing frames, nothing
        changes. With frame fill off (or a faster camera), a known rate more than 15% from the training rate is
        resampled to it (nearest frame) and noted, as before.
        shoulder_leveling: turn each frame so the shoulder line is flat; the no-match rule fitted with it on is used.
        frame_fill / shoulder_leveling: None = the translator's setting (the package default).
        mirror_input: flip the clip left to right first (a left-handed signer, or a camera that gives a mirror image).
        Off by default and never switched on automatically."""
        from raabta_mvs.input_fixes import apply_input_fixes
        from raabta_mvs.inference import infer_pose_clip, rejected_result
        from raabta_mvs.pose_loading import PoseDataError, pose_clip_from_array
        fill = self.frame_fill if frame_fill is None else bool(frame_fill)
        leveling = self.shoulder_leveling if shoulder_leveling is None else bool(shoulder_leveling)
        fixes = {"frame_fill": fill, "frame_fill_applied": False, "frames_received": None, "frames_after_fill": None,
                 "shoulder_leveling": leveling}
        notes = []
        try:
            array = np.asarray(landmarks, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] != RAW_VALUES_PER_FRAME or array.shape[0] == 0:
                raise PoseDataError(f"landmarks have shape {array.shape}; expected (frames > 0, {RAW_VALUES_PER_FRAME})")
            fixes.update(frames_received=int(array.shape[0]), frames_after_fill=int(array.shape[0]))
            expected = self.package.expected_frames_per_second
            visibility = self.bundle.preprocessing["minimum_body_joint_visibility"]
            rate_is_off = bool(frames_per_second and expected and abs(float(frames_per_second) / expected - 1) > FRAME_RATE_TOLERANCE)
            if not (fill or leveling):      # the path of handshape-v1, unchanged
                if rate_is_off:
                    array = change_frame_rate(array, float(frames_per_second), expected)
                    notes.append(f"frame rate {frames_per_second:g} fps changed to {expected:g} fps (the training rate); this case is not tested")
                clip = pose_clip_from_array(array, minimum_body_joint_visibility=visibility)
            else:
                clip = pose_clip_from_array(array, minimum_body_joint_visibility=visibility)
                if fill:
                    clip, information, fill_notes = apply_input_fixes(clip, visibility, frame_fill=True, shoulder_leveling=False,
                                                                      training_frames_per_second=expected, frames_per_second=frames_per_second,
                                                                      frame_timestamps=frame_timestamps)
                    fixes.update(frame_fill_applied=information["frame_fill_applied"], frames_after_fill=information["frames_after_fill"])
                    notes += fill_notes
                if rate_is_off and not fixes["frame_fill_applied"] and not (fill and frame_timestamps is not None):
                    clip = pose_clip_from_array(change_frame_rate(clip.landmarks, float(frames_per_second), expected),
                                                minimum_body_joint_visibility=visibility)
                    notes.append(f"frame rate {frames_per_second:g} fps changed to {expected:g} fps (the training rate); this case is not tested")
                if leveling:
                    clip, _, _ = apply_input_fixes(clip, visibility, frame_fill=False, shoulder_leveling=True)
            result = infer_pose_clip(clip, self.bundle, self.sentence_bank, self.rejection_by_leveling[leveling], self.templates, mirror_input)
        except (PoseDataError, ValueError, TypeError) as error:
            result = rejected_result("invalid_input", [f"{type(error).__name__}: {error}"])
            result["mirror_input"] = bool(mirror_input)
        result["input_fixes"] = fixes
        result["quality_warnings"] = notes + list(result.get("quality_warnings") or [])
        answer = summarise_answer(result, self.model_version)
        if include_details:
            answer["details"] = result
        return answer

    def translate_pose_file(self, path: str | Path, frames_per_second: float | None = None, include_details: bool = False,
                            mirror_input: bool = False, **fix_options) -> dict:
        """A saved (T, 1662) .npy file."""
        try:
            landmarks = np.load(Path(path), allow_pickle=False)
        except (OSError, ValueError) as error:
            from raabta_mvs.inference import rejected_result
            answer = summarise_answer(rejected_result("invalid_input", [f"{type(error).__name__}: {error}"]), self.model_version)
            return answer
        return self.translate_landmarks(landmarks, frames_per_second, include_details, mirror_input, **fix_options)


# ---- building a package --------------------------------------------------------------------------------------------

def write_json(path: Path, values) -> None:
    path.write_text(json.dumps(values, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def build_model_package(checkpoint: str | Path, output_folder: str | Path, model_version: str, rejection_calibration_file: str | Path | None = None,
                        resolved_configuration_file: str | Path | None = None, expected_frames_per_second: float | None = None,
                        description: dict | None = None, readme_text: str | None = None,
                        rejection_calibration_file_with_fixes: str | Path | None = None, input_fixes_on: bool = False) -> Path:
    """Copy best.pt and the no-match rule into output_folder, write readable copies of the settings held in the
    checkpoint and the manifest. The checkpoint is copied byte for byte (its identity stays the same).
    input_fixes_on: frame fill and shoulder leveling on by default (input_fixes.py); then the rule fitted with them on
    (rejection_calibration_file_with_fixes) is needed and is stored next to the plain rule, which stays for callers
    that turn shoulder leveling off."""
    import yaml

    from raabta_mvs.annotation_loading import save_sentence_bank
    from raabta_mvs.checkpointing import load_checkpoint
    folder = Path(output_folder)
    if folder.exists() and any(folder.iterdir()):
        raise ModelPackageError(f"{folder} is not empty")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = load_checkpoint(Path(checkpoint), "cpu")["metadata"]
    shutil.copyfile(checkpoint, folder / CHECKPOINT_FILE_NAME)
    if resolved_configuration_file:
        shutil.copyfile(resolved_configuration_file, folder / "resolved_config.yaml")
    else:
        (folder / "resolved_config.yaml").write_text(yaml.safe_dump(metadata.get("training_configuration") or {}, sort_keys=False, allow_unicode=True),
                                                     encoding="utf-8")
    write_json(folder / "normalization_statistics.json", metadata["normalization_statistics"])
    write_json(folder / "vocabulary.json", metadata["vocabulary"])
    write_json(folder / "feature_schema.json", metadata["feature_schema"])
    save_sentence_bank(metadata.get("sentence_bank") or [], folder / "sentence_bank.jsonl")
    defaults = {"rejection_calibration_file": None, "bank_matcher_templates_file": None, "ignore_extraction_sidecars": True}
    if input_fixes_on and not (rejection_calibration_file_with_fixes and expected_frames_per_second):
        raise ModelPackageError("input fixes on need the no-match rule fitted with them on and the training frame rate")
    for key, source, name in (("rejection_calibration_file", rejection_calibration_file, REJECTION_FILE_NAME),
                              ("rejection_calibration_file_with_fixes", rejection_calibration_file_with_fixes, REJECTION_WITH_FIXES_FILE_NAME)):
        if not source:
            continue
        rule = json.loads(Path(source).read_text(encoding="utf-8"))
        if rule.get("use_with_bank_matcher", False) is not False:
            raise ModelPackageError("only a no-match rule tested without the bank matcher (use_with_bank_matcher: false) fits a package "
                                    "whose bank matcher is off")
        shutil.copyfile(source, folder / name)
        defaults[key] = name
    if input_fixes_on:
        defaults.update(frame_fill=True, shoulder_leveling=True)
    if readme_text:
        (folder / "README.md").write_text(readme_text, encoding="utf-8")
    preprocessing = metadata["preprocessing_configuration"]
    manifest = {
        "format_version": PACKAGE_FORMAT_VERSION, "model_version": model_version, "checkpoint_file": CHECKPOINT_FILE_NAME,
        "defaults": defaults,
        "input": {"values_per_frame": RAW_VALUES_PER_FRAME,
                  "order": ["body 33 x (x, y, z, visibility) = values 0-131", "left hand 21 x (x, y, z) = values 132-194",
                            "right hand 21 x (x, y, z) = values 195-257", "face 468 x (x, y, z) = values 258-1661"],
                  "missing_part": "all values of that part are 0",
                  "expected_frames_per_second": expected_frames_per_second,
                  "minimum_frames_after_trimming": preprocessing["sequence_length"]["minimum_sequence_frames"],
                  "maximum_frames_after_trimming": preprocessing["sequence_length"]["maximum_sequence_frames"]},
        "model": {"feature_schema": metadata["feature_schema"]["name"], "input_dimension": metadata["input_dimension"],
                  "glosses_including_blank": metadata["class_count_including_blank"], "sentences": len(metadata.get("sentence_bank") or []),
                  "experiment_name": metadata.get("experiment_name"), "fold_index": metadata.get("fold_index"),
                  "best_validation_wer": metadata.get("best_validation_wer"),
                  "checkpoint_identity": compute_file_sha256(folder / CHECKPOINT_FILE_NAME)[:16]},
        "description": description or {},
    }
    manifest["files"] = {path.name: compute_file_sha256(path) for path in sorted(folder.iterdir()) if path.is_file()}
    write_json(folder / PACKAGE_MANIFEST_FILE_NAME, manifest)
    return folder


def zip_model_package(folder: str | Path, zip_path: str | Path) -> Path:
    """One top-level folder inside the zip, named like the package folder."""
    folder, zip_path = Path(folder), Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, Path(folder.name) / path.relative_to(folder))
    return zip_path
