"""Model package: one folder (or its zip) with everything inference needs, and a translator that loads it once.

Pipeline position: built by scripts/build_model_package.py from a finished run; loaded by inference.run_inference,
scripts/run_inference.py, scripts/run_demo.py and scripts/serve_api.py (backends use SignLanguageTranslator).

Package folder:
    model_package.json                 manifest: format, model name, defaults (no-match rule file, bank matcher),
                                       input notes (values per frame, frame rate), training facts, file checksums
    best.pt                            the checkpoint (weights plus every inference setting, see checkpointing.py)
    rejection_calibration_stable.json  the "no match" rule (scripts/stable_rejection.py), optional
    resolved_config.yaml, normalization_statistics.json, vocabulary.json, sentence_bank.jsonl, feature_schema.json
                                       readable copies of what best.pt already holds (inference reads best.pt)
    README.md

Defaults a package sets (a caller can still override them): the package's no-match rule file, the bank matcher
OFF (the stable rule was chosen and tested without it), and extraction sidecars ignored for video input so a clip
is read like the flat training poses. Nothing here reads training data.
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


def package_inference_defaults(checkpoint: str | Path, rejection_calibration_file, bank_matcher_templates, video_as_flat_pose: bool):
    """(checkpoint file, rejection file, bank matcher templates, video_as_flat_pose) after applying a package's defaults.
    A plain checkpoint passes through unchanged, so older models keep their old behaviour."""
    if not is_model_package(checkpoint):
        return checkpoint, rejection_calibration_file, bank_matcher_templates, video_as_flat_pose
    package = load_model_package(checkpoint)
    if bank_matcher_templates == "auto":
        bank_matcher_templates = package.bank_matcher_templates
    return (package.checkpoint_path, rejection_calibration_file or package.rejection_calibration_file, bank_matcher_templates,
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
            "mirror_input": bool(result.get("mirror_input", False)), "model_version": model_version}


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
    """

    def __init__(self, package_path: str | Path, device: str = "cpu", threads: int | None = None):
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
        rule_file = self.package.rejection_calibration_file
        self.rejection = dict(self.bundle.rejection, **load_rejection_settings(rule_file)) if rule_file \
            else dict(self.bundle.rejection, thresholds_calibrated=False)
        templates = self.package.bank_matcher_templates
        self.templates = HandShapeTemplates.load(templates) if templates else None
        self.model_version = self.package.manifest.get("model_version")
        self.load_seconds = round(time.perf_counter() - started, 3)

    def sentences(self) -> list[dict]:
        """The 65 sentences this model can answer: sentence_id, urdu_text, glosses."""
        return [{"sentence_id": entry["sentence_id"], "urdu_text": entry["urdu_text"], "glosses": list(entry["gloss_sequence"])}
                for entry in self.bundle.sentence_bank_entries]

    def translate_landmarks(self, landmarks, frames_per_second: float | None = None, include_details: bool = False,
                            mirror_input: bool = False) -> dict:
        """landmarks: (T, 1662) MediaPipe Holistic values per frame (see pose_loading.pose_clip_from_array for the order).
        frames_per_second: the camera frame rate if known. The training videos ran at about the package's expected rate
        and were not resampled; a known rate more than 15% away is resampled to it (nearest frame) and noted.
        mirror_input: flip the clip left to right first (a left-handed signer, or a camera that gives a mirror image).
        Off by default and never switched on automatically."""
        from raabta_mvs.inference import infer_pose_clip, rejected_result
        from raabta_mvs.pose_loading import PoseDataError, pose_clip_from_array
        notes = []
        try:
            array = np.asarray(landmarks, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] != RAW_VALUES_PER_FRAME or array.shape[0] == 0:
                raise PoseDataError(f"landmarks have shape {array.shape}; expected (frames > 0, {RAW_VALUES_PER_FRAME})")
            expected = self.package.expected_frames_per_second
            if frames_per_second and expected and abs(float(frames_per_second) / expected - 1) > FRAME_RATE_TOLERANCE:
                array = change_frame_rate(array, float(frames_per_second), expected)
                notes.append(f"frame rate {frames_per_second:g} fps changed to {expected:g} fps (the training rate); this case is not tested")
            clip = pose_clip_from_array(array, minimum_body_joint_visibility=self.bundle.preprocessing["minimum_body_joint_visibility"])
            result = infer_pose_clip(clip, self.bundle, self.sentence_bank, self.rejection, self.templates, mirror_input)
        except (PoseDataError, ValueError, TypeError) as error:
            result = rejected_result("invalid_input", [f"{type(error).__name__}: {error}"])
            result["mirror_input"] = bool(mirror_input)
        result["quality_warnings"] = notes + list(result.get("quality_warnings") or [])
        answer = summarise_answer(result, self.model_version)
        if include_details:
            answer["details"] = result
        return answer

    def translate_pose_file(self, path: str | Path, frames_per_second: float | None = None, include_details: bool = False,
                            mirror_input: bool = False) -> dict:
        """A saved (T, 1662) .npy file."""
        try:
            landmarks = np.load(Path(path), allow_pickle=False)
        except (OSError, ValueError) as error:
            from raabta_mvs.inference import rejected_result
            answer = summarise_answer(rejected_result("invalid_input", [f"{type(error).__name__}: {error}"]), self.model_version)
            return answer
        return self.translate_landmarks(landmarks, frames_per_second, include_details, mirror_input)


# ---- building a package --------------------------------------------------------------------------------------------

def write_json(path: Path, values) -> None:
    path.write_text(json.dumps(values, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def build_model_package(checkpoint: str | Path, output_folder: str | Path, model_version: str, rejection_calibration_file: str | Path | None = None,
                        resolved_configuration_file: str | Path | None = None, expected_frames_per_second: float | None = None,
                        description: dict | None = None, readme_text: str | None = None) -> Path:
    """Copy best.pt and the no-match rule into output_folder, write readable copies of the settings held in the
    checkpoint and the manifest. The checkpoint is copied byte for byte (its identity stays the same)."""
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
    if rejection_calibration_file:
        rule = json.loads(Path(rejection_calibration_file).read_text(encoding="utf-8"))
        if rule.get("use_with_bank_matcher", False) is not False:
            raise ModelPackageError("only a no-match rule tested without the bank matcher (use_with_bank_matcher: false) fits a package "
                                    "whose bank matcher is off")
        shutil.copyfile(rejection_calibration_file, folder / REJECTION_FILE_NAME)
        defaults["rejection_calibration_file"] = REJECTION_FILE_NAME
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
