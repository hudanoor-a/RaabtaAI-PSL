"""End-to-end inference: a complete video or a pre-extracted pose file -> glosses -> verified Urdu sentence (or rejection).

Pipeline position: scripts/run_inference.py, notebooks/inference/inference_demo.ipynb and scripts/run_demo.py.

    pose file : read (no MediaPipe) -> checkpoint preprocessing -> RaabtaMVS -> greedy glosses -> CTC sentence-bank scoring
                -> rejection decision -> Urdu text -> optional speech
    video     : the EXISTING extraction CLI (scripts/extract_poses.py extract, unchanged) runs in the pose-extraction Python
                (a separate interpreter when MediaPipe and PyTorch need different Python versions), on a temporary folder
                holding only this video; then as for a pose file. A hand-recovery calibration file from the training
                extraction should be passed so recovery matches training.
Everything the model needs (preprocessing, feature schema, normalisation statistics, vocabulary, sentence bank,
rejection defaults) comes from the checkpoint. This is complete-clip, offline inference, not streaming.
`checkpoint` may also be a model package folder or zip (model_package.py): then the package's no-match rule file is
used unless another is given, the bank matcher is off unless a templates path is given, and video extraction
sidecars are ignored (the clip is read like the flat training poses). Every result also carries "answer", the
small summary apps use (model_package.summarise_answer).
Input fixes (input_fixes.py): frame fill and shoulder leveling run on the raw clip before everything else. A package
that turns them on (handshape-v1.1) uses them by default, with its no-match rule fitted with them on; older packages
and plain checkpoints keep them off unless asked. Frame fill needs the video timing (frames_per_second or
frame_timestamps; for video input the video's own frame rate from the extraction report) and does nothing without it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from raabta_mvs.bank_matcher import HARD_REJECTION_REASONS, HandShapeTemplates, describe_clip, find_templates_next_to
from raabta_mvs.evaluation import ModelBundle, load_model_bundle, run_model_on_sequence
from raabta_mvs.input_fixes import apply_input_fixes
from raabta_mvs.pose_extraction_comparison import assign_quality_tier, measure_clip_metrics
from raabta_mvs.pose_loading import REPORT_FILE_NAME, PoseClip, PoseDataError, mirror_pose_clip, read_pose_file
from raabta_mvs.pose_preprocessing import normalise_pose_clip
from raabta_mvs.sentence_matching import SentenceBank, URDU_REJECTION_MESSAGE, match_sentence
from raabta_mvs.speech_synthesis import synthesise_urdu_speech
from raabta_mvs.temporal_resampling import SequenceLengthError, apply_sequence_length_policy, resample_to_frame_rate, trim_rest_frames

REPOSITORY_ROOT_FOLDER = Path(__file__).resolve().parents[2]


def rejected_result(reason: str, warnings: list[str] | None = None) -> dict:
    return {"status": "rejected", "predicted_glosses": [], "sentence_id": None, "urdu_text": None, "rejection_reason": reason,
            "quality_warnings": warnings or [], "user_message_urdu": URDU_REJECTION_MESSAGE, "possible_matches": []}


def apply_bank_matcher(result: dict, clip: PoseClip, templates: HandShapeTemplates, sentence_bank: SentenceBank) -> dict:
    """Replace the answer with the fused bank-plus-hand-shape choice (bank_matcher.py) and its accept rule. Only clips the
    model is unsure about (margin below the tuned limit) can change; the rest keep the model's answer and decision."""
    if result.get("best_candidate_sentence_id") is None or result.get("rejection_reason") in HARD_REJECTION_REASONS:
        return result   # hard rules always win
    block = describe_clip(templates, clip.landmarks, result["ranked_sentence_ids"], result["signals"].get("top_two_score_margin"),
                          result["status"] == "accepted")
    choice = block["choice"]
    result["bank_matcher"] = {key: block[key] for key in ("has_hand_signature", "choice", "accepted", "rejection_reason")}
    if choice["decided_by"] != "matcher":
        return result
    result["model_answer"] = {"status": result["status"], "sentence_id": result["sentence_id"], "rejection_reason": result["rejection_reason"]}
    if block["accepted"]:
        result.update(status="accepted", sentence_id=choice["sentence_id"], urdu_text=sentence_bank.urdu_by_sentence[choice["sentence_id"]],
                      rejection_reason=None, possible_matches=[], decided_by="bank_matcher")
        result.pop("user_message_urdu", None)
    else:
        result.update(status="rejected", sentence_id=None, urdu_text=None, rejection_reason=block["rejection_reason"],
                      user_message_urdu=URDU_REJECTION_MESSAGE, decided_by="bank_matcher")
    return result


def infer_pose_clip(clip: PoseClip, bundle: ModelBundle, sentence_bank: SentenceBank, rejection: dict,
                    templates: HandShapeTemplates | None = None, mirror_input: bool = False) -> dict:
    """mirror_input: flip the clip left to right first (pose_loading.mirror_pose_clip). A manual switch for a left-handed
    signer or a mirrored camera image; it is never switched on automatically."""
    started = time.perf_counter()
    if mirror_input:
        clip = mirror_pose_clip(clip, bundle.preprocessing["minimum_body_joint_visibility"])
    metrics = measure_clip_metrics(clip)
    tier = assign_quality_tier(metrics)
    preprocessing = bundle.preprocessing
    sequence = normalise_pose_clip(clip, preprocessing)
    sequence, _ = trim_rest_frames(sequence, preprocessing.get("rest_trimming") or {})
    sequence, time_base = resample_to_frame_rate(sequence, clip.record.frames_per_second, preprocessing["temporal"])
    try:
        sequence, _ = apply_sequence_length_policy(sequence, preprocessing["sequence_length"])
    except SequenceLengthError as error:
        return dict(rejected_result("unsupported_sequence_length", [str(error)]), quality_tier=tier["tier"])
    log_probabilities, output_length, model_seconds = run_model_on_sequence(bundle, sequence)
    warnings = list(sequence.notes) + [f"quality tier {tier['tier']}: {reason}" for reason in tier["reasons"]]
    matching_started = time.perf_counter()
    result = match_sentence(sentence_bank, log_probabilities, output_length, rejection, tier["tier"], warnings, sequence.normalization_reliable)
    if templates is not None and templates.settings.get("enabled"):
        result = apply_bank_matcher(result, clip, templates, sentence_bank)
    result.update(quality_tier=tier["tier"], time_base=time_base, mirror_input=bool(mirror_input),
                  timing_in_seconds={"model_seconds": round(model_seconds, 5), "sentence_matching_seconds": round(time.perf_counter() - matching_started, 5),
                                     "pose_to_result_seconds": round(time.perf_counter() - started, 5)},
                  checkpoint_identity=bundle.checkpoint_identity)
    return result


def extract_video_with_existing_pipeline(video: Path, work_folder: Path, pose_python: str, extraction_configuration: Path | None,
                                         hand_recovery_calibration_file: Path | None) -> Path:
    """Run scripts/extract_poses.py extract on a one-video dataset; return the written pose file."""
    input_folder = work_folder / "input" / "Signer1"
    input_folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(video, input_folder / f"sentence1{video.suffix.lower()}")
    command = [pose_python, str(REPOSITORY_ROOT_FOLDER / "scripts" / "extract_poses.py"), "extract", "--dataset-name", "psl",
               "--input-folder", str(work_folder / "input"), "--output-root", str(work_folder / "output"),
               "--work-folder", str(work_folder / "work"), "--worker-processes", "1"]
    if extraction_configuration:
        command += ["--config", str(extraction_configuration)]
    if hand_recovery_calibration_file:
        command += ["--calibration-file", str(hand_recovery_calibration_file)]
    completed = subprocess.run(command, capture_output=True, text=True)
    pose_files = [path for path in (work_folder / "output").rglob("01_01.npy")]
    if not pose_files:
        raise PoseDataError(f"extraction produced no pose file (exit code {completed.returncode}): {(completed.stdout + completed.stderr)[-2000:]}")
    return pose_files[0]


def resolve_bank_matcher_templates(rejection_calibration_file: str | Path | None, bank_matcher_templates: str | Path | None = "auto"):
    """The bank matcher templates to use: None (off), "auto" or a path. A rejection rule file that says
    "use_with_bank_matcher": false (the stable no-match rule files from scripts/stable_rejection.py) turns the AUTO matcher
    off, because those thresholds were chosen and tested without it. "none" or None is always off; an explicit path wins."""
    if bank_matcher_templates is None or str(bank_matcher_templates) == "none":
        return None
    if bank_matcher_templates == "auto" and rejection_calibration_file:
        values = json.loads(Path(rejection_calibration_file).read_text(encoding="utf-8"))
        if values.get("use_with_bank_matcher") is False:
            return None
    return bank_matcher_templates


def video_frame_rate(pose_file: Path) -> float | None:
    """The source video's frame rate from the extraction report next to an extracted pose file (None if unknown)."""
    report = Path(pose_file).parent / REPORT_FILE_NAME
    if Path(pose_file).parent.name != Path(pose_file).stem or not report.is_file():
        return None
    try:
        value = json.loads(report.read_text(encoding="utf-8")).get("frames_per_second")
    except (OSError, ValueError):
        return None
    return float(value) if value else None


def run_inference(checkpoint: str | Path, pose_file: str | Path | None = None, video: str | Path | None = None,
                  sentence_bank_path: str | Path | None = None, rejection_calibration_file: str | Path | None = None, device: str = "cpu",
                  generate_speech: bool = False, speech_provider: str = "none", speech_command_template: str | None = None,
                  pose_python: str | None = None, extraction_configuration: str | Path | None = None,
                  hand_recovery_calibration_file: str | Path | None = None, output_folder: str | Path | None = None,
                  *, video_as_flat_pose: bool = False, bank_matcher_templates: str | Path | None = "auto", mirror_input: bool = False,
                  frame_fill: bool | None = None, shoulder_leveling: bool | None = None, frames_per_second: float | None = None,
                  frame_timestamps=None, _bundle=None) -> dict:
    """Exactly one of pose_file / video. Returns a structured result; errors become structured rejections.
    bank_matcher_templates: "auto" uses checkpoints/bank_matcher_templates.npz next to the checkpoint when it exists (built
    and tuned on the fold's training and validation signers by fold_evaluation); a path uses that file; None turns it off.
    A stable no-match rule file ("use_with_bank_matcher": false) turns "auto" off (resolve_bank_matcher_templates).
    A model package (folder or zip) as `checkpoint` brings its own defaults (model_package.package_inference_defaults).
    mirror_input: flip the clip left to right before features are made (off by default; never automatic).
    frame_fill / shoulder_leveling: the input fixes (None = the package default; off for plain checkpoints).
    frames_per_second / frame_timestamps (seconds, one per frame): the video timing, used only by frame fill."""
    from raabta_mvs.annotation_loading import load_sentence_bank
    from raabta_mvs.model_package import is_model_package, load_model_package, package_inference_defaults, resolve_input_fixes, summarise_answer
    from raabta_mvs.sentence_matching import load_rejection_settings
    if (pose_file is None) == (video is None):
        return {"status": "error", "error": "give exactly one of --pose-file or --video"}
    model_version = load_model_package(checkpoint).manifest.get("model_version") if is_model_package(checkpoint) else None
    fixes = resolve_input_fixes(checkpoint, frame_fill, shoulder_leveling)
    checkpoint, rejection_calibration_file, bank_matcher_templates, video_as_flat_pose = package_inference_defaults(
        checkpoint, rejection_calibration_file, bank_matcher_templates, video_as_flat_pose, fixes["shoulder_leveling"])
    bundle = _bundle if _bundle is not None else load_model_bundle(checkpoint, device)
    bank_entries = load_sentence_bank(sentence_bank_path) if sentence_bank_path else bundle.sentence_bank_entries
    if not bank_entries:
        return {"status": "error", "error": "no sentence bank (the checkpoint has none; pass --sentence-bank)"}
    bank = SentenceBank(bank_entries, bundle.vocabulary)
    rejection = dict(bundle.rejection, **load_rejection_settings(rejection_calibration_file)) if rejection_calibration_file \
        else dict(bundle.rejection, thresholds_calibrated=False)
    bank_matcher_templates = resolve_bank_matcher_templates(rejection_calibration_file, bank_matcher_templates)
    templates_path = find_templates_next_to(Path(checkpoint)) if bank_matcher_templates == "auto" else bank_matcher_templates
    templates = HandShapeTemplates.load(templates_path) if templates_path else None
    timing, fix_notes = {}, []
    fix_information = {"frame_fill": fixes["frame_fill"], "frame_fill_applied": False, "shoulder_leveling": fixes["shoulder_leveling"]}
    try:
        if video is not None:
            started = time.perf_counter()
            work = Path(tempfile.mkdtemp(prefix="raabta_video_"))
            pose_file = extract_video_with_existing_pipeline(Path(video), work, pose_python or sys.executable,
                                                             Path(extraction_configuration) if extraction_configuration else None,
                                                             Path(hand_recovery_calibration_file) if hand_recovery_calibration_file else None)
            timing["extraction_seconds"] = round(time.perf_counter() - started, 3)
        clip = read_pose_file(pose_file, minimum_body_joint_visibility=bundle.preprocessing["minimum_body_joint_visibility"],
                              use_sidecars=not (video is not None and video_as_flat_pose))
        if fixes["frame_fill"] or fixes["shoulder_leveling"]:
            rate = frames_per_second or clip.record.frames_per_second or (video_frame_rate(Path(pose_file)) if video is not None else None)
            clip, fix_information, fix_notes = apply_input_fixes(
                clip, bundle.preprocessing["minimum_body_joint_visibility"], frame_fill=fixes["frame_fill"],
                shoulder_leveling=fixes["shoulder_leveling"], training_frames_per_second=fixes["training_frames_per_second"],
                frames_per_second=rate, frame_timestamps=frame_timestamps)
        result = infer_pose_clip(clip, bundle, bank, rejection, templates, mirror_input)
    except (PoseDataError, OSError, ValueError) as error:
        result = rejected_result("invalid_input", [f"{type(error).__name__}: {error}"])
    result.setdefault("timing_in_seconds", {}).update(timing)
    result["input_fixes"] = fix_information
    result["quality_warnings"] = fix_notes + list(result.get("quality_warnings") or [])
    result["input"] = {"pose_file": str(pose_file) if pose_file else None, "video": str(video) if video else None}
    if generate_speech and result["status"] == "accepted":
        folder = Path(output_folder or tempfile.mkdtemp(prefix="raabta_speech_"))
        folder.mkdir(parents=True, exist_ok=True)
        result["speech"] = synthesise_urdu_speech(result["urdu_text"], folder / "urdu_speech.mp3", speech_provider, speech_command_template)
    result["answer"] = summarise_answer(result, model_version)
    return result


def prepare_inference(checkpoint, sentence_bank_path=None, rejection_calibration_file=None, device="cpu",
                      bank_matcher_templates="auto"):
    """Reuse model weights while applying the same package and calibration rules as run_inference."""
    from raabta_mvs.model_package import package_inference_defaults, resolve_input_fixes
    fixes = resolve_input_fixes(checkpoint, None, None)
    path, *_ = package_inference_defaults(checkpoint, rejection_calibration_file, bank_matcher_templates,
                                          False, fixes["shoulder_leveling"])
    bundle = load_model_bundle(path, device)
    if not sentence_bank_path and not bundle.sentence_bank_entries:
        return None

    def predict(pose_file=None, video=None, **options):
        options.setdefault("rejection_calibration_file", rejection_calibration_file)
        options.setdefault("bank_matcher_templates", bank_matcher_templates)
        return run_inference(checkpoint, pose_file, video, sentence_bank_path, device=device, _bundle=bundle, **options)

    return predict
