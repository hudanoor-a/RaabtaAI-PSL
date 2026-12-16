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
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from raabta_mvs.bank_matcher import HARD_REJECTION_REASONS, HandShapeTemplates, describe_clip, find_templates_next_to
from raabta_mvs.evaluation import ModelBundle, load_model_bundle, run_model_on_sequence
from raabta_mvs.pose_extraction_comparison import assign_quality_tier, measure_clip_metrics
from raabta_mvs.pose_loading import PoseClip, PoseDataError, read_pose_file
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
                    templates: HandShapeTemplates | None = None) -> dict:
    started = time.perf_counter()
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
    result.update(quality_tier=tier["tier"], time_base=time_base,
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


def prepare_inference(checkpoint: str | Path, sentence_bank_path: str | Path | None = None,
                      rejection_calibration_file: str | Path | None = None, device: str = "cpu",
                      bank_matcher_templates: str | Path | None = "auto"):
    """Load one fixed set of model files. Return a callable for repeated clips."""
    from functools import partial
    from raabta_mvs.annotation_loading import load_sentence_bank
    from raabta_mvs.sentence_matching import load_rejection_settings
    bundle = load_model_bundle(checkpoint, device)
    bank_entries = load_sentence_bank(sentence_bank_path) if sentence_bank_path else bundle.sentence_bank_entries
    if not bank_entries:
        return None
    bank = SentenceBank(bank_entries, bundle.vocabulary)
    rejection = dict(bundle.rejection, **load_rejection_settings(rejection_calibration_file)) if rejection_calibration_file \
        else dict(bundle.rejection, thresholds_calibrated=False)
    templates_path = find_templates_next_to(Path(checkpoint)) if bank_matcher_templates == "auto" else bank_matcher_templates
    templates = HandShapeTemplates.load(templates_path) if templates_path else None
    return partial(_predict, bundle, bank, rejection, templates)


def run_inference(checkpoint: str | Path, pose_file: str | Path | None = None, video: str | Path | None = None,
                  sentence_bank_path: str | Path | None = None, rejection_calibration_file: str | Path | None = None, device: str = "cpu",
                  generate_speech: bool = False, speech_provider: str = "none", speech_command_template: str | None = None,
                  pose_python: str | None = None, extraction_configuration: str | Path | None = None,
                  hand_recovery_calibration_file: str | Path | None = None, output_folder: str | Path | None = None,
                  *, video_as_flat_pose: bool = False, bank_matcher_templates: str | Path | None = "auto") -> dict:
    """Exactly one of pose_file / video. Returns a structured result; errors become structured rejections.
    bank_matcher_templates: "auto" uses checkpoints/bank_matcher_templates.npz next to the checkpoint when it exists (built
    and tuned on the fold's training and validation signers by fold_evaluation); a path uses that file; None turns it off."""
    if (pose_file is None) == (video is None):
        return {"status": "error", "error": "give exactly one of --pose-file or --video"}
    predict = prepare_inference(checkpoint, sentence_bank_path, rejection_calibration_file, device, bank_matcher_templates)
    if predict is None:
        return {"status": "error", "error": "no sentence bank (the checkpoint has none; pass --sentence-bank)"}
    return predict(pose_file, video, generate_speech, speech_provider, speech_command_template, pose_python,
                   extraction_configuration, hand_recovery_calibration_file, output_folder, video_as_flat_pose=video_as_flat_pose)


def _predict(bundle, bank, rejection, templates, pose_file=None, video=None, generate_speech=False, speech_provider="none",
             speech_command_template=None, pose_python=None, extraction_configuration=None, hand_recovery_calibration_file=None,
             output_folder=None, *, video_as_flat_pose=False):
    if (pose_file is None) == (video is None):
        return {"status": "error", "error": "give exactly one of --pose-file or --video"}
    timing = {}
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
        result = infer_pose_clip(clip, bundle, bank, rejection, templates)
    except (PoseDataError, OSError, ValueError) as error:
        result = rejected_result("invalid_input", [f"{type(error).__name__}: {error}"])
    result.setdefault("timing_in_seconds", {}).update(timing)
    result["input"] = {"pose_file": str(pose_file) if pose_file else None, "video": str(video) if video else None}
    if generate_speech and result["status"] == "accepted":
        folder = Path(output_folder or tempfile.mkdtemp(prefix="raabta_speech_"))
        folder.mkdir(parents=True, exist_ok=True)
        result["speech"] = synthesise_urdu_speech(result["urdu_text"], folder / "urdu_speech.mp3", speech_provider, speech_command_template)
    return result
