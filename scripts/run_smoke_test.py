"""SYNTHETIC end-to-end smoke test of the downstream pipeline (no real data, no MediaPipe, CPU is enough).

Writes a small synthetic pose dataset in the extraction's layout plus SYNTHETIC annotations, then runs exactly the
production code: manifest -> annotation validation + sentence bank -> signer-independent split -> preflight ->
training (a few epochs) -> resume from last.pt -> evaluation (validation with rejection calibration, then test) ->
inference on one pose file -> extraction comparison (flat "previous" vs clip-folder "improved"). It checks
implementation correctness only; it says nothing about PSL recognition quality.

Example:
  python scripts/run_smoke_test.py --output-folder /kaggle/working/smoke_test
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from script_setup import configure_logging

from raabta_mvs.annotation_loading import build_sentence_bank, load_annotations, save_sentence_bank
from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.dataset_manifest import build_manifest_entries, write_manifest
from raabta_mvs.dataset_splitting import create_split_manifest, write_split_manifest
from raabta_mvs.evaluation import evaluate_partition
from raabta_mvs.experiment_pipeline import run_experiment
from raabta_mvs.inference import run_inference
from raabta_mvs.pose_loading import discover_pose_clips
from raabta_mvs.pose_validation_runner import run_pose_validation
from raabta_mvs.synthetic_data import (build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset)
from raabta_mvs.training_preflight import run_preflight

REPOSITORY = Path(__file__).resolve().parents[1]


def run_smoke_test(folder: Path, epochs: int = 6, spatial_encoder: str = "linear_projection", pose_visuals: bool = True) -> dict:
    sentences = build_synthetic_sentences(sentence_count=6, gloss_count=8, seed=1)
    signers = list(range(1, 7))
    write_synthetic_pose_dataset(folder / "improved_poses", "psl", signers, sentences, gloss_count=8, repetitions=2, seed=2)
    write_synthetic_pose_dataset(folder / "previous_poses", "psl", signers[:2], sentences, gloss_count=8, repetitions=2, seed=3, legacy_flat=True)
    annotation_file = write_synthetic_annotations(folder / "annotations" / "psl_sentences_SYNTHETIC.csv", "psl", sentences)
    annotations = load_annotations([annotation_file], "psl")
    bank_file = folder / "annotations" / "sentence_bank_SYNTHETIC.jsonl"
    save_sentence_bank(build_sentence_bank(annotations), bank_file)
    records, problems = discover_pose_clips([folder / "improved_poses"], "psl", "improved")
    assert not problems, problems
    manifest_file = folder / "manifests" / "psl_SYNTHETIC.jsonl"
    entries = build_manifest_entries(records, annotations)
    manifest_summary = write_manifest(entries, manifest_file)
    split = create_split_manifest(entries, "psl", "signer_independent", seed=5)
    split_file = folder / "splits" / "psl_SYNTHETIC.json"
    write_split_manifest(split, split_file)
    overrides = [f"data.manifest_path={manifest_file.as_posix()}", f"data.split_manifest_path={split_file.as_posix()}",
                 f"data.sentence_bank_path={bank_file.as_posix()}", f"data.cache_folder={(folder / 'cache').as_posix()}",
                 f"experiment.output_root={(folder / 'experiments').as_posix()}", "experiment.name=SMOKE_TEST_SYNTHETIC",
                 "experiment.smoke_test=true", "data.batch_size=8", "data.validation_batch_size=8", "data.num_workers=0",
                 f"training.maximum_epochs={epochs}", "training.learning_rate=0.002", "training.device=cpu", "model.projection_dimension=64",
                 f"model.spatial_encoder={spatial_encoder}", "model.temporal_channels=64", "model.lstm_hidden_dimension=32", "checkpointing.save_every_n_epochs=2"]
    configuration = load_training_configuration(REPOSITORY / "configs" / "mvs_training.yaml", overrides)
    preflight = run_preflight(configuration, folder / "preflight", overfit_clips=6, overfit_steps=40)
    first = load_training_configuration(REPOSITORY / "configs" / "mvs_training.yaml", overrides + [f"training.maximum_epochs={epochs // 2}"])
    run_experiment(first)
    experiment = folder / "experiments" / "SMOKE_TEST_SYNTHETIC"
    resumed = run_experiment(configuration, resume_checkpoint_path=str(experiment / "checkpoints" / "last.pt"))
    best = experiment / "checkpoints" / "best.pt"
    validation = evaluate_partition(best, manifest_file, split_file, "validation", experiment / "evaluation", calibrate_rejection=True)
    from raabta_mvs.sentence_matching import load_rejection_settings
    rejection = load_rejection_settings(experiment / "evaluation" / "validation" / "rejection_calibration.json")
    test = evaluate_partition(best, manifest_file, split_file, "test", experiment / "evaluation", rejection_settings=rejection)
    test_clip = next(entry for entry in entries if entry["signer_id"] in split["folds"][0]["signers"]["test"])
    inference = run_inference(best, pose_file=test_clip["landmark_path"])
    validation_report = run_pose_validation({"output_folder": str(folder / "pose_validation"), "visual_examples_per_kind": int(pose_visuals),
                                             "datasets": {"psl": {"previous_roots": [str(folder / "previous_poses")],
                                                                  "improved_roots": [str(folder / "improved_poses")]}}})
    return {"spatial_encoder": spatial_encoder, "manifest": manifest_summary, "preflight_passed": preflight["passed"], "preflight_counts": preflight["counts"],
            "training": resumed["summary"], "trainable_parameters": resumed["trainable_parameters"],
            "validation_wer": validation["recognition_greedy"]["word_error_rate"],
            "test_wer": test["recognition_greedy"]["word_error_rate"],
            "test_sentence_accuracy": (test.get("sentence") or {}).get("end_to_end_sentence_accuracy"),
            "inference_status": inference["status"], "inference_urdu": inference.get("urdu_text"),
            "inference_reference_sentence": test_clip["sentence_id"], "inference_sentence": inference.get("sentence_id"),
            "pose_validation_paired_clips": validation_report["per_dataset"]["psl"]["pairing"]["paired_clips"],
            "note": "SYNTHETIC data: verifies the implementation only"}


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-folder", help="Default: a new temporary folder.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--spatial-encoder", choices=("linear_projection", "ctr_gcn"), default="linear_projection")
    parser.add_argument("--no-pose-visuals", action="store_true", help="Skip plots in environments without Matplotlib.")
    parsed = parser.parse_args(arguments)
    folder = Path(parsed.output_folder or tempfile.mkdtemp(prefix="raabta_smoke_"))
    result = run_smoke_test(folder, parsed.epochs, parsed.spatial_encoder, not parsed.no_pose_visuals)
    text = json.dumps(result, indent=1, ensure_ascii=False, default=str)
    (folder / "smoke_test_result.json").write_text(text, encoding="utf-8")
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    ok = result["preflight_passed"] and result["training"]["status"] == "completed" and result["inference_status"] in ("accepted", "rejected")
    print("SMOKE TEST", "PASSED" if ok else "FAILED", "->", folder)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
