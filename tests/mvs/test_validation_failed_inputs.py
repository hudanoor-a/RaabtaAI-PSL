"""The validation WER that picks best.pt must count failed inputs exactly like the final evaluation does.

evaluation.evaluate_partition counts a clip that cannot be prepared (for example longer than
maximum_sequence_frames under `above_maximum_policy: reject`) as an empty hypothesis: every reference gloss is a
deletion. The per-epoch validation inside training must do the same, or the logged validation WER is computed on an
easier subset than the test WER. All data here is SYNTHETIC (tests only).
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from raabta_mvs.annotation_loading import build_sentence_bank, load_annotations, save_sentence_bank  # noqa: E402
from raabta_mvs.configuration import load_training_configuration  # noqa: E402
from raabta_mvs.dataset_manifest import build_manifest_entries, write_manifest  # noqa: E402
from raabta_mvs.dataset_splitting import create_split_manifest, write_split_manifest  # noqa: E402
from raabta_mvs.evaluation import evaluate_partition  # noqa: E402
from raabta_mvs.experiment_pipeline import run_experiment  # noqa: E402
from raabta_mvs.pose_loading import discover_pose_clips  # noqa: E402
from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[2]


def test_training_validation_wer_counts_length_rejected_clips_like_evaluation(tmp_path):
    sentences = build_synthetic_sentences(sentence_count=4, gloss_count=6, seed=1)
    # Flat .npy files without a frame rate, like the published PSL poses: frame counts are kept as they are.
    write_synthetic_pose_dataset(tmp_path / "poses", "psl", [1, 2, 3, 4], sentences, gloss_count=6, repetitions=4, seed=2, legacy_flat=True)
    annotations = load_annotations([write_synthetic_annotations(tmp_path / "annotations.csv", "psl", sentences)], "psl")
    bank_file = tmp_path / "bank.jsonl"
    save_sentence_bank(build_sentence_bank(annotations), bank_file)
    records, problems = discover_pose_clips([tmp_path / "poses"], "psl", "previous")
    assert not problems
    entries = build_manifest_entries(records, annotations)
    split = create_split_manifest(entries, "psl", "signer_independent", seed=5)
    validation_clip = split["folds"][0]["clips"]["validation"][0]
    # One validation take holds many repetitions (like the long signer10 clips): it breaks the 600-frame cap.
    long_path = next(Path(entry["landmark_path"]) for entry in entries if entry["clip_id"] == validation_clip)
    landmarks = np.load(long_path)
    np.save(long_path, np.tile(landmarks, (601 // landmarks.shape[0] + 1, 1)))
    entries = build_manifest_entries(records, annotations)
    manifest_file, split_file = tmp_path / "manifest.jsonl", tmp_path / "split.json"
    write_manifest(entries, manifest_file)
    write_split_manifest(split, split_file)

    configuration = load_training_configuration(REPOSITORY / "configs" / "mvs_training.yaml", [
        f"data.manifest_path={manifest_file.as_posix()}", f"data.split_manifest_path={split_file.as_posix()}",
        f"data.sentence_bank_path={bank_file.as_posix()}", f"data.cache_folder={(tmp_path / 'cache').as_posix()}",
        f"experiment.output_root={(tmp_path / 'runs').as_posix()}", "experiment.name=FAILED_INPUT_CHECK", "experiment.smoke_test=true",
        "data.batch_size=4", "data.validation_batch_size=4", "data.num_workers=0", "training.maximum_epochs=25", "training.learning_rate=0.004", "training.device=cpu",
        "model.spatial_encoder=linear_projection", "model.projection_dimension=32", "model.temporal_channels=32",
        "model.lstm_hidden_dimension=16", "data.training_wer_subset_size=0"])
    run_experiment(configuration)
    experiment = tmp_path / "runs" / "FAILED_INPUT_CHECK"
    history = [json.loads(line) for line in (experiment / "logs" / "training_history.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = evaluate_partition(experiment / "checkpoints" / "best.pt", manifest_file, split_file, "validation", tmp_path / "evaluation")

    assert metrics["failed_inputs"] == 1
    assert metrics["recognition_greedy"]["word_error_rate"] < 1.0   # the model learned something, so dropping a clip matters
    assert history[-1]["validation_failed_inputs"] == 1
    assert history[-1]["validation_wer"] == pytest.approx(metrics["recognition_greedy"]["word_error_rate"], abs=1e-6)
