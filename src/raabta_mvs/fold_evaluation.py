"""After a cross-validation fold has trained: evaluate best.pt on validation AND test the same way, and summarise.

Pipeline position: the fold notebooks (notebooks/training/train_psl_fold_*.ipynb) call `evaluate_fold` after
`run_experiment`. Both partitions go through evaluation.evaluate_partition with identical arguments (greedy and beam,
same preprocessing, same exclusion list). Rejection thresholds are calibrated on validation and applied to test;
rejection never changes WER.

Outputs (<experiment>/evaluation/): validation/ and test/ (see evaluation.py), fold_summary.json, fold_summary.csv
and plots/final_wer_by_signer.png. fold_summary.json also has a selection-bias report from the per-epoch logs:
how far the best validation epoch sits below the validation plateau, and the sealed test WER at that epoch.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path

import numpy as np

from raabta_mvs.evaluation import evaluate_partition
from raabta_mvs.metrics import compute_corpus_word_error_rate
from raabta_mvs.sentence_matching import load_rejection_settings

LOGGER = logging.getLogger("raabta_mvs")
PLATEAU_HALF_WIDTH = 10   # epochs on each side of the best epoch used as the "plateau"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def per_signer_beam(predictions: list[dict], keep=lambda row: True) -> dict:
    groups: dict = {}
    for row in predictions:
        if row.get("annotated") and keep(row):
            references, hypotheses = groups.setdefault(str(row["signer_id"]), ([], []))
            references.append(row["reference_glosses"])
            hypotheses.append(row.get("beam_glosses") or [])
    return {signer: compute_corpus_word_error_rate(*values)["word_error_rate"] for signer, values in sorted(groups.items())}


def summarise_partition(metrics: dict, folder: Path) -> dict:
    predictions = read_jsonl(folder / "predictions.jsonl")
    verified = metrics.get("verified_only") or {}
    sentence = metrics.get("sentence") or {}
    return {
        "clips": metrics["intended_clips"], "failed_inputs": metrics["failed_inputs"],
        "wer_greedy": metrics["recognition_greedy"]["word_error_rate"],
        "wer_beam": (metrics.get("recognition_beam_search") or {}).get("word_error_rate"),
        "verified_clips": verified.get("clips"),
        "verified_wer_greedy": (verified.get("recognition_greedy") or {}).get("word_error_rate"),
        "verified_wer_beam": (verified.get("recognition_beam_search") or {}).get("word_error_rate"),
        "per_signer_wer_greedy": {signer: values["word_error_rate"] for signer, values in metrics["robustness"]["signer"].items()},
        "per_signer_wer_beam": per_signer_beam(predictions),
        "per_signer_verified_wer_greedy": verified.get("per_signer_greedy"),
        "per_signer_verified_wer_beam": per_signer_beam(predictions, lambda row: not row.get("label_exclusion_reasons")) if verified else None,
        "end_to_end_sentence_accuracy": sentence.get("end_to_end_sentence_accuracy"),
        "top_3_sentence_accuracy": sentence.get("top_3_sentence_accuracy"),
        "signer_bootstrap_wer_interval": metrics.get("signer_bootstrap_wer_interval"),
    }


def describe_selection_bias(experiment_folder: Path, best_epoch: int | None) -> dict:
    """Per-epoch numbers around the chosen epoch. The sealed test log is read here, after training, for reporting only."""
    history = read_jsonl(experiment_folder / "logs" / "training_history.jsonl")
    sealed = {row["epoch"]: row for row in read_jsonl(experiment_folder / "logs" / "sealed_test_history.jsonl")}
    if not history or best_epoch is None:
        return {"available": False}
    window = [row for row in history if abs(row["epoch"] - best_epoch) <= PLATEAU_HALF_WIDTH and row.get("validation_wer") is not None]
    validation = {row["epoch"]: row["validation_wer"] for row in history if row.get("validation_wer") is not None}
    report = {"available": True, "best_epoch": best_epoch, "epochs_logged": len(history), "plateau_epochs": [window[0]["epoch"], window[-1]["epoch"]],
              "validation_wer_at_best_epoch": validation.get(best_epoch),
              "validation_wer_plateau_mean": round(float(np.mean([row["validation_wer"] for row in window])), 6),
              "validation_wer_plateau_standard_deviation": round(float(np.std([row["validation_wer"] for row in window])), 6)}
    report["validation_selection_bias"] = round(report["validation_wer_plateau_mean"] - report["validation_wer_at_best_epoch"], 6)
    if sealed:
        values = [sealed[row["epoch"]]["sealed_test_wer"] for row in window if row["epoch"] in sealed]
        best_test_epoch = min(sealed, key=lambda epoch: sealed[epoch]["sealed_test_wer"])
        report.update(sealed_test_wer_at_best_epoch=sealed.get(best_epoch, {}).get("sealed_test_wer"),
                      sealed_test_wer_plateau_mean=round(float(np.mean(values)), 6) if values else None,
                      sealed_test_wer_minimum=sealed[best_test_epoch]["sealed_test_wer"], sealed_test_best_epoch=best_test_epoch,
                      sealed_note="sealed test WER per epoch, computed by the same function as validation, never used for any choice")
        if report["sealed_test_wer_at_best_epoch"] is not None:
            report["test_minus_validation_at_best_epoch"] = round(report["sealed_test_wer_at_best_epoch"] - report["validation_wer_at_best_epoch"], 6)
    return report


def write_fold_plot(summary: dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    labels, values = [], {"all clips (greedy)": [], "verified clips (greedy)": [], "all clips (beam)": []}
    for partition in ("validation", "test"):
        part = summary[partition]
        for signer in part["per_signer_wer_greedy"]:
            labels.append(f"{partition[:4]} s{signer}")
            values["all clips (greedy)"].append(part["per_signer_wer_greedy"][signer])
            values["verified clips (greedy)"].append((part["per_signer_verified_wer_greedy"] or {}).get(signer, math.nan))
            values["all clips (beam)"].append(part["per_signer_wer_beam"].get(signer, math.nan))
    figure, axis = plt.subplots(figsize=(max(5, 1.1 * len(labels)), 3.8))
    width = 0.27
    for offset, (name, series) in enumerate(values.items()):
        axis.bar(np.arange(len(labels)) + (offset - 1) * width, [math.nan if v is None else v for v in series], width, label=name)
    axis.set_xticks(range(len(labels)), labels, rotation=30)
    axis.set_ylabel("WER")
    axis.set_title(f"fold {summary['fold_index']}: best.pt WER per held-out signer")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def evaluate_fold(experiment_folder: str | Path, manifest_path: str, split_manifest_path: str, sentence_bank_path: str | None,
                  label_exclusion_list_path: str | None, device: str = "cpu", cache_folder: str | None = None,
                  pose_path_remapping: dict | None = None, maximum_clips: int | None = None, training_summary: dict | None = None,
                  test_time_speeds: list[float] | None = None, test_time_combination: str = "average") -> dict:
    experiment_folder = Path(experiment_folder)
    best = experiment_folder / "checkpoints" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"no best.pt in {best.parent}")
    output = experiment_folder / "evaluation"
    common = dict(sentence_bank_path=sentence_bank_path, device=device, cache_folder=cache_folder, pose_path_remapping=pose_path_remapping,
                  label_exclusion_list_path=label_exclusion_list_path, maximum_clips=maximum_clips, use_beam_search=True,
                  test_time_speeds=test_time_speeds, test_time_combination=test_time_combination)
    validation = evaluate_partition(best, manifest_path, split_manifest_path, "validation", output, calibrate_rejection=True, **common)
    rejection = load_rejection_settings(output / "validation" / "rejection_calibration.json")
    test = evaluate_partition(best, manifest_path, split_manifest_path, "test", output, rejection_settings=rejection, **common)
    split = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    fold = next(f for f in split["folds"] if f["fold_index"] == validation["fold_index"])
    from raabta_mvs.checkpointing import load_checkpoint
    best_epoch = load_checkpoint(best, "cpu")["epoch"]
    summary = {"fold_index": validation["fold_index"], "split_hash": split["split_hash"], "signers": fold["signers"],
               "best_epoch": best_epoch, "training_status": (training_summary or {}).get("status"),
               "epochs_run": (training_summary or {}).get("epochs_run"), "checkpoint_identity": validation["checkpoint_identity"],
               "smoke_check_clip_limit": maximum_clips, "test_time_speeds": test_time_speeds or [1.0],
               "test_time_combination": test_time_combination,
               "validation": summarise_partition(validation, output / "validation"), "test": summarise_partition(test, output / "test"),
               "selection_bias": describe_selection_bias(experiment_folder, best_epoch),
               "note": "main numbers count every clip; verified_* drop the clips on the label exclusion list"}
    (output / "fold_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    with (output / "fold_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", "partition", "signers", "clips", "failed_inputs", "wer_greedy", "wer_beam", "verified_clips",
                         "verified_wer_greedy", "verified_wer_beam", "per_signer_wer_greedy", "per_signer_verified_wer_greedy"])
        for partition in ("validation", "test"):
            part = summary[partition]
            writer.writerow([summary["fold_index"], partition, " ".join(map(str, fold["signers"][partition])), part["clips"], part["failed_inputs"],
                             part["wer_greedy"], part["wer_beam"], part["verified_clips"], part["verified_wer_greedy"], part["verified_wer_beam"],
                             json.dumps(part["per_signer_wer_greedy"]), json.dumps(part["per_signer_verified_wer_greedy"])])
    (output / "plots").mkdir(parents=True, exist_ok=True)
    write_fold_plot(summary, output / "plots" / "final_wer_by_signer.png")
    LOGGER.info("fold %s: validation WER %s (verified %s) | test WER %s (verified %s)", summary["fold_index"], summary["validation"]["wer_greedy"],
                summary["validation"]["verified_wer_greedy"], summary["test"]["wer_greedy"], summary["test"]["verified_wer_greedy"])
    return summary
