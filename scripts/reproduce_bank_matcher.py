"""Reproduce the Stage 0 bank matcher on saved fold outputs (numpy only; runs where the raw poses are, e.g. the VM).

Inputs: the saved evaluation predictions of each fold (evaluation/{validation,test}/predictions.jsonl and metrics.json),
the raw pose files, the dataset manifest, the verified sentence bank, the fold design and the label exclusion list.
Nothing is trained and no network runs: the model's bank ranking and score margin come from the saved predictions.

Per fold: templates from the fold's TRAINING signers only (label exclusion list applied); validation-only tuning of the
fusion (shared over all folds' validation signers, and per fold) and of the matcher rejection rule; test scored once.

  python scripts/reproduce_bank_matcher.py --runs-root /home/ubuntu/data/raabta-v2 --pose-root /home/ubuntu/data/raabta-psl \\
      --manifest psl_previous.jsonl --sentence-bank psl_sentence_bank.jsonl --output bank_matcher_stage0.json \\
      --templates-folder bank_matcher_templates
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from raabta_mvs import bank_matcher as matcher  # noqa: E402
from raabta_mvs.label_exclusions import load_label_exclusions  # noqa: E402

FOLD_FOLDERS = {0: "raabta-psl-stja-v2-folds-0-1/raabta_mvs/PSL_STJA_FOLD0", 1: "raabta-psl-stja-v2-folds-0-1/raabta_mvs/PSL_STJA_FOLD1",
                2: "raabta-psl-stja-v2-fold-2/raabta_mvs/PSL_STJA_FOLD2"}


def relative_pose_path(landmark_path: str) -> Path:
    parts = Path(landmark_path).parts
    return Path(*parts[max(index for index, part in enumerate(parts) if part == "psl"):])


def signature_of(path: str):
    try:
        raw = np.load(path, mmap_mode="r")
    except (OSError, ValueError):
        return None
    return matcher.compute_hand_signature(np.asarray(raw, dtype=np.float32))


def model_accepts(row: dict, rejection: dict) -> bool:
    """The saved model rule: hard rules from the saved status, calibrated limits re-applied to the saved signals
    (validation answers were saved before calibration)."""
    if row["status"] != "accepted" and row.get("rejection_reason") not in ("insufficient_confidence", "insufficient_margin"):
        return False
    signals = row.get("signals") or {}
    per_frame, margin = signals.get("best_candidate_log_probability_per_output_frame"), signals.get("top_two_score_margin")
    if per_frame is None:
        return False
    if rejection.get("minimum_best_log_probability_per_output_frame") is not None and per_frame < rejection["minimum_best_log_probability_per_output_frame"]:
        return False
    if rejection.get("minimum_top_two_score_margin") is not None and (margin if margin is not None else np.inf) < rejection["minimum_top_two_score_margin"]:
        return False
    return True


def free_word_error_rate(records: list[dict]) -> float:
    errors, words = {}, {}
    for record in records:
        signer = record["signer_id"]
        errors[signer] = errors.get(signer, 0) + matcher.edit_distance(record["reference_glosses"], record["predicted_glosses"])
        words[signer] = words.get(signer, 0) + len(record["reference_glosses"])
    return float(np.mean([errors[signer] / words[signer] for signer in errors]))


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--pose-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sentence-bank", required=True)
    parser.add_argument("--fold-file", default=str(REPOSITORY / "configs" / "psl_three_fold_signers.json"))
    parser.add_argument("--exclusions", default=str(REPOSITORY / "configs" / "psl_label_exclusions.csv"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--templates-folder")
    parser.add_argument("--workers", type=int, default=2)
    parsed = parser.parse_args(arguments)
    started = time.time()
    manifest = [json.loads(line) for line in Path(parsed.manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = [row for row in manifest if row.get("dataset_name") == "psl"]
    bank = {}
    for line in Path(parsed.sentence_bank).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            bank.setdefault(str(entry["sentence_id"]), entry["gloss_sequence"])
    design = json.loads(Path(parsed.fold_file).read_text(encoding="utf-8"))
    exclusions = load_label_exclusions(parsed.exclusions)
    paths = [str(Path(parsed.pose_root) / relative_pose_path(row["landmark_path"])) for row in manifest]
    with ProcessPoolExecutor(parsed.workers) as pool:
        signatures = dict(zip((row["clip_id"] for row in manifest), pool.map(signature_of, paths, chunksize=64)))
    print(f"signatures: {sum(value is not None for value in signatures.values())} of {len(signatures)} clips "
          f"({time.time() - started:.0f} s)", flush=True)

    records = {0: {}, 1: {}, 2: {}}
    templates_by_fold = {}
    for fold, folder in FOLD_FOLDERS.items():
        signers = design["folds"][fold]
        training = [row for row in manifest if row["signer_id"] in signers["train"] and row.get("status") == "available"
                    and not exclusions.is_excluded(row, training=True)]
        templates = matcher.HandShapeTemplates.build(((row["signer_id"], row["sentence_id"], signatures[row["clip_id"]]) for row in training),
                                                     provenance={"fold": fold, "training_clips": len(training), "source": folder})
        templates_by_fold[fold] = templates
        calibration = json.loads((Path(parsed.runs_root) / folder / "evaluation" / "validation" / "metrics.json").read_text())["rejection_calibration"]
        for role in ("validation", "test"):
            rows = [json.loads(line) for line in (Path(parsed.runs_root) / folder / "evaluation" / role / "predictions.jsonl").read_text().splitlines()]
            out = records[fold].setdefault(role, [])
            for row in rows:
                signature = signatures.get(row["clip_id"])
                if row["signer_id"] in signers["train"]:
                    raise RuntimeError(f"fold {fold}: training signer {row['signer_id']} in {role}")
                out.append({"clip_id": row["clip_id"], "signer_id": row["signer_id"], "reference_sentence_id": str(row["reference_sentence_id"]),
                            "reference_glosses": row["reference_glosses"], "predicted_glosses": row.get("predicted_glosses") or [],
                            "ranked_sentence_ids": [str(s) for s in row.get("ranked_sentence_ids") or []],
                            "model_margin": (row.get("signals") or {}).get("top_two_score_margin"),
                            "distances": None if signature is None else templates.distances(signature),
                            "model_accepted": model_accepts(row, calibration), "saved_status": row["status"],
                            "hard_rejected": row.get("rejection_reason") in matcher.HARD_REJECTION_REASONS,
                            "is_known_sentence": bool(row.get("is_known_sentence", True))})
        print(f"fold {fold}: {templates.provenance['template_count']} templates from {len(training)} training clips; "
              f"validation {len(records[fold]['validation'])}, test {len(records[fold]['test'])} clips", flush=True)

    validation = [record for fold in records for record in records[fold]["validation"]]
    shared = matcher.tune_fusion(validation, bank)
    per_fold = {fold: matcher.tune_fusion(records[fold]["validation"], bank) for fold in records}

    def choices(recs, settings):
        return [choice["sentence_id"] for choice in matcher.choose(recs, settings)]

    signers_table = {}
    for fold in records:
        for role in ("validation", "test"):
            for signer in sorted({r["signer_id"] for r in records[fold][role]}):
                recs = [r for r in records[fold][role] if r["signer_id"] == signer]
                alone = [min(r["distances"], key=r["distances"].get) if r["distances"] else (r["ranked_sentence_ids"] or [None])[0] for r in recs]
                signers_table[signer] = {"fold": fold, "role": role, "clips": len(recs), "model_words": free_word_error_rate(recs),
                                         "bank": matcher.mean_signer_word_error_rate(recs, [(r["ranked_sentence_ids"] or [None])[0] for r in recs], bank),
                                         "matcher_alone": matcher.mean_signer_word_error_rate(recs, alone, bank),
                                         "bank_plus_matcher_shared": matcher.mean_signer_word_error_rate(recs, choices(recs, shared), bank),
                                         "bank_plus_matcher_per_fold": matcher.mean_signer_word_error_rate(recs, choices(recs, per_fold[fold]), bank)}
    columns = ("model_words", "bank", "matcher_alone", "bank_plus_matcher_shared", "bank_plus_matcher_per_fold")
    groups = {"validation": [s for s, v in signers_table.items() if v["role"] == "validation"],
              "test": [s for s, v in signers_table.items() if v["role"] == "test"], "all": list(signers_table)}
    means = {name: {column: round(100 * float(np.mean([signers_table[s][column] for s in members])), 3) for column in columns}
             for name, members in groups.items()}

    # rejection: calibrated on each fold's validation signers with that fold's settings, applied once to its test signers
    answers = {}
    for name, settings_of in (("shared_fusion", lambda fold: shared), ("per_fold_fusion", lambda fold: per_fold[fold])):
        totals = {}
        for fold in records:
            settings = matcher.calibrate_matcher_rejection(records[fold]["validation"], settings_of(fold))
            if name == "per_fold_fusion" and parsed.templates_folder:
                templates_by_fold[fold].settings = dict(settings, enabled=True)
                templates_by_fold[fold].save(Path(parsed.templates_folder) / f"fold{fold}" / matcher.TEMPLATE_FILE_NAME)
            for role in ("validation", "test"):
                recs = records[fold][role]
                for label, summary in (("model_only", matcher.summarise_answers(recs, settings, use_matcher=False)),
                                       ("fused_without_matcher_rejection", matcher.summarise_answers(recs, dict(settings, rejection_calibrated=False))),
                                       ("fused_with_matcher_rejection", matcher.summarise_answers(recs, settings))):
                    bucket = totals.setdefault(role, {}).setdefault(label, {})
                    for key in ("clips", "accepted", "accepted_correct", "accepted_wrong", "rejected", "answers_changed_by_matcher"):
                        bucket[key] = bucket.get(key, 0) + summary[key]
            totals.setdefault("thresholds", {})[fold] = {key: settings.get(key) for key in (
                "maximum_model_margin", "candidates", "minimum_relative_distance_gap", "maximum_hand_distance", "rejection_calibrated")}
        for role in ("validation", "test"):
            for bucket in totals[role].values():
                bucket["rejection_rate"] = round(bucket["rejected"] / bucket["clips"], 4)
                bucket["accepted_answer_accuracy"] = round(bucket["accepted_correct"] / bucket["accepted"], 4) if bucket["accepted"] else None
                bucket["correct_answers_shown_rate"] = round(bucket["accepted_correct"] / bucket["clips"], 4)
        answers[name] = totals

    result = {"word_error_rate_percent_mean_over_signers": means, "per_signer_percent": {
                  str(s): {k: (round(100 * v, 2) if k in columns else v) for k, v in row.items()} for s, row in sorted(signers_table.items())},
              "fusion_shared": {k: shared[k] for k in ("maximum_model_margin", "candidates")},
              "fusion_per_fold": {fold: {k: v[k] for k in ("maximum_model_margin", "candidates")} for fold, v in per_fold.items()},
              "fusion_validation_grid_shared": shared["fusion_validation_wer"], "answers_shown_to_the_user": answers,
              "templates": {fold: t.provenance for fold, t in templates_by_fold.items()}, "seconds": round(time.time() - started, 1)}
    Path(parsed.output).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"means": means, "fusion_shared": result["fusion_shared"], "fusion_per_fold": result["fusion_per_fold"]}, default=str))
    print(json.dumps(answers, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
