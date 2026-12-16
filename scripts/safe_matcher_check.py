"""Safer bank matcher: tune its two safety switches on VALIDATION signers only, then report old vs new settings.

Switches (bank_matcher.py): `minimum_model_margin` (the matcher may change the answer only when the model's top-two
margin is at least this floor) and `minimum_right_hand_coverage` (it does not act when the right hand is detected in
less than this share of the clip's frames).

Inputs: clean records of every validation clip and every test clip of the three v2 folds
(scripts/stress_test_checkpoints.py run --conditions clean --all-test-clips [--partition validation]); they hold the
model's score of all 65 bank sentences, so the app's answer can be rebuilt with any bank and any matcher setting
(open_set_check.decide). Each fold keeps its validation-tuned model rule (test metrics.json rejection_settings) and its
saved fusion (maximum_model_margin, candidates). For each grid point the matcher's own accept rule is re-calibrated on
that fold's validation clips (calibrate_matcher_rejection), as the fold evaluation does.

Measures (per role: validation signers, test signers):
  WER                bank + matcher sentence, mean over signers (failed inputs count as empty answers)
  open-set wrong     leave-one-sentence-out: a clip's own sentence is taken out of the bank; % of those clips that
                     still get a (necessarily wrong) sentence shown (helm/robustness Check 2)
  in-list            full bank: % of clips shown the correct sentence, a wrong one, or "no match" (in-list rejection)

Selection rule (fixed before looking at test): among grid points whose VALIDATION WER is at most the old setting's
validation WER + --wer-tolerance points, the lowest validation open-set wrong rate; ties: lower validation WER, then
fewer validation "no match" answers. Test signers are scored only for the old and the chosen setting.

Optional: --stress-records (the stress test's 780-clip records) re-scores conditions such as drop_right_0.5 with both
settings; the right-hand coverage of each perturbed clip is rebuilt from its raw pose file and the same seed.

  python scripts/safe_matcher_check.py --validation-records clean_validation --test-records clean_all \\
      --runs-root /home/ubuntu/data/raabta-v2 --templates-root bank_matcher_templates --pose-root /home/ubuntu/data/raabta-psl \\
      --manifest psl_previous.jsonl --sentence-bank psl_sentence_bank.jsonl --output safe_matcher.json \\
      --templates-output bank_matcher_templates_safe --stress-records stress
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
sys.path.insert(0, str(REPOSITORY / "scripts"))

from raabta_mvs import bank_matcher as matcher  # noqa: E402
from raabta_mvs import pose_perturbations as perturb  # noqa: E402
from open_set_check import candidate_order, decide  # noqa: E402
from stress_test_checkpoints import FOLD_FOLDERS, load_bank, relative_pose_path  # noqa: E402

MARGIN_FLOORS = (None, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
COVERAGE_LIMITS = (None, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
SETTING_KEYS = ("maximum_model_margin", "candidates", "minimum_model_margin", "minimum_right_hand_coverage",
                "minimum_relative_distance_gap", "maximum_hand_distance", "rejection_calibrated")


def read_records(folder: Path) -> dict:
    records = {}
    for fold in FOLD_FOLDERS:
        path = folder / f"records_fold{fold}.jsonl"
        if path.is_file():
            records[fold] = [json.loads(line) for line in path.open(encoding="utf-8")]
    return records


def fill_coverage(records: list[dict], manifest: dict, pose_root: Path) -> int:
    """Right-hand coverage from the raw pose file for records made before the stress script saved it."""
    filled = 0
    for record in records:
        if record.get("failed") or record.get("right_hand_coverage") is not None:
            continue
        raw = np.load(pose_root / relative_pose_path(manifest[record["clip_id"]]["landmark_path"]), mmap_mode="r")
        record["right_hand_coverage"] = matcher.compute_right_hand_coverage(raw)
        filled += 1
    return filled


def tuning_records(records: list[dict]) -> list[dict]:
    """bank_matcher tuning records (calibrate_matcher_rejection) from clean records; failed inputs have none."""
    out = []
    for record in records:
        if record.get("failed"):
            continue
        margin = record.get("model_margin")
        out.append({"signer_id": record["signer_id"], "reference_sentence_id": str(record["reference_sentence_id"]),
                    "reference_glosses": record["reference_glosses"], "ranked_sentence_ids": record["ranked_sentence_ids"],
                    "model_margin": math.inf if margin is None else margin, "distances": record["distances"],
                    "model_accepted": record["status"] == "accepted", "hard_rejected": bool(record.get("hard_rejected")),
                    "is_known_sentence": True, "right_hand_coverage": record.get("right_hand_coverage")})
    return out


def percent(count: int, total: int) -> float | None:
    return round(100 * count / total, 2) if total else None


def score(records_by_fold: dict, settings_by_fold: dict, rejection_by_fold: dict, order: list[str], glosses: dict, bank: dict) -> dict:
    """WER (bank + matcher and bank alone, mean over signers), open-set wrong rate and in-list outcomes."""
    fused, model, references = [], [], []
    in_list = {"correct": 0, "wrong": 0, "no_match": 0}
    unknown = {"wrong": 0, "no_match": 0}
    decided_by_matcher = changed = 0
    for fold, records in records_by_fold.items():
        settings, rejection = settings_by_fold[fold], rejection_by_fold[fold]
        for record in records:
            references.append(record)
            outcome = decide(record, order, glosses, rejection, settings)
            fused.append(outcome["fused_sentence"])
            model.append(outcome["model_sentence"])
            reference = str(record["reference_sentence_id"])
            if outcome["fused_accepted"]:
                in_list["correct" if outcome["fused_sentence"] == reference else "wrong"] += 1
            else:
                in_list["no_match"] += 1
            decided_by_matcher += outcome.get("decided_by") == "matcher"
            changed += outcome.get("decided_by") == "matcher" and outcome["fused_sentence"] != outcome["model_sentence"]
            removed = decide(record, [sentence for sentence in order if sentence != reference], glosses, rejection, settings)
            unknown["wrong" if removed["fused_accepted"] else "no_match"] += 1
    total = len(references)
    return {"clips": total, "signers": len({record["signer_id"] for record in references}),
            "wer_bank_plus_matcher": round(100 * matcher.mean_signer_word_error_rate(references, fused, bank), 3),
            "wer_bank_alone": round(100 * matcher.mean_signer_word_error_rate(references, model, bank), 3),
            "open_set_wrong_percent": percent(unknown["wrong"], total),
            "in_list_correct_percent": percent(in_list["correct"], total), "in_list_wrong_percent": percent(in_list["wrong"], total),
            "in_list_no_match_percent": percent(in_list["no_match"], total),
            "matcher_decided_percent": percent(decided_by_matcher, total), "answers_changed_by_matcher_percent": percent(changed, total)}


def rebuild_mismatches(records_by_fold: dict, settings_by_fold: dict, rejection_by_fold: dict, order: list[str], glosses: dict) -> int:
    """With the full bank and the saved settings, the rebuilt answers must equal the ones saved in the records."""
    mismatches = 0
    for fold, records in records_by_fold.items():
        for record in records:
            if record.get("failed"):
                continue
            got = decide(record, order, glosses, rejection_by_fold[fold], settings_by_fold[fold])
            expected = (record["ranked_sentence_ids"], record["status"] == "accepted", record["fused_sentence_id"], record["fused_accepted"])
            mismatches += (got["top5"], got["model_accepted"], got["fused_sentence"], got["fused_accepted"]) != expected
    return mismatches


def calibrated_settings(old_by_fold: dict, validation_tuning: dict, floor, coverage) -> dict:
    """Per fold: the saved fusion plus the two switches, with the matcher accept rule re-calibrated on that fold's
    validation clips."""
    return {fold: matcher.calibrate_matcher_rejection(validation_tuning[fold], dict(old, minimum_model_margin=floor,
                                                                                    minimum_right_hand_coverage=coverage))
            for fold, old in old_by_fold.items()}


def stress_rescore(folder: Path, conditions: list[str], manifest: dict, pose_root: Path, settings: dict, rejection_by_fold: dict,
                   order: list[str], glosses: dict, bank: dict, seed: int) -> dict:
    """Bank + matcher WER and app outcomes on stress conditions for each named setting (coverage of the perturbed clip)."""
    functions = perturb.build_conditions()
    records = [json.loads(line) for path in sorted(folder.glob("records_fold*.jsonl")) for line in path.open(encoding="utf-8")]
    out = {}
    for condition in conditions:
        chosen = [record for record in records if record["condition"] == condition]
        for record in chosen:
            if record.get("failed") or record.get("right_hand_coverage") is not None:
                continue
            raw = np.load(pose_root / relative_pose_path(manifest[record["clip_id"]]["landmark_path"])).astype(np.float32)
            changed = functions[condition][2](raw, perturb.condition_generator(record["clip_id"], condition, seed))
            record["right_hand_coverage"] = matcher.compute_right_hand_coverage(changed)
        by_fold = {}
        for record in chosen:
            by_fold.setdefault(record["fold"], []).append(record)
        row = {"clips": len(chosen)}
        for name, settings_by_fold in settings.items():
            if name == "old":
                row["rebuild_mismatches_old"] = rebuild_mismatches(by_fold, settings_by_fold, rejection_by_fold, order, glosses)
            result = score(by_fold, settings_by_fold, rejection_by_fold, order, glosses, bank)
            row[name] = {key: result[key] for key in ("wer_bank_plus_matcher", "wer_bank_alone", "in_list_correct_percent",
                                                      "in_list_wrong_percent", "in_list_no_match_percent", "matcher_decided_percent")}
        out[condition] = row
    return out


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-records", required=True)
    parser.add_argument("--test-records", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--templates-root", required=True)
    parser.add_argument("--pose-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sentence-bank", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--templates-output", help="save each fold's templates with the chosen settings here (fold<k>/...)")
    parser.add_argument("--wer-tolerance", type=float, default=1.0, help="validation WER points the new setting may lose")
    parser.add_argument("--stress-records", help="stress-test records folder (optional)")
    parser.add_argument("--stress-conditions", default="clean,drop_right_0.25,drop_right_0.5,drop_left_0.5,mirror,jitter_0.03")
    parser.add_argument("--stress-seed", type=int, default=0)
    parsed = parser.parse_args(arguments)
    bank_entries = load_bank(parsed.sentence_bank)
    order, glosses = candidate_order(bank_entries)
    bank = {sentence: list(sequence) for sentence, sequence in glosses.items()}
    manifest = {row["clip_id"]: row for row in map(json.loads, Path(parsed.manifest).read_text(encoding="utf-8").splitlines())
                if row.get("dataset_name") == "psl"}
    pose_root = Path(parsed.pose_root)
    records = {"validation": read_records(Path(parsed.validation_records)), "test": read_records(Path(parsed.test_records))}
    folds = sorted(set(records["validation"]) & set(records["test"]))
    if folds != sorted(FOLD_FOLDERS):
        raise SystemExit(f"need validation and test records of folds {sorted(FOLD_FOLDERS)}; found {folds}")
    for role in records:
        filled = sum(fill_coverage(records[role][fold], manifest, pose_root) for fold in folds)
        print(f"{role}: {sum(len(v) for v in records[role].values())} clips, right-hand coverage rebuilt for {filled}", flush=True)
    rejection = {fold: json.loads((Path(parsed.runs_root) / FOLD_FOLDERS[fold] / "evaluation" / "test" / "metrics.json").read_text())
                 ["rejection_settings"] for fold in folds}
    template_paths = {fold: Path(parsed.templates_root) / f"fold{fold}" / matcher.TEMPLATE_FILE_NAME for fold in folds}
    old = {fold: matcher.HandShapeTemplates.load(path).settings for fold, path in template_paths.items()}
    mismatches = {role: rebuild_mismatches(records[role], old, rejection, order, glosses) for role in records}
    print(f"rebuild check with the saved settings: {mismatches}", flush=True)
    validation_tuning = {fold: tuning_records(records["validation"][fold]) for fold in folds}

    # validation grid (test is not touched here)
    grid = []
    for floor in MARGIN_FLOORS:
        for coverage in COVERAGE_LIMITS:
            settings = calibrated_settings(old, validation_tuning, floor, coverage)
            grid.append({"minimum_model_margin": floor, "minimum_right_hand_coverage": coverage,
                         "validation": score(records["validation"], settings, rejection, order, glosses, bank)})
    old_validation = score(records["validation"], old, rejection, order, glosses, bank)
    limit = old_validation["wer_bank_plus_matcher"] + parsed.wer_tolerance
    eligible = [row for row in grid if row["validation"]["wer_bank_plus_matcher"] <= limit + 1e-9]
    best = min(eligible, key=lambda row: (row["validation"]["open_set_wrong_percent"], row["validation"]["wer_bank_plus_matcher"],
                                          row["validation"]["in_list_no_match_percent"]))
    new = calibrated_settings(old, validation_tuning, best["minimum_model_margin"], best["minimum_right_hand_coverage"])
    print(f"chosen on validation: floor {best['minimum_model_margin']}, right-hand coverage {best['minimum_right_hand_coverage']}", flush=True)

    # old vs new on both roles; "all" = mean over the 12 signers (6 validation + 6 test), as reproduce_bank_matcher.py
    report = {}
    for name, settings in (("old", old), ("new", new)):
        report[name] = {role: score(records[role], settings, rejection, order, glosses, bank) for role in ("validation", "test")}
        everything = {fold: records["validation"][fold] + records["test"][fold] for fold in folds}
        report[name]["all"] = {key: value for key, value in score(everything, settings, rejection, order, glosses, bank).items()
                               if key in ("clips", "signers", "wer_bank_plus_matcher", "wer_bank_alone")}
        report[name]["settings_by_fold"] = {fold: {key: settings[fold].get(key) for key in SETTING_KEYS} for fold in folds}
    result = {"rule": f"validation WER <= old + {parsed.wer_tolerance} points, then lowest validation open-set wrong rate",
              "rebuild_mismatches_with_saved_settings": mismatches, "chosen": {key: best[key] for key in ("minimum_model_margin",
                                                                                                          "minimum_right_hand_coverage")},
              "old_vs_new": report, "validation_grid": grid}
    if parsed.stress_records:
        result["stress"] = stress_rescore(Path(parsed.stress_records), parsed.stress_conditions.split(","), manifest, pose_root,
                                          {"old": old, "new": new}, rejection, order, glosses, bank, parsed.stress_seed)
    if parsed.templates_output:
        for fold, path in template_paths.items():
            templates = matcher.HandShapeTemplates.load(path)
            templates.settings = dict(new[fold], enabled=True)
            templates.provenance = dict(templates.provenance, safety_switches=result["rule"])
            templates.save(Path(parsed.templates_output) / f"fold{fold}" / matcher.TEMPLATE_FILE_NAME)
    Path(parsed.output).write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "validation_grid"}, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
