"""Open-set proxy: take one sentence out of the bank at a time and see what the app does with clips of that sentence.

Input: clean records of every TEST clip (scripts/stress_test_checkpoints.py run --conditions clean --all-test-clips),
which hold the model's CTC log-likelihood of all 65 bank sentences, the output length, the quality tier, the
normalisation flag and the hand distances. For each removed sentence the app's decision is rebuilt exactly as
sentence_matching.match_sentence and bank_matcher do it, on the smaller bank, with each fold's validation-tuned
thresholds unchanged (test metrics.json rejection_settings and the saved bank matcher settings).

Outcomes for clips of the removed sentence: "no match" (good) or a wrong sentence shown. Outcomes for all other clips
(in-list): correct, wrong or "no match" (the cost). With the full bank the rebuild must equal the saved records.

Optimistic proxy: the model was TRAINED on the removed sentences, so its signs are familiar; a truly new sentence
would look less like any bank sentence only if the model has not learned its glosses.

  python scripts/open_set_check.py --records CLEAN_ALL --runs-root RUNS --templates-root TEMPLATES \\
      --sentence-bank psl_sentence_bank.jsonl --output open_set.json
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
from stress_test_checkpoints import FOLD_FOLDERS, load_bank  # noqa: E402


def candidate_order(bank_entries: list[dict]) -> tuple[list[str], dict]:
    """Sentence ids in SentenceBank candidate order (first variant per sentence) and their gloss sequences."""
    order, glosses = [], {}
    for entry in bank_entries:
        sentence = str(entry["sentence_id"])
        if sentence not in glosses:
            order.append(sentence)
            glosses[sentence] = tuple(entry["gloss_sequence"])
    return order, glosses


def decide(record: dict, keep: list[str], glosses: dict, rejection: dict, settings: dict, margin_bonus: float = 0.0) -> dict:
    """The app's answer for one clip with the bank reduced to `keep` (sentence_matching.match_sentence + bank_matcher)."""
    if record.get("failed"):
        return {"model_sentence": None, "model_accepted": False, "fused_sentence": None, "fused_accepted": False}
    scores = record["scores"]
    items = [(sentence, scores.get(sentence)) for sentence in keep]
    items = [(sentence, -math.inf if value is None else value) for sentence, value in items]
    ranked = sorted(items, key=lambda item: item[1], reverse=True)       # stable: ties keep bank order, as in SentenceBank.rank
    best_id, best = ranked[0]
    finite_best = math.isfinite(best)
    second = next((value for sentence, value in ranked[1:] if glosses[sentence] != glosses[best_id]), None)
    margin = (best - second if finite_best and second is not None and math.isfinite(second) else (math.inf if finite_best else None))
    per_frame = best / max(int(record["output_length"]), 1) if finite_best else None
    groups = {}
    for sentence in keep:
        groups.setdefault(glosses[sentence], []).append(sentence)
    reason = None
    if record["tier"] in rejection["reject_quality_tiers"]:
        reason = "insufficient_input_quality"
    elif rejection["reject_unreliable_normalization"] and not record["normalization_reliable"]:
        reason = "unreliable_normalization"
    elif not finite_best:
        reason = "no_feasible_candidate"
    elif len(groups[glosses[best_id]]) > 1:
        reason = "indistinguishable_sentences"
    elif rejection["minimum_best_log_probability_per_output_frame"] is not None and per_frame < rejection["minimum_best_log_probability_per_output_frame"]:
        reason = "insufficient_confidence"
    elif rejection["minimum_top_two_score_margin"] is not None and margin < rejection["minimum_top_two_score_margin"] + margin_bonus:
        reason = "insufficient_margin"
    top = [sentence for sentence, value in ranked[:5] if math.isfinite(value)]
    choice = matcher.fuse_sentence_choice(top, margin, record["distances"], settings, record.get("right_hand_coverage"))
    accepted, _ = matcher.decide_acceptance(choice, reason is None, settings, reason in matcher.HARD_REJECTION_REASONS)
    return {"model_sentence": best_id if finite_best else None, "model_accepted": reason is None, "top5": top,
            "fused_sentence": choice["sentence_id"], "fused_accepted": accepted, "decided_by": choice["decided_by"]}


def tally(outcomes: list[tuple[dict, str]], key_sentence: str, key_accepted: str) -> dict:
    total = len(outcomes)
    correct = sum(o[key_accepted] and o[key_sentence] == reference for o, reference in outcomes)
    wrong = sum(o[key_accepted] and o[key_sentence] != reference for o, reference in outcomes)
    return {"clips": total, "shown_correct": correct, "shown_wrong": wrong, "no_match": total - correct - wrong,
            "shown_correct_percent": round(100 * correct / total, 2) if total else None,
            "shown_wrong_percent": round(100 * wrong / total, 2) if total else None,
            "no_match_percent": round(100 * (total - correct - wrong) / total, 2) if total else None}


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", required=True)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--templates-root", required=True)
    parser.add_argument("--sentence-bank", required=True)
    parser.add_argument("--output", required=True)
    parsed = parser.parse_args(arguments)
    order, glosses = candidate_order(load_bank(parsed.sentence_bank))
    by_fold = {}
    for fold in FOLD_FOLDERS:
        path = Path(parsed.records) / f"records_fold{fold}.jsonl"
        if not path.is_file():
            print(f"fold {fold}: no records, skipped", flush=True)
            continue
        records = [json.loads(line) for line in path.open(encoding="utf-8")]
        rejection = json.loads((Path(parsed.runs_root) / FOLD_FOLDERS[fold] / "evaluation" / "test" / "metrics.json").read_text())["rejection_settings"]
        settings = matcher.HandShapeTemplates.load(Path(parsed.templates_root) / f"fold{fold}" / matcher.TEMPLATE_FILE_NAME).settings
        by_fold[fold] = (records, rejection, settings)

    # 1. the rebuild must equal the saved app decisions with the full bank
    mismatches = 0
    for fold, (records, rejection, settings) in by_fold.items():
        for record in records:
            got = decide(record, order, glosses, rejection, settings)
            if record.get("failed"):
                continue
            expected = (record["ranked_sentence_ids"], record["status"] == "accepted", record["fused_sentence_id"], record["fused_accepted"])
            if (got["top5"], got["model_accepted"], got["fused_sentence"], got["fused_accepted"]) != expected:
                mismatches += 1
    print(f"rebuild check: {mismatches} mismatches", flush=True)

    # 2. full bank: in-list outcomes (the baseline cost of the no-match rule)
    full = {"model_rule": [], "with_matcher": []}
    for fold, (records, rejection, settings) in by_fold.items():
        for record in records:
            outcome = decide(record, order, glosses, rejection, settings)
            full["model_rule"].append((outcome, record["reference_sentence_id"]))
    full_model = tally(full["model_rule"], "model_sentence", "model_accepted")
    full_fused = tally(full["model_rule"], "fused_sentence", "fused_accepted")

    # 3. leave one sentence out
    per_sentence, unknown_all, known_all = {}, [], []
    for removed in order:
        keep = [sentence for sentence in order if sentence != removed]
        unknown, known = [], []
        for fold, (records, rejection, settings) in by_fold.items():
            for record in records:
                outcome = decide(record, keep, glosses, rejection, settings)
                (unknown if record["reference_sentence_id"] == removed else known).append((outcome, record["reference_sentence_id"]))
        per_sentence[removed] = {"glosses": " ".join(glosses[removed]),
                                 "unknown_model_rule": tally(unknown, "model_sentence", "model_accepted"),
                                 "unknown_with_matcher": tally(unknown, "fused_sentence", "fused_accepted")}
        unknown_all += unknown
        known_all += known
    result = {
        "rebuild_mismatches_with_full_bank": mismatches,
        "test_clips": sum(len(v[0]) for v in by_fold.values()),
        "full_bank_in_list": {"model_rule": full_model, "with_matcher": full_fused},
        "removed_sentence_clips_pooled": {"model_rule": tally(unknown_all, "model_sentence", "model_accepted"),
                                          "with_matcher": tally(unknown_all, "fused_sentence", "fused_accepted")},
        "in_list_clips_with_one_sentence_removed_pooled": {"model_rule": tally(known_all, "model_sentence", "model_accepted"),
                                                           "with_matcher": tally(known_all, "fused_sentence", "fused_accepted")},
        "per_removed_sentence": per_sentence,
    }
    # spread over the 65 removed sentences (share of their clips that got "no match")
    for key in ("unknown_model_rule", "unknown_with_matcher"):
        values = np.array([row[key]["no_match_percent"] for row in per_sentence.values() if row[key]["clips"]])
        result[f"no_match_percent_over_sentences_{key}"] = {"min": float(values.min()), "median": float(np.median(values)),
                                                            "max": float(values.max()), "sentences_below_50_percent": int((values < 50).sum())}

    # 4. trade-off (descriptive, on test): a stricter score-gap limit for the model rule only
    sweep = []
    for bonus in (0, 5, 10, 20, 40):
        unknown, known = [], []
        for removed in order:
            keep = [sentence for sentence in order if sentence != removed]
            for fold, (records, rejection, settings) in by_fold.items():
                for record in records:
                    if record["reference_sentence_id"] == removed:
                        unknown.append((decide(record, keep, glosses, rejection, settings, bonus), removed))
        for fold, (records, rejection, settings) in by_fold.items():
            for record in records:
                known.append((decide(record, order, glosses, rejection, settings, bonus), record["reference_sentence_id"]))
        sweep.append({"extra_score_gap": bonus, "unknown": tally(unknown, "model_sentence", "model_accepted"),
                      "in_list_full_bank": tally(known, "model_sentence", "model_accepted")})
    result["model_rule_stricter_gap_sweep"] = sweep
    Path(parsed.output).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_removed_sentence"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
