"""Closed-set Urdu sentence retrieval by CTC likelihood, with confidence signals and rejection.

Pipeline position: evaluation and inference, after the recogniser's frame log-probabilities.

This is vocabulary-constrained recognition followed by CLOSED-SET retrieval from a verified sentence bank — not
open translation. For every candidate gloss sequence (several verified variants per sentence are allowed,
identical variants are de-duplicated) the complete CTC sequence log-likelihood log P(glosses | video) is computed
(ctc_decoding.compute_ctc_log_likelihoods); a sentence's score is its best variant. Impossible alignments and
candidates containing glosses outside the model's vocabulary score -inf. Ranking uses the raw likelihood by
default; `length_normalization: per_gloss` is an experiment to be tuned and measured on validation data.
If two different Urdu sentences share an identical gloss sequence, the visual model cannot tell them apart: the
result is rejected as `indistinguishable_sentences` and lists them, instead of picking one.

Confidence signals: best_candidate_log_probability, ..._per_output_frame, second_best_candidate_score,
top_two_score_margin (between different sentences), greedy gloss sequence, normalised greedy-to-candidate edit
distance, input quality. Thresholds are only meaningful after `calibrate_rejection_thresholds` on VALIDATION
data; without a calibration file only the hard rules apply and results say `rejection_thresholds_calibrated:
false`. Candidate scores are not calibrated real-world probabilities.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from raabta_mvs.ctc_decoding import compute_ctc_log_likelihoods, compute_ctc_log_likelihoods_for_batch, greedy_decode
from raabta_mvs.metrics import align_sequences
from raabta_mvs.run_provenance import compute_json_hash
from raabta_mvs.vocabulary import GlossVocabulary

URDU_REJECTION_MESSAGE = "معذرت، اشارے کو درست طور پر سمجھا نہیں جا سکا۔ براہ کرم دوبارہ کوشش کریں۔"
DEFAULT_REJECTION = {"reject_quality_tiers": ["C"], "reject_unreliable_normalization": True,
                     "minimum_best_log_probability_per_output_frame": None, "minimum_top_two_score_margin": None,
                     "maximum_normalized_greedy_edit_distance": None, "length_normalization": "none"}


class SentenceBank:
    def __init__(self, entries: list[dict], vocabulary: GlossVocabulary):
        self.vocabulary = vocabulary
        self.candidates, seen = [], set()
        for entry in entries:
            glosses = tuple(entry["gloss_sequence"])
            key = (str(entry["sentence_id"]), glosses)
            if key in seen:
                continue
            seen.add(key)
            missing = [gloss for gloss in glosses if not vocabulary.contains(gloss)]
            self.candidates.append({"sentence_id": str(entry["sentence_id"]), "variant_id": entry.get("variant_id", "default"),
                                    "gloss_sequence": list(glosses), "urdu_text": entry["urdu_text"],
                                    "token_ids": None if missing else vocabulary.encode(glosses), "out_of_vocabulary_glosses": missing})
        sentences_by_glosses: dict = {}
        for candidate in self.candidates:
            sentences_by_glosses.setdefault(tuple(candidate["gloss_sequence"]), set()).add(candidate["sentence_id"])
        self.indistinguishable = {glosses: sorted(ids) for glosses, ids in sentences_by_glosses.items() if len(ids) > 1}
        self.urdu_by_sentence = {candidate["sentence_id"]: candidate["urdu_text"] for candidate in self.candidates}
        self.identity = compute_json_hash([(c["sentence_id"], c["gloss_sequence"], c["urdu_text"]) for c in self.candidates])[:16]

    def describe(self) -> dict:
        return {"identity": self.identity, "candidates": len(self.candidates), "sentences": len(self.urdu_by_sentence),
                "candidates_with_out_of_vocabulary_glosses": sum(bool(c["out_of_vocabulary_glosses"]) for c in self.candidates),
                "indistinguishable_gloss_sequences": [{"gloss_sequence": list(g), "sentence_ids": ids} for g, ids in self.indistinguishable.items()]}

    def score(self, log_probabilities: torch.Tensor, output_length: int, length_normalization: str = "none") -> list[dict]:
        """Per sentence: best variant, sorted best first. log_probabilities [T, C] (or [T, 1, C])."""
        scores = compute_ctc_log_likelihoods(log_probabilities, output_length, [c["token_ids"] or [] for c in self.candidates])
        return self.rank(scores, length_normalization)

    def score_batch(self, log_probabilities: torch.Tensor, output_lengths, length_normalization: str = "none") -> list[list[dict]]:
        """`score` for every sequence of a batch (log_probabilities [T, B, C]) with one CTC call: same rankings."""
        all_scores = compute_ctc_log_likelihoods_for_batch(log_probabilities, output_lengths, [c["token_ids"] or [] for c in self.candidates])
        return [self.rank(scores, length_normalization) for scores in all_scores]

    def rank(self, scores: list[float], length_normalization: str = "none") -> list[dict]:
        by_sentence: dict = {}
        for candidate, score in zip(self.candidates, scores):
            ranking = score / len(candidate["gloss_sequence"]) if length_normalization == "per_gloss" and math.isfinite(score) else score
            best = by_sentence.get(candidate["sentence_id"])
            if best is None or ranking > best["ranking_score"]:
                by_sentence[candidate["sentence_id"]] = {"sentence_id": candidate["sentence_id"], "variant_id": candidate["variant_id"],
                                                         "gloss_sequence": candidate["gloss_sequence"], "log_probability": score,
                                                         "ranking_score": ranking}
        return sorted(by_sentence.values(), key=lambda item: item["ranking_score"], reverse=True)


def match_sentence(bank: SentenceBank, log_probabilities: torch.Tensor, output_length: int, rejection: dict | None = None,
                   quality_tier: str | None = None, quality_warnings: list[str] | None = None, normalization_reliable: bool = True) -> dict:
    """Structured result for one input (see the module docstring)."""
    rejection = dict(DEFAULT_REJECTION, **(rejection or {}))
    log_probabilities = log_probabilities[:, 0] if log_probabilities.dim() == 3 else log_probabilities
    greedy = bank.vocabulary.decode(greedy_decode(log_probabilities[:, None, :], torch.tensor([int(output_length)]))[0])
    ranked = bank.score(log_probabilities, output_length, rejection["length_normalization"])
    best = ranked[0] if ranked else None
    second = next((item for item in ranked[1:] if best and tuple(item["gloss_sequence"]) != tuple(best["gloss_sequence"])), None)
    finite_best = best is not None and math.isfinite(best["log_probability"])
    signals = {
        "best_candidate_log_probability": best["log_probability"] if finite_best else None,
        "best_candidate_log_probability_per_output_frame": best["log_probability"] / max(int(output_length), 1) if finite_best else None,
        "second_best_candidate_score": second["log_probability"] if second and math.isfinite(second["log_probability"]) else None,
        "greedy_gloss_sequence": greedy, "input_quality_tier": quality_tier,
    }
    signals["top_two_score_margin"] = (best["ranking_score"] - second["ranking_score"]
                                       if finite_best and second and math.isfinite(second["ranking_score"]) else (math.inf if finite_best else None))
    if finite_best:
        counts = align_sequences(best["gloss_sequence"], greedy)
        signals["greedy_to_candidate_edit_distance"] = counts["substitutions"] + counts["deletions"] + counts["insertions"]
        signals["normalized_greedy_edit_distance"] = signals["greedy_to_candidate_edit_distance"] / max(len(best["gloss_sequence"]), 1)
    else:
        signals["greedy_to_candidate_edit_distance"] = signals["normalized_greedy_edit_distance"] = None
    reason, ambiguous = None, []
    if quality_tier in rejection["reject_quality_tiers"]:
        reason = "insufficient_input_quality"
    elif rejection["reject_unreliable_normalization"] and not normalization_reliable:
        reason = "unreliable_normalization"
    elif not finite_best:
        reason = "no_feasible_candidate"
    else:
        ambiguous = bank.indistinguishable.get(tuple(best["gloss_sequence"]), [])
        threshold = rejection["minimum_best_log_probability_per_output_frame"]
        if ambiguous:
            reason = "indistinguishable_sentences"
        elif threshold is not None and signals["best_candidate_log_probability_per_output_frame"] < threshold:
            reason = "insufficient_confidence"
        elif rejection["minimum_top_two_score_margin"] is not None and signals["top_two_score_margin"] < rejection["minimum_top_two_score_margin"]:
            reason = "insufficient_margin"
        elif (rejection["maximum_normalized_greedy_edit_distance"] is not None
              and signals["normalized_greedy_edit_distance"] > rejection["maximum_normalized_greedy_edit_distance"]):
            reason = "decoding_disagreement"
    calibrated = rejection.get("thresholds_calibrated", False)
    result = {"status": "rejected" if reason else "accepted", "predicted_glosses": greedy,
              "sentence_id": None if reason else best["sentence_id"], "urdu_text": None if reason else bank.urdu_by_sentence[best["sentence_id"]],
              "candidate_score": signals["best_candidate_log_probability"], "score_margin": signals["top_two_score_margin"],
              "ranked_sentence_ids": [item["sentence_id"] for item in ranked[:5] if math.isfinite(item["log_probability"])],
              "best_candidate_sentence_id": best["sentence_id"] if finite_best else None,
              "quality_warnings": list(quality_warnings or []), "rejection_reason": reason, "ambiguous_sentence_ids": ambiguous,
              "rejection_thresholds_calibrated": calibrated, "signals": signals,
              "scope": "closed-set retrieval from the verified sentence bank (not open translation)"}
    result["possible_matches"] = [
        {"sentence_id": sentence_id, "urdu_text": bank.urdu_by_sentence[sentence_id]}
        for sentence_id in result["ranked_sentence_ids"][:3]
    ] if reason == "insufficient_margin" else []
    if reason:
        result["user_message_urdu"] = URDU_REJECTION_MESSAGE
    if result["score_margin"] == math.inf:
        result["score_margin"] = None
    return result


def calibrate_rejection_thresholds(validation_results: list[dict], quantile_grid: int = 25) -> dict:
    """Choose minimum per-frame score and minimum margin on VALIDATION results to maximise the balanced accuracy of the
    accept decision (positives: correct known-sentence predictions; negatives: incorrect predictions and unknown inputs).
    validation_results items: {'signals': ..., 'best_is_correct': bool, 'is_known_sentence': bool}."""
    usable = [item for item in validation_results if item["signals"].get("best_candidate_log_probability_per_output_frame") is not None]
    positives = [item for item in usable if item["is_known_sentence"] and item["best_is_correct"]]
    negatives = [item for item in usable if not (item["is_known_sentence"] and item["best_is_correct"])]
    unknown_examples = sum(not item["is_known_sentence"] for item in validation_results)
    report = {"validation_inputs": len(validation_results), "positives": len(positives), "negatives": len(negatives),
              "unknown_input_examples": unknown_examples, "open_set_rejection_validated": unknown_examples > 0,
              "objective": "balanced accuracy of accept-iff-correct"}
    if not positives or not negatives:
        report.update(thresholds_calibrated=False, minimum_best_log_probability_per_output_frame=None, minimum_top_two_score_margin=None,
                      reason="validation data has no correct or no incorrect/unknown examples; thresholds cannot be calibrated")
        return report
    per_frame = np.array([item["signals"]["best_candidate_log_probability_per_output_frame"] for item in usable])
    margins = np.array([item["signals"]["top_two_score_margin"] if item["signals"]["top_two_score_margin"] is not None else np.inf for item in usable])
    finite_margins = margins[np.isfinite(margins)]
    label = np.array([item["is_known_sentence"] and item["best_is_correct"] for item in usable])
    frame_grid = np.unique(np.quantile(per_frame, np.linspace(0, 1, quantile_grid)))
    margin_grid = np.unique(np.concatenate([[-np.inf], np.quantile(finite_margins, np.linspace(0, 1, quantile_grid)) if finite_margins.size else []]))
    best = None
    for frame_threshold in np.concatenate([[-np.inf], frame_grid]):
        for margin_threshold in margin_grid:
            accept = (per_frame >= frame_threshold) & (margins >= margin_threshold)
            sensitivity = (accept & label).sum() / label.sum()
            specificity = (~accept & ~label).sum() / (~label).sum()
            score = (sensitivity + specificity) / 2
            if best is None or score > best[0] + 1e-12:
                best = (score, frame_threshold, margin_threshold, sensitivity, specificity)
    score, frame_threshold, margin_threshold, sensitivity, specificity = best
    report.update(thresholds_calibrated=True,
                  minimum_best_log_probability_per_output_frame=None if frame_threshold == -np.inf else float(frame_threshold),
                  minimum_top_two_score_margin=None if margin_threshold == -np.inf else float(margin_threshold),
                  balanced_accuracy=round(float(score), 6), accepted_correct_rate=round(float(sensitivity), 6),
                  rejected_incorrect_or_unknown_rate=round(float(specificity), 6))
    if not report["open_set_rejection_validated"]:
        report["warning"] = "no unknown-input validation examples: open-set rejection has NOT been validated"
    return report


def save_rejection_calibration(report: dict, path: Path, provenance: dict) -> None:
    Path(path).write_text(json.dumps(dict(report, provenance=provenance), indent=1), encoding="utf-8")


def load_rejection_settings(path: Path | None) -> dict:
    if path is None:
        return dict(DEFAULT_REJECTION, thresholds_calibrated=False)
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    settings = dict(DEFAULT_REJECTION, thresholds_calibrated=bool(values.get("thresholds_calibrated")))
    for key in ("minimum_best_log_probability_per_output_frame", "minimum_top_two_score_margin", "maximum_normalized_greedy_edit_distance",
                "length_normalization", "reject_quality_tiers", "reject_unreliable_normalization"):
        if key in values and values[key] is not None:
            settings[key] = values[key]
    return settings
