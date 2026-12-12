"""Greedy and beam CTC decoding, CTC sentence likelihood vs brute force, sentence matching and rejection, metrics."""

import itertools
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from raabta_mvs.ctc_decoding import (  # noqa: E402
    collapse_ctc_path,
    compute_ctc_log_likelihood_reference,
    compute_ctc_log_likelihoods,
    greedy_decode,
    prefix_beam_search,
)
from raabta_mvs.metrics import (  # noqa: E402
    compute_bleu,
    compute_character_f_score,
    compute_corpus_word_error_rate,
    compute_sentence_metrics,
    compute_urdu_text_metrics,
)
from raabta_mvs.sentence_matching import SentenceBank, calibrate_rejection_thresholds, match_sentence  # noqa: E402
from raabta_mvs.vocabulary import build_vocabulary  # noqa: E402


def random_log_probabilities(frames: int, classes: int, seed: int = 0) -> np.ndarray:
    logits = np.random.default_rng(seed).normal(size=(frames, classes))
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def brute_force_likelihood(log_probabilities: np.ndarray, target: list[int]) -> float:
    frames, classes = log_probabilities.shape
    total = -math.inf
    for path in itertools.product(range(classes), repeat=frames):
        if collapse_ctc_path(path) == target:
            total = np.logaddexp(total, sum(log_probabilities[t, c] for t, c in enumerate(path)))
    return float(total)


def test_greedy_collapses_repeats_before_removing_blanks():
    assert collapse_ctc_path([1, 1, 0, 1, 2, 2, 0]) == [1, 1, 2]
    log_probabilities = torch.full((7, 1, 3), -10.0)
    for step, token in enumerate([1, 1, 0, 1, 2, 2, 0]):
        log_probabilities[step, 0, token] = 0.0
    assert greedy_decode(log_probabilities, torch.tensor([7])) == [[1, 1, 2]]
    assert greedy_decode(log_probabilities, torch.tensor([3])) == [[1]]       # padded steps ignored


@pytest.mark.parametrize("target", [[1], [1, 2], [1, 1], [2, 1, 2]])
def test_ctc_likelihood_matches_brute_force_and_reference(target):
    log_probabilities = random_log_probabilities(5, 3, seed=len(target))
    expected = brute_force_likelihood(log_probabilities, target)
    fast = compute_ctc_log_likelihoods(torch.tensor(log_probabilities, dtype=torch.float32), 5, [target])[0]
    assert fast == pytest.approx(expected, abs=1e-4)
    assert compute_ctc_log_likelihood_reference(log_probabilities, target) == pytest.approx(expected, abs=1e-6)


def test_impossible_alignments_score_minus_infinity():
    log_probabilities = torch.tensor(random_log_probabilities(3, 4), dtype=torch.float32)
    scores = compute_ctc_log_likelihoods(log_probabilities, 3, [[1, 1, 1], [1, 2, 3, 1], [], [1, 2]])
    assert scores[0] == -math.inf and scores[1] == -math.inf and scores[2] == -math.inf and math.isfinite(scores[3])


def test_prefix_beam_search_finds_the_most_probable_labelling():
    log_probabilities = random_log_probabilities(4, 3, seed=7)
    labellings = {tuple(collapse_ctc_path(path)) for path in itertools.product(range(3), repeat=4)}
    best = max(labellings, key=lambda labelling: brute_force_likelihood(log_probabilities, list(labelling)))
    beam = prefix_beam_search(log_probabilities, beam_width=50, token_pruning_top_k=3)
    assert beam[0][0] == best and beam[0][1] == pytest.approx(brute_force_likelihood(log_probabilities, list(best)), abs=1e-6)


def peaked(tokens: list[int], classes: int, frames_per_token: int = 3) -> torch.Tensor:
    path = [token for token in tokens for _ in range(frames_per_token)] + [0]
    log_probabilities = torch.full((len(path), classes), math.log(0.02 / (classes - 1)))
    for step, token in enumerate(path):
        log_probabilities[step, token] = math.log(0.98)
    return log_probabilities


def test_sentence_matching_variants_ambiguity_and_rejection():
    vocabulary = build_vocabulary("psl", [["A", "B", "C", "D"]])
    bank = SentenceBank([{"sentence_id": "1", "gloss_sequence": ["A", "B"], "urdu_text": "پہلا"},
                         {"sentence_id": "1", "variant_id": "v2", "gloss_sequence": ["B", "A"], "urdu_text": "پہلا"},
                         {"sentence_id": "1", "gloss_sequence": ["A", "B"], "urdu_text": "پہلا"},          # identical variant: deduplicated
                         {"sentence_id": "2", "gloss_sequence": ["C"], "urdu_text": "دوسرا"},
                         {"sentence_id": "3", "gloss_sequence": ["D", "D"], "urdu_text": "تیسرا"},
                         {"sentence_id": "4", "gloss_sequence": ["D", "D"], "urdu_text": "چوتھا"},          # indistinguishable from 3
                         {"sentence_id": "5", "gloss_sequence": ["Z"], "urdu_text": "پانچ"}], vocabulary)   # out of vocabulary
    assert len(bank.candidates) == 6 and bank.describe()["candidates_with_out_of_vocabulary_glosses"] == 1
    result = match_sentence(bank, peaked([2, 1], 5), 7)
    assert result["status"] == "accepted" and result["sentence_id"] == "1" and result["urdu_text"] == "پہلا" and result["score_margin"] > 0
    assert result["possible_matches"] == []
    uncertain = match_sentence(bank, peaked([2, 1], 5), 7, {"minimum_top_two_score_margin": result["score_margin"] + 1})
    assert uncertain["status"] == "rejected" and uncertain["rejection_reason"] == "insufficient_margin"
    assert uncertain["sentence_id"] is None and uncertain["urdu_text"] is None
    assert uncertain["possible_matches"] == [
        {"sentence_id": sentence_id, "urdu_text": bank.urdu_by_sentence[sentence_id]}
        for sentence_id in uncertain["ranked_sentence_ids"][:3]
    ]
    assert len(uncertain["possible_matches"]) == 3
    ambiguous = match_sentence(bank, peaked([4, 0, 4], 5), 10)
    assert ambiguous["status"] == "rejected" and ambiguous["rejection_reason"] == "indistinguishable_sentences"
    assert ambiguous["ambiguous_sentence_ids"] == ["3", "4"] and ambiguous["user_message_urdu"]
    strict = match_sentence(bank, peaked([1, 2], 5), 7, {"minimum_best_log_probability_per_output_frame": 0.0})
    assert strict["rejection_reason"] == "insufficient_confidence"
    low_quality = match_sentence(bank, peaked([1, 2], 5), 7, quality_tier="C")
    assert low_quality["rejection_reason"] == "insufficient_input_quality" and low_quality["possible_matches"] == []
    assert json.loads(json.dumps(result, ensure_ascii=False))["urdu_text"] == "پہلا"


def test_rejection_calibration_needs_both_outcomes_and_reports_open_set_status():
    good = [{"signals": {"best_candidate_log_probability_per_output_frame": -0.1, "top_two_score_margin": 5.0},
             "best_is_correct": True, "is_known_sentence": True}] * 5
    bad = [{"signals": {"best_candidate_log_probability_per_output_frame": -2.0, "top_two_score_margin": 0.2},
            "best_is_correct": False, "is_known_sentence": True}] * 5
    report = calibrate_rejection_thresholds(good + bad)
    assert report["thresholds_calibrated"] and report["balanced_accuracy"] == 1.0 and not report["open_set_rejection_validated"]
    assert calibrate_rejection_thresholds(good)["thresholds_calibrated"] is False


def test_word_error_rate_counts_edits_at_corpus_level_and_is_not_capped():
    result = compute_corpus_word_error_rate([["A", "B", "C"], ["D"]], [["A", "X", "C"], ["D", "E", "F", "G"]])
    assert (result["substitutions"], result["deletions"], result["insertions"]) == (1, 0, 3)
    assert result["word_error_rate"] == pytest.approx(4 / 4) and result["exact_gloss_sequence_accuracy"] == 0
    deletions = compute_corpus_word_error_rate([["A", "B"]], [[]])
    assert deletions["deletions"] == 2 and deletions["word_error_rate"] == 1.0
    assert compute_corpus_word_error_rate([["A"]], [["B", "C", "D"]])["word_error_rate"] == 3.0


def test_sentence_metrics_count_rejected_and_failed_inputs():
    rows = [{"reference_sentence_id": "1", "predicted_sentence_id": "1", "status": "accepted", "ranked_sentence_ids": ["1"]},
            {"reference_sentence_id": "2", "predicted_sentence_id": None, "status": "rejected", "ranked_sentence_ids": ["1", "2"]},
            {"reference_sentence_id": "2", "predicted_sentence_id": None, "status": "failed_input", "ranked_sentence_ids": []},
            {"reference_sentence_id": "1", "predicted_sentence_id": "2", "status": "accepted", "ranked_sentence_ids": ["2", "1"]}]
    metrics = compute_sentence_metrics(rows)
    assert metrics["end_to_end_sentence_accuracy"] == 0.25 and metrics["accuracy_among_accepted"] == 0.5
    assert metrics["rejection_rate"] == 0.5 and metrics["top_3_sentence_accuracy"] == 0.75


def test_urdu_text_metrics_are_exact_for_identical_text():
    reference = ["میں گھر جا رہا ہوں"]
    assert compute_character_f_score(reference, reference) == 100.0 and compute_bleu(reference, reference) == 100.0
    assert compute_urdu_text_metrics(reference, [""])["exact_text_match"] == 0.0
