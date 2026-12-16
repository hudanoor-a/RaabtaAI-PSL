"""Bank matcher (Stage 0): hand signature, templates, fusion, validation tuning, rejection and the app path. Synthetic, CPU."""

import types

import numpy as np
import pytest

from raabta_mvs import bank_matcher as matcher


def make_raw(frames=40, hand_frames=None, seed=0, shift=(0.0, 0.0), scale=1.0):
    """A raw (frames, 1662) clip: shoulders, a moving right wrist and a right hand in `hand_frames`."""
    generator = np.random.default_rng(seed)
    raw = np.zeros((frames, 1662), dtype=np.float32)
    body = np.zeros((frames, 33, 4))
    body[:, :, 3] = 1.0
    body[:, 11, :2], body[:, 12, :2] = [0.6, 0.4], [0.4, 0.4]
    path = np.cumsum(generator.normal(0, 0.01, size=(frames, 2)), axis=0)
    body[:, 16, :2] = [0.4, 0.6] + path
    hand = body[:, 16:17, :2] + generator.normal(0, 0.03, size=(frames, 21, 2))
    body[:, :, :2] = body[:, :, :2] * scale + shift
    hand = hand * scale + shift
    raw[:, :132] = body.reshape(frames, -1)
    hand_values = np.concatenate([hand, np.zeros((frames, 21, 1))], axis=2).reshape(frames, -1)
    shown = np.arange(frames) if hand_frames is None else np.asarray(hand_frames)
    raw[shown, 195:258] = hand_values[shown]
    return raw


def fable_feature(a):
    """Fable's Stage 0 feature (.helm-research/bold-test-stage0.py `feat`), copied verbatim in logic."""
    body = a[:, :132].reshape(-1, 33, 4)
    rh = a[:, 195:258].reshape(-1, 21, 3)
    idx = np.where(np.any(rh != 0, axis=(1, 2)))[0]
    if len(idx) < 8:
        return None
    sel = idx[np.linspace(0, len(idx) - 1, 32).round().astype(int)]
    mid = (body[:, 11, :2] + body[:, 12, :2]) / 2
    sw = np.median(np.linalg.norm(body[:, 11, :2] - body[:, 12, :2], axis=1)) + 1e-6
    wr = (body[sel, 16, :2] - mid[sel]) / sw
    wr = wr - wr.mean(0)
    tips = (rh[sel][:, [4, 8, 12, 16, 20], :2] - rh[sel][:, [0], :2]) / sw
    return np.concatenate([wr.ravel(), tips.ravel()]).astype(np.float32)


def test_signature_matches_stage0_and_ignores_where_and_how_big_the_signer_is():
    raw = make_raw(hand_frames=range(3, 37))
    signature = matcher.compute_hand_signature(raw)
    assert signature.shape == (384,) and np.array_equal(signature, fable_feature(raw))
    moved = matcher.compute_hand_signature(make_raw(hand_frames=range(3, 37), shift=(0.1, -0.05), scale=1.3))
    np.testing.assert_allclose(moved, signature, atol=1e-4)
    assert matcher.compute_hand_signature(make_raw(hand_frames=range(7))) is None   # fewer than 8 right-hand frames


def test_templates_average_per_signer_take_the_closest_signer_and_round_trip(tmp_path):
    a, b = np.zeros(384, np.float32), np.ones(384, np.float32)
    templates = matcher.HandShapeTemplates.build([(2, "1", a), (2, "1", a + 0.2), (3, "1", b), (2, "2", b * 3), (4, "2", None)])
    assert templates.provenance["template_count"] == 3 and templates.provenance["clips_with_signature"] == 4
    distances = templates.distances(a)
    assert distances["1"] == pytest.approx(2 * 0.01) and distances["2"] == pytest.approx(2 * 9.0)
    path = templates.save(tmp_path / matcher.TEMPLATE_FILE_NAME)
    loaded = matcher.HandShapeTemplates.load(path)
    assert loaded.distances(a) == distances and loaded.signer_ids == [2, 2, 3] and matcher.find_templates_next_to(tmp_path / "best.pt") == path
    with pytest.raises(ValueError, match="no training clip"):
        matcher.HandShapeTemplates.build([(2, "1", None)])


def test_fusion_only_acts_on_unsure_clips_and_picks_among_the_model_candidates():
    settings = dict(matcher.DEFAULT_BANK_MATCHER, maximum_model_margin=8.0, candidates=3)
    distances = {"1": 0.5, "2": 0.1, "3": 0.3, "4": 0.0}
    sure = matcher.fuse_sentence_choice(["1", "2", "3", "4"], 9.0, distances, settings)
    assert sure == {"sentence_id": "1", "decided_by": "model", "changed": False}
    unsure = matcher.fuse_sentence_choice(["1", "2", "3", "4"], 2.0, distances, settings)
    assert unsure["sentence_id"] == "2" and unsure["changed"] and unsure["decided_by"] == "matcher"   # "4" is outside the top 3
    assert unsure["relative_distance_gap"] == pytest.approx((0.3 - 0.1) / 0.3)
    assert matcher.fuse_sentence_choice(["1", "2"], 2.0, None, settings)["decided_by"] == "model"     # no hand signature
    assert matcher.fuse_sentence_choice([], 2.0, distances, settings)["decided_by"] == "none"


def make_records():
    bank = {"1": ["a", "b"], "2": ["c", "d"], "3": ["e", "f"]}
    records = []
    for index in range(40):
        truth = str(1 + index % 3)
        wrong = str(1 + (index + 1) % 3)
        helpful = index % 4 != 0          # the hand points at the truth in 3 of 4 unsure clips
        records.append({"signer_id": index % 2, "reference_sentence_id": truth, "reference_glosses": bank[truth],
                        "ranked_sentence_ids": [wrong, truth, str(1 + (index + 2) % 3)], "model_margin": 1.0,
                        "distances": {truth: 0.1 if helpful else 0.35, wrong: 0.4 if helpful else 0.3, str(1 + (index + 2) % 3): 0.9},
                        "model_accepted": False, "is_known_sentence": True})
    return records, bank


def test_validation_tuning_finds_the_useful_fusion_and_a_rejection_rule_that_keeps_correct_answers():
    records, bank = make_records()
    settings = matcher.tune_fusion(records, bank)
    assert settings["maximum_model_margin"] > 1.0 and settings["candidates"] >= 2
    model_wer = matcher.mean_signer_word_error_rate(records, [r["ranked_sentence_ids"][0] for r in records], bank)
    fused_wer = matcher.mean_signer_word_error_rate(records, [c["sentence_id"] for c in matcher.choose(records, settings)], bank)
    assert model_wer == 1.0 and fused_wer == pytest.approx(0.25)
    uncalibrated = matcher.summarise_answers(records, settings)
    assert uncalibrated["accepted"] == 0 and uncalibrated["answers_changed_by_matcher"] == 30   # safe default: matcher answers rejected
    calibrated = matcher.calibrate_matcher_rejection(records, settings)
    assert calibrated["rejection_calibrated"]
    answers = matcher.summarise_answers(records, calibrated)
    assert answers["accepted_correct"] == 30 and answers["accepted_wrong"] == 0 and answers["rejection_rate"] == 0.25
    hard = [dict(record, hard_rejected=True) for record in records]
    assert matcher.summarise_answers(hard, calibrated)["accepted"] == 0           # hard input rules always win


def test_evaluation_rows_give_the_same_summary_as_the_records(tmp_path):
    records, bank = make_records()
    templates = matcher.HandShapeTemplates.build([(1, "1", np.zeros(384, np.float32))])
    rows = []
    for record in records:
        rows.append({"signer_id": record["signer_id"], "reference_sentence_id": record["reference_sentence_id"],
                     "reference_glosses": record["reference_glosses"], "is_known_sentence": True,
                     "bank_matcher": {"ranked_sentence_ids": record["ranked_sentence_ids"], "model_margin": record["model_margin"],
                                      "candidate_distances": record["distances"], "model_accepted": False, "has_hand_signature": True}})
    rows.append({"signer_id": 0, "reference_sentence_id": "1", "reference_glosses": ["a", "b"]})   # a failed input: empty answer
    tuned = matcher.tune_on_validation_rows(rows, templates, bank)
    summary = matcher.summarise_rows(rows, tuned.settings, bank)
    assert tuned.settings["enabled"] and tuned.settings["rejection_calibrated"]
    assert summary["failed_inputs"] == 1 and summary["bank_plus_matcher_wer"] < summary["bank_sentence_wer"]
    assert summary["answers_with_matcher"]["accepted_correct"] == 30


def test_the_app_replaces_an_unsure_answer_only_when_the_calibrated_rule_accepts_it():
    from raabta_mvs.inference import apply_bank_matcher
    raw = make_raw()
    signature = matcher.compute_hand_signature(raw)
    templates = matcher.HandShapeTemplates.build([(2, "7", signature), (2, "9", signature + 1.0)],
                                                 dict(enabled=True, maximum_model_margin=8.0, candidates=5, rejection_calibrated=True,
                                                      minimum_relative_distance_gap=0.5, maximum_hand_distance=0.1))
    bank = types.SimpleNamespace(urdu_by_sentence={"7": "سات", "9": "نو"})
    clip = types.SimpleNamespace(landmarks=raw)

    def model_result(margin, status="rejected", reason="insufficient_margin"):
        return {"status": status, "sentence_id": None if status == "rejected" else "9", "urdu_text": None, "rejection_reason": reason,
                "ranked_sentence_ids": ["9", "7"], "best_candidate_sentence_id": "9", "signals": {"top_two_score_margin": margin},
                "possible_matches": [], "user_message_urdu": "x"}

    fused = apply_bank_matcher(model_result(2.0), clip, templates, bank)
    assert fused["status"] == "accepted" and fused["sentence_id"] == "7" and fused["urdu_text"] == "سات" and fused["decided_by"] == "bank_matcher"
    assert fused["model_answer"]["status"] == "rejected" and "user_message_urdu" not in fused
    sure = apply_bank_matcher(model_result(20.0, "accepted", None), clip, templates, bank)
    assert sure["sentence_id"] == "9" and "model_answer" not in sure                         # a confident model is never overridden
    hard = apply_bank_matcher(model_result(2.0, "rejected", "insufficient_input_quality"), clip, templates, bank)
    assert hard["status"] == "rejected" and "bank_matcher" not in hard
    strict = matcher.HandShapeTemplates(templates.signatures, templates.sentence_ids, templates.signer_ids,
                                        dict(templates.settings, rejection_calibrated=False))
    assert apply_bank_matcher(model_result(2.0), clip, strict, bank)["rejection_reason"] == "matcher_rejection_not_calibrated"
