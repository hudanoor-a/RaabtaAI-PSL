"""Per-signer test-time adaptation: which numbers move, exact reset, pseudo-label rule, batched scoring, the
validation-only choice rule. SYNTHETIC data only, CPU, fast."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))

import evaluate_test_time_adaptation as script  # noqa: E402
from raabta_mvs.feature_extraction import build_feature_schema  # noqa: E402
from raabta_mvs.model import RaabtaMVS  # noqa: E402
from raabta_mvs.sentence_matching import SentenceBank, match_sentence  # noqa: E402
from raabta_mvs.test_time_adaptation import (PARAMETER_GROUPS, AdaptationSettings, SignerClip, adapt_and_rescore_signer,  # noqa: E402
                                             adapt_model, build_default_grid, choose_pseudo_labels, describe_ranking, embed_clips,
                                             rejection_reason, score_clips, select_adaptation_parameters, touches_spatial_encoder)
from raabta_mvs.vocabulary import build_vocabulary  # noqa: E402

SMALL = {"projection_dimension": 16, "temporal_channels": 16, "lstm_hidden_dimension": 8}
VOCABULARY = build_vocabulary("psl", [["A", "B", "C", "D"]])
BANK = SentenceBank([{"sentence_id": "1", "gloss_sequence": ["A", "B"], "urdu_text": "a"},
                     {"sentence_id": "2", "gloss_sequence": ["C"], "urdu_text": "b"},
                     {"sentence_id": "3", "gloss_sequence": ["D", "A"], "urdu_text": "c"}], VOCABULARY)
DIMENSION = 6


def make_model(seed=0, configuration=None, dimension=DIMENSION, schema=None):
    torch.manual_seed(seed)
    return RaabtaMVS(dimension, VOCABULARY.size_including_blank, dict(SMALL, **(configuration or {})), schema).eval()


def make_clips(count=12, seed=0, dimension=DIMENSION):
    generator = np.random.default_rng(seed)
    return [SignerClip(f"c{index}", generator.normal(size=(int(generator.integers(10, 30)), dimension)).astype(np.float32), part=index % 2)
            for index in range(count)]


def states_equal(first, second):
    return all(torch.equal(first[key], second[key]) for key in first)


def test_parameter_groups_hold_only_layer_norms_and_optionally_the_classifier():
    model = make_model()
    norm = dict(select_adaptation_parameters(model, "norm"))
    layer_norms = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert len(norm) == 2 * len(layer_norms) and all(name.endswith((".weight", ".bias")) for name in norm)
    assert sum(p.numel() for p in norm.values()) == sum(p.numel() for m in layer_norms for p in m.parameters())
    head = dict(select_adaptation_parameters(model, "norm_head"))
    assert set(head) - set(norm) == {"classifier.weight", "classifier.bias"}
    temporal = dict(select_adaptation_parameters(model, "temporal_norm"))
    assert set(temporal) == {name for name in norm if not name.startswith("encoder.spatial_encoder.")} and len(temporal) < len(norm)
    assert set(select_adaptation_parameters(model, "temporal_norm_head")) - set(select_adaptation_parameters(model, "temporal_norm"))
    assert not touches_spatial_encoder(model, "temporal_norm_head") and touches_spatial_encoder(model, "norm")
    with pytest.raises(ValueError):
        select_adaptation_parameters(model, "everything")
    with pytest.raises(ValueError):
        AdaptationSettings(parameters="lstm")


def make_hand_shape_model():
    schema = build_feature_schema("mvs_core_hand_shape").describe()
    model = make_model(configuration={"spatial_encoder": "ctr_gcn_stja", "graph_channels": [8, 12], "hand_shape_branch": True,
                                      "hand_shape_dimension": 8}, dimension=schema["dimension"], schema=schema)
    return model, schema


def make_hand_shape_clips(schema, count=6, seed=0):
    generator = np.random.default_rng(seed)
    clips = []
    for index in range(count):
        features = generator.normal(size=(int(generator.integers(10, 30)), schema["dimension"])).astype(np.float32)
        for group in ("joint_validity", "part_validity", "hand_shape_validity"):
            start, end = schema["group_column_ranges"][group]
            features[:, start:end] = generator.random((features.shape[0], end - start)) > 0.2
        clips.append(SignerClip(f"h{index}", features, part=index % 2))
    return clips


def test_forward_from_the_cached_graph_output_equals_the_full_forward():
    model, schema = make_hand_shape_model()
    clips = make_hand_shape_clips(schema)
    full = score_clips(model, clips, BANK, torch.device("cpu"), batch_size=4)
    cached = score_clips(model, embed_clips(model, clips, torch.device("cpu"), batch_size=3), BANK, torch.device("cpu"), batch_size=4,
                         from_spatial=True)
    for first, second in zip(full, cached):
        assert first["greedy_token_ids"] == second["greedy_token_ids"] and first["best_sentence_id"] == second["best_sentence_id"]
        assert first["margin"] == pytest.approx(second["margin"], rel=1e-4, abs=1e-4)


def test_cached_and_full_adaptation_agree_when_the_graph_encoder_is_frozen():
    model, schema = make_hand_shape_model()
    clips = make_hand_shape_clips(schema, count=8)
    settings = AdaptationSettings(minimum_margin=-math.inf, steps=6, learning_rate=1e-2, parameters="temporal_norm_head", batch_size=4)
    scored = score_clips(model, clips, BANK, torch.device("cpu"))
    labels = choose_pseudo_labels(clips, scored, VOCABULARY, settings.minimum_margin)
    original = {key: value.clone() for key, value in model.state_dict().items()}
    embedded = embed_clips(model, clips, torch.device("cpu"))
    cached = adapt_model(model, embedded, labels, settings, torch.device("cpu"), from_spatial=True)
    cached_state = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(original)
    full = adapt_model(model, clips, labels, settings, torch.device("cpu"), from_spatial=False)
    assert cached["losses"] == pytest.approx(full["losses"], rel=1e-4, abs=1e-5)
    assert all(torch.allclose(cached_state[key], value, atol=1e-5) for key, value in model.state_dict().items())


def test_hand_shape_graph_model_exposes_its_layer_norms():
    model, _ = make_hand_shape_model()
    names = [name for name, _ in select_adaptation_parameters(model, "norm")]
    assert any(name.startswith("encoder.spatial_encoder.blocks.") for name in names)
    assert any(name.startswith("encoder.spatial_encoder.hand_shape.") for name in names)
    assert any(name.startswith("encoder.temporal_blocks.") for name in names)
    assert "encoder.output_normalization.weight" in names


@pytest.mark.parametrize("group", PARAMETER_GROUPS)
def test_adaptation_moves_only_the_chosen_numbers(group):
    model, clips = make_model(), make_clips()
    original = {key: value.clone() for key, value in model.state_dict().items()}
    scored = score_clips(model, clips, BANK, torch.device("cpu"))
    labels = choose_pseudo_labels(clips, scored, VOCABULARY, -math.inf)
    assert labels
    stats = adapt_model(model, clips, labels, AdaptationSettings(steps=5, learning_rate=1e-2, parameters=group, batch_size=4), torch.device("cpu"))
    assert stats["updates"] == 5
    chosen = {name for name, _ in select_adaptation_parameters(model, group)}
    changed = {key for key, value in model.state_dict().items() if not torch.equal(value, original[key])}
    assert changed and changed <= chosen
    assert all(parameter.requires_grad for parameter in model.parameters())   # flags restored


def test_weights_are_restored_exactly_after_each_signer_and_after_an_error(monkeypatch):
    model, clips = make_model(), make_clips()
    original = {key: value.clone() for key, value in model.state_dict().items()}
    settings = AdaptationSettings(minimum_margin=-math.inf, steps=4, learning_rate=1e-2, parameters="norm_head", batch_size=4)
    for group in PARAMETER_GROUPS:
        adapt_and_rescore_signer(model, clips, BANK, VOCABULARY, AdaptationSettings(minimum_margin=-math.inf, steps=4, learning_rate=1e-2,
                                                                                   parameters=group, batch_size=4))
        assert states_equal(model.state_dict(), original)
    result = adapt_and_rescore_signer(model, clips, BANK, VOCABULARY, settings)
    assert result["adaptation"]["updates"] == 2 * 4 and result["pseudo_labels"]   # two cross-fitting rounds
    assert states_equal(model.state_dict(), original) and not model.training

    import raabta_mvs.test_time_adaptation as module

    def broken_scoring(*arguments, **keywords):
        raise RuntimeError("scoring failed after the update")
    real_score = module.score_clips
    before = real_score(model, clips, BANK, torch.device("cpu"))
    monkeypatch.setattr(module, "score_clips", broken_scoring)
    with pytest.raises(RuntimeError):
        module.adapt_and_rescore_signer(model, clips, BANK, VOCABULARY, settings, before=before)
    assert states_equal(model.state_dict(), original)


def test_adaptation_is_deterministic_and_fits_its_pseudo_labels():
    clips = make_clips(16)
    settings = AdaptationSettings(minimum_margin=-math.inf, steps=40, learning_rate=3e-2, parameters="norm_head", batch_size=8)
    first = adapt_and_rescore_signer(make_model(), clips, BANK, VOCABULARY, settings)
    second = adapt_and_rescore_signer(make_model(), clips, BANK, VOCABULARY, settings)
    assert first["adaptation"]["parts"] == second["adaptation"]["parts"]
    assert [r["greedy_token_ids"] for r in first["after"]] == [r["greedy_token_ids"] for r in second["after"]]
    model = make_model()
    labels = choose_pseudo_labels(clips, score_clips(model, clips, BANK, torch.device("cpu")), VOCABULARY, -math.inf)
    losses = adapt_model(model, clips, labels, settings, torch.device("cpu"))["losses"]
    assert np.mean(losses[-5:]) < np.mean(losses[:5])


def test_pseudo_labels_need_the_margin_a_usable_input_and_a_feasible_target():
    clips = [SignerClip("ok", np.zeros((4, DIMENSION), np.float32)), SignerClip("low", np.zeros((4, DIMENSION), np.float32)),
             SignerClip("tier_c", np.zeros((4, DIMENSION), np.float32), usable_for_pseudo_label=False), SignerClip("failed", None, False),
             SignerClip("short", np.zeros((4, DIMENSION), np.float32)), SignerClip("unique", np.zeros((4, DIMENSION), np.float32))]
    scored = [{"failed_input": False, "best_gloss_sequence": ["A", "B"], "margin": 25.0, "output_length": 5},
              {"failed_input": False, "best_gloss_sequence": ["C"], "margin": 3.0, "output_length": 5},
              {"failed_input": False, "best_gloss_sequence": ["C"], "margin": 50.0, "output_length": 5},
              {"failed_input": True, "best_gloss_sequence": None, "margin": None, "output_length": 0},
              {"failed_input": False, "best_gloss_sequence": ["A", "A"], "margin": 50.0, "output_length": 2},   # needs 3 frames
              {"failed_input": False, "best_gloss_sequence": ["D"], "margin": math.inf, "output_length": 5}]
    chosen = choose_pseudo_labels(clips, scored, VOCABULARY, 20.0)
    assert chosen == [(0, VOCABULARY.encode(["A", "B"])), (5, VOCABULARY.encode(["D"]))]


def test_margin_skips_a_second_sentence_with_the_same_glosses():
    ranked = [{"sentence_id": "3", "gloss_sequence": ["D", "D"], "log_probability": -1.0, "ranking_score": -1.0},
              {"sentence_id": "4", "gloss_sequence": ["D", "D"], "log_probability": -1.0, "ranking_score": -1.0},
              {"sentence_id": "2", "gloss_sequence": ["C"], "log_probability": -7.5, "ranking_score": -7.5}]
    assert describe_ranking(ranked)["margin"] == pytest.approx(6.5)
    assert describe_ranking(ranked[:1])["margin"] == math.inf
    assert describe_ranking([dict(ranked[0], log_probability=-math.inf)])["best_sentence_id"] is None


def test_batched_scoring_matches_one_clip_at_a_time():
    model, clips = make_model(), make_clips(9) + [SignerClip("failed", None, False)]
    batched = score_clips(model, clips, BANK, torch.device("cpu"), batch_size=4)
    for clip, result in zip(clips, batched):
        alone = score_clips(model, [clip], BANK, torch.device("cpu"), batch_size=1)[0]
        assert alone["greedy_token_ids"] == result["greedy_token_ids"] and alone["best_sentence_id"] == result["best_sentence_id"]
        assert (alone["margin"] is None and result["margin"] is None) or alone["margin"] == pytest.approx(result["margin"], rel=1e-4, abs=1e-4)
    assert batched[-1]["failed_input"]


def test_no_confident_clip_means_no_update_and_the_same_scores():
    model, clips = make_model(), make_clips()
    result = adapt_and_rescore_signer(model, clips, BANK, VOCABULARY, AdaptationSettings(minimum_margin=1e12))
    assert result["adaptation"]["updates"] == 0 and result["after"] == result["before"]


def test_default_grid_is_unique_and_starts_mild():
    grid = build_default_grid()
    assert len({settings.name for settings in grid}) == len(grid)
    assert grid[0].parameters == "temporal_norm" and grid[0].steps == min(s.steps for s in grid) and grid[0].minimum_margin == max(s.minimum_margin for s in grid)
    assert AdaptationSettings.from_description(grid[5].describe()) == grid[5]


def tune_line(signer, setting, grid_index, wer, fold=0, partition="validation"):
    return {"fold": fold, "signer": signer, "partition": partition, "setting": setting, "grid_index": grid_index,
            "settings": {"name": setting}, "after": {"wer_greedy": wer}}


def test_choice_uses_the_mean_over_validation_signers_and_prefers_milder_ties():
    lines = [tune_line(1, "none", -1, 0.30), tune_line(6, "none", -1, 0.10),
             tune_line(1, "mild", 0, 0.24), tune_line(6, "mild", 0, 0.12),       # mean 0.18
             tune_line(1, "strong", 5, 0.20), tune_line(6, "strong", 5, 0.16),   # mean 0.18: tie, milder wins
             tune_line(1, "partial", 2, 0.01)]                                  # not run on every signer: ignored
    choice = script.choose_settings(lines)
    assert choice["chosen"] == "mild" and choice["incomplete_settings"] == ["partial"]
    assert choice["mean_validation_wer_without_adaptation"] == pytest.approx(0.20)
    worse = [tune_line(1, "none", -1, 0.1), tune_line(6, "none", -1, 0.1), tune_line(1, "bad", 0, 0.2), tune_line(6, "bad", 0, 0.1)]
    assert script.choose_settings(worse)["chosen"] == "none"
    with pytest.raises(ValueError):
        script.choose_settings(lines + [tune_line(9, "mild", 0, 0.0, partition="test")])


def test_measure_counts_failed_inputs_as_empty_and_reports_verified_only():
    rows = [{"clip_id": "a", "reference_glosses": ["A", "B"], "reference_sentence_id": "1", "annotated": True, "label_exclusion_reasons": []},
            {"clip_id": "b", "reference_glosses": ["C"], "reference_sentence_id": "2", "annotated": True, "label_exclusion_reasons": ["false"]}]
    scored = [{"greedy_token_ids": VOCABULARY.encode(["A", "B"]), "best_sentence_id": "1"},
              {"greedy_token_ids": [], "best_sentence_id": None}]
    result = script.measure(rows, scored, VOCABULARY, {"1": ["A", "B"], "2": ["C"]})
    assert result["wer_greedy"] == pytest.approx(1 / 3) and result["wer_bank_sentence"] == pytest.approx(1 / 3)
    assert result["sentence_accuracy"] == 0.5 and result["verified_clips"] == 1 and result["verified_wer_greedy"] == 0.0


def test_cross_fitting_never_scores_a_clip_with_a_model_taught_its_own_answer(monkeypatch):
    import raabta_mvs.test_time_adaptation as module
    model, clips = make_model(), make_clips(10)
    rounds, real_adapt, real_score = [], module.adapt_model, module.score_clips

    def recording_adapt(model, working, labels, *arguments, **keywords):
        rounds.append({"taught": {working[index].clip_id for index, _ in labels}})
        return real_adapt(model, working, labels, *arguments, **keywords)

    def recording_score(model, working, *arguments, **keywords):
        if rounds:
            rounds[-1]["scored"] = {clip.clip_id for clip in working}
        return real_score(model, working, *arguments, **keywords)
    monkeypatch.setattr(module, "adapt_model", recording_adapt)
    monkeypatch.setattr(module, "score_clips", recording_score)
    result = module.adapt_and_rescore_signer(model, clips, BANK, VOCABULARY, AdaptationSettings(minimum_margin=-math.inf, steps=2, batch_size=4))
    assert len(rounds) == 2 and all(r["taught"] and r["scored"] and not r["taught"] & r["scored"] for r in rounds)
    assert rounds[0]["scored"] | rounds[1]["scored"] == {clip.clip_id for clip in clips}
    assert set(result["adaptation"]["parts"]) == {"0", "1"}
    with pytest.raises(ValueError):
        module.adapt_and_rescore_signer(model, [SignerClip(c.clip_id, c.features) for c in clips], BANK, VOCABULARY, AdaptationSettings())


def test_no_match_rule_agrees_with_sentence_matching():
    model, clips = make_model(seed=3), make_clips(16, seed=3)
    clips[1].quality_tier, clips[2].normalization_reliable = "C", False
    scored = score_clips(model, clips, BANK, torch.device("cpu"))
    per_frame = sorted(r["best_log_probability"] / r["output_length"] for r in scored)
    margins = sorted(r["margin"] for r in scored if math.isfinite(r["margin"]))
    rules = [{}, {"minimum_best_log_probability_per_output_frame": per_frame[len(per_frame) // 2]},
             {"minimum_top_two_score_margin": margins[len(margins) // 2]}, {"maximum_normalized_greedy_edit_distance": 0.5}]
    for rule in rules:
        for clip, result in zip(clips, scored):
            features = torch.from_numpy(clip.features)[None]
            log_probabilities, lengths = model(features, torch.tensor([features.shape[1]]))
            expected = match_sentence(BANK, log_probabilities.detach(), int(lengths[0]), rule, clip.quality_tier, [], clip.normalization_reliable)
            assert rejection_reason(clip, result, rule) == expected["rejection_reason"]


def test_measure_applies_the_no_match_rule_as_an_empty_answer():
    rows = [{"clip_id": "a", "reference_glosses": ["A", "B"], "reference_sentence_id": "1"},
            {"clip_id": "b", "reference_glosses": ["C"], "reference_sentence_id": "2"}]
    clips = [SignerClip("a", np.zeros((3, DIMENSION), np.float32)), SignerClip("b", np.zeros((3, DIMENSION), np.float32), quality_tier="C")]
    scored = [{"failed_input": False, "greedy_token_ids": VOCABULARY.encode(["A", "B"]), "best_sentence_id": "1", "best_gloss_sequence": ["A", "B"],
               "best_log_probability": -1.0, "output_length": 5, "margin": 30.0, "normalized_greedy_edit_distance": 0.0},
              {"failed_input": False, "greedy_token_ids": VOCABULARY.encode(["C"]), "best_sentence_id": "2", "best_gloss_sequence": ["C"],
               "best_log_probability": -1.0, "output_length": 5, "margin": 30.0, "normalized_greedy_edit_distance": 0.0}]
    result = script.measure(rows, scored, VOCABULARY, {"1": ["A", "B"], "2": ["C"]}, clips, {})
    assert result["wer_bank_sentence"] == 0.0 and result["wer_bank_sentence_after_no_match_rule"] == pytest.approx(1 / 3)
    assert result["accepted_share"] == 0.5 and result["accepted_correct_share"] == 0.5


def test_take_numbers_split_the_clips_without_labels():
    assert [script.take_part({"repetition_id": take}, 0) for take in (1, 2, 3, 4)] == [0, 1, 0, 1]
    assert script.take_part(None, 3) == 1 and script.take_part({"repetition_id": None}, 2) == 0
