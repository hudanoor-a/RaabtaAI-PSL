"""3-fold signer split, label exclusion list, training checks and the new augmentations. SYNTHETIC data only."""

import json
from pathlib import Path

import numpy as np
import pytest

from raabta_mvs.data_augmentation import DEFAULT_AUGMENTATION, augment_sequence, build_skeleton_tree, create_augmentation_generator, jitter_bone_lengths
from raabta_mvs.dataset_splitting import (SplitError, check_explicit_folds, create_split_from_fold_file, load_split_manifest, select_fold,
                                          write_split_manifest)
from raabta_mvs.label_exclusions import LabelExclusionError, load_label_exclusions
from raabta_mvs.landmark_schema import JOINT_SELECTIONS
from raabta_mvs.pose_preprocessing import NormalizedSequence

REPOSITORY = Path(__file__).resolve().parents[2]
SELECTION = JOINT_SELECTIONS["compact_89_landmarks"]
PARTS = np.asarray(SELECTION.part_of_joint)
FOLD_FILE = REPOSITORY / "configs" / "psl_three_fold_signers.json"


def make_sequence(frames=50, seed=0):
    generator = np.random.default_rng(seed)
    positions = generator.normal(0, 0.5, size=(frames, len(PARTS), 2)).astype(np.float32)
    mask = np.ones((frames, len(PARTS)), dtype=bool)
    return NormalizedSequence(positions, mask, mask.copy(), np.ones((frames, 4), dtype=bool), np.ones((frames, 2), dtype=np.uint8), None,
                              np.arange(frames), True, SELECTION.name)


def test_three_fold_design_holds_every_signer_out_once_and_spreads_the_hard_signers():
    design = json.loads(FOLD_FILE.read_text(encoding="utf-8"))
    assert check_explicit_folds(design["folds"], list(range(1, 13))) == []
    for fold in design["folds"]:
        assert len(fold["train"]) == 8 and len(fold["validation"]) == 2 and len(fold["test"]) == 2
    hard_fold = [next(i for i, f in enumerate(design["folds"]) if s in f["validation"] + f["test"]) for s in (8, 9, 10)]
    assert sorted(hard_fold) == [0, 1, 2]
    bad = [dict(design["folds"][0]), *design["folds"][1:]]
    bad[0] = {"train": [2, 3, 4, 5, 7, 8, 10, 11], "validation": [1, 6], "test": [9, 3]}
    assert check_explicit_folds(bad, list(range(1, 13)))


def test_fold_file_builds_a_split_manifest_the_pipeline_loads(tmp_path):
    entries = [{"dataset_name": "psl", "clip_id": f"{s:02d}_{c:02d}_01", "signer_id": s, "sentence_id": str(c), "landmark_path": f"/p/{s}_{c}.npy"}
               for s in range(1, 13) for c in range(1, 4)]
    manifest = create_split_from_fold_file(entries, "psl", FOLD_FILE)
    write_split_manifest(manifest, tmp_path / "split.json")
    loaded = load_split_manifest(tmp_path / "split.json", entries)
    assert loaded["format_version"] == "mvs_split_manifest_v1" and loaded["protocol"] == "grouped_cross_validation"
    fold = select_fold(loaded, 2)
    assert fold["signers"]["validation"] == [3, 10] and fold["clip_counts"] == {"train": 24, "validation": 6, "test": 6}
    with pytest.raises(SplitError):
        create_split_from_fold_file([e for e in entries if e["signer_id"] != 12], "psl", FOLD_FILE)


def test_label_exclusion_list_matches_false_sentences_multi_repetition_and_long_clips():
    exclusions = load_label_exclusions("configs/psl_label_exclusions.csv")
    clip = lambda signer, sentence, frames=200, hands=0.9: {"clip_id": f"{signer:02d}_{sentence:02d}_01", "signer_id": signer, "sentence_id": str(sentence),
                                                            "frame_count": frames, "quality": {"any_hand_coverage": hands}}
    assert exclusions.reasons(clip(10, 56)) == ["professional_check_false"]
    assert exclusions.reasons(clip(10, 2, 691)) == ["multi_repetition_clip", "over_600_frames"]
    assert exclusions.reasons(clip(10, 30, 601)) == ["over_600_frames"] and not exclusions.is_excluded(clip(10, 30, 600))
    assert exclusions.is_excluded(clip(12, 62)) and not exclusions.is_excluded(clip(11, 62)) and not exclusions.is_excluded(clip(9, 56))
    assert exclusions.reasons(clip(8, 30, hands=0.42)) == ["missing_hands"] and not exclusions.is_excluded(clip(8, 30, hands=0.42), training=True)
    assert exclusions.reasons(clip(10, 56, hands=0.1), training=True) == ["professional_check_false"]
    with pytest.raises(LabelExclusionError, match="frame_count"):
        exclusions.is_excluded({"clip_id": "10_30_01", "signer_id": 10, "sentence_id": "30"})
    unknown_hands = {"clip_id": "08_30_01", "signer_id": 8, "sentence_id": "30", "frame_count": 200}
    assert not exclusions.is_excluded(unknown_hands)   # no quality data: kept, not an error


def test_bone_length_jitter_keeps_the_torso_and_moves_children_with_their_parent():
    sequence = make_sequence()
    tree = build_skeleton_tree(PARTS, SELECTION.bone_edges)
    order, parent, group = tree
    assert sorted(order) == list(range(len(PARTS)))
    assert group[12] == 0 and group[13] == 1 and group[15] == 1                      # right shoulder fixed; left arm scaled
    left_hand_wrist = int(np.flatnonzero(PARTS == 1)[0])
    assert parent[left_hand_wrist] == 15 and group[left_hand_wrist] == 0              # the hand hangs from the pose wrist
    assert np.allclose(jitter_bone_lengths(sequence.positions, sequence.joint_mask, tree, np.ones(len(PARTS))), sequence.positions)
    factors = np.ones(len(PARTS))
    factors[13] = 2.0                                                                 # left upper arm twice as long
    moved = jitter_bone_lengths(sequence.positions, sequence.joint_mask, tree, factors)
    p = sequence.positions
    assert np.allclose(moved[:, 13] - moved[:, 11], 2 * (p[:, 13] - p[:, 11]), atol=1e-5)
    shift = moved[:, 13] - p[:, 13]
    for joint in (15, left_hand_wrist, left_hand_wrist + 8):                          # forearm and hand only translate
        assert np.allclose(moved[:, joint] - p[:, joint], shift, atol=1e-5)
    assert np.allclose(moved[:, [11, 12, 23, 24]], p[:, [11, 12, 23, 24]])
    settings = dict(DEFAULT_AUGMENTATION, bone_length_jitter={"probability": 1.0, "part_scale_maximum": 0.12, "per_bone_standard_deviation": 0.03})
    augmented, applied = augment_sequence(sequence, settings, create_augmentation_generator(1, 0, 0), PARTS, 1, SELECTION.bone_edges)
    assert "bone_length_jitter" in applied and augmented.positions.shape == p.shape and np.isfinite(augmented.positions).all()


def test_hand_segment_dropout_and_wide_speed_change_only_what_they_should():
    sequence = make_sequence(frames=60)
    settings = dict(DEFAULT_AUGMENTATION, spatial_scale={"probability": 0.0, "minimum": 1, "maximum": 1},
                    rotation={"probability": 0.0, "maximum_degrees": 0}, spatial_translation={"probability": 0.0, "maximum_in_shoulder_widths": 0},
                    coordinate_noise={"probability": 0.0, "standard_deviation_in_shoulder_widths": 0}, face_modality_dropout={"probability": 0.0},
                    short_hand_dropout={"probability": 0.0, "maximum_gap_in_frames": 2}, temporal_speed=dict(DEFAULT_AUGMENTATION["temporal_speed"], probability=0.0),
                    hand_segment_dropout={"probability": 1.0, "maximum_segments": 2, "maximum_segment_fraction": 0.4, "whole_clip_probability": 0.0})
    augmented, applied = augment_sequence(sequence, settings, create_augmentation_generator(3, 1, 7), PARTS, 1)
    hands = (PARTS == 1) | (PARTS == 2)
    dropped = ~augmented.joint_mask
    assert applied == ["hand_segment_dropout"] and dropped.any() and not dropped[:, ~hands].any()
    assert dropped.sum(0).max() <= 2 * int(0.4 * 60) and np.all(augmented.positions[dropped] == 0)
    assert np.array_equal(augmented.positions[~dropped], sequence.positions[~dropped])
    whole = dict(settings, hand_segment_dropout=dict(settings["hand_segment_dropout"], whole_clip_probability=1.0))
    augmented, _ = augment_sequence(sequence, whole, create_augmentation_generator(3, 1, 7), PARTS, 1)
    assert (~augmented.joint_mask).sum() == 60 * 21
    left = dict(whole, hand_segment_dropout=dict(whole["hand_segment_dropout"], left_hand_share=1.0))
    for clip_index in range(5):                                                       # left_hand_share 1: always the left hand
        dropped = ~augment_sequence(sequence, left, create_augmentation_generator(3, 1, clip_index), PARTS, 1)[0].joint_mask
        assert dropped[:, PARTS == 1].all() and not dropped[:, PARTS == 2].any()
    slow = dict(settings, hand_segment_dropout={"probability": 0.0},
                temporal_speed={"probability": 1.0, "minimum": 0.6, "maximum": 0.6, "distribution": "log_uniform", "maximum_output_frames": 80})
    stretched, applied = augment_sequence(sequence, slow, create_augmentation_generator(0, 0, 0), PARTS, 1)
    assert applied == ["temporal_speed"] and stretched.frame_count == 80                     # 60 / 0.6 = 100, capped at 80
    fast = dict(slow, temporal_speed=dict(slow["temporal_speed"], minimum=1.6, maximum=1.6))
    assert augment_sequence(sequence, fast, create_augmentation_generator(0, 0, 0), PARTS, 1)[0].frame_count == 38


def test_training_applies_the_exclusion_list_checks_signers_and_writes_a_sealed_test_log(tmp_path):
    pytest.importorskip("torch")
    from raabta_mvs.annotation_loading import build_sentence_bank, load_annotations, save_sentence_bank
    from raabta_mvs.configuration import load_training_configuration
    from raabta_mvs.dataset_manifest import build_manifest_entries, write_manifest
    from raabta_mvs.dataset_splitting import create_split_manifest
    from raabta_mvs.experiment_pipeline import ExperimentDataError, check_disjoint_signers
    from raabta_mvs.pose_loading import discover_pose_clips
    from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset

    sentences = build_synthetic_sentences(sentence_count=3, gloss_count=5, seed=1)
    write_synthetic_pose_dataset(tmp_path / "poses", "psl", [1, 2, 3, 4], sentences, gloss_count=5, repetitions=2, seed=2, legacy_flat=True)
    annotations = load_annotations([write_synthetic_annotations(tmp_path / "annotations.csv", "psl", sentences)], "psl")
    save_sentence_bank(build_sentence_bank(annotations), tmp_path / "bank.jsonl")
    records, _ = discover_pose_clips([tmp_path / "poses"], "psl", "previous")
    entries = build_manifest_entries(records, annotations)
    split = create_split_manifest(entries, "psl", "signer_independent", seed=5)
    signers = split["folds"][0]["signers"]
    train_signer, test_signer = signers["train"][0], signers["test"][0]
    write_manifest(entries, tmp_path / "manifest.jsonl")
    write_split_manifest(split, tmp_path / "split.json")
    (tmp_path / "exclusions.csv").write_text("signer_id,sentence_id,clip_id,minimum_frame_count,reason\n"
                                             f"{train_signer},1,,,wrong_label\n{test_signer},2,,,wrong_label\n", encoding="utf-8")
    expected_excluded = sum(e["signer_id"] == train_signer and e["sentence_id"] == "1" for e in entries)

    with pytest.raises(ExperimentDataError, match="signer leakage"):
        check_disjoint_signers({"train": [{"signer_id": 1}], "test": [{"signer_id": 1}]}, {"signers": {"train": [1], "test": [1]}})
    import sys
    sys.path.insert(0, str(REPOSITORY / "scripts"))
    from psl_baseline_inputs import link_prepared_cache
    from run_psl_fold import run_fold
    from raabta_mvs.dataset import PreparedSequenceStore
    from raabta_mvs.feature_extraction import build_feature_schema

    defaults = load_training_configuration(REPOSITORY / "configs" / "mvs_training_folds.yaml")
    schema = build_feature_schema("mvs_core")
    store_settings = dict(defaults["preprocessing"], joint_selection=schema.joint_selection, coordinate_dimensions=schema.coordinate_dimensions)
    team = PreparedSequenceStore(store_settings, tmp_path / "team" / "cache", schema.use_recovered_hands)   # an earlier prep output
    for entry in entries[:5]:
        team.prepare(entry)
    ours = PreparedSequenceStore(store_settings, tmp_path / "runs" / "cache", schema.use_recovered_hands)
    report = link_prepared_cache(ours, entries, input_root=tmp_path / "team")
    assert report["linked"] == 5 and report["matching_keys"] == 5
    fold_result = run_fold(0, str(REPOSITORY / "configs" / "mvs_training_folds.yaml"), str(tmp_path / "manifest.jsonl"), str(tmp_path / "split.json"),
                       str(tmp_path / "bank.jsonl"), str(tmp_path / "exclusions.csv"), str(tmp_path / "runs"), str(tmp_path / "published"), [
        "data.batch_size=4", "data.validation_batch_size=4", "data.num_workers=0", "training.maximum_epochs=3", "training.device=cpu",
        "training.validation_every_n_epochs=2", "training.sealed_test_every_n_epochs=1", "training.session_deadline_minutes=null",
        "model.spatial_encoder=linear_projection", "model.projection_dimension=16", "model.temporal_channels=16", "model.lstm_hidden_dimension=8",
        "decoding.bank_matcher.enabled=true"], device="cpu")
    experiment = tmp_path / "runs" / "PSL_STJA_FOLD0"
    summary = json.loads((experiment / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["label_exclusions"]["training_clips_excluded"] == expected_excluded > 0
    assert summary["exclusions"]["train"]["excluded:label_exclusion_list"] == expected_excluded
    assert summary["label_exclusions"]["flagged_evaluation_clips"]["test"] > 0
    history = [json.loads(line) for line in (experiment / "logs" / "training_history.jsonl").read_text(encoding="utf-8").splitlines()]
    sealed = [json.loads(line) for line in (experiment / "logs" / "sealed_test_history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(history) == 3 and [row["epoch"] for row in sealed] == [2, 3] and "sealed_test_wer" not in history[1]
    assert history[0]["validation_wer"] is None and history[1]["validation_wer"] is not None   # validation every 2nd epoch and the last
    assert set(json.loads(history[-1]["validation_wer_by_signer"])) == {str(s) for s in signers["validation"]}
    assert set(json.loads(sealed[-1]["sealed_test_wer_by_signer"])) == {str(test_signer)} and sealed[-1]["sealed_test_wer_verified"] is not None
    for plot in ("loss", "wer", "validation_wer_by_signer", "sealed_test_wer"):
        assert (experiment / "plots" / f"{plot}.png").is_file()
    fold = fold_result
    assert (tmp_path / "published" / "fold0_summary.json").is_file() and (tmp_path / "published" / "fold0_plots" / "sealed_test_wer.png").is_file()
    assert fold["test"]["verified_clips"] < fold["test"]["clips"] and fold["validation"]["verified_clips"] == fold["validation"]["clips"]
    assert fold["validation"]["wer_beam"] is not None and fold["test"]["wer_beam"] is not None
    assert fold["selection_bias"]["sealed_test_wer_at_best_epoch"] is not None
    # bank matcher: templates from the fold's training clips next to best.pt, tuned on validation, test scored with them
    from raabta_mvs.bank_matcher import HandShapeTemplates
    templates = HandShapeTemplates.load(experiment / "checkpoints" / "bank_matcher_templates.npz")
    assert set(templates.signer_ids) <= set(signers["train"]) and templates.settings["enabled"]
    assert fold["test"]["bank_matcher"]["bank_plus_matcher_wer"] is not None and (experiment / "evaluation" / "validation" / "bank_matcher_tuning.json").is_file()
    from compare_test_time_speeds import compare
    report = compare(experiment / "checkpoints" / "best.pt", str(tmp_path / "manifest.jsonl"), str(tmp_path / "split.json"), "validation",
                     None, {}, "cpu", limit=3)
    assert set(report) >= {"speed_1.0", "average_0.75_1_1.33", "confident_0.5_to_2"} and all(v["all"] is not None for v in report.values())
    assert (experiment / "evaluation" / "fold_summary.json").is_file() and (experiment / "evaluation" / "plots" / "final_wer_by_signer.png").is_file()


def test_test_time_speeds_change_length_and_combine_without_labels():
    torch = pytest.importorskip("torch")
    from raabta_mvs.evaluation import change_speed, combine_speed_outputs
    sequence = make_sequence(frames=60)
    assert change_speed(sequence, 0.5).frame_count == 120 and change_speed(sequence, 2.0).frame_count == 30
    assert change_speed(sequence, 1.0) is sequence
    base = torch.log_softmax(torch.randn(20, 6, generator=torch.Generator().manual_seed(0)), dim=-1)
    same, length = combine_speed_outputs([(0.75, base, 20), (1.0, base, 20), (1.33, base, 20)], "average")
    assert length == 20 and torch.allclose(same, base, atol=1e-5)
    stretched = torch.nn.functional.interpolate(base.exp().T[None], size=27, mode="linear", align_corners=True)[0].T.log()
    mixed, length = combine_speed_outputs([(0.75, stretched, 27), (1.0, base, 20)], "average")
    assert length == 20 and mixed.shape == (20, 6) and torch.allclose(mixed.exp().sum(-1), torch.ones(20), atol=1e-4)
    peaked = torch.log_softmax(base * 10, dim=-1)
    assert combine_speed_outputs([(1.0, base, 20), (2.0, peaked, 20)], "most_confident")[0] is peaked
    with pytest.raises(ValueError):
        combine_speed_outputs([(1.0, base, 20), (2.0, base, 20)], "median")


def test_rest_trimming_cuts_only_the_hands_down_edges():
    from raabta_mvs.temporal_resampling import trim_rest_frames
    sequence = make_sequence(frames=60)
    body = np.flatnonzero(PARTS == 0)
    sequence.positions[:, body[[11, 12]], 1] = 0.0                       # shoulders
    sequence.positions[:, body[[23, 24]], 1] = 1.6                       # hips: mid torso at 0.8
    sequence.positions[:, body[[15, 16]], 1] = 1.4                       # wrists down (rest)
    sequence.part_mask[:, 1:3] = False
    sequence.positions[12:50, body[16], 1] = 0.2                         # right wrist raised: signing in frames 12..49
    settings = {"enabled": True, "margin_frames": 4, "raised_level_in_shoulder_widths": 0.75, "maximum_trimmed_fraction": 0.5}
    trimmed, note = trim_rest_frames(sequence, settings)
    assert trimmed.frame_count == 46 and list(trimmed.source_frame_indices[[0, -1]]) == [8, 53] and "trimmed" in note
    assert trim_rest_frames(sequence, dict(settings, enabled=False))[0] is sequence
    assert trim_rest_frames(sequence, dict(settings, maximum_trimmed_fraction=0.1))[0] is sequence     # would cut too much: untouched
    sequence.part_mask[30, 2] = True                                     # a detected hand alone also counts as signing
    sequence.positions[12:50, body[16], 1] = 1.4
    assert trim_rest_frames(sequence, dict(settings, maximum_trimmed_fraction=0.99))[0].frame_count == 9
