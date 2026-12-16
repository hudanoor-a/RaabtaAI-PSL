"""Landmark schema, pose reading (both layouts), annotations, vocabulary, manifest and signer-independent splits.
All data here is SYNTHETIC (tests only)."""

import json

import numpy as np
import pytest

from raabta_mvs.annotation_loading import AnnotationError, build_sentence_bank, load_annotations
from raabta_mvs.dataset_manifest import build_manifest_entries, check_extraction_version_consistency
from raabta_mvs.dataset_splitting import SplitError, check_split_leakage, create_split_manifest, decide_partition_sizes
from raabta_mvs.landmark_schema import (COMPONENTS, JOINT_SELECTIONS, RAW_JOINT_COUNT, RAW_VALUES_PER_FRAME, list_joint_names)
from raabta_mvs.pose_loading import PoseDataError, discover_pose_clips, read_pose_clip
from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset
from raabta_mvs.vocabulary import BLANK_INDEX, GlossVocabulary, VocabularyError, build_vocabulary, measure_out_of_vocabulary


def test_raw_schema_offsets_match_the_extraction_storage_order():
    assert [(c.name, c.first_value, c.value_count, c.first_joint) for c in COMPONENTS] == [
        ("body", 0, 132, 0), ("left_hand", 132, 63, 33), ("right_hand", 195, 63, 54), ("face", 258, 1404, 75)]
    assert RAW_VALUES_PER_FRAME == 1662 and RAW_JOINT_COUNT == 543 and len(list_joint_names()) == 543


def test_compact_selection_has_89_joints_in_part_order():
    selection = JOINT_SELECTIONS["compact_89_landmarks"]
    parts = np.asarray(selection.part_of_joint)
    assert selection.joint_count == 89 and [int((parts == p).sum()) for p in range(4)] == [27, 21, 21, 20]
    assert selection.joint_indices[27] == 33 and selection.joint_indices[48] == 54     # first left / right hand joint (wrists)
    assert all(parts[a] == parts[b] for a, b in selection.bone_edges) and not any(parts[a] == 3 for a, _ in selection.bone_edges)


@pytest.fixture()
def synthetic_roots(tmp_path):
    sentences = build_synthetic_sentences(3, 5, seed=0)
    write_synthetic_pose_dataset(tmp_path / "improved", "psl", [1, 2, 3, 4], sentences, 5, seed=1)
    write_synthetic_pose_dataset(tmp_path / "previous", "psl", [1, 2], sentences, 5, seed=2, legacy_flat=True)
    annotations = write_synthetic_annotations(tmp_path / "annotations.csv", "psl", sentences)
    return tmp_path, sentences, annotations


def test_both_layouts_are_read_and_identified(synthetic_roots):
    root, _, _ = synthetic_roots
    improved, problems = discover_pose_clips([root / "improved"], "psl", "improved")
    previous, previous_problems = discover_pose_clips([root / "previous"], "psl", "previous")
    assert not problems and not previous_problems and len(improved) == 12 and len(previous) == 6
    assert {r.layout for r in improved} == {"raabta_clip_folder"} and {r.layout for r in previous} == {"flat_npy"}
    clip = read_pose_clip(improved[0])
    assert clip.landmarks.dtype == np.float32 and clip.part_mask.shape == (clip.frame_count, 4) and clip.masks_inferred
    assert not clip.hand_source_inferred and clip.frame_size is not None
    legacy = read_pose_clip(previous[0])
    assert legacy.hand_source_inferred and legacy.frame_size is None and "hand_source inferred" in legacy.notes[0]


def test_masks_exclude_low_visibility_and_non_finite_values(tmp_path):
    raw = np.zeros((5, 1662), dtype=np.float32)
    raw[:, :132] = np.tile(np.array([0.5, 0.5, 0, 0.9], dtype=np.float32), 33)
    raw[:, 3 + 4 * 25] = 0.1                       # knee visibility below threshold
    raw[2, 0] = np.nan
    (tmp_path / "01_01.npy").write_bytes(b"")
    np.save(tmp_path / "01_01.npy", raw)
    records, _ = discover_pose_clips([tmp_path], "psl", "previous")
    clip = read_pose_clip(records[0])
    assert clip.part_mask[:, 0].all() and not clip.part_mask[:, 1:].any()
    assert not clip.joint_mask[:, 25].any() and clip.joint_mask[0, 0] and not clip.joint_mask[2, 0]
    assert clip.landmarks[2, 0] == 0 and "non-finite" in clip.notes[0]


def test_incompatible_arrays_and_duplicates_are_reported(tmp_path):
    np.save(tmp_path / "01_01.npy", np.zeros((4, 100), dtype=np.float32))
    records, _ = discover_pose_clips([tmp_path], "psl", "previous")
    with pytest.raises(PoseDataError, match="not compatible"):
        read_pose_clip(records[0])
    (tmp_path / "copy").mkdir()
    np.save(tmp_path / "copy" / "01_01.npy", np.zeros((4, 1662), dtype=np.float32))
    _, problems = discover_pose_clips([tmp_path], "psl", "previous")
    assert any(problem.startswith("duplicate clip identity") for problem in problems)


def test_failed_extraction_clips_stay_in_the_inventory(tmp_path):
    folder = tmp_path / "psl"
    folder.mkdir()
    (folder / "clip_reports.jsonl").write_text(json.dumps({"clip_identifier": "05_02", "signer_number": 5, "sentence_number": 2,
                                                           "status": "extraction_error", "error": "corrupt video"}) + "\n")
    np.save(tmp_path / "01_01.npy", np.zeros((4, 1662), dtype=np.float32))
    records, _ = discover_pose_clips([tmp_path], "psl", "improved")
    failed = [record for record in records if record.status == "extraction_failed"]
    assert len(failed) == 1 and failed[0].failure_reason == "corrupt video" and failed[0].clip_id == "05_02"


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_annotation_validation_lists_every_problem(tmp_path):
    path = tmp_path / "bad.jsonl"
    write_rows(path, [{"sentence_id": "1", "gloss_sequence": ["A", "B"], "urdu_text": "ایک"},
                      {"sentence_id": "1", "gloss_sequence": ["A", "C"], "urdu_text": "ایک"},      # conflicting duplicate
                      {"sentence_id": "2", "gloss_sequence": [], "urdu_text": "دو"},               # empty
                      {"sentence_id": "3", "gloss_sequence": ["BAD TOKEN"], "urdu_text": "تین"},   # invalid token
                      {"sentence_id": "4", "gloss_sequence": ["D"]},                               # missing Urdu
                      {"gloss_sequence": ["E"], "urdu_text": "پانچ"},                              # missing sentence id
                      {"sentence_id": "6", "gloss_sequence": ["F"], "urdu_text": "�"}])        # encoding damage
    with pytest.raises(AnnotationError) as error:
        load_annotations([path], "psl")
    message = str(error.value)
    for expected in ("conflicting gloss sequence", "empty gloss_sequence", "invalid gloss token", "has no urdu_text", "missing sentence_id",
                     "U+FFFD"):
        assert expected in message
    bad_bytes = tmp_path / "latin.csv"
    bad_bytes.write_bytes("sentence_id,gloss_sequence,urdu_text\n1,A,\xe9\n".encode("latin-1"))
    with pytest.raises(AnnotationError, match="not valid UTF-8"):
        load_annotations([bad_bytes], "psl")


def test_clip_override_takes_precedence_and_variants_need_a_default(tmp_path):
    path = tmp_path / "annotations.jsonl"
    write_rows(path, [{"sentence_id": "01", "gloss_sequence": ["A", "B"], "urdu_text": "جملہ"},
                      {"sentence_id": "01", "variant_id": "v2", "gloss_sequence": ["B", "A"], "urdu_text": "جملہ"},
                      {"clip_id": "03_01", "gloss_sequence": ["A", "X", "B"]}])
    annotations = load_annotations([path], "psl")
    assert annotations.resolve_clip_target("03_01", "1") == (("A", "X", "B"), "جملہ", "clip_override")
    with pytest.raises(KeyError, match="is_training_default"):
        annotations.resolve_clip_target("04_01", "1")
    assert len(build_sentence_bank(annotations)) == 2 and build_sentence_bank(annotations, allowed_sentence_ids=set()) == []


def test_vocabulary_reserves_blank_zero_and_refuses_unknown_glosses(tmp_path):
    vocabulary = build_vocabulary("psl", [["B", "A"], ["C"]])
    assert BLANK_INDEX == 0 and vocabulary.encode(["A", "C"]) == [1, 3] and vocabulary.decode([0, 1, 3]) == ["A", "C"]
    with pytest.raises(VocabularyError):
        vocabulary.encode(["Z"])
    vocabulary.save(tmp_path / "vocabulary.json")
    assert GlossVocabulary.load(tmp_path / "vocabulary.json").identity == vocabulary.identity
    assert measure_out_of_vocabulary(vocabulary, [["A", "Z"]])["out_of_vocabulary_rate"] == 0.5


def manifest_entries(root, annotations_file):
    records, _ = discover_pose_clips([root / "improved"], "psl", "improved")
    return build_manifest_entries(records, load_annotations([annotations_file], "psl"))


def test_manifest_joins_annotations_and_computes_tiers(synthetic_roots):
    root, sentences, annotations = synthetic_roots
    entries = manifest_entries(root, annotations)
    assert all(entry["annotation_status"] == "verified" and entry["quality_tier"] in "ABC" for entry in entries)
    assert entries[0]["gloss_sequence"] == sentences[entries[0]["sentence_id"]]
    mixed = entries + [dict(entries[0], clip_id="x", extraction_label="previous", layout="flat_npy")]
    with pytest.raises(ValueError, match="mixes extraction versions"):
        check_extraction_version_consistency(mixed, allow_mixed=False)


def test_signer_independent_split_is_deterministic_and_leak_free(synthetic_roots):
    root, _, annotations = synthetic_roots
    entries = manifest_entries(root, annotations)
    first = create_split_manifest(entries, "psl", "signer_independent", seed=3)
    assert first == create_split_manifest(entries, "psl", "signer_independent", seed=3)
    fold = first["folds"][0]
    signers = [set(fold["signers"][p]) for p in ("train", "validation", "test")]
    assert not (signers[0] & signers[1]) and not (signers[0] & signers[2]) and not (signers[1] & signers[2])
    leaked = dict(fold, signers=dict(fold["signers"], test=fold["signers"]["test"] + fold["signers"]["train"][:1]))
    with pytest.raises(SplitError, match="leakage"):
        check_split_leakage(leaked, entries, "signer_independent")
    assert decide_partition_sizes(12) == (7, 2, 3) and decide_partition_sizes(10) == (6, 2, 2)


def test_cross_validation_puts_every_signer_in_test_once(synthetic_roots):
    root, _, annotations = synthetic_roots
    entries = manifest_entries(root, annotations)
    manifest = create_split_manifest(entries, "psl", "grouped_cross_validation", seed=1, fold_count=4, validation_signers=1)
    tested = [signer for fold in manifest["folds"] for signer in fold["signers"]["test"]]
    assert sorted(tested) == [1, 2, 3, 4]


def test_unseen_sentence_protocol_holds_sentences_out_of_training(synthetic_roots):
    root, _, annotations = synthetic_roots
    entries = manifest_entries(root, annotations)
    fold = create_split_manifest(entries, "psl", "unseen_sentence", seed=2, held_out_sentence_fraction=0.34)["folds"][0]
    by_id = {entry["clip_id"]: entry for entry in entries}
    held = set(fold["held_out_sentences"])
    assert held and all(by_id[c]["sentence_id"] in held for c in fold["clips"]["test"])
    assert not any(by_id[c]["sentence_id"] in held for c in fold["clips"]["train"] + fold["clips"]["validation"])


def test_preload_and_persistent_workers_keep_epoch_augmentation(synthetic_roots):
    torch = pytest.importorskip("torch")
    from raabta_mvs.configuration import load_training_configuration
    from raabta_mvs.dataset import MVSDataset, PreparedSequenceStore
    from raabta_mvs.experiment_pipeline import build_data_loader
    from raabta_mvs.feature_extraction import build_feature_schema

    root, _, _ = synthetic_roots
    clips, _ = discover_pose_clips([root / "previous"], "psl", "previous")
    config = load_training_configuration(None, ["data.persistent_workers=true", "data.num_workers=1",
                                                 "augmentation.coordinate_noise.probability=1"])
    store = PreparedSequenceStore(config["preprocessing"], root / "cache", keep_in_memory=True)
    entry = clips[0].to_dictionary()
    seq, _ = store.prepare(entry)
    assert store.prepare(entry)[0] is seq
    entry["prepared_frames"] = seq.frame_count
    dataset = MVSDataset([entry], store, build_feature_schema("mvs_core"), None, None, config["augmentation"], 7)
    loader, sampler = build_data_loader(dataset, 1, True, config, torch.device("cpu"))
    outputs = []
    for epoch in (0, 1, 0):
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        actual = next(iter(loader))["features"][0].numpy()
        np.testing.assert_array_equal(actual, dataset[0]["features"])
        outputs.append(actual)
    assert not np.array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(outputs[0], outputs[2])
