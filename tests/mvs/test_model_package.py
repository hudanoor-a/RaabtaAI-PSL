"""Model package: build, zip, load, translate from an array, and the defaults (package no-match rule on, bank
matcher off). A plain checkpoint keeps its old behaviour. All data here is SYNTHETIC (tests only)."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))

from raabta_mvs.annotation_loading import build_sentence_bank, load_annotations, save_sentence_bank  # noqa: E402
from raabta_mvs.configuration import load_training_configuration  # noqa: E402
from raabta_mvs.dataset_manifest import build_manifest_entries  # noqa: E402
from raabta_mvs.dataset_splitting import create_split_manifest, write_split_manifest  # noqa: E402
from raabta_mvs.dataset_manifest import write_manifest  # noqa: E402
from raabta_mvs.experiment_pipeline import run_experiment  # noqa: E402
from raabta_mvs.inference import run_inference  # noqa: E402
from raabta_mvs.model_package import (ModelPackageError, SignLanguageTranslator, build_model_package, is_model_package,  # noqa: E402
                                      load_model_package, zip_model_package)
from raabta_mvs.pose_loading import discover_pose_clips, pose_clip_from_array, read_pose_file  # noqa: E402
from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset  # noqa: E402

RULE = {"thresholds_calibrated": True, "design": "frame | balanced+unknown", "use_with_bank_matcher": False,
        "minimum_best_log_probability_per_output_frame": -1e9, "minimum_top_two_score_margin": None,
        "maximum_normalized_greedy_edit_distance": None}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("package")
    sentences = build_synthetic_sentences(sentence_count=4, gloss_count=6, seed=1)
    write_synthetic_pose_dataset(folder / "poses", "psl", [1, 2, 3, 4], sentences, gloss_count=6, repetitions=2, seed=2, legacy_flat=True)
    annotations = load_annotations([write_synthetic_annotations(folder / "annotations.csv", "psl", sentences)], "psl")
    bank_file = folder / "bank.jsonl"
    save_sentence_bank(build_sentence_bank(annotations), bank_file)
    records, problems = discover_pose_clips([folder / "poses"], "psl", "previous")
    assert not problems
    entries = build_manifest_entries(records, annotations)
    manifest_file, split_file = folder / "manifest.jsonl", folder / "split.json"
    write_manifest(entries, manifest_file)
    write_split_manifest(create_split_manifest(entries, "psl", "signer_independent", seed=5), split_file)
    configuration = load_training_configuration(REPOSITORY / "configs" / "mvs_training.yaml", [
        f"data.manifest_path={manifest_file.as_posix()}", f"data.split_manifest_path={split_file.as_posix()}",
        f"data.sentence_bank_path={bank_file.as_posix()}", f"data.cache_folder={(folder / 'cache').as_posix()}",
        f"experiment.output_root={(folder / 'runs').as_posix()}", "experiment.name=PACKAGE_CHECK", "experiment.smoke_test=true",
        "data.batch_size=4", "data.validation_batch_size=4", "data.num_workers=0", "training.maximum_epochs=2", "training.device=cpu",
        "model.spatial_encoder=linear_projection", "model.projection_dimension=16", "model.temporal_channels=16",
        "model.lstm_hidden_dimension=8", "data.training_wer_subset_size=0"])
    run_experiment(configuration)
    run = folder / "runs" / "PACKAGE_CHECK"
    rule_file = folder / "rule.json"
    rule_file.write_text(json.dumps(RULE), encoding="utf-8")
    package = build_model_package(run / "checkpoints" / "best.pt", folder / "Model-Package", "test-v1", rule_file,
                                  run / "resolved_config.yaml", expected_frames_per_second=30, readme_text="# test\n")
    clip = Path(entries[0]["landmark_path"])
    return {"folder": folder, "run": run, "package": package, "rule": rule_file, "clip": clip,
            "zip": zip_model_package(package, folder / "Model-Package.zip")}


def test_package_holds_the_hand_off_files_and_opens_from_a_zip(trained):
    names = {path.name for path in trained["package"].iterdir()}
    assert {"best.pt", "model_package.json", "rejection_calibration_stable.json", "resolved_config.yaml", "normalization_statistics.json",
            "vocabulary.json", "sentence_bank.jsonl", "feature_schema.json", "README.md"} <= names
    assert is_model_package(trained["package"]) and is_model_package(trained["zip"])
    assert not is_model_package(trained["run"] / "checkpoints" / "best.pt")
    package = load_model_package(trained["zip"])
    assert package.checkpoint_path.name == "best.pt" and package.bank_matcher_templates is None
    assert package.rejection_calibration_file.name == "rejection_calibration_stable.json"


def test_package_defaults_and_old_checkpoint_behaviour(trained):
    old = run_inference(trained["run"] / "checkpoints" / "best.pt", pose_file=trained["clip"])
    assert old["status"] in ("accepted", "rejected") and old["rejection_thresholds_calibrated"] is False
    packaged = run_inference(trained["package"], pose_file=trained["clip"])
    assert packaged["rejection_thresholds_calibrated"] is True and "bank_matcher" not in packaged
    explicit = run_inference(trained["run"] / "checkpoints" / "best.pt", pose_file=trained["clip"], rejection_calibration_file=trained["rule"],
                             bank_matcher_templates=None)
    for key in ("status", "predicted_glosses", "sentence_id", "rejection_reason"):
        assert packaged[key] == explicit[key]
    assert packaged["answer"]["no_match"] == (packaged["status"] != "accepted") and packaged["answer"]["model_version"] == "test-v1"


def test_translator_matches_file_inference_and_handles_bad_input(trained):
    translator = SignLanguageTranslator(trained["zip"])
    landmarks = np.load(trained["clip"])
    answer = translator.translate_landmarks(landmarks.tolist(), include_details=True)
    reference = run_inference(trained["package"], pose_file=trained["clip"])
    assert answer["glosses"] == reference["predicted_glosses"] and answer["sentence_id"] == reference["sentence_id"]
    assert answer["no_match"] == (reference["status"] != "accepted")
    assert answer["confidence"] is None or 0.0 <= answer["confidence"] <= 1.0
    assert len(translator.sentences()) == 4
    slow = translator.translate_landmarks(landmarks[::2], frames_per_second=15)
    assert any("changed to 30 fps" in warning for warning in slow["quality_warnings"])
    bad = translator.translate_landmarks(np.zeros((10, 1500)))
    assert bad["no_match"] and bad["no_match_reason"] == "invalid_input" and bad["message_urdu"]


def test_array_clip_reads_like_a_flat_file(trained):
    landmarks = np.load(trained["clip"])
    from_file = read_pose_file(trained["clip"])
    from_array = pose_clip_from_array(landmarks)
    assert np.array_equal(from_file.landmarks, from_array.landmarks)
    assert np.array_equal(from_file.joint_mask, from_array.joint_mask) and np.array_equal(from_file.hand_source, from_array.hand_source)


def test_changed_checkpoint_is_refused(trained, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(trained["package"], copy)
    with (copy / "best.pt").open("ab") as handle:
        handle.write(b"0")
    with pytest.raises(ModelPackageError):
        load_model_package(copy)


def test_demo_uses_the_package_rule_and_no_matcher(trained, monkeypatch):
    import run_demo
    seen = {}
    monkeypatch.setattr(run_demo, "launch_demo", lambda *arguments, **keywords: seen.update(keywords, arguments=arguments))
    run_demo.main(["--model-package", str(trained["zip"])])
    assert seen["bank_matcher_templates"] is None
    assert seen["arguments"][1].endswith("rejection_calibration_stable.json")


def test_http_server_answers(trained):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import serve_api
    client = TestClient(serve_api.create_app(str(trained["zip"])))
    assert client.get("/health").json()["sentences"] == 4
    answer = client.post("/translate", json={"frames": np.load(trained["clip"]).tolist(), "frames_per_second": 30}).json()
    assert set(answer) >= {"no_match", "sentence_id", "urdu_text", "glosses", "confidence"}
    assert client.post("/translate", json={"frames": []}).status_code == 422


def mirror_normalised_like_augmentation(sequence):
    """The mirror augmentation of helm/robust-fixes a69df42 (data_augmentation.mirror_sequence), written out here."""
    import dataclasses

    from raabta_mvs.landmark_schema import JOINT_SELECTIONS, mirror_joint_permutation
    permutation = mirror_joint_permutation(JOINT_SELECTIONS[sequence.joint_selection])
    positions = sequence.positions[:, permutation].copy()
    positions[..., 0] *= -1.0
    joint_mask = sequence.joint_mask[:, permutation].copy()
    positions[~joint_mask] = 0.0
    return dataclasses.replace(sequence, positions=positions, joint_mask=joint_mask, observed_joint_mask=sequence.observed_joint_mask[:, permutation].copy(),
                               part_mask=sequence.part_mask[:, [0, 2, 1, 3]].copy(), hand_source=sequence.hand_source[:, [1, 0]].copy())


def test_mirror_switch_gives_back_the_normal_clip_and_matches_the_augmentation(trained):
    from raabta_mvs.feature_extraction import build_feature_schema, extract_features
    from raabta_mvs.pose_loading import mirror_pose_clip
    from raabta_mvs.pose_preprocessing import normalise_pose_clip
    schema = build_feature_schema("mvs_core_hand_shape")
    clip = read_pose_file(trained["clip"])
    mirrored = mirror_pose_clip(clip)                      # what a mirrored camera or a left-handed signer gives
    assert not np.allclose(mirrored.landmarks, clip.landmarks)
    back = mirror_pose_clip(mirrored)                      # the switch turned on for that clip
    assert np.allclose(back.landmarks, clip.landmarks, atol=1e-6) and np.array_equal(back.joint_mask, clip.joint_mask)
    original_features, original_valid = extract_features(normalise_pose_clip(clip), schema)
    back_features, back_valid = extract_features(normalise_pose_clip(back), schema)
    assert np.array_equal(original_valid, back_valid) and np.allclose(original_features, back_features, atol=1e-5)
    # raw-space mirror then normalise == normalise then the training augmentation's mirror (hand-shape columns included)
    raw_first, raw_valid = extract_features(normalise_pose_clip(mirrored), schema)
    augmentation, augmentation_valid = extract_features(mirror_normalised_like_augmentation(normalise_pose_clip(clip)), schema)
    assert np.array_equal(raw_valid, augmentation_valid) and np.allclose(raw_first, augmentation, atol=1e-5)


def test_translator_mirror_switch(trained):
    from raabta_mvs.pose_loading import mirror_pose_clip
    translator = SignLanguageTranslator(trained["package"])
    landmarks = np.load(trained["clip"])
    normal = translator.translate_landmarks(landmarks, include_details=True)
    mirrored = mirror_pose_clip(read_pose_file(trained["clip"])).landmarks
    switched = translator.translate_landmarks(mirrored, mirror_input=True, include_details=True)
    assert switched["mirror_input"] is True and normal["mirror_input"] is False
    assert switched["glosses"] == normal["glosses"] and switched["sentence_id"] == normal["sentence_id"]
    assert switched["details"]["signals"]["best_candidate_log_probability_per_output_frame"] == pytest.approx(
        normal["details"]["signals"]["best_candidate_log_probability_per_output_frame"], abs=1e-4)
    via_files = run_inference(trained["package"], pose_file=trained["clip"], mirror_input=True)
    assert via_files["mirror_input"] is True and via_files["answer"]["mirror_input"] is True


# ---- input fixes: frame fill and shoulder leveling (input_fixes.py) ---------------------------------------------------

FIXES_RULE = dict(RULE, minimum_best_log_probability_per_output_frame=-2e9)   # another value, so the rule in use shows


@pytest.fixture(scope="module")
def fixed_package(trained):
    """A package like handshape-v1.1: the same checkpoint, both rules, the fixes on by default."""
    rule_file = trained["folder"] / "rule_fixes.json"
    rule_file.write_text(json.dumps(FIXES_RULE), encoding="utf-8")
    package = build_model_package(trained["run"] / "checkpoints" / "best.pt", trained["folder"] / "Model-Package-Fixes", "test-v1.1", trained["rule"],
                                  trained["run"] / "resolved_config.yaml", expected_frames_per_second=30, readme_text="# test\n",
                                  rejection_calibration_file_with_fixes=rule_file, input_fixes_on=True)
    return {"package": package, "zip": zip_model_package(package, trained["folder"] / "Model-Package-Fixes.zip")}


def per_frame(answer):
    return answer["details"]["signals"]["best_candidate_log_probability_per_output_frame"]


def reference_answer(translator, landmarks, leveling: bool):
    """The clip through infer_pose_clip directly (no translator logic), as the plain path of handshape-v1 did."""
    from raabta_mvs.inference import infer_pose_clip
    visibility = translator.bundle.preprocessing["minimum_body_joint_visibility"]
    clip = pose_clip_from_array(np.asarray(landmarks, dtype=np.float32), minimum_body_joint_visibility=visibility)
    return infer_pose_clip(clip, translator.bundle, translator.sentence_bank, translator.rejection_by_leveling[leveling])


def test_plain_path_unchanged(trained, fixed_package):
    landmarks = np.load(trained["clip"])
    old = SignLanguageTranslator(trained["package"])                       # a package without the fixes (like handshape-v1)
    assert not old.frame_fill and not old.shoulder_leveling
    answer = old.translate_landmarks(landmarks, frames_per_second=30, include_details=True)
    reference = reference_answer(old, landmarks, False)
    assert answer["input_fixes"] == {"frame_fill": False, "frames_filled": False, "shoulder_leveling": False}
    assert answer["glosses"] == reference["predicted_glosses"] and answer["sentence_id"] == reference["sentence_id"]
    assert per_frame(answer) == reference["signals"]["best_candidate_log_probability_per_output_frame"]
    switched_off = SignLanguageTranslator(fixed_package["package"])
    for clip, rate in ((landmarks, 30), (landmarks[::2], 15), (landmarks, None)):
        before = old.translate_landmarks(clip, frames_per_second=rate, include_details=True)
        after = switched_off.translate_landmarks(clip, frames_per_second=rate, include_details=True, frame_fill=False, shoulder_leveling=False)
        for key in ("no_match", "sentence_id", "glosses", "confidence", "no_match_reason", "quality_warnings"):
            assert before[key] == after[key], (key, rate)
        assert per_frame(before) == per_frame(after)
    slow = switched_off.translate_landmarks(landmarks[::2], frames_per_second=15, frame_fill=False, shoulder_leveling=False)
    assert any("changed to 30 fps" in warning for warning in slow["quality_warnings"]) and not slow["input_fixes"]["frames_filled"]
    for model in (trained["run"] / "checkpoints" / "best.pt", trained["package"]):
        result = run_inference(model, pose_file=trained["clip"])
        assert result["input_fixes"]["frame_fill"] is False and result["input_fixes"]["shoulder_leveling"] is False
    plain = run_inference(trained["package"], pose_file=trained["clip"])
    off = run_inference(fixed_package["package"], pose_file=trained["clip"], frame_fill=False, shoulder_leveling=False)
    for key in ("status", "predicted_glosses", "sentence_id", "rejection_reason", "signals", "quality_warnings"):
        assert plain[key] == off[key], key


def test_fixes_package_turns_both_fixes_on(trained, fixed_package):
    from raabta_mvs.input_fixes import fill_dropped, level_shoulders
    from raabta_mvs.model_package import package_inference_defaults
    package = load_model_package(fixed_package["zip"])
    assert package.input_fix_defaults == {"frame_fill": True, "shoulder_leveling": True}
    assert {"rejection_calibration_stable.json", "rejection_calibration_stable_fixes.json"} <= set(package.manifest["files"])
    assert package.rule_file_for(True).name == "rejection_calibration_stable_fixes.json"
    assert package.rule_file_for(False).name == "rejection_calibration_stable.json"
    assert package_inference_defaults(fixed_package["package"], None, "auto", False)[1].name == "rejection_calibration_stable_fixes.json"
    assert package_inference_defaults(fixed_package["package"], None, "auto", False, False)[1].name == "rejection_calibration_stable.json"
    assert load_model_package(trained["package"]).input_fix_defaults == {"frame_fill": False, "shoulder_leveling": False}

    translator = SignLanguageTranslator(fixed_package["zip"])
    assert translator.rejection["minimum_best_log_probability_per_output_frame"] == -2e9
    visibility = translator.bundle.preprocessing["minimum_body_joint_visibility"]
    landmarks = np.load(trained["clip"])
    answer = translator.translate_landmarks(landmarks, frames_per_second=30, include_details=True)
    assert answer["input_fixes"] == {"frame_fill": True, "frames_filled": False, "shoulder_leveling": True}
    reference = reference_answer(translator, level_shoulders(landmarks, visibility, per_frame=True), True)
    assert answer["glosses"] == reference["predicted_glosses"]
    assert per_frame(answer) == reference["signals"]["best_candidate_log_probability_per_output_frame"]

    half = landmarks[::2]
    no_timing = translator.translate_landmarks(half, include_details=True)
    assert not no_timing["input_fixes"]["frames_filled"]
    assert per_frame(no_timing) == reference_answer(translator, level_shoulders(half, visibility, per_frame=True), True)[
        "signals"]["best_candidate_log_probability_per_output_frame"]
    filled = translator.translate_landmarks(half, frames_per_second=15, include_details=True)
    assert filled["input_fixes"]["frames_filled"] and any("frame fill" in warning for warning in filled["quality_warnings"])
    assert not any("changed to 30 fps" in warning for warning in filled["quality_warnings"])
    assert per_frame(filled) == reference_answer(translator, level_shoulders(fill_dropped(half, 2), visibility, per_frame=True), True)[
        "signals"]["best_candidate_log_probability_per_output_frame"]
    by_times = translator.translate_landmarks(half, frame_timestamps=(np.arange(len(half)) / 15).tolist(), include_details=True)
    assert by_times["input_fixes"]["frames_filled"] and per_frame(by_times) == per_frame(filled)

    from_file = run_inference(fixed_package["package"], pose_file=trained["clip"])
    assert from_file["input_fixes"]["shoulder_leveling"] and from_file["predicted_glosses"] == answer["glosses"]
    assert from_file["signals"]["best_candidate_log_probability_per_output_frame"] == per_frame(answer)
    half_file = trained["folder"] / "half.npy"
    np.save(half_file, half)
    from_half = run_inference(fixed_package["package"], pose_file=half_file, frames_per_second=15)
    assert from_half["input_fixes"]["frame_fill_applied"] and from_half["answer"]["input_fixes"]["frames_filled"]
    assert from_half["signals"]["best_candidate_log_probability_per_output_frame"] == per_frame(filled)


def test_command_line_demo_and_server_options(trained, fixed_package, tmp_path, monkeypatch):
    import run_demo
    import run_inference as run_inference_script
    output = tmp_path / "result.json"
    run_inference_script.main(["--model-package", str(fixed_package["package"]), "--pose-file", str(trained["clip"]),
                               "--no-shoulder-leveling", "--frames-per-second", "15", "--output-json", str(output)])
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["input_fixes"]["shoulder_leveling"] is False and result["input_fixes"]["frame_fill"] is True
    assert result["input_fixes"]["frame_fill_applied"]

    seen = {}
    monkeypatch.setattr(run_demo, "launch_demo", lambda *arguments, **keywords: seen.update(keywords, arguments=arguments))
    run_demo.main(["--model-package", str(fixed_package["zip"])])
    assert seen["frame_fill"] is True and seen["shoulder_leveling"] is True
    assert seen["arguments"][1].endswith("rejection_calibration_stable_fixes.json")
    assert seen["rule_files"][False].name == "rejection_calibration_stable.json"
    run_demo.main(["--model-package", str(fixed_package["zip"]), "--no-shoulder-leveling", "--no-frame-fill"])
    assert seen["frame_fill"] is False and seen["shoulder_leveling"] is False
    assert seen["arguments"][1].endswith("rejection_calibration_stable.json")
    run_demo.main(["--model-package", str(trained["zip"])])
    assert seen["frame_fill"] is False and seen["shoulder_leveling"] is False

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import serve_api
    frames = np.load(trained["clip"])
    client = TestClient(serve_api.create_app(str(fixed_package["zip"])))
    on = client.post("/translate", json={"frames": frames[::2].tolist(), "frames_per_second": 15}).json()
    assert on["input_fixes"] == {"frame_fill": True, "frames_filled": True, "shoulder_leveling": True}
    off = client.post("/translate", json={"frames": frames.tolist(), "frame_fill": False, "shoulder_leveling": False}).json()
    assert off["input_fixes"] == {"frame_fill": False, "frames_filled": False, "shoulder_leveling": False}
    times = client.post("/translate", json={"frames": frames[::2].tolist(), "frame_timestamps": (np.arange(len(frames[::2])) / 15).tolist()}).json()
    assert times["input_fixes"]["frames_filled"] and times["sentence_id"] == on["sentence_id"]
    server_off = TestClient(serve_api.create_app(str(fixed_package["zip"]), frame_fill=False, shoulder_leveling=False))
    assert server_off.post("/translate", json={"frames": frames.tolist()}).json()["input_fixes"]["shoulder_leveling"] is False
