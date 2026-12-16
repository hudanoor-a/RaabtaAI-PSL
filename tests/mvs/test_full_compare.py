"""The full-size a0 against a2 comparison: both arms get the same settings, own folders, no sealed test log, and the
bank-sentence score is computed from the model's own ranking."""

import argparse
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))

import build_full_compare_kernels as kernels  # noqa: E402
import run_full_compare_session as session  # noqa: E402
from raabta_mvs.configuration import load_training_configuration  # noqa: E402
from raabta_mvs.fold_evaluation import bank_sentence_scores  # noqa: E402


def command_for(arm, fold, smoke=False, device_batches=False, cache_evaluation_batches=False):
    arguments = argparse.Namespace(output_root="/out", working_folder="/work", cache_folder="/cache", num_workers=2, smoke=smoke,
                                   smoke_clip_limit=48, device_batches=device_batches, cache_evaluation_batches=cache_evaluation_batches)
    inputs = {"manifest": "m.jsonl", "split": "s.json", "sentence_bank": "bank.jsonl", "pose_path_remapping": {}}
    return session.build_command(arguments, inputs, arm, fold, 123.0)


def overrides(command):
    return [command[i + 1] for i, value in enumerate(command) if value == "--override"]


def test_arms_differ_only_in_config_name_and_prefix():
    a0, a2 = command_for("a0", 1), command_for("a2", 1)
    differences = [(x, y) for x, y in zip(a0, a2) if x != y]
    assert len(a0) == len(a2)
    assert {x for x, _ in differences} == {str(REPOSITORY / session.ARMS["a0"]), "PSL_V3_A0_FOLD1", "a0_fold1"}
    assert "--require-fresh-start" in a0 and a0[a0.index("--sentence-bank") + 1] == "bank.jsonl"


def test_fixed_settings_reach_both_configurations():
    for arm in ("a0", "a2"):
        configuration = load_training_configuration(REPOSITORY / session.ARMS[arm], overrides(command_for(arm, 0)))
        training = configuration["training"]
        assert training["maximum_epochs"] == 100 and training["early_stopping_patience"] == 30
        assert training["sealed_test_monitoring"] is False and training["monitor"] == "validation_wer"
        assert configuration["experiment"]["seed"] == 20261125 and configuration["data"]["batch_size"] == 16
        assert configuration["data"]["device_batches"] is False and configuration["decoding"]["bank_matcher"]["enabled"] is True
    a0 = load_training_configuration(REPOSITORY / session.ARMS["a0"], overrides(command_for("a0", 0)))
    a2 = load_training_configuration(REPOSITORY / session.ARMS["a2"], overrides(command_for("a2", 0)))
    assert a2["data"]["feature_schema"] == "mvs_core_hand_shape" and a2["model"]["hand_shape_branch"] is True
    assert a0["data"]["feature_schema"] == "mvs_core" and not a0["model"].get("hand_shape_branch")
    a0["data"]["feature_schema"] = a2["data"]["feature_schema"]
    a0["model"] = dict(a0["model"], **{k: a2["model"][k] for k in a2["model"] if k.startswith("hand_shape")})
    for section in ("experiment", "data", "preprocessing", "augmentation", "model", "training", "ctc", "decoding", "checkpointing"):
        assert a0[section] == a2[section], section


def test_device_batches_reach_both_arms():
    for arm in ("a0", "a2"):
        command = command_for(arm, 0, device_batches=True)
        cfg = load_training_configuration(REPOSITORY / session.ARMS[arm], overrides(command))
        assert cfg["data"]["device_batches"] is True
        command = command_for(arm, 0, cache_evaluation_batches=True)
        cfg = load_training_configuration(REPOSITORY / session.ARMS[arm], overrides(command))
        assert cfg["data"]["cache_evaluation_batches"] and not cfg["data"]["device_batches"]


def test_smoke_command_limits_clips_and_epochs():
    values = overrides(command_for("a2", 0, smoke=True))
    assert "training.maximum_epochs=2" in values and "data.clip_limit_per_partition=48" in values
    assert values.index("training.maximum_epochs=2") > values.index("training.maximum_epochs=100")


def test_bank_sentence_scores_use_the_top_ranked_sentence():
    bank = {"1": ["a", "b"], "2": ["c"]}
    rows = [{"annotated": True, "signer_id": 1, "reference_glosses": ["a", "b"], "ranked_sentence_ids": ["1", "2"]},
            {"annotated": True, "signer_id": 1, "reference_glosses": ["c"], "ranked_sentence_ids": ["1"]},
            {"annotated": True, "signer_id": 2, "reference_glosses": ["c"], "ranked_sentence_ids": []}]   # failed input: empty answer
    scores = bank_sentence_scores(rows, bank)
    assert scores["per_signer_wer"] == {"1": round(2 / 3, 6), "2": 1.0}   # signer 1: reference c, answer a b
    assert scores["wer"] == 0.75 and scores["clips"] == 3 and scores["wer_mean_over_signers"] == round((2 / 3 + 1) / 2, 6)


def test_notebooks_carry_the_decision_rule_and_pinned_commit():
    rule = kernels.decision_rule()
    assert rule.startswith("## 3. The decision rule") and "Step 1. Hand shape is a real gain only if ALL of these hold" in rule
    for name, settings in kernels.SESSIONS.items():
        notebook = kernels.notebook(name, settings, "f" * 40)
        header = "".join(notebook["cells"][0]["source"])
        assert rule in header and "f" * 40 in "".join(notebook["cells"][2]["source"])
        assert kernels.metadata(settings)["enable_gpu"] is (name != "smoke_cpu")


def test_colab_passes_speed_flags_and_separates_outputs(monkeypatch, tmp_path):
    import colab_full_fold as launcher

    class Built(Exception):
        pass

    def fake_git(*args):
        if args[0] == "status":
            return ""
        if args[0] == "show":
            return (REPOSITORY / "scripts" / "run_full_compare_session.py").read_text()
        return "abc1234"

    captured = []

    def capture(spec):
        captured.append(spec)
        raise Built

    import pytest
    monkeypatch.setattr(launcher.tempfile, "mkdtemp", lambda prefix: str(tmp_path))
    monkeypatch.setattr(launcher, "git", fake_git)
    monkeypatch.setattr(launcher, "build_remote_script", capture)
    base = ["launch", "--account", "main", "--run", "a2:2", "--code-commit", "abc1234"]
    for flags in ([], ["--device-batches"], ["--cache-evaluation-batches"]):
        with pytest.raises(Built):
            launcher.main(base + flags)
        assert captured[-1]["speed_flags"] == flags
    assert len({spec["output_dataset"] for spec in captured}) == 3
