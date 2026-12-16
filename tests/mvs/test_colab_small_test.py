"""scripts/colab_small_test.py: packs never hold test signers, restore is exact on the read columns, every variant loads."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))
import colab_small_test as small  # noqa: E402


def manifest_rows(tmp_path, takes=7):
    rows, root = [], tmp_path / "poses"
    generator = np.random.default_rng(0)
    for signer in range(1, 13):
        for sentence in (1, 2):
            for take in range(1, takes + 1):
                relative = f"psl/signer{signer:02d}/sentence{sentence:04d}/{signer:02d}_{sentence:04d}_{take:02d}.npy"
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, generator.normal(size=(5 + take, 1662)).astype(np.float32))
                rows.append({"dataset_name": "psl", "clip_id": f"{signer:02d}_{sentence:02d}_{take:02d}", "signer_id": signer,
                             "sentence_id": str(sentence), "repetition_id": take, "status": "available",
                             "landmark_path": f"/kaggle/input/datasets/owner/poses/{relative}"})
    return rows, root


def test_packs_hold_training_takes_and_validation_clips_but_never_test_signers(tmp_path):
    rows, root = manifest_rows(tmp_path)
    design = json.loads((REPOSITORY / "configs" / "psl_three_fold_signers.json").read_text(encoding="utf-8"))
    for mini, fold in (("mini_a", 0), ("mini_b", 1)):
        chosen, signers = small.select_pack_rows(rows, design, fold, 5)
        test = set(design["folds"][fold]["test"])
        assert not {row["signer_id"] for row in chosen} & test and signers["test_never_packed"] == sorted(test)
        assert all(row["repetition_id"] <= 5 for row in chosen if row["signer_id"] in design["folds"][fold]["train"])
        assert sum(row["signer_id"] in design["folds"][fold]["validation"] for row in chosen) == 2 * 2 * 7   # every validation take
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    bank = tmp_path / "bank.jsonl"
    bank.write_text(json.dumps({"sentence_id": "1", "gloss_sequence": ["a"], "urdu_text": "x"}) + "\n", encoding="utf-8")
    pack = tmp_path / "mini_a.pack"
    small.build_pack(argparse.Namespace(mini="mini_a", manifest=str(manifest), sentence_bank=str(bank), pose_root=str(root), output=str(pack),
                                        training_takes=None, validation_takes=None, sentences=None))
    header = small.restore_pack(pack, tmp_path / "restored")
    assert header["fold"] == 0 and not {row["signer_id"] for row in header["manifest"]} & {9, 12}
    columns = np.asarray(small.kept_raw_columns())
    assert len(columns) == 258 + 60
    for row in header["manifest"]:
        restored = np.load(row["landmark_path"])
        original = np.load(root / small.relative_pose_path(row["landmark_path"]))
        assert restored.dtype == np.float32 and restored.shape == original.shape
        assert np.array_equal(restored[:, columns], original[:, columns])
        assert not np.delete(restored, columns, axis=1).any()


@pytest.mark.parametrize("variant", sorted(small.read_settings()["variants"]))
def test_every_variant_loads_with_the_fixed_small_test_settings(variant):
    from raabta_mvs.configuration import load_training_configuration
    from raabta_mvs.feature_extraction import build_feature_schema
    from raabta_mvs.model import RaabtaMVS
    settings = small.read_settings()
    recipe = settings["variants"][variant]
    overrides = [small.as_override(key, value) for key, value in {**settings["fixed_overrides"], **(recipe.get("overrides") or {})}.items()]
    configuration = load_training_configuration(REPOSITORY / recipe["config"], overrides)
    assert configuration["training"]["maximum_epochs"] == 30 and not configuration["training"]["sealed_test_monitoring"]
    assert configuration["training"]["weight_averaging"] == "exponential_moving_average"
    schema = build_feature_schema(configuration["data"]["feature_schema"]).describe()
    RaabtaMVS(schema["dimension"], 10, configuration["model"], schema)
