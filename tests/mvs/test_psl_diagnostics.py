"""Exercise both checkpoint paths on a tiny frozen signer split."""
from pathlib import Path

import pytest
import torch

from raabta_mvs.annotation_loading import load_annotations
from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.dataset_manifest import build_manifest_entries, write_manifest
from raabta_mvs.dataset_splitting import create_split_manifest, write_split_manifest
from raabta_mvs.experiment_pipeline import run_experiment
from raabta_mvs.pose_loading import discover_pose_clips
from raabta_mvs.psl_diagnostics import Audit
from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset


def test_diagnostics(tmp_path):
    sentences = build_synthetic_sentences(2, 8)
    write_synthetic_pose_dataset(tmp_path / "poses", "psl", list(range(1, 13)), sentences, 8, repetitions=1)
    annotations = load_annotations([write_synthetic_annotations(tmp_path / "labels.csv", "psl", sentences)], "psl")
    records, problems = discover_pose_clips([tmp_path / "poses"], "psl", "improved")
    assert not problems
    entries = build_manifest_entries(records, annotations)
    manifest, split = tmp_path / "inventory.jsonl", tmp_path / "split.json"
    write_manifest(entries, manifest)
    write_split_manifest(create_split_manifest(entries, "psl", "psl_six_fold", 0), split)
    for baseline, name in enumerate(["psl_hyper_gcn_mti", "mvs_training"]):
        cfg = load_training_configuration(Path(__file__).parents[2] / "configs" / (name + ".yaml"))
        cfg["data"].update(manifest_path=str(manifest), split_manifest_path=str(split), num_workers=0,
                           cache_folder=str(tmp_path / "cache"), pin_memory=False, training_wer_subset_size=0)
        cfg["experiment"].update(output_root=str(tmp_path), name=name)
        cfg["training"].update(maximum_epochs=1, device="cpu")
        run_experiment(cfg)
        path = tmp_path / name / "checkpoints/best.pt"
        args = (path, manifest, split, tmp_path / name / "audit", tmp_path / "cache", "cpu", None)
        with pytest.raises(ValueError, match="epoch"):
            Audit(*args)
        audit = Audit(*args, baseline=baseline, expected_epoch=1)
        validation = audit.score("validation")["overall"]
        assert validation["sequences"] == validation["ctc_scored_clips"] == 4
        assert validation["ctc_loss"] >= 0
        assert "test" not in audit.data.partitions
        if not baseline:
            assert audit.score("train")["overall"]["sequences"] == 16
            before = {k: v.clone() for k, v in audit.bundle.model.state_dict().items()}
            probes = audit.probes(1)
            assert len(probes["spatial"]) == 2 and probes["temporal"]["radius"] == 4
            assert len(probes["ablations"]) == 7
            assert all(torch.equal(v, before[k]) for k, v in audit.bundle.model.state_dict().items())
