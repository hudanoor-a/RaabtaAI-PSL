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
from raabta_mvs.evaluation import load_model_bundle
from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset


def test_b2(tmp_path, monkeypatch):
    sentences = build_synthetic_sentences(2, 8)
    write_synthetic_pose_dataset(tmp_path / "poses", "psl", list(range(1, 13)), sentences, 8, repetitions=1)
    annotations = load_annotations([write_synthetic_annotations(tmp_path / "labels.csv", "psl", sentences)], "psl")
    records, problems = discover_pose_clips([tmp_path / "poses"], "psl", "improved")
    assert not problems
    entries = build_manifest_entries(records, annotations)
    manifest, split = tmp_path / "inventory.jsonl", tmp_path / "split.json"
    write_manifest(entries, manifest)
    write_split_manifest(create_split_manifest(entries, "psl", "psl_six_fold", 0), split)
    from raabta_mvs.feature_extraction import PALM_FEATURE_SCHEMA
    from raabta_mvs.model import RaabtaMVS
    from raabta_mvs.checkpointing import load_checkpoint
    cfg = load_training_configuration(Path(__file__).parents[2] / "configs/psl_hyper_gcn_mti.yaml",
                                      ["model.residual_hand_mlp=true"])
    cfg["model"]["residual_hand_mlp"] = False
    cfg["data"].update(feature_schema=PALM_FEATURE_SCHEMA, manifest_path=str(manifest), split_manifest_path=str(split),
                       num_workers=0, cache_folder=str(tmp_path / "cache"), pin_memory=False, training_wer_subset_size=0)
    cfg["experiment"].update(output_root=str(tmp_path), name="palm")
    cfg["training"].update(maximum_epochs=1, device="cpu")
    run_experiment(cfg)
    path = tmp_path / "palm/checkpoints/last.pt"
    old = load_model_bundle(path).model.eval()
    cfg["model"]["residual_hand_mlp"] = True
    cfg["training"]["maximum_epochs"] = 20
    cfg["experiment"]["name"] = "fold_0"
    new = RaabtaMVS(890, old.class_count, cfg["model"], load_checkpoint(path)["metadata"]["feature_schema"]).eval()
    new.load_state_dict(old.state_dict(), strict=False)
    x = torch.randn(2, 7, 89, 10)
    x[..., 6:9] = 1
    lengths = torch.tensor([7, 4])
    with torch.no_grad():
        assert torch.equal(old(x.flatten(2), lengths)[0], new(x.flatten(2), lengths)[0])
        hand = new.encoder.hand_branch
        hand.project.weight.fill_(0.2)
        assert not hand(x, torch.zeros_like(x[..., 7], dtype=torch.bool), new.encoder.region_sizes).any()
    from raabta_mvs import psl_b2_session as session
    from raabta_mvs.checkpointing import compute_checkpoint_identity
    from raabta_mvs.psl_b1 import score_session
    import time
    split_hash = load_checkpoint(path)["metadata"]["split_manifest_hash"]
    with pytest.raises(ValueError, match="Notebook 09"):
        session.prepare(path.parent, tmp_path / "fold_0", split_hash)
    monkeypatch.setattr(session, "SOURCE_EPOCH", 1)
    monkeypatch.setattr(session, "SOURCE_ID", compute_checkpoint_identity(path))
    args = session.prepare(path.parent, tmp_path / "fold_0", split_hash)
    cfg["checkpointing"]["keep_periodic_checkpoints"] = 4
    run_experiment(cfg, initialize_from_checkpoint_path=str(args[1]))
    root = tmp_path / "fold_0/checkpoints"
    trained = load_model_bundle(root / "last.pt").model
    assert trained.encoder.hand_branch.project.weight.abs().sum() > 0
    assert load_checkpoint(root / "last.pt")["epoch"] == 20
    assert not torch.equal(trained.classifier.weight, old.classifier.weight)

    warm = load_checkpoint(root / "epoch_0005.pt")["model_state_dict"]
    assert all(torch.equal(warm[k], v) for k, v in old.state_dict().items())
    assert warm["encoder.hand_branch.project.weight"].abs().sum() > 0
    for kind in ("best", "last"):
        report = score_session(root.parent, manifest, split, tmp_path / "cache", {}, time.time()+60, "cpu", kind)
        assert report["status"] == "completed"
    assert session.backup(root.parent, split_hash, tmp_path).exists()
