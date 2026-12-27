"""Session-end validation of B1 checkpoints, independent of training decisions."""
import time

import torch

from raabta_mvs.checkpointing import load_checkpoint
from raabta_mvs.dataset import PreparedSequenceStore
from raabta_mvs.dataset_manifest import compute_manifest_hash, load_manifest, remap_pose_paths
from raabta_mvs.dataset_splitting import load_split_manifest
from raabta_mvs.evaluation import load_model_bundle, run_model_on_sequence
from raabta_mvs.psl_decoder_sweep import decode_setting, metrics
from raabta_mvs.psl_diagnostics import save


@torch.inference_mode()
def score_session(folder, manifest, split_path, cache, remapping, deadline, device, kind="last"):
    if kind not in ("last", "best"):
        raise ValueError("Choose best or last.")
    path = folder / "checkpoints" / f"{kind}.pt"
    epoch = load_checkpoint(path)["epoch"]
    prefix = "beam_validation" if kind == "last" else "beam_validation_best"
    output = folder / f"{prefix}_epoch_{epoch:03d}.json"
    bundle = load_model_bundle(path, device)
    meta = bundle.metadata
    inventory = [r for r in load_manifest(manifest) if r["dataset_name"] == "psl"]
    split = load_split_manifest(split_path, inventory)
    if (meta["dataset_manifest_hash"] != compute_manifest_hash(inventory)
            or meta["split_manifest_hash"] != split["split_hash"] or meta["fold_index"] != 0):
        raise ValueError("Fold 0 validation inventory differs from training.")
    entries = {e["clip_id"]: e for e in remap_pose_paths(inventory, remapping)}
    store = PreparedSequenceStore(bundle.preprocessing, cache, bundle.schema.use_recovered_hands)
    settings = dict(width=5, penalty=1.6, top_k=10)
    report = dict(epoch=epoch, checkpoint=bundle.checkpoint_identity, schema=bundle.schema.name,
                  split=split["split_hash"], partition="validation", decoder=settings)
    rows = []
    for cid in split["folds"][0]["clips"]["validation"]:
        if time.time() >= deadline:
            return save(output, dict(report, status="deadline", processed=len(rows)))
        entry = entries[cid]
        if entry["annotation_status"] != "verified":
            continue
        seq, _ = store.prepare(entry)
        if seq is None or not seq.joint_mask.any():
            return save(output, dict(report, status="unavailable_validation_input", clip_id=cid))
        scores, n, _ = run_model_on_sequence(bundle, seq)
        if n != seq.frame_count or not torch.isfinite(scores).all():
            raise ValueError(f"Invalid prediction for {cid}")
        rows.extend(decode_setting(bundle, [(cid, entry["signer_id"], entry["gloss_sequence"], scores[:n])], **settings))
        if len(rows) % 200 == 0:
            print("Calibrated validation clips", len(rows), flush=True)
    by_signer = {s: metrics([r for r in rows if r["signer"] == s]) for s in sorted({r["signer"] for r in rows})}
    return save(output, dict(report, status="completed", overall=metrics(rows), by_signer=by_signer))
