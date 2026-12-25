"""Validation-only decoder sweep for an existing PSL checkpoint."""
import torch

from raabta_mvs.checkpointing import load_checkpoint
from raabta_mvs.ctc_decoding import prefix_beam_search
from raabta_mvs.dataset import PreparedSequenceStore
from raabta_mvs.dataset_manifest import compute_manifest_hash, load_manifest, remap_pose_paths
from raabta_mvs.dataset_splitting import PSL_SIX_FOLD, load_split_manifest
from raabta_mvs.evaluation import load_model_bundle, run_model_on_sequence
from raabta_mvs.hyper_gcn_mti import HYPER_GCN_MTI
from raabta_mvs.metrics import align_sequences, compute_corpus_word_error_rate
from raabta_mvs.psl_diagnostics import decode
from raabta_mvs.vocabulary import BLANK_INDEX


@torch.inference_mode()
def validation_scores(path, manifest, split_path, device, remapping=None):
    inventory = [r for r in load_manifest(manifest) if r["dataset_name"] == "psl"]
    split = load_split_manifest(split_path, inventory)
    ck = load_checkpoint(path)
    meta = ck["metadata"]
    if (ck["epoch"] != 59 or meta["fold_index"] != 0 or meta["model_configuration"]["family"] != HYPER_GCN_MTI
            or split["protocol"] != PSL_SIX_FOLD or meta["split_manifest_hash"] != split["split_hash"]
            or meta["dataset_manifest_hash"] != compute_manifest_hash(inventory)):
        raise ValueError("Expected Fold 0 epoch 59 and its exact filtered six-fold inventory.")
    if remapping is None:
        remapping = meta["training_configuration"]["data"]["pose_path_remapping"]
    bundle = load_model_bundle(path, device)
    store = PreparedSequenceStore(bundle.preprocessing, None, bundle.schema.use_recovered_hands)
    entries = {r["clip_id"]: r for r in remap_pose_paths(inventory, remapping)}
    clips = []
    ids = split["folds"][0]["clips"]["validation"]
    for i, cid in enumerate(ids):
        if i % 100 == 0:
            print("Validation inference", i, "/", len(ids), flush=True)
        row = entries[cid]
        if row["annotation_status"] != "verified":
            continue
        seq, _ = store.prepare(row) if row["status"] == "available" else (None, None)
        if seq is None or not seq.joint_mask.any():
            raise ValueError(f"{cid} unavailable. Notebook 05 had zero failures. Check pose mounts.")
        scores, length, _ = run_model_on_sequence(bundle, seq)
        if length != seq.frame_count or not torch.isfinite(scores).all():
            raise ValueError(f"Unexpected frame count or nonfinite prediction for {cid}")
        clips.append((cid, row["signer_id"], row["gloss_sequence"], scores[:length]))
    if not clips:
        raise ValueError("Empty validation partition.")
    return bundle, clips


def decode_setting(bundle, clips, width, penalty, top_k):
    """Subtract penalty in natural-log units before greedy collapse or prefix search."""
    rows = []
    for cid, signer, ref, raw in clips:
        scores = raw.clone()
        scores[:, BLANK_INDEX] -= penalty
        if width:
            # Frame-wise normalization preserves relative path scores.
            best = prefix_beam_search(scores.log_softmax(-1).numpy(), width, top_k)[0][0]
            pred = bundle.vocabulary.decode(best)
        else:
            pred = decode(bundle, scores)
        rows.append(dict(clip_id=cid, signer=signer, reference=ref, prediction=pred,
                         frames=len(scores), blank_frames=int((scores.argmax(-1) == BLANK_INDEX).sum()),
                         **align_sequences(ref, pred)))
    return rows


def metrics(rows):
    totals = compute_corpus_word_error_rate([r["reference"] for r in rows], [r["prediction"] for r in rows])
    count = sum(len(r["prediction"]) for r in rows)
    totals.update(predicted_glosses=count, length_ratio=count / totals["reference_glosses"],
                  mean_prediction_length=count / len(rows), empty_predictions=sum(not r["prediction"] for r in rows),
                  blank_argmax_fraction=sum(r["blank_frames"] for r in rows) / sum(r["frames"] for r in rows))
    return totals
