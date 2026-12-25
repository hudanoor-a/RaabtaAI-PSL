"""Diagnostics for the actual normalized sequences and frozen Fold 0 encoder."""
import ast
import csv
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from raabta_mvs.ctc_decoding import count_required_ctc_frames
from raabta_mvs.dataset import MVSDataset
from raabta_mvs.experiment_pipeline import MinimumInputFrames
from raabta_mvs.feature_extraction import extract_features
from raabta_mvs.metrics import align_sequences
from raabta_mvs.model import RaabtaMVS
from raabta_mvs.pose_loading import PoseClipRecord, read_pose_clip
from raabta_mvs.pose_preprocessing import (BODY_LEFT_SHOULDER, BODY_RIGHT_SHOULDER, HAND_SOURCE_RECOVERED,
                                           compute_reference_frames)
from raabta_mvs.vocabulary import BLANK_INDEX


def review_queue(audit, source):
    """Join the exact Stage A2 predictions to the current verified validation cohort."""
    source = Path(source)
    if source.is_dir():
        summary = json.loads((source / "summary.json").read_text(encoding="utf8"))
        raw = (source / "validation_predictions.csv").read_bytes()
    else:
        with zipfile.ZipFile(source) as archive:
            summary = json.loads(archive.read("summary.json"))
            raw = archive.read("validation_predictions.csv")
    if (summary["checkpoint"] != audit.bundle.checkpoint_identity
            or summary["split"] != audit.info["split"] or summary["fold"] != 0):
        raise ValueError("Use the matching Notebook 07 Fold 0 results.")
    entries = {e["clip_id"]: e for e in audit.validation}
    queue, substitutions, totals = [], Counter(), Counter()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        entry = entries.pop(row["clip_id"])
        ref, pred = (ast.literal_eval(row[key]) for key in ("reference", "prediction"))
        if ref != entry["gloss_sequence"] or int(row["signer"]) != entry["signer_id"]:
            raise ValueError("Stage 07 reference or signer mismatch.")
        pairs = []
        totals.update(align_sequences(ref, pred, edits=pairs))
        for a, b in pairs:
            if a == b or a is None:
                continue
            substitutions[a, b] += 1
            queue.append(dict(clip_id=row["clip_id"], signer=entry["signer_id"], sentence=entry["sentence_id"],
                              reference_gloss=a, predicted_gloss=b, operation="deletion" if b is None else "substitution",
                              reference=ref, prediction=pred, reviewer_decision="", reviewer_notes=""))
    if entries or any(totals[k] != summary["validation"][k] for k in ("deletions", "substitutions", "insertions")):
        raise ValueError("Incomplete or inconsistent Stage 07 predictions.")
    for r in queue:
        r["occurrences"] = substitutions[r["reference_gloss"], r["predicted_gloss"]]
    labels = defaultdict(set)
    for e in audit.train + audit.validation:
        labels[str(e["sentence_id"])].add(tuple(e["gloss_sequence"]))
    variants = {k: sorted(v) for k, v in labels.items() if len(v) > 1}
    return sorted(queue, key=lambda r: -r["occurrences"]), variants


def sample_entries(audit):
    groups = defaultdict(list)
    for part, entries in (("train", audit.train), ("validation", audit.validation)):
        for e in entries:
            groups[part, e["signer_id"], str(e["sentence_id"])].append(e)
    rng = random.Random(59)
    return [(key[0], rng.choice(sorted(group, key=lambda e: e["clip_id"])))
            for key, group in sorted(groups.items())]


def signer_probe(vectors, signers, sentences):
    """Classify signer by nearest centroid on held-out sentence IDs, within each partition."""
    x = np.asarray(vectors, dtype=float)
    y = np.asarray(signers)
    labels = np.unique(y)
    folds = np.unique(sentences, return_inverse=True)[1].reshape(-1) % 5
    hits = []
    for f in np.unique(folds):
        train = folds != f
        if not train.any() or len(np.unique(y[train])) != len(labels):
            continue
        z = (x-x[train].mean(0)) / x[train].std(0).clip(min=1e-6)
        centers = np.stack([z[train & (y == label)].mean(0) for label in labels])
        dist = ((z[~train, None] - centers[None]) ** 2).sum(-1)
        hits.extend(labels[dist.argmin(1)] == y[~train])
    return dict(accuracy=float(np.mean(hits)) if hits else None, samples=len(hits),
                majority_baseline=max(Counter(signers).values()) / len(y))


def inspect_clip(bundle, entry, seq):
    config = bundle.preprocessing
    raw = read_pose_clip(PoseClipRecord.from_dictionary(entry), config["minimum_body_joint_visibility"])
    _, scale, reliable, _ = compute_reference_frames(raw, np.asarray(raw.frame_size or (1, 1)), config["normalization"])
    indices = bundle.schema.selection.joint_indices
    a, b = [indices.index(i) for i in (BODY_LEFT_SHOULDER, BODY_RIGHT_SHOULDER)]
    ok = seq.joint_mask[:, a] & seq.joint_mask[:, b]
    shoulders = seq.positions[ok][:, [a,b], :2]
    width = np.linalg.norm(shoulders[:,0]-shoulders[:,1], axis=-1)
    center = np.linalg.norm(shoulders.mean(1), axis=-1)
    features, valid = extract_features(seq, bundle.schema)
    x = features.reshape(len(features),89,10)
    mask = seq.joint_mask
    np.testing.assert_allclose(x[:,:,:2], np.where(mask[...,None],seq.positions[:,:,:2],0))
    np.testing.assert_array_equal(x[:,:,6],seq.observed_joint_mask)
    np.testing.assert_array_equal(x[:,:,7],mask)
    if not np.isfinite(x).all() or features[~valid].any():
        raise ValueError("Invalid feature masking or non-finite input.")
    relative = np.zeros_like(mask)
    palm = []
    for hand in bundle.schema.hand_positions():
        wrist = hand[0]
        relative[:, hand] = mask[:,hand] & (mask[:,wrist] & seq.observed_joint_mask[:,wrist])[:,None]
        delta = seq.positions[:,hand,:2] - seq.positions[:,wrist,None,:2]
        np.testing.assert_allclose(x[:,hand,2:4], np.where(relative[:,hand,None],delta,0), atol=1e-6)
        palm.extend(np.linalg.norm(delta[relative[:, hand[9]],9], axis=-1))
    np.testing.assert_array_equal(x[:,:,8],relative)
    motion = np.zeros_like(mask)
    motion[1:] = mask[1:] & mask[:-1]
    np.testing.assert_array_equal(x[:,:,9],motion)
    np.testing.assert_allclose(x[1:,:,4:6], np.where(motion[1:,:,None],np.diff(seq.positions[:,:,:2],axis=0),0))
    if x[0,:,4:6].any():
        raise ValueError("First frame has a nonzero displacement.")
    standardized = bundle.standardizer.apply(features, valid)
    if not np.isfinite(standardized).all() or standardized[~valid].any():
        raise ValueError("Invalid standardized feature.")
    stats = dict(clip_id=entry["clip_id"], signer=entry["signer_id"], sentence=str(entry["sentence_id"]),
                 frames=len(x), reliable=bool(reliable), frame_size_known=bool(raw.frame_size),
                 raw_shoulder_fraction=float(scale / raw.frame_size[0]) if raw.frame_size else None,
                 normalized_width=float(np.median(width)) if len(width) else None,
                 midpoint_residual=float(np.median(center)) if len(center) else None,
                 palm_width_units=float(np.median(palm)) if palm else None,
                 inferred_source=bool(raw.hand_source_inferred),
                 raw_recovered=int((raw.hand_source == HAND_SOURCE_RECOVERED).sum()),
                 prepared_recovered=int((seq.hand_source == HAND_SOURCE_RECOVERED).sum()),
                 duplicate_source_steps=int((np.diff(seq.source_frame_indices)==0).sum()),
                 displacement_mean=float(np.linalg.norm(x[:,:,4:6][motion],axis=-1).mean()) if motion.any() else None)
    return stats, standardized


GROUPS = {"body_relative": slice(0,2), "wrist_relative": slice(2,4), "displacement": slice(4,6)}


@torch.inference_mode()
def probe_channels(bundle, features):
    """Neutralize standardized values only. Keep validity indicators unchanged."""
    x = torch.as_tensor(features, device=bundle.device)
    batch = x[None].repeat(4,1,1)
    for index, channels in enumerate(GROUPS.values(),1):
        batch[index].view(len(x),89,10)[:,:,channels] = 0
    scores, lengths = bundle.model(batch, torch.full((4,),len(x),device=x.device))
    if not (lengths == len(x)).all() or not torch.isfinite(scores).all():
        raise ValueError("Time axis or classifier check failed.")
    probs = scores.exp()
    result = dict(blank_probability=float(probs[:,0,BLANK_INDEX].mean()))
    for i, name in enumerate(GROUPS,1):
        result[name+"_tv"] = float((probs[:,0]-probs[:,i]).abs().sum(-1).mean()/2)
    return result


def augmentation_audit(audit, indices):
    b = audit.bundle
    cfg = b.metadata["training_configuration"]
    minimum = MinimumInputFrames.from_model_configuration(b.metadata["model_configuration"])
    dataset = MVSDataset(audit.train, audit.data.store, b.schema, b.standardizer, b.vocabulary,
                         cfg["augmentation"], cfg["experiment"]["seed"], minimum)
    dataset.set_epoch(59)
    counts = Counter()
    for i in indices:
        item = dataset[i]
        x = item["features"]
        if len(x) < count_required_ctc_frames(item["targets"]) or not np.isfinite(x).all():
            raise ValueError(f"Invalid augmented clip {item['clip_id']}")
        counts.update(item["quality_metadata"]["augmentations"] or ["none"])
    return dict(settings=cfg["augmentation"], samples=len(indices), applied=dict(counts))


def classifier_audit(bundle):
    meta = bundle.metadata
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(59)
        fresh = RaabtaMVS(meta["input_dimension"],meta["class_count_including_blank"],
                          meta["model_configuration"],meta["feature_schema"])
    def describe(model):
        bias = model.classifier.bias.detach().cpu()
        return dict(blank_bias=float(bias[BLANK_INDEX]), mean_gloss_bias=float(bias[1:].mean()),
                    blank_probability_at_zero=float(bias.softmax(0)[BLANK_INDEX]),
                    blank_weight_norm=float(model.classifier.weight[BLANK_INDEX].detach().norm()))
    return dict(ctc=meta["training_configuration"]["ctc"], fresh_reference=describe(fresh),
                trained=describe(bundle.model))
