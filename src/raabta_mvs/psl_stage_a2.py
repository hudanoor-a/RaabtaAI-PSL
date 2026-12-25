"""Read-only detailed Fold 0 analysis using a common validation-selected decoder."""
from collections import Counter, defaultdict
from pathlib import Path

import torch

from raabta_mvs.checkpointing import load_checkpoint, compute_checkpoint_identity
from raabta_mvs.evaluation import load_model_bundle, run_model_on_sequence
from raabta_mvs.metrics import align_sequences
from raabta_mvs.pose_preprocessing import HAND_SOURCE_RECOVERED, HAND_SOURCE_INTERPOLATED
from raabta_mvs.psl_decoder_sweep import metrics, decode_setting


def hand_features(seq):
    left, right = seq.part_mask[:, 1:3].T
    hands = seq.part_mask[:, 1:3]
    return dict(left=float(left.mean()), right=float(right.mean()), both=float((left & right).mean()),
                neither=float((~left & ~right).mean()), missing_slots=float((~hands).mean()),
                recovered_slots=float(((seq.hand_source == HAND_SOURCE_RECOVERED) & hands).mean()),
                interpolated_slots=float(((seq.hand_source == HAND_SOURCE_INTERPOLATED) & hands).mean()))


@torch.inference_mode()
def collect(audit, bundle, partition):
    entries = {"train": audit.train, "validation": audit.validation}[partition]
    clips, coverage = [], {}
    for i, entry in enumerate(entries):
        if i % 250 == 0:
            print(partition, i, "/", len(entries), flush=True)
        cid = entry["clip_id"]
        if partition == "validation" and cid not in audit.ready:
            raise ValueError(f"Missing validation input {cid}. Check the stage 05 pose package.")
        seq, _ = audit.data.store.prepare(entry)
        scores, n, _ = run_model_on_sequence(bundle, seq)
        if n != seq.frame_count or not torch.isfinite(scores).all():
            raise ValueError(f"Unexpected output for {cid}")
        clips.append((cid, entry["signer_id"], entry["gloss_sequence"], scores[:n]))
        coverage[cid] = hand_features(seq)
    return clips, coverage


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {name: metrics(group) for name, group in sorted(groups.items())}


def gloss_tables(rows, train):
    frequency = Counter(token for entry in train for token in entry["gloss_sequence"])
    pairs = []
    for row in rows:
        align_sequences(row["reference"], row["prediction"], edits=pairs)
    truth = Counter(a for a, b in pairs if a is not None)
    predicted = Counter(b for a, b in pairs if b is not None)
    counts = Counter(pairs)
    table = []
    for token in sorted(truth.keys() | predicted.keys() | frequency.keys()):
        hit = counts[token, token]
        n, m = truth[token], predicted[token]
        table.append(dict(gloss=token, training_count=frequency[token], support=n, predicted=m,
                          matches=hit, deletions=counts[token, None], insertions=counts[None, token],
                          substitutions=n-hit-counts[token, None], never_correct=bool(n and not hit),
                          precision=hit/m if m else None, recall=hit/n if n else None,
                          f1=2*hit/(n+m) if n+m else None))
    confusions = [dict(reference=a, predicted=b, count=count) for (a, b), count in counts.most_common()
                  if a is not None and b is not None and a != b]
    return table, confusions


def coverage_bin(fraction):
    if fraction == 0:
        return "0%"
    for upper in (25, 50, 75, 100):
        if fraction <= upper / 100:
            return f"({upper-25}%, {upper}%]"
    raise ValueError("Coverage outside [0,1]")


def compare_checkpoints(paths, audit, settings, selected_rows, output):
    """Refuse mismatched runs and ambiguous duplicates. Reuse only the exact epoch 59 scores."""
    from raabta_mvs.psl_diagnostics import save
    expected = (15, 20, 36, 40, 59, 60)
    anchor = audit.bundle
    candidates = {59: {anchor.checkpoint_identity: None}}
    ignored = []
    for path in sorted(set(map(Path, paths))):
        identity = compute_checkpoint_identity(path)
        if identity == anchor.checkpoint_identity:
            continue
        try:
            ck = load_checkpoint(path)
            epoch, meta = ck["epoch"], ck["metadata"]
            if epoch not in expected or any(meta.get(k) != anchor.metadata[k] for k in (
                    "fold_index", "dataset_manifest_hash", "split_manifest_hash", "model_configuration",
                    "vocabulary", "preprocessing_configuration", "normalization_statistics", "feature_schema")):
                ignored.append(str(path))
                continue
        except (ValueError, KeyError, RuntimeError) as exc:
            ignored.append(f"{path}: {exc}")
            continue
        candidates.setdefault(epoch, {})[identity] = path
    report = dict(ignored=ignored, checkpoints=[])
    for epoch in expected:
        options = candidates.get(epoch, {})
        row = dict(epoch=epoch)
        if not options:
            row.update(status="missing")
        elif len(options) > 1:
            row.update(status="ambiguous", candidates=list(options))
        else:
            identity, path = next(iter(options.items()))
            if epoch == 59:
                rows = selected_rows
            else:
                print("Comparing epoch", epoch, flush=True)
                bundle = load_model_bundle(path, anchor.device)
                clips, _ = collect(audit, bundle, "validation")
                rows = decode_setting(bundle, clips, **settings)
                del clips, bundle
            row.update(status="scored", checkpoint=identity, **metrics(rows))
        report["checkpoints"].append(row)
        save(output / "checkpoint_comparison.json", report)
    return report
