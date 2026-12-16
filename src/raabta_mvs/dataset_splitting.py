"""Deterministic signer-independent splits, grouped cross-validation folds, and leakage checks.

Pipeline position: scripts/create_dataset_splits.py writes split_manifest.json; every PSL experiment
(scratch, transfer, intermediate transfer, ablations) uses the same split file.

Protocols:
  signer_independent        disjoint train / validation / test signers (default 7 / 2 / 3 for 12 signers; group
                            sizes adapt to the actual signer count). Primary protocol.
  grouped_cross_validation  F folds; each signer is a test signer exactly once; validation signers are taken from
                            the remaining signers; the rest train. With `explicit_folds` the signer groups are given
                            (for example configs/psl_three_fold_signers.json): every signer must then be held out
                            (validation or test) in exactly one fold.
  unseen_sentence           sentence templates (all repetitions and variants) held out: train/validation sentences
                            vs test sentences, signers shared. The closed-set bank must NOT contain test sentences.
  unseen_signer_and_sentence  test = held-out signers x held-out sentences; training excludes both.
Balancing uses only the inventory (sentence coverage and clip counts per partition), never model results: among
a seeded set of candidate signer assignments, the one with the best minimum sentence coverage (then the most even
clip counts) is chosen.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from raabta_mvs.run_provenance import compute_json_hash

SPLIT_FORMAT_VERSION = "mvs_split_manifest_v1"
PARTITIONS = ("train", "validation", "test")
CANDIDATE_ASSIGNMENTS = 256


class SplitError(ValueError):
    """The split leaks information or cannot be built."""


def decide_partition_sizes(signer_count: int, validation_signers: int | None = None, test_signers: int | None = None) -> tuple[int, int, int]:
    """Default proportions 7/2/3 of 12, adapted to the actual signer count (at least 1 each, at least 1 train)."""
    if signer_count < 3:
        raise SplitError(f"signer-independent splitting needs at least 3 signers, found {signer_count}.")
    test = test_signers if test_signers is not None else max(1, round(signer_count * 3 / 12))
    validation = validation_signers if validation_signers is not None else max(1, round(signer_count * 2 / 12))
    train = signer_count - test - validation
    if train < 1:
        raise SplitError(f"{signer_count} signers cannot give {validation} validation and {test} test signers and keep a training signer.")
    return train, validation, test


def score_assignment(partition_signers: dict, entries: list[dict]) -> tuple:
    sentences_all = {entry["sentence_id"] for entry in entries}
    coverages, counts = [], []
    for partition, signers in partition_signers.items():
        subset = [entry for entry in entries if entry["signer_id"] in signers]
        coverages.append(len({entry["sentence_id"] for entry in subset}) / max(len(sentences_all), 1))
        counts.append(len(subset) / max(len(signers), 1))
    return (min(coverages), -(max(counts) - min(counts)) if counts else 0)


def build_signer_independent_partition(entries: list[dict], seed: int, validation_signers: int | None = None,
                                       test_signers: int | None = None) -> dict:
    signers = sorted({entry["signer_id"] for entry in entries})
    train_size, validation_size, test_size = decide_partition_sizes(len(signers), validation_signers, test_signers)
    best, best_score = None, None
    for attempt in range(CANDIDATE_ASSIGNMENTS):
        shuffled = signers[:]
        random.Random(f"{seed}-split-{attempt}").shuffle(shuffled)
        candidate = {"test": sorted(shuffled[:test_size]), "validation": sorted(shuffled[test_size:test_size + validation_size]),
                     "train": sorted(shuffled[test_size + validation_size:])}
        score = score_assignment(candidate, entries)
        if best_score is None or score > best_score:
            best, best_score = candidate, score
    return best


def build_cross_validation_folds(entries: list[dict], seed: int, fold_count: int = 4, validation_signers: int = 2) -> list[dict]:
    """Each signer in exactly one test group; validation signers from the next group(s) in a fixed rotation."""
    signers = sorted({entry["signer_id"] for entry in entries})
    if len(signers) < fold_count:
        raise SplitError(f"{fold_count} folds need at least {fold_count} signers, found {len(signers)}.")
    shuffled = signers[:]
    random.Random(f"{seed}-folds").shuffle(shuffled)
    groups = [sorted(shuffled[index::fold_count]) for index in range(fold_count)]
    folds = []
    for fold in range(fold_count):
        test = groups[fold]
        remaining = [signer for group in groups[fold + 1:] + groups[:fold] for signer in group]
        validation = sorted(remaining[:validation_signers])
        train = sorted(signer for signer in signers if signer not in test and signer not in validation)
        if not train:
            raise SplitError("cross-validation fold has no training signers; use fewer validation signers or folds.")
        folds.append({"fold_index": fold, "train": train, "validation": validation, "test": test})
    return folds


def check_explicit_folds(folds: list[dict], signers: list) -> list[str]:
    """Problems with hand-made folds: each fold must split ALL signers into nonempty, disjoint train, validation and
    test groups, and across folds every signer must be held out (validation or test) exactly once."""
    problems, held_out = [], []
    for index, fold in enumerate(folds):
        groups = {name: sorted(fold.get(name) or []) for name in PARTITIONS}
        if any(not values for values in groups.values()):
            problems.append(f"fold {index}: train, validation and test must all be nonempty")
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            shared = set(groups[first]) & set(groups[second])
            if shared:
                problems.append(f"fold {index}: signers {sorted(shared)} in both {first} and {second}")
        if set().union(*map(set, groups.values())) != set(signers):
            problems.append(f"fold {index}: signers {sorted(set(signers) - set().union(*map(set, groups.values())))} missing, "
                            f"unknown {sorted(set().union(*map(set, groups.values())) - set(signers))}")
        held_out.extend(groups["validation"] + groups["test"])
    counts = {signer: held_out.count(signer) for signer in signers}
    wrong = {signer: count for signer, count in counts.items() if count != 1}
    if wrong:
        problems.append(f"every signer must be held out exactly once across folds; held-out counts {wrong}")
    return problems


def assign_clips(entries: list[dict], partition_signers: dict, held_out_sentences: set | None = None, protocol: str = "signer_independent") -> dict:
    clips = {partition: [] for partition in PARTITIONS}
    for entry in entries:
        sentence_held_out = held_out_sentences is not None and entry["sentence_id"] in held_out_sentences
        for partition in PARTITIONS:
            if entry["signer_id"] not in partition_signers[partition]:
                continue
            if protocol in ("unseen_sentence", "unseen_signer_and_sentence"):
                if (partition == "test") != sentence_held_out:
                    continue
            clips[partition].append(entry["clip_id"])
    return {partition: sorted(values) for partition, values in clips.items()}


def choose_held_out_sentences(entries: list[dict], seed: int, held_out_fraction: float) -> set:
    sentences = sorted({entry["sentence_id"] for entry in entries})
    count = max(1, round(len(sentences) * held_out_fraction))
    return set(random.Random(f"{seed}-sentences").sample(sentences, count))


def describe_unseen_sentence_glosses(entries: list[dict], clips: dict) -> dict:
    by_id = {entry["clip_id"]: entry for entry in entries}
    train_glosses = {gloss for clip in clips["train"] for gloss in (by_id[clip].get("gloss_sequence") or [])}
    test_sentences: dict = {}
    for clip in clips["test"]:
        entry = by_id[clip]
        glosses = entry.get("gloss_sequence") or []
        test_sentences[entry["sentence_id"]] = sorted(set(glosses) - train_glosses)
    return {"test_sentences_with_only_known_training_glosses": sorted(s for s, unseen in test_sentences.items() if not unseen),
            "test_sentences_with_unseen_glosses": {s: unseen for s, unseen in test_sentences.items() if unseen}}


def create_split_manifest(entries: list[dict], dataset_name: str, protocol: str, seed: int, fold_count: int = 4,
                          validation_signers: int | None = None, test_signers: int | None = None,
                          held_out_sentence_fraction: float = 0.2, *, signer_partitions: dict | None = None,
                          explicit_folds: list[dict] | None = None) -> dict:
    """Entries = dataset manifest entries of ONE dataset (every intended clip, failed ones included)."""
    entries = [entry for entry in entries if entry["dataset_name"] == dataset_name]
    if not entries:
        raise SplitError(f"no manifest entries for dataset {dataset_name}.")
    held_out = choose_held_out_sentences(entries, seed, held_out_sentence_fraction) if protocol in ("unseen_sentence", "unseen_signer_and_sentence") else None
    if signer_partitions is not None:
        if (protocol != "signer_independent" or set(signer_partitions) != set(PARTITIONS)
                or any(not signers for signers in signer_partitions.values())
                or set().union(*signer_partitions.values()) != {entry["signer_id"] for entry in entries}):
            raise SplitError("Explicit signer partitions must assign every signer to a nonempty train, validation or test split.")
        partitions = [{name: sorted(signers) for name, signers in signer_partitions.items()} | {"fold_index": 0}]
    elif explicit_folds is not None:
        if protocol != "grouped_cross_validation":
            raise SplitError("explicit folds need protocol grouped_cross_validation.")
        problems = check_explicit_folds(explicit_folds, sorted({entry["signer_id"] for entry in entries}))
        if problems:
            raise SplitError("explicit folds rejected: " + "; ".join(problems))
        partitions = [{name: sorted(fold[name]) for name in PARTITIONS} | {"fold_index": index} for index, fold in enumerate(explicit_folds)]
    elif protocol == "grouped_cross_validation":
        partitions = build_cross_validation_folds(entries, seed, fold_count, validation_signers or 2)
    elif protocol == "unseen_sentence":
        signers = sorted({entry["signer_id"] for entry in entries})
        partitions = [{"fold_index": 0, "train": signers, "validation": [], "test": signers}]
    elif protocol in ("signer_independent", "unseen_signer_and_sentence"):
        partitions = [dict(build_signer_independent_partition(entries, seed, validation_signers, test_signers), fold_index=0)]
    else:
        raise SplitError(f"unknown protocol {protocol!r}.")
    folds = []
    for partition in partitions:
        clips = assign_clips(entries, partition, held_out, protocol)
        if protocol == "unseen_sentence":   # validation: held-out-free subset of training signers' clips is not separable; use a sentence split
            validation_sentences = choose_held_out_sentences([e for e in entries if e["sentence_id"] not in held_out], seed + 1, 0.1)
            by_id = {entry["clip_id"]: entry for entry in entries}
            clips["validation"] = sorted(c for c in clips["train"] if by_id[c]["sentence_id"] in validation_sentences)
            clips["train"] = sorted(c for c in clips["train"] if by_id[c]["sentence_id"] not in validation_sentences)
        fold = {"fold_index": partition["fold_index"], "signers": {name: partition[name] for name in PARTITIONS}, "clips": clips,
                "clip_counts": {name: len(clips[name]) for name in PARTITIONS}}
        if held_out is not None:
            fold["held_out_sentences"] = sorted(held_out)
            fold["unseen_sentence_gloss_report"] = describe_unseen_sentence_glosses(entries, clips)
        check_split_leakage(fold, entries, protocol)
        folds.append(fold)
    manifest = {"format_version": SPLIT_FORMAT_VERSION, "dataset_name": dataset_name, "protocol": protocol, "seed": seed,
                "folds": folds, "manifest_clip_inventory_hash": compute_json_hash(sorted(e["clip_id"] for e in entries))}
    manifest["split_hash"] = compute_split_hash(manifest)
    return manifest


def create_split_from_fold_file(entries: list[dict], dataset_name: str, fold_file: str | Path) -> dict:
    """Split manifest from a fold design file ({"seed": int, "folds": [{"train", "validation", "test"}, ...]})."""
    design = json.loads(Path(fold_file).read_text(encoding="utf-8"))
    return create_split_manifest(entries, dataset_name, "grouped_cross_validation", int(design["seed"]), explicit_folds=design["folds"])


def compute_split_hash(manifest: dict) -> str:
    return compute_json_hash({key: manifest[key] for key in ("dataset_name", "protocol", "seed", "folds")})


def check_split_leakage(fold: dict, entries: list[dict], protocol: str) -> None:
    """No signer overlap (signer protocols), no clip overlap, no duplicate source recording across partitions."""
    problems = []
    if protocol != "unseen_sentence":
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            shared = set(fold["signers"][first]) & set(fold["signers"][second])
            if shared:
                problems.append(f"signers {sorted(shared)} in both {first} and {second}")
    seen: dict = {}
    for partition in PARTITIONS:
        for clip in fold["clips"][partition]:
            if clip in seen:
                problems.append(f"clip {clip} in both {seen[clip]} and {partition}")
            seen[clip] = partition
    by_id = {entry["clip_id"]: entry for entry in entries}
    for key in ("landmark_path", "source_checksum"):
        owners: dict = {}
        for partition in PARTITIONS:
            for clip in fold["clips"][partition]:
                value = by_id[clip].get(key)
                if value and owners.setdefault(value, partition) != partition:
                    problems.append(f"the same {key} {value} is in {owners[value]} and {partition}")
    if problems:
        raise SplitError("split leakage: " + "; ".join(problems[:20]))


def write_split_manifest(manifest: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def load_split_manifest(path: Path, entries: list[dict] | None = None) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("format_version") != SPLIT_FORMAT_VERSION:
        raise SplitError(f"{path}: unsupported split format {manifest.get('format_version')}.")
    if manifest["split_hash"] != compute_split_hash(manifest):
        raise SplitError(f"{path}: split_hash does not match its contents (edited by hand?).")
    if entries is not None:
        known = {entry["clip_id"] for entry in entries if entry["dataset_name"] == manifest["dataset_name"]}
        for fold in manifest["folds"]:
            missing = sorted({clip for clips in fold["clips"].values() for clip in clips} - known)
            if missing:
                raise SplitError(f"split clips not in the dataset manifest: {missing[:10]}")
            check_split_leakage(fold, [e for e in entries if e["dataset_name"] == manifest["dataset_name"]], manifest["protocol"])
    return manifest


def select_fold(manifest: dict, fold_index: int) -> dict:
    for fold in manifest["folds"]:
        if fold["fold_index"] == fold_index:
            return fold
    raise SplitError(f"fold {fold_index} not in the split manifest (folds: {[f['fold_index'] for f in manifest['folds']]}).")
