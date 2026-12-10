"""Read the take-level PSL baseline CSV as MVS annotations and signer assignments."""

import csv
import re
from pathlib import Path, PurePosixPath

from build_dataset_manifest import IDENTIFIER_WIDTHS
from raabta_mvs.annotation_loading import load_annotation_rows
from raabta_mvs.pose_loading import DEFAULT_IDENTITY_PATTERNS, format_clip_identifier, parse_identity

BASELINE_PARTITIONS = {"train": "train", "dev": "validation", "test": "test"}


def psl_clip_identity(pose_path):
    stem = PurePosixPath(pose_path.replace("\\", "/")).stem
    identity = parse_identity(stem, DEFAULT_IDENTITY_PATTERNS)
    if identity is None:
        raise ValueError(f"Unrecognized PSL pose filename: {pose_path}")
    clip_id = format_clip_identifier(identity["signer"], identity["sentence"], identity["repetition"], IDENTIFIER_WIDTHS["psl"])
    return clip_id, identity["signer"], identity["sentence"]


def load_psl_baseline_manifest(path):
    path = Path(path)
    sentences, clips, signer_owner = {}, {}, {}
    signer_partitions = {name: set() for name in BASELINE_PARTITIONS.values()}
    # The saved Conformer/MSLR output uses a .txt extension for the same CSV.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for number, row in enumerate(rows, start=2):
        where = f"{path.name} row {number}"
        signer_match = re.fullmatch(r"signer(\d+)", row.get("signer_id") or "")
        sentence_match = re.fullmatch(r"sentence(\d+)", row.get("sentence_id") or "")
        partition = BASELINE_PARTITIONS.get(row.get("split"))
        pose_path = row.get("pose_relative_path")
        glosses, urdu = (row.get("gloss") or "").split(), (row.get("urdu_text") or "").strip()
        if not all((signer_match, sentence_match, partition, pose_path, glosses, urdu)):
            raise ValueError(f"{where}: expected baseline split, signer, sentence, pose path, glosses and Urdu.")
        clip, signer, sentence = psl_clip_identity(pose_path)
        if (signer, sentence) != (int(signer_match[1]), str(int(sentence_match[1]))):
            raise ValueError(f"{where}: pose filename disagrees with signer/sentence columns.")
        if clip in clips:
            raise ValueError(f"{where}: duplicate PSL clip {clip}.")
        if signer_owner.setdefault(signer, partition) != partition:
            raise ValueError(f"{where}: signer {signer} appears in multiple partitions.")
        if sentences.setdefault(sentence, (glosses, urdu)) != (glosses, urdu):
            raise ValueError(f"{where}: conflicting annotation for sentence {sentence}. Supply reviewed canonical annotations.")
        clips[clip] = signer
        signer_partitions[partition].add(signer)

    canonical_rows = [{"dataset_name": "psl", "sentence_id": sentence, "gloss_sequence": glosses, "urdu_text": urdu}
                      for sentence, (glosses, urdu) in sorted(sentences.items())]
    return load_annotation_rows(canonical_rows, "psl", str(path), require_urdu=True), clips, signer_partitions
