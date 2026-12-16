"""Read the take-level PSL baseline CSV as MVS annotations and signer assignments."""

import csv
import os
import re
import zipfile
from pathlib import Path, PurePosixPath

from build_dataset_manifest import IDENTIFIER_WIDTHS
from raabta_mvs.annotation_loading import load_annotation_rows
from raabta_mvs.pose_loading import DEFAULT_IDENTITY_PATTERNS, format_clip_identifier, parse_identity

BASELINE_PARTITIONS = {"train": "train", "dev": "validation", "test": "test"}
PSL_ARCHIVE_ROOT = Path("/kaggle/temp/raabta_psl_poses")


def _attached_files(root):
    for folder, directories, filenames in os.walk(root):
        signer_dirs = [name for name in directories if re.fullmatch(r"signer\d+", name, re.IGNORECASE)]
        directories[:] = sorted(set(directories) - set(signer_dirs))
        yield Path(folder), signer_dirs, sorted(filenames)


def _choose_attachment(description, candidates, required=False):
    candidates = sorted(set(candidates))
    if len(candidates) > 1:
        raise ValueError(f"Attach one {description}. Found: {', '.join(map(str, candidates))}")
    if not candidates and required:
        raise FileNotFoundError(f"No {description} found under /kaggle/input.")
    return candidates[0] if candidates else None


def materialize_psl_archive(input_root="/kaggle/input"):
    """Unpack the published PSL archive at the same path in each Kaggle session."""
    marker = PSL_ARCHIVE_ROOT / ".archive_complete"
    if marker.is_file():
        return PSL_ARCHIVE_ROOT / marker.read_text(encoding="utf-8").strip()
    archive = _choose_attachment("PSL psl.zip archive", [
        folder / "psl.zip" for folder, _, filenames in _attached_files(input_root) if "psl.zip" in filenames
    ], required=True)
    PSL_ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(PSL_ARCHIVE_ROOT)
    root = _choose_attachment("PSL signer folder tree in psl.zip", [
        folder for folder, signers, _ in _attached_files(PSL_ARCHIVE_ROOT) if signers
    ], required=True)
    marker.write_text(str(root.relative_to(PSL_ARCHIVE_ROOT)), encoding="utf-8")
    return root


def discover_psl_preparation_inputs(input_root="/kaggle/input"):
    pose_roots, archives, manifests, splits = [], [], [], []
    for folder, signers, filenames in _attached_files(input_root):
        if signers and "psl" in folder.name.lower():
            pose_roots.append(folder)
        if "psl.zip" in filenames:
            archives.append(folder / "psl.zip")
        manifests.extend(folder / name for name in filenames
                         if name in {"psl_manifest.csv", "psl_manifest_with_poses.csv", "psl_manifest_with_poses.txt"})
        if "psl_signer_independent.json" in filenames:
            splits.append(folder / "psl_signer_independent.json")
    manifest = _choose_attachment("PSL baseline manifest", manifests, required=True)
    root = _choose_attachment("unpacked PSL pose tree", pose_roots)
    source = root or _choose_attachment("PSL psl.zip archive", archives, required=True)
    if root is None:
        root = materialize_psl_archive(input_root)
    index = next((path for path in (source.parent / "pose_sources.csv", root / "pose_sources.csv") if path.is_file()), None)
    split = _choose_attachment("frozen PSL split", splits)
    return {"pose_roots": [str(root)], "pose_input_path": str(source), "baseline_manifest": str(manifest),
            "pose_source_index": str(index) if index else None, "frozen_split": str(split) if split else None}


def restore_psl_archive_if_needed(manifest_path):
    from raabta_mvs.dataset_manifest import load_manifest

    for entry in load_manifest(manifest_path):
        path = entry.get("landmark_path")
        if path and Path(path).is_relative_to(PSL_ARCHIVE_ROOT):
            materialize_psl_archive()
            break


def discover_prepared_psl_inputs(input_root="/kaggle/input"):
    """Find the three artifacts from one saved PSL prep output."""
    names = ("psl_previous.jsonl", "psl_signer_independent.json", "psl_sentence_bank.jsonl")
    folder = _choose_attachment("saved PSL prep output containing " + ", ".join(names), [
        folder for folder, _, filenames in _attached_files(input_root) if set(names).issubset(filenames)
    ], required=True)
    return tuple(str(folder / name) for name in names)


def discover_psl_resume_checkpoint(experiment_name, input_root="/kaggle/input"):
    """Find the previous saved batch for this experiment."""
    return discover_psl_checkpoint(experiment_name, "last.pt", input_root)


def discover_psl_checkpoint(experiment_name, filename, input_root="/kaggle/input"):
    return str(_choose_attachment(f"saved {experiment_name} output with checkpoints/{filename}", [
        folder / filename for folder, _, filenames in _attached_files(input_root)
        if folder.name == "checkpoints" and folder.parent.name == experiment_name and filename in filenames
    ], required=True))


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


def infer_pose_path_remapping(manifest_path, input_root="/kaggle/input"):
    """{} when the manifest's pose paths exist here; else {old_prefix: new_prefix} for the attached pose tree.

    The prepared manifest stores absolute paths from the session that built it. Another account may mount the same
    pose dataset at another path; the part from `psl/signerNN/...` onward stays the same."""
    from raabta_mvs.dataset_manifest import load_manifest

    entry = next(e for e in load_manifest(manifest_path) if e.get("landmark_path"))
    path = PurePosixPath(entry["landmark_path"])
    if Path(path).is_file():
        return {}
    parts = path.parts
    anchor = max(index for index, part in enumerate(parts) if part == "psl")
    old_prefix, relative = str(PurePosixPath(*parts[:anchor])), PurePosixPath(*parts[anchor:])
    matches = [folder for folder, signers, _ in _attached_files(input_root) if folder.name == "psl" and signers
               and (folder.parent / relative).is_file()]
    root = _choose_attachment(f"pose tree holding {relative}", [folder.parent for folder in matches], required=True)
    return {old_prefix: str(root)}


def link_prepared_cache(store, entries, input_root="/kaggle/input"):
    """Reuse an attached prepared-sequence cache (for example the PSL prep output) when its preprocessing hash matches.

    Links every attached .npz of the folder named like the store's configuration hash into the store's own cache folder
    (a writable copy is not needed: files are only read). Then counts the manifest clips whose exact cache key exists:
    the key also covers each pose file's path, size and modification time, so a different pose mount gives no hits.
    Returns {"source", "linked", "clips", "matching_keys"}; nothing is linked when no attached folder matches."""
    if store.cache_folder is None:
        return {"source": None, "linked": 0, "clips": len(entries), "matching_keys": 0}
    sources = [folder for folder, _, filenames in _attached_files(input_root)
               if folder.name == store.configuration_hash and any(name.endswith(".npz") for name in filenames)]
    linked = 0
    for source in sources:
        for path in source.glob("*.npz"):
            target = store.cache_folder / path.name
            if not target.exists():
                target.symlink_to(path)
                linked += 1
    matching = sum((store.cache_folder / f"{e['dataset_name']}_{e['clip_id']}_{store.cache_key(e)}.npz").exists()
                   for e in entries if e.get("status") == "available" and e.get("landmark_path"))
    return {"source": [str(source) for source in sources] or None, "linked": linked, "clips": len(entries), "matching_keys": matching}
