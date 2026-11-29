"""Build publication trees from the three pose extraction notebook formats."""

import csv
import filecmp
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


WIDTHS = {"isharah": 4, "psl": 2, "arsl": 2}
ALIASES = {"isharah": "isharah", "psl": "psl", "arabsign": "arsl", "arsl": "arsl"}
MOUNT = re.compile(r"(isharah|psl|arsl|arabsign)(?:[-_]?poses?)?[-_]signer(\d+)", re.I)
ISHARAH_MOUNT = re.compile(r"isharah(\d+)-poses?|signer(\d+)-isharah\d*", re.I)
ARSL_MOUNT = re.compile(r"(?:arabsign|arsl)-(\d+)-poses?", re.I)
SIGNER = re.compile(r"signer[_-]?(\d+)", re.I)
CANONICAL = re.compile(r"(\d+)_(\d+)(?:_(\d+))?")
ARSL_TAKE = re.compile(r"(.+)_iter(\d+)", re.I)
PSL_TAKE = re.compile(r"psl__signer(\d+)__sentence(\d+)__(.+)", re.I)
SENTENCE = re.compile(r"(?:sentence[_ -]?)?(\d+)", re.I)


def mount_identity(name):
    if match := MOUNT.fullmatch(name):
        return ALIASES[match[1].lower()], int(match[2])
    if match := ISHARAH_MOUNT.fullmatch(name):
        return "isharah", int(match[1] or match[2])
    if match := ARSL_MOUNT.fullmatch(name):
        return "arsl", int(match[1])
    return ALIASES.get(name.lower()), None


def active_directories(children):
    return sorted(name for name in children
                  if not name.upper().endswith("_FAILED_VALIDATION") and name.lower() != "pose_raw_pilot")


def discover_packages(input_root):
    packages = {dataset: [] for dataset in WIDTHS}
    if not input_root.is_dir():
        raise FileNotFoundError(input_root)
    for folder, children, _ in os.walk(input_root):
        path = Path(folder)
        dataset, _ = mount_identity(path.name)
        if dataset:
            packages[dataset].append(path)
            children.clear()
        else:
            children[:] = active_directories(children)
    return packages


def declared_signer(dataset, root, source):
    signers = set()
    for part in (root.name, *source.parent.relative_to(root).parts):
        declared_dataset, number = mount_identity(part)
        if declared_dataset and declared_dataset != dataset:
            raise ValueError(f"{source} is inside {declared_dataset}, configured as {dataset}")
        if number is not None:
            signers.add(number)
        if match := SIGNER.fullmatch(part):
            signers.add(int(match[1]))
    if len(signers) > 1:
        raise ValueError(f"Conflicting signer folders for {source}: {sorted(signers)}")
    return next(iter(signers), None)


def clip_identity(dataset, root, source):
    """Return signer, sentence, canonical suffix or source-specific take order."""
    stem = source.stem
    if source.suffix.lower() == ".npz":
        match = PSL_TAKE.fullmatch(stem) if dataset == "psl" else None
        if not match:
            raise ValueError(f"Unrecognized pose archive: {source}")
        with np.load(source, allow_pickle=False) as archive:
            signer = int(archive["signer_number"].item())
            sentence = int(archive["sentence_number"].item())
            if (signer, sentence) != (int(match[1]), int(match[2])) or archive["dataset_name"].item() != "psl":
                raise ValueError(f"PSL archive metadata disagrees with its filename: {source}")
        take = ("psl", match[3])
    elif match := CANONICAL.fullmatch(stem):
        signer, sentence = int(match[1]), int(match[2])
        take = ("canonical", int(match[3]) if match[3] else None)
    elif dataset == "arsl" and (match := ARSL_TAKE.fullmatch(stem)):
        signer = declared_signer(dataset, root, source)
        sentence_match = SENTENCE.fullmatch(source.parent.name)
        split = source.parent.parent.name.lower()
        if signer is None or not sentence_match or split not in {"train", "test"} or match[1] != source.parent.name:
            raise ValueError(f"Expected a signer and train/test/<sentence>/<sentence>_iterNN.npy: {source}")
        sentence = int(sentence_match[1])
        take = ("arsl", split == "test", int(match[2]))
    elif dataset == "isharah" and (match := SENTENCE.fullmatch(stem)):
        signer = declared_signer(dataset, root, source)
        if signer is None:
            raise ValueError(f"Expected a signer folder or mount for {source}")
        sentence = int(match[1])
        take = ("canonical", None)
    else:
        raise ValueError(f"Unrecognized clip filename: {source}")
    declared = declared_signer(dataset, root, source)
    if declared is not None and declared != signer:
        raise ValueError(f"Signer mismatch for {source}: folder declares signer {declared:02d}")
    return signer, sentence, take


def plan_dataset(dataset, roots, expected_signers=None):
    """Plan paths without loading pose arrays, keeping every source take."""
    groups = defaultdict(dict)
    for root in map(Path, roots):
        if not root.is_dir():
            raise FileNotFoundError(root)
        count = 0
        for folder, children, files in os.walk(root):
            children[:] = active_directories(children)
            for name in sorted(files):
                source = Path(folder) / name
                if name.lower() == "hand_source.npy" or source.suffix.lower() not in {".npy", ".npz"}:
                    continue
                signer, sentence, take = clip_identity(dataset, root, source)
                clips = groups[signer, sentence]
                if take in clips and not filecmp.cmp(clips[take], source, shallow=False):
                    raise ValueError(f"Conflicting takes: {clips[take]} and {source}")
                clips[take] = source
                count += 1
        if not count:
            raise ValueError(f"No pose files found under {root}")
    signers = {signer for signer, _ in groups}
    if not signers:
        raise ValueError(f"No pose inputs for {dataset}")
    if expected_signers is not None and len(signers) != expected_signers:
        raise ValueError(f"{dataset}: expected {expected_signers} signers, found {len(signers)}: {sorted(signers)}")

    plan = {}
    for (signer, sentence), sources in sorted(groups.items()):
        formats = {take[0] for take in sources}
        if len(formats) > 1:
            raise ValueError(f"{dataset} signer {signer} sentence {sentence} mixes extraction formats")
        padded_sentence = f"{sentence:0{WIDTHS[dataset]}d}"
        prefix = f"{signer:02d}_{padded_sentence}"
        for index, take in enumerate(sorted(sources, key=lambda take: (take[1] is not None, take[1:])), 1):
            repetition = take[1] if take[0] == "canonical" else (index if len(sources) > 1 else None)
            stem = f"{prefix}_{repetition:02d}" if repetition is not None else prefix
            destination = Path(dataset, f"signer{signer:02d}", f"sentence{padded_sentence}", f"{stem}.npy")
            plan[destination] = sources[take]
    return plan, sorted(signers)


def write_datasets(plan, output_root):
    """Stage a complete batch, including a source-to-output index for split tracking."""
    if output_root.exists():
        raise FileExistsError(f"Set OUTPUT_ROOT to a new directory: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root.parent) as temporary:
        stage = Path(temporary) / "combined"
        stage.mkdir()
        with (stage / "pose_sources.csv").open("w", encoding="utf-8", newline="") as index:
            rows = csv.writer(index)
            rows.writerow(["output", "source"])
            for relative, source in plan.items():
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                archived = source.suffix.lower() == ".npz"
                if archived:
                    with np.load(source, allow_pickle=False) as archive:
                        poses = archive["keypoints"]
                else:
                    poses = np.load(source, mmap_mode="r", allow_pickle=False)
                if poses.ndim != 2 or not poses.shape[0] or poses.shape[1] != 1662 or poses.dtype != np.float32:
                    raise ValueError(f"{source}: expected non-empty (T, 1662) float32 poses, got {poses.shape} {poses.dtype}")
                if archived:
                    np.save(target, poses, allow_pickle=False)
                else:
                    del poses  # Release the mmap before copying, including on Windows.
                    shutil.copyfile(source, target)
                rows.writerow([relative.as_posix(), source.as_posix()])
        stage.rename(output_root)
