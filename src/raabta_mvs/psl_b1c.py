"""Verified B1c session boundaries and portable Fold 0 backups."""
import csv
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from raabta_mvs.checkpointing import load_checkpoint
from raabta_mvs.feature_extraction import PALM_FEATURE_SCHEMA

PREFIX = "B1c_palm_speed_fold0_epoch"
SETTINGS = {"data.feature_schema": PALM_FEATURE_SCHEMA, "augmentation.temporal_speed.minimum": 0.70,
            "augmentation.temporal_speed.maximum": 1.40}


def verify(folder, split_hash):
    epochs = {}
    for kind in ("last", "best"):
        ck = load_checkpoint(folder / "checkpoints" / f"{kind}.pt")
        meta = ck["metadata"]
        speed = meta["training_configuration"]["augmentation"]["temporal_speed"]
        if (meta["feature_schema"]["name"] != PALM_FEATURE_SCHEMA or meta["split_manifest_hash"] != split_hash
                or meta["fold_index"] != 0 or meta["checkpoint_kind"] != kind
                or (speed["minimum"], speed["maximum"], speed["probability"]) != (0.70, 1.40, 0.4)):
            raise ValueError(f"{kind}.pt does not match B1c Fold 0.")
        epochs[kind] = ck["epoch"]
    with (folder / "logs/training_history.csv").open(encoding="utf-8-sig") as f:
        history = [int(row["epoch"]) for row in csv.DictReader(f)]
    if history != list(range(1, epochs["last"] + 1)) or epochs["best"] not in history:
        raise ValueError("Checkpoint epochs and cumulative history disagree.")
    return epochs


def restore(inputs, folder, completed, split_hash, source=None):
    if type(completed) is not int or not 0 <= completed < 60:
        raise ValueError("Set COMPLETED_EPOCHS to 0 for a fresh run or the actual saved epoch below 60.")
    if folder.exists():
        raise FileExistsError(f"Preserve the existing {folder} and use a clean session.")
    archives = list(inputs.rglob(f"{PREFIX}*.zip")) if source is None else []
    candidates = [p.parent.parent for p in inputs.rglob("last.pt") if p.parent.name == "checkpoints"] if source is None else []
    if completed == 0:
        if source or archives or candidates:
            raise ValueError("A training output is attached. Set COMPLETED_EPOCHS before resuming or detach it.")
        return []
    matches = [a for a in archives if a.name == f"{PREFIX}{completed:03d}.zip"]
    if source is None:
        options = matches or candidates
        if len(options) != 1:
            raise ValueError(f"Expected one B1c input. Set RESUME_SOURCE to the ZIP or fold_0 path. Found {options}")
        source = options[0]
    source = Path(source)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        staged = Path(temp) / "fold_0"
        if source.is_file():
            with ZipFile(source) as archive:
                for name in archive.namelist():
                    if not name.startswith("fold_0/") or ".." in Path(name).parts or "\\" in name:
                        raise ValueError("Unexpected ZIP layout. Use the original B1c ZIP.")
                archive.extractall(temp)
        else:
            shutil.copytree(source, staged, copy_function=shutil.copyfile)
        epochs = verify(staged, split_hash)
        if epochs["last"] != completed:
            raise ValueError(f"Expected epoch {completed}, found {epochs['last']}.")
        staged.rename(folder)
    return ["--resume-checkpoint", folder / "checkpoints/last.pt"]


def backup(folder, split_hash, output):
    return verified_zip(folder, output, PREFIX, verify(folder, split_hash))


def verified_zip(folder, output, prefix, epochs):
    dest = output / f"{prefix}{epochs['last']:03d}.zip"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        path = Path(temp) / dest.name
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(folder.parent))
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Backup failed CRC verification.")
        os.replace(path, dest)
    print("Verified backup", dest, epochs, flush=True)
    return dest
