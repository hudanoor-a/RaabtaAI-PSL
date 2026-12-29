"""Kaggle input checks for B1a epoch 60 and portable B2 training state."""
import csv
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

from raabta_mvs.checkpointing import compute_checkpoint_identity, load_checkpoint
from raabta_mvs.feature_extraction import PALM_FEATURE_SCHEMA
from raabta_mvs.psl_b1c import verified_zip

SOURCE_EPOCH = 60
SOURCE_ID = "23a8c5ae00a5467e"
PREFIX = "B2_residual_hands_fold0_epoch"
SETTINGS = {"data.feature_schema": PALM_FEATURE_SCHEMA, "model.residual_hand_mlp": True}


def verify(folder, split_hash):
    epochs = {}
    for kind in ("last", "best"):
        ck = load_checkpoint(folder / "checkpoints" / f"{kind}.pt")
        meta = ck["metadata"]
        if (meta["initialized_from"]["identity"] != SOURCE_ID or meta["split_manifest_hash"] != split_hash
                or meta["fold_index"] != 0 or not meta["model_configuration"].get("residual_hand_mlp")
                or meta["checkpoint_kind"] != kind):
            raise ValueError("Expected B2 Fold 0 checkpoints initialized from B1a epoch 60.")
        epochs[kind] = ck["epoch"]
    with (folder / "logs/training_history.csv").open(encoding="utf-8-sig") as f:
        history = [int(row["epoch"]) for row in csv.DictReader(f)]
    if history != list(range(1, epochs["last"] + 1)) or epochs["best"] not in history:
        raise ValueError("Checkpoint epochs and B2 history disagree.")
    return epochs


def backup(folder, split_hash, output):
    return verified_zip(folder, output, PREFIX, verify(folder, split_hash))


def prepare(inputs, folder, split_hash, completed=0, source=None):
    if folder.exists() or type(completed) is not int or not 0 <= completed < 20:
        raise ValueError("Use a clean session and set COMPLETED_EPOCHS to 0 through 19.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    if completed:
        archives = list(inputs.rglob(f"{PREFIX}{completed:03d}.zip"))
        candidates = [p.parent.parent for p in inputs.rglob("last.pt") if p.parent.name == "checkpoints"]
        choices = [Path(source)] if source else archives or candidates
        if len(choices) != 1:
            raise ValueError("Set SOURCE to the B2 ZIP or extracted fold_0 directory.")
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            staged = Path(tmp) / "fold_0"
            if choices[0].is_file():
                with ZipFile(choices[0]) as z:
                    if any(not n.startswith("fold_0/") or ".." in Path(n).parts or chr(92) in n for n in z.namelist()):
                        raise ValueError("Unexpected ZIP layout.")
                    z.extractall(tmp)
            else:
                shutil.copytree(choices[0], staged, copy_function=shutil.copyfile)
            if verify(staged, split_hash)["last"] != completed:
                raise ValueError("B2 resume epoch mismatch.")
            staged.rename(folder)
        return ["--resume-checkpoint", folder / "checkpoints/last.pt"]

    root = Path(source) if source else inputs
    files = [root] if root.is_file() else list(root.rglob("*.pt")) + list(root.rglob("*.zip"))
    for file in files:
        path = file
        if file.suffix == ".zip":
            with ZipFile(file) as z:
                for member in z.infolist():
                    if Path(member.filename).name == "last.pt":
                        path = folder.parent / "B1a_epoch060.pt"
                        with z.open(member) as src, path.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        if compute_checkpoint_identity(path) == SOURCE_ID:
                            break
                else:
                    continue
        if compute_checkpoint_identity(path) == SOURCE_ID:
            ck = load_checkpoint(path)
            if ck["epoch"] == SOURCE_EPOCH and ck["metadata"]["split_manifest_hash"] == split_hash:
                print("Verified B1a Fold 0 epoch 60", SOURCE_ID, path)
                return ["--initialize-from", path]
    raise ValueError("Attach Notebook 09 palm Fold 0 epoch 60 last.pt or its ZIP. Expected " + SOURCE_ID)
