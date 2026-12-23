"""Archive a PSL Hyper-GCN–MTI checkpoint pair and optionally push it to Git."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from script_setup import configure_logging

from raabta_mvs.checkpointing import load_checkpoint
from raabta_mvs.hyper_gcn_mti import HYPER_GCN_MTI
from raabta_mvs.run_provenance import compute_file_sha256

ARCHIVE_BRANCH = "psl-hyper-gcn-mti-checkpoints"
MAX_FILE_BYTES = 50 * 1024**2


def archive_run(run_folder: Path, destination: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", run_id):
        raise ValueError("RUN_ID must contain 1–64 lowercase letters, numbers, underscores or hyphens.")
    checkpoints = {kind: run_folder / "checkpoints" / f"{kind}.pt" for kind in ("last", "best")}
    saved = {}
    for kind, path in checkpoints.items():
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"{path.name} exceeds the archive's 50 MiB per-file limit.")
        saved[kind] = load_checkpoint(path)
        if saved[kind]["metadata"]["checkpoint_kind"] != kind:
            raise ValueError(f"{path} is not a {kind} checkpoint.")
    last, best = saved["last"], saved["best"]
    metadata = last["metadata"]
    if metadata.get("model_family") != HYPER_GCN_MTI or metadata["vocabulary"]["dataset_name"] != "psl":
        raise ValueError("Select a PSL Hyper-GCN–MTI run.")
    for key in ("model_family", "fold_index", "split_manifest_hash", "dataset_manifest_hash", "experiment_name"):
        if best["metadata"].get(key) != metadata.get(key):
            raise ValueError(f"Best and last checkpoints disagree on {key}.")
    if (last["epoch"] < best["epoch"] or best["epoch"] != metadata["early_stopping_state"]["best_epoch"]
            or metadata["vocabulary"]["identity"] != best["metadata"]["vocabulary"]["identity"]):
        raise ValueError("The selected best checkpoint does not match the last checkpoint's run history.")
    fold = metadata["fold_index"]
    if type(fold) is not int or fold not in range(6):
        raise ValueError(f"Unexpected PSL fold {fold!r}.")

    history = [path for name in ("training_history.csv", "training_history.jsonl")
               if (path := run_folder / "logs" / name).is_file()]
    if not history:
        raise FileNotFoundError(f"Training history was not found in {run_folder / 'logs'}.")

    manifest = {"run_id": run_id, "fold_index": fold, "split_hash": metadata["split_manifest_hash"],
                "dataset_manifest_hash": metadata["dataset_manifest_hash"],
                "feature_schema": metadata["feature_schema"]["name"], "model_family": HYPER_GCN_MTI,
                "files": {f"checkpoints/{kind}.pt": {"epoch": saved[kind]["epoch"],
                                                     "global_step": saved[kind]["global_step"],
                                                     "validation_wer": saved[kind]["metadata"]["last_validation"]["word_error_rate"],
                                                     "sha256": compute_file_sha256(path)}
                          for kind, path in checkpoints.items()},
                "best_validation_wer": best["metadata"]["best_validation_wer"]}
    status = json.loads((run_folder / "run_metadata.json").read_text(encoding="utf-8"))["summary"]
    if status["epochs_run"] != last["epoch"]:
        raise ValueError("run_metadata.json and last.pt describe different epochs.")
    manifest["run_status"] = status["status"]

    relative = Path("checkpoints/psl/hyper_gcn_mti") / run_id / f"fold_{fold}" / f"epoch_{last['epoch']:03d}"
    output = destination / relative
    if output.exists():
        old_manifest = json.loads((output / "archive.json").read_text(encoding="utf-8"))
        if old_manifest != manifest or any(compute_file_sha256(output / name) != item["sha256"]
                                           for name, item in manifest["files"].items()):
            raise FileExistsError(f"Archive {output} already exists with different content. Choose another RUN_ID.")
        return relative

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging_dir:
        staging = Path(staging_dir) / "snapshot"
        (staging / "checkpoints").mkdir(parents=True)
        (staging / "logs").mkdir()
        for path in checkpoints.values():
            shutil.copyfile(path, staging / "checkpoints" / path.name)
        for name, item in manifest["files"].items():
            if compute_file_sha256(staging / name) != item["sha256"]:
                raise ValueError("A checkpoint changed during export. Export the saved notebook version.")
        for path in history:
            shutil.copyfile(path, staging / "logs" / path.name)
        (staging / "archive.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (staging / "run_metadata.json").write_text(json.dumps({"summary": {
            "status": status["status"], "epochs_run": last["epoch"], "best_epoch": best["epoch"],
            "best_validation_wer": manifest["best_validation_wer"],
        }}, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return relative


def publish_archive(destination: Path, relative: Path, remote: str) -> bool:
    """Push a new snapshot without changing the source checkout or replacing an existing snapshot."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        work = Path(temp)

        def git(*args, capture=False):
            return subprocess.run(["git", *args], cwd=work, check=True, text=True,
                                  stdout=subprocess.PIPE if capture else None).stdout

        ref = f"refs/heads/{ARCHIVE_BRANCH}"
        git("init", "--quiet", f"--initial-branch={ARCHIVE_BRANCH}")
        git("remote", "add", "origin", remote)
        if git("ls-remote", "--heads", "origin", ref, capture=True).strip():
            git("fetch", "--quiet", "--depth=1", "origin", ref)
            git("reset", "--quiet", "--hard", "FETCH_HEAD")
        target = work / relative
        if target.exists():
            source = destination / relative
            expected = json.loads((source / "archive.json").read_text(encoding="utf-8"))
            actual = json.loads((target / "archive.json").read_text(encoding="utf-8"))
            if actual == expected and all(compute_file_sha256(target / name) == item["sha256"]
                                          for name, item in expected["files"].items()):
                return False
            raise FileExistsError(f"{relative} is already published with different content. Choose another RUN_ID.")
        shutil.copytree(destination / relative, target)
        git("add", "-f", "--", relative.as_posix())
        git("-c", "user.name=Raabta checkpoint archive", "-c", "user.email=raabta-checkpoints@users.noreply.github.com",
            "commit", "--quiet", "-m", f"Archive PSL {relative.parent.name} {relative.name}")
        git("push", "origin", f"HEAD:{ref}")
        return True


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-folder", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--publish-remote", help="Optional Git remote URL. Authenticate with a credential helper or GIT_ASKPASS.")
    args = parser.parse_args()
    relative = archive_run(args.run_folder, args.output_root, args.run_id)
    print("Saved checkpoint archive:", args.output_root / relative, flush=True)
    if args.publish_remote:
        published = publish_archive(args.output_root, relative, args.publish_remote)
        print("Published" if published else "Already published", f"{ARCHIVE_BRANCH}/{relative.as_posix()}")


if __name__ == "__main__":
    main()
