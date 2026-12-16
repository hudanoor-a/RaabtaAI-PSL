"""Small tests on a free Colab T4: half a fold, 30 epochs, validation signers only (stage 1 of bold-plan-fable.md).

Three commands, one file:

  pack    where the raw poses are (the VM): one compact pack per mini set. numpy only.
          Takes 1-5 of every sentence of the fold's training signers and every clip of its validation signers. Test
          signers are never packed. Each clip keeps the raw (frames, 1662) columns the compact 89-joint pipeline reads
          (body, both hands, the 20 face points); the other 448 face points are restored as zeros. The manifest rows and
          the sentence bank travel inside the pack.
            python scripts/colab_small_test.py pack --mini mini_a --manifest psl_previous.jsonl \\
                --sentence-bank psl_sentence_bank.jsonl --pose-root /home/ubuntu/data/raabta-psl --output mini_a.pack

  launch  on the laptop: packs `git archive HEAD` (src, configs, this script) into one self-contained Python file and runs
          it with `colab run --gpu T4` (account main = `colab`, second = `colab-1`). The Kaggle token from
          ~/.kaggle/access_token goes in with --env and is never printed. The last stdout line holds the metrics; they
          are saved to <main repository>/.helm-research/colab-runs/<name>.json next to the full log.
            python scripts/colab_small_test.py launch --variant s1_baseline --mini mini_a --seed 1 --account main
          Dry run on the laptop CPU (same remote code, local pack, no Colab, no Kaggle):
            python scripts/colab_small_test.py launch --variant s1_baseline --mini mini_a --seed 1 --local \\
                --pack /path/tiny.pack --epochs 2

  remote  inside the generated file (not called by hand): fetch the pack, restore the poses, build the split, train with
          run_experiment, then score the EMA and the plain weights of the LAST epoch on the validation signers.

Settings: configs/colab_small_test.yaml. The launcher refuses a dirty working tree, so every result names an exact commit.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
SETTINGS_PATH = "configs/colab_small_test.yaml"
PACK_MAGIC = b"RAABTA-PSL-PACK-1\n"
RAW_VALUES_PER_FRAME = 1662
RESULT_PREFIX = "SMALL_TEST_RESULT "
ACCOUNTS = {"main": "colab", "second": "colab-1", **{f"slot{n}": f"colab-{n}" for n in range(2, 10)}}   # colab-N = Google account N


# ---- pack (numpy only) ------------------------------------------------------------------------------------------

def kept_raw_columns() -> list[int]:
    """Raw columns the compact 89-joint pipeline reads: body (x, y, z, visibility), both hands, 20 face points."""
    sys.path.insert(0, str(REPOSITORY / "src"))
    from raabta_mvs.landmark_schema import BODY, COMPACT_FACE_MESH_POINTS, FACE, LEFT_HAND, RIGHT_HAND
    columns = list(range(BODY.value_slice.start, RIGHT_HAND.value_slice.stop))
    assert LEFT_HAND.value_slice.start == BODY.value_slice.stop and RIGHT_HAND.value_slice.start == LEFT_HAND.value_slice.stop
    for point in COMPACT_FACE_MESH_POINTS:
        columns.extend(range(FACE.first_value + 3 * point, FACE.first_value + 3 * point + 3))
    return columns


def relative_pose_path(landmark_path: str) -> str:
    """'.../psl/signer01/sentence0001/01_0001_01.npy' -> 'psl/signer01/sentence0001/01_0001_01.npy'."""
    parts = Path(landmark_path).parts
    anchor = max(index for index, part in enumerate(parts) if part == "psl")
    return str(Path(*parts[anchor:]))


def select_pack_rows(rows: list[dict], design: dict, fold: int, training_takes: int, sentences: set | None = None,
                     validation_takes: int | None = None) -> tuple[list[dict], dict]:
    """Manifest rows of one mini set: training signers' takes 1..training_takes, every validation clip. Never test signers."""
    signers = design["folds"][fold]
    training, validation, test = set(signers["train"]), set(signers["validation"]), set(signers["test"])
    chosen = []
    for row in rows:
        if row.get("dataset_name") != "psl" or row.get("status") != "available" or row["signer_id"] in test:
            continue
        if sentences is not None and str(row["sentence_id"]) not in sentences:
            continue
        if row["signer_id"] in training and int(row["repetition_id"]) <= training_takes:
            chosen.append(row)
        elif row["signer_id"] in validation and (validation_takes is None or int(row["repetition_id"]) <= validation_takes):
            chosen.append(row)
    assert not {row["signer_id"] for row in chosen} & test
    return chosen, {"train": sorted(training), "validation": sorted(validation), "test_never_packed": sorted(test)}


def shuffle_bytes(values) -> bytes:
    """Byte planes of float32 values (compresses about 20% better than the plain bytes)."""
    import numpy as np
    return np.ascontiguousarray(np.ascontiguousarray(values, dtype=np.float32).view(np.uint8).reshape(-1, 4).T).tobytes()


def unshuffle_bytes(data: bytes, frames: int, width: int):
    import numpy as np
    return np.frombuffer(data, dtype=np.uint8).reshape(4, -1).T.copy().view(np.float32).reshape(frames, width)


def build_pack(arguments) -> int:
    import numpy as np
    settings = read_settings()
    mini = settings["mini_sets"][arguments.mini]
    rows = [json.loads(line) for line in Path(arguments.manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    design = json.loads((REPOSITORY / settings["fold_file"]).read_text(encoding="utf-8"))
    sentences = set(arguments.sentences.split(",")) if arguments.sentences else None
    chosen, signers = select_pack_rows(rows, design, mini["fold"], arguments.training_takes or settings["training_takes"], sentences,
                                       arguments.validation_takes)
    columns = kept_raw_columns()
    clips, blobs, offset, started = [], [], 0, time.time()
    for number, row in enumerate(chosen, 1):
        relative = relative_pose_path(row["landmark_path"])
        raw = np.load(Path(arguments.pose_root) / relative)
        if raw.ndim != 2 or raw.shape[1] != RAW_VALUES_PER_FRAME or raw.dtype != np.float32:
            raise ValueError(f"{relative}: expected float32 (frames, {RAW_VALUES_PER_FRAME}), found {raw.dtype} {raw.shape}")
        blob = zlib.compress(shuffle_bytes(raw[:, columns]), 6)
        clips.append({"relative_path": relative, "frames": int(raw.shape[0]), "offset": offset, "length": len(blob)})
        blobs.append(blob)
        offset += len(blob)
        if number % 500 == 0:
            print(f"packed {number}/{len(chosen)} clips, {offset / 1e6:.0f} MB, {time.time() - started:.0f} s", flush=True)
    header = {"format": 1, "mini_set": arguments.mini, "fold": mini["fold"], "signers": signers, "columns": columns,
              "raw_values_per_frame": RAW_VALUES_PER_FRAME, "training_takes": arguments.training_takes or settings["training_takes"],
              "sentences": sorted(sentences) if sentences else "all", "clips": clips, "manifest": chosen,
              "sentence_bank": [json.loads(line) for line in Path(arguments.sentence_bank).read_text(encoding="utf-8").splitlines() if line.strip()]}
    encoded = json.dumps(header, ensure_ascii=False).encode("utf-8")
    with open(arguments.output, "wb") as handle:
        handle.write(PACK_MAGIC + struct.pack("<Q", len(encoded)) + encoded)
        for blob in blobs:
            handle.write(blob)
    print(json.dumps({"pack": str(arguments.output), "clips": len(clips), "bytes": Path(arguments.output).stat().st_size,
                      "signers": signers, "seconds": round(time.time() - started, 1)}), flush=True)
    return 0


def read_pack_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as handle:
        if handle.read(len(PACK_MAGIC)) != PACK_MAGIC:
            raise ValueError(f"{path} is not a small-test pack")
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length).decode("utf-8"))
    return header, len(PACK_MAGIC) + 8 + length


def restore_pack(path: Path, pose_root: Path, workers: int = 4) -> dict:
    """Write every clip back as a (frames, 1662) float32 .npy under pose_root; returns the header with rewritten paths."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    header, start = read_pack_header(path)
    columns = np.asarray(header["columns"])
    data = memoryview(Path(path).read_bytes())[start:]

    def restore(clip):
        values = unshuffle_bytes(zlib.decompress(data[clip["offset"]:clip["offset"] + clip["length"]]), clip["frames"], len(columns))
        full = np.zeros((clip["frames"], header["raw_values_per_frame"]), dtype=np.float32)
        full[:, columns] = values
        target = pose_root / clip["relative_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, full)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(restore, header["clips"]))
    for row in header["manifest"]:
        row["landmark_path"] = str(pose_root / relative_pose_path(row["landmark_path"]))
    return header


# ---- launch (laptop, standard library only) ---------------------------------------------------------------------

def read_settings() -> dict:
    import yaml
    return yaml.safe_load((REPOSITORY / SETTINGS_PATH).read_text(encoding="utf-8"))


def git(*arguments: str) -> str:
    return subprocess.run(["git", "-C", str(REPOSITORY), *arguments], check=True, capture_output=True, text=True).stdout.strip()


def build_remote_script(spec: dict) -> str:
    archive = subprocess.run(["git", "-C", str(REPOSITORY), "archive", "--format=tar.gz", spec["commit"], "src", "configs",
                              "scripts/colab_small_test.py"], check=True, capture_output=True).stdout
    return (f"# Generated by scripts/colab_small_test.py launch for commit {spec['commit']}. Self-contained small test.\n"
            "import base64, io, json, sys, tarfile\nfrom pathlib import Path\n"
            f"SPEC = json.loads({json.dumps(json.dumps(spec))})\n"
            f"PAYLOAD = {base64.b64encode(archive).decode('ascii')!r}\n"
            "root = Path(SPEC['work_folder']) / 'code'\nroot.mkdir(parents=True, exist_ok=True)\n"
            "tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode='r:gz').extractall(root, filter='data')\n"
            "sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]\n"
            "import colab_small_test\nsys.exit(colab_small_test.run_remote(SPEC, root))\n")


def main_repository_root() -> Path:
    common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir"))
    return common.parent


def launch(arguments) -> int:
    settings = read_settings()
    if arguments.variant not in settings["variants"]:
        raise SystemExit(f"unknown variant {arguments.variant!r}; known: {sorted(settings['variants'])}")
    if arguments.mini not in settings["mini_sets"]:
        raise SystemExit(f"unknown mini set {arguments.mini!r}; known: {sorted(settings['mini_sets'])}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the working tree has uncommitted changes: commit first, so the run names an exact commit.")
    commit = git("rev-parse", "HEAD")
    name = arguments.name or f"{arguments.variant}_{arguments.mini}_seed{arguments.seed}_{commit[:7]}" + ("_local" if arguments.local else "")
    work = Path(tempfile.mkdtemp(prefix="raabta-small-test-")) if arguments.local else Path("/content/raabta_small_test")
    spec = {"name": name, "commit": commit, "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "variant": arguments.variant,
            "mini_set": arguments.mini, "seed": arguments.seed, "work_folder": str(work), "require_gpu": not arguments.local,
            "local_pack": str(Path(arguments.pack).resolve()) if arguments.pack else None, "epochs": arguments.epochs,
            "clip_limit": arguments.clip_limit, "account": None if arguments.local else arguments.account}
    if arguments.local and not arguments.pack:
        raise SystemExit("--local needs --pack (a pack file on this machine).")
    script_folder = Path(tempfile.mkdtemp(prefix="raabta-small-test-script-"))
    script = script_folder / f"{name}.py"
    script.write_text(build_remote_script(spec), encoding="utf-8")
    if arguments.local:
        command = [sys.executable, str(script)]
        environment = dict(os.environ)
    else:
        token_file = Path.home() / ".kaggle" / "access_token"
        if not token_file.is_file():
            raise SystemExit("~/.kaggle/access_token is missing (needed to download the pack on Colab).")
        command = [ACCOUNTS[arguments.account], "run", "--gpu", "T4", "--timeout", "900",
                   "--env", "KAGGLE_API_TOKEN=" + token_file.read_text(encoding="utf-8").strip(), str(script)]
        environment = dict(os.environ)
    output_folder = main_repository_root() / ".helm-research" / "colab-runs"
    output_folder.mkdir(parents=True, exist_ok=True)
    log_path = output_folder / f"{name}.log"
    print(f"small test {name}: commit {commit}, {'local CPU dry run' if arguments.local else 'Colab T4 (' + arguments.account + ' account)'}",
          flush=True)
    result, started = None, time.time()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=environment) as process, \
            log_path.open("w", encoding="utf-8") as log:
        for line in process.stdout:
            log.write(line)
            log.flush()
            if line.startswith(RESULT_PREFIX):
                result = json.loads(line[len(RESULT_PREFIX):])
            else:
                print(line, end="", flush=True)
        status = process.wait()
    shutil.rmtree(script_folder, ignore_errors=True)
    if result is None:
        print(f"no result line (exit {status}); log: {log_path}", flush=True)
        return status or 1
    result["launcher"] = {"exit_status": status, "wall_seconds_including_vm": round(time.time() - started, 1), "log": str(log_path)}
    (output_folder / f"{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summarise_result(result), ensure_ascii=False), flush=True)
    print(f"saved {output_folder / (name + '.json')}", flush=True)
    return status


def summarise_result(result: dict) -> dict:
    scores = result.get("validation", {})
    return {"name": result["name"], "status": result.get("training_status"), "epochs": result.get("epochs_run"),
            "seconds_per_epoch": result.get("seconds_per_epoch_median"),
            **{f"wer_{kind}": (scores.get(kind) or {}).get("word_error_rate") for kind in ("ema", "plain", "ema_mirrored")},
            **{f"wer_by_signer_{kind}": (scores.get(kind) or {}).get("word_error_rate_by_signer") for kind in ("ema", "plain")}}


# ---- remote (Colab, or the laptop for a dry run) ----------------------------------------------------------------

def say(started: float, message: str) -> None:
    print(f"[{time.time() - started:7.1f} s] {message}", flush=True)


def fetch_pack(spec: dict, settings: dict, work: Path, started: float) -> Path:
    if spec.get("local_pack"):
        return Path(spec["local_pack"])
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("KAGGLE_API_TOKEN is not set (the launcher passes it with colab run --env).")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle==2.2.5"], check=True)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    name = settings["mini_sets"][spec["mini_set"]]["pack_file"]
    folder = work / "pack"
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            api.dataset_download_file(settings["pack_dataset"], name, path=str(folder), quiet=True)
            break
        except Exception as error:   # rate limits: wait and retry
            say(started, f"pack download attempt {attempt + 1} failed: {type(error).__name__}")
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError("the pack could not be downloaded from Kaggle")
    zipped = folder / f"{name}.zip"
    if zipped.exists():   # Kaggle may send a large file zipped
        import zipfile
        with zipfile.ZipFile(zipped) as archive:
            archive.extractall(folder)
        zipped.unlink()
    return folder / name


def as_override(key: str, value) -> str:
    return f"{key}={json.dumps(value)}"


def run_remote(spec: dict, root: Path) -> int:
    started = time.time()
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout, force=True)
    import torch
    global REPOSITORY
    REPOSITORY = root
    settings = read_settings()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    say(started, f"small test {spec['name']} | commit {spec['commit']} ({spec['branch']}) | torch {torch.__version__} | GPU {gpu}")
    if spec["require_gpu"] and gpu is None:
        raise RuntimeError("no CUDA GPU in this session: nothing was trained.")
    deadline = started + 60 * (settings["time_limit_minutes"] - settings["scoring_reserve_minutes"])
    work = Path(spec["work_folder"])
    pack = fetch_pack(spec, settings, work, started)
    timings = {"pack_ready_seconds": round(time.time() - started, 1), "pack_bytes": pack.stat().st_size}
    say(started, f"pack {pack.name}: {pack.stat().st_size / 1e6:.0f} MB")
    header = restore_pack(pack, work / "poses")
    timings["poses_restored_seconds"] = round(time.time() - started, 1)
    mini = settings["mini_sets"][spec["mini_set"]]
    if header["fold"] != mini["fold"] or header["mini_set"] != spec["mini_set"]:
        raise RuntimeError(f"pack is for {header['mini_set']} fold {header['fold']}, not {spec['mini_set']} fold {mini['fold']}")
    say(started, f"restored {len(header['clips'])} clips of signers {sorted({row['signer_id'] for row in header['manifest']})}")

    from raabta_mvs.configuration import load_training_configuration
    from raabta_mvs.dataset_splitting import (PARTITIONS, SPLIT_FORMAT_VERSION, assign_clips, check_split_leakage, compute_split_hash,
                                              write_split_manifest)
    from raabta_mvs.run_provenance import compute_json_hash
    data_folder = work / "data"
    data_folder.mkdir(parents=True, exist_ok=True)
    manifest_path, bank_path, split_path = data_folder / "manifest.jsonl", data_folder / "sentence_bank.jsonl", data_folder / "split.json"
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in header["manifest"]), encoding="utf-8")
    bank_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in header["sentence_bank"]), encoding="utf-8")
    # One fold, the real fold index, an empty test partition: the fold's test signers are not in the pack at all.
    design = json.loads((root / settings["fold_file"]).read_text(encoding="utf-8"))
    signers = design["folds"][mini["fold"]]
    if set(signers["test"]) & {row["signer_id"] for row in header["manifest"]}:
        raise RuntimeError("test-signer clips reached the small test: stopping.")
    partition = {"fold_index": mini["fold"], "train": sorted(signers["train"]), "validation": sorted(signers["validation"]), "test": []}
    clips = assign_clips(header["manifest"], partition, None, "grouped_cross_validation")
    fold = {"fold_index": mini["fold"], "signers": {name: partition[name] for name in PARTITIONS}, "clips": clips,
            "clip_counts": {name: len(clips[name]) for name in PARTITIONS}}
    check_split_leakage(fold, header["manifest"], "grouped_cross_validation")
    split = {"format_version": SPLIT_FORMAT_VERSION, "dataset_name": "psl", "protocol": "grouped_cross_validation", "seed": design["seed"],
             "folds": [fold], "source": f"{settings['fold_file']} fold {mini['fold']}, small test without its test signers",
             "manifest_clip_inventory_hash": compute_json_hash(sorted(row["clip_id"] for row in header["manifest"]))}
    split["split_hash"] = compute_split_hash(split)
    write_split_manifest(split, split_path)
    if fold["clips"]["test"]:
        raise RuntimeError("the small-test split has a test partition: stopping.")
    variant = settings["variants"][spec["variant"]]
    overrides = [as_override(key, value) for key, value in settings["fixed_overrides"].items()]
    overrides += [as_override(key, value) for key, value in (variant.get("overrides") or {}).items()]
    overrides += [as_override(key, value) for key, value in {
        "experiment.name": "SMALL_TEST", "experiment.output_root": str(work / "runs"), "experiment.seed": spec["seed"],
        "data.manifest_path": str(manifest_path), "data.split_manifest_path": str(split_path), "data.fold_index": mini["fold"],
        "data.sentence_bank_path": str(bank_path), "data.label_exclusion_list_path": str(root / settings["label_exclusions"]),
        "data.cache_folder": str(work / "cache"), "data.pose_path_remapping": {},
        "training.device": "cuda" if gpu else "cpu"}.items()]
    if spec.get("epochs"):   # dry runs: fewer epochs, warm-up kept shorter than the run
        overrides.append(as_override("training.maximum_epochs", spec["epochs"]))
        overrides.append(as_override("training.warmup_epochs", min(settings["fixed_overrides"]["training.warmup_epochs"], spec["epochs"] - 1)))
    if spec.get("clip_limit"):
        overrides.append(as_override("data.clip_limit_per_partition", spec["clip_limit"]))
    if gpu is None:
        overrides += [as_override("data.num_workers", 0), as_override("data.persistent_workers", False)]
    configuration = load_training_configuration(root / variant["config"], overrides)
    say(started, f"training {spec['variant']} on {spec['mini_set']} (fold {mini['fold']}), seed {spec['seed']}, "
                 f"{configuration['training']['maximum_epochs']} epochs; validation signers {fold['signers']['validation']}")
    timings["setup_seconds"] = round(time.time() - started, 1)

    from raabta_mvs.experiment_pipeline import run_experiment
    run = run_experiment(configuration, session_deadline_at=deadline)
    timings["training_finished_seconds"] = round(time.time() - started, 1)
    experiment = Path(configuration["experiment"]["output_root"]) / configuration["experiment"]["name"]
    history = [json.loads(line) for line in (experiment / "logs" / "training_history.jsonl").read_text(encoding="utf-8").splitlines()]
    say(started, f"training {run['summary']['status']} after {run['summary']['epochs_run']} epochs; scoring the last epoch")
    validation = score_last_epoch(configuration, experiment, torch.device("cuda" if gpu else "cpu"),
                                  mirrored=bool(settings.get("mirrored_validation_score")))
    durations = sorted(row["epoch_duration_seconds"] for row in history)
    summary_path = experiment / "dataset_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    result = {
        "name": spec["name"], "commit": spec["commit"], "branch": spec["branch"], "variant": spec["variant"],
        "variant_recipe": variant, "mini_set": spec["mini_set"], "fold": mini["fold"], "seed": spec["seed"], "gpu": gpu,
        "torch": torch.__version__, "account": spec.get("account"),
        "signers": {"train": fold["signers"]["train"], "validation": fold["signers"]["validation"],
                    "test_never_loaded": signers["test"]},
        "clips": {"packed": len(header["clips"]), "training_used": summary.get("training_clips"),
                  "validation": summary.get("validation_clips"), "validation_failed_inputs": summary.get("validation_failed_inputs"),
                  "training_excluded": summary.get("exclusions", {}).get("train")},
        "training_status": run["summary"]["status"], "epochs_run": run["summary"]["epochs_run"],
        "trainable_parameters": run["trainable_parameters"], "training_seconds": run["summary"]["training_seconds"],
        "seconds_per_epoch_median": durations[len(durations) // 2], "seconds_per_epoch_mean": round(sum(durations) / len(durations), 2),
        "timings": dict(timings, total_seconds=round(time.time() - started, 1)),
        "validation": validation,
        "validation_curve_ema": [{"epoch": row["epoch"], "wer": row["validation_wer"],
                                  "wer_by_signer": json.loads(row["validation_wer_by_signer"])} for row in history if row["validation_wer"] is not None],
        "configuration_overrides": overrides,
    }
    print(RESULT_PREFIX + json.dumps(result, ensure_ascii=False), flush=True)
    return 0


def score_last_epoch(configuration: dict, experiment: Path, device, mirrored: bool = False) -> dict:
    """Validation WER (greedy, overall, per signer, verified-only) and sentence accuracy for the EMA and the plain weights
    of the last epoch (both held in last.pt). Only train and validation partitions are prepared. With `mirrored`, the
    EMA weights (plain without EMA) are also scored on the validation clips mirrored left-right ("<kind>_mirrored": a
    left-handed signer; the stress test gave 91% WER there for v2)."""
    import torch
    from raabta_mvs.data_augmentation import mirror_only_augmentation
    from raabta_mvs.dataset import MVSDataset
    from raabta_mvs.evaluation import load_model_bundle
    from raabta_mvs.experiment_pipeline import build_data_loader, build_sentence_bank, prepare_experiment_data
    from raabta_mvs.training import evaluate_loader, select_mixed_precision
    bundle = load_model_bundle(experiment / "checkpoints" / "last.pt", device)
    data = prepare_experiment_data(configuration, ("train", "validation"))
    dataset = MVSDataset(data.validation_entries, data.store, bundle.schema, bundle.standardizer, bundle.vocabulary, None,
                         configuration["experiment"]["seed"])
    loader, _ = build_data_loader(dataset, configuration["data"]["validation_batch_size"], False, configuration, device)
    bank, _, _ = build_sentence_bank(configuration, data, bundle.vocabulary)
    autocast_dtype, _ = select_mixed_precision(configuration["training"]["mixed_precision"], device)
    weights = {"plain": None}
    last = torch.load(experiment / "checkpoints" / "last.pt", map_location=device, weights_only=True)
    if last.get("weight_average_state_dict"):
        weights["ema"] = last["weight_average_state_dict"]["shadow"]
    raw = {key: value.detach().clone() for key, value in bundle.model.state_dict().items()}
    passes = [(kind, state, loader) for kind, state in weights.items()]
    if mirrored:
        flipped = MVSDataset(data.validation_entries, data.store, bundle.schema, bundle.standardizer, bundle.vocabulary,
                             mirror_only_augmentation(), configuration["experiment"]["seed"])
        flipped_loader, _ = build_data_loader(flipped, configuration["data"]["validation_batch_size"], False, configuration, device)
        kind = "ema" if "ema" in weights else "plain"
        passes.append((f"{kind}_mirrored", weights[kind], flipped_loader))
    scores = {}
    for kind, state, scored_loader in passes:
        bundle.model.load_state_dict(state if state is not None else raw)
        metrics = evaluate_loader(bundle.model, scored_loader, bundle.vocabulary, bank, device, autocast_dtype, data.validation_failed_entries,
                                  data.flagged_clip_ids or None)
        scores[kind] = {key: metrics.get(key) for key in ("word_error_rate", "word_error_rate_by_signer", "verified_word_error_rate",
                                                          "sentence_accuracy", "exact_gloss_sequence_accuracy", "clips", "failed_inputs",
                                                          "verified_clips")}
    return scores


# ---- command line -----------------------------------------------------------------------------------------------

def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="build one mini-set pack where the raw poses are")
    pack.add_argument("--mini", required=True)
    pack.add_argument("--manifest", required=True)
    pack.add_argument("--sentence-bank", required=True)
    pack.add_argument("--pose-root", required=True, help="folder that holds psl/signerNN/...")
    pack.add_argument("--output", required=True)
    pack.add_argument("--training-takes", type=int, help="default: training_takes in the settings")
    pack.add_argument("--validation-takes", type=int, help="tiny dry-run packs only (default: every validation clip)")
    pack.add_argument("--sentences", help="comma-separated sentence ids (tiny dry-run packs only)")
    launcher = commands.add_parser("launch", help="run one small test on Colab (or --local on this CPU)")
    launcher.add_argument("--variant", required=True)
    launcher.add_argument("--mini", required=True)
    launcher.add_argument("--seed", type=int, required=True)
    launcher.add_argument("--account", choices=sorted(ACCOUNTS), default="main")
    launcher.add_argument("--name")
    launcher.add_argument("--local", action="store_true", help="dry run with this machine's Python instead of Colab")
    launcher.add_argument("--pack", help="local pack file (with --local)")
    launcher.add_argument("--epochs", type=int, help="dry runs only: fewer epochs")
    launcher.add_argument("--clip-limit", type=int, help="dry runs only: data.clip_limit_per_partition")
    parsed = parser.parse_args(arguments)
    return build_pack(parsed) if parsed.command == "pack" else launch(parsed)


if __name__ == "__main__":
    sys.exit(main())
