"""One arm of the full-size hand-shape comparison on a free Colab T4, with the SAME code path as the Kaggle sessions.

Used when a Kaggle GPU slot is not free. The Colab VM gets:
  - the training code of the code commit (git archive of src, scripts, configs) with REPOSITORY_COMMIT.txt,
  - a pack of the raw poses (every clip of the manifest, the raw columns the compact pipeline and the bank matcher read;
    the other 448 face points are zeros), built once on the VM and stored as a private Kaggle dataset,
  - a folder laid out like /kaggle/input: the prep output (manifest, fixed sentence bank) and the pose tree under the
    same relative paths, so scripts/run_full_compare_session.py finds and remaps everything as on Kaggle.
It runs run_full_compare_session.py for ONE run (<arm>:<fold>) on GPU 0, from scratch (no resume), then uploads the
working folder (summaries, logs, plots, checkpoints, evaluation; not the clip cache) as a private Kaggle dataset
justletmehaveaname/raabta-v3-handshape-<arm>-fold-<k>-colab and prints a result line.

  pack    (VM, numpy only)
            python scripts/colab_full_fold.py pack --manifest psl_previous.jsonl --sentence-bank psl_sentence_bank.jsonl \\
                --team-split psl_signer_independent.json --pose-root /home/ubuntu/data/raabta-psl --output full.pack
  launch  (laptop: only git and the colab client)
            python scripts/colab_full_fold.py launch --run a0:2 --account main --code-commit <sha>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))
OWNER = "justletmehaveaname"
PACK_DATASET = f"{OWNER}/raabta-psl-full-pose-pack"
PACK_FILE = "psl_full.pack"
PACK_MAGIC = b"RAABTA-PSL-FULL-PACK-1\n"
RAW_VALUES_PER_FRAME = 1662
RESULT_PREFIX = "FULL_FOLD_RESULT "
# Runs scripts/run_full_compare_session.py of the UNCHANGED code commit with another seed: COMMON_OVERRIDES is built at
# import, so the experiment.seed entry is replaced in that list before main() builds the commands.
# argv: <seed> <path of run_full_compare_session.py> <its arguments...>
SEED_WRAPPER = """import sys
from pathlib import Path
seed, script, arguments = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
sys.path.insert(0, str(script.parent))
import run_full_compare_session as session
found = [index for index, value in enumerate(session.COMMON_OVERRIDES) if value.startswith("experiment.seed=")]
if len(found) != 1:
    raise SystemExit("STOP: expected exactly one experiment.seed entry in COMMON_OVERRIDES")
before = session.COMMON_OVERRIDES[found[0]]
session.COMMON_OVERRIDES[found[0]] = f"experiment.seed={seed}"
session.SEED = seed
print(f"seed override: {before} -> experiment.seed={seed}", flush=True)
sys.exit(session.main(arguments))
"""
# Checks one run's saved outputs and its seed; the same text runs in the Kaggle seed notebooks.
OUTPUT_CHECK = """def check_outputs(working, arm, fold, seed, smoke):
    import yaml
    from pathlib import Path
    working = Path(working)
    experiment = working / "raabta_mvs" / f"PSL_V3_{arm.upper()}_FOLD{fold}"
    wanted = [working / f"{arm}_fold{fold}_summary.json", working / f"{arm}_fold{fold}.log",
              working / ("session_summary_smoke.json" if smoke else "session_summary.json"),
              experiment / "resolved_config.yaml", experiment / "logs" / "training_history.csv", experiment / "checkpoints" / "best.pt"]
    wanted += [experiment / "evaluation" / part / name for part in ("validation", "test")
               for name in ("metrics.json", "per_signer_metrics.csv", "per_sentence_metrics.csv", "predictions.jsonl")]
    missing = [str(path) for path in wanted if not path.is_file()]
    config = experiment / "resolved_config.yaml"
    found_seed = yaml.safe_load(config.read_text())["experiment"]["seed"] if config.is_file() else None
    return {"run": f"{arm}:{fold}", "missing": missing, "resolved_seed": found_seed, "seed_ok": found_seed == seed}
"""
ACCOUNTS = {"main": "colab", "second": "colab-1", **{f"slot{n}": f"colab-{n}" for n in range(2, 10)}}
POSE_MOUNT = "raabtaai-psl-poses-by-sentence"      # folder name under the input root, as on Kaggle
PREP_FOLDER = "6-psl-data-prep/raabta_mvs_data/psl"


def build_pack(arguments) -> int:
    import numpy as np
    from colab_small_test import kept_raw_columns, relative_pose_path, shuffle_bytes
    rows = [json.loads(line) for line in Path(arguments.manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    columns = kept_raw_columns()
    clips, offset, started = [], 0, time.time()
    with open(arguments.output + ".body", "wb") as body:
        for number, row in enumerate(rows, 1):
            if row.get("status") != "available" or not row.get("landmark_path"):
                continue
            relative = relative_pose_path(row["landmark_path"])
            raw = np.load(Path(arguments.pose_root) / relative)
            if raw.ndim != 2 or raw.shape[1] != RAW_VALUES_PER_FRAME or raw.dtype != np.float32:
                raise ValueError(f"{relative}: expected float32 (frames, {RAW_VALUES_PER_FRAME}), found {raw.dtype} {raw.shape}")
            blob = zlib.compress(shuffle_bytes(raw[:, columns]), 6)
            clips.append({"relative_path": relative, "frames": int(raw.shape[0]), "offset": offset, "length": len(blob)})
            body.write(blob)
            offset += len(blob)
            if number % 1000 == 0:
                print(f"packed {number}/{len(rows)} clips, {offset / 1e6:.0f} MB, {time.time() - started:.0f} s", flush=True)
    header = {"format": 1, "columns": columns, "raw_values_per_frame": RAW_VALUES_PER_FRAME, "clips": clips, "manifest": rows,
              "sentence_bank_text": Path(arguments.sentence_bank).read_text(encoding="utf-8"),
              "team_split_text": Path(arguments.team_split).read_text(encoding="utf-8") if arguments.team_split else "{}"}
    encoded = json.dumps(header, ensure_ascii=False).encode("utf-8")
    with open(arguments.output, "wb") as handle, open(arguments.output + ".body", "rb") as body:
        handle.write(PACK_MAGIC + struct.pack("<Q", len(encoded)) + encoded)
        while chunk := body.read(1 << 24):
            handle.write(chunk)
    os.remove(arguments.output + ".body")
    print(json.dumps({"pack": arguments.output, "clips": len(clips), "manifest_rows": len(rows), "bytes": Path(arguments.output).stat().st_size,
                      "seconds": round(time.time() - started, 1)}), flush=True)
    return 0


def restore_pack(path: Path, input_root: Path, workers: int = 4) -> dict:
    """Pose tree under <input_root>/raabtaai-psl-poses-by-sentence/psl/..., prep files under <input_root>/6-psl-data-prep/..."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from colab_small_test import unshuffle_bytes
    with open(path, "rb") as handle:
        if handle.read(len(PACK_MAGIC)) != PACK_MAGIC:
            raise ValueError(f"{path} is not a full pose pack")
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length).decode("utf-8"))
        start = len(PACK_MAGIC) + 8 + length
    columns = np.asarray(header["columns"])
    data = memoryview(Path(path).read_bytes())[start:]
    poses = input_root / POSE_MOUNT

    def restore(clip):
        values = unshuffle_bytes(zlib.decompress(data[clip["offset"]:clip["offset"] + clip["length"]]), clip["frames"], len(columns))
        full = np.zeros((clip["frames"], header["raw_values_per_frame"]), dtype=np.float32)
        full[:, columns] = values
        target = poses / clip["relative_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, full)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(restore, header["clips"]))
    prep = input_root / PREP_FOLDER
    prep.mkdir(parents=True, exist_ok=True)
    (prep / "psl_previous.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in header["manifest"]), encoding="utf-8")
    (prep / "psl_sentence_bank.jsonl").write_text(header["sentence_bank_text"], encoding="utf-8")
    (prep / "psl_signer_independent.json").write_text(header["team_split_text"], encoding="utf-8")
    return {"clips": len(header["clips"]), "manifest_rows": len(header["manifest"])}


# ---- launch (laptop: git and the colab client only) -------------------------------------------------------------

def build_remote_script(spec: dict) -> str:
    code = subprocess.run(["git", "-C", str(REPOSITORY), "archive", "--format=tar", spec["code_commit"], "src", "scripts", "configs"],
                          check=True, capture_output=True).stdout
    launcher = subprocess.run(["git", "-C", str(REPOSITORY), "show", f"{spec['launcher_commit']}:scripts/colab_full_fold.py"],
                              check=True, capture_output=True).stdout
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        with tarfile.open(fileobj=io.BytesIO(code), mode="r:") as source:
            for member in source.getmembers():
                archive.addfile(member, source.extractfile(member) if member.isfile() else None)
        for name, content in (("REPOSITORY_COMMIT.txt", spec["code_commit"].encode() + b"\n"), ("colab_full_fold_launcher.py", launcher)):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return (f"# Generated by scripts/colab_full_fold.py launch: code {spec['code_commit']}, launcher {spec['launcher_commit']}.\n"
            "import base64, io, json, sys, tarfile\nfrom pathlib import Path\n"
            f"SPEC = json.loads({json.dumps(json.dumps(spec))})\n"
            f"PAYLOAD = {base64.b64encode(buffer.getvalue()).decode('ascii')!r}\n"
            "root = Path(SPEC['work_folder']) / 'code'\nroot.mkdir(parents=True, exist_ok=True)\n"
            "tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode='r:gz').extractall(root, filter='data')\n"
            "sys.path[:0] = [str(root), str(root / 'src'), str(root / 'scripts')]\n"
            "import colab_full_fold_launcher\nsys.exit(colab_full_fold_launcher.run_remote(SPEC, root))\n")


def git(*arguments: str) -> str:
    return subprocess.run(["git", "-C", str(REPOSITORY), *arguments], check=True, capture_output=True, text=True).stdout.strip()


def launch(arguments) -> int:
    arm, fold = arguments.run.split(":")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("commit first: the launcher is shipped from HEAD")
    speed_flags = [flag for flag, enabled in (("--device-batches", arguments.device_batches),
                                             ("--cache-evaluation-batches", arguments.cache_evaluation_batches)) if enabled]
    if speed_flags:
        runner = git("show", f"{arguments.code_commit}:scripts/run_full_compare_session.py")
        for flag in speed_flags:
            if flag not in runner:
                raise SystemExit(f"{flag} needs a newer --code-commit")
    tag = f"{arguments.tag}-" if arguments.tag else ""
    spec = {"run": arguments.run, "arm": arm, "fold": int(fold), "code_commit": arguments.code_commit, "launcher_commit": git("rev-parse", "HEAD"),
            "account": arguments.account, "work_folder": "/content/raabta_full", "pack_dataset": PACK_DATASET, "pack_file": PACK_FILE,
            "output_dataset": f"{OWNER}/raabta-v3-handshape-{tag}{arm}-fold-{fold}-colab", "session_limit_hours": arguments.session_limit_hours,
            "seed": arguments.seed, "smoke": arguments.smoke}
    spec["speed_flags"] = speed_flags
    if speed_flags:
        # A timing run must never use the production result name.
        suffix = "gpu" if arguments.device_batches else "val"
        spec["output_dataset"] += f"-{suffix}-" + git("rev-parse", "--short", arguments.code_commit)
    folder = Path(tempfile.mkdtemp(prefix="raabta-full-colab-"))
    script = folder / f"{arm}_fold{fold}.py"
    script.write_text(build_remote_script(spec), encoding="utf-8")
    token = (Path.home() / ".kaggle" / "access_token").read_text(encoding="utf-8").strip()
    accelerator = [] if arguments.smoke else ["--gpu", "T4"]     # the smoke run is a CPU path check
    command = [ACCOUNTS[arguments.account], "run", *accelerator, "--timeout", "1800", "--env", "KAGGLE_API_TOKEN=" + token, str(script)]
    print(f"colab {arguments.account}: {arguments.run}, code {spec['code_commit']}, launcher {spec['launcher_commit']}, seed {spec['seed']}, "
          f"smoke {spec['smoke']}, outputs {spec['output_dataset']}", flush=True)
    status = subprocess.run(command).returncode
    script.unlink()
    return status


# ---- remote (Colab) ---------------------------------------------------------------------------------------------

def say(started: float, message: str) -> None:
    print(f"[{time.time() - started:7.1f} s] {message}", flush=True)


def kaggle_api():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle==2.2.5"], check=True)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def run_remote(spec: dict, root: Path) -> int:
    started = time.time()
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    say(started, f"{spec['run']} | code {spec['code_commit']} | torch {torch.__version__} | GPU {gpu} | account {spec['account']} | "
                 f"seed {spec.get('seed')} | smoke {spec.get('smoke', False)}")
    if gpu is None and not spec.get("smoke"):
        raise RuntimeError("no CUDA GPU in this Colab session: nothing was trained.")
    work = Path(spec["work_folder"])
    api = kaggle_api()
    pack_folder = work / "pack"
    pack_folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            api.dataset_download_file(spec["pack_dataset"], spec["pack_file"], path=str(pack_folder), quiet=True)
            break
        except Exception as error:
            say(started, f"pack download attempt {attempt + 1} failed: {type(error).__name__}")
            time.sleep(15 * (attempt + 1))
    else:
        raise RuntimeError("the pose pack could not be downloaded")
    zipped = pack_folder / f"{spec['pack_file']}.zip"
    if zipped.exists():
        import zipfile
        with zipfile.ZipFile(zipped) as archive:
            archive.extractall(pack_folder)
        zipped.unlink()
    pack = pack_folder / spec["pack_file"]
    say(started, f"pack {pack.stat().st_size / 1e6:.0f} MB")
    input_root = work / "input"
    restored = restore_pack(pack, input_root)
    pack.unlink()
    say(started, f"restored {restored}")
    working = work / "working"
    session_script = str(root / "scripts" / "run_full_compare_session.py")
    arguments = ["--runs", spec["run"], "--input-root", str(input_root), "--working-folder", str(working), "--cache-folder", str(work / "cache"),
                 "--expected-commit", spec["code_commit"], "--session-limit-hours", str(spec["session_limit_hours"])]
    arguments += ["--smoke", "--smoke-clip-limit", "48", "--num-workers", "0"] if spec.get("smoke") else ["--num-workers", "2"]
    command = ([sys.executable, "-u", "-c", SEED_WRAPPER, str(spec["seed"]), session_script, *arguments] if spec.get("seed") is not None
               else [sys.executable, "-u", session_script, *arguments])
    command.extend(spec.get("speed_flags", []))
    # Print the child's lines from this process: on Colab only the kernel's own prints reach the client (and the client
    # gives up after --timeout seconds without output).
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        status = process.wait()
    say(started, f"session script exit {status}")
    if spec.get("seed") is not None:
        scope = {}
        exec(OUTPUT_CHECK, scope)
        print("OUTPUT_CHECK " + json.dumps(scope["check_outputs"](working, spec["arm"], spec["fold"], spec["seed"], bool(spec.get("smoke")))), flush=True)
    # Outputs: everything under the working folder (the cache is elsewhere), as a private Kaggle dataset.
    upload = work / "upload"
    upload.mkdir(parents=True, exist_ok=True)
    with tarfile.open(upload / f"{spec['arm']}_fold{spec['fold']}_outputs.tar.gz", "w:gz") as archive:
        archive.add(working, arcname=f"{spec['arm']}_fold{spec['fold']}")
    for name in (f"{spec['arm']}_fold{spec['fold']}_summary.json", "session_summary.json", "session_summary_smoke.json", f"{spec['arm']}_fold{spec['fold']}.log"):
        if (working / name).is_file():
            (upload / name).write_bytes((working / name).read_bytes())
    slug = spec["output_dataset"].split("/")[1]
    (upload / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": spec["output_dataset"], "licenses": [{"name": "other"}]}))
    for attempt in range(4):
        try:
            api.dataset_create_new(str(upload), public=False, quiet=True, dir_mode="skip")
            say(started, f"outputs uploaded to the private Kaggle dataset {spec['output_dataset']}")
            break
        except Exception as error:
            say(started, f"upload attempt {attempt + 1} failed: {type(error).__name__}: {str(error)[:200]}")
            time.sleep(20 * (attempt + 1))
    summary_path = working / f"{spec['arm']}_fold{spec['fold']}_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    keep = {key: summary.get(key) for key in ("experiment_name", "training_status", "best_epoch", "epochs_run", "wall_seconds", "repository_commit")}
    for partition in ("validation", "test"):
        part = summary.get(partition) or {}
        keep[partition] = {key: part.get(key) for key in ("wer_greedy", "wer_greedy_mean_over_signers", "per_signer_wer_greedy", "verified_wer_greedy",
                                                         "per_signer_verified_wer_greedy", "bank_sentence")}
    print(RESULT_PREFIX + json.dumps(dict(keep, run=spec["run"], seed=spec.get("seed"), smoke=bool(spec.get("smoke")), exit_status=status, account=spec["account"], gpu=gpu,
                                          total_seconds=round(time.time() - started, 1)), ensure_ascii=False), flush=True)
    return status


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    for name in ("manifest", "sentence-bank", "pose-root", "output"):
        pack.add_argument(f"--{name}", required=True)
    pack.add_argument("--team-split")
    start = commands.add_parser("launch")
    start.add_argument("--run", required=True, help="<arm>:<fold>, for example a0:2")
    start.add_argument("--account", required=True, choices=sorted(ACCOUNTS))
    start.add_argument("--code-commit", required=True)
    start.add_argument("--cache-evaluation-batches", action="store_true", help="reuse validation inputs without changing training")
    start.add_argument("--device-batches", action="store_true", help="prepare training batches on the GPU and reuse validation inputs")
    start.add_argument("--session-limit-hours", type=float, default=11.0, help="safety stop only; the 100-epoch cap ends a run first")
    start.add_argument("--seed", type=int, help="replace experiment.seed in COMMON_OVERRIDES of the unchanged code commit (default: its own seed)")
    start.add_argument("--tag", default="", help="inserted in the output dataset name, e.g. seed2 (a new name: nothing is overwritten)")
    start.add_argument("--smoke", action="store_true", help="CPU Colab runtime, 2 epochs, 48 clips per partition (path check only)")
    parsed = parser.parse_args(arguments)
    return build_pack(parsed) if parsed.command == "pack" else launch(parsed)


if __name__ == "__main__":
    sys.exit(main())
