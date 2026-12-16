"""One Kaggle session of the full-size hand-shape comparison: v3 baseline a0 against hand shape a2, same fold.

Used by notebooks/kaggle_full_handshape/*/ (one session per fold, T4 x2: arm i on GPU i) and by the laptop dry run
(same code, a local input folder laid out like /kaggle/input, --smoke). Steps:
  1. inputs: the team's PSL prep output (manifest, sentence bank) and the raw pose dataset, found under --input-root
  2. the 3-fold signer split from configs/psl_three_fold_signers.json, checked against --expected-split-hash
  3. the fixed sentence bank, checked to hold --expected-bank-sentences sentences
  4. one scripts/run_psl_fold.py process per run, each with its own experiment folder, from scratch:
     training with best.pt chosen by validation WER only, then best.pt scored ONCE on validation and test
  5. session_summary.json and a table of the main numbers

Both arms get exactly the same overrides (COMMON_OVERRIDES); the only difference is the arm's config file.

Example (Kaggle):  python scripts/run_full_compare_session.py --runs a0:0 a2:0 --expected-split-hash <hash>
Example (dry run): python scripts/run_full_compare_session.py --runs a0:0 a2:0 --input-root /tmp/fake-input \\
                       --working-folder /tmp/dry/working --smoke --smoke-clip-limit 48 --pose-path-remapping '{...}'
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
for folder in (REPOSITORY / "src", REPOSITORY / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

ARMS = {"a0": "configs/v3_ablations/mvs_v3_a0_baseline.yaml",      # v3 baseline (v2 recipe, mvs_core features)
        "a2": "configs/v3_ablations/mvs_v3_a2_hand_shape.yaml"}    # a0 + mvs_core_hand_shape features + model.hand_shape_branch
FOLD_FILE = "configs/psl_three_fold_signers.json"
LABEL_EXCLUSIONS = "configs/psl_label_exclusions.csv"
SPLIT_HASH = "576190dd1f239dac5ce589effb5dc6753b16162be84ea59e487038c5bbe9a0a3"   # the v2 fold runs' split
SEED = 20261125
MAXIMUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 30
# Fixed before the run, identical for both arms (review-final-run-fable.md section 1). Not changed after any result.
COMMON_OVERRIDES = [
    f"experiment.seed={SEED}",
    "experiment.deterministic=false",
    "data.batch_size=16",
    f"training.maximum_epochs={MAXIMUM_EPOCHS}",
    f"training.early_stopping_patience={EARLY_STOPPING_PATIENCE}",
    "training.monitor=validation_wer",              # best.pt and early stop read validation WER only
    "training.validation_every_n_epochs=1",
    "training.sealed_test_monitoring=false",        # test signers are scored once, at the end, with best.pt
    "training.sentence_accuracy_every_n_epochs=0",
    "training.mixed_precision=auto",                # FP16 with GradScaler on a T4
    "data.preload_prepared_sequences=true",
    "data.persistent_workers=true",
    "decoding.bank_matcher.enabled=true",           # extra closed-set score after training; never changes the model's WER
]
SMOKE_OVERRIDES = ["training.maximum_epochs=2", "training.device=cpu", "data.num_workers=0", "data.persistent_workers=false",
                   "experiment.smoke_test=true", "training.session_deadline_minutes=null"]


def experiment_name(arm: str, fold: int) -> str:
    return f"PSL_V3_{arm.upper()}_FOLD{fold}"


def file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_runs(values: list[str]) -> list[tuple[str, int]]:
    runs = []
    for value in values:
        arm, fold = value.split(":")
        if arm not in ARMS or int(fold) not in (0, 1, 2):
            raise ValueError(f"run {value!r}: use <arm>:<fold> with arm in {sorted(ARMS)} and fold 0, 1 or 2")
        runs.append((arm, int(fold)))
    if len(set(runs)) != len(runs):
        raise ValueError("each run may appear once")
    return runs


def repository_commit() -> str:
    marker = REPOSITORY / "REPOSITORY_COMMIT.txt"
    if marker.is_file():
        return marker.read_text().strip()
    result = subprocess.run(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def prepare_inputs(arguments, runs) -> dict:
    from psl_baseline_inputs import discover_prepared_psl_inputs, infer_pose_path_remapping, link_prepared_cache, restore_psl_archive_if_needed
    from raabta_mvs.annotation_loading import load_sentence_bank
    from raabta_mvs.configuration import load_training_configuration
    from raabta_mvs.dataset import PreparedSequenceStore
    from raabta_mvs.dataset_manifest import load_manifest, remap_pose_paths
    from raabta_mvs.dataset_splitting import create_split_from_fold_file, select_fold, write_split_manifest
    from raabta_mvs.feature_extraction import build_feature_schema

    manifest, _team_split, bank = discover_prepared_psl_inputs(arguments.input_root)
    print("prepared PSL inputs:", manifest, bank, sep="\n  ", flush=True)
    restore_psl_archive_if_needed(manifest)
    remapping = (json.loads(arguments.pose_path_remapping) if arguments.pose_path_remapping is not None
                 else infer_pose_path_remapping(manifest, arguments.input_root))
    print("pose path remapping:", remapping, flush=True)

    bank_entries = load_sentence_bank(bank)
    sentences = sorted({entry["sentence_id"] for entry in bank_entries}, key=lambda value: int(value) if value.isdigit() else value)
    if len(sentences) != arguments.expected_bank_sentences:
        raise ValueError(f"sentence bank {bank} has {len(sentences)} sentences, expected {arguments.expected_bank_sentences}")

    entries = load_manifest(manifest)
    split = create_split_from_fold_file(entries, "psl", REPOSITORY / FOLD_FILE)
    if arguments.expected_split_hash and split["split_hash"] != arguments.expected_split_hash:
        raise ValueError(f"split hash {split['split_hash']} differs from {arguments.expected_split_hash}: another manifest or fold file")
    split_path = Path(arguments.working_folder) / "split" / "psl_three_fold_split.json"
    write_split_manifest(split, split_path)
    for fold in sorted({fold for _, fold in runs}):
        selected = select_fold(split, fold)
        print("fold", fold, "signers:", selected["signers"], "clips:", selected["clip_counts"], flush=True)

    cache_reports = {}
    psl_entries = remap_pose_paths([entry for entry in entries if entry["dataset_name"] == "psl"], remapping)
    if arguments.smoke:   # the laptop dry run holds only the clips it uses
        psl_entries = [entry for entry in psl_entries if entry.get("landmark_path") and Path(entry["landmark_path"]).is_file()]
    for arm in sorted({arm for arm, _ in runs}):
        configuration = load_training_configuration(REPOSITORY / ARMS[arm], [])
        schema = build_feature_schema(configuration["data"]["feature_schema"])
        store = PreparedSequenceStore(dict(configuration["preprocessing"], joint_selection=schema.joint_selection,
                                           coordinate_dimensions=schema.coordinate_dimensions), arguments.cache_folder, schema.use_recovered_hands)
        if store.configuration_hash not in cache_reports:
            cache_reports[store.configuration_hash] = link_prepared_cache(store, psl_entries, arguments.input_root)
            print("prepared cache", store.configuration_hash, json.dumps(cache_reports[store.configuration_hash]), flush=True)
            # A portable prepared-clip bundle (scripts/build_prepared_bundle.py) with this settings fingerprint, if attached:
            # a few clips are prepared again and must match it exactly, otherwise every clip is prepared from the raw poses.
            from raabta_mvs.prepared_cache_bundle import install_bundle
            bundle = install_bundle(store, psl_entries, arguments.input_root)
            cache_reports[store.configuration_hash]["bundle"] = bundle
            print("prepared bundle", store.configuration_hash, json.dumps(bundle), flush=True)
    return {"manifest": manifest, "sentence_bank": bank, "sentence_bank_sha256": file_hash(bank), "sentence_bank_sentences": len(sentences),
            "pose_path_remapping": remapping, "split": str(split_path), "split_hash": split["split_hash"], "cache": cache_reports}


def common_overrides(arguments) -> list[str]:
    return COMMON_OVERRIDES + [f"data.device_batches={str(arguments.device_batches).lower()}",
                               f"data.cache_evaluation_batches={str(arguments.cache_evaluation_batches).lower()}"]


def build_command(arguments, inputs, arm: str, fold: int, deadline_at: float) -> list[str]:
    name = experiment_name(arm, fold)
    command = [sys.executable, str(REPOSITORY / "scripts" / "run_psl_fold.py"), "--fold", str(fold), "--config", str(REPOSITORY / ARMS[arm]),
               "--manifest", inputs["manifest"], "--split", inputs["split"], "--sentence-bank", inputs["sentence_bank"],
               "--exclusions", str(REPOSITORY / LABEL_EXCLUSIONS), "--output-root", arguments.output_root,
               "--publish-folder", arguments.working_folder, "--name", name, "--publish-prefix", f"{arm}_fold{fold}",
               "--cache-folder", arguments.cache_folder, "--require-fresh-start", "--deadline-at", str(deadline_at)]
    overrides = common_overrides(arguments) + [f"data.pose_path_remapping={json.dumps(inputs['pose_path_remapping'])}",
                                               f"data.num_workers={arguments.num_workers}"]
    if arguments.smoke:
        overrides += SMOKE_OVERRIDES + [f"data.clip_limit_per_partition={arguments.smoke_clip_limit}"]
        command += ["--evaluation-clip-limit", str(arguments.smoke_clip_limit)]
    for override in overrides:
        command += ["--override", override]
    return command


def run_all(arguments, inputs, runs, gpu_count: int, deadline_at: float) -> list[dict]:
    """One process per run. With a GPU per run they run at once (run i on GPU i); otherwise one after another on GPU 0.
    The smoke run (CPU) starts them at once like the GPU session."""
    parallel = arguments.smoke or gpu_count >= len(runs)
    if not parallel:
        print(f"only {gpu_count} GPU(s) for {len(runs)} runs: they run one after another on GPU 0", flush=True)
    groups = [list(enumerate(runs))] if parallel else [[(0, run)] for run in runs]
    results = []

    def forward(process, prefix):
        with open(Path(arguments.working_folder) / f"{prefix}.log", "w") as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f"[{prefix}] {line}", end="", flush=True)

    for group in groups:
        running = []
        for gpu, (arm, fold) in group:
            prefix = f"{arm}_fold{fold}"
            environment = dict(os.environ, PYTHONUNBUFFERED="1", RAABTA_REPOSITORY_COMMIT=inputs["commit"])
            if not arguments.smoke:
                environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            process = subprocess.Popen(build_command(arguments, inputs, arm, fold, deadline_at), stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, env=environment)
            thread = threading.Thread(target=forward, args=(process, prefix), daemon=True)
            thread.start()
            running.append((arm, fold, prefix, process, thread, time.time()))
        for arm, fold, prefix, process, thread, started in running:
            process.wait()
            thread.join()
            results.append({"arm": arm, "fold": fold, "prefix": prefix, "experiment": experiment_name(arm, fold),
                            "exit_status": process.returncode, "wall_seconds": round(time.time() - started, 1)})
    return results


def describe_run(working: Path, output_root: Path, result: dict) -> dict:
    path = working / f"{result['prefix']}_summary.json"
    if not path.is_file():
        return result
    summary = json.loads(path.read_text(encoding="utf-8"))
    row = dict(result, best_epoch=summary.get("best_epoch"), epochs_run=summary.get("epochs_run"),
               training_status=summary.get("training_status"), bank_matcher_error=summary.get("bank_matcher_error"))
    for partition in ("validation", "test"):
        part = summary[partition]
        row[partition] = {"signers": summary["signers"][partition], "wer_greedy": part["wer_greedy"],
                          "wer_greedy_mean_over_signers": part.get("wer_greedy_mean_over_signers"),
                          "per_signer_wer_greedy": part["per_signer_wer_greedy"], "verified_wer_greedy": part["verified_wer_greedy"],
                          "per_signer_verified_wer_greedy": part["per_signer_verified_wer_greedy"],
                          "bank_sentence_per_signer_wer": (part.get("bank_sentence") or {}).get("per_signer_wer"),
                          "bank_plus_matcher_wer": (part.get("bank_matcher") or {}).get("bank_plus_matcher_wer")}
    history = output_root / result["experiment"] / "logs" / "training_history.csv"
    row["training_history"] = str(history) if history.is_file() else None
    return row


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="<arm>:<fold>, for example a0:0 a2:0 (run i uses GPU i)")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--working-folder", default="/kaggle/working")
    parser.add_argument("--output-root", help="default <working-folder>/raabta_mvs")
    parser.add_argument("--cache-folder", default="/tmp/raabta_prepared_cache", help="outside the output folder: not saved with the outputs")
    parser.add_argument("--expected-split-hash", default=SPLIT_HASH)
    parser.add_argument("--expected-bank-sentences", type=int, default=65)
    parser.add_argument("--expected-commit", help="stop unless the code is this commit")
    parser.add_argument("--pose-path-remapping", help="JSON; default: detect the attached pose dataset")
    parser.add_argument("--cache-evaluation-batches", action="store_true", help="reuse validation inputs without changing training")
    parser.add_argument("--device-batches", action="store_true", help="prepare both baseline and hand-shape batches on the training device")
    parser.add_argument("--num-workers", type=int, default=2, help="loader workers per run (a T4 x2 session has 4 CPU cores)")
    parser.add_argument("--session-limit-hours", type=float, default=12.0)
    parser.add_argument("--evaluation-reserve-minutes", type=float, default=60.0)
    parser.add_argument("--smoke", action="store_true", help="CPU path check: 2 epochs, --smoke-clip-limit clips per partition")
    parser.add_argument("--smoke-clip-limit", type=int, default=48)
    parsed = parser.parse_args(arguments)
    started = time.time()
    parsed.output_root = parsed.output_root or str(Path(parsed.working_folder) / "raabta_mvs")
    Path(parsed.working_folder).mkdir(parents=True, exist_ok=True)
    runs = parse_runs(parsed.runs)

    import torch
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(gpu_count)], flush=True)
    if gpu_count == 0 and not parsed.smoke:
        raise SystemExit("STOP: no CUDA GPU in this session (turn on GPU T4 x2). Nothing was trained.")
    commit = repository_commit()
    print("code commit:", commit, flush=True)
    if parsed.expected_commit and commit != parsed.expected_commit:
        raise SystemExit(f"STOP: code commit {commit} is not the expected {parsed.expected_commit}. Nothing was trained.")
    for arm, fold in runs:
        if (Path(parsed.output_root) / experiment_name(arm, fold) / "checkpoints").is_dir():
            raise SystemExit(f"STOP: {experiment_name(arm, fold)} already has checkpoints under {parsed.output_root}: start from scratch.")

    inputs = prepare_inputs(parsed, runs)
    inputs["commit"] = commit
    deadline_at = started + (parsed.session_limit_hours * 60 - parsed.evaluation_reserve_minutes) * 60
    results = run_all(parsed, inputs, runs, gpu_count, deadline_at)
    working = Path(parsed.working_folder)
    session = {"commit": commit, "runs": [describe_run(working, Path(parsed.output_root), result) for result in results], "inputs": inputs,
               "arms": ARMS, "common_overrides": common_overrides(parsed), "smoke": parsed.smoke,
               "smoke_clip_limit": parsed.smoke_clip_limit if parsed.smoke else None, "gpus": gpu_count,
               "session_wall_seconds": round(time.time() - started, 1)}
    name = "session_summary_smoke.json" if parsed.smoke else "session_summary.json"
    (working / name).write_text(json.dumps(session, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nrun        | status | best epoch / run | val WER | test WER | val per signer | test per signer | wall min")
    for row in session["runs"]:
        if "validation" not in row:
            print(f"{row['prefix']:10s} | exit {row['exit_status']} | no summary (see {row['prefix']}.log)")
            continue
        print(f"{row['prefix']:10s} | {row['training_status']} | {row['best_epoch']} / {row['epochs_run']} | {row['validation']['wer_greedy']} | "
              f"{row['test']['wer_greedy']} | {row['validation']['per_signer_wer_greedy']} | {row['test']['per_signer_wer_greedy']} | "
              f"{row['wall_seconds'] / 60:.1f}")
    failures = [row["prefix"] for row in session["runs"] if row["exit_status"]]
    if failures:
        raise SystemExit(f"runs {failures} failed: see /kaggle/working/<run>.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
