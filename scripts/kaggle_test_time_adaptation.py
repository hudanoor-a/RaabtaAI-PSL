"""Kaggle CPU session for per-signer test-time adaptation (scripts/evaluate_test_time_adaptation.py).

Finds the inputs under /kaggle/input: the team's PSL prep output (manifest, sentence bank), the raw pose dataset and,
per fold, the experiment folder of the arm (PSL_STJA_FOLD<k> for v2, PSL_V3_A2_FOLD<k> for a2, ...) holding best.pt
and evaluation/<partition>/predictions.jsonl (an attached kernel output or dataset). Then runs `tune` (validation
signers only) or `test` (frozen settings) and writes to --output.

  python scripts/kaggle_test_time_adaptation.py --experiment-prefix PSL_V3_A2_FOLD --folds 0 --mode tune --workers 4
"""

import argparse
import os
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
for folder in (REPOSITORY / "src", REPOSITORY / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def find_experiment(name: str, partition: str, input_root: str) -> Path:
    found = []
    for folder, directories, _ in os.walk(input_root, followlinks=True):
        if Path(folder).name == name:
            path = Path(folder)
            has_checkpoint = (path / "checkpoints" / "best.pt").is_file() or (path / "best.pt").is_file()
            if has_checkpoint and (path / "evaluation" / partition / "predictions.jsonl").is_file():
                found.append(path)
            directories[:] = []
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {name} folder with best.pt and evaluation/{partition}/predictions.jsonl under {input_root}, found {found}")
    return found[0]


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment-prefix", required=True, help="PSL_STJA_FOLD (v2) or PSL_V3_A2_FOLD (a2); the fold number is appended")
    parser.add_argument("--folds", required=True)
    parser.add_argument("--mode", choices=["tune", "test"], required=True)
    parser.add_argument("--frozen", help="frozen_settings.json (test mode)")
    parser.add_argument("--partition", default="test")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--output", default="/kaggle/working/tta")
    parser.add_argument("--cache-folder", default="/tmp/tta_cache")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--settings-per-task", type=int, default=6)
    parser.add_argument("--grid-indices")
    parser.add_argument("--clip-limit", type=int)
    parsed = parser.parse_args(arguments)
    import json
    from psl_baseline_inputs import discover_prepared_psl_inputs, infer_pose_path_remapping, restore_psl_archive_if_needed
    import evaluate_test_time_adaptation as tta
    manifest, _, bank = discover_prepared_psl_inputs(parsed.input_root)
    restore_psl_archive_if_needed(manifest)
    remapping = infer_pose_path_remapping(manifest, parsed.input_root)
    partition = "validation" if parsed.mode == "tune" else parsed.partition
    runs = [f"{fold}={find_experiment(parsed.experiment_prefix + fold, partition, parsed.input_root)}" for fold in parsed.folds.split(",")]
    print("manifest", manifest, "bank", bank, "remapping", remapping, "runs", runs, flush=True)
    command = [parsed.mode, "--manifest", manifest, "--sentence-bank", bank, "--pose-path-remapping", json.dumps(remapping),
               "--cache-folder", parsed.cache_folder, "--output", parsed.output, "--workers", str(parsed.workers), "--threads", str(parsed.threads)]
    for run in runs:
        command += ["--run", run]
    if parsed.clip_limit:
        command += ["--clip-limit", str(parsed.clip_limit)]
    if parsed.mode == "tune":
        command += ["--settings-per-task", str(parsed.settings_per_task)]
        if parsed.grid_indices:
            command += ["--grid-indices", parsed.grid_indices]
    else:
        command += ["--frozen", parsed.frozen, "--partition", parsed.partition]
    return tta.main(command)


if __name__ == "__main__":
    sys.exit(main())
