"""Write the Kaggle kernel folders for a repeat of the full-size hand-shape run (a2 only) with another seed.

Output: notebooks/kaggle_full_handshape_seed<N>/<session>/kernel-metadata.json and <slug>.ipynb:
  fold0, fold1   GPU T4 x2, a2 of that fold on GPU 0
  smoke_cpu      no GPU: a2 of fold 0 and fold 1, 2 epochs, 48 clips per partition (path, seed and output check only)
The code is the UNCHANGED code commit of the first run (the attached code dataset; the notebook stops on any other commit).
The new seed replaces the experiment.seed entry of COMMON_OVERRIDES before the commands are built (SEED_WRAPPER in
scripts/colab_full_fold.py, the same text the Colab fold uses). Every other setting is the first run's.
After the run the notebook checks the saved outputs and that resolved_config.yaml holds the new seed.

Usage: python scripts/build_full_seed_kernels.py --code-commit <40-character SHA> --seed 20261216 --label seed2
"""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))
from build_full_compare_kernels import CODE_DATASET, OWNER, POSE_DATASET, PREP_KERNEL, lines   # noqa: E402
from colab_full_fold import OUTPUT_CHECK, SEED_WRAPPER   # noqa: E402

FIRST_RUN_SEED = 20261125


def sessions(label: str) -> dict:
    return {"fold0": {"slug": f"raabta-v3-handshape-{label}-fold-0", "runs": ["a2:0"], "gpu": True},
            "fold1": {"slug": f"raabta-v3-handshape-{label}-fold-1", "runs": ["a2:1"], "gpu": True},
            "smoke_cpu": {"slug": f"raabta-v3-handshape-{label}-smoke", "runs": ["a2:0", "a2:1"], "gpu": False}}


def notebook(settings: dict, code_commit: str, seed: int) -> dict:
    smoke = not settings["gpu"]
    runs = settings["runs"]
    header = f"""# RaabtaAI-PSL: hand shape (a2), repeat with seed {seed}, {", ".join("fold " + run.split(":")[1] for run in runs)}{" - CPU SMOKE RUN" if smoke else ""}

{"**Path check only: no GPU, 2 epochs, 48 clips per partition. Its numbers mean nothing.**" if smoke else "Accelerator: **GPU T4 x2** (a2 on GPU 0)."}

- Code: the private dataset `{CODE_DATASET}`, commit `{code_commit}`, the first run's code (checked; the run stops on any other commit).
- Data: the team's prep output `{PREP_KERNEL}` (manifest, fixed 65-sentence bank) and the raw poses `{POSE_DATASET}`.
- The only change from the first run: `experiment.seed={seed}` (first run {FIRST_RUN_SEED}), set in `COMMON_OVERRIDES` of
  `scripts/run_full_compare_session.py` before the commands are built. Same 100-epoch cap, early stop after 30 epochs,
  best.pt by validation WER only, sealed test log off, fresh start only. Test signers are scored once, at the end.
"""
    settings_cell = f"""RUNS = {json.dumps(runs)}
EXPECTED_CODE_COMMIT = "{code_commit}"
SEED = {seed}
SMOKE = {smoke}
EXTRA_ARGUMENTS = {json.dumps(["--smoke", "--smoke-clip-limit", "48", "--num-workers", "0"] if smoke else ["--num-workers", "2"])}
SEED_WRAPPER = {SEED_WRAPPER!r}
OUTPUT_CHECK = {OUTPUT_CHECK!r}"""
    find_cell = """import subprocess, sys
from pathlib import Path
REPOSITORY = next((hit.parents[2] for depth in range(7) for hit in sorted(Path("/kaggle/input").glob("*/" * depth + "src/raabta_mvs/__init__.py"))), None)
if REPOSITORY is None:
    raise RuntimeError("the code dataset is not attached (no src/raabta_mvs under /kaggle/input)")
print("code:", REPOSITORY, "| commit file:", (REPOSITORY / "REPOSITORY_COMMIT.txt").read_text().strip())"""
    run_cell = """command = [sys.executable, "-u", "-c", SEED_WRAPPER, str(SEED), str(REPOSITORY / "scripts" / "run_full_compare_session.py"),
           "--runs", *RUNS, "--expected-commit", EXPECTED_CODE_COMMIT, *EXTRA_ARGUMENTS]
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="", flush=True)
if process.wait():
    raise RuntimeError(f"the session script failed (exit {process.returncode}); see /kaggle/working/<run>.log")"""
    check_cell = """import json
scope = {}
exec(OUTPUT_CHECK, scope)
checks = [scope["check_outputs"]("/kaggle/working", run.split(":")[0], int(run.split(":")[1]), SEED, SMOKE) for run in RUNS]
for check in checks:
    print("OUTPUT_CHECK " + json.dumps(check))
if any(check["missing"] or not check["seed_ok"] for check in checks):
    raise RuntimeError("an output is missing or resolved_config.yaml does not hold the new seed")"""
    results_cell = """name = "session_summary_smoke.json" if SMOKE else "session_summary.json"
session = json.loads(Path("/kaggle/working", name).read_text())
print("common overrides:", session["common_overrides"])
for row in session["runs"]:
    print(row["prefix"], "| best epoch", row.get("best_epoch"), "of", row.get("epochs_run"))
    for partition in ("validation", "test"):
        part = row.get(partition) or {}
        print(f"  {partition:10s} WER {part.get('wer_greedy')} (mean over signers {part.get('wer_greedy_mean_over_signers')}) | "
              f"per signer {part.get('per_signer_wer_greedy')} | verified {part.get('verified_wer_greedy')}")"""
    cells = [("markdown", header), ("code", settings_cell), ("code", find_cell), ("code", run_cell), ("code", check_cell), ("code", results_cell)]
    return {"cells": [dict({"cell_type": kind, "metadata": {}, "source": lines(source)},
                           **({"execution_count": None, "outputs": []} if kind == "code" else {})) for kind, source in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def metadata(settings: dict) -> dict:
    data = {"id": f"{OWNER}/{settings['slug']}", "title": settings["slug"], "code_file": f"{settings['slug']}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": settings["gpu"], "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [CODE_DATASET, POSE_DATASET], "kernel_sources": [PREP_KERNEL],
            "competition_sources": [], "model_sources": []}
    if settings["gpu"]:
        data["machine_shape"] = "NvidiaTeslaT4"   # T4 x2, as in the first run
    return data


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--label", required=True, help="e.g. seed2: kernel names and folder")
    parsed = parser.parse_args(arguments)
    if len(parsed.code_commit) != 40:
        raise SystemExit("--code-commit needs the full 40-character SHA")
    if parsed.seed == FIRST_RUN_SEED:
        raise SystemExit("the repeat needs a seed other than the first run's")
    for session, settings in sessions(parsed.label).items():
        folder = REPOSITORY / "notebooks" / f"kaggle_full_handshape_{parsed.label}" / session
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata(settings), indent=2) + "\n", encoding="utf-8")
        (folder / f"{settings['slug']}.ipynb").write_text(json.dumps(notebook(settings, parsed.code_commit, parsed.seed), indent=1,
                                                                     ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
