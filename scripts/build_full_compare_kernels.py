"""Write the Kaggle kernel folders of the full-size hand-shape comparison (a0 against a2) from one definition.

Output: notebooks/kaggle_full_handshape/<session>/kernel-metadata.json and <slug>.ipynb, one folder per session:
  fold0, fold1, fold2   GPU T4 x2, a0 on GPU 0 and a2 on GPU 1 of the same fold (scripts/run_full_compare_session.py)
  smoke_cpu             no GPU: the same notebook and script with 2 epochs and 48 clips per partition (path check only)
Each notebook header holds the decision rule from notebooks/kaggle_full_handshape/README.md, unchanged.

Usage: python scripts/build_full_compare_kernels.py --code-commit <40-character SHA of the code in the code dataset>
       python scripts/build_full_compare_kernels.py --code-commit <sha> --check   (exit 1 if the folders differ)
"""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
FOLDER = REPOSITORY / "notebooks" / "kaggle_full_handshape"
OWNER = "justletmehaveaname"
CODE_DATASET = f"{OWNER}/raabta-psl-code-v3-handshape"
POSE_DATASET = "hudanahmad/raabtaai-psl-poses-by-sentence"
PREP_KERNEL = "hudanahmad/6-psl-data-prep"
SESSIONS = {
    "fold0": {"slug": "raabta-v3-handshape-fold-0", "runs": ["a0:0", "a2:0"], "gpu": True},
    "fold1": {"slug": "raabta-v3-handshape-fold-1", "runs": ["a0:1", "a2:1"], "gpu": True},
    "fold2": {"slug": "raabta-v3-handshape-fold-2", "runs": ["a0:2", "a2:2"], "gpu": True},
    "smoke_cpu": {"slug": "raabta-v3-handshape-smoke", "runs": ["a0:0", "a2:0"], "gpu": False},
}


def decision_rule() -> str:
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    start = text.index("## 3. The decision rule")
    return text[start:].strip()


def lines(text: str) -> list[str]:
    parts = text.strip("\n").split("\n")
    return [line + "\n" for line in parts[:-1]] + [parts[-1]]


def notebook(session: str, settings: dict, code_commit: str) -> dict:
    smoke = not settings["gpu"]
    runs = settings["runs"]
    fold = runs[0].split(":")[1]
    header = f"""# RaabtaAI-PSL: hand shape (a2) against the v3 baseline (a0), fold {fold}{" - CPU SMOKE RUN" if smoke else ""}

{"**Path check only: no GPU, 2 epochs, 48 clips per partition. Its numbers mean nothing.**" if smoke else
 "Accelerator: **GPU T4 x2**. a0 trains on GPU 0 and a2 on GPU 1 at the same time, on the same fold."}

- Code: the private dataset `{CODE_DATASET}`, commit `{code_commit}` (checked below; the run stops on any other commit).
- Data: the team's prep output `{PREP_KERNEL}` (manifest, fixed 65-sentence bank) and the raw poses `{POSE_DATASET}`.
- Both arms: same commit, seed 20261125, at most 100 epochs, early stop after 30 epochs without a better validation WER,
  sealed test log off, fresh start only. best.pt is chosen by validation WER only. Test signers are scored once, at the end.
- Everything runs through `scripts/run_full_compare_session.py`; no training logic lives in this notebook.

Outputs in `/kaggle/working`: `a0_fold{fold}_summary.json`, `a2_fold{fold}_summary.json` (validation and test WER, per signer,
verified-only, bank sentence, bank + matcher), `a0_fold{fold}.log`, `a2_fold{fold}.log`, `*_plots/`, `session_summary.json`, and
`raabta_mvs/PSL_V3_A<k>_FOLD{fold}/` (checkpoints/best.pt, logs/training_history.csv, evaluation/validation and evaluation/test
with metrics.json and predictions.jsonl).

{decision_rule()}
"""
    settings_cell = f"""RUNS = {json.dumps(runs)}          # <arm>:<fold>; run i uses GPU i
EXPECTED_CODE_COMMIT = "{code_commit}"
SMOKE = {smoke}
EXTRA_ARGUMENTS = {json.dumps(["--smoke", "--smoke-clip-limit", "48", "--num-workers", "0"] if smoke else ["--num-workers", "2"])}"""
    run_cell = """import subprocess, sys
from pathlib import Path
REPOSITORY = next((hit.parents[2] for depth in range(7) for hit in sorted(Path("/kaggle/input").glob("*/" * depth + "src/raabta_mvs/__init__.py"))), None)
if REPOSITORY is None:
    raise RuntimeError("the code dataset is not attached (no src/raabta_mvs under /kaggle/input)")
print("code:", REPOSITORY, "| commit file:", (REPOSITORY / "REPOSITORY_COMMIT.txt").read_text().strip())
__SPLIT__
command = [sys.executable, "-u", str(REPOSITORY / "scripts" / "run_full_compare_session.py"), "--runs", *RUNS,
           "--expected-commit", EXPECTED_CODE_COMMIT, *EXTRA_ARGUMENTS]
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="", flush=True)
if process.wait():
    raise RuntimeError(f"the session script failed (exit {process.returncode}); see /kaggle/working/<run>.log")"""
    results_cell = """import json
from pathlib import Path
from IPython.display import Image, display
name = "session_summary_smoke.json" if SMOKE else "session_summary.json"
session = json.loads(Path("/kaggle/working", name).read_text())
for row in session["runs"]:
    print(row["prefix"], "| best epoch", row.get("best_epoch"), "of", row.get("epochs_run"))
    for partition in ("validation", "test"):
        part = row.get(partition) or {}
        print(f"  {partition:10s} WER {part.get('wer_greedy')} (mean over signers {part.get('wer_greedy_mean_over_signers')}) | "
              f"per signer {part.get('per_signer_wer_greedy')} | verified {part.get('verified_wer_greedy')} | "
              f"bank sentence {part.get('bank_sentence_per_signer_wer')} | bank + matcher {part.get('bank_plus_matcher_wer')}")
    for plot in sorted(Path("/kaggle/working", row["prefix"] + "_plots").glob("*.png")):
        print(plot.name)
        display(Image(filename=str(plot)))"""
    find_cell, run_cell = run_cell.split("\n__SPLIT__\n")
    tests_cell = """import os, shutil
copy = Path("/tmp/raabta-code-copy")     # the attached dataset is read-only: run the unit tests on a copy
shutil.copytree(REPOSITORY, copy, dirs_exist_ok=True)
result = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "no:warnings", "-q", "--tb=short", "tests/mvs"], cwd=copy, capture_output=True, text=True,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
print(result.stdout[-12000:], result.stderr[-2000:])
if result.returncode:
    raise RuntimeError("unit tests failed")"""
    cells = [("markdown", header), ("markdown", "## 1. Settings"), ("code", settings_cell), ("markdown", "## 2. Code"), ("code", find_cell)]
    if smoke:
        cells += [("markdown", "## Unit tests (smoke run only)"), ("code", tests_cell)]
    cells += [("markdown", "## 3. Train both arms and score best.pt once (validation, then test)"), ("code", run_cell),
             ("markdown", "## 4. Results"), ("code", results_cell)]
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
        data["machine_shape"] = "NvidiaTeslaT4"   # T4 x2, as in the v2 fold runs
    return data


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--check", action="store_true")
    parsed = parser.parse_args(arguments)
    if len(parsed.code_commit) != 40:
        raise SystemExit("--code-commit needs the full 40-character SHA")
    different = []
    for session, settings in SESSIONS.items():
        folder = FOLDER / session
        files = {folder / "kernel-metadata.json": json.dumps(metadata(settings), indent=2) + "\n",
                 folder / f"{settings['slug']}.ipynb": json.dumps(notebook(session, settings, parsed.code_commit), indent=1, ensure_ascii=False) + "\n"}
        for path, text in files.items():
            if parsed.check:
                if not path.is_file() or path.read_text(encoding="utf-8") != text:
                    different.append(str(path))
            else:
                folder.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
    if different:
        print("differ from the definition:", *different, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
