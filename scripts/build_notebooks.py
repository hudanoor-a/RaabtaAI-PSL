"""Generate the Kaggle notebooks (notebooks/*.ipynb) from one definition, so their environment set-up is identical.

Every generated notebook has: a short explanation, ONE editable settings cell, environment set-up (commit-pinned
repository, token only through GIT_ASKPASS, never printed), input discovery and validation, execution through the
repository's modules/scripts, output summaries, artifact locations and resume instructions. No model or preprocessing
logic lives in a notebook cell. notebooks/pose_extraction.ipynb (the running extraction) is NOT generated or changed.

Usage: python scripts/build_notebooks.py            (writes notebooks/)
       python scripts/build_notebooks.py --check    (exit 1 if the committed notebooks differ from the definitions)
"""

import argparse
import json
import sys
from pathlib import Path

NOTEBOOK_FOLDER = Path(__file__).resolve().parents[1] / "notebooks"

REPOSITORY_SETTINGS = '''# ---- repository (same in every notebook) ----
REPOSITORY_SOURCE = "git"                 # "git": clone the private repository with a Kaggle secret | "attached": repository uploaded as a dataset
GITHUB_REPOSITORY = "hudanoor-a/RaabtaAI-PSL"
REPOSITORY_BRANCH = "main"        # used only when REPOSITORY_COMMIT is None
REPOSITORY_COMMIT = "8d5b0e3f4f9f34305b8fad0b011872436e341187"  # archived MVS baseline on main
GITHUB_TOKEN_SECRET_NAME = "github_token1"   # Add-ons -> Secrets (read access to the repository)
ATTACHED_REPOSITORY_PATH = None           # for REPOSITORY_SOURCE = "attached", e.g. "/kaggle/input/raabtaai-psl-code"
'''

BOOTSTRAP = '''# Environment set-up: repository at a pinned commit, import path, logging. The GitHub token reaches git only through
# GIT_ASKPASS in a child-process environment variable: it is never in a command line, a URL or the output.
import json, logging, os, subprocess, sys, time
from pathlib import Path
NOTEBOOK_STARTED_AT = time.time()

def read_kaggle_secret(name, attempts=3):
    from kaggle_secrets import UserSecretsClient
    for attempt in range(1, attempts + 1):
        try:
            return UserSecretsClient().get_secret(name)
        except Exception as error:   # transient secret-service failures: bounded retries, then a clear message
            if attempt == attempts:
                raise RuntimeError(f"Secret {name!r} could not be read ({type(error).__name__}); attach it under Add-ons -> Secrets.") from None
            time.sleep(5 * attempt)

def prepare_repository():
    if REPOSITORY_SOURCE == "attached":
        repository = Path(ATTACHED_REPOSITORY_PATH or "")
        if not (repository / "src" / "raabta_mvs").is_dir():
            raise RuntimeError(f"ATTACHED_REPOSITORY_PATH={ATTACHED_REPOSITORY_PATH!r} does not contain src/raabta_mvs")
        return repository
    repository = Path("/tmp/RaabtaAI-PSL")
    if not repository.is_dir():
        askpass = Path("/tmp/raabta_git_askpass.sh")
        askpass.write_text('#!/bin/sh\\necho "$RAABTA_GIT_TOKEN"\\n')
        askpass.chmod(0o700)
        environment = dict(os.environ, GIT_ASKPASS=str(askpass), GIT_TERMINAL_PROMPT="0",
                           RAABTA_GIT_TOKEN=read_kaggle_secret(GITHUB_TOKEN_SECRET_NAME))
        clone = subprocess.run(["git", "clone", "--quiet", f"https://x-access-token@github.com/{GITHUB_REPOSITORY}.git", str(repository)],
                               env=environment, capture_output=True, text=True)
        del environment
        if clone.returncode != 0:
            raise RuntimeError("git clone failed (does the secret's token have read access to the repository?):\\n" + clone.stderr[-800:])
    target = REPOSITORY_COMMIT or subprocess.run(["git", "-C", str(repository), "rev-parse", f"origin/{REPOSITORY_BRANCH}"],
                                                 capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["git", "-C", str(repository), "checkout", "--quiet", target], check=True)
    return repository

REPOSITORY = prepare_repository()
COMMIT = subprocess.run(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
os.environ["RAABTA_REPOSITORY_COMMIT"] = COMMIT        # recorded in every report and checkpoint
for folder in (REPOSITORY / "src", REPOSITORY / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout, force=True)
print("repository commit:", COMMIT)
'''

DISCOVERY = '''from raabta_mvs.input_discovery import check_paths_exist, describe_attached_inputs
print("Attached inputs that hold pose / annotation / checkpoint files:")
for item in describe_attached_inputs():
    print(f"  {item['folder']}: {item['files']}")
'''

MAIN_REPOSITORY_SETTINGS = REPOSITORY_SETTINGS.replace(
    'REPOSITORY_COMMIT = "8d5b0e3f4f9f34305b8fad0b011872436e341187"  # archived MVS baseline on main',
    'REPOSITORY_COMMIT = None  # pin the full commit SHA for a reproducible run',
)
PSL_LATEST_SETTINGS = '\n'.join(line for line in MAIN_REPOSITORY_SETTINGS.splitlines()
                                if not line.startswith("REPOSITORY_COMMIT")).replace(
    '        # used only when REPOSITORY_COMMIT is None', ''
) + '\n'
PSL_LATEST_BOOTSTRAP = BOOTSTRAP.replace(
    '    repository = Path("/tmp/RaabtaAI-PSL")',
    '    from tempfile import mkdtemp\n    repository = Path(mkdtemp(prefix="raabta-psl-")) / "repo"',
).replace('target = REPOSITORY_COMMIT or subprocess.run', 'target = subprocess.run')
RESTORE_PSL_ARCHIVE = '''
from psl_baseline_inputs import restore_psl_archive_if_needed
restore_psl_archive_if_needed(MANIFEST_PATH)
'''
DISCOVER_PREPARED_PSL = '''
from psl_baseline_inputs import discover_prepared_psl_inputs
MANIFEST_PATH, SPLIT_MANIFEST_PATH, SENTENCE_BANK_PATH = discover_prepared_psl_inputs()
print("Prepared PSL inputs:", MANIFEST_PATH, SPLIT_MANIFEST_PATH, SENTENCE_BANK_PATH, sep="\\n")
'''
ISHARAH_PREVIOUS_MANIFEST = "/kaggle/input/datasets/hudanahmad/isharah-validation-output/isharah_previous.jsonl"
ISHARAH_FROZEN_SPLIT = "/kaggle/input/datasets/hudanahmad/isharah-validation-output/isharah_signer_independent.json"

SAVE_AND_RESUME = '''## Artifacts, saving and resuming

* Everything is written under `/kaggle/working`, which survives **only in a saved notebook version** (Save Version → Save & Run All).
  An interrupted, unsaved session loses it.
* To use the outputs in the next notebook: open the saved version → Output → *New Dataset* (or *Add input* → *Notebook output*
  in the next notebook), then point that notebook's settings at `/kaggle/input/<name>/...`.
* Attach the **same pose datasets** in every notebook: the manifest stores absolute pose paths. If a mount path differs,
  set `POSE_PATH_REMAPPING = {old_prefix: new_prefix}` instead of rebuilding anything.
* Record the printed repository commit, the settings and the result files in `EXPERIMENTS.md`.
'''


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def build_validate_pose_extraction() -> dict:
    return notebook([
        markdown('''
# Validate pose extraction: previous vs improved (PSL, ArabSign, Isharah)

Reads extracted pose files only (no MediaPipe, CPU is enough) and compares a **previous** extraction with an **improved** one,
for each dataset separately and combined. Either version may be left empty for a single-version report.

Per clip: integrity, detection coverage (body, face, left, right, both, any hand, hand slots), detected / recovered / interpolated
hand provenance (only where `hand_source.npy` exists), missing-frame gaps, anatomical consistency, temporal stability, hand
identity, quality tier. Paired clips (same signer, sentence, repetition): coverage deltas, frames gained and lost (and by
recovery), landmark agreement and identity disagreement — frame-level only when frame counts match. Visual skeleton
comparisons and computational figures (extraction seconds, storage) where the metadata exists.
Metrics the data cannot support are reported as unavailable, never estimated. Holistic is a pseudo-reference: more
coverage is not proof of more accurate landmarks.
'''),
        markdown("## 1. Settings (the only cell to edit)"),
        code(REPOSITORY_SETTINGS + '''
# ---- inputs: folders holding extracted poses (any depth; several datasets per version allowed) ----
DATASETS = {
    "psl":     {"previous_roots": [], "improved_roots": [], "previous_clip_name_pattern": None, "improved_clip_name_pattern": None},
    "arsl":    {"previous_roots": [], "improved_roots": [], "previous_clip_name_pattern": None, "improved_clip_name_pattern": None},
    "isharah": {"previous_roots": [], "improved_roots": [], "previous_clip_name_pattern": None, "improved_clip_name_pattern": None},
}
RUN_DATASETS = ["psl", "arsl", "isharah"]   # individual comparisons to run; the combined report covers the ones run
MAXIMUM_CLIPS_PER_SIGNER = None             # e.g. 20 for a quick seeded sample; None = every clip
VISUAL_EXAMPLES_PER_KIND = 3
SEED = 20261125
OUTPUT_FOLDER = "/kaggle/working/pose_validation"
'''),
        markdown("## 2. Environment"),
        code(BOOTSTRAP),
        markdown("## 3. Input discovery and validation"),
        code(DISCOVERY + '''
selected = {}
for name in RUN_DATASETS:
    settings = DATASETS[name]
    problems = check_paths_exist({f"{name}.previous_roots": settings["previous_roots"], f"{name}.improved_roots": settings["improved_roots"]})
    if problems:
        raise FileNotFoundError("\\n".join(problems))
    if settings["previous_roots"] or settings["improved_roots"]:
        selected[name] = settings
    else:
        print(f"{name}: no roots set, skipped")
if not selected:
    raise ValueError("Set previous_roots and/or improved_roots for at least one dataset in the settings cell.")
print("datasets to validate:", list(selected))
'''),
        markdown("## 4. Run the comparisons"),
        code('''
from raabta_mvs.pose_validation_runner import run_pose_validation
specification = {"output_folder": OUTPUT_FOLDER, "maximum_clips_per_signer": MAXIMUM_CLIPS_PER_SIGNER,
                 "visual_examples_per_kind": VISUAL_EXAMPLES_PER_KIND, "seed": SEED, "datasets": selected}
Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)
(Path(OUTPUT_FOLDER) / "specification.json").write_text(json.dumps(dict(specification, repository_commit=COMMIT), indent=1))
result = run_pose_validation(specification)
'''),
        markdown("## 5. Summaries"),
        code('''
try:
    import pandas as pd
    from IPython.display import display
    for name in selected:
        print(f"===== {name} =====")
        display(pd.read_csv(f"{OUTPUT_FOLDER}/{name}/{name}_dataset_level.csv"))
        print("pairing:", result["per_dataset"][name]["pairing"].get("paired_clips"), "paired clips;",
              result["per_dataset"][name]["pairing"].get("only_in_previous_count"), "only in previous;",
              result["per_dataset"][name]["pairing"].get("only_in_improved_count"), "only in improved")
    print("===== combined =====")
    display(pd.read_csv(f"{OUTPUT_FOLDER}/combined/combined_dataset_level.csv"))
except ImportError:
    print(json.dumps(result["combined_summary"], indent=1, default=str)[:5000])
'''),
        code('''
from IPython.display import Image, display
for name in selected:
    for path in result["per_dataset"][name].get("visual_comparisons", [])[:4]:
        print(path)
        display(Image(filename=path))
'''),
        markdown('''
## Outputs

`OUTPUT_FOLDER/<dataset>/`: `<dataset>_per_clip.csv` (both versions), `_paired_per_clip.csv`, `_per_signer.csv`,
`_paired_per_signer.csv`, `_dataset_level.csv`, `_summary.json`, `integrity.json`, `visual_comparisons/*.png`.
`OUTPUT_FOLDER/combined/`: `combined_per_clip.csv`, `combined_dataset_level.csv`, `combined_paired_dataset_level.csv`,
`combined_summary.json`. Column meanings and denominators: `docs/extraction_validation.md`.
''' + "\n" + SAVE_AND_RESUME),
    ])


def build_validate_data_before_mvs() -> dict:
    return notebook([
        markdown('''
# Audit and prepare existing poses for MVS

CPU is enough. Attach the private combined pose version for each dataset you have. Start with Isharah and leave PSL and ArabSign roots empty. Use previous for the preserved extraction and record the Kaggle dataset version in input_version. Use the directory above the signer or clip folders, with a layout that preserves signer and clip IDs.

Supply verified annotations as UTF-8 CSV/TSV/JSONL, or for Isharah and ArabSign supply a YAML column mapping based on templates/isharah_annotation_mapping.TEMPLATE.yaml. The mapping's path is absolute or relative to the YAML file. Canonical ArabSign rows use dataset_name=arsl. PSL needs verified sentence-level glosses and Urdu. An optional expected_inventory CSV based on templates/dataset_manifest.TEMPLATE.csv identifies missing clips with no pose or extraction record. Set pose_source_index to the packaging run's pose_sources.csv if you have it, to check that every packaged pose made it into the Kaggle attachment. A pose-only run still produces an integrity audit and manifest.
'''),
        markdown("For PSL, attach the reviewed baseline `psl_manifest_with_poses.csv` and set `DATASETS['psl']['baseline_manifest']` to its path to import annotations and the signer split. Leave `annotations` empty and clear the Isharah pose roots for a PSL-only run."),
        markdown("## Settings"),
        code(MAIN_REPOSITORY_SETTINGS + '''
DATASETS = {
    "isharah": {"pose_roots": [], "input_version": None, "annotation_mapping": None},
    "psl": {"pose_roots": [], "input_version": None, "annotations": [], "baseline_manifest": None},
    "arsl": {"pose_roots": [], "input_version": None, "annotation_mapping": None},
}
DATASETS["isharah"]["pose_roots"] = ["/kaggle/input/datasets/hudanahmad/isharah/isharah"]
DATASETS["isharah"]["input_version"] = "2.0.2"
annotation_dir = "/kaggle/input/datasets/hudanahmad/annotation"
DATASETS["isharah"]["annotations"] = [
    f"{annotation_dir}/isharah_si_annotations.jsonl"
]
DATASETS["isharah"]["frozen_split"] = (
    f"{annotation_dir}/isharah_signer_independent.json"
)
# Optional keys per dataset: expected_inventory, pose_source_index, clip_name_pattern, frozen_split, seed, extraction_label.
OUTPUT_FOLDER = "/kaggle/working/raabta_mvs_data"
'''),
        code(BOOTSTRAP),
        code(DISCOVERY + '''
from prepare_verified_mvs_data import prepare_dataset, write_json

output = Path(OUTPUT_FOLDER)
output.mkdir(parents=True, exist_ok=True)
results = {}
for name, settings in DATASETS.items():
    if not settings["pose_roots"]:
        results[name] = {"status": "awaiting_poses"}
        continue
    try:
        results[name] = prepare_dataset(name, settings, REPOSITORY, output / name, COMMIT)
    except Exception as error:
        results[name] = {"status": "failed", "error": str(error)}
write_json(output / "preparation_report.json", {"repository_commit": COMMIT, "datasets": results})
for name, result in results.items():
    print(name, result["status"], result.get("error", ""))
if all(result["status"] == "awaiting_poses" for result in results.values()):
    raise ValueError("Add at least one combined pose dataset and set its pose_roots.")
if any(result["status"] == "failed" for result in results.values()):
    raise RuntimeError("Review preparation_report.json and each dataset's integrity.json.")
'''),
        markdown('''
Each prepared dataset folder contains its JSONL manifest, frozen split, readiness report and feature cache. PSL also has
`psl_sentence_bank.jsonl`. Save the split as an input for future runs using `frozen_split`. Use the original clip IDs across
extraction versions so the split can be reused byte for byte. Review known extraction failures before approving the data.
''' + "\n" + SAVE_AND_RESUME),
    ])


def build_prepare_psl() -> dict:
    return notebook([
        markdown("""# Prepare PSL data for RaabtaAI

Use a CPU session and attach the saved MSKA `mska-psl-dataset-restructuring` output (or its
published pose dataset) and CoSign `cosign_psl_01_input_audit` output. The notebook finds the poses,
`pose_sources.csv` when present, and the audited CoSign manifest automatically. The equivalent
Conformer/MSLR manifest also works. Attach one baseline manifest source.
For subsequent preparations, attach the saved PSL prep output to reuse its frozen split.

The notebook checks out the latest `main` and prints the SHA it used."""),
        code(PSL_LATEST_SETTINGS),
        code(PSL_LATEST_BOOTSTRAP),
        code('''
from psl_baseline_inputs import discover_psl_preparation_inputs
from prepare_verified_mvs_data import prepare_dataset

settings = discover_psl_preparation_inputs()
print(json.dumps(settings, indent=2))
output = Path("/kaggle/working/raabta_mvs_data/psl")
result = prepare_dataset("psl", settings, REPOSITORY, output, COMMIT)
if result["status"] != "prepared":
    raise RuntimeError(f"PSL preparation status: {result['status']}. Review {output / 'integrity.json'}.")
print("PSL prepared", result["split_signers"], result["split_hash"])
print("Training inputs:", *(str(output / name) for name in
      ("psl_previous.jsonl", "psl_signer_independent.json", "psl_sentence_bank.jsonl")), sep="\\n")
'''),
        markdown("""Save & Run All. Check `integrity.json` and `readiness.json`. Attach the saved output and the
same pose package in `preflight_psl_training.ipynb`."""),
    ])


def build_validate_training(psl_only: bool = False) -> dict:
    dataset_settings = '''
DATASET = "psl"
''' if psl_only else f'''DATASET = "isharah"                         # use "psl" to qualify the Task 8 run
MANIFEST_PATH = {json.dumps(ISHARAH_PREVIOUS_MANIFEST)}
SPLIT_MANIFEST_PATH = {json.dumps(ISHARAH_FROZEN_SPLIT)}
SENTENCE_BANK_PATH = None
'''
    dataset_guard = '' if psl_only else '''if DATASET not in ("psl", "isharah"):
    raise ValueError("Choose psl or isharah.")
'''
    config_expression = ('"configs/mvs_training.yaml"' if psl_only else
                         '"configs/mvs_training.yaml" if DATASET == "psl" else "configs/mvs_isharah_pretraining.yaml"')
    training_notebook = "train_psl_from_scratch.ipynb" if psl_only else "train_psl_baseline.ipynb"
    return notebook([
        markdown(('''
# PSL GPU training preflight
''' if psl_only else '''
# Validate the training pipeline before full training (preflight)
''') + '''
Run this on the SAME accelerator and data as the training notebook. It runs (1) the repository's unit tests, (2) the
synthetic end-to-end smoke test (implementation check only), and (3) preflight checks on the REAL configuration and data:
environment and GPU, manifest/split leakage, data readiness and exclusions, vocabulary and OOV, CTC feasibility after the
temporal strides, standardisation statistics, a real batch, forward/backward, padding invariance, a short overfit on real
clips, checkpoint save/load, an epoch-time estimate and the sentence bank. The notebook FAILS (raises) if any check fails,
so a Save & Run All shows the problem.
'''),
        markdown("## 1. Settings"),
        code((PSL_LATEST_SETTINGS if psl_only else MAIN_REPOSITORY_SETTINGS) + "\n" + dataset_settings.lstrip("\n") + '''RUN_UNIT_TESTS = True
RUN_SYNTHETIC_SMOKE_TEST = True
POSE_PATH_REMAPPING = {}
FEATURE_SCHEMA = "mvs_core"
BATCH_SIZE = 16
EXTRA_OVERRIDES = []                        # e.g. ["model.temporal_strides=[1,1]"]
SYNTHETIC_ENCODERS = ["linear_projection", "ctr_gcn"]
OVERFIT_CLIPS, OVERFIT_STEPS = 4, 300
SESSION_BUDGET_HOURS = 11.5
OUTPUT_FOLDER = "/kaggle/working/raabta_mvs_preflight"
'''),
        markdown("## 2. Environment"),
        code((PSL_LATEST_BOOTSTRAP if psl_only else BOOTSTRAP) + '''
import torch
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU accelerator for the verification run.")
torch.set_num_threads(min(4, torch.get_num_threads()))
'''),
        markdown("## 3. Unit tests (downstream package; extraction tests need MediaPipe and run in the extraction environment)"),
        code('''
if RUN_UNIT_TESTS:
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/mvs"], cwd=REPOSITORY,
                           env=dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"), capture_output=True, text=True)
    print(tests.stdout[-4000:], tests.stderr[-2000:])
    if tests.returncode != 0:
        raise RuntimeError("unit tests failed")
'''),
        markdown("## 4. Synthetic end-to-end smoke test (SYNTHETIC data, implementation check only)"),
        code('''
if RUN_SYNTHETIC_SMOKE_TEST:
    import run_smoke_test
    for encoder in SYNTHETIC_ENCODERS:
        smoke = run_smoke_test.run_smoke_test(Path(OUTPUT_FOLDER) / "smoke_test" / encoder, epochs=6, spatial_encoder=encoder, pose_visuals=False)
        print(json.dumps(smoke, indent=1, ensure_ascii=False, default=str)[:3000])
        if (not smoke["preflight_passed"] or smoke["training"]["status"] != "completed"
                or smoke["inference_status"] not in ("accepted", "rejected")):
            raise RuntimeError(f"synthetic smoke test failed for {encoder}")
'''),
        markdown("## 5. Preflight on the real data"),
        code(DISCOVERY + (DISCOVER_PREPARED_PSL if psl_only else "") + '''
from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.configuration import save_configuration
from raabta_mvs.training_preflight import run_preflight
''' + dataset_guard + '''if not MANIFEST_PATH or not SPLIT_MANIFEST_PATH or (DATASET == "psl" and not SENTENCE_BANK_PATH):
    raise ValueError("Set the prepared manifest and frozen split, plus the verified sentence bank for PSL.")
if OVERFIT_CLIPS < 1 or OVERFIT_STEPS < 2:
    raise ValueError("Choose at least one overfit clip and at least two steps.")
problems = check_paths_exist({"MANIFEST_PATH": MANIFEST_PATH, "SPLIT_MANIFEST_PATH": SPLIT_MANIFEST_PATH, "SENTENCE_BANK_PATH": SENTENCE_BANK_PATH})
if problems:
    raise FileNotFoundError("\\n".join(problems))
''' + (RESTORE_PSL_ARCHIVE if psl_only else "") + '''config_file = ''' + config_expression + '''
overrides = [f"data.manifest_path={MANIFEST_PATH}", f"data.split_manifest_path={SPLIT_MANIFEST_PATH}",
             f"data.feature_schema={FEATURE_SCHEMA}", f"data.batch_size={BATCH_SIZE}", f"data.pose_path_remapping={json.dumps(POSE_PATH_REMAPPING)}",
             f"data.cache_folder={OUTPUT_FOLDER}/cache", f"experiment.output_root={OUTPUT_FOLDER}"]
if SENTENCE_BANK_PATH:
    overrides.append(f"data.sentence_bank_path={SENTENCE_BANK_PATH}")
configuration = load_training_configuration(REPOSITORY / config_file, overrides + EXTRA_OVERRIDES + [
    ''' + ('"training.device=cuda",' if psl_only else '"model.spatial_encoder=ctr_gcn", "training.device=cuda",') + '''
])
Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)
save_configuration(configuration, Path(OUTPUT_FOLDER) / "resolved_config.yaml")
report = run_preflight(configuration, Path(OUTPUT_FOLDER) / "real_data", OVERFIT_CLIPS, OVERFIT_STEPS, SESSION_BUDGET_HOURS)
'''),
        markdown("## 6. Result"),
        code('''
for check in report["checks"]:
    print(f"{check['status']:5s} {check['check']}")
print("report:", Path(OUTPUT_FOLDER) / "real_data" / "preflight_report.json")
overfit_passed = any(check["check"] == "short overfit on real training clips" and check["status"] == "PASS" for check in report["checks"])
passed = report["passed"] and overfit_passed
from prepare_verified_mvs_data import write_json
write_json(Path(OUTPUT_FOLDER) / "verification.json", {
    "repository_commit": COMMIT, "dataset": DATASET, "spatial_encoder": configuration["model"]["spatial_encoder"], "gpu": torch.cuda.get_device_name(0),
    "preflight_passed": passed, "task_8_ready": passed and DATASET == "psl" and RUN_UNIT_TESTS and RUN_SYNTHETIC_SMOKE_TEST,
    "unit_tests_run": RUN_UNIT_TESTS, "synthetic_smoke_run": RUN_SYNTHETIC_SMOKE_TEST,
    "data": next((check["details"] for check in report["checks"] if check["check"] == "manifest, split and data readiness"), {}),
})
if not passed:
    raise RuntimeError("preflight FAILED: fix the failing checks before full training")
print("PREFLIGHT PASSED", report["counts"], "for", DATASET)
'''),
        markdown(("""## Result and next step

Review `real_data/preflight_report.json` and the SHA printed by the notebook. Once
`verification.json` reports `task_8_ready: true`, use the same inputs and settings in
`training/train_psl_default.ipynb`. Rerun preflight if `main` changes the training pipeline.
""" if psl_only else f'''
## Fix and rerun

Use the failing cell log and `real_data/preflight_report.json` to fix the repository through Codex. Review and merge
the fixes into `main`, rerun this notebook with `REPOSITORY_COMMIT` set to that full main SHA, and record the SHA, frozen
split hash and input versions. Use that verified SHA and the same PSL inputs, batch size, feature schema and model overrides
in `training/{training_notebook}`. Start Task 8 when `verification.json` reports `task_8_ready: true` and you have reviewed warnings.
''') + "\n" + SAVE_AND_RESUME),
    ])


def build_training_notebook(title: str, description: str, mode: str, experiment: str, config_file: str, source_hint: str,
                            psl_only: bool = False, psl_epoch_cap: int = 20,
                            psl_resume_epoch: int | None = None, repository_branch: str = "main",
                            spatial_encoder: str = "ctr_gcn", disable_early_stopping: bool = False) -> dict:
    is_isharah_pretraining = mode == "isharah_pretraining"
    early_stopping_override = '''
# The scratch phase uses None to disable validation early stopping.
configuration["training"]["early_stopping_patience"] = None
print("Validation early stopping disabled for this run.")
''' if disable_early_stopping else ""
    repository_settings = REPOSITORY_SETTINGS
    if mode in ("isharah_pretraining", "psl_scratch"):
        repository_settings = MAIN_REPOSITORY_SETTINGS
    if psl_only:
        repository_settings = PSL_LATEST_SETTINGS.replace('REPOSITORY_BRANCH = "main"',
                                                           f'REPOSITORY_BRANCH = "{repository_branch}"')
    mode_comment = "" if psl_only else "                 # psl_scratch | isharah_pretraining | psl_transfer | isharah_intermediate"
    prep_notebook = "prepare_psl_training_data.ipynb" if psl_only else "validate_isharah_before_mvs.ipynb"
    required_inputs = "MANIFEST_PATH, SPLIT_MANIFEST_PATH and SENTENCE_BANK_PATH" if psl_only else "MANIFEST_PATH and SPLIT_MANIFEST_PATH"
    sentence_bank_required = " or not SENTENCE_BANK_PATH" if psl_only else ""
    epoch_cap = str(psl_epoch_cap) if psl_only else "None"
    epoch_hint = ("total epoch cap for this continuation" if psl_resume_epoch is not None else
                  "total epoch cap: 20, then 40, 60, 80" if psl_only else "None = configuration value")
    resume_settings = ("RESUME_PREVIOUS_BATCH = True             # this notebook requires a saved PSL checkpoint"
                       if psl_resume_epoch is not None else
                       "RESUME_PREVIOUS_BATCH = False            # True after attaching the previous training batch output"
                       if psl_only else f"RESUME_CHECKPOINT_PATH = None            # .../{experiment}/checkpoints/last.pt from a saved earlier version (exact resume)")
    resume_required = f'''
if not RESUME_PREVIOUS_BATCH:
    raise ValueError("Keep RESUME_PREVIOUS_BATCH enabled for this continuation.")
if previous_epoch < {psl_resume_epoch}:
    raise ValueError(f"Attach the saved epoch-{psl_resume_epoch} run or a later continuation. Found epoch {{previous_epoch}}.")
''' if psl_resume_epoch is not None else ""
    discover_resume = '''
from psl_baseline_inputs import discover_psl_resume_checkpoint
from raabta_mvs.checkpointing import load_checkpoint
if type(MAXIMUM_EPOCHS) is not int or MAXIMUM_EPOCHS < 1:
    raise ValueError("Set MAXIMUM_EPOCHS to a positive total epoch cap.")
RESUME_CHECKPOINT_PATH = discover_psl_resume_checkpoint(EXPERIMENT_NAME) if RESUME_PREVIOUS_BATCH else None
if RESUME_CHECKPOINT_PATH:
    previous_epoch = load_checkpoint(RESUME_CHECKPOINT_PATH, "cpu")["epoch"]
    if MAXIMUM_EPOCHS <= previous_epoch:
        raise ValueError(f"Set MAXIMUM_EPOCHS above the checkpoint epoch ({previous_epoch}).")
    print(f"Resuming from epoch {previous_epoch}; target epoch {MAXIMUM_EPOCHS}.")
''' + resume_required if psl_only else ""
    resume_option = "RESUME_PREVIOUS_BATCH = True" if psl_only else "RESUME_CHECKPOINT_PATH"
    resume_help = ("attach the saved output and set `RESUME_PREVIOUS_BATCH = True`. "
                   "The notebook finds `last.pt` and carries forward the checkpoints and logs."
                   if psl_only else
                   "save this version, attach its output, set `RESUME_CHECKPOINT_PATH` to\n"
                   "`.../checkpoints/last.pt` (same settings; a smaller batch with accumulation is allowed after out-of-memory) and Save & Run All.")
    batch_instructions = f'''
Attach the same raw PSL poses, the saved PSL prep output and the saved epoch-{psl_resume_epoch} training output.
The notebook discovers `last.pt` and resumes through epoch {psl_epoch_cap}. If a deadline stops the run before
the cap, attach that newer output in place of the earlier training output and rerun with the same cap.
''' if psl_resume_epoch is not None else '''
For epoch batches, set `MAXIMUM_EPOCHS = 20` for the first saved run. Attach that run's output
alongside the original inputs, set `RESUME_PREVIOUS_BATCH = True`, and increase the total cap to
`40` to run epochs 21–40. Repeat with the latest output and caps `60` and `80`. If a session
stops before its cap, resume from its saved output with the same cap. Validation early stopping
can finish training before the cap.
''' if psl_only else ""
    path_settings = "" if psl_only else f'''
MANIFEST_PATH = {json.dumps(ISHARAH_PREVIOUS_MANIFEST) if is_isharah_pretraining else "None"}
SPLIT_MANIFEST_PATH = {json.dumps(ISHARAH_FROZEN_SPLIT) if is_isharah_pretraining else "None"}
SENTENCE_BANK_PATH = None                # PSL verified sentence bank (.jsonl); None = derived from the manifest'''
    transfer_guard = "" if psl_only else '''
if TRAINING_MODE in ("psl_transfer", "isharah_intermediate") and not (SOURCE_CHECKPOINT_PATH or RESUME_CHECKPOINT_PATH):
    problems.append(f"{TRAINING_MODE} needs SOURCE_CHECKPOINT_PATH")'''
    isharah_input_guard = '''
# Compare the original manifest paths before any mount remapping.
from raabta_mvs.dataset_manifest import compute_manifest_hash, load_manifest
from raabta_mvs.dataset_splitting import load_split_manifest
entries = [entry for entry in load_manifest(MANIFEST_PATH) if entry["dataset_name"] == "isharah"]
split = load_split_manifest(SPLIT_MANIFEST_PATH)
if compute_manifest_hash(entries) != EXPECTED_MANIFEST_HASH or split["split_hash"] != EXPECTED_SPLIT_HASH:
    raise ValueError("Attach the same Isharah manifest and frozen split used for preflight.")
del entries, split
''' if is_isharah_pretraining else ""
    restore_resume_artifacts = '''
if RESUME_CHECKPOINT_PATH:
    import shutil
    checkpoint = Path(RESUME_CHECKPOINT_PATH)
    previous_folder = checkpoint.parent.parent
    if previous_folder.resolve() != EXPERIMENT_FOLDER.resolve():
        if (EXPERIMENT_FOLDER / "checkpoints").exists() or (EXPERIMENT_FOLDER / "logs").exists():
            raise ValueError("Resume into a fresh output folder or use its local last.pt.")
        if checkpoint.name != "last.pt" or not (checkpoint.parent / "best.pt").is_file() or not (previous_folder / "logs").is_dir():
            raise ValueError("Attach the saved experiment output with last.pt, best.pt and logs.")
        EXPERIMENT_FOLDER.mkdir(parents=True, exist_ok=True)
        shutil.copytree(checkpoint.parent, EXPERIMENT_FOLDER / "checkpoints")
        shutil.copytree(previous_folder / "logs", EXPERIMENT_FOLDER / "logs")
''' if mode in ("isharah_pretraining", "psl_scratch") else ""
    return notebook([
        markdown(f"# {title}\n\n{description}\n\n" + '''
Training uses a GPU accelerator (Settings → Accelerator). Without a GPU only `SMOKE_TEST = True` runs (tiny, CPU).
Checkpoints: `best.pt` (lowest validation WER, ties by validation loss), `last.pt` (every epoch), periodic copies.
Before a 12-hour session ends, training saves `last.pt` and stops (`SESSION_DEADLINE_MINUTES`); resume in a new session.
''' + batch_instructions),
        markdown("## 1. Settings"),
        code(repository_settings + f'''
EXPERIMENT_NAME = "{experiment}"
TRAINING_MODE = "{mode}"{mode_comment}
CONFIG_FILE = "{config_file}"{path_settings}
POSE_PATH_REMAPPING = {{}}
FOLD_INDEX = 0
FEATURE_SCHEMA = "mvs_core"              # MUST match the source checkpoint's schema for transfer
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 1          # out of GPU memory: BATCH_SIZE = 8, GRADIENT_ACCUMULATION_STEPS = 2
MAXIMUM_EPOCHS = {epoch_cap}                    # {epoch_hint}
LEARNING_RATE = None                     # None = configuration value (scratch modes only)
SEED = 20261125
SOURCE_CHECKPOINT_PATH = None            # {source_hint}
{resume_settings}
SMOKE_TEST = False                       # True: 2 epochs on <= 64 clips per partition (pipeline check only)
EXTRA_OVERRIDES = {[f'model.spatial_encoder={spatial_encoder}'] if mode == 'psl_scratch' else '[]                     # e.g. ["data.allowed_training_quality_tiers=[A]"] for the Tier-A ablation'}
OUTPUT_ROOT = "/kaggle/working/raabta_mvs"
SESSION_LIMIT_HOURS = 12.0               # Kaggle's current limit (not a guarantee)
SHUTDOWN_RESERVE_MINUTES = 30            # kept free for the final checkpoint and evaluation
''' + ('''
# Fingerprints from the verified Isharah previous-pose manifest and frozen split.
EXPECTED_MANIFEST_HASH = "4e1617213a7c0b1451fc6bf50323cbd0a2cdbf5cd9ef785da065c0415cb3a867"
EXPECTED_SPLIT_HASH = "c2f67bb2832c95b8d2f05e1a6709c9dcfb481d16f0a460385200177c72f77f99"
''' if is_isharah_pretraining else "")),
        markdown("## 2. Environment"),
        code((PSL_LATEST_BOOTSTRAP if psl_only else BOOTSTRAP) + '''
import torch
GPU = torch.cuda.is_available()
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if GPU else "none")
if not GPU and not SMOKE_TEST:
    raise RuntimeError("No GPU: enable a GPU accelerator, or set SMOKE_TEST = True for a CPU pipeline check.")
'''),
        markdown("## 3. Inputs and configuration"),
        code(DISCOVERY + (DISCOVER_PREPARED_PSL if psl_only else "") + discover_resume + '''
from raabta_mvs.configuration import load_training_configuration, save_configuration
problems = check_paths_exist({"MANIFEST_PATH": MANIFEST_PATH, "SPLIT_MANIFEST_PATH": SPLIT_MANIFEST_PATH, "SENTENCE_BANK_PATH": SENTENCE_BANK_PATH,
                              "SOURCE_CHECKPOINT_PATH": SOURCE_CHECKPOINT_PATH, "RESUME_CHECKPOINT_PATH": RESUME_CHECKPOINT_PATH})
if not MANIFEST_PATH or not SPLIT_MANIFEST_PATH''' + sentence_bank_required + f''':
    problems.append("{required_inputs} are required ({prep_notebook})")''' + transfer_guard + '''
if problems:
    raise ValueError("\\n".join(problems))
''' + isharah_input_guard + (RESTORE_PSL_ARCHIVE if psl_only else "") + '''
SESSION_DEADLINE_AT = NOTEBOOK_STARTED_AT + (SESSION_LIMIT_HOURS * 60 - SHUTDOWN_RESERVE_MINUTES) * 60
if SESSION_DEADLINE_AT <= time.time():
    raise ValueError("No training time remains after reserving shutdown time.")
overrides = [f"experiment.name={EXPERIMENT_NAME}", f"experiment.training_mode={TRAINING_MODE}", f"experiment.seed={SEED}",
             f"experiment.output_root={OUTPUT_ROOT}", f"data.manifest_path={MANIFEST_PATH}", f"data.split_manifest_path={SPLIT_MANIFEST_PATH}",
             f"data.fold_index={FOLD_INDEX}", f"data.feature_schema={FEATURE_SCHEMA}", f"data.batch_size={BATCH_SIZE}",
             f"data.pose_path_remapping={json.dumps(POSE_PATH_REMAPPING)}", f"data.cache_folder={OUTPUT_ROOT}/cache",
             f"training.gradient_accumulation_steps={GRADIENT_ACCUMULATION_STEPS}",
             f"training.session_deadline_minutes={SESSION_LIMIT_HOURS * 60 - SHUTDOWN_RESERVE_MINUTES}"]
if SENTENCE_BANK_PATH:
    overrides.append(f"data.sentence_bank_path={SENTENCE_BANK_PATH}")
if SOURCE_CHECKPOINT_PATH:
    overrides.append(f"transfer.source_checkpoint_path={SOURCE_CHECKPOINT_PATH}")
if MAXIMUM_EPOCHS:
    overrides.append(f"training.maximum_epochs={MAXIMUM_EPOCHS}")
if LEARNING_RATE:
    overrides.append(f"training.learning_rate={LEARNING_RATE}")
if SMOKE_TEST:
    overrides += ["training.maximum_epochs=2", "data.clip_limit_per_partition=64", "transfer.full_finetuning.maximum_epochs=2",
                  "transfer.head_warmup.epochs=1", f"training.device={'cuda' if GPU else 'cpu'}", "data.num_workers=0"]
configuration = load_training_configuration(REPOSITORY / CONFIG_FILE, overrides + EXTRA_OVERRIDES)
''' + early_stopping_override + '''print(json.dumps({k: configuration[k] for k in ("experiment", "data")}, indent=1, default=str))
'''),
        markdown("## 4. Train"),
        code('''
from raabta_mvs.experiment_pipeline import run_experiment
EXPERIMENT_FOLDER = Path(OUTPUT_ROOT) / EXPERIMENT_NAME
''' + restore_resume_artifacts + '''
result = run_experiment(configuration, resume_checkpoint_path=RESUME_CHECKPOINT_PATH, session_deadline_at=SESSION_DEADLINE_AT)
print(json.dumps(result["summary"], indent=1))
'''),
        markdown("## 5. Validation evaluation (and rejection calibration on validation only)"),
        code('''
from raabta_mvs.evaluation import evaluate_partition
best = EXPERIMENT_FOLDER / "checkpoints" / "best.pt"
if result["summary"]["status"] == "completed" and best.exists():
    metrics = evaluate_partition(best, MANIFEST_PATH, SPLIT_MANIFEST_PATH, "validation", EXPERIMENT_FOLDER / "evaluation", SENTENCE_BANK_PATH,
                                 device="cuda" if GPU else "cpu", calibrate_rejection=not result["sentence_bank_source"].startswith("none"),
                                 cache_folder=f"{OUTPUT_ROOT}/cache", pose_path_remapping=POSE_PATH_REMAPPING)
    print("validation WER (greedy):", metrics["recognition_greedy"]["word_error_rate"], "| beam:", (metrics["recognition_beam_search"] or {}).get("word_error_rate"))
    print("validation sentence:", {k: v for k, v in (metrics.get("sentence") or {}).items() if k != "per_sentence"})
else:
    print("Training stopped before completion (status", result["summary"]["status"], "): save this version, then resume with ''' + resume_option + '''.")
'''),
        code('''
from IPython.display import Image, display
for plot in sorted((EXPERIMENT_FOLDER / "plots").glob("*.png")):
    display(Image(filename=str(plot)))
'''),
        markdown(f'''
## Outputs and next steps

`/kaggle/working/raabta_mvs/<EXPERIMENT_NAME>/`: `resolved_config.yaml`, `run_metadata.json`, `dataset_summary.json`, `vocabulary.json`,
`feature_schema.json`, `normalization_statistics.json`, `split_manifest.json`, `sentence_bank.jsonl`, `checkpoints/{{best,last}}.pt`,
`logs/training_history.{{csv,jsonl}}`, `evaluation/validation/` (metrics, predictions, per-signer, confusion matrix,
`rejection_calibration.json`), `plots/`.

**Resume** after a session deadline or crash: {resume_help}
**Test set:** evaluate once, after model and settings are final, with `evaluation/evaluate_mvs.ipynb`.
''' + "\n" + SAVE_AND_RESUME),
    ])


def build_evaluate_psl_baseline(stja: bool = False) -> dict:
    model_name = "RaabtaAI PSL STJA ablation" if stja else "RaabtaAI PSL baseline"
    run_description = "run that completed epoch 100" if stja else "run that stopped at epoch 91"
    best_epoch = 69 if stja else 79
    experiment = "MVS-1_PSL_STJA" if stja else "MVS-1_PSL_SCRATCH"
    output_name = "raabta_mvs_psl_stja_evaluation" if stja else "raabta_mvs_psl_baseline_evaluation"
    settings = (PSL_LATEST_SETTINGS.replace('REPOSITORY_BRANCH = "main"', 'REPOSITORY_BRANCH = "codex/psl-ctr-gcn-stja-baseline"')
                if stja else PSL_LATEST_SETTINGS)
    return notebook([
        markdown(f"""# Evaluate the frozen {model_name} on test

Attach the previous PSL pose dataset, the saved PSL data preparation output, and the full saved
training output from the {run_description}. This notebook evaluates epoch {best_epoch}'s
`best.pt` on the frozen test partition using the rejection settings saved by validation.
Run on a Tesla T4 with Internet and `github_token1` enabled."""),
        code(settings + '''
POSE_PATH_REMAPPING = {}               # keep empty when using the same pose mount
'''),
        code(PSL_LATEST_BOOTSTRAP),
        code(DISCOVER_PREPARED_PSL + RESTORE_PSL_ARCHIVE + '''
import torch
from psl_baseline_inputs import discover_psl_checkpoint
from raabta_mvs.annotation_loading import load_sentence_bank
from raabta_mvs.checkpointing import compute_checkpoint_identity, load_checkpoint
from raabta_mvs.dataset_manifest import compute_manifest_hash, load_manifest, remap_pose_paths
from raabta_mvs.dataset_splitting import load_split_manifest
from raabta_mvs.evaluation import evaluate_partition
from raabta_mvs.sentence_matching import load_rejection_settings

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU accelerator for PSL test evaluation.")
experiment = ''' + json.dumps(experiment) + '''
checkpoint = Path(discover_psl_checkpoint(experiment, "best.pt"))
saved = load_checkpoint(checkpoint, "cpu")
metadata = saved["metadata"]
if (saved["epoch"], metadata["experiment_name"], metadata["fold_index"]) != (''' + str(best_epoch) + ''', experiment, 0):
    raise ValueError("Attach the saved PSL ''' + ("STJA" if stja else "baseline") + f''' output containing epoch {best_epoch}'s best.pt for fold 0.")
entries = remap_pose_paths([e for e in load_manifest(MANIFEST_PATH) if e["dataset_name"] == "psl"], POSE_PATH_REMAPPING)
split = load_split_manifest(SPLIT_MANIFEST_PATH, entries)
if (compute_manifest_hash(entries), split["split_hash"]) != (metadata["dataset_manifest_hash"], metadata["split_manifest_hash"]):
    raise ValueError("Attach the same PSL manifest and frozen split used for ''' + ("STJA" if stja else "baseline") + ''' training.")
if load_sentence_bank(SENTENCE_BANK_PATH) != metadata["sentence_bank"]:
    raise ValueError("Attach the same PSL sentence bank used for ''' + ("STJA" if stja else "baseline") + ''' training.")
del saved, entries

calibration = checkpoint.parent.parent / "evaluation/validation/rejection_calibration.json"
if not calibration.is_file():
    raise FileNotFoundError(f"Attach the full training output with saved validation calibration: {calibration}")
provenance = json.loads(calibration.read_text(encoding="utf-8")).get("provenance", {})
expected = {"checkpoint_identity": compute_checkpoint_identity(checkpoint), "split_hash": split["split_hash"],
            "partition": "validation"}
if any(provenance.get(key) != value for key, value in expected.items()):
    raise ValueError("Validation calibration does not match the selected best checkpoint and frozen split.")

output = Path(''' + json.dumps(f"/kaggle/working/{output_name}") + ''')
metrics = evaluate_partition(checkpoint, MANIFEST_PATH, SPLIT_MANIFEST_PATH, "test", output,
                             rejection_settings=load_rejection_settings(calibration),
                             device="cuda", pose_path_remapping=POSE_PATH_REMAPPING)
for key in ("intended_clips", "failed_inputs", "recognition_greedy", "recognition_beam_search",
            "out_of_vocabulary", "rejection_thresholds_calibrated"):
    print(key, json.dumps(metrics.get(key), ensure_ascii=False))
print("sentence", json.dumps({k: v for k, v in (metrics.get("sentence") or {}).items() if k != "per_sentence"},
                             ensure_ascii=False))
print("Saved test metrics:", output / "test/metrics.json")
'''),
        markdown("Save & Run All. The saved `test/` folder contains metrics, clip predictions and per-signer reports."),
    ])


def build_evaluate() -> dict:
    return notebook([
        markdown('''
# Evaluate MVS checkpoints and compare experiments

Evaluates a checkpoint on its split's validation or test partition (every intended clip counts; failed extractions are failed
inputs), with the checkpoint's own preprocessing, statistics and vocabulary. Rejection thresholds come from the VALIDATION
calibration file. Then tabulates several experiments' metrics side by side. Closed-set retrieval, not open translation.
'''),
        markdown("## 1. Settings"),
        code(REPOSITORY_SETTINGS + '''
CHECKPOINT_PATH = None                  # .../checkpoints/best.pt
MANIFEST_PATH = None
SPLIT_MANIFEST_PATH = None
PARTITION = "test"                      # "validation" or "test" (test: once, when model and settings are final)
REJECTION_CALIBRATION_FILE = None       # .../evaluation/validation/rejection_calibration.json
SENTENCE_BANK_PATH = None               # None = the bank stored in the checkpoint
POSE_PATH_REMAPPING = {}
OUTPUT_FOLDER = "/kaggle/working/raabta_mvs_evaluation"
COMPARE_METRICS_FILES = {}              # {"MVS-1": ".../evaluation/test/metrics.json", "MVS-2": ...}
'''),
        markdown("## 2. Environment"),
        code(BOOTSTRAP),
        markdown("## 3. Evaluate"),
        code(DISCOVERY + '''
import torch
from raabta_mvs.evaluation import evaluate_partition
from raabta_mvs.sentence_matching import load_rejection_settings
metrics = None
if CHECKPOINT_PATH:
    problems = check_paths_exist({"CHECKPOINT_PATH": CHECKPOINT_PATH, "MANIFEST_PATH": MANIFEST_PATH, "SPLIT_MANIFEST_PATH": SPLIT_MANIFEST_PATH,
                                  "REJECTION_CALIBRATION_FILE": REJECTION_CALIBRATION_FILE})
    if problems:
        raise FileNotFoundError("\\n".join(problems))
    if PARTITION == "test" and not REJECTION_CALIBRATION_FILE:
        print("WARNING: no validation rejection calibration: only the hard rejection rules apply (reported as uncalibrated).")
    metrics = evaluate_partition(CHECKPOINT_PATH, MANIFEST_PATH, SPLIT_MANIFEST_PATH, PARTITION, OUTPUT_FOLDER, SENTENCE_BANK_PATH,
                                 load_rejection_settings(REJECTION_CALIBRATION_FILE) if REJECTION_CALIBRATION_FILE else None,
                                 device="cuda" if torch.cuda.is_available() else "cpu", pose_path_remapping=POSE_PATH_REMAPPING)
    print(json.dumps({k: metrics[k] for k in ("intended_clips", "failed_inputs", "recognition_greedy", "recognition_beam_search",
                                              "out_of_vocabulary", "signer_bootstrap_wer_interval", "computation")}, indent=1, default=str))
    print(json.dumps({k: v for k, v in (metrics.get("sentence") or {}).items() if k != "per_sentence"}, indent=1))
'''),
        markdown("## 4. Compare experiments"),
        code('''
rows = []
for name, path in COMPARE_METRICS_FILES.items():
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    sentence = values.get("sentence") or {}
    rows.append({"experiment": name, "partition": values["partition"], "wer_greedy": values["recognition_greedy"]["word_error_rate"],
                 "wer_beam": (values.get("recognition_beam_search") or {}).get("word_error_rate"),
                 "sentence_accuracy_end_to_end": sentence.get("end_to_end_sentence_accuracy"), "macro_f1": sentence.get("macro_f1"),
                 "rejection_rate": sentence.get("rejection_rate"), "split_hash": values["split_hash"]})
if rows:
    if len({row["split_hash"] for row in rows}) > 1:
        print("WARNING: these experiments used DIFFERENT splits: they are not directly comparable.")
    try:
        import pandas as pd
        from IPython.display import display
        display(pd.DataFrame(rows))
    except ImportError:
        print(json.dumps(rows, indent=1))
'''),
        markdown("Outputs: `OUTPUT_FOLDER/<partition>/` metrics.json, predictions.jsonl, per_signer_metrics.csv, per_sentence_metrics.csv, "
                 "confusion_matrix.csv, robustness.csv, plots/.\n\n" + SAVE_AND_RESUME),
    ])


def build_inference() -> dict:
    return notebook([
        markdown('''
# Inference demo: one complete PSL clip → verified Urdu sentence (or rejection)

Pose files run without MediaPipe. A video needs the MediaPipe environment (Python 3.12 venv, created below only when
`VIDEO_FILE` is set) and runs the existing extraction CLI unchanged. Closed-set: the answer is a verified bank sentence or
a rejection. Offline complete-clip inference, not streaming. Speech (optional) sends ONLY the final Urdu text to the
provider (`gtts` needs internet).
'''),
        markdown("## 1. Settings"),
        code(PSL_LATEST_SETTINGS + '''
CHECKPOINT_PATH = None                  # auto-select the attached PSL STJA best.pt
POSE_FILE = None                        # e.g. "/kaggle/input/pslpose-signer01/psl/signer01/01_05/01_05.npy"
VIDEO_FILE = None                       # a complete clip (exactly one of POSE_FILE / VIDEO_FILE)
VIDEO_AS_FLAT_POSE = False              # True matches training poses without extraction sidecars
REJECTION_CALIBRATION_FILE = None       # .../evaluation/validation/rejection_calibration.json
HAND_RECOVERY_CALIBRATION_FILE = None   # hand_recovery_calibration.json of the training extraction (video input)
GENERATE_SPEECH = False
SPEECH_PROVIDER = "gtts"                # needs internet access; "none" for text only
LAUNCH_GRADIO = False                   # local demo UI (no public share link)
'''),
        markdown("## 2. Environment"),
        code(PSL_LATEST_BOOTSTRAP + '''
POSE_PYTHON = None
if VIDEO_FILE:
    POSE_PYTHON = "/tmp/pose_env/bin/python"
    if not os.path.exists(POSE_PYTHON):   # same MediaPipe environment as notebooks/pose_extraction.ipynb
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", "/tmp/pose_env"], check=True)
        subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", POSE_PYTHON, "-r", str(REPOSITORY / "requirements.txt")], check=True)
'''),
        markdown("## 3. Translate"),
        code(DISCOVERY + '''
from raabta_mvs.inference import run_inference
if CHECKPOINT_PATH is None:
    from psl_baseline_inputs import discover_psl_checkpoint
    from raabta_mvs.checkpointing import compute_checkpoint_identity, load_checkpoint

    CHECKPOINT_PATH = discover_psl_checkpoint("MVS-1_PSL_STJA", "best.pt")
    saved = load_checkpoint(CHECKPOINT_PATH, "cpu")
    if saved["epoch"] != 69 or saved["metadata"]["model_configuration"]["spatial_encoder"] != "ctr_gcn_stja":
        raise ValueError("Attach the evaluated PSL STJA training output containing epoch 69's best.pt.")
    calibration = Path(REJECTION_CALIBRATION_FILE) if REJECTION_CALIBRATION_FILE else (
        Path(CHECKPOINT_PATH).parent.parent / "evaluation/validation/rejection_calibration.json"
    )
    provenance = json.loads(calibration.read_text(encoding="utf-8")).get("provenance", {})
    if (provenance.get("checkpoint_identity"), provenance.get("split_hash"), provenance.get("partition")) != (
        compute_checkpoint_identity(CHECKPOINT_PATH), saved["metadata"]["split_manifest_hash"], "validation"
    ):
        raise ValueError("The validation calibration does not match the default PSL checkpoint.")
    REJECTION_CALIBRATION_FILE = str(calibration)
    del saved
problems = check_paths_exist({"CHECKPOINT_PATH": CHECKPOINT_PATH, "POSE_FILE": POSE_FILE, "VIDEO_FILE": VIDEO_FILE})
if not CHECKPOINT_PATH or (POSE_FILE is None) == (VIDEO_FILE is None):
    problems.append("set CHECKPOINT_PATH and exactly one of POSE_FILE / VIDEO_FILE")
if problems:
    raise ValueError("\\n".join(problems))
result = run_inference(CHECKPOINT_PATH, POSE_FILE, VIDEO_FILE, None, REJECTION_CALIBRATION_FILE, "cpu", GENERATE_SPEECH, SPEECH_PROVIDER,
                       pose_python=POSE_PYTHON, hand_recovery_calibration_file=HAND_RECOVERY_CALIBRATION_FILE,
                       output_folder="/kaggle/working/inference", video_as_flat_pose=VIDEO_AS_FLAT_POSE)
from IPython.display import HTML, Audio, display
display(HTML(f"<div dir='rtl' style='font-size:28px'>{result.get('urdu_text') or result.get('user_message_urdu', '')}</div>"))
print(json.dumps({k: v for k, v in result.items() if k != "signals"}, indent=1, ensure_ascii=False, default=str))
if (result.get("speech") or {}).get("speech_generated"):
    display(Audio(result["speech"]["audio_file"]))
'''),
        code('''
if LAUNCH_GRADIO:
    import run_demo
    run_demo.launch_demo(CHECKPOINT_PATH, REJECTION_CALIBRATION_FILE, POSE_PYTHON, HAND_RECOVERY_CALIBRATION_FILE,
                         video_as_flat_pose=VIDEO_AS_FLAT_POSE)
'''),
    ])


HYPER_SETTINGS = MAIN_REPOSITORY_SETTINGS.replace(
    'REPOSITORY_BRANCH = "main"', 'REPOSITORY_BRANCH = "psl-hyper-gcn-mti-cslr"'
)
HYPER_BOOTSTRAP = BOOTSTRAP.replace(
    '    repository = Path("/tmp/RaabtaAI-PSL")',
    '    from tempfile import mkdtemp\n    repository = Path(mkdtemp(prefix="raabta-hyper-psl-")) / "repo"',
).replace(
    'RAABTA_GIT_TOKEN=read_kaggle_secret(GITHUB_TOKEN_SECRET_NAME)',
    'RAABTA_GIT_TOKEN=read_kaggle_secret(GITHUB_TOKEN_SECRET_NAME) if GITHUB_TOKEN_SECRET_NAME else ""',
).replace(
    '["git", "clone", "--quiet",',
    '["git", "clone", "--quiet", "--single-branch", "--branch", REPOSITORY_BRANCH,',
) + '''

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/psl_hyper_gcn_mti")
CACHE = Path("/kaggle/temp/psl_hyper_gcn_mti_cache")

def run(script, *arguments):
    subprocess.run([sys.executable, str(REPOSITORY / "scripts" / (script + ".py")), *map(str, arguments)],
                   cwd=REPOSITORY, check=True)

def choose_file(explicit, candidates, description):
    matches = [Path(explicit)] if explicit is not None else sorted(set(candidates))
    if len(matches) != 1 or not matches[0].is_file():
        raise ValueError(f"Expected one {description}, found {matches}. Check attachments or set its exact path.")
    return matches[0]

from psl_baseline_inputs import restore_psl_archive_if_needed
from raabta_mvs.dataset_manifest import load_manifest, remap_pose_paths

def checked_inventory(manifest, remapping):
    restore_psl_archive_if_needed(manifest)
    entries = remap_pose_paths([row for row in load_manifest(manifest) if row["dataset_name"] == "psl"], remapping)
    missing = [row["clip_id"] for row in entries if row["status"] == "available" and
               (not row.get("landmark_path") or any(not Path(row[key]).is_file() for key in
                ("landmark_path", "hand_source_path", "report_path") if row.get(key)))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} available clips have missing files. Examples: {missing[:8]}. "
                                "Attach the same pose version and check POSE_PATH_REMAPPING.")
    return entries
'''

HYPER_INPUTS = '''
manifest = choose_file(Path(PREPARED_FOLDER) / "psl_previous.jsonl" if PREPARED_FOLDER else None,
                       (path.with_name("psl_previous.jsonl") for path in INPUT.rglob("psl_six_fold.json")
                        if path.parent.name == "01_folds"), "stage 01 manifest")
split_path = manifest.with_name("psl_six_fold.json")
from raabta_mvs.dataset_splitting import PSL_SIX_FOLD, load_split_manifest
split = load_split_manifest(split_path, load_manifest(manifest))
if split["protocol"] != PSL_SIX_FOLD:
    raise ValueError("Attach stage 01's psl_six_fold.json.")
print("Frozen split hash:", split["split_hash"])
'''


def build_hyper_psl_prepare() -> dict:
    return notebook([
        markdown("""# 01 · Freeze the six PSL signer folds
Use a private Kaggle CPU notebook with Internet on. The setup cell clones Raabta using the existing
`github_token1` secret. For unauthenticated access set `GITHUB_TOKEN_SECRET_NAME = None`.

Attach the saved output of **validation_before_mvs/prepare_psl_training_data.ipynb**, which provides
`raabta_mvs_data/psl/psl_previous.jsonl`, and **the same PSL pose package**. To regenerate the old manifest,
use that old notebook with the MSKA **mska-psl-dataset-restructuring** output (`psl_pose_release/psl/` and
`pose_sources.csv`) and the CoSign **cosign_psl_01_input_audit** output (`cosign_psl_inputs/psl_manifest.csv`).
The repo's **pose_extraction/restructure_psl_pose_dataset.ipynb** is the matching local packaging notebook.

Use the original unfiltered inventory. No spreadsheet attachment is needed. The repository CSV records
49 unchecked signer/sentence pairs from Sheet1 of status10-11-12.xlsx. Each ID like 10_03 covers every
take by signer 10 of sentence 3. The output CSV lists the actual excluded clip IDs, including repetitions.
Review the report and save a version. Use this new `01_folds` output in stages 02 and 03.
The six original signer assignments remain fixed."""),
        code(HYPER_SETTINGS + '''
SOURCE_MANIFEST = None   # optional exact path to old psl_previous.jsonl
POSE_PATH_REMAPPING = {}  # old absolute pose prefix -> new mount prefix, when mounts differ
'''),
        code(HYPER_BOOTSTRAP),
        code('''
source = choose_file(SOURCE_MANIFEST, INPUT.rglob("psl_previous.jsonl"), "old prepared PSL manifest")
import csv
import hashlib
from collections import Counter
from raabta_mvs.dataset_splitting import load_split_manifest

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

rules_path = REPOSITORY / "configs/psl_rejected_samples.csv"
with rules_path.open(encoding="utf-8-sig", newline="") as stream:
    rules = list(csv.DictReader(stream))

def pair(row):
    return int(row["signer_id"]), int(row["sentence_id"])

reasons = {pair(row): row["rejection_reason"] for row in rules}
if len(rules) != 49 or Counter(i for i, j in reasons) != {10: 23, 11: 14, 12: 12}:
    raise ValueError("Unexpected or duplicate rejection rules. Check the workbook export.")

inventory = [row for row in load_manifest(source) if row["dataset_name"] == "psl"]
kept, excluded = [], []
for row in inventory:
    if pair(row) in reasons:
        excluded.append(dict(sample_id=row["clip_id"], signer_id=row["signer_id"],
                             sentence_id=row["sentence_id"], rejection_reason=reasons[pair(row)]))
    else:
        kept.append(row)
if not excluded:
    raise ValueError("No rejection rules matched. Check that the source is the original PSL inventory.")
output = WORK / "01_folds"
output.mkdir(parents=True, exist_ok=True)
manifest = output / "psl_previous.jsonl"
if source.resolve() == manifest.resolve():
    raise ValueError("Choose the original input manifest.")
with manifest.open("w", encoding="utf-8") as stream:
    for row in kept:
        print(json.dumps(row, ensure_ascii=False), file=stream)
entries = checked_inventory(manifest, POSE_PATH_REMAPPING)
unverified = [row for row in entries if row["annotation_status"] != "verified" or not row.get("gloss_sequence")]
if any(row["status"] == "available" for row in unverified):
    raise ValueError("Available clips lack verified glosses. Review the old prep inventory.")
if unverified:
    print(f"{len(unverified)} failed clips lack verified references. They stay in the coverage inventory.")
run("create_dataset_splits", "--manifest", manifest, "--dataset-name", "psl",
    "--protocol", "psl_six_fold", "--output", output / "psl_six_fold.json")
split = load_split_manifest(output / "psl_six_fold.json", entries)
excluded_ids = {row["sample_id"] for row in excluded}
for fold in split["folds"]:
    if any(excluded_ids.intersection(ids) for ids in fold["clips"].values()):
        raise ValueError("Rejected clip in split.")
    print(fold["fold_index"], fold["signers"], fold["clip_counts"])

(output / "psl_rejected_pairs.csv").write_bytes(rules_path.read_bytes())
with (output / "psl_rejected_samples.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rules[0]))
    writer.writeheader()
    writer.writerows(excluded)
report = {
    "workbook": "status10-11-12.xlsx", "sheet": "Sheet1",
    "workbook_sha256": "2f46db76f801fc6201a0b28cb281a55310c65e89f24fc7d2ff286d2dfbb8b2c7",
    "policy": "FALSE rejects all repetitions of the signer/sentence pair",
    "repository_commit": COMMIT, "rules_sha256": digest(rules_path),
    "source_sha256": digest(source), "filtered_sha256": digest(manifest), "split_hash": split["split_hash"],
    "before": len(inventory), "excluded": len(excluded), "after": len(entries),
    "excluded_by_signer": dict(Counter(row["signer_id"] for row in excluded)),
    "excluded_by_status": dict(Counter(row["status"] for row in inventory if row["clip_id"] in excluded_ids)),
    "rejected_pairs": len(rules), "unmatched_pairs": sorted(reasons.keys() - set(map(pair, excluded))),
}
(output / "psl_exclusion_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
(output / "input_provenance.json").write_text(json.dumps({
    "repository_commit": COMMIT, "source_manifest": str(source), "pose_path_remapping": POSE_PATH_REMAPPING,
    "available_clips": sum(row["status"] == "available" for row in entries), "intended_clips": len(entries),
    "unverified_clip_ids": [row["clip_id"] for row in unverified]
}, indent=2))
print("Save and attach:", output)
'''),
    ])


def build_hyper_psl_train(b1=False) -> dict:
    return notebook([
        markdown("""# 09 · B1 — Fold 0 controlled training
Attach the **filtered** stage 01 output and original PSL pose package. Enable GPU and Internet.
Start fresh with palm normalization. Only wrist-relative XY units change. A hand with no usable palm
scale has its local channels masked. Global position, displacement and the original augmentation remain.
The independent speed experiment uses original features and widens training speed factors to 0.70–1.40.
This range is experimental. It does not estimate FPS. Train each experiment separately from scratch.
Keep the original greedy validation scheduler and checkpoint selection for comparability. After each session
score last.pt with the fixed calibrated decoder if time permits. Only validation contributes to those scores.
Use 20 epochs per session. For subsequent sessions attach the latest matching run and set RESUME_RUN_FOLDER
to its fold_0 directory. Never attach original model weights as a starting point.""") if b1 else markdown("""# 02 · Preflight and train one Hyper-GCN–MTI PSL fold
Use a private Kaggle GPU notebook with Internet on and the GitHub settings from stage 01.
Attach the saved `01_folds` output and the same PSL pose package. Start with `FOLD = 0`; save each fold separately.
Run 15–20 new epochs per session. The default schedule is 1–20, 21–40, 41–60. The four-hour
deadline can stop a session sooner. The final session only runs the epochs remaining to reach 60.
Validation runs every epoch. Greedy validation WER selects `best.pt`.

Start with `RESUME_RUN_FOLDER = None`. Save each version and attach the latest output on the next run.
Set `RESUME_RUN_FOLDER` to the saved `fold_N` directory containing `checkpoints/last.pt`,
`checkpoints/best.pt` and `logs/`. Keep the same fold and stage 01 version throughout.
After filtering rejected samples, start a fresh run. Use stage 03 after reaching the total fold target."""),
        code(HYPER_SETTINGS + ('''
EXPERIMENT = "palm"  # palm or speed, separate fresh runs
SCORE_SESSION_END = True
''' if b1 else '') + '''
PREPARED_FOLDER = None  # optional exact /kaggle/input/.../01_folds folder
POSE_PATH_REMAPPING = {}  # repeat the mapping from stage 01 if needed
FOLD = 0
MAX_EPOCHS = 60  # total fold cap, including epochs already saved in last.pt
EPOCHS_PER_SESSION = 20  # integer from 15 to 20
BATCH_SIZE = 32
VALIDATION_BATCH_SIZE = 32
GRADIENT_ACCUMULATION = 1
MIXED_PRECISION = "auto"  # native BF16 if available, otherwise FP16 with a gradient scaler
SESSION_LIMIT_MINUTES = 240  # from notebook setup through output saving
CHECKPOINT_RESERVE_MINUTES = 5
RUN_EXTENDED_PREFLIGHT = False
RESUME_RUN_FOLDER = None
'''),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        code('''
import shutil
import torch

from raabta_mvs.checkpointing import load_checkpoint

def session_target(completed):
    if type(EPOCHS_PER_SESSION) is not int or not 15 <= EPOCHS_PER_SESSION <= 20:
        raise ValueError("Choose 15 through 20 epochs per session.")
    if completed >= MAX_EPOCHS:
        raise ValueError(f"Already at epoch {completed}. The fold target is {MAX_EPOCHS}.")
    return min(completed + EPOCHS_PER_SESSION, MAX_EPOCHS)

def train_once(*arguments):
    # Avoid inherited child descriptors being captured twice by Kaggle.
    command = [sys.executable, "-u", str(REPOSITORY / "scripts/train_mvs.py"), *map(str, arguments)]
    with subprocess.Popen(command, cwd=REPOSITORY, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU accelerator in Kaggle Settings.")
if type(FOLD) is not int or FOLD not in range(6):
    raise ValueError("FOLD must be an integer from 0 through 5.")
checked_inventory(manifest, POSE_PATH_REMAPPING)
name = f"fold_{FOLD}"
''' + ('''
from raabta_mvs.feature_extraction import HYPER_GCN_FEATURE_SCHEMA, PALM_FEATURE_SCHEMA
if FOLD != 0 or EXPERIMENT not in ("palm", "speed"):
    raise ValueError("B1 compares palm and speed independently on Fold 0.")
if split["split_hash"] != "ac5d816212789be740d95bdd635fefb7b5d2c57462ac0ee5454751fa9f8e1bf1":
    raise ValueError("Attach the same filtered 01_folds version used in the original Fold 0 run.")
schema = PALM_FEATURE_SCHEMA if EXPERIMENT == "palm" else HYPER_GCN_FEATURE_SCHEMA
runs = WORK / "09_b1_training" / EXPERIMENT
''' if b1 else 'runs = WORK / "02_training"') + '''
folder = runs / name
options = {
    "data.manifest_path": str(manifest), "data.split_manifest_path": str(split_path),
    "data.pose_path_remapping": POSE_PATH_REMAPPING, "data.cache_folder": str(CACHE),
    "data.fold_index": FOLD, "data.batch_size": BATCH_SIZE, "data.validation_batch_size": VALIDATION_BATCH_SIZE,
    "data.training_wer_subset_size": 0,
    "training.gradient_accumulation_steps": GRADIENT_ACCUMULATION,
    "training.early_stopping_patience": None,
    "training.device": "cuda", "training.mixed_precision": MIXED_PRECISION,
    "experiment.output_root": str(runs), "experiment.name": name,
}
args = ["--config", REPOSITORY / "configs/psl_hyper_gcn_mti.yaml"]
''' + ('''
options["data.feature_schema"] = schema
if EXPERIMENT == "speed":
    options.update({"augmentation.temporal_speed.minimum": 0.70, "augmentation.temporal_speed.maximum": 1.40})
print("B1 experiment", EXPERIMENT, "feature schema", schema, "output", folder)
''' if b1 else '') + '''for key, value in options.items():
    args.extend(("--override", f"{key}={json.dumps(value)}"))
print("Fold signers:", split["folds"][FOLD]["signers"])

resume = []
completed = 0
if RESUME_RUN_FOLDER:
    source = Path(RESUME_RUN_FOLDER)
    is_snapshot = source.parent.name == name and source.name.startswith("epoch_")
    if (source.name != name and not is_snapshot) or not all((source / path).exists() for path in
                                                           ("checkpoints/last.pt", "checkpoints/best.pt", "logs")):
        raise ValueError("Select a saved fold folder or its epoch archive containing last.pt, best.pt and logs.")
    checkpoint = load_checkpoint(source / "checkpoints/last.pt", "cpu")
    if (checkpoint["metadata"]["split_manifest_hash"], checkpoint["metadata"]["fold_index"]) != (split["split_hash"], FOLD):
        raise ValueError("Checkpoint belongs to a different fold or inventory. Start fresh after filtering samples.")
''' + ('''
    for saved in (checkpoint, load_checkpoint(source / "checkpoints/best.pt","cpu")):
        meta = saved["metadata"]
        speed = meta["training_configuration"]["augmentation"]["temporal_speed"]
        expected = (0.70,1.40) if EXPERIMENT == "speed" else (0.85,1.15)
        if (meta["feature_schema"]["name"] != schema or meta["split_manifest_hash"] != split["split_hash"]
                or meta["fold_index"] != FOLD or (speed["minimum"],speed["maximum"]) != expected):
            raise ValueError("Select checkpoints from the same B1 experiment and fold.")
    del saved
''' if b1 else '') + '''    completed = checkpoint["epoch"]
    del checkpoint
target = session_target(completed)
args.extend(("--override", f"training.maximum_epochs={target}"))
print(f"Session epochs {completed + 1}–{target} of {MAX_EPOCHS}", flush=True)
if RESUME_RUN_FOLDER:
    if source.resolve() != folder.resolve():
        folder.mkdir(parents=True, exist_ok=False)
        for file in source.rglob("*"):
            if file.is_file():
                destination = folder / file.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, destination)  # keep the working copy writable
    resume = ["--resume-checkpoint", folder / "checkpoints/last.pt"]
else:
    if (folder / "checkpoints").exists():
        raise FileExistsError(f"{folder} already has checkpoints. Set RESUME_RUN_FOLDER or use a fresh session.")
    if RUN_EXTENDED_PREFLIGHT:
        run("preflight_training", *args, "--output-folder", WORK / "preflight" / name)
elapsed_minutes = (time.time() - NOTEBOOK_STARTED_AT) / 60
remaining_minutes = SESSION_LIMIT_MINUTES - CHECKPOINT_RESERVE_MINUTES - elapsed_minutes
if remaining_minutes <= 0:
    raise RuntimeError("The notebook session budget expired during setup, before training started.")
print(f"Time remaining for training and its data checks: {remaining_minutes:.1f} minutes", flush=True)
train_once(*args, *resume, "--session-deadline-minutes", remaining_minutes, "--skip-validation-evaluation")
summary = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))["summary"]
print(f"Run status: {summary['status']}; finished {summary['epochs_run']}/{MAX_EPOCHS} epochs")
if summary["epochs_run"] < MAX_EPOCHS:
    print("Save this output and resume from its fold folder next session.")
print(f"Notebook elapsed: {(time.time() - NOTEBOOK_STARTED_AT) / 60:.1f} minutes before Kaggle output collection")
print("Save this version with:", folder)
'''),
    ] + ([markdown("""## Session-end validation
Use width 5, penalty 1.6 and top-k 10 on the last completed epoch. This extra score does not change
the training schedule or best.pt. The deadline reserve takes priority. Save the full fold directory."""),
          code("""
from raabta_mvs.psl_b1 import score_session
if SCORE_SESSION_END:
    deadline = NOTEBOOK_STARTED_AT + 60*(SESSION_LIMIT_MINUTES-CHECKPOINT_RESERVE_MINUTES)
    result = score_session(folder,manifest,split_path,CACHE,POSE_PATH_REMAPPING,deadline,"cuda")
    print(json.dumps(result,indent=2))
print("Save this version with",folder)
""")] if b1 else []))


def session_training_cells():
    return [
        code("""
options = {**SETTINGS, "data.manifest_path":str(manifest), "data.split_manifest_path":str(split_path),
    "data.pose_path_remapping":POSE_PATH_REMAPPING, "data.cache_folder":str(CACHE),
    "data.fold_index":0, "data.batch_size":32, "data.validation_batch_size":32,
    "data.training_wer_subset_size":0, "training.gradient_accumulation_steps":1,
    "training.maximum_epochs":target, "training.early_stopping_patience":None,
    "training.device":"cuda", "training.mixed_precision":"auto",
    "experiment.output_root":str(runs), "experiment.name":folder.name}
deadline = NOTEBOOK_STARTED_AT + SESSION_LIMIT_MINUTES*60
minutes = (deadline-time.time())/60 - RESERVE_MINUTES
if minutes <= 0:
    raise RuntimeError("Setup exhausted the session budget.")
command = [sys.executable,"-u",str(REPOSITORY/"scripts/train_mvs.py"),
           "--config",str(REPOSITORY/"configs/psl_hyper_gcn_mti.yaml"),
           "--session-deadline-minutes",str(minutes),"--skip-validation-evaluation",*map(str,resume)]
for key,value in options.items():
    command.extend(["--override",f"{key}={json.dumps(value)}"])
with subprocess.Popen(command,cwd=REPOSITORY,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                      text=True,errors="replace") as process:
    for line in process.stdout:
        print(line,end="",flush=True)
    if process.wait():
        raise subprocess.CalledProcessError(process.returncode,command)
archive = backup(folder,split["split_hash"],WORK.parent)
"""),
        markdown("""## Compare last and best using the same calibrated decoder
Width 5, penalty 1.6, top-k 10. A deadline status means scoring did not finish. The initial ZIP remains
available if this cell fails. Download the final archive from the root of /kaggle/working."""),
        code("""
from IPython.display import FileLink, display
from raabta_mvs.psl_b1 import score_session
try:
    for kind in ("last","best"):
        result = score_session(folder,manifest,split_path,CACHE,POSE_PATH_REMAPPING,deadline-180,"cuda",kind)
        print(kind,json.dumps(result,indent=2))
        if result["status"]=="deadline":
            break
finally:
    archive = backup(folder,split["split_hash"],WORK.parent)
    display(FileLink(os.path.relpath(archive)))
"""),
    ]


def build_b2_hands() -> dict:
    return notebook([
        markdown("""# 11 · B2 residual hand MLP · Fold 0
Enable GPU, Internet and github_token1. Attach filtered Notebook 01 folds, original pose package
and Notebook 09 palm Fold 0 epoch 60 last.pt (or its ZIP). Do not use the B1c or speed run.
Leave COMPLETED_EPOCHS at zero for initialization. The original classifier and backbone are reused.
Use Save Version and Run All. Download the B2 ZIP from /kaggle/working.
If interrupted after a saved epoch, replace the B1a input with the B2 ZIP or extracted fold_0
and set COMPLETED_EPOCHS to the last completed B2 epoch."""),
        code(HYPER_SETTINGS + """
COMPLETED_EPOCHS = 0
SOURCE = None  # optional exact path to B1a last.pt or ZIP, or B2 ZIP / fold_0 on resume
PREPARED_FOLDER = None
POSE_PATH_REMAPPING = {}
SESSION_LIMIT_MINUTES = 240
RESERVE_MINUTES = 12
"""),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        code("""
import torch
from raabta_mvs.psl_b2_session import SETTINGS, prepare, backup

if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU.")
runs = WORK / "11_b2_residual_hand_mlp"
folder = runs / "fold_0"
target = 20
resume = prepare(INPUT, folder, split["split_hash"], COMPLETED_EPOCHS, SOURCE)
print(f"B2 Fold 0 | Additional epochs {COMPLETED_EPOCHS+1} through {target}", resume)
checked_inventory(manifest, POSE_PATH_REMAPPING)
"""),
        markdown("""## Fine-tune and back up the full fold
Epochs 1–5 train only the shared hand MLP and zero-initialized residual projection at 3e-4.
Epochs 6–20 start joint training at 1e-5 for pretrained weights and 1e-4 for the branch.
Keep original MTI and the standard B1a speed range. Greedy validation WER selects best.pt.
The two phase counters are local to each phase. The ZIP uses cumulative B2 epochs."""),
        *session_training_cells(),
    ])


def build_b1c() -> dict:
    return notebook([
        markdown("""# 10 · B1c — Palm normalization and speed augmentation
Use a private Kaggle GPU notebook with Internet enabled. Attach the filtered 01_folds output and the
original PSL pose package. Start from scratch with COMPLETED_EPOCHS = 0 and no prior checkpoints.
For each new session attach only the latest B1c ZIP or its extracted fold_0 plus those same two inputs.
Set COMPLETED_EPOCHS to the actual last epoch on the archive. Normal schedule is 1–25, 26–50, 51–60.
The four-hour deadline may shorten a session. Use Save Version → Save & Run All and download the ZIP.
Keep the greedy validation WER scheduler and best.pt selection. Beam results are validation diagnostics."""),
        code(HYPER_SETTINGS + """
COMPLETED_EPOCHS = 0
RESUME_SOURCE = None  # automatic discovery or exact B1c ZIP / extracted fold_0 path
PREPARED_FOLDER = None
POSE_PATH_REMAPPING = {}
EPOCHS_PER_SESSION = 25
MAX_EPOCHS = 60
SESSION_LIMIT_MINUTES = 240
RESERVE_MINUTES = 10  # training cutoff leaves time for beam scoring and ZIP collection
"""),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        code("""
import torch
from raabta_mvs.psl_b1c import SETTINGS, restore, backup

if not torch.cuda.is_available():
    raise RuntimeError("Enable a Kaggle GPU.")
if split["split_hash"] != "ac5d816212789be740d95bdd635fefb7b5d2c57462ac0ee5454751fa9f8e1bf1":
    raise ValueError("Use the original filtered stage 01 split for B1c.")
if (EPOCHS_PER_SESSION, MAX_EPOCHS) != (25,60):
    raise ValueError("B1c uses 25 new epochs at most and 60 total.")
runs = WORK / "10_b1c_palm_speed"
folder = runs / "fold_0"
resume = restore(INPUT,folder,COMPLETED_EPOCHS,split["split_hash"],RESUME_SOURCE)
target = min(MAX_EPOCHS, COMPLETED_EPOCHS + EPOCHS_PER_SESSION)
print(f"B1c Fold 0 | Session epochs {COMPLETED_EPOCHS+1}–{target} of {MAX_EPOCHS}", flush=True)
print("Training overrides",SETTINGS)
checked_inventory(manifest,POSE_PATH_REMAPPING)
"""),
        markdown("""## Train and immediately save a verified ZIP
Local XY uses the median palm length for each hand. Temporal speed factors are 0.70–1.40 with probability
0.40 on training clips. Batch size, optimizer, architecture, seed and split match the B1 comparison."""),
        *session_training_cells(),
    ])


def build_hyper_psl_evaluate() -> dict:
    return notebook([
        markdown("""# 03 · Evaluate held-out PSL signers and pool the six folds
Attach stage 01, the same PSL pose package, and the six **completed** stage-02 runs. The notebook evaluates each
fold's validation-selected `best.pt` on its two test signers and pools the edit counts. Set `FOLDS` to a subset for
a single-fold check. Pooled metrics require all six folds in one evaluation. Keep Internet on for the clone.
A GPU is recommended. For CPU evaluation set `DEVICE = "cpu"`."""),
        code(HYPER_SETTINGS + '''
PREPARED_FOLDER = None
POSE_PATH_REMAPPING = {}  # leave empty to reuse the checkpoint's mapping
FOLDS = list(range(6))
RUN_FOLDERS = {}  # optional exact folders, e.g. {0: "/kaggle/input/.../02_training/fold_0"}
DEVICE = "cuda"
'''),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        code('''
from raabta_mvs.checkpointing import load_checkpoint
from raabta_mvs.evaluation import evaluate_partition

if not FOLDS or any(type(fold) is not int or fold not in range(6) for fold in FOLDS) or len(set(FOLDS)) != len(FOLDS):
    raise ValueError("FOLDS must contain distinct integers from 0 through 5.")
output = WORK / "03_evaluation"
checkpoints = list(INPUT.rglob("best.pt"))
predictions = {}
benchmark_settings = set()
for fold in sorted(FOLDS):
    name = f"fold_{fold}"
    folder = RUN_FOLDERS.get(fold)
    best = choose_file(Path(folder) / "checkpoints/best.pt" if folder else None,
                       (path for path in checkpoints if path.parent.parent.name == name), f"{name} best.pt")
    report = json.loads((best.parent.parent / "run_metadata.json").read_text(encoding="utf-8"))
    if report["summary"]["status"] != "completed":
        raise ValueError(f"{name} needs a completed training run.")
    meta = load_checkpoint(best)["metadata"]
    settings = meta["training_configuration"]
    if (meta["fold_index"] != fold or meta.get("model_family") != "hyper_gcn_mti"
            or meta["model_configuration"].get("hyper_gcn_incidence") != "vertex_topk_v2"
            or meta["split_manifest_hash"] != split["split_hash"]):
        raise ValueError(f"{best} is not the corrected Hyper-GCN–MTI checkpoint for this fold and split.")
    benchmark_settings.add(json.dumps([settings["model"], settings["decoding"]], sort_keys=True))
    if len(benchmark_settings) > 1:
        raise ValueError("The attached runs use different model or decoding settings.")
    remapping = POSE_PATH_REMAPPING or settings["data"]["pose_path_remapping"]
    checked_inventory(manifest, remapping)
    metrics = evaluate_partition(best, manifest, split_path, "test", output / name, device=DEVICE,
                                 cache_folder=CACHE, pose_path_remapping=remapping)
    predictions[fold] = output / name / "test/predictions.jsonl"
    print(name, metrics["recognition_greedy"])
if set(predictions) == set(range(6)):
    pooled = output / "out_of_fold_metrics.json"
    run("aggregate_psl_folds", "--manifest", manifest, "--split-manifest", split_path,
        "--predictions", *(predictions[fold] for fold in range(6)), "--output", pooled)
    print("Pooled results:", pooled)
print("Save test results:", output)
'''),
    ])


def build_hyper_psl_diagnostics() -> dict:
    return notebook([
        markdown("""# 05 · Fold 0 recognition and architecture diagnostics
Use a private Kaggle GPU notebook with Internet on. Attach the filtered stage 01 output, the same PSL poses,
and the final stage 02 Fold 0 output containing **checkpoints/best.pt** from epoch 59. No test poses are scored.
The optional baseline must have been trained on the same filtered inventory and frozen six-fold split.
The notebook uses the checkpoint vocabulary and normalization without fitting or updating weights.
Greedy full-precision evaluation can differ slightly from mixed-precision training logs."""),
        code(HYPER_SETTINGS + """
PREPARED_FOLDER = None
POSE_PATH_REMAPPING = None  # defaults to the saved mapping
BEST_PT = None  # set exact path if multiple fold_0 outputs are attached
BASELINE_PT = None  # optional exact path to a matched CTR-GCN–STJA best.pt
PROBES_PER_SIGNER = 16
"""),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        markdown("""## Checkpoint and data integrity
The inventory pass prepares training and validation clips. It can take several minutes before scoring begins.
The checkpoint must match the split, inventory, architecture, fold and epoch. Check the displayed commit and counts."""),
        code("""
import torch
import pandas as pd
from raabta_mvs.psl_diagnostics import Audit, save
from raabta_mvs.checkpointing import load_checkpoint

restore_psl_archive_if_needed(manifest)
device = "cuda" if torch.cuda.is_available() else "cpu"
def is_target(path):
    if BASELINE_PT and path == Path(BASELINE_PT):
        return False
    ck = load_checkpoint(path)
    meta = ck["metadata"]
    return (ck["epoch"] == 59 and meta["fold_index"] == 0 and meta["split_manifest_hash"] == split["split_hash"]
            and meta["model_configuration"].get("family") == "hyper_gcn_mti")

best = choose_file(BEST_PT, (p for p in INPUT.rglob("best.pt") if p.parent.name == "checkpoints"
                             and is_target(p)), "Fold 0 epoch 59 best.pt")
out = WORK / "05_diagnostics" / "fold_0" / "epoch_059"
print("Checkpoint", best, device, flush=True)
audit = Audit(best, manifest, split_path, out, CACHE, device, POSE_PATH_REMAPPING)
print(COMMIT, audit.info["checkpoint"], audit.info["training_feasibility"])
print("Verified validation clips", len(audit.validation), "Training clips", len(audit.train))
"""),
        markdown("""## 1 · Validation WER and CTC errors
Each unavailable verified validation clip counts as an empty prediction. Inspect insertions, substitutions and
deletions alongside blank frequency. Frequent blank frames are normal in CTC. Check for missing glosses and
empty transcripts before inferring blank collapse. WER is a fraction and uses total reference glosses."""),
        code("""
validation = audit.score("validation")
val = validation["overall"]
display(pd.DataFrame({"overall": val, **validation["by_signer"]}).T)
print("Difference from logged 79.32% in percentage points", round(100 * (val["word_error_rate"] - 0.7932), 4))
clips = pd.DataFrame(json.loads((out / "validation_predictions.json").read_text(encoding="utf-8")))
clips["errors"] = clips.substitutions + clips.deletions + clips.insertions
clips["blank_fraction"] = clips.blank_frames / clips.frames
display(clips.nlargest(12, "errors")[["clip_id","reference","prediction","blank_fraction","errors"]])
clips.to_csv(out / "validation_errors.csv", index=False)
"""),
        markdown("""## 2 · Full training-set WER
Use the original quality, normalization and CTC feasibility rules. A large positive gap suggests weaker
generalization. High WER on both partitions warrants investigating representation, optimization and labels."""),
        code("""
training = audit.score("train")
gap = 100 * (val["word_error_rate"] - training["overall"]["word_error_rate"])
display(pd.DataFrame({"training": training["overall"], "validation": val}).T)
print("Validation minus training WER in percentage points", round(gap, 3))
"""),
        markdown("""## 3 · Hyper-GCN spatial connections
Inspect the first eight frames of the first graph chunk for both spatial blocks. Check normalized membership,
masked vertices, top-k bounds, learned adaptive mixing per head and feature changes. The bypass experiment
uses the same seeded validation clips for all variants. These sensitivity measurements do not estimate retrained performance."""),
        code("""
probes = audit.probes(PROBES_PER_SIGNER)
print("Validation probe clips", len(probes["clip_ids"]))
display(pd.DataFrame(probes["spatial"]))
effects = pd.DataFrame(probes["ablations"]).T
display(effects.loc[["intact","skip_spatial"]])
"""),
        markdown("""## 4 · MTI temporal information exchange
A controlled single-joint impulse at the start, middle and end measures which output frames change.
Two width-five layers can reach four frames each way. Boundary impulses must stay within the clip.
Compare with bypassing both temporal blocks on real clips."""),
        code("""
print(probes["temporal"])
display(effects.loc[["intact","skip_temporal"]])
"""),
        markdown("""## 5 · Regional fusion
Remove one pooled region and its availability flag at a time immediately before fusion.
Positive delta WER means removal harmed this sample. Earlier cross-joint information can still be present.
Availability is the fraction of frames containing at least one usable joint in that region."""),
        code("""
print(probes["available_fraction"])
display(effects.loc[["intact","body","left_hand","right_hand","face"]])
effects.to_csv(out / "sensitivity.csv")
"""),
        markdown("""## 6 · Capacity and representation
Review parameter allocation, the train–validation gap and effective rank of centered fused features sampled
every fourth frame. Low rank can indicate redundant channels. A controlled width or depth experiment is
needed to establish whether more parameters help."""),
        code("""
print("Parameters", audit.info["parameters"], "WER gap (pp)", round(gap, 3))
display(pd.Series(audit.info["modules"], name="parameters").to_frame())
print("Effective rank", round(probes["effective_rank"], 2), "of", probes["dimensions"],
      "from", probes["sampled_frames"], "frames")
"""),
        markdown("""## 7 · Matched CTR-GCN–STJA comparison
Set BASELINE_PT above if a matched checkpoint is available. The old signer-independent split is incompatible.
Both models use greedy decoding on identical verified validation IDs, including failures. Review differences in
training eligibility, epoch and parameter count before attributing the gap to architecture."""),
        code("""
comparison = {"status": "No matched CTR-GCN–STJA checkpoint supplied"}
if BASELINE_PT:
    baseline = Audit(BASELINE_PT, manifest, split_path, out / "ctr_gcn_stja", CACHE, device,
                     POSE_PATH_REMAPPING, baseline=True)
    if [r["clip_id"] for r in baseline.validation] != [r["clip_id"] for r in audit.validation]:
        raise ValueError("Different validation cohorts.")
    other = baseline.score("validation")["overall"]
    comparison = dict(status="matched split", epoch=baseline.epoch, parameters=baseline.info["parameters"],
                      different_training_ids=len(set(audit.info["training_clip_ids"]) ^
                                                 set(baseline.info["training_clip_ids"])),
                      baseline=other, hyper_minus_baseline_pp=100*(val["word_error_rate"]-other["word_error_rate"]))
    display(pd.DataFrame({"Hyper-GCN–MTI": val, "CTR-GCN–STJA": other}).T)
print(comparison)
report = save(out / "summary.json", dict(commit=COMMIT, checkpoint=audit.info["checkpoint"],
              split=split["split_hash"], epoch=audit.epoch, validation=validation, training=training,
              gap_pp=gap, parameters=audit.info["parameters"], probes=probes, comparison=comparison))
print("Save this version and review summary.json in", out)
"""),
    ])


def build_psl_decoder_sweep() -> dict:
    return notebook([
        markdown("""# 06 · Stage A — Can decoding recover missing PSL glosses?
Use a private Kaggle GPU notebook with Internet enabled. Attach the same filtered 01 output, pose package
and final Fold 0 training output as Notebook 05. Only validation clips are scored. No training or test evaluation.
The saved checkpoint fingerprint comes from the Fold 0 diagnostic report. No Notebook 05 attachment is required."""),
        code(HYPER_SETTINGS + """
PREPARED_FOLDER = None
POSE_PATH_REMAPPING = None
BEST_PT = None  # optional exact path to the epoch 59 best.pt
CHECKPOINT_ID = "d76162d5c98cfd94"
PENALTIES = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]
BEAM_WIDTH = 5
TOP_K = 10
"""),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        markdown("""## 1 · Reproduce the original greedy decoder
Run one full-precision forward pass per validation clip. Frame scores stay in CPU memory for the sweep.
A small WER difference is possible across devices. Check the original 1,360 clips and 5,382 reference glosses."""),
        code("""
import torch
import pandas as pd
import matplotlib.pyplot as plt
from raabta_mvs.checkpointing import compute_checkpoint_identity
from raabta_mvs.psl_decoder_sweep import validation_scores, decode_setting, metrics
from raabta_mvs.psl_diagnostics import save

matches = sorted(p for p in INPUT.rglob("best.pt") if compute_checkpoint_identity(p) == CHECKPOINT_ID) if not BEST_PT else []
best = choose_file(BEST_PT, matches[:1], "Notebook 05 epoch 59 best.pt")
if compute_checkpoint_identity(best) != CHECKPOINT_ID:
    raise ValueError("This is not the checkpoint used for Notebook 05.")
restore_psl_archive_if_needed(manifest)
device = "cuda" if torch.cuda.is_available() else "cpu"
out = WORK / "06_decoder_sweep" / "fold_0" / "epoch_059"
out.mkdir(parents=True, exist_ok=True)
print("Checkpoint", best, device, flush=True)
bundle, clips = validation_scores(best, manifest, split_path, device, POSE_PATH_REMAPPING)
original = decode_setting(bundle, clips, 0, 0, TOP_K)
base = metrics(original)
print(base)
if (base["sequences"], base["reference_glosses"]) != (1360, 5382):
    raise ValueError("Validation inventory differs from Notebook 05.")
if abs(base["word_error_rate"] - 0.793385) > 0.001:
    raise ValueError("Greedy WER differs by over 0.1 percentage points. Check inputs before tuning.")
"""),
        markdown("""## 2 · Compare greedy and prefix beam search
Subtract a constant from the blank log score at each frame. Zero leaves the model unchanged.
Beam search sums alternative CTC paths and keeps the top candidate tokens per frame. It runs on CPU.
The reference transcript is used only for scoring. Each completed setting is saved immediately.
Rank by corpus WER. Break ties in favor of smaller penalties and then greedy decoding."""),
        code("""
if not PENALTIES or PENALTIES[0] != 0 or BEAM_WIDTH < 1 or TOP_K < 1:
    raise ValueError("Include zero first and use positive beam and pruning widths.")
results, signers = [], []
winner_key = None
for width in (0, BEAM_WIDTH):
    for penalty in PENALTIES:
        settings = dict(decoder="beam" if width else "greedy", width=width, penalty=penalty)
        rows = original if not width and not penalty else decode_setting(bundle, clips, width, penalty, TOP_K)
        result = dict(**settings, **metrics(rows))
        result["gain_pp"] = round(100 * (base["word_error_rate"] - result["word_error_rate"]), 4)
        results.append(result)
        for signer in sorted({r["signer"] for r in rows}):
            signers.append(dict(**settings, signer=signer, **metrics([r for r in rows if r["signer"] == signer])))
        pd.DataFrame(results).to_csv(out / "decoder_sweep.csv", index=False)
        pd.DataFrame(signers).to_csv(out / "by_signer.csv", index=False)
        key = (result["word_error_rate"], penalty, width)
        if winner_key is None or key < winner_key:
            winner_key, winner, selected = key, result, rows
        print(settings, "WER", result["word_error_rate"], "deletions", result["deletions"],
              "insertions", result["insertions"], flush=True)
table = pd.DataFrame(results)
display(table.sort_values(["word_error_rate","penalty","width"]))
"""),
        markdown("""## 3 · Inspect recovery and regressions
Positive gain means fewer errors. Compare the winner against the original greedy output on both signers.
A length ratio of 1 means the total gloss count matches the reference. It does not establish correctness.
The best validation result is a tuning estimate. No test WER is produced."""),
        code("""
def errors(row):
    return row["substitutions"] + row["deletions"] + row["insertions"]

changes = pd.DataFrame([dict(clip_id=b["clip_id"], signer=b["signer"], reference=b["reference"],
    greedy=a["prediction"], selected=b["prediction"], errors_removed=errors(a)-errors(b),
    empty_recovered=not a["prediction"] and bool(b["prediction"]))
    for a,b in zip(original, selected)])
changes.to_csv(out / "prediction_changes.csv", index=False, encoding="utf-8-sig")
report = save(out / "summary.json", dict(commit=COMMIT, checkpoint=CHECKPOINT_ID, split=split["split_hash"],
    fold=0, epoch=59, partition="validation", top_k=TOP_K, penalties=PENALTIES, original=base,
    best=winner, best_by_decoder={k:min((r for r in results if r["decoder"] == k),
        key=lambda r:(r["word_error_rate"],r["penalty"])) for k in ("greedy","beam")},
    improved=int((changes.errors_removed>0).sum()), worsened=int((changes.errors_removed<0).sum()),
    empty_to_nonempty=int(changes.empty_recovered.sum()), best_at_grid_edge=winner["penalty"]==max(PENALTIES)))
print(json.dumps(report, indent=2))
display(pd.DataFrame([r for r in signers if (r["width"],r["penalty"]) in
                       [(0,0),(winner["width"],winner["penalty"])]]))
display(changes.nlargest(8,"errors_removed"), changes.nsmallest(8,"errors_removed"))
fig, axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
for ax, (metric,label) in zip(axes.flat, [("word_error_rate","Validation WER"),("length_ratio","Predicted / reference glosses"),
        ("deletions","Deleted glosses"),("insertions","Inserted glosses")]):
    for name, group in table.groupby("decoder"):
        ax.plot(group.penalty, group[metric], marker="o", label=name)
    ax.set(xlabel="Blank penalty", ylabel=label)
    ax.grid(alpha=0.2)
    ax.legend()
axes[0,1].axhline(1,ls="--",color="gray")
fig.savefig(out / "tradeoffs.png",dpi=160)
plt.show()
print("Save this notebook version. Outputs in", out)
"""),
    ])


def build_psl_stage_a2() -> dict:
    return notebook([
        markdown("""# 07 · Fold 0 — Fine decoding and recognition errors
Use a private Kaggle GPU notebook with Internet enabled. Attach filtered stage 01, the original pose package
and the three saved Fold 0 training sessions (1–20, 21–40, 41–60). Only the final session is essential.
Earlier checkpoints are compared when present. No Notebook 05 or 06 attachment is needed.
Only train and validation are processed. Results are validation tuning estimates. No weights are changed.
Allow time for CPU beam search. Keep the notebook running while the settings are scored."""),
        code(HYPER_SETTINGS + """
PREPARED_FOLDER = None
POSE_PATH_REMAPPING = None
BEST_PT = None  # exact epoch 59 best.pt if needed
CHECKPOINT_PATHS = None  # optional list of exact best.pt and last.pt paths instead of automatic discovery
CHECKPOINT_ID = "d76162d5c98cfd94"
WIDTHS = [5, 10, 20]
PENALTIES = [i / 10 for i in range(10, 21)]
TOP_K = 10
"""),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        code("""
import pandas as pd
import torch
import matplotlib.pyplot as plt
from raabta_mvs.checkpointing import compute_checkpoint_identity
from raabta_mvs.psl_diagnostics import Audit, save
from raabta_mvs.psl_decoder_sweep import decode_setting, metrics
from raabta_mvs.psl_stage_a2 import collect, grouped, gloss_tables, coverage_bin, compare_checkpoints

paths = ([Path(p) for p in CHECKPOINT_PATHS] if CHECKPOINT_PATHS is not None else
         sorted(p for p in INPUT.rglob("*.pt") if p.name in ("best.pt","last.pt")))
matches = [p for p in paths if p.is_file() and compute_checkpoint_identity(p) == CHECKPOINT_ID]
best = choose_file(BEST_PT, matches[:1], "Notebook 06 epoch 59 best.pt")
if compute_checkpoint_identity(best) != CHECKPOINT_ID:
    raise ValueError("Select the epoch 59 checkpoint used in Notebook 06.")
print("Checkpoint candidates", *paths, sep=chr(10))
restore_psl_archive_if_needed(manifest)
out = WORK / "07_stage_a2" / "fold_0"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Preparing training and validation clips on", device, flush=True)
audit = Audit(best, manifest, split_path, out, CACHE, device, POSE_PATH_REMAPPING)
if (len(audit.train),len(audit.validation)) != (5144,1360):
    raise ValueError("Clip counts differ from Notebook 05. Check stage 01 and pose mounts.")
bundle = audit.bundle
clips, hands = collect(audit, bundle, "validation")
def export(name, rows, **kwargs):
    frame = pd.DataFrame(rows, **kwargs)
    frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
    return frame
"""),
        markdown("""## A · Fine-grained decoder sweep
Check the previous winner first. Compare 33 combinations on the same cached scores. Select the lowest
corpus WER, breaking ties by smaller width and then lower penalty. Per-signer results are descriptive only."""),
        code("""
grid = [(w,p) for w in WIDTHS for p in PENALTIES]
grid.remove((5,1.5))
grid.insert(0,(5,1.5))
results, by_signer = [], []
best_key = None
for index,(w,p) in enumerate(grid,1):
    rows = decode_setting(bundle, clips, w, p, TOP_K)
    score = metrics(rows)
    if index == 1:
        previous = score
        if score["reference_glosses"] != 5382 or abs(score["word_error_rate"]-0.596247)>0.001:
            raise ValueError("Could not reproduce Notebook 06 within 0.1 percentage points.")
    key = (score["word_error_rate"],w,p)
    if best_key is None or key < best_key:
        best_key, selected, validation = key, rows, score
        settings = dict(width=w,penalty=p,top_k=TOP_K)
    results.append(dict(width=w, penalty=p, **score))
    for signer, item in grouped(rows,lambda r:r["signer"]).items():
        by_signer.append(dict(width=w,penalty=p,signer=signer,**item))
    sweep = export("fine_sweep",results)
    export("sweep_by_signer", by_signer)
    print(index, "/", len(grid), w, p, score["word_error_rate"], flush=True)
print("Selected",settings)
display(sweep.sort_values(["word_error_rate","width","penalty"]).head(8))
ax = sweep.pivot(index="penalty",columns="width",values="word_error_rate").plot(marker="o",ylabel="Validation WER")
ax.figure.savefig(out/"fine_sweep.png",dpi=150,bbox_inches="tight")
plt.show()
for row in selected:
    row.update(hands[row["clip_id"]])
export("validation_predictions",selected)
del clips
"""),
        markdown("""## B · Optimized training WER
Decode the complete eligible training set using the same frozen setting as validation. No augmentation.
The gap measures unseen-signer performance on this fold. Training clips do not influence decoder selection."""),
        code("""
train_clips, _ = collect(audit, bundle, "train")
train_rows = decode_setting(bundle, train_clips, **settings)
del train_clips
training = metrics(train_rows)
gap = 100*(validation["word_error_rate"]-training["word_error_rate"])
export("train_predictions",train_rows)
export("partition_metrics",[dict(partition="train",**training),dict(partition="validation",**validation)])
display(pd.DataFrame({"train":training,"validation":validation}).T)
print("Validation minus training WER (pp)",round(gap,3))
"""),
        markdown("""## C · Gloss discrimination
Use the repository edit alignment, including its tie-breaking rule. Training count means occurrences in eligible
training references. Undefined rates are blank. Never-correct glosses must occur in validation. Check support
before interpreting extreme rates. Rank correlation describes association, not causality."""),
        code("""
glosses, pairs = gloss_tables(selected,audit.train)
g = export("gloss_metrics",glosses)
conf = export("confusions",pairs,columns=["reference","predicted","count"])
assert (g.deletions.sum(),g.substitutions.sum(),g.insertions.sum()) == tuple(validation[k] for k in
    ("deletions","substitutions","insertions"))
seen = g[g.support>0]
never = export("never_correct",seen[seen.never_correct].sort_values("support",ascending=False))
rho = seen.training_count.rank().corr(seen.recall.rank())
print("Training frequency vs validation recall, Spearman",rho,"Never correct",len(never))
for field in ("deletions","substitutions"):
    print("Most frequent",field)
    display(seen.nlargest(10,field))
display(conf.head(15),never.head(15))
"""),
        markdown("""## D · Sentence length
Group by reference gloss count. Also report each signer separately so differences in signer mix are visible.
Length associations alone cannot establish whether MTI needs a larger temporal window."""),
        code("""
def breakdown(key):
    for name, group in [("all",selected)] + [(str(s),[r for r in selected if r["signer"]==s])
                                            for s in sorted({r["signer"] for r in selected})]:
        for category,item in grouped(group,key).items():
            yield dict(signer=name,group=category,**item)
lengths = export("sentence_length",list(breakdown(lambda r:len(r["reference"]))))
display(lengths[lengths.signer=="all"])
"""),
        markdown("""## E · Hand availability
Left, right, both and neither are fractions of prepared frames. Missing, recovered and interpolated rates use
all hand slots (two per frame). Only usable recovered or interpolated slots count. Zero has its own bin.
Review the number of clips per bin and signer. An absent hand can reflect a one-handed sign."""),
        code("""
coverage = export("hand_coverage",[dict(feature=f,**item) for f in next(iter(hands.values()))
            for item in breakdown(lambda r:coverage_bin(r[f]))])
display(coverage[coverage.signer=="all"][["feature","group","sequences","word_error_rate","deletions","insertions","length_ratio"]])
"""),
        markdown("""## F · Compare available checkpoints
Session best and last epochs are 15/20, 36/40 and 59/60. A single decoder tuned on epoch 59 is applied
to every compatible checkpoint. This favors the tuning checkpoint. Missing or ambiguous epochs are flagged.
If needed, specify exact paths in CHECKPOINT_PATHS. No test partition is evaluated."""),
        code("""
comparison = compare_checkpoints(paths,audit,settings,selected,out)
checkpoints = export("checkpoint_comparison",comparison["checkpoints"])
display(checkpoints)
print("Ignored checkpoint paths",comparison["ignored"])
report = save(out/"summary.json",dict(commit=COMMIT,split=split["split_hash"],fold=0,checkpoint=CHECKPOINT_ID,
    selected_decoder=settings,previous_validation=previous,validation=validation,training=training,gap_pp=gap,
    gain_over_stage_a_pp=100*(previous["word_error_rate"]-validation["word_error_rate"]),
    never_correct=len(never),glosses_with_support=len(seen),frequency_recall_spearman=None if pd.isna(rho) else float(rho),
    length_groups=lengths.to_dict("records"),hand_groups=coverage.to_dict("records"),checkpoints=comparison["checkpoints"]))
from zipfile import ZipFile, ZIP_DEFLATED
with ZipFile(out/"stage_a2_results.zip","w",ZIP_DEFLATED) as archive:
    for file in sorted(out.iterdir()):
        if file.suffix in (".csv",".png",".json") and file.name!="inventory.json":
            archive.write(file,file.name)
print("Save this version and share",out/"stage_a2_results.zip")
"""),
    ])


def build_psl_implementation_audit() -> dict:
    return notebook([
        markdown("""# 08 · Fold 0 implementation audit before retraining
Use a private Kaggle GPU notebook with Internet enabled. Attach filtered stage 01, the same pose package,
the final stage 02 session and Notebook 07 output (or its stage_a2_results.zip).
Use epoch 59 to match the saved Stage A2 per-clip predictions. Test poses are excluded.
No updates to weights, annotations or splits. This notebook checks the current implementation against the
checkpoint settings and the paper comparison recorded in the repository."""),
        code(HYPER_SETTINGS + """
PREPARED_FOLDER = None
POSE_PATH_REMAPPING = None
BEST_PT = None
STAGE_07 = None  # exact archive or extracted directory containing summary.json and validation_predictions.csv
CHECKPOINT_ID = "d76162d5c98cfd94"
"""),
        code(HYPER_BOOTSTRAP),
        code(HYPER_INPUTS),
        code("""
from collections import Counter
import pandas as pd
import numpy as np
import torch
from raabta_mvs.checkpointing import compute_checkpoint_identity
from raabta_mvs.psl_diagnostics import Audit, save
from raabta_mvs.psl_implementation_audit import (GROUPS, augmentation_audit, classifier_audit, inspect_clip,
    probe_channels, review_queue, sample_entries, signer_probe)

matches = [p for p in INPUT.rglob("best.pt") if compute_checkpoint_identity(p)==CHECKPOINT_ID] if not BEST_PT else []
best = choose_file(BEST_PT, matches[:1], "Fold 0 epoch 59 best.pt")
if compute_checkpoint_identity(best)!=CHECKPOINT_ID:
    raise ValueError("Use the checkpoint from Notebook 07.")
if STAGE_07 is None:
    sources = list(INPUT.rglob("stage_a2_results.zip")) or [p.parent for p in INPUT.rglob("validation_predictions.csv")
        if (p.parent/"summary.json").exists() and json.loads((p.parent/"summary.json").read_text()).get("selected_decoder")]
    if len(sources)!=1:
        raise ValueError(f"Set STAGE_07 to the correct archive or extracted folder. Found {sources}")
    STAGE_07 = sources[0]
restore_psl_archive_if_needed(manifest)
out = WORK / "08_implementation_audit" / "fold_0"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Preparing train and validation data",device,flush=True)
audit = Audit(best,manifest,split_path,out,CACHE,device,POSE_PATH_REMAPPING)
bundle = audit.bundle
queue, variants = review_queue(audit,STAGE_07)
def export(name,rows):
    table = pd.DataFrame(rows)
    table.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    return table
print("Verified",len(audit.train),"training and",len(audit.validation),"validation clips")
"""),
        markdown("""## 1–5 · Normalization, feature dependence, hand provenance, wrist geometry and displacement
Count hand metadata paths on all eligible clips. For the detailed checks, sample one take per available
signer and sentence using seed 59. Reconstruct the ten channels from prepared coordinates. Verify masking,
first-frame displacement and finite standardized inputs. Motion is displacement per prepared step, not speed
per second. Palm length uses wrist to middle-finger base in shoulder widths.
Unknown image dimensions imply the square-aspect fallback. Raw and prepared slot counts can differ after resampling."""),
        code("""
metadata = {}
for part,entries in (("train",audit.train),("validation",audit.validation)):
    metadata[part] = dict(clips=len(entries),source_file=sum(bool(e.get("hand_source_path")) for e in entries),
        report_file=sum(bool(e.get("report_path")) for e in entries))
print("Full inventory",metadata)
sample = sample_entries(audit)
records, vectors = [], []
for i,(part,entry) in enumerate(sample):
    if i%50==0:
        print("Checking clip",i+1,"of",len(sample),flush=True)
    seq,_ = audit.data.store.prepare(entry)
    stats,features = inspect_clip(bundle,entry,seq)
    records.append(dict(partition=part,**stats,**probe_channels(bundle,features)))
    joint = features.reshape(len(features),89,10)
    vectors.append({name:np.concatenate([joint[:,:,ch].mean(0).ravel(),joint[:,:,ch].std(0).ravel()])
                    for name,ch in GROUPS.items()})
sample_table = export("clip_audit",records)
signer_table = export("signer_summary",sample_table.groupby(["partition","signer"]).agg(
    samples=("clip_id","size"), reliable_fraction=("reliable","mean"), known_size=("frame_size_known","mean"),
    shoulder_fraction=("raw_shoulder_fraction","median"), normalized_width=("normalized_width","median"),
    midpoint_residual=("midpoint_residual","median"), palm=("palm_width_units","median"),
    motion=("displacement_mean","median"), repeated_steps=("duplicate_source_steps","sum"),
    inferred_sources=("inferred_source","sum"), raw_recovered=("raw_recovered","sum"),
    prepared_recovered=("prepared_recovered","sum")).reset_index())
display(signer_table)
"""),
        markdown("""### Signer predictability and classifier sensitivity
Within each partition fit a nearest-centroid signer probe on temporal means and standard deviations.
Hold out entire sentence IDs in five groups. Compare against the majority signer. The diagnostic labels are
signer IDs only. These classifiers never affect recognition. Detectable identity may include visibility patterns.
The sensitivity score is mean frame probability total variation (0–1) after zeroing standardized channels
while keeping the validity flags. It measures dependence, not WER or causality."""),
        code("""
probes = []
for part,frame in sample_table.groupby("partition"):
    for name in GROUPS:
        probe = signer_probe([vectors[i][name] for i in frame.index],frame.signer.tolist(),frame.sentence.tolist())
        probes.append(dict(partition=part,feature=name,mean_tv=float(frame[name+"_tv"].mean()),**probe))
display(export("signer_probes",probes))
print("The repo packaging utility exports pose arrays and a source index. For inferred slots the original detector and recovery status cannot be distinguished.")
"""),
        markdown("""## 6 · Replay training augmentation
Run the actual dataset path at epoch 59 for sampled training clips only. Check finite outputs and minimum CTC
lengths. Applied counts are a deterministic replay with current code, not historical training logs."""),
        code("""
sample_ids = set(sample_table.clip_id)
aug = augmentation_audit(audit,[i for i,e in enumerate(audit.train) if e["clip_id"] in sample_ids])
print(json.dumps(aug,indent=2))
"""),
        markdown("""## 7 · CTC head and blank bias
Compare the trained head with a fresh model initialized using a fixed seed. Original initial weights were
not saved. Probability at zero input isolates the bias term. Compare it with actual frame probabilities.
The training scheduler monitors greedy validation WER. Notebook 07 tuned a separate beam decoder."""),
        code("""
head = classifier_audit(bundle)
head["mean_clip_blank_probability"] = float(sample_table.blank_probability.mean())
print(json.dumps(head,indent=2))
"""),
        markdown("""## 8 · Hyper-GCN and MTI connections
[Hyper-GCN, Figures 2–3 and Eqs. 6–11](https://arxiv.org/html/2411.14796) uses temporal pooling for graph
construction and learns edge weights. Raabta builds frame-wise memberships with unit edge weights and
blends physical and adaptive messages per head.
[TSkel-Mamba, Figure 3 and Eqs. 3–4](https://arxiv.org/html/2512.11503v1) motivates channel shifts at fixed
joints. Raabta centers offsets separately for each width and sends MTI outputs to regional fusion and CTC.
The checks below exercise these adaptations. They do not establish paper reproduction.
Graph statistics sample the first chunk. Bypasses and regional removals use up to 16 clips per validation signer."""),
        code("""
from raabta_mvs.hyper_gcn_mti import VERTEX_TOPK
enc = bundle.model.encoder
assert enc.joint_ids.shape==(89,64) and len(enc.spatial)==len(enc.temporal)==2
assert all(block.incidence_mode==VERTEX_TOPK for block in enc.spatial)
assert all([branch.width for branch in layer.branches]==[1,3,5] for layer in enc.temporal)
assert sum(enc.region_sizes)==89 and enc.fuse[0].in_features==260
assert enc.fuse[0].out_features==bundle.model.classifier.in_features==128
assert bundle.model.classifier.out_features==bundle.vocabulary.size_including_blank
architecture = audit.probes(16)
assert architecture["temporal"]["radius"]==4
print(architecture["temporal"])
display(pd.DataFrame(architecture["spatial"]),pd.DataFrame(architecture["ablations"]).T)
"""),
        markdown("""## 9 · Annotation review
Verify every validation reference against the saved predictions. Flag multiple reference variants per sentence ID
and rank recurring substitutions and deletions. The queue contains one row per aligned error of these types.
Check original clips with the professional signer before recording a decision. Gloss confusion alone cannot
establish an annotation error. The final archive contains clip IDs and glosses. Keep it private."""),
        code("""
review = export("signer_review_queue",queue)
pairs = export("review_priorities",review.groupby(["operation","reference_gloss","predicted_gloss"],dropna=False)
    .agg(events=("clip_id","size"),clips=("clip_id","nunique"),signers=("signer","nunique"))
    .reset_index().sort_values("events",ascending=False))
display(pairs[pairs.operation=="substitution"].head(15),pairs[pairs.operation=="deletion"].head(15))
print("Sentence IDs with multiple reference sequences",len(variants))
report = save(out/"summary.json",dict(commit=COMMIT,checkpoint=CHECKPOINT_ID,split=split["split_hash"],
    metadata=metadata,sample_size=len(records),signer_probes=probes,augmentation=aug,ctc_head=head,
    reference_variants=variants,review_events=len(queue),architecture=architecture))
from zipfile import ZipFile, ZIP_DEFLATED
with ZipFile(out/"implementation_audit.zip","w",ZIP_DEFLATED) as archive:
    for name in ["summary.json","clip_audit.csv","signer_summary.csv","signer_probes.csv",
                 "signer_review_queue.csv","review_priorities.csv"]:
        archive.write(out/name,name)
print("Save this version and share",out/"implementation_audit.zip")
"""),
    ])


def build_hyper_psl_archive() -> dict:
    return notebook([
        markdown("""# Optional · Archive a saved PSL checkpoint pair

Run this CPU notebook after any saved stage-02 version, including a session-deadline stop. Enable Internet
for the clone and attach the saved training output containing `fold_N/checkpoints/{last,best}.pt`,
`fold_N/logs/`, and `fold_N/run_metadata.json`. The pose and manifest datasets are unnecessary here.

Set `RUN_FOLDER` to that exact `fold_N` directory. Use a stable `RUN_ID` across resumed sessions and folds of
the same experiment. The notebook creates `checkpoints/psl/hyper_gcn_mti/<run-id>/fold_N/epoch_NNN/`
under its output folder. Each saved epoch contains `checkpoints/last.pt`, `checkpoints/best.pt`, a checksum
manifest with both checkpoint epochs, and logs for resuming.

To publish, enable a Kaggle Secret named `github_checkpoint_token` with Contents read/write access to the
destination repository. Set `PUBLISH_TO_GITHUB = True` after checking the repository's visibility.
Full checkpoints contain the learned weights, gloss vocabulary, and training metadata, including local data paths.
Anyone with access to the destination repository can read those files. You can set
`ARCHIVE_REPOSITORY` to a different repository you control if the checkpoints require private storage.
The publisher creates or updates the separate `psl-hyper-gcn-mti-checkpoints` branch."""),
        code(HYPER_SETTINGS + '''
RUN_FOLDER = None       # /kaggle/input/.../psl_hyper_gcn_mti/02_training/fold_0
RUN_ID = "psl-six-fold-v1"
PUBLISH_TO_GITHUB = False
ARCHIVE_REPOSITORY = GITHUB_REPOSITORY
GITHUB_WRITE_SECRET_NAME = "github_checkpoint_token"
'''),
        code(HYPER_BOOTSTRAP),
        code('''
import re
import tempfile

if RUN_FOLDER is None:
    raise ValueError("Set RUN_FOLDER to the attached stage-02 fold_N directory.")
arguments = ["--run-folder", RUN_FOLDER, "--run-id", RUN_ID, "--output-root", WORK / "04_checkpoint_archive"]
if not PUBLISH_TO_GITHUB:
    run("archive_psl_checkpoints", *arguments)
else:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", ARCHIVE_REPOSITORY):
        raise ValueError("Set ARCHIVE_REPOSITORY to the GitHub owner/repository slug.")
    with tempfile.TemporaryDirectory(prefix="raabta-checkpoint-auth-") as folder:
        askpass = Path(folder) / "askpass"
        askpass.write_text(chr(10).join(("#!/bin/sh", 'echo "$RAABTA_GIT_TOKEN"', "")), encoding="utf-8")
        askpass.chmod(0o700)
        environment = dict(os.environ, GIT_ASKPASS=str(askpass), GIT_TERMINAL_PROMPT="0",
                           RAABTA_GIT_TOKEN=read_kaggle_secret(GITHUB_WRITE_SECRET_NAME))
        remote = f"https://x-access-token@github.com/{ARCHIVE_REPOSITORY}.git"
        subprocess.run([sys.executable, str(REPOSITORY / "scripts/archive_psl_checkpoints.py"), *map(str, arguments),
                        "--publish-remote", remote], cwd=REPOSITORY, env=environment, check=True)
'''),
    ])


NOTEBOOKS = {
    "psl_hyper_gcn_mti/07_stage_b2_residual_hand_mlp/11_finetune_b1a_residual_hand_mlp_fold_0.ipynb": build_b2_hands,
    "psl_hyper_gcn_mti/06_stage_b_training/10_train_psl_b1c_palm_speed_fold_0.ipynb": build_b1c,
    "psl_hyper_gcn_mti/06_stage_b_training/09_train_psl_b1_fold_0.ipynb": lambda: build_hyper_psl_train(b1=True),
    "psl_hyper_gcn_mti/05_diagnostics/08_psl_implementation_audit.ipynb": build_psl_implementation_audit,
    "psl_hyper_gcn_mti/05_diagnostics/07_psl_fine_decoding_and_errors.ipynb": build_psl_stage_a2,
    "psl_hyper_gcn_mti/05_diagnostics/06_psl_ctc_decoder_sweep.ipynb": build_psl_decoder_sweep,
    "psl_hyper_gcn_mti/05_diagnostics/05_diagnose_psl_fold_0_epoch_059.ipynb": build_hyper_psl_diagnostics,
    "psl_hyper_gcn_mti/04_checkpoint_archive/04_archive_psl_checkpoints.ipynb": build_hyper_psl_archive,
    "psl_hyper_gcn_mti/01_data/01_prepare_psl_six_folds.ipynb": build_hyper_psl_prepare,
    "psl_hyper_gcn_mti/02_training/02_train_psl_hyper_gcn_mti_fold.ipynb": build_hyper_psl_train,
    "psl_hyper_gcn_mti/03_evaluation/03_evaluate_psl_hyper_gcn_mti_six_folds.ipynb": build_hyper_psl_evaluate,
    "pose_extraction/validate_pose_extraction.ipynb": build_validate_pose_extraction,
    "validation_before_mvs/validate_isharah_before_mvs.ipynb": build_validate_data_before_mvs,
    "validation_before_mvs/validate_training_pipeline_on_isharah.ipynb": build_validate_training,
    "validation_before_mvs/prepare_psl_training_data.ipynb": build_prepare_psl,
    "validation_before_mvs/preflight_psl_training.ipynb": lambda: build_validate_training(psl_only=True),
    "training/train_psl_from_scratch.ipynb": lambda: build_training_notebook(
        "Train RaabtaAI on PSL from scratch", "Attach the previous PSL poses and the prepared PSL manifest, frozen split and sentence bank. Use the same commit and settings as the PSL GPU preflight.",
        "psl_scratch", "MVS-1_PSL_SCRATCH", "configs/mvs_training.yaml", "leave empty for PSL scratch training", psl_only=True),
    "training/train_psl_default.ipynb": lambda: build_training_notebook(
        "Train the default RaabtaAI PSL recognizer",
        "Train CTR-GCN with joint-and-frame attention. Attach the previous PSL poses and saved PSL prep output.",
        "psl_scratch", "MVS-1_PSL_STJA", "configs/mvs_training.yaml", "leave empty for PSL scratch training",
        psl_only=True, spatial_encoder="ctr_gcn_stja"),
    "training/train_psl_stja_ablation.ipynb": lambda: build_training_notebook(
        "Train the PSL joint-and-frame attention ablation",
        "Attach the same version of the previous PSL poses and the same saved PSL prep output as the baseline. "
        "Start from scratch at a 20-epoch cap. Compare the saved validation metrics with the baseline at matching training budgets. "
        "This notebook evaluates validation only.",
        "psl_scratch", "MVS-1_PSL_STJA", "configs/mvs_training.yaml", "leave empty for PSL scratch training",
        psl_only=True, repository_branch="codex/psl-ctr-gcn-stja-baseline", spatial_encoder="ctr_gcn_stja"),
    "training/resume_psl_stja_epochs_21_to_60.ipynb": lambda: build_training_notebook(
        "Continue the PSL joint-and-frame attention ablation through epoch 60",
        "Resume the saved PSL STJA run from its epoch-20 checkpoint. This notebook evaluates validation only.",
        "psl_scratch", "MVS-1_PSL_STJA", "configs/mvs_training.yaml", "leave empty for PSL scratch training",
        psl_only=True, psl_epoch_cap=60, psl_resume_epoch=20,
        repository_branch="codex/psl-ctr-gcn-stja-baseline", spatial_encoder="ctr_gcn_stja"),
    "training/resume_psl_stja_epochs_61_to_100.ipynb": lambda: build_training_notebook(
        "Continue the PSL joint-and-frame attention ablation through epoch 100",
        "Resume the saved PSL STJA run from epoch 60. Validation early stopping is disabled for this run. "
        "The learning-rate scheduler and best-checkpoint selection still use validation WER. "
        "The training log reports validation metrics for each epoch, including epoch 100.",
        "psl_scratch", "MVS-1_PSL_STJA", "configs/mvs_training.yaml", "leave empty for PSL scratch training",
        psl_only=True, psl_epoch_cap=100, psl_resume_epoch=60, repository_branch="codex/psl-ctr-gcn-stja-baseline",
        spatial_encoder="ctr_gcn_stja", disable_early_stopping=True),
    "training/resume_psl_epochs_21_to_50.ipynb": lambda: build_training_notebook(
        "Continue RaabtaAI PSL training through epoch 50", "Resume the saved PSL scratch run from its epoch-20 checkpoint.",
        "psl_scratch", "MVS-1_PSL_SCRATCH", "configs/mvs_training.yaml", "leave empty for PSL scratch training",
        psl_only=True, psl_epoch_cap=50, psl_resume_epoch=20),
    "training/resume_psl_epochs_51_to_80.ipynb": lambda: build_training_notebook(
        "Continue RaabtaAI PSL training through epoch 80", "Resume the saved PSL scratch run from its epoch-50 checkpoint.",
        "psl_scratch", "MVS-1_PSL_SCRATCH", "configs/mvs_training.yaml", "leave empty for PSL scratch training",
        psl_only=True, psl_epoch_cap=80, psl_resume_epoch=50),
    "training/resume_psl_epochs_81_to_100.ipynb": lambda: build_training_notebook(
        "Continue RaabtaAI PSL training through epoch 100", "Resume the saved PSL scratch run from its epoch-80 checkpoint.",
        "psl_scratch", "MVS-1_PSL_SCRATCH", "configs/mvs_training.yaml", "leave empty for PSL scratch training",
        psl_only=True, psl_epoch_cap=100, psl_resume_epoch=80),
    "training/train_psl_baseline.ipynb": lambda: build_training_notebook(
        "Experiment 1: PSL-only baseline (MVS-1_PSL_SCRATCH)", "All parameters from scratch on PSL training signers; the reference for transfer.",
        "psl_scratch", "MVS-1_PSL_SCRATCH", "configs/mvs_training.yaml", "not used in this mode"),
    "training/train_isharah_pretraining.ipynb": lambda: build_training_notebook(
        "Isharah supervised CTC pretraining (source for Experiment 2)",
        "Saudi Sign Language glosses: own vocabulary and head. Unknown Isharah frame rate: frame indices kept (reported).",
        "isharah_pretraining", "ISHARAH_PRETRAINING", "configs/mvs_isharah_pretraining.yaml", "not used in this mode"),
    "training/finetune_psl_transfer.ipynb": lambda: build_training_notebook(
        "Experiment 2 (and 3): transfer the encoder to PSL and fine-tune",
        "Encoder from SOURCE_CHECKPOINT_PATH, new PSL head; head warm-up (encoder frozen) then full fine-tuning. Same PSL split as Experiment 1.\n"
        "Experiment 3: first run this notebook with TRAINING_MODE = \"isharah_intermediate\", CONFIG_FILE = \"configs/mvs_isharah_intermediate.yaml\" "
        "and the PSL baseline as source; then again in psl_transfer mode with that result as source and EXPERIMENT_NAME = \"MVS-3_PSL_ISHARAH_PSL\".",
        "psl_transfer", "MVS-2_ISHARAH_TO_PSL", "configs/mvs_psl_transfer.yaml", ".../ISHARAH_PRETRAINING/checkpoints/best.pt"),
    "evaluation/evaluate_mvs.ipynb": build_evaluate,
    "evaluation/evaluate_psl_baseline_test.ipynb": build_evaluate_psl_baseline,
    "evaluation/evaluate_psl_stja_test.ipynb": lambda: build_evaluate_psl_baseline(stja=True),
    "inference/inference_demo.ipynb": build_inference,
}


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parsed = parser.parse_args(arguments)
    different = []
    for name, builder in NOTEBOOKS.items():
        contents = builder()
        if name.startswith("psl_hyper_gcn_mti/"):
            for index, cell in enumerate(contents["cells"], start=1):
                cell["id"] = f"cell-{index}"
        text = json.dumps(contents, indent=1, ensure_ascii=False) + "\n"
        path = NOTEBOOK_FOLDER / name
        if parsed.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                different.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if different:
        print("notebooks differ from scripts/build_notebooks.py:", different)
        return 1
    print("notebooks", "match" if parsed.check else "written", ":", ", ".join(NOTEBOOKS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
