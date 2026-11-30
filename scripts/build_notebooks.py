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
REPOSITORY_BRANCH = "mvs-baseline"        # used only when REPOSITORY_COMMIT is None
REPOSITORY_COMMIT = None                  # full 40-character SHA for a reproducible run (printed below; record it in EXPERIMENTS.md)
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

VERIFICATION_REPOSITORY_SETTINGS = REPOSITORY_SETTINGS.replace('"mvs-baseline"', '"validate-data-before-mvs"')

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


def build_prepare_dataset() -> dict:
    return notebook([
        markdown('''
# Prepare an MVS dataset: manifest, annotations, sentence bank, signer-independent split, feature cache

Runs once per dataset and extraction version (PSL; Isharah for transfer). Works with previously extracted poses
(flat `.npy` files) and with the current extraction's clip folders. Annotations must be VERIFIED glosses (+ Urdu for PSL);
nothing is inferred from Urdu text. Save the version and attach its output to the training notebooks.
'''),
        markdown("## 1. Settings"),
        code(REPOSITORY_SETTINGS + '''
DATASET_NAME = "psl"                       # "psl" or "isharah"
POSE_ROOTS = []                            # folders with extracted poses, e.g. ["/kaggle/input/pslpose-signer01", ...]
EXTRACTION_LABEL = "improved"              # "previous" or "improved" (one extraction version per manifest)
CLIP_NAME_PATTERN = None                   # only for flat .npy files whose names the default patterns cannot read
ANNOTATION_FILES = []                      # verified annotation CSV/JSONL (templates/psl_sentence_annotations.TEMPLATE.csv)
ISHARAH_ANNOTATION_MAPPING = None          # dict like templates/isharah_annotation_mapping.TEMPLATE.yaml, for Isharah
SPLIT_PROTOCOL = "signer_independent"      # or grouped_cross_validation / unseen_sentence / unseen_signer_and_sentence
CROSS_VALIDATION_FOLDS = 4
VALIDATION_SIGNERS = None                  # None = adapted to the signer count (2 of 12)
TEST_SIGNERS = None                        # None = adapted (3 of 12)
SEED = 20261125
BUILD_FEATURE_CACHE = True                 # pre-compute the compact sequences so training does not re-read raw poses
FEATURE_CONFIG_FILE = "configs/mvs_training.yaml"
OUTPUT_FOLDER = "/kaggle/working/raabta_mvs_data"
'''),
        markdown("## 2. Environment"),
        code(BOOTSTRAP),
        markdown("## 3. Input discovery and validation"),
        code(DISCOVERY + '''
problems = check_paths_exist({"POSE_ROOTS": POSE_ROOTS, "ANNOTATION_FILES": ANNOTATION_FILES})
if not POSE_ROOTS:
    problems.append("POSE_ROOTS is empty")
if problems:
    raise FileNotFoundError("\\n".join(problems) + "\\nExpected annotation columns: dataset_name, sentence_id | clip_id, gloss_sequence, urdu_text")
OUTPUT = Path(OUTPUT_FOLDER)
(OUTPUT / "manifests").mkdir(parents=True, exist_ok=True)
(OUTPUT / "splits").mkdir(parents=True, exist_ok=True)
MANIFEST = OUTPUT / "manifests" / f"{DATASET_NAME}_{EXTRACTION_LABEL}.jsonl"
SENTENCE_BANK = OUTPUT / "manifests" / f"{DATASET_NAME}_sentence_bank.jsonl"
SPLIT = OUTPUT / "splits" / f"{DATASET_NAME}_{SPLIT_PROTOCOL}.json"
'''),
        markdown("## 4. Annotations and sentence bank"),
        code('''
import yaml, validate_annotations
mapping_file = None
if ISHARAH_ANNOTATION_MAPPING:
    mapping_file = OUTPUT / "isharah_annotation_mapping.yaml"
    mapping_file.write_text(yaml.safe_dump(ISHARAH_ANNOTATION_MAPPING))
elif ANNOTATION_FILES:
    arguments = ["--dataset-name", DATASET_NAME, *sum([["--annotations", f] for f in ANNOTATION_FILES], [])]
    if DATASET_NAME == "psl":
        arguments += ["--write-sentence-bank", str(SENTENCE_BANK)]
    else:
        arguments += ["--no-urdu-required"]
    if validate_annotations.main(arguments) != 0:
        raise ValueError("annotations are invalid: fix the problems listed above")
else:
    print("No annotations: the manifest will support extraction validation only, not training.")
'''),
        markdown("## 5. Manifest (every intended clip, failures included)"),
        code('''
import build_dataset_manifest
arguments = ["--dataset-name", DATASET_NAME, "--extraction-label", EXTRACTION_LABEL, "--output", str(MANIFEST),
             *sum([["--pose-root", root] for root in POSE_ROOTS], [])]
if CLIP_NAME_PATTERN:
    arguments += ["--clip-name-pattern", CLIP_NAME_PATTERN]
if mapping_file:
    arguments += ["--isharah-annotation-mapping", str(mapping_file)]
else:
    arguments += sum([["--annotations", f] for f in ANNOTATION_FILES], [])
if build_dataset_manifest.main(arguments) != 0:
    raise RuntimeError("manifest building failed: see the problems above")
'''),
        markdown("## 6. Signer-independent split"),
        code('''
import create_dataset_splits
arguments = ["--manifest", str(MANIFEST), "--dataset-name", DATASET_NAME, "--protocol", SPLIT_PROTOCOL, "--seed", str(SEED),
             "--folds", str(CROSS_VALIDATION_FOLDS), "--output", str(SPLIT)]
if VALIDATION_SIGNERS is not None:
    arguments += ["--validation-signers", str(VALIDATION_SIGNERS)]
if TEST_SIGNERS is not None:
    arguments += ["--test-signers", str(TEST_SIGNERS)]
create_dataset_splits.main(arguments)
'''),
        markdown("## 7. Feature cache and readiness report"),
        code('''
if BUILD_FEATURE_CACHE and (ANNOTATION_FILES or ISHARAH_ANNOTATION_MAPPING):
    import prepare_mvs_features
    prepare_mvs_features.main(["--config", str(REPOSITORY / FEATURE_CONFIG_FILE),
                               "--override", f"experiment.training_mode={'psl_scratch' if DATASET_NAME == 'psl' else 'isharah_pretraining'}",
                               "--override", f"data.dataset_name={DATASET_NAME}", "--override", f"data.manifest_path={MANIFEST}",
                               "--override", f"data.split_manifest_path={SPLIT}", "--override", f"data.cache_folder={OUTPUT / 'cache'}"])
print("manifest:", MANIFEST, "\\nsplit:", SPLIT, "\\nsentence bank:", SENTENCE_BANK if SENTENCE_BANK.exists() else None)
print(json.dumps(json.loads(MANIFEST.with_name(MANIFEST.stem + "_summary.json").read_text()), indent=1, ensure_ascii=False)[:4000])
'''),
        markdown(SAVE_AND_RESUME),
    ])


def build_validate_data_before_mvs() -> dict:
    return notebook([
        markdown('''
# Audit and prepare existing poses for MVS

CPU is enough. Attach the private combined pose version for each dataset you have. Start with Isharah and leave PSL and
ArabSign roots empty. Use `previous` for the preserved extraction and record the Kaggle dataset version in `input_version`.
Use the directory above the signer or clip folders, with a layout that preserves signer and clip IDs.

Supply verified annotations as UTF-8 CSV/TSV/JSONL, or for Isharah and ArabSign supply a YAML column mapping based on
`templates/isharah_annotation_mapping.TEMPLATE.yaml`. The mapping's `path` is absolute or relative to the YAML file.
Canonical ArabSign rows use `dataset_name=arsl`. PSL needs verified sentence-level glosses and Urdu.
An optional `expected_inventory` CSV based on `templates/dataset_manifest.TEMPLATE.csv` identifies missing clips with
no pose or extraction record. Set `pose_source_index` to the packaging run's `pose_sources.csv` if you have it, to check
that every packaged pose made it into the Kaggle attachment. A pose-only run still produces an integrity audit and manifest.
'''),
        markdown("## Settings"),
        code(VERIFICATION_REPOSITORY_SETTINGS + '''
DATASETS = {
    "isharah": {"pose_roots": [], "input_version": None, "annotation_mapping": None},
    "psl": {"pose_roots": [], "input_version": None, "annotations": []},
    "arsl": {"pose_roots": [], "input_version": None, "annotation_mapping": None},
}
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
failures = [f"{name}: {result['error']}" for name, result in results.items() if result["status"] == "failed"]
if failures:
    raise RuntimeError("Dataset preparation failed.\\n" + "\\n".join(failures) + "\\nSee preparation_report.json and integrity.json.")
'''),
        markdown('''
Each prepared dataset folder contains its JSONL manifest, frozen split, readiness report and feature cache. PSL also has
`psl_sentence_bank.jsonl`. Save the split as an input for future runs using `frozen_split`. Use the original clip IDs across
extraction versions so the split can be reused byte for byte. Review known extraction failures before approving the data.
''' + "\n" + SAVE_AND_RESUME),
    ])


def build_validate_training() -> dict:
    return notebook([
        markdown('''
# Validate the training pipeline before full training (preflight)

Run this on the SAME accelerator and data as the training notebook. It runs (1) the repository's unit tests, (2) the
synthetic end-to-end smoke test (implementation check only), and (3) preflight checks on the REAL configuration and data:
environment and GPU, manifest/split leakage, data readiness and exclusions, vocabulary and OOV, CTC feasibility after the
temporal strides, standardisation statistics, a real batch, forward/backward, padding invariance, a short overfit on real
clips, checkpoint save/load, an epoch-time estimate and the sentence bank. The notebook FAILS (raises) if any check fails,
so a Save & Run All shows the problem.
'''),
        markdown("## 1. Settings"),
        code(VERIFICATION_REPOSITORY_SETTINGS + '''
DATASET = "isharah"                         # use "psl" to qualify the Task 8 run
MANIFEST_PATH = None                        # from validate_data_before_mvs.ipynb, e.g. .../isharah/isharah_previous.jsonl
SPLIT_MANIFEST_PATH = None
SENTENCE_BANK_PATH = None
POSE_PATH_REMAPPING = {}
FEATURE_SCHEMA = "mvs_core"
BATCH_SIZE = 16
EXTRA_OVERRIDES = []                        # e.g. ["model.temporal_strides=[1,1]"]
RUN_UNIT_TESTS = True
RUN_SYNTHETIC_SMOKE_TEST = True
SYNTHETIC_ENCODERS = ["linear_projection", "ctr_gcn"]
OVERFIT_CLIPS, OVERFIT_STEPS = 8, 60
SESSION_BUDGET_HOURS = 11.5
OUTPUT_FOLDER = "/kaggle/working/raabta_mvs_preflight"
'''),
        markdown("## 2. Environment"),
        code(BOOTSTRAP + '''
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
        smoke = run_smoke_test.run_smoke_test(Path(OUTPUT_FOLDER) / "smoke_test" / encoder, epochs=6, spatial_encoder=encoder, spatial_encoder="ctr_gcn", pose_visuals=False)
        print(json.dumps(smoke, indent=1, ensure_ascii=False, default=str)[:3000])
        if (not smoke["preflight_passed"] or smoke["training"]["status"] != "completed"
                or smoke["inference_status"] not in ("accepted", "rejected")):
            raise RuntimeError(f"synthetic smoke test failed for {encoder}")
'''),
        markdown("## 5. Preflight on the real data"),
        code(DISCOVERY + '''
from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.configuration import save_configuration
from raabta_mvs.training_preflight import run_preflight
if DATASET not in ("psl", "isharah"):
    raise ValueError("Choose psl or isharah.")
if not MANIFEST_PATH or not SPLIT_MANIFEST_PATH or (DATASET == "psl" and not SENTENCE_BANK_PATH):
    raise ValueError("Set the prepared manifest and frozen split, plus the verified sentence bank for PSL.")
if OVERFIT_CLIPS < 1 or OVERFIT_STEPS < 2:
    raise ValueError("Choose at least one overfit clip and at least two steps.")
problems = check_paths_exist({"MANIFEST_PATH": MANIFEST_PATH, "SPLIT_MANIFEST_PATH": SPLIT_MANIFEST_PATH, "SENTENCE_BANK_PATH": SENTENCE_BANK_PATH})
if problems:
    raise FileNotFoundError("\\n".join(problems))
config_file = "configs/mvs_training.yaml" if DATASET == "psl" else "configs/mvs_isharah_pretraining.yaml"
overrides = [f"data.manifest_path={MANIFEST_PATH}", f"data.split_manifest_path={SPLIT_MANIFEST_PATH}",
             f"data.feature_schema={FEATURE_SCHEMA}", f"data.batch_size={BATCH_SIZE}", f"data.pose_path_remapping={json.dumps(POSE_PATH_REMAPPING)}",
             f"data.cache_folder={OUTPUT_FOLDER}/cache", f"experiment.output_root={OUTPUT_FOLDER}"]
if SENTENCE_BANK_PATH:
    overrides.append(f"data.sentence_bank_path={SENTENCE_BANK_PATH}")
configuration = load_training_configuration(REPOSITORY / config_file, overrides + EXTRA_OVERRIDES + [
    "model.spatial_encoder=ctr_gcn", "training.device=cuda",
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
    "repository_commit": COMMIT, "dataset": DATASET, "spatial_encoder": "ctr_gcn", "gpu": torch.cuda.get_device_name(0),
    "preflight_passed": passed, "task_8_ready": passed and DATASET == "psl" and RUN_UNIT_TESTS and RUN_SYNTHETIC_SMOKE_TEST,
    "unit_tests_run": RUN_UNIT_TESTS, "synthetic_smoke_run": RUN_SYNTHETIC_SMOKE_TEST,
    "data": next((check["details"] for check in report["checks"] if check["check"] == "manifest, split and data readiness"), {}),
})
if not passed:
    raise RuntimeError("preflight FAILED: fix the failing checks before full training")
print("PREFLIGHT PASSED", report["counts"], "for", DATASET)
'''),
        markdown('''
## Fix and rerun

Use the failing cell log and `real_data/preflight_report.json` to fix the repository through Codex. Review and merge
the fixes into `main`, rerun this notebook with `REPOSITORY_COMMIT` set to that full main SHA, and record the SHA, frozen
split hash and input versions. Use that verified SHA and the same PSL inputs, batch size, feature schema and model overrides
in `train_psl_baseline.ipynb`. Start Task 8 when `verification.json` reports `task_8_ready: true` and you have reviewed warnings.
''' + "\n" + SAVE_AND_RESUME),
    ])


def build_training_notebook(title: str, description: str, mode: str, experiment: str, config_file: str, source_hint: str) -> dict:
    return notebook([
        markdown(f"# {title}\n\n{description}\n\n" + '''
Training uses a GPU accelerator (Settings → Accelerator). Without a GPU only `SMOKE_TEST = True` runs (tiny, CPU).
Checkpoints: `best.pt` (lowest validation WER, ties by validation loss), `last.pt` (every epoch), periodic copies.
Before a 12-hour session ends, training saves `last.pt` and stops (`SESSION_DEADLINE_MINUTES`); resume in a new session.
'''),
        markdown("## 1. Settings"),
        code((VERIFICATION_REPOSITORY_SETTINGS if mode == "psl_scratch" else REPOSITORY_SETTINGS) + f'''
EXPERIMENT_NAME = "{experiment}"
TRAINING_MODE = "{mode}"                 # psl_scratch | isharah_pretraining | psl_transfer | isharah_intermediate
CONFIG_FILE = "{config_file}"
MANIFEST_PATH = None                     # from prepare_mvs_dataset.ipynb output
SPLIT_MANIFEST_PATH = None               # the SAME split file for every PSL experiment
SENTENCE_BANK_PATH = None                # PSL verified sentence bank (.jsonl); None = derived from the manifest
POSE_PATH_REMAPPING = {{}}
FOLD_INDEX = 0
FEATURE_SCHEMA = "mvs_core"              # MUST match the source checkpoint's schema for transfer
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 1          # out of GPU memory: BATCH_SIZE = 8, GRADIENT_ACCUMULATION_STEPS = 2
MAXIMUM_EPOCHS = None                    # None = configuration value
LEARNING_RATE = None                     # None = configuration value (scratch modes only)
SEED = 20261125
SOURCE_CHECKPOINT_PATH = None            # {source_hint}
RESUME_CHECKPOINT_PATH = None            # .../{experiment}/checkpoints/last.pt from a saved earlier version (exact resume)
SMOKE_TEST = False                       # True: 2 epochs on <= 64 clips per partition (pipeline check only)
EXTRA_OVERRIDES = {['model.spatial_encoder=ctr_gcn'] if mode == 'psl_scratch' else '[]                     # e.g. ["data.allowed_training_quality_tiers=[A]"] for the Tier-A ablation'}
OUTPUT_ROOT = "/kaggle/working/raabta_mvs"
SESSION_LIMIT_HOURS = 12.0               # Kaggle's current limit (not a guarantee)
SHUTDOWN_RESERVE_MINUTES = 30            # kept free for the final checkpoint and evaluation
'''),
        markdown("## 2. Environment"),
        code(BOOTSTRAP + '''
import torch
GPU = torch.cuda.is_available()
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if GPU else "none")
if not GPU and not SMOKE_TEST:
    raise RuntimeError("No GPU: enable a GPU accelerator, or set SMOKE_TEST = True for a CPU pipeline check.")
'''),
        markdown("## 3. Inputs and configuration"),
        code(DISCOVERY + '''
from raabta_mvs.configuration import load_training_configuration, save_configuration
problems = check_paths_exist({"MANIFEST_PATH": MANIFEST_PATH, "SPLIT_MANIFEST_PATH": SPLIT_MANIFEST_PATH, "SENTENCE_BANK_PATH": SENTENCE_BANK_PATH,
                              "SOURCE_CHECKPOINT_PATH": SOURCE_CHECKPOINT_PATH, "RESUME_CHECKPOINT_PATH": RESUME_CHECKPOINT_PATH})
if not MANIFEST_PATH or not SPLIT_MANIFEST_PATH:
    problems.append("MANIFEST_PATH and SPLIT_MANIFEST_PATH are required (prepare_mvs_dataset.ipynb)")
if TRAINING_MODE in ("psl_transfer", "isharah_intermediate") and not (SOURCE_CHECKPOINT_PATH or RESUME_CHECKPOINT_PATH):
    problems.append(f"{TRAINING_MODE} needs SOURCE_CHECKPOINT_PATH")
if problems:
    raise ValueError("\\n".join(problems))
elapsed_minutes = (time.time() - NOTEBOOK_STARTED_AT) / 60
deadline_minutes = SESSION_LIMIT_HOURS * 60 - SHUTDOWN_RESERVE_MINUTES - elapsed_minutes
overrides = [f"experiment.name={EXPERIMENT_NAME}", f"experiment.training_mode={TRAINING_MODE}", f"experiment.seed={SEED}",
             f"experiment.output_root={OUTPUT_ROOT}", f"data.manifest_path={MANIFEST_PATH}", f"data.split_manifest_path={SPLIT_MANIFEST_PATH}",
             f"data.fold_index={FOLD_INDEX}", f"data.feature_schema={FEATURE_SCHEMA}", f"data.batch_size={BATCH_SIZE}",
             f"data.pose_path_remapping={json.dumps(POSE_PATH_REMAPPING)}", f"data.cache_folder={OUTPUT_ROOT}/cache",
             f"training.gradient_accumulation_steps={GRADIENT_ACCUMULATION_STEPS}", f"training.session_deadline_minutes={deadline_minutes:.0f}"]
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
print(json.dumps({k: configuration[k] for k in ("experiment", "data")}, indent=1, default=str))
'''),
        markdown("## 4. Train"),
        code('''
from raabta_mvs.experiment_pipeline import run_experiment
result = run_experiment(configuration, resume_checkpoint_path=RESUME_CHECKPOINT_PATH)
print(json.dumps(result["summary"], indent=1))
EXPERIMENT_FOLDER = Path(OUTPUT_ROOT) / EXPERIMENT_NAME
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
    print("Training stopped before completion (status", result["summary"]["status"], "): save this version, then resume with RESUME_CHECKPOINT_PATH.")
'''),
        code('''
from IPython.display import Image, display
for plot in sorted((EXPERIMENT_FOLDER / "plots").glob("*.png")):
    display(Image(filename=str(plot)))
'''),
        markdown('''
## Outputs and next steps

`/kaggle/working/raabta_mvs/<EXPERIMENT_NAME>/`: `resolved_config.yaml`, `run_metadata.json`, `dataset_summary.json`, `vocabulary.json`,
`feature_schema.json`, `normalization_statistics.json`, `split_manifest.json`, `sentence_bank.jsonl`, `checkpoints/{best,last}.pt`,
`logs/training_history.{csv,jsonl}`, `evaluation/validation/` (metrics, predictions, per-signer, confusion matrix,
`rejection_calibration.json`), `plots/`.

**Resume** after a session deadline or crash: save this version, attach its output, set `RESUME_CHECKPOINT_PATH` to
`.../checkpoints/last.pt` (same settings; a smaller batch with accumulation is allowed after out-of-memory) and Save & Run All.
**Test set:** evaluate once, after model and settings are final, with `evaluate_mvs.ipynb`.
''' + "\n" + SAVE_AND_RESUME),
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
        code(REPOSITORY_SETTINGS + '''
CHECKPOINT_PATH = None                  # .../checkpoints/best.pt
POSE_FILE = None                        # e.g. "/kaggle/input/pslpose-signer01/psl/signer01/01_05/01_05.npy"
VIDEO_FILE = None                       # a complete clip (exactly one of POSE_FILE / VIDEO_FILE)
REJECTION_CALIBRATION_FILE = None       # .../evaluation/validation/rejection_calibration.json
HAND_RECOVERY_CALIBRATION_FILE = None   # hand_recovery_calibration.json of the training extraction (video input)
GENERATE_SPEECH = False
SPEECH_PROVIDER = "gtts"                # needs internet access; "none" for text only
LAUNCH_GRADIO = False                   # local demo UI (no public share link)
'''),
        markdown("## 2. Environment"),
        code(BOOTSTRAP + '''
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
problems = check_paths_exist({"CHECKPOINT_PATH": CHECKPOINT_PATH, "POSE_FILE": POSE_FILE, "VIDEO_FILE": VIDEO_FILE})
if not CHECKPOINT_PATH or (POSE_FILE is None) == (VIDEO_FILE is None):
    problems.append("set CHECKPOINT_PATH and exactly one of POSE_FILE / VIDEO_FILE")
if problems:
    raise ValueError("\\n".join(problems))
result = run_inference(CHECKPOINT_PATH, POSE_FILE, VIDEO_FILE, None, REJECTION_CALIBRATION_FILE, "cpu", GENERATE_SPEECH, SPEECH_PROVIDER,
                       pose_python=POSE_PYTHON, hand_recovery_calibration_file=HAND_RECOVERY_CALIBRATION_FILE, output_folder="/kaggle/working/inference")
from IPython.display import HTML, Audio, display
display(HTML(f"<div dir='rtl' style='font-size:28px'>{result.get('urdu_text') or result.get('user_message_urdu', '')}</div>"))
print(json.dumps({k: v for k, v in result.items() if k != "signals"}, indent=1, ensure_ascii=False, default=str))
if (result.get("speech") or {}).get("speech_generated"):
    display(Audio(result["speech"]["audio_file"]))
'''),
        code('''
if LAUNCH_GRADIO:
    import run_demo
    run_demo.launch_demo(CHECKPOINT_PATH, REJECTION_CALIBRATION_FILE, POSE_PYTHON, HAND_RECOVERY_CALIBRATION_FILE)
'''),
    ])


NOTEBOOKS = {
    "validate_pose_extraction.ipynb": build_validate_pose_extraction,
    "prepare_mvs_dataset.ipynb": build_prepare_dataset,
    "validate_data_before_mvs.ipynb": build_validate_data_before_mvs,
    "validate_training_pipeline.ipynb": build_validate_training,
    "train_psl_baseline.ipynb": lambda: build_training_notebook(
        "Experiment 1: PSL-only baseline (MVS-1_PSL_SCRATCH)", "All parameters from scratch on PSL training signers; the reference for transfer.",
        "psl_scratch", "MVS-1_PSL_SCRATCH", "configs/mvs_training.yaml", "not used in this mode"),
    "train_isharah_pretraining.ipynb": lambda: build_training_notebook(
        "Isharah supervised CTC pretraining (source for Experiment 2)",
        "Saudi Sign Language glosses: own vocabulary and head. Unknown Isharah frame rate: frame indices kept (reported).",
        "isharah_pretraining", "ISHARAH_PRETRAINING", "configs/mvs_isharah_pretraining.yaml", "not used in this mode"),
    "finetune_psl_transfer.ipynb": lambda: build_training_notebook(
        "Experiment 2 (and 3): transfer the encoder to PSL and fine-tune",
        "Encoder from SOURCE_CHECKPOINT_PATH, new PSL head; head warm-up (encoder frozen) then full fine-tuning. Same PSL split as Experiment 1.\n"
        "Experiment 3: first run this notebook with TRAINING_MODE = \"isharah_intermediate\", CONFIG_FILE = \"configs/mvs_isharah_intermediate.yaml\" "
        "and the PSL baseline as source; then again in psl_transfer mode with that result as source and EXPERIMENT_NAME = \"MVS-3_PSL_ISHARAH_PSL\".",
        "psl_transfer", "MVS-2_ISHARAH_TO_PSL", "configs/mvs_psl_transfer.yaml", ".../ISHARAH_PRETRAINING/checkpoints/best.pt"),
    "evaluate_mvs.ipynb": build_evaluate,
    "inference_demo.ipynb": build_inference,
}


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parsed = parser.parse_args(arguments)
    different = []
    for name, builder in NOTEBOOKS.items():
        text = json.dumps(builder(), indent=1, ensure_ascii=False) + "\n"
        path = NOTEBOOK_FOLDER / name
        if parsed.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                different.append(name)
        else:
            path.write_text(text, encoding="utf-8")
    if different:
        print("notebooks differ from scripts/build_notebooks.py:", different)
        return 1
    print("notebooks", "match" if parsed.check else "written", ":", ", ".join(NOTEBOOKS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
