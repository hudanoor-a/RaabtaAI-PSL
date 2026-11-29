"""Generate the standalone combine notebook from the tested packaging module."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/pose_extraction/combine_pose_datasets.ipynb"
MODULE = ROOT / "src/raabta_pose_extraction/dataset_packaging.py"

OVERVIEW = """# Combine pose datasets

Attach the pose outputs of the three extraction notebooks. This notebook uses CPU and NumPy.

| Dataset | Input |
| --- | --- |
| Isharah | Per-signer datasets such as `isharah12-pose` or `isharah-signer12` with `12_0001.npy` |
| PSL | Full extraction from `pose_raw/psl/signerNN/*.npz`. Attach the Drive export or point to it under `INPUT_ROOTS`. |
| ArSL | One `Arabsign-NN-poses` folder per signer, containing `train` and `test`. |

The combined tree uses `dataset/signerNN/sentenceNN/SS_CC.npy`. Isharah sentence numbers
have four digits. PSL and ArSL have at least two. Multiple takes have an additional `_RR`
suffix. ArSL retains both splits and indexes train takes first when a sentence has takes in
both splits. PSL takes are ordered by source filename. Keep `pose_sources.csv` from the
output root to trace each pose to its source and recover the ArSL split.
"""

SETTINGS = '''from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working/combined_pose")
DATASETS = None  # Automatically select attached datasets, or enter ["isharah", "psl", "arsl"].
INPUT_ROOTS = {}  # Optional mapping from dataset name to a list of paths. These replace auto-discovered paths.
EXPECTED_SIGNERS = {"isharah": 18}  # Optionally add expected PSL or ArSL signer counts.

PUBLISH_DATASETS = []  # Add dataset names to upload to Kaggle.
VERSION_DATASETS = []  # Which of those names already have a Kaggle dataset.
KAGGLE_USERNAME = ""
KAGGLE_KEY_SECRET = "KAGGLE_KEY"
DATASET_SLUGS = {"isharah": "isharah", "psl": "psl-poses", "arsl": "arsl-poses"}
DATASET_LICENSES = {}  # Set applicable Kaggle license identifiers. The default is "unknown".
'''

COMBINE = '''packages = discover_packages(INPUT_ROOT) if INPUT_ROOT.is_dir() else {name: [] for name in WIDTHS}
packages.update(INPUT_ROOTS)
if set(packages) - WIDTHS.keys():
    raise ValueError(f"Use canonical dataset names in INPUT_ROOTS: {list(WIDTHS)}")
selected = DATASETS if DATASETS is not None else [name for name, paths in packages.items() if paths]
if not selected or set(selected) - WIDTHS.keys():
    raise ValueError("Select a valid dataset and attach its extraction outputs or set INPUT_ROOTS.")

plan = {}
for dataset in dict.fromkeys(selected):
    poses, signers = plan_dataset(dataset, packages[dataset], EXPECTED_SIGNERS.get(dataset))
    plan.update(poses)
    print(f"{dataset}: {len(poses):,} takes from signers {', '.join(f'{s:02d}' for s in signers)}")
write_datasets(plan, OUTPUT_ROOT)
print(f"Combined poses and source index: {OUTPUT_ROOT}")
'''

PUBLISH = '''import json
import subprocess

if PUBLISH_DATASETS:
    if not KAGGLE_USERNAME or set(PUBLISH_DATASETS) - set(selected) or set(VERSION_DATASETS) - set(PUBLISH_DATASETS):
        raise ValueError("Set KAGGLE_USERNAME and select publishing names from the datasets combined above.")
    from kaggle_secrets import UserSecretsClient

    environment = dict(os.environ, KAGGLE_USERNAME=KAGGLE_USERNAME,
                       KAGGLE_KEY=UserSecretsClient().get_secret(KAGGLE_KEY_SECRET))
    for dataset in dict.fromkeys(PUBLISH_DATASETS):
        slug = DATASET_SLUGS[dataset]
        identifier = f"{KAGGLE_USERNAME}/{slug}"
        with TemporaryDirectory(dir=OUTPUT_ROOT.parent) as temporary:
            upload = Path(temporary)
            metadata = {"title": slug, "id": identifier,
                        "licenses": [{"name": DATASET_LICENSES.get(dataset, "unknown")}]}
            (upload / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            shutil.make_archive(str(upload / dataset), "zip", root_dir=OUTPUT_ROOT, base_dir=dataset)
            args = ["version", "--message", "Combine signer pose exports"] if dataset in VERSION_DATASETS else ["create"]
            subprocess.run(["kaggle", "datasets", *args, "--path", str(upload)], env=environment, check=True)
        print(f"Upload submitted for https://www.kaggle.com/datasets/{identifier}")
'''


def build_notebook():
    sections = [
        ("overview", "markdown", OVERVIEW),
        ("settings", "code", SETTINGS),
        ("packaging", "code", MODULE.read_text(encoding="utf-8-sig")),
        ("combine", "code", COMBINE),
        ("publishing", "markdown", """## Publish to Kaggle

To publish, enable Internet, attach the Kaggle API key secret, and set `PUBLISH_DATASETS`
and `KAGGLE_USERNAME`. Each upload contains one top-level dataset directory.
PSL and ArSL default to `psl-poses` and `arsl-poses` because Kaggle requires six-character slugs.
The upload creates a private dataset by default. Check its Kaggle page for processing status.
Rerun only the upload cell to retry a failed upload, adjusting the selected names as needed.

The uploaded folders contain the pose arrays. The separately saved source index, original NPZ
metadata, and extraction reports are useful for tracking provenance, splits and frame rates.
"""),
        ("upload", "code", PUBLISH),
    ]
    cells = []
    for section, kind, source in sections:
        cell = dict(id=section, cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python",
                                                    "name": "python3"}}, nbformat=4, nbformat_minor=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n"
    if args.check:
        if not NOTEBOOK.exists() or NOTEBOOK.read_text(encoding="utf-8") != generated:
            parser.exit(1, f"Regenerate {NOTEBOOK.name} using {Path(__file__).name}\n")
    else:
        NOTEBOOK.write_text(generated, encoding="utf-8")
