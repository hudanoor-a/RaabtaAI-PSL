# RaabtaAI-PSL pose extraction

> **Final report of the signer split and hand-shape work:** [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) (results, links to the Kaggle and Colab notebooks, the model and the inference guide).

The three extraction notebooks below produce the inputs for the combined pose datasets.

| Dataset | Extraction notebook | Input to the combiner |
| --- | --- | --- |
| Isharah | [pose-estimation-isharah.ipynb](notebooks/pose_extraction/pose-estimation-isharah.ipynb) | Attach all 18 per-signer Kaggle pose exports, such as `isharah12-pose`. |
| PSL | [pose-estimation-psl.ipynb](notebooks/pose_extraction/pose-estimation-psl.ipynb) | Export or attach the full Colab run's `pose_raw/psl` folder from Drive. |
| ArSL | [pose-estimation-arabsign.ipynb](notebooks/pose_extraction/pose-estimation-arabsign.ipynb) | Attach each `Arabsign-NN-poses` folder with its `train` and `test` subfolders. |

Run [combine_isharah_pose_datasets.ipynb](notebooks/pose_extraction/combine_isharah_pose_datasets.ipynb) on Kaggle.
Use `INPUT_ROOTS` for custom mount names, or `DATASETS` to combine one language at a time. The
combiner copies Isharah and ArSL arrays and extracts PSL's `keypoints` arrays from the NPZ archives.
It writes one folder per language, for example `isharah/signer12/sentence0001/12_0001.npy`.
Multiple takes share a sentence folder and receive numbered suffixes. Keep `pose_sources.csv`
to trace those suffixes back to the original files and ArSL splits.

Set `PUBLISH_DATASETS`, `KAGGLE_USERNAME`, and the Kaggle secret to upload the combined datasets.
Run `python scripts/build_pose_packaging_notebook.py --check` to verify that the notebook matches its source.

## Command-line extraction

`scripts/extract_poses.py` provides the separate configurable extraction and validation workflow.
The paths and settings below describe this command-line workflow.

## Output

```text
<output_root>/<dataset>/                       dataset = isharah | arsl | psl
    signer<SS>/<SS>_<CCCC>/<SS>_<CCCC>.npy     (T, 1662) float32 poses, one row per frame
    signer<SS>/<SS>_<CCCC>/hand_source.npy     (T, 2) uint8 per hand slot: 0 empty, 1 Holistic, 2 recovered
    signer<SS>/<SS>_<CCCC>/extraction_report.json   source, fps, frame size, settings used, quality, reference comparison
    signer<SS>/<SS>_<CCCC>/pose<FFFF>.jpg      side-by-side review images (a sample of clips only)
    extraction_summary.json                    configuration, MediaPipe version, calibration, per-signer quality, gates
    clip_reports.jsonl                         one line per clip
    hand_recovery_calibration.json
    signer_outcomes.json                       passed and failed signers, with the failed gates and clips

<output_root>/<dataset>_FAILED_VALIDATION/     same layout, only for signers that failed
    signer<SS>/signer_failure.json             the gates it failed and any clip that could not be extracted
```

- **Row layout:** pose 33 × (x, y, z, visibility), left hand 21 × 3, right hand 21 × 3, face 468 × 3. A part not detected is all zeros. This is the layout of the original Isharah files, so the RaabtaAI data pipeline reads it unchanged.
- **Input:** one or more input folders per dataset (`--input-folder` repeated; on Kaggle Isharah is split into one dataset per signer, `signerNN-isharah1000`). Each clip's name starts with its input folder's name, so the signer number can come from the folder name (`signer02-isharah1000/0001`) or from the path inside it. `discover` warns when the two disagree. Signer and sentence come from the clip folder name (`00_0001`); intermediate folders such as `SarahAlyami/isharah500/00/` are ignored.
- **Naming:** numbers keep the padding the source uses, with a minimum per dataset (`naming` in the config). Isharah is always `signer00/00_0001` (2 + 4 digits, like the original pose files), even when only some signers run; PSL sentence 7 of signer 3 becomes `signer03/03_07`; a repetition gives `03_07_01`.
- **Pose file name:** each clip's pose file is named after the clip (`00_0001.npy`), not `pose.npy`. RaabtaAI's Isharah reader finds clips by that name, so Isharah output works there with only a new folder glob.
- **Pass or fail per signer:** `<output_root>/<dataset>/` holds only signers whose clips were all extracted and whose gates all pass, so it can be published as it is. A signer missing there failed; its folder and `signer_failure.json` are in `<dataset>_FAILED_VALIDATION/`. The extraction exits with code 0 only when every signer passed.
# RaabtaAI-PSL

Pakistani Sign Language (PSL) → Urdu, Minimum Viable System: MediaPipe pose extraction, then a single-stream
TCN-BiLSTM-CTC recogniser whose gloss probabilities select a **verified Urdu sentence from a closed sentence bank**, or
reject the input. This is vocabulary-constrained recognition with closed-set retrieval — not open translation — and
offline complete-clip inference, not streaming. Real PSL accuracy, WER and latency are **not yet measured**.

Project tracking: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md), [REQUIREMENTS.md](REQUIREMENTS.md), [PROGRESS.md](PROGRESS.md),
[DECISIONS.md](DECISIONS.md), [EXPERIMENTS.md](EXPERIMENTS.md). Details: [docs/](docs/).

## Packages

| Path | Job | Environment |
| --- | --- | --- |
| `src/raabta_pose_extraction/` | MediaPipe Holistic extraction, hand recovery, quality gates, Kaggle chain. The version merged into `main` (PR #2, commit `ad5771e`); its own documentation is [docs/extraction_reference.md](docs/extraction_reference.md). Not modified by the MVS work | Python 3.12 venv, `requirements.txt` |
| `src/raabta_mvs/` | everything downstream: pose reading (current and earlier extractions), extraction validation, manifests, annotations, splits, normalisation, features, model, training, transfer, decoding, sentence matching, evaluation, inference, preflight | Kaggle's Python + preinstalled PyTorch, `requirements-training.txt` (no MediaPipe) |

The extraction part of this README (output layout, settings, gates, Kaggle chain) is unchanged: see
[docs/extraction_reference.md](docs/extraction_reference.md).

## Workflow on Kaggle (details: [docs/kaggle_workflow.md](docs/kaggle_workflow.md))

| Step | Notebook | Needs |
| --- | --- | --- |
| Holistic `model_complexity` | 2 (heavy) | best upper-body and wrist landmarks |
| `static_image_mode` | false | tracking: steadier landmarks between frames |
| `smooth_landmarks` | true | MediaPipe's temporal filter on the pose |
| `refine_face_landmarks` | true | more precise lips and eyes; iris points 468-477 dropped to keep 1,662 values |
| detection / tracking confidence | 0.5 / 0.5 | 0.3 locked onto a poster behind Isharah signer 8 in an earlier trial |
| hand recovery | MediaPipe Hands (static, 2 hands, complexity 1, confidence 0.3) on frames with a pose and an empty hand slot | Holistic only looks near the pose wrist; recovered hands must pass 4 checks calibrated on Holistic's own hands |
| enhanced settings (retry) | same, plus frames with a short side under 512 px enlarged ×2 | used only for clips that fail the per-clip checks; the better extraction is kept |

**Not verified here:** the heavy pose model (complexity 2) is downloaded by MediaPipe at first use. The test suite therefore runs with complexity 1 offline; the shipped configuration runs on Kaggle with Internet on.

## Checks and gates

**Per-clip checks.** A clip that fails any of these is re-extracted with the enhanced settings:

- pose found in fewer than 90% of frames;
- more than 2% pose outlier frames. An outlier frame is one where the shoulder midpoint is more than 1 shoulder width from the clip median, or the shoulder width is outside 0.6-1.6 × the median: a jump to another person or a poster.

Few hands is not a retry reason: on signer 00 (first full run, 2026-11-29) the enhanced pass re-extracted 346 clips for few hands, took 26% of the run time, kept 104 of them with a median gain of 1.3 points, and did worse on the other 242.

**Gates**, per signer, set before any result; a signer passes only if all of its gates pass:

| Gate | Pass if |
| --- | --- |
| pose frames | ≥ 95% |
| pose outlier frames | ≤ 1% |
| face frames | ≥ 90%; skipped (and reported) for signers whose face is found in fewer than 20% of frames, for example niqabi signers |
| any-hand frames in the signing span | ≥ 80%. The signing span of a clip runs from its first to its last frame with a hand; the resting frames at the start and end (hands lowered, often out of the 256 × 256 frame) do not count. Whole-clip coverage is reported but blocks nothing |
| clips with no hand at all | ≤ 1% (such a clip has no signing span, so it is counted here instead) |
| only with `--reference-pose-folder` (not used by the notebook) | ≥ 99% of the signer's clips have an original pose file (a reference dataset not attached fails loudly); frame count equal to the original for ≥ 99% of those clips (catches a clip matched to the wrong frames); pose and any-hand coverage not below the original; median wrist offset from the original ≤ 0.10 shoulder widths. The overall any-hand gain (target ≥ 5 points) is reported but blocks no signer |
| clips written | at most 1% of the signer's clips not extracted (unreadable source, crash, timeout); those clips are listed in `signer_failure.json` / `clip_reports.jsonl` and absent from the output |

**Robustness.** Clips run in 4 worker processes. A clip that raises an error is recorded and the run goes on. A worker killed by the system breaks the pool: the clips it was running are re-run one at a time to find the one that caused it, which is recorded as failed, and every other clip continues. A worker that hangs is stopped after `clip_timeout_in_seconds` (3600) without any clip finishing.

The side-by-side images `pose<FFFF>.jpg` are kept in a sample of clip folders for optional spot checks; nothing waits for a person.

## Reusing a command-line extraction

Use `scripts/extract_poses.py revalidate` to re-check an earlier extraction against the current gates.
It checks that the earlier run used compatible Holistic and hand-recovery settings before reusing its poses.

## Layout of the repository

| Path | Job |
| --- | --- |
| `src/raabta_pose_extraction/clip_discovery.py` | find videos or frame folders, read signer and sentence numbers |
| `src/raabta_pose_extraction/frame_sources.py` | frames in order, frame rate and size |
| `src/raabta_pose_extraction/mediapipe_models.py` | Holistic rows and Hands candidates |
| `src/raabta_pose_extraction/missing_hand_recovery.py` | calibrated hand recovery (same code as RaabtaAI) |
| `src/raabta_pose_extraction/quality_validation.py` | clip quality, signing span, outliers, retry rule, reference comparison, gates |
| `src/raabta_pose_extraction/earlier_output_revalidation.py` | re-checks an earlier output against the current gates, without extracting again |
| `src/raabta_pose_extraction/overlay_rendering.py` | side-by-side review images |
| `src/raabta_pose_extraction/extraction_pipeline.py` | the whole run for a set of signers |
| `src/raabta_pose_extraction/kaggle_chain.py` | Kaggle: one signer at a time, publishing, next version |
| `scripts/extract_poses.py` | `discover` and `extract` commands |
| `notebooks/pose_extraction/` | dataset-specific extraction and combined publishing |

Tests: `python -m pytest -q -p no:cacheprovider`. The test photo `tests/data/person_upper_body.png` is scikit-image's public-domain astronaut image.
| 0 | `pose_extraction.ipynb` (existing, unchanged) | frame/video datasets |
| 1 | `pose_extraction/validate_pose_extraction.ipynb` — previous vs improved, PSL / ArabSign / Isharah + combined | pose datasets (CPU) |
| 2 | `validation_before_mvs/validate_isharah_before_mvs.ipynb` — pose integrity audit, annotation validation, manifest, sentence bank, frozen split, feature cache | poses + verified annotations |
| 3 | `validation_before_mvs/validate_training_pipeline_on_isharah.ipynb` — unit tests, synthetic smoke test, real-data preflight | step 2 output, GPU |
| 4 | `training/train_psl_baseline.ipynb` — Experiment 1 (MVS-1_PSL_SCRATCH) | step 2 output, GPU |
| 5 | `training/train_isharah_pretraining.ipynb` then `training/finetune_psl_transfer.ipynb` — Experiment 2 (and 3) | Isharah annotations |
| 6 | `evaluation/evaluate_mvs.ipynb` — test evaluation (once) and experiment comparison | checkpoints |
| 7 | `inference/inference_demo.ipynb` — one clip → Urdu (pose file, or video through the existing extraction CLI) | checkpoint |

Notebooks are generated by `scripts/build_notebooks.py` (edit the builder, not the .ipynb) and clone the repository at
a pinned commit with the `github_token1` secret (or use an attached copy of the repository).

## Using the trained hand-shape model

The trained model is a GitHub release asset: `RaabtaAI-PSL-handshape-model.zip` (release `model-handshape-v1`).
How to load it and call it from a backend: [docs/INFERENCE_GUIDE.md](docs/INFERENCE_GUIDE.md).
Training logs and results of the hand-shape model: [results/handshape_v1/README.md](results/handshape_v1/README.md).

## Commands (all support `--help`)

```bash
# extraction (unchanged; Python 3.12 MediaPipe venv)
python scripts/extract_poses.py discover --dataset-name psl --input-folder PSL_VIDEOS
python scripts/extract_poses.py extract  --dataset-name psl --input-folder PSL_VIDEOS --clips-per-signer 10 --output-root OUT   # pilot
python scripts/extract_poses.py extract  --dataset-name psl --input-folder PSL_VIDEOS --output-root OUT                         # full
python scripts/extract_poses.py extract  --dataset-name isharah --input-folder .../signer00-isharah1000 --output-root OUT
# extraction validation (previous vs improved)
python scripts/compare_pose_extractions.py --specification configs/pose_validation.yaml
python scripts/evaluate_hand_recovery.py template --pose-root POSES --output review.csv
python scripts/evaluate_hand_recovery.py score --review review_filled.csv
# dataset preparation
python scripts/validate_annotations.py --dataset-name psl --annotations psl_sentences.csv --write-sentence-bank bank.jsonl
python scripts/build_dataset_manifest.py --dataset-name psl --pose-root POSES --extraction-label improved --annotations psl_sentences.csv --output psl.jsonl
python scripts/create_dataset_splits.py --manifest psl.jsonl --dataset-name psl --protocol signer_independent --output psl_split.json
python scripts/prepare_mvs_features.py --config configs/mvs_training.yaml --override data.manifest_path=psl.jsonl --override data.split_manifest_path=psl_split.json
# preflight, training, transfer, evaluation, inference
python scripts/preflight_training.py --config configs/mvs_training.yaml --override data.manifest_path=psl.jsonl --override data.split_manifest_path=psl_split.json
python scripts/train_mvs.py --config configs/mvs_training.yaml --override data.manifest_path=psl.jsonl --override data.split_manifest_path=psl_split.json --override data.sentence_bank_path=bank.jsonl
python scripts/train_mvs.py --config configs/mvs_isharah_pretraining.yaml --override data.manifest_path=isharah.jsonl --override data.split_manifest_path=isharah_split.json
python scripts/train_mvs.py --config configs/mvs_psl_transfer.yaml --override transfer.source_checkpoint_path=ISHARAH/checkpoints/best.pt --override data.manifest_path=psl.jsonl --override data.split_manifest_path=psl_split.json
python scripts/train_mvs.py --config configs/mvs_isharah_intermediate.yaml --override transfer.source_checkpoint_path=MVS1/checkpoints/best.pt --override data.manifest_path=isharah.jsonl --override data.split_manifest_path=isharah_split.json
python scripts/train_mvs.py --config configs/mvs_training.yaml --resume-checkpoint MVS1/checkpoints/last.pt --override data.manifest_path=psl.jsonl --override data.split_manifest_path=psl_split.json
python scripts/evaluate_mvs.py --checkpoint MVS1/checkpoints/best.pt --manifest psl.jsonl --split-manifest psl_split.json --partition test --output-folder MVS1/evaluation --rejection-calibration-file MVS1/evaluation/validation/rejection_calibration.json
python scripts/run_inference.py --pose-file CLIP/01_05.npy --checkpoint MVS1/checkpoints/best.pt --output-json result.json
python scripts/run_inference.py --video sign.mp4 --checkpoint MVS1/checkpoints/best.pt --pose-python /tmp/pose_env/bin/python --hand-recovery-calibration-file hand_recovery_calibration.json
# model package (hand-off): build, run one clip, serve over HTTP (docs/INFERENCE_GUIDE.md)
python scripts/build_model_package.py --checkpoint MVS1/checkpoints/best.pt --rejection-calibration-file rule.json --model-version v1 --output-folder PACKAGE --zip PACKAGE.zip
python scripts/run_inference.py --pose-file CLIP/01_05.npy --model-package PACKAGE.zip
python scripts/serve_api.py --model-package PACKAGE.zip --port 8000
# synthetic end-to-end smoke test (implementation check only)
python scripts/run_smoke_test.py
```

## Tests

`python -m pytest -q -p no:cacheprovider` — 49 extraction tests (MediaPipe ones skip without it) and the downstream
tests in `tests/mvs/` (torch tests skip without PyTorch). Synthetic data in tests is labelled SYNTHETIC.

## Key facts

- Raw row (unchanged): body 33×(x, y, z, visibility) | left hand 21×3 | right hand 21×3 | face 468×3 = 1,662 float32 values.
- Default features: MVS-Core = 89 provisional joints × XY + 89 joint masks + 4 part masks = **271**; MVS-Enhanced = **664**.
- Default model ≈ **1.58 M** trainable parameters (+ 257 × vocabulary classes); see [docs/training_and_transfer.md](docs/training_and_transfer.md).
- Limitations: [docs/limitations.md](docs/limitations.md).
