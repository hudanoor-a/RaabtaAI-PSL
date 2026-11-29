# Kaggle workflow

For the provisional graph run, use `data.feature_schema=mvs_core` and set
`EXTRA_OVERRIDES = ["model.spatial_encoder=ctr_gcn"]` in the PSL training and preflight notebooks.
For Isharah, set `model.spatial_encoder: ctr_gcn` in the training configuration used for that run.
Use a separate output folder and a unique run ID for each model. Transfer inherits the encoder
architecture from the source checkpoint. The handover's 89-joint ordering remains provisional.

## One-time setup

1. **Push the branch** `mvs-baseline` to GitHub (the notebooks clone it); record the full commit SHA.
2. Secret `github_token1` (read access to `hudanoor-a/RaabtaAI-PSL`) under Add-ons → Secrets in every notebook that clones.
   Alternative: upload the repository as a private Kaggle dataset and set `REPOSITORY_SOURCE = "attached"`.
3. Keep signer data private: pose datasets, annotations and outputs are private Kaggle datasets. Never publish signer
   videos, face overlays or derived data publicly without explicit authorisation.

Each notebook has ONE settings cell; set `REPOSITORY_COMMIT` to the full SHA for reproducible runs. Outputs go to
`/kaggle/working` and survive only in a **saved version** (Save Version → Save & Run All). To chain notebooks, add the saved
version's output as an input of the next notebook (Add input → Notebook output, or New Dataset from the output).

## Order

| # | Notebook | Accelerator | Attach | Settings to change |
| --- | --- | --- | --- | --- |
| 0 | `pose_extraction.ipynb` (unchanged) | CPU, Internet on | frame/video datasets | see docs/extraction_reference.md |
| 1 | `validate_pose_extraction.ipynb` | CPU | previous + improved pose datasets | `DATASETS[...]["previous_roots" / "improved_roots"]`, `MAXIMUM_CLIPS_PER_SIGNER` (20 for a quick pass) |
| 2 | `prepare_mvs_dataset.ipynb` (PSL; again for Isharah) | CPU | pose datasets, annotation files | `DATASET_NAME`, `POSE_ROOTS`, `EXTRACTION_LABEL`, `ANNOTATION_FILES` / `ISHARAH_ANNOTATION_MAPPING` |
| 3 | `validate_training_pipeline.ipynb` | GPU (T4/P100) | step 2 output + the same pose datasets | `MANIFEST_PATH`, `SPLIT_MANIFEST_PATH`, `SENTENCE_BANK_PATH` |
| 4 | `train_psl_baseline.ipynb` | GPU | step 2 output + pose datasets | the three paths; `BATCH_SIZE` |
| 5a | `train_isharah_pretraining.ipynb` | GPU | Isharah step 2 output + Isharah poses | paths |
| 5b | `finetune_psl_transfer.ipynb` | GPU | PSL step 2 output, PSL poses, step 5a output | `SOURCE_CHECKPOINT_PATH` = `.../ISHARAH_PRETRAINING/checkpoints/best.pt` |
| 6 | `evaluate_mvs.ipynb` | GPU or CPU | experiment outputs | `CHECKPOINT_PATH`, `PARTITION = "test"`, `REJECTION_CALIBRATION_FILE` |
| 7 | `inference_demo.ipynb` | CPU | a checkpoint, a pose file or video | `CHECKPOINT_PATH`, `POSE_FILE` or `VIDEO_FILE` |

Pilot before full runs: in step 0 use `--clips-per-signer 10` (existing option); in steps 3–4 `SMOKE_TEST = True`
runs 2 epochs on ≤ 64 clips per partition.

## Using previously extracted poses now

The downstream pipeline reads earlier flat `.npy` extractions (T, 1662) as `EXTRACTION_LABEL = "previous"`. Build a
manifest per extraction version; one experiment never mixes versions unless `data.allow_mixed_extraction_versions: true`.
Earlier files have no frame size (geometry falls back to normalised units, flagged), no FPS (frame indices kept) and no
hand provenance (inferred). Re-run steps 2–4 on the improved extraction when it is ready; keep the same split seed.

## Sessions, resuming, failures

- Training stops before the session limit (`SESSION_LIMIT_HOURS − SHUTDOWN_RESERVE_MINUTES − elapsed`) after writing
  `last.pt`. Save the version, attach its output, set `RESUME_CHECKPOINT_PATH = .../checkpoints/last.pt`, Save & Run All.
- Out of GPU memory: the error message gives the exact resume settings (`BATCH_SIZE = 8`, `GRADIENT_ACCUMULATION_STEPS = 2`).
- Pose mounts moved (e.g. `/kaggle/input/<slug>` → `/kaggle/input/datasets/<owner>/<slug>`): `POSE_PATH_REMAPPING`.
- Not verified on Kaggle yet: that pushed notebook versions keep secrets and attached outputs (the extraction chain
  depends on this; the MVS notebooks do not push versions).

## Dependency lock for the extraction environment (run once, needs PyPI access)

`python -m uv pip compile requirements.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 -o requirements-extraction.lock.txt`
(could not be generated on the development machine; see PROGRESS.md).
