# Kaggle workflow

For the provisional graph run, use `data.feature_schema=mvs_core` and set
`EXTRA_OVERRIDES = ["model.spatial_encoder=ctr_gcn"]` in the PSL training and preflight notebooks.
For Isharah, set `model.spatial_encoder: ctr_gcn` in the training configuration used for that run.
Use a separate output folder and a unique run ID for each model. Transfer inherits the encoder
architecture from the source checkpoint. The handover's 89-joint ordering remains provisional.

## Existing poses to Task 8

Import `notebooks/validation_before_mvs/validate_isharah_before_mvs.ipynb` into a private Kaggle notebook with accelerator **None**. For a GitHub checkout, turn Internet on, enable `github_token1`, and set `REPOSITORY_COMMIT` to the full SHA of the verification branch. Enable the secret in each notebook that uses GitHub. The attached-code option uses a private Kaggle dataset containing the repository tree and `REPOSITORY_SOURCE = "attached"`.

| Run | Attach | Settings |
| --- | --- | --- |
| Data prep now | Combined Isharah pose dataset. For supervised prep, also attach verified gloss annotations and their YAML mapping, or canonical annotations. | Set `DATASETS["isharah"]["pose_roots"]` to the mounted pose directory and `input_version` to the Kaggle version. Set `annotation_mapping` to the YAML path or `annotations` to a list of canonical files. Leave PSL and `arsl` roots empty. |
| Data prep when PSL arrives | Combined PSL pose dataset and verified PSL sentence annotations with gloss sequences and Urdu. Add a verified clip override file if needed. | Set the PSL pose root, input version and `annotations`. ArabSign can run whenever its combined poses and annotations are available. Use `arsl` as its key and canonical annotation dataset name. |
| GPU verification | Saved data prep output and the **same version** of the corresponding combined pose dataset. | Open `validation_before_mvs/validate_training_pipeline_on_isharah.ipynb`, select GPU, and set `DATASET = "isharah"` for the first pass. Set `MANIFEST_PATH` to `…/raabta_mvs_data/isharah/isharah_previous.jsonl` and `SPLIT_MANIFEST_PATH` to `…/raabta_mvs_data/isharah/isharah_signer_independent.json`. Leave `SENTENCE_BANK_PATH = None`. |
| PSL GPU verification | Saved PSL prep output and the same PSL poses. | Set `DATASET = "psl"`. Use `…/raabta_mvs_data/psl/psl_previous.jsonl`, `…/raabta_mvs_data/psl/psl_signer_independent.json`, and `…/raabta_mvs_data/psl/psl_sentence_bank.jsonl`. |
| Task 8 training | Same prepared PSL output and poses. | In `training/train_psl_baseline.ipynb`, use the verified full `main` SHA, PSL paths, GPU, and the verified feature schema, batch size and overrides. Keep `model.spatial_encoder=ctr_gcn` in `EXTRA_OVERRIDES` and `SMOKE_TEST = False`. |

Use the actual paths shown in Kaggle's Input pane. The `raabta_mvs_data` directory may be at the mount root or below it depending on how you attached the output. If the pose mount differs between notebooks, use `POSE_PATH_REMAPPING` in verification and training. Both notebooks build their own writable caches from the attached poses.

Use **Save Version → Save & Run All** for each run. Data prep writes `preparation_report.json` plus each dataset's `integrity.json`. Set `pose_source_index` to the packaging run's `pose_sources.csv` to catch poses missing from the Kaggle upload. Add `expected_inventory` for a source clip count and missing-file check even if the extraction left no record. For a pose-only Isharah pass, expect `awaiting_annotations`. Once prep reports `prepared`, save the signer-independent split and attach that exact file as `frozen_split` on later preparations, including re-extracted poses. Keep the old pose version attached for Task 8.

Isharah exercises the real GPU pipeline while PSL is being prepared. Task 8 requires the **PSL** GPU run with `verification.json` showing `task_8_ready: true`. Review warnings and the mini-overfit loss and decoded glosses in `real_data/preflight_report.json`. If a check fails, send Codex the failing cell log and the report if it was produced. After the fixes are reviewed and merged, rerun at the exact resulting `main` SHA before pinning it in training. ArabSign is independent of this launch.

## Additional experiment notebooks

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
| 1 | `pose_extraction/validate_pose_extraction.ipynb` | CPU | previous + improved pose datasets | `DATASETS[...]["previous_roots" / "improved_roots"]`, `MAXIMUM_CLIPS_PER_SIGNER` (20 for a quick pass) |
| 2 | `validation_before_mvs/validate_isharah_before_mvs.ipynb` (Isharah, PSL and ArabSign in one run) | CPU | combined pose datasets, annotation files | `DATASETS` (pose roots, input version, annotations or annotation mapping per dataset) |
| 3 | `validation_before_mvs/validate_training_pipeline_on_isharah.ipynb` | GPU (T4/P100) | step 2 output + the same pose datasets | `MANIFEST_PATH`, `SPLIT_MANIFEST_PATH`, `SENTENCE_BANK_PATH` |
| 4 | `training/train_psl_baseline.ipynb` | GPU | step 2 output + pose datasets | the three paths; `BATCH_SIZE` |
| 5a | `training/train_isharah_pretraining.ipynb` | GPU | Isharah step 2 output + Isharah poses | paths |
| 5b | `training/finetune_psl_transfer.ipynb` | GPU | PSL step 2 output, PSL poses, step 5a output | `SOURCE_CHECKPOINT_PATH` = `.../ISHARAH_PRETRAINING/checkpoints/best.pt` |
| 6 | `evaluation/evaluate_mvs.ipynb` | GPU or CPU | experiment outputs | `CHECKPOINT_PATH`, `PARTITION = "test"`, `REJECTION_CALIBRATION_FILE` |
| 7 | `inference/inference_demo.ipynb` | CPU | a checkpoint, a pose file or video | `CHECKPOINT_PATH`, `POSE_FILE` or `VIDEO_FILE` |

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
