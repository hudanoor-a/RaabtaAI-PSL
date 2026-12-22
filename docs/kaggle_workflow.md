# Kaggle workflow

## Default PSL recognizer

New PSL training uses CTR-GCN with spatio-temporal joint attention (`ctr_gcn_stja`).
Use `training/train_psl_default.ipynb` for new runs and `training/train_psl_from_scratch.ipynb`
to reproduce the plain CTR-GCN baseline. For baseline-only preflight, set
`EXTRA_OVERRIDES = ["model.spatial_encoder=ctr_gcn"]`.

The inference demo automatically uses the evaluated STJA epoch-69 checkpoint when
`CHECKPOINT_PATH` is empty. Attach the full saved STJA training output from the run through epoch
100 and a clip to recognize. This supplies `best.pt` and its matching validation
`rejection_calibration.json`. For a website backend, deploy those two artifacts together
and pass them explicitly to `run_inference`. Existing CTR-GCN checkpoints can still be passed explicitly.

### PSL inference handoff

1. Use epoch 69's STJA `best.pt` and the `rejection_calibration.json` saved by the same training run.
   Record the evaluated checkpoint identity and the Git revision that the application will deploy.
   Keep the artifacts server-side. The checkpoint carries the verified sentence bank.
2. Install PyTorch and the dependencies in `requirements-training.txt` for the model, and install
   `requirements.txt` in a separate Python 3.12 environment for video pose extraction.
   Run this call from the backend with the server-side path of the uploaded complete clip:

   ```python
   result = run_inference(
       checkpoint=checkpoint_path,
       video=uploaded_clip_path,
       rejection_calibration_file=calibration_path,
       pose_python=pose_environment_python,
       video_as_flat_pose=True,
   )
   ```

   Return the result fields the frontend needs. Keep filesystem paths and internal diagnostics server-side.
   Show a processing state while the upload is being analyzed. Apply the application's upload limits and
   clean up uploaded videos and per-request extraction files after inference.
3. Show the right-to-left Urdu result for `accepted`. For `insufficient_margin`, offer **Try again**,
   **None of these**, and the ranked `possible_matches` entries, each with `sentence_id` and `urdu_text`.
   A click selects a **user-confirmed** sentence for display or speech. Keep the original model status in
   logs. Other rejections and failed inputs use the retry flow. An empty `possible_matches` list has no suggestions.
4. Rehearse with five known sentences signed by two people and a couple of out-of-bank clips. Record the
   expected ID, expected rank, response status, rejection reason, selected ID and video-to-result latency.
   Count correct automatic acceptances, wrong automatic acceptances, rejections with the correct candidate
   in the top three, and other rejections. Check the signing hand during one-handed signs and both hands
   during two-handed signs in the overlay. Preserve the validation thresholds during rehearsal. If you later
   tune them on fresh videos, reserve separate clips to measure whether wrong acceptances increase.

Both PSL graph encoders use `data.feature_schema=mvs_core`.
The Isharah pretraining configuration selects CTR-GCN and CUDA.
Use a separate output folder and a unique run ID for each model. Transfer inherits the encoder
architecture from the source checkpoint. The handover's 89-joint ordering remains provisional.

## Existing poses to Task 8

### Isharah training first

Attach the same private combined Isharah **previous poses** used for preflight (the data-prep notebook records version
`2.0.2`, pose root `/kaggle/input/datasets/hudanahmad/isharah/isharah`). Also attach the same version of
`hudanahmad/isharah-validation-output` with `isharah_previous.jsonl` and `isharah_signer_independent.json`.
The prepared manifest already contains the verified glosses. Leave `SENTENCE_BANK_PATH = None`. PSL, ArabSign and the
preflight report files are unnecessary as training inputs.

After merging the changes into `main`, import the merged `train_isharah_pretraining.ipynb` into Kaggle and select a
Tesla T4. The notebook defaults to the GitHub `main` branch. Set `REPOSITORY_COMMIT` to the full SHA on `main` to
pin that revision for this run and any resumed sessions. Enable Internet and the `github_token1` secret for the
GitHub checkout. The notebook defaults target the preflight
manifest and split (fold 0). Adjust their paths to the actual Kaggle mount if necessary, and use
`POSE_PATH_REMAPPING = {old_prefix: new_prefix}` if the pose mount moved. Keep the verified batch size 16, `mvs_core`
and `SMOKE_TEST = False`. Choose **Save Version → Save & Run All**.

Expect 8,805 training clips, 975 validation clips, 271 input features and 681 classes including CTC blank. The preflight
estimated 92 minutes per epoch and roughly 92 hours for the 60-epoch cap. Use the observed epoch duration in
`logs/training_history.csv` to estimate subsequent sessions. After `stopped_for_session_deadline`, attach the saved
output alongside the two data inputs and set `RESUME_CHECKPOINT_PATH` to the mounted
`ISHARAH_PRETRAINING/checkpoints/last.pt`. Keep the same settings and use Save & Run All again. The notebook carries
forward the checkpoint directory and logs. Use `best.pt` for downstream evaluation or transfer.

### Data preparation and PSL qualification

Import `notebooks/validation_before_mvs/prepare_psl_training_data.ipynb` into a private Kaggle notebook with accelerator **None**. For a GitHub checkout, turn Internet on and enable `github_token1`. Each dedicated PSL notebook checks out the latest `main` and records the SHA.

For the PSL scratch comparison, attach the preserved raw PSL pose package and one reviewed baseline manifest. The prep notebook discovers both, checks the clip inventory, and reuses the baseline signer assignments. It discovers `pose_sources.csv` alongside the pose package when present. The saved inputs for the next stage are the prepared manifest, frozen split and Urdu sentence bank under `raabta_mvs_data/psl/`. Attach the prior prep output to discover and reuse its frozen split.

For notebook-output attachments, use the saved **MSKA `mska-psl-dataset-restructuring`** version that contains
`psl_pose_release/psl/` and `psl_pose_release/pose_sources.csv`. Use the saved **CoSign
`cosign_psl_01_input_audit`** version that contains `cosign_psl_inputs/psl_manifest.csv` for the manifest.
CoSign copies an upstream manifest into that output and records its source path as `manifest_at_audit`
in `input_audit.json`. The original producing notebook is unidentified in the local files. The saved
Conformer/MSLR output's `psl_manifest_with_poses.txt` is CSV-format and can also be attached.
The prep audit records the detected pose input path. Select the version in Kaggle's attachment picker.
If the pose attachment supplies `psl.zip`, the PSL notebooks unpack it into session-local storage.

Keep any baseline-specific landmark tensors, token IDs, standardization and temporal crops in those baseline runs. RaabtaAI derives its features, masks, vocabulary and training-only standardization from the raw poses and gloss strings. Use the packaged source index to trace take identities across models.

| Run | Attach | Settings |
| --- | --- | --- |
| Data prep now | Combined Isharah pose dataset. For supervised prep, also attach verified gloss annotations and their YAML mapping, or canonical annotations. | Set `DATASETS["isharah"]["pose_roots"]` to the mounted pose directory and `input_version` to the Kaggle version. Set `annotation_mapping` to the YAML path or `annotations` to a list of canonical files. Leave PSL and `arsl` roots empty. |
| PSL data prep | Previous PSL raw poses and the reviewed baseline CSV. | Use `prepare_psl_training_data.ipynb`. It discovers the attached files. |
| GPU verification | Saved data prep output and the **same version** of the corresponding combined pose dataset. | Open `validation_before_mvs/validate_training_pipeline_on_isharah.ipynb`, select GPU, and set `DATASET = "isharah"` for the first pass. Set `MANIFEST_PATH` to `…/raabta_mvs_data/isharah/isharah_previous.jsonl` and `SPLIT_MANIFEST_PATH` to `…/raabta_mvs_data/isharah/isharah_signer_independent.json`. Leave `SENTENCE_BANK_PATH = None`. |
| PSL GPU verification | Saved PSL prep output and the same PSL poses. | `preflight_psl_training.ipynb` discovers the three prep files together in the attached output. |
| Task 8 training | Same prepared PSL output and poses. | `training/train_psl_from_scratch.ipynb` discovers the same files. Keep the preflight settings, `model.spatial_encoder=ctr_gcn` and `SMOKE_TEST = False`. Leave both checkpoint inputs empty for scratch training. |

Use the actual paths shown in Kaggle's Input pane. The `raabta_mvs_data` directory may be at the mount root or below it depending on how you attached the output. If the pose mount differs between notebooks, use `POSE_PATH_REMAPPING` in verification and training. Both notebooks build their own writable caches from the attached poses.

Use **Save Version → Save & Run All** for each run. Data prep writes `preparation_report.json` plus each dataset's `integrity.json`. Set `pose_source_index` to the packaging run's `pose_sources.csv` to catch poses missing from the Kaggle upload. Add `expected_inventory` for a source clip count and missing-file check even if the extraction left no record. For a pose-only Isharah pass, expect `awaiting_annotations`. Once prep reports `prepared`, save the signer-independent split and attach that exact file as `frozen_split` on later preparations, including re-extracted poses. Keep the old pose version attached for Task 8.

Isharah exercises the real GPU pipeline while PSL is being prepared. Task 8 requires the **PSL** GPU run with `verification.json` showing `task_8_ready: true`. Review warnings and the mini-overfit loss and decoded glosses in `real_data/preflight_report.json`. If a check fails, send Codex the failing cell log and the report if it was produced. After the fixes are reviewed and merged, rerun at the exact resulting `main` SHA before pinning it in training. ArabSign is independent of this launch.

## Additional experiment notebooks

## One-time setup

1. Legacy MVS notebooks pin commit `8d5b0e3f4f9f34305b8fad0b011872436e341187` from GitHub `main`. Use `codex/psl-ctr-gcn-stja-baseline` for the preserved PSL STJA runs.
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
