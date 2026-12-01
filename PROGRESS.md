# Progress

## Verification against handoff commit `1275cf43932279f4a91e2e71788da88d900b379f`

| Area | Priority and evidence | Remaining work |
| --- | --- | --- |
| Extraction and comparison | P0, frozen paths inspected against `faacf89`. The paired runner records inventory, shared sampling, regressions and a review gate. | Obtain executed Isharah notebook, code/config, pinned old/candidate outputs and logs. Run full CPU review with paired visuals. The current reader has no timestamp source and discloses its frame-index fallback. |
| Dataset and annotations | P0, manifest, split and annotation entry points inspected and exercised with synthetic inputs. | Obtain verified PSL glosses and Urdu bank, Isharah label mapping and ArabSign metadata. Verify pinned manifests, source duplicates and calibration provenance. |
| Graph and training | P0, optional graph implemented on the provisional 89-joint map. Synthetic CPU graph preflight exercised finite CTC gradients and checkpoint reload. | Confirm original model specification and joint order. Run GPU AMP preflight, real train-only overfit, uninterrupted-versus-resumed parity and the intended Kaggle runs. |
| Transfer, evaluation and demo | P1, existing checkpoint transfer, rejection calibration and raw-video entry points inspected. | Exercise compatible Isharah transfer and held-out evaluation on approved datasets. Verify real video and Gradio with approved examples. |
| Reproducibility | P1, GitHub baseline branch located. | Verify Kaggle secret clone, lock dependencies and pin executable SHA and versioned attachments for each run. |

The original Claude prompts and approved graph hyperparameters were unavailable in the handover and repository.

Updated 2026-11-29. Branch `mvs-baseline` (from `faacf89`), committed and pushed to `origin/mvs-baseline`
(first commit `e2ac54b15ba2ba5ba0084b8f08f158279eb3daf7`). Not merged into `main`. The notebooks clone the tip of
`mvs-baseline` unless `REPOSITORY_COMMIT` is set in the notebook copy, and record the SHA they used.

## Done (verified locally: Windows, Python 3.12 venv, CPU, torch 2.15 CPU, mediapipe 0.10.21)

- Repository audit, baseline tests at faacf89: **41 passed** (docs/implementation_plan.md).
- Extraction package: the `ad5771e` version from `main` (PR #2), merged in unchanged; never modified by the MVS work.
  The drafted improvements in `proposals/` targeted `faacf89` and no longer apply.
- `raabta_mvs` downstream package: pose reading (current clip folders + earlier flat .npy), inferred masks, extraction
  validation (per clip / signer / dataset / combined, paired, visuals), manifests, annotation validation, vocabulary,
  splits (signer-independent, 4-fold, unseen-sentence) with leakage checks, normalisation, resampling, features
  (271 / 664 / R1–R8), standardisation, augmentation, cache, collation, modular RaabtaMVS model, training loop,
  checkpoints and exact resume, encoder transfer and phases, greedy/beam decoding, CTC sentence matching, rejection and
  calibration, metrics, evaluation, inference (pose file; video through the unchanged extraction CLI), optional TTS,
  training preflight.
- 14 CLI scripts (all `--help` checked), 4 training configs + validation spec, templates.
- 8 generated notebooks incl. `pose_extraction/validate_pose_extraction.ipynb` and `validation_before_mvs/validate_training_pipeline_on_isharah.ipynb`; every one was
  executed end to end headlessly on synthetic data (repository "attached" mode; clone mode not exercised locally).
- Tests after merging `main`: **103 passed** (49 extraction tests from `main` + 54 MVS tests, including one that reads
  REAL output of the extraction).
- Synthetic smoke test passes end to end (train → resume → validation calibration → test → inference → comparison).
- Documentation: README, docs/*, the five tracking files.

## Pending (team)

1. On Kaggle: add the `github_token1` secret; for an exact rerun set `REPOSITORY_COMMIT` to the SHA a previous run
   printed (recorded in EXPERIMENTS.md).
2. Run `pose_extraction/validate_pose_extraction.ipynb` on previous vs improved PSL / ArabSign / Isharah (by Tuesday evening).
3. Provide verified PSL annotations (sentence-level + any clip overrides) and the Urdu sentence bank; describe the
   Isharah annotation format (template in `templates/`).
4. `validation_before_mvs/validate_isharah_before_mvs.ipynb` → `validation_before_mvs/validate_training_pipeline_on_isharah.ipynb` on GPU → `training/train_psl_baseline.ipynb` (Tuesday night).
5. Review the extraction results, then decide on `proposals/` (and the hand-recovery manual review sheet).

## Blocked / not verified

- No real-data training, evaluation, latency or recovery measurement has been run (no annotations or GPU here).
- Kaggle-only behaviour not verified: GitHub clone via `GIT_ASKPASS` with the secret, Kaggle mount paths, GPU AMP paths
  (FP16 scaler / BF16) — only the CPU FP32 path ran locally.
- `requirements-extraction.lock.txt` not generated (TLS interception on the development machine); command in
  docs/kaggle_workflow.md.
- Extraction-side requirements of the brief (Part A) suspended by the freeze; E1–E5 extraction experiments on hold.
- Gradio demo written but not launched (gradio not installed locally).
