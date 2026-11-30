# Experiments and Kaggle runs

## Verification branch synthetic CPU runs

- Windows, Python 3.14.6 and Torch 2.14.1+cpu. Both linear and provisional graph runs used
  `scripts/run_smoke_test.py --spatial-encoder <encoder> --epochs 2 --no-pose-visuals`. Both
  completed CPU preflight, one epoch plus resume to epoch two, validation rejection calibration,
  held-out synthetic scoring, pose-to-Urdu inference, and 24 paired pose comparisons.
  Pose figures were exercised separately in the pose validation tests.
- At default widths with 271 input columns, the linear model has 1,583,872 trainable parameters
  before the CTC classifier and the graph model has 1,566,594. The head adds 257 parameters
  per output class, including blank at index 0. These are code-level counts. The synthetic runs
  use narrower temporal layers and provide no evidence of real signing accuracy or GPU latency.

Record every Kaggle run here: date, who, notebook + version, repository commit (full SHA), configuration file and
overrides, input datasets (and versions), outputs (dataset/notebook-output name), and results COPIED from the
generated metrics files. Do not enter numbers that were not produced by a run.

## Planned experiments

| ID | What | Config | Depends on |
| --- | --- | --- | --- |
| VAL-EXTRACT | previous vs improved extraction, PSL / ArabSign / Isharah + combined | `notebooks/pose_extraction/validate_pose_extraction.ipynb` | extracted datasets |
| PREFLIGHT | training preflight on real data | `notebooks/validation_before_mvs/validate_training_pipeline_on_isharah.ipynb` | manifest, split, annotations |
| MVS-1_PSL_SCRATCH | PSL-only baseline, MVS-Core | `configs/mvs_training.yaml` | PREFLIGHT |
| ISHARAH_PRETRAIN | Isharah supervised CTC pretraining | `configs/mvs_isharah_pretraining.yaml` | Isharah annotations |
| MVS-2_ISHARAH_TO_PSL | encoder transfer + PSL fine-tune | `configs/mvs_psl_transfer.yaml` | ISHARAH_PRETRAIN |
| MVS-3_PSL_ISHARAH_PSL | PSL → Isharah intermediate → PSL (optional) | `configs/mvs_isharah_intermediate.yaml` then `mvs_psl_transfer.yaml` | MVS-1 |
| Ablations R1–R8, Tier-A-only | `data.feature_schema=...`, `data.allowed_training_quality_tiers=[A]` | `configs/mvs_training.yaml` + overrides | MVS-1 |

## Runs

### Local verification (not Kaggle, not real data)

| Date | Run | Result |
| --- | --- | --- |
| 2026-11-29 | baseline extraction tests at faacf89 (Windows, Python 3.12 venv, real MediaPipe 0.10.21, CPU) | 41 passed |
| 2026-11-29 | full suite on mvs-baseline working tree (uncommitted) | 95 passed (41 original + 54 new) |
| 2026-11-29 | `run_smoke_test.py --epochs 30`, SYNTHETIC data, CPU, reduced model (113,929 params) | pipeline completed; numbers verify code only, not PSL recognition |
| 2026-11-29 | all 8 generated notebooks executed headlessly on SYNTHETIC data (attached-repository mode) | all completed |
| 2026-11-29 | full suite after merging `main` (extraction `ad5771e`) into mvs-baseline, same environment | 103 passed |

(Kaggle runs: none recorded yet.)
