# Experiment registry

The live record of runs and results is [EXPERIMENTS.md](../EXPERIMENTS.md). This page lists the reusable definitions.

| ID | Command (append the data overrides `data.manifest_path=… data.split_manifest_path=… data.sentence_bank_path=…`) |
| --- | --- |
| MVS-1_PSL_SCRATCH (R2 = MVS-Core) | `train_mvs.py --config configs/mvs_training.yaml` |
| R1 global XY only | `… --override experiment.name=R1 --override data.feature_schema=r1` |
| R3 + hand-local | `… --override experiment.name=R3 --override data.feature_schema=r3` |
| R4 = MVS-Enhanced | `… --override experiment.name=R4 --override data.feature_schema=mvs_enhanced` |
| R5 + bones | `… --override experiment.name=R5 --override data.feature_schema=r5` |
| R6 XYZ | `… --override experiment.name=R6 --override data.feature_schema=r6_xyz` |
| R7 no face | `… --override experiment.name=R7 --override data.feature_schema=r7_no_face` |
| R8 recovery off | `… --override experiment.name=R8 --override data.feature_schema=r8_no_recovery` (recovered hands masked out) |
| Tier-A only | `… --override experiment.name=TIER_A --override data.allowed_training_quality_tiers=[A]` |
| ISHARAH_PRETRAINING | `train_mvs.py --config configs/mvs_isharah_pretraining.yaml` |
| MVS-2_ISHARAH_TO_PSL | `train_mvs.py --config configs/mvs_psl_transfer.yaml --override transfer.source_checkpoint_path=…/ISHARAH_PRETRAINING/checkpoints/best.pt` |
| MVS-3 step 2 | `train_mvs.py --config configs/mvs_isharah_intermediate.yaml --override transfer.source_checkpoint_path=…/MVS-1_PSL_SCRATCH/checkpoints/best.pt` |
| MVS-3_PSL_ISHARAH_PSL | `train_mvs.py --config configs/mvs_psl_transfer.yaml --override experiment.name=MVS-3_PSL_ISHARAH_PSL --override transfer.source_checkpoint_path=…/MVS-3_ISHARAH_INTERMEDIATE/checkpoints/best.pt` |

Extraction comparisons E1–E5 (standard Holistic … improved recovery) need the frozen extraction to change and are on
hold; today's comparison is previous vs improved (`pose_extraction/validate_pose_extraction.ipynb`).
