# Hand-shape model (a2): training logs and results

This folder keeps the results of the full comparison between the old model (a0) and the new hand-shape model (a2). All numbers come from real runs on 16 and 17 December 2026.

- The trained model itself is not here. It is in the GitHub release `model-handshape-v1` as `RaabtaAI-PSL-handshape-model.zip`.
- How to use the model in an app: `docs/INFERENCE_GUIDE.md`.
- The full story in easy words, with all links: [docs/FINAL_REPORT.md](../../docs/FINAL_REPORT.md).
- Train one group again on Colab: [notebooks/colab/train_one_fold_colab.ipynb](../../notebooks/colab/train_one_fold_colab.ipynb).

## The main result

Word error rate (WER): out of 100 signed words, how many the model gets wrong. Lower is better. Each signer is scored only by the fold where that signer was held out (never seen in training).

| Signer | Role | a0 old model | a2 seed 1 | a2 seed 2 |
| --- | --- | --- | --- | --- |
| 1 | validation | 30.95 | 4.67 | 3.44 |
| 2 | validation | 8.18 | 0.99 | 1.68 |
| 3 | validation | 3.56 | 0.59 | 0.49 |
| 4 | test | 10.38 | 2.90 | 3.37 |
| 5 | test | 5.94 | 0.45 | 0.82 |
| 6 | validation | 5.55 | 0.93 | 0.75 |
| 7 | test | 24.48 | 2.10 | 2.32 |
| 8 | validation | 15.55 | 0.90 | 0.48 |
| 9 | test | 17.16 | 1.17 | 0.57 |
| 10 | validation | 23.81 | 10.48 | 11.36 |
| 11 | test | 15.61 | 6.31 | 4.80 |
| 12 | test | 3.39 | 1.05 | 2.92 |
| **Mean of 12 signers** | | **13.71** | **2.71** | **2.75** |

- The only change between a0 and a2 is the input: a2 also gets the hand shape (finger points measured from the wrist and scaled to the hand's size, plus finger angles). That is 391 numbers per frame instead of 271.
- Every signer got better. Leak checks found no leak (`reports/audit-full-handshape-astra.md`).
- The model handed to the team is fold 1, seed 1 (validation WER 0.94%, test WER 1.29%).

## The three folds

| Fold | Training signers | Validation signers | Test signers |
| --- | --- | --- | --- |
| 0 | 2, 3, 4, 5, 7, 8, 10, 11 | 1, 6 | 9, 12 |
| 1 | 1, 3, 4, 6, 9, 10, 11, 12 | 2, 8 | 5, 7 |
| 2 | 1, 2, 5, 6, 7, 8, 9, 12 | 3, 10 | 4, 11 |

## What each file is

Top of this folder:

| File | What it is |
| --- | --- |
| `REPORT_DATA.md` | Every number of the project in one place, in plain words. Section 12 is the main result. |
| `RaabtaAI-PSL-Results.pdf` | The same report as a 13-page PDF. |
| `reports/audit-full-handshape-astra.md` | The leak checks of the result. Verdict: no leak found. |
| `reports/review-final-run-fable.md` | An independent review of the final runs. |
| `reports/stable-reject.md` | How the new "no match" rule was chosen and what it does. |
| `reports/robustness-opus.md` | Stress test: camera shifts, tilt, fewer frames, shaky points, mirror image. |
| `reports/test-time-adaptation-opus.md` | A separate test of adapting the model to a new signer's own clips. Not used in the hand-off model. |
| `stable_no_match_rule/` | The "no match" rule file for each seed and fold, and its result table (`report_table.md`). |
| `model_package/` | Record of the hand-off zip: its `model_package.json` (with file checksums) and `README.md`, the facts behind it (`description.json`), and the check that the zip works on its own (`check_zip.py` and its two reports: 13 of 13 real clips gave the saved answers; speed with 2 threads and 1 thread). |

`runs/` has one folder per seed and fold. Seed 1 has both a0 and a2. Seed 2 has a2 only.

```
runs/seed1/fold0/a0/   runs/seed1/fold0/a2/
runs/seed1/fold1/a0/   runs/seed1/fold1/a2/
runs/seed1/fold2/a0/   runs/seed1/fold2/a2/
runs/seed2/fold0/a2/   runs/seed2/fold1/a2/   runs/seed2/fold2/a2/
```

Inside each run folder:

| File | What it is |
| --- | --- |
| `summary.json` | The short result of the run: best round, validation and test WER, WER per signer, time taken. |
| `resolved_config.yaml` | Every training setting the run used. |
| `dataset_summary.json` | Which signers and how many clips went into training and validation. |
| `run_metadata.json` | Code version and machine details. |
| `logs/training_history.csv` | One row per round: losses, validation WER, WER per validation signer, learning rate, time. |
| `logs/*.log` | The printed output of the run. |
| `plots/*.png` | Pictures of loss, WER, sentence accuracy and learning rate over the rounds. |
| `evaluation/fold_summary.json` and `.csv` | Validation and test WER of the best round, per signer. |
| `evaluation/validation/metrics.json` | Full scores on the validation signers. |
| `evaluation/test/metrics.json` | Full scores on the test signers (scored once, at the end). |
| `evaluation/*/per_signer_metrics.csv` | WER for each signer. |
| `evaluation/*/per_sentence_metrics.csv` | WER for each of the 65 sentences. |
| `evaluation/*/confusion_matrix.csv` | Which sentence was shown for which true sentence. |
| `evaluation/*/robustness.csv` | WER split by clip length, hand coverage and input quality. |
| `evaluation/validation/rejection_calibration.json` | The old "no match" rule picked by the run (replaced by `stable_no_match_rule/`). |
| `evaluation/validation/bank_matcher_tuning.json` | Settings of the hand-shape matcher (it stays off with the new model). |
| `evaluation/**/plots/*.png` | WER per signer and per input quality. |

Fold folders (`runs/seedN/foldK/`) also hold `session_summary.json` (both arms of that fold side by side) and `logs/` with the full Kaggle or Colab log.

## What is not here, and why

- Checkpoints (`best.pt`): too big for git. The hand-off model is in the release. The others are in the Kaggle outputs.
- Per-clip predictions (`predictions.jsonl`, about 2.5 MB each) and the split files: too big, and they can be rebuilt from the model and the split code.
- Copies of settings that are inside each checkpoint (normalisation statistics, vocabulary, sentence bank, feature list).

## Where the runs came from

- Code commit 4d1fddd for every run. Folds 0 and 1 ran on Kaggle (2 x T4). Fold 2 ran on Colab (T4). Seed 2 repeats all a2 runs with a new random start.
- Seed 1: Kaggle notebooks `raabta-v3-handshape-fold-0` and `-fold-1`, and the Colab outputs (private Kaggle datasets) `raabta-v3-handshape-a0-fold-2-colab` and `raabta-v3-handshape-a2-fold-2-colab`.
- Seed 2: Kaggle notebooks `raabta-v3-handshape-seed2-fold-0` and `-fold-1`, and the Colab output `raabta-v3-handshape-seed2-a2-fold-2-colab`.
