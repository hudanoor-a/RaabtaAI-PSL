# Evaluation protocol

- **Signer-independent**: train / validation / test signers are disjoint (7/2/3 of 12, adapted to the real count). For
  final reporting: 4-fold grouped cross-validation (each signer tested once), mean ± SD over folds and signer-level
  bootstrap intervals. Same split file for every PSL comparison.
- **No leakage**: normalisation statistics and vocabulary from training clips; rejection thresholds, early stopping and
  hyperparameters from validation; the test partition is evaluated once, with frozen settings. Hand-recovery thresholds:
  the frozen extraction calibrates per signer in the run (its original behaviour) — for held-out signers this is
  test-time adaptation; record it with results until the extraction proposals are reviewed.
- **Full inventory**: every intended clip counts; extraction failures, unreadable files and length-policy rejections are
  failed inputs (empty hypothesis, no sentence).

## Metrics

| Kind | Metrics |
| --- | --- |
| recognition | corpus WER = (S + D + I) / reference glosses (summed edits, not averaged, may exceed 1), S/D/I counts, exact gloss-sequence accuracy, per-signer and per-sentence WER, OOV rate, in-vocabulary-subset WER, greedy vs beam |
| sentence (closed set) | end-to-end accuracy (over all intended inputs), accuracy among accepted, rejection rate, coverage, top-3, macro / weighted F1, per-sentence precision/recall, confusion matrix (with a "rejected" column) |
| Urdu text | exact match, chrF, BLEU (NFC + whitespace tokens), ROUGE-L — retrieval outputs, not evidence of generative translation |
| robustness | by signer, tier, face coverage, face_covered metadata, left/right/slot coverage bins, recovered fraction, duration, extraction pass, FPS known (association, not causation) |
| computation | parameters, raw pose storage, model / matching / pose-to-result latency (warm-up excluded, GPU synchronised); MediaPipe time is separate (extraction reports) |

## Rejection

Hard rules: quality tier C, unreliable normalisation, no feasible candidate, indistinguishable sentences (identical gloss
sequences). Thresholds (minimum per-frame CTC log-likelihood, minimum top-two margin) are calibrated on validation by
maximising the balanced accuracy of "accept iff correct" (`--calibrate-rejection`). Without unknown-input validation
clips the report states that open-set rejection is NOT validated. Scores are not calibrated probabilities.

## Quality tiers (provisional heuristics)

A: pose ≥ 0.95, body outliers ≤ 0.01, any hand ≥ 0.80, hand slots ≥ 0.50. B: pose ≥ 0.70, outliers ≤ 0.10, any hand ≥ 0.30.
Else C. Coverage over all frames. Not validated PSL thresholds; one-handed signs reach slot coverage 0.5.
