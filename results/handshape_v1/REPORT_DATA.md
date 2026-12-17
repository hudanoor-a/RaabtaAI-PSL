# RaabtaAI-PSL: all data for the report

Every number here was measured from real runs or real data, on 16 and 17 December 2026. Nothing is estimated unless it says "estimate". Sections 5 to 8 are earlier steps (v1 and v2). The newest results are in sections 9 to 16.

## Words used in this report
| Word | Meaning |
| --- | --- |
| WER (word error rate) | Out of 100 signed words, how many the model gets wrong. Lower is better. |
| Signer | One of the 12 people in the dataset. |
| Training / validation / test signers | Training signers teach the model. Validation signers are used to pick settings. Test signers are scored once at the end. The model never sees validation or test signers while learning. |
| Fold | One way of splitting the 12 signers into these three groups. We use 3 folds, so every signer is held out once. |
| Round | One pass over all training clips (also called an epoch). |
| Seed | The random start of a run. A second seed is a fresh repeat of the same run. |
| List sentence | The model's words are matched to the closest of the 65 known sentences, and that sentence is the answer. |
| Hand-shape check | A simple matcher with no training. It compares the right hand's path and finger positions with saved examples, and can change the list sentence when the model is unsure. |
| No match | The app says it is not sure and shows no sentence. |
| a0 / a2 | a0 is the baseline model. a2 is the same model plus a hand-shape input: the finger positions measured from the wrist and scaled to the hand's size, so they do not depend on where the hand is on screen or how big the person is. |
| v1 / v2 | Earlier versions of our training (sections 5 to 8). |

## 1. Dataset
- Kaggle dataset `hudanahmad/raabtaai-psl-poses-by-sentence`: 8,333 clips, about 10 GB.
- 12 signers (signer01 to signer12). 65 sentences (sentence0001 to sentence0065). Every signer signed all 65 sentences.
- Each clip is a `(frames, 1662)` float32 array of MediaPipe Holistic points: pose 33 x (x, y, z, visibility), left hand 21 x 3, right hand 21 x 3, face 468 x 3. A missing part is all zeros.
- Takes per signer and sentence: usually 10 to 12. Counts of (signer, sentence) pairs by number of takes: 5 takes: 3, 6: 1, 7: 1, 9: 5, 10: 482, 11: 100, 12: 136, 13: 36, 14: 10, 15: 3, 17: 2, 21: 1.
- Clip length: median 166 frames, 5th percentile 92, 95th percentile 332, min 23, max 691.

| Signer | Clips | Median frames | Min | Max | Note |
| --- | --- | --- | --- | --- | --- |
| 1 | 655 | 96 | 49 | 203 | about half the length of others (fast signing or lower frame rate) |
| 2 | 686 | 216 | 74 | 588 | |
| 3 | 716 | 165 | 48 | 303 | |
| 4 | 654 | 168 | 62 | 342 | |
| 5 | 681 | 169 | 77 | 322 | |
| 6 | 705 | 186 | 84 | 488 | |
| 7 | 698 | 148 | 23 | 254 | clip 07_0042_07 is 23 frames, left hand missing in 83% of frames |
| 8 | 788 | 157 | 84 | 310 | |
| 9 | 800 | 178 | 62 | 331 | most clips; many missing hands in the team pipeline |
| 10 | 647 | 196 | 52 | 691 | sentences 1, 2, 4, 6, 7 have only 5 to 7 takes but clips 3 to 4 times longer (several takes in one file); sentence 54 has 21 takes from two days (16 April and 8 May) |
| 11 | 653 | 181 | 54 | 490 | |
| 12 | 650 | 155.5 | 70 | 359 | |

- Frame rate is not stored in the pose files, so the pipeline's 20 fps resampling never runs.

## 2. Professional verification sheet
- Google Sheet "Professional verification - PSL". Sheet1 marks each sentence TRUE (signed correctly) or FALSE (not signed the verified way) for signers 10, 11 and 12. Sheet2 has the verified gloss for each sentence.
- The columns match dataset signers 10, 11, 12. Checked against model errors: with this mapping, FALSE sentences have more errors for all three signers; with a shifted mapping (9, 10, 11) the pattern breaks.
- FALSE sentence numbers:
  - Signer 10 (23 of 65): 3, 7, 9, 10, 14, 15, 16, 19, 24, 25, 26, 31, 32, 33, 34, 38, 46, 50, 51, 54, 55, 56, 59
  - Signer 11 (14 of 65): 7, 13, 14, 16, 19, 21, 22, 31, 34, 35, 43, 46, 50, 51
  - Signer 12 (12 of 65): 9, 12, 17, 19, 21, 22, 35, 45, 46, 47, 54, 62
- Effect on the team model's WER:

| Signer | FALSE sentences | WER on TRUE sentences | WER on FALSE sentences | Share of errors from FALSE sentences | Overall WER |
| --- | --- | --- | --- | --- | --- |
| 10 | 23 | 26.0% | 33.4% | 41% | 28.6% |
| 11 | 14 | 16.4% | 28.6% | 32% | 19.0% |
| 12 | 12 | 5.2% | 8.1% | 29% | 5.8% |

## 3. Team baseline (before our changes)
- Model: CTR-GCN + STJA graph encoder, TCN, BiLSTM, CTC over glosses, then CTC-likelihood match to the 65-sentence bank.
- Split (fold 0): train signers 1-8, validation 9 and 10, test 11 and 12.
- Training: 100 epochs, best epoch 69 (validation WER 25.42% at that epoch), BF16 mixed precision on a T4, about 130 s per epoch (100 epochs = 3 h 36 min).
- Results:

| Partition | Signers | Clips | WER greedy | WER beam | Per signer |
| --- | --- | --- | --- | --- | --- |
| Validation | 9, 10 | 1,447 (7 failed, over 600 frames) | 25.64% | 25.50% | s9 23.2%, s10 28.6% |
| Test | 11, 12 | 1,303 | 12.40% | 12.23% | s11 19.0%, s12 5.8% |

- Gap: validation is 13.2 points WORSE than test.
- Test errors: 415 substitutions, 183 deletions, 41 insertions over 5,152 glosses; exact sequence accuracy 77.2%.
- Signer-level bootstrap interval on test WER (2 signers): 5.8% to 19.0%.
- "No match" rejections on test: 178 of signer 11's clips, 76 of signer 12's (threshold tuned on the hard validation set).
- Hand coverage in the team pipeline (fraction of frames with a hand): s9 left 0.17, right 0.69; s10 0.99 / 0.96; s11 0.98 / 0.96; s12 0.97 / 0.96.
- Signer 10 by clip length: under 200 frames about 20% WER; 200-300 frames 34.5%; 300-400 33.9%; 400-500 39.3%; 500+ 53.8%. Sentences 1, 2, 4, 6, 7 (multi-take clips): 48.4%.
- Signer 9: clips with right-hand coverage under 0.5 have 74% WER.

## 4. Why the gap happened (conclusion)
1. Validation got the two hardest signers (9: missing hands; 10: multi-take clips and the most wrongly signed sentences). Test got two clean signers, one of them the easiest (12).
2. Some labels do not match what was signed (FALSE sentences): about a third of errors for signers 10 to 12.
3. Only 2 signers per partition, and signers differ from 5% to 34% WER, so one signer moves the score by more than 10 points.
4. Code is not the main cause. Small code issues: per-epoch validation skipped clips over 600 frames (fixed), checkpoint selection on validation adds about 1 to 2 points of optimism.

## 5. What we changed in v1 (earlier step)
- New 3-fold signer-independent split (below). Every signer held out once.
- Label cleaning in TRAINING only: FALSE sentences of signers 10, 11, 12, and signer 10's multi-take clips (518 clips in total). Validation and test keep all clips and also report a "verified" WER without them.
- Augmentation: wider temporal speed (0.6 to 1.6), body-proportion (bone length) jitter, longer missing-hand stretches, plus the existing scale, shift, rotation, noise, face dropout.
- Training checks: no signer in two partitions, exclusion count logged, per-signer validation WER every epoch, a sealed test WER log every 5 epochs (never used for selection), stop on NaN or empty batches, plots.
- Speed: native FP16 with GradScaler (T4 has no native BF16), deterministic mode off, clips kept in RAM, reused data workers, no extra training-WER pass, sentence scoring only at the end. Batch size 16, learning rate and seed unchanged.
- Training: cap 80 epochs, early stopping after 20 epochs without improvement, best checkpoint by validation WER.

## 6. New signer split
| Fold | Train signers | Validation signers | Test signers |
| --- | --- | --- | --- |
| 0 | 2, 3, 4, 5, 7, 8, 10, 11 | 1, 6 | 9, 12 |
| 1 | 1, 3, 4, 6, 9, 10, 11, 12 | 2, 8 | 5, 7 |
| 2 | 1, 2, 5, 6, 7, 8, 9, 12 | 3, 10 | 4, 11 |

Rules: every signer held out once; hard signers 8, 9, 10 in different folds; validation and test about equally hard inside each fold (by a leave-one-signer-out sentence classifier).

| Fold | Train clips | Removed from training | Train clips used | Validation clips | Test clips |
| --- | --- | --- | --- | --- | --- |
| 0 | 5,523 | 398 (signers 10, 11) | 5,125 | 1,360 | 1,450 |
| 1 | 5,480 | 518 (signers 10, 11, 12) | 4,962 | 1,474 | 1,379 |
| 2 | 5,663 | 120 (signer 12) | 5,543 | 1,363 | 1,307 |

## 7. v1 results (earlier step, 3 folds, Kaggle T4)
| Fold | Best epoch | Val WER greedy / beam | Test WER greedy / beam | Test verified | Gap (val - test) |
| --- | --- | --- | --- | --- | --- |
| 0 | 70 | 21.57% / 21.42% | 14.54% / 14.42% | 15.37% | +7.0 |
| 1 | 67 | 15.78% / 15.68% | 18.13% / 18.00% | 18.13% | -2.4 |
| 2 | 68 | 18.20% / 18.16% (verified 14.30%) | 15.69% / 15.70% | 13.99% | +2.5 (verified +0.3) |
| Mean | | 18.52% | 16.12% | | +2.4 |

Per signer (held out):

| Signer | Fold | Role | WER |
| --- | --- | --- | --- |
| 1 | 0 | validation | 34.0% |
| 2 | 1 | validation | 8.8% |
| 3 | 2 | validation | 5.4% |
| 4 | 2 | test | 12.5% |
| 5 | 1 | test | 5.1% |
| 6 | 0 | validation | 10.0% |
| 7 | 1 | test | 30.8% |
| 8 | 1 | validation | 21.9% |
| 9 | 0 | test | 21.6% |
| 10 | 2 | validation | 32.3% |
| 11 | 2 | test | 18.8% |
| 12 | 0 | test | 5.8% |

- Mean over the 12 signers: 17.3%. Easy signers (2, 3, 5, 6, 12): 5% to 10%. Hard signers (1, 7, 8, 9, 10): 21.6% to 34.0%.
- Compared with the team run, per-signer WER barely changed (s11 19.0% -> 18.8%, s12 5.8% -> 5.8%). The gap closed because the split is now balanced, not because the model got more accurate.
- Checkpoint selection bias (best epoch vs mean of the last 20 epochs): fold 0 21.57% vs 22.60%; fold 1 15.78% vs 17.11%; fold 2 18.20% vs 19.86%. So picking the best epoch flatters validation by about 1 to 1.7 points.
- Speed: 55 to 59 s per epoch (team: about 130 s), 2.3 times faster. Training 4,645 to 4,881 s per fold; full notebook 92 to 95 min per fold; all 3 folds ran in parallel on 2 Kaggle sessions (T4 x2) in about 95 min.

## 8. v2: fixes for the hard signers (earlier step)
- Changes: trim the still frames at the start and end of a clip, drop the left hand more often in training (signers 7, 8, 9 often lose the left arm), a clean-data rule, and keep clips with unknown hand coverage.
- Result: mean WER over the 12 signers 17.3% (v1) to 15.1% (v2). Validation signers 15.6%, test signers 14.5%.
- Per signer (v2): s1 31.8, s2 7.8, s3 4.0, s4 8.4, s5 8.6, s6 7.5, s7 29.5, s8 18.1, s9 18.5, s10 24.5, s11 15.9, s12 6.0.
- The error sat in five hard signers (1, 7, 8, 9, 10): 68% of all error.
- What we learned: signers 7, 8 and 9 stand low in the picture, so the tracker loses the left arm and part of the right hand. Signer 1 signs about 19 sentences in a different way from the others.
- Note: the v2 fixes were chosen after we had seen the test signers' results. So v2 and later numbers are not fully blind.

## 9. List sentence plus hand-shape check, no training (stage 0)
Result first: with no new training, the app's answers got much better. Mean WER 15.1% to 9.4% on all 12 signers, and 14.5% to 9.0% on the 6 test signers. No signer got worse.

- Used the saved v2 models. CPU only. All limits were set on the validation signers. The test signers were scored once.
- Two steps: (A) answer with the closest list sentence, not the model's raw words; (C) add the hand-shape check when the model's top two sentences are close (gap under 8), choosing among the model's 5 best sentences.

| Signers | v2 model words | A. List sentence | C. List sentence + hand-shape check |
| --- | --- | --- | --- |
| Validation (1, 6, 2, 8, 3, 10) | 15.6% | 12.6% | 9.9% |
| Test (9, 12, 5, 7, 4, 11) | 14.5% | 11.4% | 9.0% |
| All 12 | 15.1% | 12.0% | 9.4% |

- What the app shows on test (4,136 clips): correct answers go from 69 to 77.5 per 100 clips. Wrong answers rise from 2.3 to 3.6 per 100. "No match" falls from 29 to 19 per 100.
- The hand-shape check alone beat the model for signers 8 and 9 (10.2% and 5.7% against 13.8% and 14.8%). So the model was not using the good right hand of the low-framed signers. This led to a2.
- Using the new signer's own clips (they vote with each other) gave 8.1% on all 12, but made 3 easy test signers a little worse. Kept as a separate number.
- Negative result: one labelled take per sentence as the only examples gave 26.2%. Weak.
- This is a closed-set number: it only works for the 65 known sentences.

## 10. Stress test and sentences outside the list
Result first: normal camera changes are fine. Three things break the model: left-handed signers, shaky body points, and a low frame rate. (Tested on the v2 models, CPU only, 780 test clips, 2 takes per signer and sentence.)

| Change | Model WER | App: correct / wrong / no match (per 100 clips) |
| --- | --- | --- |
| None (clean) | 14.9% | 77.2 / 3.5 / 19.4 |
| Shift right 0.2 of the frame | 16.4% | 75.9 / 4.0 / 20.1 |
| Zoom out to 0.6 | 14.9% | 77.2 / 3.5 / 19.4 |
| Tilt 5 degrees | 15.3% | 76.2 / 4.0 / 19.9 |
| Tilt 15 degrees | 25.0% | 69.0 / 5.6 / 25.4 |
| Half the frames | 19.7% | 71.8 / 4.9 / 23.3 |
| A third of the frames | 31.6% | 56.7 / 7.1 / 36.3 |
| Shaky points (3% of shoulder width) | 39.3% | 54.1 / 7.7 / 38.2 |
| Shaky points, then 5-frame smoothing | 15.2% | 78.2 / 3.1 / 18.7 |
| Right hand missing in half the frames | 20.5% | 56.0 / 7.3 / 36.7 |
| Mirror image (left-handed signer) | 91.2% | 6.5 / 28.7 / 64.7 |

- Shake on the body and shoulders does the harm, not shake on the hands. A 5-frame smoothing filter costs nothing on clean clips and removes almost all of the damage.
- Half the frames matches signer 1, whose clips are half as long. The pose files store no frame rate, so a 15 fps phone against 30 fps would hit this directly.
- A shift of 0.3 of the frame pushes a shoulder out of view. The app then says "no match" for 68% of clips, so it fails safely.

Sentences outside the list (a stand-in test: take one sentence out of the list and see what the app shows for its clips):

| Rule | Clips of the missing sentence: wrong sentence shown | Normal clips: correct / wrong / no match (per 100) |
| --- | --- | --- |
| Model's own "no match" rule | 3.1% | 68.9 / 2.3 / 28.9 |
| Plus hand-shape check | 19.3% | 77.5 / 3.6 / 18.9 |

- The hand-shape check gives about 9 more correct answers per 100 known clips, but shows a wrong sentence for about 16 more of every 100 clips of an unknown sentence.
- This test is hopeful: the model was trained on every one of these sentences. A really new sentence may have signs the model has never seen.

## 11. Small tests on Colab (half the clips, 30 rounds)
Result first: the hand-shape input (a2) cut the small-test error from about 62% to about 10%. Other ideas did not help or had a cost.

- Setup: free Colab T4, half the takes, 30 rounds, about 15 to 20 minutes each. Only validation signers scored (set A: signers 1 and 6, fold 0; set B: signers 2 and 8, fold 1). Test signers never loaded.
- The small a0 is under-trained (30 rounds), so the 62% is not a fair baseline. Better evidence: the small a2 already beat the full v2 on the same four signers, 10.2% against 16.3%.

| Test | Set A (signers 1, 6) | Set B (signers 2, 8) | Verdict |
| --- | --- | --- | --- |
| a0 baseline | 62.1% (seed 2: 64.1%) | 61.2% | under-trained baseline |
| a2 hand shape | 10.9% (repeat 11.8%) | 9.2% (seed 2: 10.0%) | big gain |
| a2 plus body-part groups | 10.2% (seed 2) | 6.4% (seed 2: 8.1%) | a little better on set B, not run at full size |
| Hand centering | 61.8% | - | did not help |
| Low framing practice | - | 62.2% | did not help |
| a2 plus mirror training | 21.4% | 11.3% | 2 to 10 points worse on normal clips |
| a2 plus 5-frame smoothing | 11.6% | 9.7% | neutral on clean clips |

- Mirror training fixes left-handed signers: on mirrored clips the error falls from about 85% (84.3% to 87.3%) to 11% to 20%. But it costs 2 to 10 points on normal clips in these short runs. Not used yet.
- Smoothing changes nothing on clean clips and fixes shaky clips (39% to 15% in section 10). Good to add in the app.

## 12. Full-size run: hand shape (main result)
Result first: the hand-shape model (a2) cuts the mean word error rate over all 12 signers from 13.71% to 2.71%. A second seed gives 2.75%. Every signer improves. Every item of the pass rule (written down before the run) passed.

- Setup: 3 folds, same split as v1 and v2, up to 100 rounds, same code (commit 4d1fddd), same settings for a0 and a2. Folds 0 and 1 on Kaggle T4 x2, fold 2 on Colab T4. Every run started fresh (no restart from a saved state). Test signers scored once.
- Measure: the model's own words, all clips, each signer counted equally. Best round picked on validation signers.

WER per signer (%):

| Signer | Role | v2 | a0 baseline | a2 seed 1 | a2 seed 2 |
| --- | --- | --- | --- | --- | --- |
| 1 | validation | 31.8 | 30.95 | 4.67 | 3.44 |
| 2 | validation | 7.8 | 8.18 | 0.99 | 1.68 |
| 3 | validation | 4.0 | 3.56 | 0.59 | 0.49 |
| 4 | test | 8.4 | 10.38 | 2.90 | 3.37 |
| 5 | test | 8.6 | 5.94 | 0.45 | 0.82 |
| 6 | validation | 7.5 | 5.55 | 0.93 | 0.75 |
| 7 | test | 29.5 | 24.48 | 2.10 | 2.32 |
| 8 | validation | 18.1 | 15.55 | 0.90 | 0.48 |
| 9 | test | 18.5 | 17.16 | 1.17 | 0.57 |
| 10 | validation | 24.5 | 23.81 | 10.48 | 11.36 |
| 11 | test | 15.9 | 15.61 | 6.31 | 4.80 |
| 12 | test | 6.0 | 3.39 | 1.05 | 2.92 |
| **Mean, 12 signers** | | **15.1** | **13.71** | **2.71** | **2.75** |

Groups (%):

| Group | a0 baseline | a2 |
| --- | --- | --- |
| All 12 signers | 13.71 | 2.71 (seed 1), 2.75 (seed 2), mean 2.73 |
| 6 test signers (9, 12, 5, 7, 4, 11) | 12.83 | 2.33 (seed 1), 2.47 (seed 2) |
| Control signers 6 and 2 | 6.87 | 0.96 |
| Least-touched signers 4, 5, 11, 12 | 8.83 | 2.68 |
| Expert-verified clips only | 12.85 | 2.15 |
| a2 answer as the closest list sentence | 10.66 (a0) | 1.22 |
| a2 list sentence plus hand-shape check | - | 1.35 (the check no longer helps) |

The pass rule (fixed before the run; seed 1 against the new a0):

| # | Check | Pass mark | Result |
| --- | --- | --- | --- |
| 0 | a0 not broken | a0 mean 17.1% or lower | 13.71%, pass |
| A | 12-signer mean | 3 points better and 12.1% or lower | 11.0 points better, 2.71%, pass |
| B | 6 test signers | 2 points better | 10.5 points better, pass |
| C | Breadth | 9 of 12 signers better, none worse by over 2 points | 12 of 12 better, pass |
| D | Controls 6 and 2 | 1 point better, neither worse by over 0.5 | 5.9 points better, both better, pass |
| E | Least-touched 4, 5, 11, 12 | 2 points better, 3 of 4 better | 6.2 points better, 4 of 4 better, pass |
| F | Not chance (resampled 2,000 times) | 95% range above zero | 10.63 to 11.38 points overall; 5.65 to 6.63 for signers 4, 5, 11, 12; pass |
| G | Bigger than normal run-to-run change | gain at least twice the a0 to v2 gap (1.35) | 11.0 against 2.7, pass |

- Smallest gain for one signer: 2.3 points (signer 12, seed 1). In seed 2 signer 12 gains only 0.5 points (3.39 to 2.92).
- Hardest signer is still signer 10 (about 11%). Many of signer 10's clips are expert-flagged as signed differently, or are long clips with several takes in one file.
- Signer 1 was the hardest in v1 and v2 (31% to 34%). It is now 3.4% to 4.7%.
- Best round / rounds run: a0 fold 0 99/100, fold 1 83/100, fold 2 78/100. a2 seed 1: 65/79, 66/82, 46/76. a2 seed 2: 51/81, 93/97, 53/83. a0 fold 0 was still improving at round 99 of 100, so a0 may be a little under-trained there.
- "Least-touched" is not "untouched": the wrong-label clean-up in training used signers 11 and 12.
- Why we did not believe it at first: a ten-fold drop from one input change is rare. So we ran the leak checks in section 13 before reporting it.

## 13. Leak checks (no leak found)
- Same recording under two signers? No hand or body frame matched across signers. Checked 8,333 clips, about 1.5 million frames.
- Validation or test clips in training? None, in any fold.
- Does the hand-shape input carry the answer? Blind replay: with the real hand-shape values, 89 of 96 clips came out exactly right. With the hand-shape values set to zero, 0 of 96. So the model really reads the hands, and nothing else gives it the answer.
- The hand-shape values come from each clip alone (the hand relative to its own wrist, scaled by that clip's own palm size). No labels, file names or other clips are used.
- The a2 validation error sits beside its training error, so it works on new signers and did not just memorise the training signers.

## 14. Test-time adaptation (separate number)
Result first: letting the model adjust a little to each new signer's own clips (no labels) cuts the a2 test error from 2.33% to 1.66%. All 6 test signers get better.

- This is a separate number. It assumes a repeat user who has already recorded many clips (323 to 406 clips in each half). It does not show a gain after a short setup session.
- How: the model's confident answers on the signer's clips become practice labels. Only 1,536 small numbers in the model move, for 60 short steps. No clip is ever scored by a model that learned from that same clip. The model is reset after each signer.
- Settings chosen on validation signers only. Test signers scored once.

| Model | Validation signers | Test signers |
| --- | --- | --- |
| a2 | 3.1% to 2.3% | 2.33% to 1.66% (all 6 better) |
| v2 | 15.6% to 13.3% | 14.5% to 13.0% (5 of 6 better; signer 5 is 0.3 points worse) |

- Biggest gains on hard signers: a2 signer 10 10.5 to 8.7, signer 11 6.3 to 5.2, signer 1 4.7 to 2.4, signer 7 2.1 to 1.2.
- Cost: about 3 to 6 CPU minutes per signer. No GPU.

## 15. Steadier "no match" rule (app layer, separate)
Result first: a new, simpler "no match" rule shows about 180 more correct answers per seed and cuts "no match" by about two thirds. The model's words do not change.

- Old rule: picked from two kinds of cut-off using only 5 to 44 wrong validation clips. It flipped type between seeds in all 3 folds.
- New rule: one cut-off on the model's score, set on validation signers, counting both wrong answers and a "sentence missing from the list" test. Chosen and frozen before any test clip was scored.

Test signers, all 6 (4,136 clips per seed), hand-shape check off:

| Seed | Rule | Correct shown | Wrong shown | No match | Missing-sentence test: answer still shown |
| --- | --- | --- | --- | --- | --- |
| 1 | old | 3,827 | 9 | 300 | 8.9% |
| 1 | new | 4,009 | 22 | 105 | 0.9% |
| 2 | old | 3,831 | 14 | 291 | 15.2% |
| 2 | new | 4,008 | 21 | 107 | 0.6% |
| 2 | new, hand-shape check on | 4,006 | 25 | 105 | 4.9% |

- Cost: wrong answers rise from 9 to 22 and from 14 to 21, about 0.5% of answers shown.
- Keep the hand-shape check off with the new model. With it on, wrong answers and the missing-sentence rate go up.
- Weak spot: validation signer 10 (up to 16% missing-sentence rate and 5% wrong among shown).

## 16. Speed
- About 55 s per round on the safe path, against about 130 s for the team's code (native FP16 on the T4, clips kept in memory).
- Small tests: 26 to 36 s per round on a free Colab T4.
- Full a2 runs ended early at 76 to 97 rounds. Fold 2 took about 1.5 h (a2) and 1.7 h (a0) of training.

## 17. Research swarm and judge
- 15 researcher models (DeepSeek, Sonnet, MiMo, Hunyuan) wrote about 88 ideas. Fable 5.2 merged them into 25, checked code claims (23 right, 8 wrong) and links (14 wrong links fixed), and scored them.
- Top 5 in build order (score out of 10): 1) evaluation kit: per-signer cross-validation, intervals, selection-bias audit (6.95); 2) tempo fix: real frame-rate normalisation, wider speed augmentation, test-time speed averaging (7.20); 3) part tokens and a shared hand encoder instead of averaging all 89 joints (6.05); 4) cross-signer loss using the full 12 x 65 grid (5.95); 5) sentence-bank test-time adaptation, reported as a separate number (6.35). Reserve: virtual signers by skeleton retargeting (5.40).
- Details: `.helm-research/judge-fable.md` and `.helm-research/ideas-*.md`.

## 18. Limits
- Closed set: only the 65 known sentences. Not open translation. Offline full clips, not live.
- Same recording setup for all 12 signers (same kind of camera and room). A new phone, light or room is not tested yet.
- Only 12 signers, and all 12 were seen while we designed the changes. The v2 fixes were chosen after seeing the test signers. Only new recorded signers give a fully fair number.
- The a0 baseline in fold 0 was still improving at round 99 of 100. A longer a0 might be a little better. The gain is far larger than this.
- Signer 10 is the hardest (about 11%). Many of its clips are expert-flagged or long clips with several takes in one file.
- Left-handed signers and low frame rates still break the model (section 10). Mirror training fixes left-handed signers but costs accuracy on normal clips.
- The expert sheet covers only signers 10, 11 and 12.

## 19. Next steps
1. Expert check of 32 sentences for signers 1 and 7, on the same TRUE or FALSE sheet as signers 10 to 12. No computer time needed. Signer 1 (19 worst): 8, 55, 45, 22, 20, 54, 19, 51, 36, 2, 9, 16, 5, 28, 24, 3, 29, 33, 49. Signer 7 (13 worst): 8, 57, 37, 42, 61, 48, 39, 53, 31, 9, 51, 33, 11.
2. A 12-group run where each signer is left out once on its own (leave-one-signer-out), with the a2 settings fixed in advance.
3. Record 2 to 3 new signers on a phone as a final hidden test. Score them once.
