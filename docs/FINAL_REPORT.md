# RaabtaAI-PSL: final report

December 2026. This report answers the original task point by point. Every number comes from real runs. The full list of numbers is in [results/handshape_v1/REPORT_DATA.md](../results/handshape_v1/REPORT_DATA.md).

## Words used here

| Word | Meaning |
| --- | --- |
| WER (word error rate) | Out of 100 signed words, how many the model gets wrong. Lower is better. |
| Signer | One of the 12 people in the dataset. |
| Training signers | The model learns from them. |
| Validation signers | Used to pick the best round of training. The model never learns from them. |
| Test signers | Scored once, at the very end. The model never learns from them. |
| Group (fold) | One way of splitting the 12 signers into training, validation and test signers. |
| Round | One pass over all training clips. |
| Seed | The random start of a run. A second seed is a fresh repeat of the same run. |
| a0 | The improved model without the hand-shape input. |
| a2 | The same model plus the hand-shape input. This is the model we handed off. |

## The answer in short

1. The old 12-point gap came from how the signers were split, not from the code.
2. New signer groups closed the gap. Every signer is now unseen once.
3. Adding the hand shape to the model cut the error on unseen signers from 13.71% to 2.71%. A second fresh run gave 2.75%.
4. All 12 signers got better. Leak checks found no leak.

| Step | Mean WER, 12 unseen signers | Gap: validation minus test |
| --- | --- | --- |
| Team model (old split) | not measured on all 12 | 13.2 points |
| v1 (new groups, cleaned labels) | 17.3% | 2.4 points |
| v2 (fixes for hard signers) | 15.1% | 0.7 points |
| a0 (v2 settings, longer training) | 13.71% | 1.2 points |
| **a2 hand shape, seed 1** | **2.71%** | 0.6 points |
| **a2 hand shape, seed 2** | **2.75%** | 0.5 points |

## 1. The original problem

The team trained one model and saw this:

| Part | Signers | WER |
| --- | --- | --- |
| Validation | 9 and 10 | 25.6% |
| Test | 11 and 12 | 12.4% |

Validation was about 13 points worse than test. Normally they should be close. So it was hard to trust either number.

## 2. Why it happened

1. **The two hardest signers were both in validation.**
   - Signer 9: the tracker lost the hands often. The left hand showed in only 17% of frames.
   - Signer 10: some clips hold several takes in one long file. Many of signer 10's sentences were flagged by the expert as signed differently.
2. **The two test signers were clean.** Signer 12 is one of the easiest signers.
3. **Some labels did not match the signing.** About a third of the errors for signers 10, 11 and 12 came from sentences the expert marked as not signed the checked way.
4. **Only 2 signers per part.** Signers range from about 5% to 34% WER. One signer can move the score by more than 10 points.
5. **The code was not the main cause.** Two small issues were found. The score after each round skipped clips over 600 frames. And picking the best round makes validation look about 1 to 2 points better than it is.

Effect of the expert-flagged sentences on the team model:

| Signer | Sentences flagged | WER on good sentences | WER on flagged sentences | Overall WER |
| --- | --- | --- | --- | --- |
| 10 | 23 of 65 | 26.0% | 33.4% | 28.6% |
| 11 | 14 of 65 | 16.4% | 28.6% | 19.0% |
| 12 | 12 of 65 | 5.2% | 8.1% | 5.8% |

## 3. The new signer groups

File: [configs/psl_three_fold_signers.json](../configs/psl_three_fold_signers.json).

1. There are 3 groups.
2. In each group, 4 signers are held out: 2 for validation and 2 for test. The other 8 train the model.
3. Every signer is held out exactly once. So every signer gets a fair "unseen" score.
4. The hard signers 8, 9 and 10 are in different groups.
5. Inside each group, the validation pair and the test pair are about equally hard. This was checked with a simple sentence classifier before any training.
6. The groups were fixed before any model was trained on them.

| Group | Training signers | Validation signers | Test signers |
| --- | --- | --- | --- |
| 0 | 2, 3, 4, 5, 7, 8, 10, 11 | 1, 6 | 9, 12 |
| 1 | 1, 3, 4, 6, 9, 10, 11, 12 | 2, 8 | 5, 7 |
| 2 | 1, 2, 5, 6, 7, 8, 9, 12 | 3, 10 | 4, 11 |

## 4. Clips removed using the expert sheet

The expert sheet ("Professional verification - PSL") marks each sentence as signed correctly (TRUE) or not (FALSE). It covers signers 10, 11 and 12 only. The list of removed clips is in [configs/psl_label_exclusions.csv](../configs/psl_label_exclusions.csv).

1. Clips are removed from **training only**. A model should not learn a sign under the wrong sentence name.
2. Validation and test keep **every** clip. So the main score is never made easier.
3. Each run also prints a second "verified" score without the flagged clips, for comparison.

| Signer | Clips removed from training | Why |
| --- | --- | --- |
| 10 | 259 | 23 sentences marked FALSE; 5 sentences (1, 2, 4, 6, 7) with several takes in one long file; clips over 600 frames |
| 11 | 139 | 14 sentences marked FALSE |
| 12 | 120 | 12 sentences marked FALSE |
| **Total** | **518** | Only removed in a group where that signer is a training signer |

Sentences marked FALSE:

| Signer | Sentence numbers |
| --- | --- |
| 10 | 3, 7, 9, 10, 14, 15, 16, 19, 24, 25, 26, 31, 32, 33, 34, 38, 46, 50, 51, 54, 55, 56, 59 |
| 11 | 7, 13, 14, 16, 19, 21, 22, 31, 34, 35, 43, 46, 50, 51 |
| 12 | 9, 12, 17, 19, 21, 22, 35, 45, 46, 47, 54, 62 |

Clips where the hands are missing in at least half of the frames stay in training (they teach the model to cope). They are only left out of the "verified" score.

## 5. How each clip is prepared

Each clip is a list of body, hand and face points per frame (from MediaPipe). The same steps run in training and in the app.

1. Keep 89 points: upper body, both hands and 20 face points. Use x and y only.
2. Move the points so the middle of the shoulders is the centre. Scale by the shoulder width. Now the person's place on screen and their size do not matter.
3. Cut the still frames at the start and the end (hands down, before and after signing).
4. Skip clips shorter than 8 frames or longer than 600 frames.
5. **Hand shape (a2 only):** for each hand, measure every finger point from the wrist and divide by the palm size. Add the angles of the finger joints. This gives the same values for the same hand shape, wherever the hand is and however big the person is. Each frame then has 391 numbers instead of 271.
6. Scale every number to a standard range, using values learned from the training signers only.

## 6. Practice changes during training

To help the model cope with new people and cameras, each training clip is changed a little at random every round:

| Change | What it copies in real life |
| --- | --- |
| Make bigger or smaller (90% to 110%) | People near or far from the camera |
| Shift a little | People not in the centre |
| Tilt up to 5 degrees | A tilted phone |
| Small shake of the points | Tracking noise |
| Faster or slower (0.6 to 1.6 times) | Fast and slow signers |
| Longer or shorter arms and fingers | Different body sizes |
| Hide the face sometimes | Face not found |
| Hide a hand for short or long stretches, mostly the left hand | The tracker loses a hand, as for signers 7, 8 and 9 |

These changes are only used in training. Validation and test clips are never changed.

## 7. Checks during training

Every run does these checks by itself:

1. No signer is in two parts (training, validation, test). The run stops if one is.
2. The signer groups file must match its saved fingerprint. The 65-sentence list must hold 65 sentences.
3. The number of removed clips is written in the log.
4. WER for each validation signer is written after every round.
5. The best round is picked on validation WER only. Test signers are never looked at during training.
6. Test signers are scored once, at the end, with the best round.
7. The run stops on broken numbers (NaN) or empty batches.
8. Every run starts from zero. A folder with an old saved model is refused.
9. Plots of loss, WER and learning rate are saved for every run.

## 8. WER plots

WER on the validation signers after each round, for the handed-off model (group 1, a2, seed 1):

![Validation WER per round, group 1, a2, seed 1](../results/handshape_v1/runs/seed1/fold1/a2/plots/wer.png)

All plots, per run (WER per round, loss, WER per signer at the end):

| Run | WER per round | Loss | WER per validation signer per round | Final WER per signer |
| --- | --- | --- | --- | --- |
| Group 0, a0 | [wer.png](../results/handshape_v1/runs/seed1/fold0/a0/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed1/fold0/a0/plots/loss.png) | [plot](../results/handshape_v1/runs/seed1/fold0/a0/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed1/fold0/a0/evaluation/plots/final_wer_by_signer.png) |
| Group 0, a2 seed 1 | [wer.png](../results/handshape_v1/runs/seed1/fold0/a2/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed1/fold0/a2/plots/loss.png) | [plot](../results/handshape_v1/runs/seed1/fold0/a2/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed1/fold0/a2/evaluation/plots/final_wer_by_signer.png) |
| Group 0, a2 seed 2 | [wer.png](../results/handshape_v1/runs/seed2/fold0/a2/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed2/fold0/a2/plots/loss.png) | [plot](../results/handshape_v1/runs/seed2/fold0/a2/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed2/fold0/a2/evaluation/plots/final_wer_by_signer.png) |
| Group 1, a0 | [wer.png](../results/handshape_v1/runs/seed1/fold1/a0/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed1/fold1/a0/plots/loss.png) | [plot](../results/handshape_v1/runs/seed1/fold1/a0/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed1/fold1/a0/evaluation/plots/final_wer_by_signer.png) |
| Group 1, a2 seed 1 | [wer.png](../results/handshape_v1/runs/seed1/fold1/a2/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed1/fold1/a2/plots/loss.png) | [plot](../results/handshape_v1/runs/seed1/fold1/a2/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed1/fold1/a2/evaluation/plots/final_wer_by_signer.png) |
| Group 1, a2 seed 2 | [wer.png](../results/handshape_v1/runs/seed2/fold1/a2/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed2/fold1/a2/plots/loss.png) | [plot](../results/handshape_v1/runs/seed2/fold1/a2/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed2/fold1/a2/evaluation/plots/final_wer_by_signer.png) |
| Group 2, a0 | [wer.png](../results/handshape_v1/runs/seed1/fold2/a0/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed1/fold2/a0/plots/loss.png) | [plot](../results/handshape_v1/runs/seed1/fold2/a0/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed1/fold2/a0/evaluation/plots/final_wer_by_signer.png) |
| Group 2, a2 seed 1 | [wer.png](../results/handshape_v1/runs/seed1/fold2/a2/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed1/fold2/a2/plots/loss.png) | [plot](../results/handshape_v1/runs/seed1/fold2/a2/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed1/fold2/a2/evaluation/plots/final_wer_by_signer.png) |
| Group 2, a2 seed 2 | [wer.png](../results/handshape_v1/runs/seed2/fold2/a2/plots/wer.png) | [loss.png](../results/handshape_v1/runs/seed2/fold2/a2/plots/loss.png) | [plot](../results/handshape_v1/runs/seed2/fold2/a2/plots/validation_wer_by_signer.png) | [plot](../results/handshape_v1/runs/seed2/fold2/a2/evaluation/plots/final_wer_by_signer.png) |

## 9. Results per group, step by step

Validation WER / test WER of the best round. Every clip counts.

| Step | Group 0 (val 1, 6 / test 9, 12) | Group 1 (val 2, 8 / test 5, 7) | Group 2 (val 3, 10 / test 4, 11) | Mean of 3 groups | Gap |
| --- | --- | --- | --- | --- | --- |
| Team model (val 9, 10 / test 11, 12) | 25.64% / 12.40% (one split only) | | | | 13.2 |
| v1 | 21.57% / 14.54% | 15.78% / 18.13% | 18.20% / 15.69% | 18.52% / 16.12% | 2.4 |
| v2 | 19.21% / 12.94% | 13.30% / 19.21% | 13.72% / 12.12% | 15.41% / 14.76% | 0.7 |
| a0 | 17.78% / 10.99% | 12.10% / 15.35% | 13.17% / 12.99% | 14.35% / 13.11% | 1.2 |
| **a2 seed 1** | **2.73% / 1.12%** | **0.94% / 1.29%** | **5.28% / 4.61%** | **2.98% / 2.34%** | 0.6 |
| **a2 seed 2** | **2.04% / 1.62%** | **1.04% / 1.58%** | **5.65% / 4.09%** | **2.91% / 2.43%** | 0.5 |

What each step changed:

1. **Team model:** the team's own split and code.
2. **v1:** the new signer groups, expert-flagged clips removed from training, more practice changes, the training checks, faster training.
3. **v2:** cut still frames at the start and end, hide the left hand more often in training, keep clips with unknown hand coverage. These fixes were chosen after seeing test results, so v2 and later are not fully blind.
4. **a0:** the v2 settings with up to 100 rounds and a fresh, fixed code version. This is the fair "before" for a2.
5. **a2:** a0 plus the hand-shape input. Nothing else changed.

WER per signer, each signer scored in the group where it was unseen:

| Signer | Role | v1 | v2 | a0 | a2 seed 1 | a2 seed 2 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | validation | 34.0 | 31.8 | 30.95 | 4.67 | 3.44 |
| 2 | validation | 8.8 | 7.8 | 8.18 | 0.99 | 1.68 |
| 3 | validation | 5.4 | 4.0 | 3.56 | 0.59 | 0.49 |
| 4 | test | 12.5 | 8.4 | 10.38 | 2.90 | 3.37 |
| 5 | test | 5.1 | 8.6 | 5.94 | 0.45 | 0.82 |
| 6 | validation | 10.0 | 7.5 | 5.55 | 0.93 | 0.75 |
| 7 | test | 30.8 | 29.5 | 24.48 | 2.10 | 2.32 |
| 8 | validation | 21.9 | 18.1 | 15.55 | 0.90 | 0.48 |
| 9 | test | 21.6 | 18.5 | 17.16 | 1.17 | 0.57 |
| 10 | validation | 32.3 | 24.5 | 23.81 | 10.48 | 11.36 |
| 11 | test | 18.8 | 15.9 | 15.61 | 6.31 | 4.80 |
| 12 | test | 5.8 | 6.0 | 3.39 | 1.05 | 2.92 |
| **Mean of 12** | | **17.3** | **15.1** | **13.71** | **2.71** | **2.75** |

**Repeat run of group 2, seed 1.** Group 2 was planned to run on Colab, and the tables above use that Colab run. A second full copy (same code, same seed, same settings) also ran on Kaggle: [raabta-v3-handshape-fold-2](https://www.kaggle.com/code/justletmehaveaname/raabta-v3-handshape-fold-2). It was started before the Colab results came in, so neither run was picked for its score.

| Group 2, seed 1 | a0 validation / test | a2 validation / test |
| --- | --- | --- |
| Colab (used in the tables) | 13.17% / 12.99% | 5.28% / 4.61% |
| Kaggle (repeat) | 14.56% / 13.59% | 5.45% / 4.88% |

The two a2 runs agree within about 0.3 points. The two a0 runs differ more (1.4 points on validation, 0.6 on test). Either way, the a2 gain stays about 8 to 9 points in this group.

The 12-signer mean counts each signer equally. The group table above counts every clip. That is why the two means differ a little.

Other ways to read the a2 result:

| Measure | a0 | a2 |
| --- | --- | --- |
| 6 test signers only | 12.83% | 2.33% (seed 1), 2.47% (seed 2) |
| Expert-verified clips only | 12.85% | 2.15% |
| Answer as the closest of the 65 known sentences | 10.66% | 1.22% |

We wrote a pass rule before the a2 run (8 checks, for example "at least 9 of 12 signers better"). Every check passed. Details: [REPORT_DATA.md, section 12](../results/handshape_v1/REPORT_DATA.md).

## 10. Leak checks

A ten-fold drop from one change is rare. So we checked for leaks before we reported it. No leak was found. Full report: [audit-full-handshape-astra.md](../results/handshape_v1/reports/audit-full-handshape-astra.md).

1. **Same recording under two signers?** No. No hand or body frame matched across signers. We checked all 8,333 clips, about 1.5 million frames.
2. **Validation or test clips in training?** None, in any group.
3. **Does the hand-shape input give away the answer?** No. With the real hand-shape values, 89 of 96 replayed clips came out right. With the hand-shape values set to zero, 0 of 96. So the model really reads the hands.
4. **Where do the hand-shape values come from?** From each clip alone. No labels, file names or other clips are used.
5. **Memorising the training signers?** No. Validation error sits close to training error.

## 11. The steady "no match" rule

When the app is not sure, it shows "no match" instead of a wrong sentence. The old rule changed its type from run to run. The new rule is one simple cut-off, set on validation signers and frozen before any test clip was scored. It does not change the model's words. Details: [stable-reject.md](../results/handshape_v1/reports/stable-reject.md).

Test signers, 4,136 clips per seed:

| Seed | Rule | Correct shown | Wrong shown | No match | Unknown sentence: an answer still shown |
| --- | --- | --- | --- | --- | --- |
| 1 | old | 3,827 | 9 | 300 | 8.9% |
| 1 | **new** | **4,009** | 22 | 105 | 0.9% |
| 2 | old | 3,831 | 14 | 291 | 15.2% |
| 2 | **new** | **4,008** | 21 | 107 | 0.6% |

1. About 180 more correct answers per seed.
2. About two thirds fewer "no match".
3. Cost: a few more wrong answers (about 0.5% of answers shown).
4. The extra hand-shape matcher stays off. With the new model it no longer helps.

The handed-off model uses the new rule.

## 12. Learning from a new signer's own clips (separate number)

This is **not** part of the handed-off model. It is a separate test. Details: [test-time-adaptation-opus.md](../results/handshape_v1/reports/test-time-adaptation-opus.md).

1. The model takes its own confident answers on a new signer's clips as practice labels. No real labels are used.
2. Only a very small part of the model changes. It is reset after each signer.
3. No clip is scored by a model that learned from that same clip.

| Model | Validation signers | Test signers |
| --- | --- | --- |
| a2 | 3.1% to 2.3% | 2.33% to 1.66% (all 6 better) |
| v2 | 15.6% to 13.3% | 14.5% to 13.0% |

It needs many clips from the same person (323 to 406). So it fits a repeat user, not a first visit. It takes about 3 to 6 minutes per signer on a normal computer.

## 13. Speed

| What | Before | Now |
| --- | --- | --- |
| One training round on a T4 GPU | about 130 s (team code) | about 55 s |
| Full a2 run | | ended early, after 76 to 97 of 100 rounds; about 1.5 to 1.8 hours |
| Where it ran | one Kaggle T4 session | groups 0 and 1 on Kaggle (2 T4 GPUs, a0 and a2 side by side); group 2 on a free Colab T4 |

How: 16-bit maths on the T4 (it has no fast support for the format the team used), clips kept in memory, data loaders kept alive between rounds, no extra scoring pass on training clips, and the full sentence scoring only once at the end.

## 14. Test-time fixes (smoothing, frame fill, tilt)

These are small fixes that change a clip just before the model reads it. The model itself is not trained again. We picked the fixes on the validation signers only. Then we checked the winner once on the 6 test signers. Details: [results/tt_screen/REPORT.md](../results/tt_screen/REPORT.md).

What we tried:

1. **Smoothing.** Calm shaky points by averaging each point over a few frames.
2. **Frame fill.** Some phones give fewer frames, or skip frames. The fix fills each gap by blending the frames on both sides. It runs only when the video timing shows that frames are missing.
3. **Shoulder leveling.** Turn each frame so the line between the shoulders is flat. This undoes a tilted phone.

**Result: frame fill and shoulder leveling passed. They are now on in the model package (version 1.1).** No smoothing option passed. Shaky points cost this model only about 1 point of WER, and smoothing won back too little. Some smoothing also hurt clips with missing frames or a tilt.

Test signers, WER %, average of the 2 seeds:

| Clips | Without the fixes | With frame fill and leveling |
| --- | --- | --- |
| Normal clips | 2.40 | 2.42 |
| Every 2nd frame missing | 3.23 | 2.66 |
| 2 of every 3 frames missing | 7.33 | 2.77 |
| Phone tilted 10 degrees (right / left) | 3.49 / 3.21 | 2.61 / 2.59 |
| Phone tilted 15 degrees (right / left) | 4.88 / 4.69 | 2.63 / 2.59 |
| Shaky points (only a check that nothing breaks) | 3.24 | 3.36 |

The missing frames, the tilt and the shaky points were made by computer from the real test clips.

What the app shows:

1. Normal clips: about the same as before.
2. With 2 of every 3 frames missing: correct answers go from 82% and 85% of clips (seed 1 and seed 2) to 96%.
3. Wrong answers never went up by more than 0.1 point.

The handed-off model (group 1, seed 1):

1. WER on signer 5 goes from 0.45% to 0.56%. On signer 7 it goes from 2.10% to 2.14%.
2. Its "no match" cut-off with the fixes on is -0.0610 (it was -0.0614). The new cut-off is a new file in the package. The old file is kept for when leveling is turned off.
3. On signers 5 and 7 the app shows 1,363 correct, 3 wrong and 13 "no match" (before: 1,364, 2 and 13).
4. We checked the new package on 26 clips (normal, missing frames, tilted), with the fixes on and off. All 52 answers matched the check above.

Two more checks:

1. Mirror switch: a clip flipped twice gives the same answer as the original in all 1,929 clips checked.
2. With both fixes off, the model gives exactly the old answers.

Limits:

1. The missing frames and the tilt were made by computer, not filmed with a real phone.
2. Frame fill needs the app to send the frame timing. Without it, frame fill does nothing.
3. Leveling also removes a lean that a signer makes on purpose. This did not hurt any signer in our tests (the worst change was 0.15 points).

## 15. Links

**Model and guides**

| What | Link |
| --- | --- |
| Handed-off model (zip) | [GitHub release model-handshape-v1](https://github.com/hudanoor-a/RaabtaAI-PSL/releases/tag/model-handshape-v1) |
| Model with the two fixes on (version 1.1) | `RaabtaAI-PSL-handshape-model-v1.1.zip`, shared with this report. Same model file, plus the fixes and the new cut-off. |
| Test-time fixes report | [results/tt_screen/REPORT.md](../results/tt_screen/REPORT.md) |
| How to use the model in an app | [docs/INFERENCE_GUIDE.md](INFERENCE_GUIDE.md) |
| All results, logs and plots | [results/handshape_v1](../results/handshape_v1/README.md) |
| Every number in one place | [results/handshape_v1/REPORT_DATA.md](../results/handshape_v1/REPORT_DATA.md) |

**Kaggle training notebooks (public)**

| What | Notebook |
| --- | --- |
| Main result: a0 and a2, seed 1, group 0 | [raabta-v3-handshape-fold-0](https://www.kaggle.com/code/justletmehaveaname/raabta-v3-handshape-fold-0) |
| Main result: a0 and a2, seed 1, group 1 | [raabta-v3-handshape-fold-1](https://www.kaggle.com/code/justletmehaveaname/raabta-v3-handshape-fold-1) |
| Main result: a2, seed 2, group 0 | [raabta-v3-handshape-seed2-fold-0](https://www.kaggle.com/code/justletmehaveaname/raabta-v3-handshape-seed2-fold-0) |
| Main result: a2, seed 2, group 1 | [raabta-v3-handshape-seed2-fold-1](https://www.kaggle.com/code/justletmehaveaname/raabta-v3-handshape-seed2-fold-1) |
| Extra check: a0 and a2, seed 1, group 2, run again on Kaggle (see note) | [raabta-v3-handshape-fold-2](https://www.kaggle.com/code/justletmehaveaname/raabta-v3-handshape-fold-2) |
| v1: groups 0 and 1 | [raabta-psl-stja-folds-0-1](https://www.kaggle.com/code/justletmehaveaname/raabta-psl-stja-folds-0-1) |
| v1: group 2 | [raabta-psl-stja-fold-2](https://www.kaggle.com/code/justletmehaveaname/raabta-psl-stja-fold-2) |
| v2: groups 0 and 1 | [raabta-psl-stja-v2-folds-0-1](https://www.kaggle.com/code/justletmehaveaname/raabta-psl-stja-v2-folds-0-1) |
| v2: group 2 | [raabta-psl-stja-v2-fold-2](https://www.kaggle.com/code/justletmehaveaname/raabta-psl-stja-v2-fold-2) |
| Small tests (half the clips): set A | [raabta-small-a](https://www.kaggle.com/code/justletmehaveaname/raabta-small-a) |
| Small tests (half the clips): set B | [raabta-small-b](https://www.kaggle.com/code/justletmehaveaname/raabta-small-b) |

Note on the extra group 2 run: see the repeat run note in section 9.

Notebooks for quick checks (smoke tests, GPU checks, speed tests and adaptation tuning) stay private.

**Colab notebook**

| What | Link |
| --- | --- |
| Train one group on Colab (pick group, seed and a0 or a2) | [notebooks/colab/train_one_fold_colab.ipynb](../notebooks/colab/train_one_fold_colab.ipynb) |
| Open it in Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hudanoor-a/RaabtaAI-PSL/blob/main/notebooks/colab/train_one_fold_colab.ipynb) |

Group 2 (both seeds) ran on Colab as a script. The Colab notebook runs the same script with the same settings.

**Data stays private.** The Kaggle datasets these notebooks read (the team's pose data, the team's prep output, our code copy and the pose pack) are still private. The notebooks can be read by anyone, but only people with access to the data can run them again.

## 16. Limits

1. **65 known sentences only.** The app picks from a fixed list. It does not translate new sentences.
2. **Same recording setup.** All 12 signers were filmed the same way. A new phone, room or light is not tested.
3. **Only 12 signers.** All 12 were seen while we designed the changes. The v2 fixes were chosen after seeing test results. Only newly recorded signers can give a fully fair number.
4. **Full clips, not live.** The model reads a whole clip. Live signing is not tested.
5. **Signer 10 is still the hardest** (about 11%). Many of its clips are expert-flagged or hold several takes in one file.
6. **Things that still break the model:** left-handed signers (mirror image) without the mirror switch. Low frame rates and a tilted phone are now handled by the fixes in section 14, but frame fill only works when the app sends the frame timing.
7. **The expert sheet covers only signers 10, 11 and 12.**
8. **a0 in group 0 was still improving** at round 99 of 100. A longer a0 might be a little better. The a2 gain is far bigger than this.

## 17. What was not done

1. Expert check of the worst sentences of signers 1 and 7 (32 sentences). No computer time needed.
2. A 12-group run where each signer is left out on its own.
3. Recording 2 or 3 new signers on a phone as a final hidden test.
4. Mirror training for left-handed signers. It fixed mirrored clips in small tests but cost 2 to 10 points on normal clips.
5. Body-part groups as an extra input. Small tests only, not run at full size.
6. Learning from a new signer's clips (section 12) is not in the handed-off model.
7. No new training runs after the main result. The scope was frozen.
