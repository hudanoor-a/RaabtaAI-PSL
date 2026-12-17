# A steadier "no match" rule for the hand-shape model (a2)

Date: 2026-12-17. CPU only, on the VM. No model was trained. The model's words and word error rate are unchanged.
Code: branch `helm/stable-reject`, worktree `/tmp/raabta-stable` (from b0a0b36; commits 1abe2f1, aea8df6, 33e8a64, 93e445f, c3ccb85). Not pushed.
Updated after an independent check: right flag for the app, the bank matcher rows, clearer wording, and a checkable validation-only boundary.

## Result first

**Recommended rule: one cutoff on the per-frame score, the same kind of rule for every fold, used with the bank matcher off. Set the cutoff on the fold's validation signers. Count both kinds of mistake when you set it: wrong answers on known sentences, and every validation clip replayed with its own sentence taken out of the list.**

Test signers, all 6, scored once with the frozen rule (4,136 test clips per seed):

| Seed | Rule | Bank matcher | Correct shown | Wrong shown | No match | Simulated missing-sentence rate |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | current | off | 3,827 | 9 | 300 | 8.9% |
| 1 | **new** | **off** | **4,009** | 22 | **105** | **0.9%** |
| 2 | current | off | 3,831 | 14 | 291 | 15.2% |
| 2 | **new** | **off** | **4,008** | 21 | **107** | **0.6%** |
| 2 | current | on (app default for the current rule) | 3,832 | 18 | 286 | 19.5% |
| 2 | new | on (explicit override: matcher file named) | 4,006 | 25 | 105 | 4.9% |

- **Simulated missing-sentence rate:** the share of clips that still get an answer when their own sentence is taken out of the list. All clips come from the 65 sentences the model was trained on, so this is a simulation, not a test with truly new sentences.
- **Bank matcher:** seed 1 has no matcher templates saved next to its checkpoints, so for seed 1 "on" is the same as "off". For seed 2 with the new rule, turning the matcher on gives 2 fewer correct answers, 4 more wrong answers and 2 fewer "no match". It also lets many more missing-sentence clips through (0.6% to 4.9%). The new rule was chosen without the matcher, so use it with the matcher off. Since c3ccb85 that is the default with the new rule files; the matcher runs only if its file is named. The independent check replayed clips 04_40_08 and 11_16_06: the default gave sentence 40 and "no match"; naming the matcher file gave the wrong sentences 30 and 33.

- About 180 more correct answers per seed. "No match" falls by almost two thirds.
- The simulated missing-sentence rate is now under 1%, not 9% to 15%. The current rule is very bad here when it picks the gap rule (up to 30% for a signer).
- The cost: wrong answers on known sentences rise from 9 to 22 and from 14 to 21. That is about 0.5% of answers shown, under the 1% target. Per signer the worst is 1.6% (signer 4, seed 1) and 1.4% (signer 11). Both are in fold 2, the hardest fold.
- **Much steadier between seeds.** The rule is always the same kind. Added over the 6 test signers, the seed-to-seed change in correct answers falls from 130 to 69, and in "no match" from 127 to 70. The change in the simulated missing-sentence rate falls from up to 30 points to under 1 point.
- Signer 7, the case that started this: current 659 then 610 correct and 38 then 85 "no match". New: 685 then 677 correct and 11 then 16 "no match". Wrong answers: 1 then 3 now, 2 then 5 with the new rule.

## 1. What the current rule does, and why it jumps

- The code (`sentence_matching.calibrate_rejection_thresholds`) tries 25 x 25 settings of two cutoffs: per-frame score and the gap to the second sentence. It keeps the best balance of "accept right answers" and "reject wrong answers" on the validation clips.
- Only known sentences are used. The "reject" side is just the few wrong answers on validation: 5 to 11 clips in folds 0 and 1, 40 to 44 in fold 2. So a handful of clips decide the rule.
- I rebuilt every saved decision from fresh scores (8,333 clips per seed). Every clip gives the same best sentence and the same words. The 7 clips per seed that are too long failed in the saved run too. All test decisions match. The rebuilt calibration gives the same rule as the saved one for all 6 runs.

| Fold | Seed 1 rule (wrong clips that set it) | Seed 2 rule (wrong clips that set it) |
| --- | --- | --- |
| 0 | per-frame >= -0.041 (11) | gap >= 10.4 (5) |
| 1 | gap >= 10.3 (6) | per-frame >= -0.00067 (5) |
| 2 | per-frame >= -0.0015 (44) | gap >= 15 (40) |

The rule type flips in all 3 folds. When I resample the validation clips, the current method changes rule type 27% of the time.

Current rule, test signers, matcher off (correct / wrong / no match / simulated missing-sentence rate):

| Fold | Signer | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| 0 | 9 | 792 / 1 / 7 / 0.1% | 795 / 0 / 5 / 30.0% |
| 0 | 12 | 640 / 1 / 9 / 0.2% | 626 / 3 / 21 / 26.2% |
| 1 | 5 | 649 / 0 / 32 / 28.6% | 649 / 0 / 32 / 0.0% |
| 1 | 7 | 659 / 1 / 38 / 23.6% | 610 / 3 / 85 / 0.4% |
| 2 | 4 | 583 / 5 / 66 / 0.8% | 594 / 5 / 55 / 19.0% |
| 2 | 11 | 504 / 1 / 148 / 0.2% | 557 / 3 / 93 / 14.2% |

The gap rule lets missing sentences through: when a sentence is missing from the list, the next two sentences can still be far apart.

## 2. How the new rule was chosen (validation signers only)

- **Simulated missing sentences.** For each validation clip, I took its own sentence out of the list and asked what the app would show. This adds about 1,400 "should say no match" examples per fold, instead of 5 to 44. Caveat: the model was trained on all 65 sentences, so this is a hopeful stand-in for truly new ones.
- **Designs tried (20):** per-frame only, gap only, both, and each with a "greedy words must match" check. Each was tuned three ways: best balance, or the most correct answers with the simulated missing-sentence rate capped at 2%, 5% or 10%.
- **Test of each design, still on validation:** inside each fold, tune on one validation signer and score on the other. I also resampled the validation clips 50 times to see whether the rule type changes. I wrote the pass rules down and committed them before running this (`configs/stable_reject_selection_rule.json`): at most 1% wrong among answers shown, at most 5% simulated missing-sentence rate, rule type changes at most 10% of the time, then the most correct answers, preferring fewer signals.
- **Outcome on the held-out validation signer:**

| Design | Correct | Wrong among shown | Simulated missing-sentence rate | Rule type changes |
| --- | --- | --- | --- | --- |
| current | 90.4% | 0.16% | 21.7% | 27% |
| **per-frame, balance with missing sentences (chosen)** | **97.3%** | **0.92%** | **3.6%** | **0%** |
| per-frame + gap, missing <= 2% | 97.3% | 0.91% | 3.6% | 8% |
| per-frame, missing <= 5% | 97.9% | 1.19% (fails) | 9.4% (fails) | 0% |
| gap only, missing <= 5% | 74.5% | 0.0% | 4.8% | 0% |
| per-frame + words check, balance | 97.2% | 0.78% | 3.2% | 12% (fails) |

- These are totals over all held-out validation signers. One signer is much worse: **held-out validation signer 10 (fold 2) reached a 16.07% simulated missing-sentence rate and 5.09% wrong among shown in seed 2** (11.59% and 5.02% in seed 1). Signer 10 is a known hard signer.
- The choice was frozen in `configs/stable_reject_choice.json` and committed before any test clip was scored with it.
- **Validation-only boundary, now checkable:** `select` drops test clips as it reads the score files, before any signal is built, and opens no test metrics, distances or templates. Running `select` on score files that hold only validation clips gives a byte-identical `select.json`, and the same 6 cutoffs as before.

Cutoffs chosen per fold (per-frame score):

| Fold | Seed 1 | Seed 2 |
| --- | --- | --- |
| 0 | -0.079 | -0.071 |
| 1 | -0.061 | -0.043 |
| 2 | -0.022 | -0.043 |

The numbers differ because each seed's model has its own score scale. What matters for the user is steady: "no match" on test was 105 and 107.

## 3. New rule, test signers per signer

Matcher off. Correct / wrong / no match / simulated missing-sentence rate:

| Fold | Signer | Clips | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| 0 | 9 | 800 | 796 / 1 / 3 / 0.1% | 795 / 0 / 5 / 0.0% |
| 0 | 12 | 650 | 645 / 1 / 4 / 1.5% | 634 / 4 / 12 / 0.9% |
| 1 | 5 | 681 | 679 / 0 / 2 / 0.4% | 670 / 0 / 11 / 0.0% |
| 1 | 7 | 698 | 685 / 2 / 11 / 0.3% | 677 / 5 / 16 / 0.7% |
| 2 | 4 | 654 | 629 / 10 / 15 / 1.5% | 623 / 4 / 27 / 0.6% |
| 2 | 11 | 653 | 575 / 8 / 70 / 1.7% | 609 / 8 / 36 / 1.7% |

## 4. Model word error rate (separate, unchanged)

This work changes only when the app says "no match". The model's words are the same (checked clip by clip). Test WER, greedy: seed 1 folds 0, 1, 2: 1.12%, 1.29%, 4.61%. Seed 2: 1.62%, 1.58%, 4.09%.

## Limits

- The main numbers are with the hand-shape matcher off. With it on (seed 2), wrong answers rise from 21 to 25 and the simulated missing-sentence rate from 0.6% to 4.9%.
- The missing-sentence test is a simulation: every clip is one of the 65 trained sentences.
- Held-out validation signer 10 is the weak spot (up to 16.07% simulated missing-sentence rate, 5.09% wrong among shown).
- Fold 2 still has the most wrong answers (signer 4, seed 1: 10 wrong of 639 shown).

## Files

- Scripts: `scripts/score_bank_sentences.py` (scores all 65 sentences per clip, CPU), `scripts/stable_rejection.py` (`check`, `select`, `report`).
- VM outputs: `~/stable-reject/scores/*.jsonl` (per-clip scores), `~/stable-reject/out/{check,select,report}.json`, `report_table.md`.
- Hand distances for the matcher rows: `scripts/hand_distances.py`, VM `~/stable-reject/scores/seed2_fold*_distances.jsonl` (they match the saved top-5 distances for every clip). The current rule with the matcher matches the saved seed 2 results.
- Rule files for the app, one per fold and seed: `~/stable-reject/out/rejection_calibration_stable_seed{1,2}_fold{0,1,2}.json`. They say `"use_with_bank_matcher": false`. Use them like this:
  `python scripts/run_inference.py --checkpoint best.pt --pose-file CLIP.npy --calibration-file FILE --bank-matcher-templates none`
- The demo (`scripts/run_demo.py --calibration-file FILE`) now turns the matcher off by itself for these files. It also has `--bank-matcher-templates auto|PATH|none`. `run_inference.py` with the default `auto` does the same. Small test: `tests/mvs/test_stable_reject_matcher.py`, 3 passed on the VM.
- To use this in the normal evaluation, `calibrate_rejection_thresholds` needs the "sentence taken out" signals for each validation clip. That code change is not made yet.
