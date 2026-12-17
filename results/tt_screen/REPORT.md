# Scoring-time fixes for the hand-shape model (a2): which ones the app should turn on

Date: 2026-12-17. CPU only. No model was trained. Bank matcher off everywhere.
Code: branch `helm/tt-screen` (from `helm/full-handshape`, model code 4d1fddd), worktree `/tmp/raabta-screen`. Local commits only, nothing pushed.
Models: the 6 saved a2 checkpoints (3 folds x 2 seeds).

## Result first

**Turn on two fixes. Both passed on validation and then on test:**
1. **Frame fill.** When the camera gives fewer frames than the training clips (the app knows this from the video timing), fill the missing frames by straight-line blending back to the normal rate. It does nothing when no frames are missing.
2. **Shoulder leveling, per frame.** Turn each frame so the line between the shoulders is flat, then score.

**No smoothing option passed.** Unlike the older v2 model, a2 barely suffers from shaky points: 3% jitter costs it about 1 point of word error. Body-and-face smoothing wins back only 0.3 points; the rule needs 0.5. Smoothing all points helps with jitter, but it hurts on dropped frames and tilt, and it pushes wrong answers above 1%.

**Main table, test signers (scored once with the frozen choice).** Word error %, mean of the 6 test signers, then of the 2 seeds:

| Input | Plain a2 | With frame fill + leveling |
| --- | --- | --- |
| Clean clips (all 4,136 per seed) | 2.40 | 2.42 |
| Every 2nd frame dropped | 3.23 | 2.66 |
| 2 of every 3 frames dropped | 7.33 | 2.77 |
| Tilted 10 degrees (right / left) | 3.49 / 3.21 | 2.61 / 2.59 |
| Tilted 15 degrees (right / left) | 4.88 / 4.69 | 2.63 / 2.59 |
| 3% jitter on all points (regression check) | 3.24 | 3.36 |

The stressed rows use a fixed sample: 2 takes per signer and sentence, 780 clips per seed, with the same noise draws for both columns.

**What the app shows, test signers, clean clips** (stable no-match rule, cutoff fitted on validation for each fold and seed; counts over 4,136 clips per seed):

| | Correct shown | Wrong shown | No match |
| --- | --- | --- | --- |
| Plain, seed 1 / seed 2 | 4,009 / 4,008 | 22 / 21 | 105 / 107 |
| Fixes on, seed 1 / seed 2 | 4,007 / 4,010 | 24 / 20 | 105 / 106 |

On stressed copies the app gains a lot. With 2 of 3 frames dropped, correct answers go from 82% and 85% of clips to 96% in both seeds. At 15 degrees of tilt they go from about 94% to about 96-97%. Wrong answers do not rise by more than 0.1 point anywhere.

**Frozen choice** (`configs/tt_screen_choice.json`, commit 41af2b9; it was committed before any test clip was scored):
- winner: `fill+level_frame`. Fill runs first, only when frames are missing. Then every frame is turned so its shoulders are level.
- no-match cutoffs (per-frame score), fitted on clean validation clips with the fixes on:

| Fold | Seed 1 | Seed 2 |
| --- | --- | --- |
| 0 | -0.0632 | -0.0684 |
| 1 | -0.0610 | -0.0431 |
| 2 | -0.0299 | -0.0415 |

  Plain's refitted cutoffs equal the current rule files exactly.

## How the choice was made

The rule was replaced once during the work, by the coordinator after an independent check. The first version (commit b59d0c9) was never applied. The rule actually used is `configs/tt_screen_selection_rule.json` (commit 7775f0a). It was written and committed before any result was read. In short:
- Compare each option with plain a2 on identical clips. Average word error over signers, then over seeds. A failed clip counts as all words wrong.
- On clean clips: the mean may rise at most 0.30 points (0.50 in one seed, 1.0 for one signer).
- On its own stress: the option must win back at least max(0.5, a quarter of the damage), and do better in both seeds. Smoothing must also stay within 3 points of its own clean score.
- No stress level and no unrelated stress may get worse by more than 0.50 points.
- App: one no-match cutoff per option, fold and seed, fitted on clean validation clips with the missing-sentence simulation. On validation the cutoff is fitted on one signer and scored on the other, then the other way round. On clean clips: at most 1% wrong among answers shown, at most 5% of missing-sentence clips shown, and at most 0.5 points fewer correct answers. Under stress: at most 0.5 points more wrong answers and at most 0.5 points fewer correct ones.
- Pick the best option in each family. If two families have a winner, check them together once on validation. Then test only that winner, once. If it failed, the app would stay with plain.

### Validation signers (1, 6, 2, 8, 3, 10), word error %

| Option | Clean (all 8,394 runs) | Its stress: plain -> option | Needed gain | Passed |
| --- | --- | --- | --- | --- |
| plain | 3.06 | - | - | - |
| smoothing, 3 frames, body + face, raw | 3.07 | jitter 4.31 -> 4.02 (gain 0.29) | 0.50 | no: gain too small |
| smoothing, 5 frames, body + face, raw | 3.07 | jitter 4.31 -> 4.00 (gain 0.31) | 0.50 | no: gain too small |
| smoothing, 5 frames, all points, raw | 3.18 | jitter 4.31 -> 3.60 (gain 0.71) | 0.50 | no: frame drop 1 of 3 worse by 1.39; app wrong among shown 1.10%; fewer correct answers on frame drops (up to 2.0 points) |
| smoothing, 5 frames, all points, after normalisation | 3.18 | jitter 4.31 -> 3.58 | 0.50 | no: same failures as raw |
| frame fill | 3.06 (no change) | frame drops 7.67 -> 3.52 | 1.07 | **yes** |
| leveling, one angle per clip (extra variant) | 3.03 | tilt 5.35 -> 3.33 | 0.50 | no: app wrong among shown 1.003% in seed 1 (limit 1%) |
| **leveling, per frame** | 3.04 | tilt 5.35 -> 3.32 | 0.50 | **yes** |
| **frame fill + leveling per frame** | 3.04 | drops 7.67 -> 3.48; tilt 5.35 -> 3.32 | 1.07 / 0.50 | **yes (winner)** |

Validation per signer, clean, plain -> winner (mean of seeds): s1 4.05 -> 3.92, s2 1.33 -> 1.33, s3 0.54 -> 0.49, s6 0.84 -> 0.82, s8 0.69 -> 0.75, s10 10.92 -> 10.92.

Validation app (cross-fitted cutoffs), clean, correct / wrong / no match: plain 4,066 / 37 / 94 and 4,105 / 39 / 53; winner 4,061 / 38 / 98 and 4,103 / 39 / 55 (seed 1 and seed 2, 4,197 clips each). Wrong among shown: 0.93% and 0.94%. Missing-sentence clips shown: 3.6% and 3.1%.

## Test check (once, frozen choice)

Every test check passed:
- Clean word error 2.40 -> 2.42 (seed 1 +0.02, seed 2 +0.02). Per signer, plain -> winner: s4 3.14 -> 3.02, s5 0.64 -> 0.73, s7 2.21 -> 2.29, s9 0.87 -> 0.84, s11 5.56 -> 5.71, s12 1.98 -> 1.91. The worst change is +0.15.
- Overall clean mean (12 signers) is 2.73 for both plain and the winner; test mean 2.42 vs the 2.40 baseline. Both are within 0.30.
- Packaged model (fold 1 seed 1, model-handshape-v1) on its own: s5 0.45 -> 0.56, s7 2.10 -> 2.14. Wrong among shown: s5 0%, s7 0.44%.
- Target gains on test: frame drops 5.28 -> 2.72 (needed 0.66), tilt 4.07 -> 2.61 (needed 0.50); better in both seeds.
- No stress got worse by more than 0.50 points. The largest change is jitter, +0.12.

## Other checks

- **Plain reproduces the saved results exactly.** On every validation and test clip of all 6 models (16,666 clip runs), it gives the same words, the same best sentence and the same quality tier, and the same 7 too-long clips fail. Scores differ by at most 0.0000009. Plain test app counts equal the stable no-match report exactly.
- **Kaggle equals the VM.** The validation stress scoring was moved to Kaggle CPU part-way through. On the 35,188 rows that both machines scored, words, best sentence, tier and failures all match. Scores differ by at most 0.0000015 (different torch version).
- **Mirror switch (main 1db6aad, `mirror_input`).** A clip flipped twice gives the original words, decision, sentence and top 5 in all 1,929 clips checked (100 per model plus every test clip of the packaged fold 1 seed 1). 0 mismatches. It stays off by default.

## Limits

- All stresses are simulated on pose files, not new video.
- The pose files carry no frame rate. In the app, frame fill needs the video timing to know frames are missing. Without it, fill must stay off.
- Leveling assumes both shoulders are seen. When a frame lacks them, it uses the clip's median angle. If a real signer leans on purpose, leveling removes that lean. It did not hurt any clean signer here (worst +0.15 points).
- The stressed results use 780 sampled clips per seed. Clean results use every clip.

## Files

- Scripts: `scripts/tt_screen.py` (scoring), `scripts/tt_screen_select.py` (`select` on validation, `test` once), `scripts/tt_screen_kaggle_kernel.py` and `scripts/tt_screen_make_kaggle_kernels.sh` (Kaggle CPU), `scripts/mirror_double_flip_check.py`. `scripts/stable_rejection.py` and `src/raabta_mvs/pose_perturbations.py` are copied unchanged from main and from helm/robustness.
- Rule and choice: `configs/tt_screen_selection_rule.json`, `configs/tt_screen_choice.json`, `configs/tt_screen_runs.json`.
- Results in the branch: `results/tt_screen/select_validation.json`, `results/tt_screen/test.json`, `results/tt_screen/mirror_check.json`.
- Records on the VM: `~/tt-screen/final/records_{validation,test}_*.jsonl`, `select.json`, `test.json`; Kaggle bundle `justletmehaveaname/raabta-tt-screen-bundle` (private), kernels `raabta-tt-val-stress-fold{0,1,2}` and `raabta-tt-test-fold{0,1,2}`.
- Commits on helm/tt-screen: b59d0c9 (first rule, never applied), 7775f0a (rule used), 41af2b9 (frozen choice), 71ca8bc (test kernel), b9a9311 (results).
