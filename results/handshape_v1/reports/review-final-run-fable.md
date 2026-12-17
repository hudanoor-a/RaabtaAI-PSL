# Review of the planned final run (a0 versus a2, full size)

Date: 16 December 2026. No code changed. CPU only. Code read: `/tmp/raabta-v3`, branch `helm/accuracy-v3`, commit 454e8d9.

## Verdict

**Go. It is the right next run. Keep a0. Fix four small settings first (section 1). Write the rule in section 3 into the repo before the start.**

- I found no sign of a leak and no sign of a broken a0 in the logs.
- The small a0 is under-trained, so the 50-point gap is not the real gain.
- There is better evidence than that gap. The small a2 (half the clips, 30 epochs) already beats the full v2 on the same four signers: 10.2% against 16.3%. That comparison does not depend on the small a0 at all.
- One warning sign: control signer 2 was worse in the small a2 (10.4%) than in the full v2 (7.8%). Watch signer 2.

## 1. Is this the right run?

Yes. Keep both arms, three folds, one seed.

**Cost.** One full fold took 55 to 59 s per epoch in v2. a2 was about 12% slower per epoch in the small tests.

| Length | a0 per fold | a2 per fold | Six runs, counted per GPU | Kaggle quota (two folds share a T4 x2 session) |
| --- | --- | --- | --- | --- |
| 150 epochs, no early stop | about 2.4 h | about 2.7 h | about 15 h | about 8 h |
| 100 epochs | about 1.6 h | about 1.8 h | about 10 h | about 5.5 h |

These are estimates from the v2 timing. a2 learns fast, so its early stop will likely end it well before 150.
If the limit is 10 hours of Kaggle quota, the plan fits as written. If the limit is 10 hours counted per GPU, cap both arms at 100 epochs with patience 30.

**Why keep a0 and not reuse v2.**
- v2 stopped at 80 epochs and its best epochs were at the very end. It was still improving. A longer a2 against a shorter v2 would mix two changes.
- The new a0 on the new code is the only proof that a0 is not broken on this branch. It should land near v2 (15.1% mean).
- v2 then becomes a free second control. The gap between the new a0 and v2 shows how much a score moves with no real change.

**Why not the other options.**
- Part tokens: no. The claim is about hand shape. The a1 plus a2 small test is not finished. Add part tokens later only if that test beats a2 alone on both mini sets by more than the gap between seeds.
- Two seeds: no. It doubles the cost. v2 already gives a rough second baseline. Two seeds belong in the frozen final run.
- Skip a0: no, see above.

**Four settings to fix before the start.**
1. Turn off the sealed test log. Both configs have `training.sealed_test_monitoring: true`, which scores test signers every 5 epochs. The plan says test is scored once. Add the override `training.sealed_test_monitoring=false`.
2. Give each arm its own output folder. `scripts/run_psl_fold.py` names both arms `PSL_STJA_FOLD<n>`. In one folder they would overwrite each other.
3. Pass the fixed verified sentence bank file. Without it the bank is built from training and validation labels.
4. Same commit, same seed, same epoch cap and same patience for both arms. Fresh start only. If a session dies, start that fold again from zero and log it.

**Know this about the recipe.** The small tests used a fixed cosine schedule, averaged weights and the last epoch. The full a0 and a2 configs use the v2 recipe: plateau schedule, no averaged weights, best epoch by validation. So the full run tests the same idea under a different training recipe. That is fine, because it matches v2. Best-epoch picking flatters the validation signers by about 1 to 1.7 points (measured in v1). It does not touch the test signers. Signers 4, 5, 11 and 12 are all test signers, so their numbers are clean of that.

## 2. Bug or leak signs in the small-test logs

**None found.** What I checked:

- Every log prints the signer lists as "checked disjoint". Test signers were never loaded. Clip counts match between a0 and a2 (2,395 and 1,360 in mini_a; 2,334 and 1,474 in mini_b).
- a2 is not "too good". It still has 9% to 11% errors, and only 68% to 71% of clips come out fully right word for word. A label leak normally gives near zero.
- a2 validation loss (0.34 and 0.25) sits beside its training loss (0.29). So it truly works on unseen signers. It did not memorise the training signers.
- The hand-shape numbers come from the clip alone: the hand relative to its wrist, scaled by that clip's own median palm length. No labels, no other clips, no signer identity (`feature_extraction.py:226-252`). Augmentation runs before the features are built, so both arms see the same augmented poses (`dataset.py:150-157`).
- The a0 is slow, not broken. Its loss falls every epoch (3.7 to 1.56) and was still falling when the schedule ran out. Raw and averaged weights agree (61.9% and 62.1%). It had about 4,500 training steps. The full v2 had over 20,000 at its best epoch.
- Both a2 runs end at training loss 0.2890. I compared all epochs. The other epochs differ (0.2858 against 0.3043 at epoch 28). It is a coincidence.

**What the logs do tell us.**

| Signer | Small a2 (half data, 30 epochs, last epoch) | Full v2 (best epoch) | Change |
| --- | --- | --- | --- |
| 1 (hard) | 16.9% | 31.8% | -14.9 |
| 8 (hard) | 8.1% | 18.1% | -10.0 |
| 6 (control) | 5.2% | 7.5% | -2.3 |
| 2 (control) | 10.4% | 7.8% | +2.6 |
| Mean | 10.2% | 16.3% | -6.1 |

- The gain is on the hard signers. The controls are mixed. This fits stage 0, where the hand-shape matcher beat the model on signers 8 and 9.
- Signer 1 is a surprise. In stage 0 hand shape did not help signer 1. Here it halves the error. Check signer 1 again at full size before believing it.
- One seed only so far. The seed 2 runs were at epoch 4 when I read them.

**Still open (not visible in logs).** A copy of the same recording filed under two signers would help both arms, so it cannot explain the gap. The Astra audit should still confirm it.

## 3. The decision rule (write this down before the run)

**Fixed before the run. No change to numbers, length or measure after any result is seen.**

Measure: word error rate from the model's own words (greedy), all clips, per signer. Each signer counts equally. Best epoch by validation. Test scored once. "Gain" means a0 minus a2 from this run, same fold, same commit.

**Step 0. The run is valid only if:**
- The new a0 mean over 12 signers is 17.1% or lower (v2 was 15.1%). If it is higher, a0 is broken on this branch. Stop and fix. Draw no conclusion.
- All six runs finish with no restart from a saved state.

**Step 1. Hand shape is a real gain only if ALL of these hold:**

| # | Check | Pass mark |
| --- | --- | --- |
| A | Mean of all 12 signers | a2 lower than the new a0 by 3.0 points or more, AND a2 at 12.1% or lower (3 points under v2) |
| B | Mean of the 6 test signers (9, 12, 5, 7, 4, 11) | a2 lower by 2.0 points or more |
| C | Breadth | At least 9 of 12 signers lower in a2. No signer worse by more than 2.0 points |
| D | Control signers 6 and 2 | Their mean is lower by 1.0 point or more. Neither is worse by more than 0.5 points |
| E | Least-touched signers 4, 5, 11, 12 | Their mean is lower by 2.0 points or more (v2 mean was 9.7%). At least 3 of the 4 are lower. None is worse by more than 1.0 point |
| F | Not chance | Resample clips in signer and sentence groups, 2,000 times, a0 and a2 paired. The 95% range of the 12-signer gain stays above zero. Same for the four least-touched signers as a group |
| G | Bigger than run-to-run movement | The 12-signer gain is at least twice the gap between the new a0 and v2 |

**Step 2. What each result means:**
- **All pass:** hand shape is a real gain. It goes into the frozen recipe.
- **A passes but D or E fails:** it helps the hard signers and is not shown to help in general. Under the owner's fairness rule it does not go into the recipe. Report it as an honest partial result.
- **A fails with a gain of 1.0 to 3.0 points:** not proven. Do not tune and rerun. It may come back only in the 12-group leave-one-signer-out run, as a fixed setting.
- **Gain under 1.0 point, or the 95% range includes zero:** no gain. The small-test result was only faster learning. Drop it.

**Always report, pass or fail:**
- All 12 signers side by side: v2, new a0, a2.
- Signers 4, 5, 11, 12 on their own line. Note that the wrong-label clean-up used signers 11 and 12, so "least-touched" is not "untouched".
- Verified-only clips as a second line. The rule uses all clips.
- The sentence-bank and matcher number on its own line. It does not count for this rule.
- The best epoch and the learning rate at that epoch for each run. If a0 is still at its best in the last 5 epochs, say that a0 may be under-trained.
- One seed. All 12 signers were seen during design. Only new recorded signers give a fully fair number.
