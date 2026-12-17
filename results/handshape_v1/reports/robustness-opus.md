# RaabtaAI-PSL v2: how well does it generalise? (CPU checks, no new data, no training)

Date: 2026-12-16. Models: the saved v2 best.pt of folds 0, 1, 2. Each fold's model is tested only on its own test signers (4, 5, 7, 9, 11, 12).
Code: branch `helm/robustness`, commit `1f9d247` (made from `helm/bank-matcher` 8a7723a), worktree `/tmp/raabta-robust`. Not pushed.

## Result first

1. **Normal camera changes are fine.** Small shifts, zoom out, 5 degree tilt and light point noise change WER by less than 1 point.
2. **Three things break the model.**
   - **Left-handed signers (mirror): WER 91%.** The app also shows a wrong sentence for 29% of clips. Training never mirrors clips.
   - **Shaky body points: WER 15% to 39%** at a noise of 3% of the shoulder width. The shake on the shoulders and body is the cause, not on the hands. A simple 5-frame smoothing filter brings it back to 15%.
   - **Lower frame rate: WER 15% to 20% (half the frames) and 32% (a third).** This matches signer 1, whose clips are half as long.
3. **Bank + matcher stays the most accurate output in almost every case.** One exception: when the right hand is missing for part of the clip, the matcher is worse than the bank sentence alone (16.9% vs 14.6% at 25%; 22.4% vs 17.2% at 50%). The matcher only looks at the right hand.
4. **Sentences not in the list (open-set proxy).**
   - Without the matcher, the app says "no match" for 96.9% of such clips. It shows a wrong sentence for only 3.1%.
   - With the matcher, it shows a wrong sentence for 19.3%. The matcher accepts a close hand shape even when the right sentence is not in the list.
   - Cost on normal in-list clips: without the matcher 28.9% get "no match"; with the matcher 18.9%.
   - The model was trained on these sentences, so this is an optimistic proxy (see Check 2).

## Check 1: stress test

### Setup
- 780 test clips: 2 random takes for each of the 6 test signers and 65 sentences (seed 0). The same clips are used for every condition. 260 clips per fold.
- Each change goes on the raw pose file (1662 values per frame) **before** any processing. Then the clip goes through the checkpoint's own evaluation path: read, quality tier, normalisation, rest trimming, resampling, length rule, features, model, sentence bank, the fold's no-match rule from validation, and the bank matcher with the fold's saved, validation-tuned templates.
- Check: on 30 clips, the clean run gave exactly the saved predictions (same words, same top 5 sentences, same accept or reject decision).
- WER is the mean over the 6 signers, the same way as `reproduce_bank_matcher.py`. On this sample the clean WER is 14.9 / 11.1 / 8.8. On the full test set it is 14.5 / 11.4 / 8.9. So the sample is representative.
- Camera crop rule after a move: a hand with fewer than half of its points inside the frame is dropped, like MediaPipe would. A body point outside the frame gets visibility 0. The files have no frame size, so moves are in the same 0 to 1 frame units the pipeline uses.
- Jitter is new random noise in every frame, as a share of the clip's shoulder width (training adds 0.005). This is a worst case: real tracking noise is smoother from frame to frame.

### Results (WER %, change from clean in brackets; app columns are % of clips)
| Change | Strength | Model words | Bank sentence | Bank + matcher | App: correct / wrong / no match |
| --- | --- | --- | --- | --- | --- |
| none | clean | 14.9 | 11.1 | 8.8 | 77.2 / 3.5 / 19.4 |
| shift | right 0.1 of frame | 15.4 (+0.6) | 11.7 (+0.6) | 9.3 (+0.5) | 77.3 / 3.6 / 19.1 |
| shift | right 0.2 of frame | 16.4 (+1.5) | 12.2 (+1.1) | 9.6 (+0.9) | 75.9 / 4.0 / 20.1 |
| shift | right 0.3 of frame | 65.4 (+50.5) | 63.9 (+52.8) | 59.5 (+50.7) | 30.0 / 2.1 / 67.9 |
| shift | down 0.15 of frame | 22.6 (+7.7) | 18.2 (+7.1) | 14.9 (+6.2) | 67.7 / 5.8 / 26.5 |
| zoom | out x0.6 | 14.9 (+0.0) | 11.1 (+0.0) | 8.8 (+0.0) | 77.2 / 3.5 / 19.4 |
| zoom | out x0.8 | 14.9 (0.0) | 11.3 (+0.2) | 8.7 (-0.1) | 77.3 / 3.5 / 19.2 |
| zoom | in x1.2 | 18.5 (+3.6) | 14.4 (+3.3) | 10.7 (+1.9) | 75.5 / 3.3 / 21.2 |
| zoom | in x1.4 | 22.1 (+7.2) | 18.0 (+6.9) | 13.8 (+5.1) | 69.2 / 5.4 / 25.4 |
| rotation | 5 degrees | 15.3 (+0.4) | 11.9 (+0.8) | 9.4 (+0.6) | 76.2 / 4.0 / 19.9 |
| rotation | 10 degrees | 17.4 (+2.6) | 13.6 (+2.5) | 10.8 (+2.1) | 72.9 / 4.1 / 22.9 |
| rotation | 15 degrees | 25.0 (+10.1) | 21.7 (+10.6) | 15.8 (+7.1) | 69.0 / 5.6 / 25.4 |
| frame rate | keep 1 of 2 | 19.7 (+4.8) | 15.6 (+4.5) | 11.5 (+2.8) | 71.8 / 4.9 / 23.3 |
| frame rate | keep 1 of 3 | 31.6 (+16.7) | 28.9 (+17.8) | 20.8 (+12.0) | 56.7 / 7.1 / 36.3 |
| jitter | 0.01 shoulder | 14.8 (-0.1) | 11.1 (+0.0) | 8.6 (-0.1) | 77.8 / 3.3 / 18.8 |
| jitter | 0.03 shoulder | 39.3 (+24.4) | 36.2 (+25.1) | 32.6 (+23.8) | 54.1 / 7.7 / 38.2 |
| jitter | 0.06 shoulder | 74.7 (+59.8) | 73.3 (+62.2) | 63.2 (+54.4) | 25.6 / 6.2 / 68.2 |
| hand missing | right, 25% of frames | 18.2 (+3.3) | 14.6 (+3.5) | **16.9 (+8.1)** | 65.5 / 6.9 / 27.6 |
| hand missing | right, 50% of frames | 20.5 (+5.6) | 17.2 (+6.1) | **22.4 (+13.7)** | 56.0 / 7.3 / 36.7 |
| hand missing | left, 50% of frames | 16.5 (+1.6) | 12.5 (+1.4) | 9.7 (+1.0) | 75.4 / 3.3 / 21.3 |
| mirror | left-handed signer | 91.2 (+76.4) | 91.5 (+80.4) | 89.4 (+80.6) | 6.5 / **28.7** / 64.7 |

### What explains the big jumps
- **Shift right 0.3:** the signers fill much of the frame (shoulder width is about 0.42 of the frame width). At 0.3 one shoulder leaves the frame. 448 of 780 clips then lose the body scale. The app rejects those clips ("no match" 68%), so it fails safely. At 0.1 and 0.2 nothing breaks.
- **Zoom out does nothing.** Normalisation divides by shoulder width, so a smaller person looks the same. A real camera further away would also give noisier points; that is not simulated here (see jitter).
- **Zoom in and shift down** push hands and hips out of the bottom of the frame. WER rises by 6 to 8 points.
- **Rotation:** training rotates by up to 5 degrees. 10 degrees costs 2.6 points, 15 degrees costs 10.
- **Frame rate:** the pose files have no frame rate, so the pipeline cannot resample to 20 fps. A phone at 15 fps vs 30 fps would hit this directly.
- **Mirror:** 102 of 780 mirrored clips have no right hand at all, so the matcher has nothing to compare. The model itself fails too (91% WER).

### Jitter follow-up (390 clips, 1 take per signer and sentence, same seed)
| Change | Model words | Bank sentence | Bank + matcher | App: correct / wrong / no match |
| --- | --- | --- | --- | --- |
| clean | 13.6 | 9.8 | 9.1 | 79.2 / 3.6 / 17.2 |
| jitter 0.03 everywhere | 38.7 (+25.1) | 36.9 (+27.1) | 30.9 (+21.9) | 57.7 / 9.2 / 33.1 |
| jitter 0.03 hands only | 13.9 (+0.3) | 10.6 (+0.8) | 9.0 (-0.1) | 77.9 / 3.1 / 19.0 |
| jitter 0.03 body and face | 37.5 (+23.9) | 34.2 (+24.4) | 29.6 (+20.5) | 58.5 / 6.2 / 35.4 |
| jitter 0.03 body only | 31.4 (+17.8) | 27.5 (+17.7) | 23.4 (+14.3) | 61.8 / 5.4 / 32.8 |
| jitter 0.03 face only | 19.3 (+5.6) | 17.6 (+7.8) | 12.4 (+3.3) | 74.1 / 4.1 / 21.8 |
| 5-frame filter, no jitter | 13.7 (+0.1) | 11.4 (+1.6) | 8.6 (-0.5) | 79.7 / 3.3 / 16.9 |
| jitter 0.03, then 5-frame filter | 15.2 (+1.6) | 11.5 (+1.8) | 8.2 (-0.9) | 78.2 / 3.1 / 18.7 |

- Noise on the hands does almost nothing. Noise on the body points does the most harm, and face points add some.
- A likely reason (not proven): every frame is centred on that frame's shoulder midpoint. A shaky shoulder then shakes the whole skeleton, hands included.
- The hard signers suffer most: at jitter 0.03, signer 7 goes from 29% to 80% and signer 9 from 20% to 73%. Signers 4 and 12 go from 10% to 23% and from 5% to 16%.
- A 5-frame smoothing filter in the app costs nothing on clean clips and removes almost all of the damage.

## Check 2: sentence not in the list (open-set proxy)

### Setup
- I ran one clean CPU pass over all 4,136 test clips of the 3 folds and saved the model's score for all 65 sentences. The saved predictions keep only the top 5 sentences and 2 scores, and that is not enough to rebuild the gap to the next sentence.
- For each of the 65 sentences in turn: take it out of the list, rebuild the app's answer for every clip, and keep each fold's validation-tuned thresholds unchanged. That means the model's no-match rule (minimum score per frame and minimum gap to the next sentence) and the matcher's hand-distance rule.
- Check: with the full list, the rebuilt answers equal the app's answers on all 4,136 clips (0 mismatches).
- **This is optimistic.** The model was trained on every one of these sentences. Its signs are familiar, so the clips still look much like the removed sentence. A really new sentence may contain signs the model has never seen.

### Results
| Clips | Rule | Correct shown | Wrong sentence shown | "No match" |
| --- | --- | --- | --- | --- |
| clips of the removed sentence (4,136) | model no-match rule only | - | **3.1%** | **96.9%** |
| clips of the removed sentence (4,136) | with bank matcher | - | **19.3%** | 80.7% |
| in-list clips, full list (4,136) | model no-match rule only | 68.9% | 2.3% | 28.9% |
| in-list clips, full list (4,136) | with bank matcher | 77.5% | 3.6% | 18.9% |
| in-list clips, one sentence removed (65 x 4,072) | model rule / with matcher | 68.9% / 77.6% | 2.2% / 3.6% | 28.8% / 18.9% |

- Spread over the 65 removed sentences ("no match" share of their clips): model rule min 69.8%, median 98.4%, max 100%. With the matcher: min 40.0%, median 83.1%, max 100%. With the matcher, 20 of 65 sentences get a wrong sentence for 25% or more of their clips.
- Worst with the matcher (wrong shown): sentence 26 "شاید کل بارش" 60% (model rule 1.5%); 21 "میں ضرورت شاپنگ جا" 46% (model rule 30%); 6 "میں اشارہ_زبان سیکھ" 44% (model rule 0%); 30 "میں بیمار" 38%.
- So the matcher buys about 9 more correct answers per 100 in-list clips, but it shows a wrong sentence for about 16 more of every 100 clips of an unknown sentence. A fix: only let the matcher decide when the model's best score per frame is still high, or require the matcher's pick to be the model's top 1 or 2.

Trade-off with a stricter score gap (model rule only; descriptive, measured on test, not tuned):
| Extra gap | Unknown: wrong shown | In-list: correct / wrong / no match |
| --- | --- | --- |
| 0 (as tuned) | 3.1% | 68.9 / 2.3 / 28.9 |
| +5 | 2.3% | 63.1 / 1.6 / 35.4 |
| +10 | 1.4% | 58.3 / 0.8 / 40.9 |
| +20 | 0.5% | 41.7 / 0.2 / 58.1 |

## Limits
- Simulations on poses, not new video. Real phone effects (blur, light, a different MediaPipe version) can only be tested with new recordings.
- 6 test signers; stress results use a 780-clip sample (130 per signer).
- The mirror test assumes a left-handed signer signs an exact mirror image. That is a good proxy, but not checked with a real left-handed signer.
- The frame size is unknown, so rotation is in the pipeline's square 0 to 1 units.

## Commands
All heavy steps ran on the VM (`/home/ubuntu/raabta-robust`, Python 3.12 venv with CPU torch 2.16, one worker, one thread). CPU time: about 64 minutes (stress 44 min, clean pass 11 min, open set 14 s, follow-ups 9 min).
```
# Check 1, main stress test (780 clips x 21 conditions)
python scripts/stress_test_checkpoints.py run --runs-root /home/ubuntu/data/raabta-v2 --templates-root bank_matcher_templates \
  --pose-root /home/ubuntu/data/raabta-psl --manifest psl_previous.jsonl --sentence-bank psl_sentence_bank.jsonl \
  --workers 1 --threads 1 --output stress --takes-per-sentence 2
python scripts/stress_test_checkpoints.py summarise --sentence-bank psl_sentence_bank.jsonl --output stress
# jitter follow-ups (390 clips)
python scripts/stress_test_checkpoints.py run ... --output follow --takes-per-sentence 1 \
  --conditions clean,jitter_0.03,jitter_hands_0.03,jitter_body_face_0.03,smooth_only,jitter_0.03_smoothed
python scripts/stress_test_checkpoints.py run ... --output follow2 --takes-per-sentence 1 --conditions clean,jitter_body_0.03,jitter_face_0.03
# Check 2: clean pass over all test clips, then leave one sentence out
python scripts/stress_test_checkpoints.py run ... --output clean_all --conditions clean --all-test-clips
python scripts/open_set_check.py --records clean_all --runs-root /home/ubuntu/data/raabta-v2 \
  --templates-root bank_matcher_templates --sentence-bank psl_sentence_bank.jsonl --output open_set.json
```
- Inputs: v2 checkpoints and evaluation outputs in `/home/ubuntu/data/raabta-v2` (same files as `/tmp/raabta-bank-data`, md5 checked), templates from `/tmp/raabta-bank-data/bank_matcher_templates`, manifest and bank from `/tmp/raabta-pack-code`.
- Outputs on the VM: `/home/ubuntu/raabta-robust/{stress,follow,follow2,clean_all}/` (per-clip records and `summary.json`), `open_set.json`, logs `run_all.log`, `run_follow.log`, `run_follow2.log`.
- New files (commit `1f9d247`): `src/raabta_mvs/pose_perturbations.py`, `scripts/stress_test_checkpoints.py`, `scripts/open_set_check.py`, `tests/mvs/test_pose_perturbations.py`.
