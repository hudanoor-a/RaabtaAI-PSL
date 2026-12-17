NO LEAK FOUND

I found no copied hand data or held-out clips in A2 training batches at commit `4d1fddd`. The gain looks plausible for this fixed set of 65 sentences.

- No two signers shared a nonempty hand or body frame after rounding to two decimal places.
- A nearest-neighbour classifier using right-hand motion identified 2,495 of 2,834 validation sentences (88.04%). Shuffled training labels gave 35 correct (1.24%). Logistic regression on both hands reached 95.87%.
- Training adds noise and hides hand segments. Validation turns these changes off. This can explain why validation loss falls below training loss.
- Both folds used new signers for validation and test. Every sentence already had at least 52 training examples in each fold. These scores do not measure new sentences or open translation.

I used the VM CPU, local raw poses, the full manifest and the saved run files. The files omit checkpoints, individual predictions and batch traces. I could check the loader and score totals locally. I could not replay the original GPU predictions or verify remote pose bytes.

## Raw data

I checked all 8,333 files and 1,495,226 frames in `~/data/raabta-psl`. All 8,333 source paths were unique. Source and output signer and sentence directories agreed. Every file name matched the manifest signer, sentence and take. Every gloss sequence matched the bank.

I hashed raw left and right hands separately (21 XYZ points each) and the full body (33 points with visibility). I repeated the checks on local XY coordinates. I used frame hashes and SHA-256 for whole clips. I skipped empty frames and all-empty clips for the part under test. I kept the time gaps in whole clips.

| Part | Nonempty frames | Empty clips | Shared frames at 0.01 | Shared clips at 0.01 |
|---|---:|---:|---:|---:|
| Left hand | 1,055,993 | 936 | 0 | 0 |
| Right hand | 1,325,776 | 1 | 0 | 0 |
| Body | 1,495,204 | 0 | 0 | 0 |

The counts held for raw and local data at full precision and at 0.001. Even at 0.1, no nonempty whole clip matched across signers. At that coarse step, many raw hand frames rounded to the same values. Local hand coordinates gave five left and one right frame match. All six paired different sentences. The right match paired signer 2, sentence 42 with signer 6, sentence 39. Their original local coordinates differed by up to 0.050 palm units.

### Motion across signers

For each hand I subtracted its wrist and divided by its median wrist-to-middle-knuckle distance. I kept the other 20 XY points. For the body I used the nose, shoulders, elbows, wrists and hips. I centred them on the shoulder midpoint and used median shoulder width. I dropped frames without a usable scale. The raw distance check used visible frames before trimming. The A2 feature check below used the actual preprocessing and masks.

I sampled one pair per signer pair and sentence, then changed the second sentence for the control. This gave 4,290 pairs per condition and body part, with seed 31. I measured root mean square error per coordinate at 32 evenly spaced times. Dynamic time warping (DTW) aligned the full valid sequences by least total squared error. I divided by path length and coordinate count before taking the square root.

| Median distance | Same sentence | Different sentence | Smallest same-sentence distance |
|---|---:|---:|---:|
| Right hand, frame by frame | 0.853 | 1.057 | 0.242 |
| Right hand, DTW | 0.499 | 0.698 | 0.164 |
| Body, frame by frame | 0.107 | 0.135 | 0.040 |
| Body, DTW | 0.080 | 0.105 | 0.033 |

Compare within rows because the units differ. Both the hand and the body moved more alike for the same sentence.

I also compared every usable same-sentence pair across signers at 32 times. The smallest frame and DTW distances were 0.168 and 0.151 for 489,205 hand pairs. For 489,326 body pairs they were 0.035 and 0.032.

The closest hand pair by 32-point DTW was `06_0030_07` and `09_0030_02`. Both had 131 frames. The source names give different recording dates. The right hand appeared in 70 versus 81 frames. Full DTW gave 0.138. Even the closest two visible frames differed by 0.047 palm units per coordinate.

The hand and body detectors also tracked the same right wrist. I compared 32 times with both wrists visible in each of 8,332 clips. The median cosine similarity after centring each XY path was 0.983. Substituting another signer's body path for the same sentence gave 0.662.

## Independent sentence check

I used only the retained training clips in each fold. The first classifier used raw right-hand XY in palm units. I averaged visible frames into 16 time bins. I chose the training clip with the lowest total squared DTW cost within four bins of the diagonal. This classifier never read body points, absolute position, frame count or metadata as features.

| Sentence accuracy | S1 (655) | S6 (705) | S2 (686) | S8 (788) | All (2,834) |
|---|---:|---:|---:|---:|---:|
| Right hand, DTW neighbour | 79.85% | 90.64% | 89.94% | 90.86% | 88.04% |
| A2 hands, cosine neighbour | 78.02% | 90.21% | 91.84% | 92.39% | 88.39% |
| A2 hands, logistic regression | 89.01% | 98.16% | 98.69% | 97.08% | 95.87% |
| Hand presence only, cosine neighbour | 5.65% | 15.89% | 8.60% | 23.60% | 13.90% |
| Raw length only | 1.53% | 3.69% | 5.25% | 5.96% | 4.20% |
| Prepared length only | 1.68% | 5.39% | 5.54% | 2.28% | 3.71% |
| Right hand, shuffled labels | 1.07% | 0.43% | 1.90% | 1.52% | 1.24% |

The earlier mini audit got 83.16% with one cosine neighbour and 92.79% with logistic regression. I repeated both methods on the 120 A2 hand features. I used eight time-bin means, the clip mean and the clip standard deviation. I fitted scaling on training clips only. The linear classifier used summed cross-entropy and a squared weight penalty with 100 L-BFGS iterations at most. I used 31 neighbours for length alone. The shuffle used seed 1.

## Split and training checks

I rebuilt the split from `~/raabta-full-vm/psl_previous.jsonl` and `configs/psl_three_fold_signers.json`. The manifest, split and bank hashes matched both sessions. The split hash starts with `576190dd1f23`. The split assigns clips by signer. It checks signer sets, clip IDs and paths for overlap. Both arms started from scratch in separate processes. Their effective model and input settings differed only in the hand features and branch.

| Fold | Training signers | Validation | Test | Initial training clips | Exclusions | Final training clips |
|---|---|---|---|---:|---:|---:|
| 0 | 2, 3, 4, 5, 7, 8, 10, 11 | 1, 6 | 9, 12 | 5,523 | 398 | 5,125 |
| 1 | 1, 3, 4, 6, 9, 10, 11, 12 | 2, 8 | 5, 7 | 5,480 | 519 | 4,961 |

Label rules removed 259 clips from signer 10 and 139 from signer 11 in both folds. Fold 1 also lost 120 from signer 12. The quality check removed `09_57_03` in fold 1. This was the only clip without a right hand. Fold 0 kept it in test. The missing-hand rule changes only the secondary verified score. Main evaluation retained every clip.

I replayed every A2 sampler epoch on CPU. All 79 fold 0 epochs and 82 fold 1 epochs visited each retained training index once. No validation or test ID appeared in that fold’s training batches. I also loaded a full augmented epoch with two persistent workers per fold. The batches contained exactly the expected training IDs. Prepared frame counts matched the logs at 902,100 and 825,539.

Each A2 run skipped 12 optimizer steps. The recorded totals match the replay. Fold 0 had 321 batches times 79 epochs minus 12, or 25,347 steps. Fold 1 had 311 times 82 minus 12, or 25,490 steps.

- **Scaling.** Shoulder and palm scales use one clip each. I refitted statistics on valid unaugmented training values only. The vocabulary also uses training labels only. Hand coordinates and angles pass through with clipping at five. Presence flags bypass scaling.
- **Cache.** Both arms use preprocessing key `b7503f3c918df56f`. Both sessions linked zero external cache files. I found 8,333 distinct local cache keys. Disk keys include the path, file metadata and settings. File names include clip IDs. Each process writes a temporary file and replaces the destination atomically. The cache holds prepared poses before augmentation, feature extraction and scaling.
- **Inputs.** A2 adds 40 wrist-relative coordinates, 15 bends, four spreads and a presence flag per hand. It mirrors the left hand. The shared hand encoder reads these features and masks. The model receives features and lengths. It can use duration. No feature contains an ID, path or file order.
- **Labels.** The training index seeds random augmentation. Target length can block a speed change if a clip becomes too short for CTC. I checked every training clip using the maximum 50% trim and fastest speed of 1.6. Even this bound left enough frames for each clip's own target.
- **Batching.** Both sessions disabled device batches. I confirmed that the device loader rejects A2. The full runner reads flat pose files. The recurrent layer packs only the current batch by length. Test monitoring was off throughout training.
- **Direct check.** I filled a disk cache with A0 for one clip per signer. A2 read it and matched all 271 core columns exactly. Changing paths, IDs and labels left A2 features unchanged. I reversed batch order and restored output order. An untrained A2 model in evaluation mode gave identical outputs.

See `scripts/run_full_compare_session.py:44-61,103-159` and `scripts/run_psl_fold.py:37-57`. The remaining code paths start in `src/raabta_mvs/`. See `dataset_splitting.py:119-131,203-237`, `experiment_pipeline.py:139-195,308-374`, `dataset.py:56-113,145-180`, `feature_extraction.py:225-253,338-383`, `device_batches.py:117-119`, `graph_encoder.py:73-87,230-234` and `model.py:151-170`.

## Loss and scoring

Both passes use the same CTC loss per target gloss. Training averages changing weights under dropout, hand masking, noise, speed changes and bone jitter. Validation uses the epoch's final weights with those changes off. Lower validation loss is possible. The files contain no clean training loss at the same weights. A direct comparison would score unaltered training clips and validation clips with the same saved model in evaluation mode.

| A2 fold | Validation WER at epochs 10, 30 and best | Best epoch | Training loss | Validation loss |
|---|---|---:|---:|---:|
| 0 | 17.97%, 6.32%, 2.73% | 65 | 0.0915 | 0.0856 |
| 1 | 11.21%, 3.57%, 0.94% | 66 | 0.0887 | 0.0375 |

Full fold 0 had 321 batches per epoch. Mini had 150. By epoch 30, full training had more than twice as many batches. The full runs continued to improve. A2 gives finger geometry a separate path around joint averaging. The independent sentence results support this explanation. They cannot establish the exact word error rate.

I checked all eight sets of signer and sentence totals against the manifest and the saved scores in `~/full-audit/full-results/`. Every set covered 65 sentences. All reference counts and edit totals agreed. No input failed. No training history reported an invalid alignment.

| Partition | A0 edits | A2 edits | Reference glosses | A2 greedy WER | A2 bank WER |
|---|---:|---:|---:|---:|---:|
| Fold 0 validation | 957 | 147 | 5,382 | 2.73% | 0.52% |
| Fold 0 test | 630 | 64 | 5,735 | 1.12% | 0.21% |
| Fold 1 validation | 708 | 55 | 5,850 | 0.94% | 0.32% |
| Fold 1 test | 834 | 70 | 5,434 | 1.29% | 0.22% |

Validation guides the learning rate, stopping and checkpoint choice. Validation loss breaks close WER ties. The test pass uses the selected checkpoint. Greedy decoding precedes bank matching. Bank WER uses the top ranked sentence even if the application rejects it. Fold 1 test rejected 70 clips, so end-to-end sentence accuracy was 94.85%.

The optional matcher builds templates from training signers and tunes settings on validation. Its fold 1 input list includes the extra quality-C training clip because it applies only label exclusions. This affects neither greedy WER nor the model's own bank ranking.

See `training.py:166-216,253-315,385-418`, `evaluation.py:194-243` and `fold_evaluation.py:45-59,152-173,214-224`.
