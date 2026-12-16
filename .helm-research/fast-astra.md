# One T4, one PSL fold

**The fastest run with a similar learning curve took 31.92 seconds per warm epoch.**
The baseline took 63.26 seconds on the same card. This gives 1.98 times the throughput.
The five validation scores differed by one word in total. The compiled losses differed by up to 0.9%.
The packed path without compilation matched all losses and WER exactly on this sample and took 54.34 seconds.

The target was under 15 seconds. At 31.92 seconds, 150 epochs would take about 80 minutes before compilation, checkpoints and extra evaluation.
This is an estimate. A single fold still needs review before training.

## Run settings

All new switches default to the old behavior. Use the fold notebooks or pass these overrides to `scripts/run_psl_fold.py`.

| Setting | Exact match on the sample | Faster, approximate match |
|---|---|---|
| `data.device_batches` | true | true |
| `training.cudnn_benchmark` | false | false |
| `training.compile_spatial_encoder` | false | true |
| `training.compile_eager_random` | false | true |
| `training.fused_adamw` | false | false |
| Training and validation batch sizes | 16 | 16 |

Keep validation every epoch. The epoch count, learning rate, scheduler and early stopping settings stay unchanged.
Set `training.maximum_epochs=150` to raise the limit after review.
Use the compiled option only when small numerical differences are acceptable.
The exact match applies to these measurements. CUDA CTC can vary across runs.

## Method

I used Colab Tesla T4s and PyTorch 2.14.1+cu130. I used no Kaggle GPU and ran no full fold.
The baseline was `77517ae` with the fold notebook settings, two workers, FP16, gradient scaling and seed 20261125.
I used the same CTR-GCN, STJA, TCN, packed cuDNN BiLSTM and CTC in every trial.
Batch size was 16 and the learning rate was 0.0003 unless the table says otherwise.

Each timing covers a synthetic epoch of 5,120 training clips and 1,360 validation clips.
I used the original 89 joints and 271 features. I sampled clip and label lengths from the prepared PSL data.
Training lengths came from signers 2, 3, 4, 5, 7 and 8, with repeats to reach 5,120.
Validation lengths came from 1 and 6. Coordinates were random and about 85% of joints were valid.
The harness called `train_one_epoch` and `evaluate_loader` with fresh weights for every setting.
Each timing includes backpropagation, updates, validation loss, greedy decoding and WER.
Setup, writing checkpoints, sealed tests and final evaluation are outside the timer.
The synthetic timings cannot establish accuracy or predict the exact Kaggle duration.

## Seconds per synthetic epoch

Rows within each group use the same T4. Later rows can reuse cuDNN searches or compiler caches from earlier rows.
Epoch two gives a better comparison than epoch one. Each row has only one second epoch.

| T4 | Changes | Epoch 1 | Epoch 2 train | Epoch 2 validation | Epoch 2 total | Peak GB |
|---|---|---:|---:|---:|---:|---:|
| A | Original | 75.04 | 58.43 | 3.21 | 61.63 | 4.58 |
| A | Packed clips and cached validation | 52.63 | 49.50 | 3.03 | 52.54 | 5.50 |
| A | Also regroup after speed changes | 43.16 | 38.49 | 3.05 | 41.54 | 5.50 |
| A | Also fuse AdamW | 39.55 | 36.74 | 3.07 | 39.81 | 5.50 |
| A | Also validate 64 at once | 40.69 | 36.38 | 2.90 | 39.28 | 6.97 |
| A | Also compile spatial encoder, already warm | 22.39 | 21.60 | 1.23 | 22.83 | 4.25 |
| B | Packed, regrouped, fused, validation 64 | 53.91 | 40.64 | 3.10 | 43.74 | 6.96 |
| B | Also disable cuDNN search | 39.17 | 36.17 | 2.85 | 39.01 | 6.97 |
| B | Same, training batch 32 | 36.83 | 33.55 | 2.88 | 36.44 | 10.02 |
| B | Search off, training batch 16, compile from cold | 107.04 | 20.93 | 1.36 | 22.28 | 4.25 |
| B | Same, training batch 32, compiler warm | 19.62 | 18.56 | 1.22 | 19.78 | 6.70 |
| C | Original | 75.03 | 59.93 | 3.33 | 63.26 | 4.58 |
| C | Packed, original order, cuDNN search off | 53.63 | 51.01 | 3.33 | 54.34 | 5.50 |
| C | Same plus compilation with ordinary PyTorch dropout, warm | 31.97 | 30.39 | 1.52 | 31.92 | 3.83 |
| C | Same packed order, fused AdamW without compilation | 53.60 | 50.34 | 3.13 | 53.47 | 5.50 |

The C compiler first ran on the real subset. Its first epoch took 83.13 seconds versus 2.05 seconds for the next one.
Budget about 81 seconds for this cold start. The full synthetic timing on C used the warm compiler.
Rows A and B include experiments that failed the paired curve check. The final code keeps the original sampler.

## Five epochs on real clips

I sampled 320 training clips and 80 validation clips without replacement from the local run 13 cache.
I used seed 74 for sampling, the signer groups above, the fold rest trim and statistics fitted on the 320 training clips.
I kept the real glosses and the original vocabulary. I used no test signers.
These are paired early learning checks. They give no assurance about convergence at epoch 150.

| Epoch | Original train CTC | Packed train CTC | Original validation CTC | Packed validation CTC | Original WER | Packed WER |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 44.184498 | 44.184498 | 4.886781 | 4.886781 | 100% | 100% |
| 2 | 4.884246 | 4.884246 | 4.942942 | 4.942942 | 100% | 100% |
| 3 | 4.764658 | 4.764658 | 4.813443 | 4.813443 | 100% | 100% |
| 4 | 4.683629 | 4.683629 | 4.602480 | 4.602480 | 100% | 100% |
| 5 | 4.550309 | 4.550309 | 4.492596 | 4.492596 | 85.4103% | 85.4103% |

All three logged values matched exactly at full precision across the five epochs on A.
The scaler skipped the same six updates in epoch one. Neither path skipped an update in epochs two through five.
No batch had a nonfinite loss or invalid alignment.
Two baseline runs on B also agreed. Their epoch five validation loss was 4.492665 and WER was 85.4103%.
The first four WER values carry little information because both runs scored 100%.

I also compared every output feature of the T4 batch transforms with the original NumPy loader.
All values, augmentation lists and lengths matched across three epochs of 320 clips. Maximum absolute feature difference was zero.

### Compilation with the original order on C

The compiler used `fallback_random=True` for ordinary PyTorch random draws.
The packed path with search off matched the C baseline exactly for each row below.
Compilation changes arithmetic. The maximum absolute training loss change was 0.0197 and validation loss change was 0.0401.
These differences exceeded those between baseline repeats. I would not claim identical optimization or statistical equivalence.

| Epoch | Original train | Compiled train | Original validation | Compiled validation | Original WER | Compiled WER |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 44.184455 | 44.185275 | 4.886791 | 4.886781 | 100% | 100% |
| 2 | 4.884239 | 4.886849 | 4.942955 | 4.937353 | 100% | 100% |
| 3 | 4.764653 | 4.761844 | 4.813452 | 4.789706 | 100% | 100% |
| 4 | 4.683594 | 4.663922 | 4.602514 | 4.575768 | 100% | 100% |
| 5 | 4.550331 | 4.556161 | 4.493087 | 4.533151 | 85.4103% | 85.1064% |

The last scores correspond to 281 and 280 edits over 329 reference words.
Fused AdamW alone on the packed C path kept the same five WER scores. Validation loss changed by at most 0.00035.
It saved only 0.87 seconds in epoch two. I left it off in both suggested settings.

## Why the fastest rows do not qualify

- Regrouping by augmented length cut training frame slots from 1,278,960 to 914,448 in epoch one. Both passes contained 882,364 real frame slots.
  It changed the mini-batches and dropout draws. Fifth-epoch validation loss rose to 4.544515 and WER reached 98.4802%.
- With regrouping, fused AdamW and validation 64, fifth-epoch WER was also 98.4802%.
  Compiling this combination reached 85.1064%, one edit better than the baseline.
  The fourth epoch already reached 85.1064%, against 100% in both baseline repeats. The training curves differed.
- For batch 32 I raised the learning rate linearly from 0.0003 to 0.0006 over the first epoch.
  Epoch five validation loss was 4.927434 and WER was 100% with cuDNN search off and no compilation.
  Batch 32 halves the number of updates. Its measured speed cannot justify a switch at this epoch budget.
- Validation 64 saved only 0.17 s in epoch two on A. The allocator retried large allocations on B. Keep validation 16.


## Implementation and checks

- The device loader packs normalized XY coordinates as FP32 and uses Boolean masks. FP16 storage would round coordinates before augmentation.
- The original NumPy generator draws per-clip parameters, including coordinate noise. The GPU applies the batched transforms using FP64 intermediates and produces FP32 features.
- The device path supports the compact MVS-Core schema and the original transforms. New active transforms need matching support or the ordinary loader.
- Validation reuses fixed batches on the device. Loss and gradient safety checks still synchronize with the host. Packed LSTM lengths stay on the CPU.
- Changes are in `248f2ac` and `aaae76f`. Both Colab accounts released their sessions.
- The VM ran `python -m pytest -q` in `/home/ubuntu/venvs/raabta-speed-astra`. 121 tests passed. Two modules skipped because ARM Linux lacks the pinned MediaPipe wheel.
- All four tests in those modules passed separately on the x86 Laptop with Python 3.12 and MediaPipe 0.10.21.
- The notebook generator check and a three-epoch synthetic CPU fold with device batches passed. The fold saved checkpoints and kept the sealed log separate.
