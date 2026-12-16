# Training and transfer

## Data → features

1. Manifest + split (fold `data.fold_index`). Training clips: available, verified annotation, tier in
   `allowed_training_quality_tiers` (A, B), reliable normalisation, length 8–600 frames. Validation: every available
   annotated validation clip. Exclusions are counted in `dataset_summary.json`.
2. Normalisation (docs/landmark_schema.md): aspect-corrected pixels, shoulder-midpoint origin per frame (nearest reliable
   frame within 15 frames, else clip median), clip median shoulder width as scale; invalid joints 0 and masked.
3. Time base → 20 fps (nearest-frame) when an FPS is known; Isharah keeps frame indices (reported in the summary).
4. Augmentation (training only), then features: MVS-Core 271 (default) / MVS-Enhanced 664 / R-presets.
5. Standardisation fitted on training clips (valid entries only); masks untouched; ±5 SD clip; invalid → 0.

Before training, every training clip's CTC feasibility is checked (output frames after strides ≥ glosses + repeats);
more than 2 % infeasible stops the run with remedies (`model.temporal_strides=[1,1]`, higher FPS, fix annotations).

## Hyperparameters (starting values, not tuned)

batch 16, AdamW lr 3e-4, weight decay 1e-4, betas (0.9, 0.999), eps 1e-8, gradient clip 1.0, ReduceLROnPlateau on
validation WER (factor 0.5, patience 4, min lr 1e-6), early stopping patience 12 (min delta 0.001), 80 epochs max,
mixed precision auto (BF16 on CUDA capability 8.0 or later, else FP16 + scaler, FP32 on CPU), seed 20261125, deterministic algorithms
(CUDA CTC has no deterministic kernel: warned). Checkpoint choice: lowest validation WER, ties by validation CTC loss.

## Training modes and order

| Mode / experiment | Config | Source | Phases |
| --- | --- | --- | --- |
| `psl_scratch` — MVS-1_PSL_SCRATCH (first) | mvs_training.yaml | — | scratch |
| `isharah_pretraining` | mvs_isharah_pretraining.yaml | — | scratch (60 epochs, patience 10) |
| `psl_transfer` — MVS-2_ISHARAH_TO_PSL | mvs_psl_transfer.yaml | Isharah best.pt | head warm-up 3 epochs (encoder frozen, head lr 1e-3) → full fine-tune ≤ 50 epochs (encoder 5e-5, head 3e-4, patience 12) |
| `isharah_intermediate` — MVS-3 step 2 | mvs_isharah_intermediate.yaml | PSL best.pt | full ≤ 20 epochs (encoder 5e-5, head 3e-4, patience 6) |
| `psl_transfer` — MVS-3_PSL_ISHARAH_PSL | mvs_psl_transfer.yaml (rename) | intermediate best.pt | as MVS-2 |

Transfer copies the encoder (spatial projection + norms, temporal blocks, BiLSTM, output norm) only; the head, vocabulary,
sentence bank, optimizer and scheduler are never transferred; the feature schema must be identical (checked). Source
normalisation statistics are kept (`transfer.normalization_statistics: source`; `target` is an adaptation experiment).
Each phase builds a new optimizer and scheduler. Transfer is compared against MVS-1 on the same split; negative transfer is
reported as such.

## Checkpoints

`checkpoints/best.pt`, `last.pt`, `epoch_NNNN.pt` (keep 2). Content: model / optimizer / scheduler / scaler state, epoch,
global step, RNG states, and one JSON metadata string (model configuration, input dimension, feature schema, vocabulary,
normalisation statistics, preprocessing configuration, manifest and split hashes, extraction versions, training
configuration and hash, sentence bank, rejection defaults, transfer provenance, data summary, parameter count,
provenance: commit, dirty tree, Python/package versions, hardware). Loaded with `torch.load(weights_only=True)`; saved
atomically. `--resume-checkpoint` (exact continuation), `--initialize-from` (all weights, new run),
`transfer.source_checkpoint_path` (encoder only) are different operations.

## Ablations and tuning (not launched automatically)

`--override data.feature_schema=r1|mvs_core|r3|mvs_enhanced|r5|r6_xyz|r7_no_face|r8_no_recovery`,
`--override data.allowed_training_quality_tiers=[A]`. Small tuning plan, one factor at a time on validation WER:
lr {1e-4, 3e-4, 1e-3}, projection {128, 256}, LSTM hidden {64, 128, 256}, dropout {0.15, 0.25, 0.35},
`model.temporal_strides` {[1,1], [1,2]}, `preprocessing.temporal.target_frames_per_second` {15, 20, 30}. Never tune on test.

## Timing the graph model on a T4

Keep the split, seed, batch size, learning rate and validation WER fixed. Use a fresh experiment name.
Check the resolved precision in the run summary. Auto uses FP16 and gradient scaling on the T4.
Use `training.mixed_precision=bf16` to reproduce the precision of an older BF16 run on a runtime that allows emulation.
A precision change can alter the training path. Check skipped steps, nonfinite losses and validation WER.

Try these overrides separately before combining them.

- Set `data.preload_prepared_sequences=true` to keep prepared sequences from the initial scan in RAM. Allow about 1.2 GB for PSL arrays.
  Worker processes can copy these arrays on systems that use spawn. Start with `data.num_workers=0` there.
- Set `data.persistent_workers=true` to reuse workers. Set `data.prefetch_factor=2` to queue two batches per worker.
  Each active loader has its own workers. Worker reuse changes how the random seed for dropout advances.
- Set `data.training_wer_subset_size=0` to skip the extra training pass.
  Set `training.sentence_accuracy_every_n_epochs=5` to score sentences every fifth epoch, or 0 to skip that metric.
  Validation loss and greedy WER still use every validation clip each epoch.
- Set `training.compile_spatial_encoder=true` to try PyTorch compilation on the graph alone.
  Time the first epoch separately. Include compiler startup in the total run time.
  Leave it off if the environment lacks compiler support or if changing clip lengths causes frequent recompilation.
