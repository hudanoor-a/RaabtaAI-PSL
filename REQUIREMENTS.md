# Agreed implementation requirements

Source: the "Raabta AI — Repository Improvement and Complete MVS Implementation" brief, amended by the team's later
instructions. Later instructions take precedence. Status of each item: PROGRESS.md.

## Amendments (latest first)

1. **Tracking files** — maintain PROJECT_CONTEXT.md, REQUIREMENTS.md, PROGRESS.md, DECISIONS.md, EXPERIMENTS.md.
2. **Extraction freeze** — an improved extraction is running on Isharah: do NOT change the pose-extraction algorithm
   until its results are reviewed; preserve existing implementations and landmark schemas.
3. Continue the downstream MVS pipeline; it must be testable on the **previously extracted** PSL/ArabSign/Isharah poses
   (compatible schema) before the improved datasets finish.
4. `notebooks/pose_extraction/validate_pose_extraction.ipynb`: configurable previous/improved roots for PSL, ArabSign, Isharah;
   per-dataset and combined comparison; paired clip-level comparison, integrity, detection metrics, missing frames,
   anatomical consistency, temporal stability, hand identity, visual comparison, computational efficiency where the
   metadata allows; per-clip / per-signer / dataset CSV+JSON; detected vs recovered vs interpolated kept distinct;
   unavailable metrics are never fabricated.
5. `notebooks/validation_before_mvs/validate_training_pipeline_on_isharah.ipynb`: comprehensive preflight before full training.
6. Spatial encoder modular for later CTR-GCN integration.
7. Priorities: correctness, reproducibility, Kaggle Save & Run All, automated tests, clear configuration, reliable
   checkpointing — over optional features.

## Core requirements from the brief (downstream, still in force)

- Single global pose stream; compact 89-joint schema (provisional, documented); XY default, XYZ ablation.
- MVS-Core = 271 features/frame; MVS-Enhanced = 664; ablations R1–R8; input dimension computed from the schema.
- Explicit masks (detector observations vs usable derived vs padding); missing zeros never used as observations.
- Shoulder-midpoint origin, robust shoulder-width scale, aspect-ratio-corrected coordinates.
- Variable-length sequences, no silent truncation; unknown frame rate kept as frame indices (no invented FPS).
- Training-only standardisation statistics; conservative augmentation (no horizontal flip), training only.
- Signer-independent splits (7/2/3 adapted to the real signer count), 4-fold grouped CV, unseen-sentence protocols,
  leakage checks, saved explicit clip IDs.
- RaabtaMVS TCN(2 blocks, strides 1,2)-BiLSTM(2×128)-CTC, ~1–2 M parameters, packed sequences, padding-safe.
- CTC blank 0, float32 loss, invalid alignments counted and excluded (not hidden by zero_infinity).
- Plain PyTorch loop: AMP, accumulation, clipping, ReduceLROnPlateau, early stopping on validation WER (tie: loss).
- Checkpoints: best/last/periodic, atomic, safe loading, exact resume; resume vs initialise vs encoder transfer.
- Experiments: MVS-1 PSL scratch; MVS-2 Isharah → PSL (head warm-up 3 epochs, then full fine-tune);
  MVS-3 PSL → Isharah intermediate → PSL (optional).
- Greedy CTC + prefix beam search; CTC-likelihood sentence-bank matching; ambiguity reporting; validation-calibrated
  rejection; structured results; Urdu rejection message; optional TTS adapter.
- Metrics: corpus WER (S/D/I, uncapped), sentence accuracy, macro/weighted F1, top-3, rejection, coverage,
  chrF/BLEU/ROUGE-L (retrieval caveat), robustness groups, signer bootstrap CIs, computational metrics.
- Kaggle notebooks with one settings cell each; output layout `/kaggle/working/raabta_mvs/<experiment>/`.
- Documentation of limitations; never claim real accuracy/latency/recovery gains without measurements.

## Brief requirements suspended by the extraction freeze (kept in `proposals/`)

Extraction-side items of Part A (aspect-corrected recovery geometry, corroborated duplicate detection, cost-based
assignment, calibration modes, clip tiers inside extraction, report-only signer gates, masks/atomic writes in
extraction outputs, frame timestamps, Kaggle chain changes). Their downstream equivalents (tiers, masks, metrics)
are computed in `raabta_mvs` from the extracted files instead.
