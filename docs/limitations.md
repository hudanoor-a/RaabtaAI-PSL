# Known limitations

- The system is **vocabulary-constrained**: it recognises glosses seen in training and retrieves sentences from a fixed,
  verified bank. Sentence-bank matching is **closed-set recognition**, not translation of unseen sentences.
- Professional video verification does not by itself establish that gloss annotations are correct; annotations must be
  verified separately.
- Missing non-manual information (covered faces, failed face/hand detection, occlusions) can limit recognition.
- Cross-lingual transfer from Isharah (Saudi SL) may produce **negative transfer**; it is measured, not assumed.
- Real-world performance (accuracy, WER, latency) is **unverified** until measured on the real test signers.
- Offline complete-clip inference is **not** streaming translation.
- No real PSL training or evaluation has been run yet; only synthetic smoke tests (which verify the code, not recognition).
- The 89-joint schema is provisional; masks are inferred (no extraction stores them); earlier extractions lack frame size,
  frame rate and hand provenance (handled conservatively and flagged).
- Extraction (`ad5771e`, from `main`): the issues found at `faacf89` (distances in non-aspect-corrected normalised units,
  wrist-only duplicate rejection, per-run calibration that includes held-out signers, signer-wide rejection, no masks or
  timestamps, branch-based cloning) were not addressed by `ad5771e` as far as its diff shows; the `proposals/` patch targets `faacf89` and no longer applies.
- Rejection thresholds are only calibrated on known-sentence validation clips unless unknown-input clips are collected.
- Kaggle behaviours not verified: persistence of secrets/outputs across automatically pushed versions.
