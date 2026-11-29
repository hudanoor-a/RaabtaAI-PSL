# Unapplied extraction proposals

`extraction_improvements_not_applied.patch` holds pose-extraction changes drafted before the team froze the extraction
(an improved extraction from commit `faacf89` is running and must be reviewed first). **Nothing here is active code.**

**Stale since `main` merged PR #2 (`ad5771e`):** the patch no longer applies (`git apply --check` fails on
`configs/pose_extraction.yaml` and `configuration.py`). Keep it as a reference; any change taken from it must be
re-done against the current extraction.

Contents (against `faacf89`): versioned landmark schema; per-clip artifacts with explicit validity masks, timestamps,
atomic writes and a completion marker; aspect-ratio-corrected recovery geometry; corroborated duplicate detection
(wrist + IoU / landmark similarity + handedness); cost-based left/right assignment with an unmatched option and a bounded
offline/causal temporal track; MediaPipe Hands handedness; calibration modes (global_training / per_signer_offline /
fixed_defaults) with provenance and documented fallback; per-hand, slot, gap, jitter and swap metrics; A/B/C clip tiers;
report-only signer gates; frame timestamps, rotation, truncation and VFR reporting; manifest-driven discovery;
re-running recovery from stored candidates (fold-specific calibration without new MediaPipe runs); a legacy mode for
extraction experiment E3. It is UNTESTED: no test was written for it and the existing 41 tests were never run against it
(the freeze arrived mid-way). Some existing tests intentionally need updating (e.g. face-covered now comes from metadata).

To review: `git apply --check proposals/extraction_improvements_not_applied.patch`, then apply on a separate branch and run
the extraction tests plus a pilot (`--clips-per-signer 10`) before any full extraction.
