# Technical decisions

## Verification branch

- Keep extraction at `faacf89` pending a reviewed Isharah comparison and explicit team approval.
  The proposed extraction patch passed `git apply --check` and remains unapplied.
- Frozen recovery calibrates from raw Holistic outputs of clips completed in the run. The Kaggle
  chain launches one run per signer, so it can calibrate on unlabeled clips from the held-out signer,
  potentially including the scored clips themselves. Check each attachment's extraction provenance
  before evaluation. Such runs use transductive preprocessing unless the deployment protocol
  permits equivalent enrollment or a separately fitted calibration was supplied.
- Start graph verification with topology `compact_89_v1`, two blocks of 64 and 128 channels,
  dropout 0.1 and low-rank channel-wise refinement. The project has yet to confirm the 89-joint
  ordering or benchmark these settings. Extraction approval remains pending.

Each entry: decision — rationale. Newest last.

1. **Branch `mvs-baseline` from `faacf89`** — latest extraction implementation; local `main` already equals it,
   `origin/main` is 3 commits behind. Nothing pushed or merged.
2. **Extraction package frozen at `faacf89`** — the improved extraction running on Isharah must stay reproducible
   and its results reviewable against exactly this code. Drafted extraction improvements were saved unapplied as
   `proposals/extraction_improvements_not_applied.patch` (`git apply` after review).
3. **Downstream package `raabta_mvs` owns its own copy of the 1,662-value schema** (`landmark_schema.py`) —
   the frozen extraction keeps its own constants; duplication is temporary and documented. Storage order verified
   in `flatten_holistic_results`: body 0–131, left hand 132–194, right hand 195–257, face 258–1661.
4. **Masks are inferred downstream** — neither the previous nor the faacf89 outputs store masks. Conservative rules:
   part present = non-zero finite block (hands also need hand_source ≠ 0 when recorded); body joints also need
   visibility ≥ 0.5; joints within 0.5 frame of the image. Always flagged `masks_inferred`.
5. **Two pose layouts supported** — raabta clip folders (`<id>/<id>.npy` + `hand_source.npy` +
   `extraction_report.json`) and flat `.npy` files (earlier extractions), so training can start on previous data.
   Identity from the report when present, else configurable regex. Mixing extraction versions in one experiment is
   refused unless explicitly allowed.
6. **Provisional 89-joint schema** — body 0–26 (no ankles/heels/feet), both hands, 20 face points = the repository's
   22 overlay face points minus forehead (10) and chin (152). No 89-joint list existed in the repository.
7. **Time base** — per-frame timestamps when stored (none today); else the container FPS recorded by the
   extraction (constant rate assumed, noted); else original frame indices (Isharah). Default resampling `nearest`
   (no invented landmarks).
8. **Quality tiers computed downstream** from the extracted arrays (`pose_extraction_comparison.py`) and stored in
   the manifest; training default tiers A+B, Tier-A ablation via config.
9. **Metadata inside checkpoints as one JSON string** — allows `torch.load(weights_only=True)` (no code execution)
   while keeping schema, vocabulary, statistics, preprocessing and sentence bank with the weights.
10. **Invalid CTC alignments excluded explicitly** from the loss and counted; the run stops when they exceed
    `data.maximum_invalid_alignment_fraction` (2 %) with remedies, rather than dropping data silently.
11. **Validation sentence accuracy per epoch** uses closed-set CTC-likelihood argmax over the bank (no rejection);
    rejection thresholds are calibrated only on validation, after training.
12. **Spatial encoder registry** (`model.SPATIAL_ENCODER_BUILDERS`): `linear_projection` now, `ctr_gcn` reserved with
    a fixed per-frame interface; the joint-major column layout and bone edges are exported in the feature schema.
13. **Video inference reuses the unchanged extraction CLI** in a subprocess (Python 3.12 MediaPipe env) on a
    one-video temporary dataset — no duplicated extraction code.
14. **`main` merged into `mvs-baseline` (2026-11-29), bringing in extraction `ad5771e` (PR #2)** — the team merged the
    improved extraction into `main`; `mvs-baseline` takes it unchanged so it can be merged back. Supersedes the freeze in
    decision 2 for this branch. Only conflict: `README.md` (kept the project README; the extraction's README from `main`
    is `docs/extraction_reference.md`). Downstream still reads the same 1,662-value row and clip-folder layout (the
    compatibility test with real MediaPipe passes); the `proposals/` patch no longer applies.
