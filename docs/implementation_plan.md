# Implementation plan and initial repository assessment

Written before any code change on branch `mvs-baseline` (Phase 0 of the MVS task). The final
state of each item is recorded at the end of this file ("Outcome").

## 1. Repository state found

| Item | Documented | Actually found |
| --- | --- | --- |
| Branches | `pose-extraction` latest; `main` 3 commits behind | local `main` **and** `pose-extraction` both at `faacf89`; only `origin/main` is at `42365df` (3 behind) |
| Latest commit | `faacf89` | `faacf89` "Kaggle chain: one signer at a time, publish passing signers, continue by itself" |
| Working tree | – | clean |
| Source modules | ~9, ~1,900 lines | 10 files in `src/raabta_pose_extraction` (incl. `__init__`), 1,921 lines |
| Tests | 7 files, 41 tests | 7 test files + 2 helpers; 41 test functions once the parametrised case is expanded (see §4) |
| Development branch | – | `mvs-baseline` created from `faacf89` (the latest extraction implementation) |

## 2. Facts read from the code (not assumed)

- **Raw row layout** (`mediapipe_models.flatten_holistic_results`): pose 33 × (x, y, z, visibility)
  = values 0–131, left-hand slot 21 × 3 = 132–194, right-hand slot 21 × 3 = 195–257, face 468 × 3 =
  258–1661. Total 1,662, float32. This is the order body, left_hand, right_hand, face, which is
  also adopted as the part-mask order.
- Face: `refine_face_landmarks: true` gives 478 points; points 468–477 (irises) are dropped.
- Missing parts are zero blocks. There are no masks, timestamps or schema versions.
- `hand_source.npy` (T, 2) uint8: 0 empty, 1 Holistic, 2 recovered by MediaPipe Hands.
- Output layout: `<output_root>/<dataset>/signer<SS>/<clip_id>/<clip_id>.npy`, `hand_source.npy`,
  `extraction_report.json`, `pose<FFFF>.jpg`; dataset-level `extraction_summary.json`,
  `clip_reports.jsonl`, `hand_recovery_calibration.json`, `signer_outcomes.json`; failing signers
  under `<dataset>_FAILED_VALIDATION/`.
- Clip identifiers: `<SS>_<CCCC>[_<RR>]`; repeated recordings are distinguished only when the
  path carries a repetition number; otherwise discovery stops with "identifiers are not unique".
- Frame rate: OpenCV `CAP_PROP_FPS` for videos; `None` for frame folders (Isharah) — already correct.
- Hand-slot ↔ pose-wrist convention is measured per run, not assumed (good; kept).

## 3. Problems identified in the actual code

1. **Aspect ratio.** `compute_shoulder_widths`, hand size, wrist offsets, speeds, outlier offsets and
   duplicate checks all use raw normalised x, y. For a 9:16 portrait video, a horizontal normalised
   unit is 0.56 of a vertical one, so a vertical hand compared with a horizontal shoulder width is
   distorted by 1.8×.
2. **Duplicate rejection** uses wrist distance alone (≤ 0.15 shoulder widths) and therefore rejects
   genuinely touching or crossed hands.
3. **Assignment** is greedy nearest-pose-wrist; no temporal or handedness evidence, no explicit
   "unmatched" option beyond the distance threshold.
4. **Temporal check** uses only frame gaps, no timestamps, no velocity prediction, no causal mode.
5. **Calibration leakage.** Thresholds are fitted on whatever clips are in the run (all signers, or
   one signer in the Kaggle chain) — held-out test signers can influence their own recovery.
   When calibration fails, recovery is switched OFF instead of falling back to documented defaults.
6. **Quality.** Hand metrics are any-hand over pose frames only; no per-hand, slot, gap, jitter or
   swap metrics; denominators implicit; face-covered inferred only from low face detection.
7. **Signer-wide rejection.** A signer failing an aggregate gate is moved wholesale to
   `_FAILED_VALIDATION` (and not published), discarding its usable clips.
8. **Output integrity.** No masks, no schema/extractor/config versioning, no atomic writes, no
   completion marker; `clip_reports.jsonl` is appended on every rerun; cached work files are reused
   without checking which configuration produced them.
9. **Frame decoding.** No timestamps, rotation metadata, container frame count, truncation or VFR
   detection; frame folders do not report missing frame numbers.
10. **Kaggle orchestration.** Clones a branch (not a commit) with `--depth 1` and the token inside
    the clone URL (visible in the process list); always requires Kaggle credentials; publishing
    and self-continuation are mandatory; `is_dataset_published` skips a signer on slug existence
    alone; the 12 h limit and 50 min margin are hardcoded constants.
11. **Hardcoded slices** (`row[:132]`, `row[132:195]`, `258`) are scattered over five modules.
12. No training, preprocessing, model, decoding, translation or evaluation code exists yet.

## 4. Baseline test results (before any change)

Run on a pristine `git archive faacf89` export in a Python 3.12 venv (mediapipe 0.10.21, numpy 1.26.4, CPU):
**41 passed, 0 failed** (77 s), including the real-MediaPipe integration tests (model complexity 1).

## 5. Reuse decisions

- Keep the `raabta_pose_extraction` package, CLI options, worker-pool isolation, resumable work
  folder, primary/enhanced passes and per-run convention measurement; improve in place.
- New numpy-only modules in the extraction package (`landmark_schema.py`, `clip_artifacts.py`,
  `run_provenance.py`) are imported by the training package, so the 1,662-value layout is defined
  once. Only `mediapipe_models.py` imports MediaPipe.
- New training package `src/raabta_mvs/` (no MediaPipe import anywhere).

## 6. Implementation sequence

| Phase | Content |
| --- | --- |
| 0 | audit, branch, baseline tests, this plan |
| 1 | landmark schema; observation masks + clip artifact writer/reader (atomic, validated, legacy reader); aspect-corrected geometry; improved duplicate/assignment/temporal recovery with legacy mode; three calibration modes with persisted provenance; clip metrics, tiers, retry score; report-only signer gates; frame decoding metadata; manifest discovery; review videos, stratified review, manual-review and synthetic-missingness scripts; Kaggle chain (commit pinning, askpass, opt-in publish/continue, version-aware publish, durable state); extraction tests |
| 2 | dataset manifest, annotations, vocabulary, splits, pose loading, normalisation, resampling, features (MVS-Core 271 / MVS-Enhanced 664), standardisation, augmentation, cache, collation; tests |
| 3 | RaabtaMVS TCN-BiLSTM-CTC, CTC loss with alignment checks, training loop, checkpointing, synthetic overfit test |
| 4 | transfer (encoder transfer, head warm-up, parameter groups, intermediate transfer); tests |
| 5 | greedy + prefix beam decoding, CTC sentence scoring, rejection + calibration, Urdu output, TTS adapter |
| 6 | metrics, evaluation reports, notebooks, demo, documentation |
| 7 | full test run, smoke test, CLI `--help` checks, notebook validation, diff review |

## 7. Explicitly missing inputs (not invented)

Actual PSL folder structure, PSL gloss annotations, the Urdu sentence bank, Isharah annotation
files, the project's exact 89-joint index list, Kaggle mount paths, and signer consent/publication
permissions. Each is handled by a configurable adapter, a labelled template, schema validation and
synthetic test fixtures.

## 8. Outcome

**Scope change during implementation.** The team froze the pose extraction (an improved extraction from faacf89 is
running on Isharah) and asked for the downstream pipeline, two validation notebooks and tracking files. Phase 1 changes
already drafted were moved, unapplied, to `proposals/`; the extraction files are identical to faacf89 again.
Phases 2–7 were implemented in `src/raabta_mvs/` (status: PROGRESS.md; decisions: DECISIONS.md).

Final verification: 95 tests passed (41 original unchanged + 54 new); synthetic smoke test passed end to end; all 14
CLIs answer `--help`; all 8 generated notebooks executed headlessly on synthetic data; `git diff faacf89` is empty for
every extraction file.
