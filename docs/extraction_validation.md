# Extraction validation (`pose_extraction/validate_pose_extraction.ipynb`, `scripts/compare_pose_extractions.py`)

Compares a **previous** and an **improved** extraction for PSL, ArabSign (`arsl`) and Isharah, each separately and
combined. Reads pose files only; the extraction is not run or changed. Either version may be missing (single-version
report). Holistic detections are a pseudo-reference: more coverage does not prove more accurate landmarks.

## Per-clip metrics (`<dataset>_per_clip.csv`)

| Group | Columns | Denominator / note |
| --- | --- | --- |
| integrity | `status`, `all_zero_frames`, `non_finite_values_masked`, `failure_reason` | incompatible arrays → `incompatible_or_corrupt` |
| detection | `pose/face/left_hand/right_hand/both_hands/any_hand_coverage` | all decoded frames |
| | `any_hand_coverage_given_pose` | frames with a body pose |
| | `hand_slot_coverage` | filled slots / (2 × frames) |
| provenance | `holistic/recovered/interpolated_hand_slot_fraction` | 2 × frames; **None** when the extraction recorded no hand_source (previous datasets) |
| missing frames | `longest_<part>_missing_gap_in_frames`, `<part>_missing_gap_segments` | per part |
| anatomy | `shoulder_width_robust_cv`, `forearm_length_robust_cv` (MAD/median), `<hand>_size_in_shoulder_widths_median`, `<hand>_size_robust_cv`, `<hand>_wrist_to_pose_wrist_median_in_shoulder_widths`, `<hand>_far_from_pose_wrist_fraction` | valid frames only |
| temporal | `wrist_jitter_median_in_shoulder_widths` (median second difference), `wrist_large_jump_rate` (> 0.5 SW/frame) | consecutive valid frames |
| identity | `hand_slot_matches_expected_pose_wrist_fraction`, `suspected_hand_identity_swap_rate` | frames with both pose wrists / consecutive two-hand frames |
| body | `body_outlier_rate` (midpoint > 1 SW from median or width outside 0.6–1.6×) | pose frames |
| efficiency | `extraction_seconds`, `extraction_seconds_per_frame`, `storage_bytes(_per_frame)` | only when the extraction report records them |
| tier | `quality_tier` A/B/C (provisional thresholds, docs/evaluation_protocol.md) | |

Geometry is aspect-ratio-corrected when the frame size is known, otherwise normalised and flagged (`geometry`).
`unavailable_metrics` explains every None.

## Paired comparison (`_paired_per_clip.csv`)

Clips matched on (dataset, signer, sentence, repetition). Always: `delta_<metric>` (improved − previous), tiers of both.
Only when frame counts match (otherwise counted as `frame_count_mismatches`, never aligned by guessing): frames gained /
lost per part, hand frames gained by recovery vs by Holistic, median pose-wrist offset (shoulder widths), median hand
landmark distance (palm lengths), hand identity disagreement rate. Both versions use one shared frame size.

## Aggregates

`_per_signer.csv`, `_dataset_level.csv` (frame-weighted coverage, medians of clip metrics, tier counts, extraction
seconds, enhanced-pass clips), `_paired_per_signer.csv`, `integrity.json` (discovery problems, duplicates, corrupt files),
`visual_comparisons/*.png` (previous above improved, same frames; recovered hands red), `combined/` across datasets.

## Manual hand-recovery review

`scripts/evaluate_hand_recovery.py template` writes a stratified review sheet (recovered, Holistic, empty-with-pose
frames); reviewers fill visibility, identity and geometry; `score` reports precision, recall (only with visibility
annotations), F1, false-positive rate, identity swap rate and coverage improvement, with the sample size.
