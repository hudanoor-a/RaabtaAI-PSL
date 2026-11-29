# Architecture

```
video / frame folder
  └─ raabta_pose_extraction (ad5771e from main; Python 3.12 + MediaPipe 0.10.21)
       Holistic (+ MediaPipe Hands recovery) → <clip>/<clip>.npy (T, 1662) + hand_source.npy + extraction_report.json
  └─ raabta_mvs (no MediaPipe)
       pose_loading           read clip folders or flat .npy files; inferred masks (flagged)
       pose_extraction_comparison / pose_validation_runner   previous vs improved validation reports
       dataset_manifest       inventory ⨝ verified annotations (failed clips kept), quality tiers
       annotation_loading     verified glosses + Urdu, clip overrides, sentence bank, Isharah adapter
       vocabulary             blank = 0, glosses from 1, training annotations only
       dataset_splitting      signer-independent / 4-fold / unseen-sentence splits, leakage checks
       pose_preprocessing     aspect-corrected, shoulder-normalised global skeleton, masks, optional interpolation
       temporal_resampling    timestamps / container FPS → 20 fps; unknown FPS → frame indices; length policy
       data_augmentation      training only, before feature derivation
       feature_extraction     single-stream feature vector (MVS-Core 271 / MVS-Enhanced 664 / R1–R8), standardisation
       dataset, batch_collation   cached sequences, padding, flattened CTC targets, length buckets
       model                  RaabtaMVS: spatial encoder (pluggable) → 2 TCN blocks → BiLSTM → CTC head
       training, checkpointing, transfer_learning, experiment_pipeline
       ctc_decoding           greedy, prefix beam search, CTC sequence likelihood
       sentence_matching      CTC-likelihood sentence-bank retrieval, ambiguity, rejection, calibration
       metrics, evaluation    WER (S/D/I), sentence metrics, Urdu text metrics, robustness, computation
       inference, speech_synthesis   end-to-end result; optional TTS of the accepted Urdu text only
       training_preflight     checks before full training
```

## Model (default configuration)

| Stage | Shape / setting |
| --- | --- |
| input | [B, T, D], D from the feature schema (271 for MVS-Core) |
| spatial encoder `linear_projection` | Linear D→256, LayerNorm, GELU, Dropout 0.20 |
| temporal block 1 | Conv1d 256→256, k5 s1 p2, LayerNorm, GELU, Dropout 0.15, identity residual |
| temporal block 2 | Conv1d 256→256, k5 s2 p2, LayerNorm, GELU, Dropout 0.15, strided 1×1 projected residual; T' = ⌊(T−1)/2⌋+1 |
| BiLSTM | 2 layers × 128 per direction, dropout 0.25, packed sequences → 256 |
| output | LayerNorm, Dropout 0.20, Linear 256 → vocabulary + blank, log-softmax (float32) |
| returns | log_probabilities [T', B, C], output_lengths [B] |

Trainable parameters: 1,583,872 + 257 × C (MVS-Core), 1,684,480 + 257 × C (MVS-Enhanced); C = glosses + 1.
Padded steps are zeroed after every block, so outputs on valid frames do not depend on padding (tested).

## Spatial encoder options

`model.SPATIAL_ENCODER_BUILDERS` maps `spatial_encoder` names to builders. A graph encoder must implement
`forward(features [B, T, D], padding_mask [B, T]) -> [B, T, H]` and expose `output_dimension`. The feature schema
(`feature_schema.json`, stored in every checkpoint) gives the global-coordinate column range (joint-major), the joint
list and the anatomical bone edges to build an adjacency. The temporal encoder, CTC head, checkpoints, transfer and
evaluation stay unchanged. `ctr_gcn` uses the compact 89-joint layout with explicit joint validity. It mixes anatomical
neighbors with low-rank, frame-dependent channel refinement, then pools valid joints into the frame representation.
The Task 8 notebook selects this encoder explicitly. The shared config retains the linear baseline for existing callers.

## Why the extraction package is not imported for constants

It is frozen; `raabta_mvs/landmark_schema.py` re-states the verified layout (decision 3 in DECISIONS.md). When the
extraction is unfrozen, both should use one schema module (the unapplied proposal already contains one).
