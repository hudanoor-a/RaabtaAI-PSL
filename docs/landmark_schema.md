# Landmark schema

## Raw row (`raw_holistic_1662_v1`, verified in `flatten_holistic_results`)

| Component | Landmarks | Values each | Values | First value | First joint |
| --- | --- | --- | --- | --- | --- |
| body (MediaPipe Pose) | 33 | x, y, z, visibility | 132 | 0 | 0 |
| left hand | 21 | x, y, z | 63 | 132 | 33 |
| right hand | 21 | x, y, z | 63 | 195 | 54 |
| face (mesh, refined) | 468 | x, y, z | 1404 | 258 | 75 |
| total | 543 | | 1662 | | |

- float32; a part not detected is stored as zeros (validity comes from masks).
- x, y normalised to frame width / height (different units on non-square frames → aspect correction downstream);
  z per component, not comparable across components (XY is the default; XYZ is ablation R6 and is not a unified 3D skeleton).
- `refine_face_landmarks: true` gives 478 points; 468–477 (irises) are dropped.
- Left/right: anatomical (the signer's). `left_hand` is cropped from pose landmark 15 (left wrist); the extraction
  measures this per run; validation reports `hand_slot_matches_expected_pose_wrist_fraction`.
- `hand_source.npy` (current extraction only): 0 missing, 1 Holistic, 2 MediaPipe Hands recovery; 3 (interpolation) is
  reserved for derived artifacts and only appears after optional downstream interpolation.

Part-mask order: body, left_hand, right_hand, face. Masks are inferred downstream (DECISIONS.md #4) and kept as:
detector observations (`observed_joint_mask`), usable derived landmarks (`joint_mask`, after optional interpolation),
and sequence padding (`padding_mask`, collation).

## Compact 89-joint selection (`compact_89_landmarks`) — PROVISIONAL

Not an existing project decision: no 89-joint list existed in the repository.

| Part | Count | Indices |
| --- | --- | --- |
| body | 27 | pose 0–26 (all but ankles, heels, foot indices); knees 25–26 are masked when not visible |
| left hand | 21 | all |
| right hand | 21 | all |
| face | 20 | mouth 61, 291, 0, 17, 13, 14 · right eye 33, 133, 159, 145 · left eye 263, 362, 386, 374 · right brow 70, 105, 107 · left brow 300, 334, 336 |

The face points are the 22 points `overlay_rendering.py` marks as the training face schema, minus forehead (10) and chin
(152), which a covered face does not provide. Other selections: `full_543_landmarks`, `hands_and_body` (69), `hands_only` (42).
Bone edges: MediaPipe POSE_CONNECTIONS restricted to the selected body joints, and HAND_CONNECTIONS; no face edges.

The optional downstream encoder uses topology `compact_89_v1`. It preserves the order above and adds
self connections, anatomical wrist-to-hand-root bridges, and face links defined in
`src/raabta_mvs/graph_encoder.py`. It reshapes the standardized global coordinate columns from
`[batch, time, joints * coordinates]` to `[batch, time, joints, coordinates]` and uses the separate
binary joint-validity columns. Each block uses anatomical adjacency plus a rank-8 learned
channel-wise refinement. Masked mean pooling produces one embedding per frame. The existing
linear model continues to consume all feature columns. Report this difference in model comparisons.
