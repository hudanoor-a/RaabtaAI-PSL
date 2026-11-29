# Dataset schema: poses, annotations, manifest, splits

## Pose inputs (read by `raabta_mvs.pose_loading`)

| Layout | Recognised by | Metadata available |
| --- | --- | --- |
| `raabta_clip_folder` (extraction faacf89) | `<id>/<id>.npy` with `extraction_report.json` | signer/sentence/repetition, container FPS, frame size, settings used, quality, hand provenance |
| `flat_npy` (earlier extractions) | any other `*.npy` (T, 1662) | identity from the path (default patterns `SS_CC[_RR]`, `SS/CC`, `signerN/.../CC`, or `--clip-name-pattern`); no FPS, size or provenance |

Failed clips listed in an extraction's `clip_reports.jsonl` are kept as `extraction_failed`. Arrays that are not (T>0, 1662)
are reported as incompatible, never reshaped. Duplicate identities stop manifest building unless explicitly allowed.

## Annotations (UTF-8 CSV/TSV/JSONL; templates in `templates/`)

Sentence level: `dataset_name, sentence_id, gloss_sequence, urdu_text[, variant_id][, is_training_default][, verified_by][, notes]`.
Clip override: `dataset_name, clip_id, gloss_sequence[, urdu_text]` (a verified signer variation of one recording).
`gloss_sequence`: JSON list or space-separated tokens without spaces inside tokens. Precedence: clip override →
sentence training-default variant → error. Every variant of a sentence must carry the same verified Urdu.
Validation reports: missing IDs, duplicates and conflicts, empty sequences, invalid tokens, missing Urdu, encoding
damage (U+FFFD, invalid UTF-8), unknown override clip IDs. Glosses are never derived from Urdu text.

Isharah: format not in the repository → describe it with `templates/isharah_annotation_mapping.TEMPLATE.yaml`
(path, delimiter, gloss separator, column names). Without it, Isharah pretraining stops with a clear error.

Sentence bank (`.jsonl`): `{"sentence_id", "variant_id", "gloss_sequence", "urdu_text"}` per distinct variant.

## Manifest (`build_dataset_manifest.py` → `<name>.jsonl` + `<name>_summary.json`)

One line per intended clip: identity (`dataset_name, clip_id, signer_id, sentence_id, repetition_id`), `status`
(available / extraction_failed / unreadable), `layout`, `extraction_label`, pose/hand-source/report paths, FPS,
frame size, `gloss_sequence`, `urdu_text`, `annotation_status`, `annotation_provenance`, downstream `quality`
metrics and provisional `quality_tier`. Paths are absolute; `data.pose_path_remapping` maps moved mounts.
Sentence IDs are normalised (`"07"` → `"7"`) so differently padded sources join.

## Split manifest (`create_dataset_splits.py`)

`{format_version, dataset_name, protocol, seed, folds: [{fold_index, signers{train,validation,test}, clips{...},
clip_counts[, held_out_sentences, unseen_sentence_gloss_report]}], split_hash}`. Failed clips are assigned to their
signer's partition (evaluation counts them). The hash is verified on load; edited files are refused.
