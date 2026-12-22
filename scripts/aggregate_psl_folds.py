"""Pool test predictions for the six fixed PSL signer folds using corpus edit counts."""

import argparse
import json
from pathlib import Path
from statistics import mean

from script_setup import configure_logging

from raabta_mvs.dataset_manifest import load_manifest
from raabta_mvs.dataset_splitting import load_split_manifest, validate_psl_six_fold
from raabta_mvs.metrics import compute_corpus_word_error_rate, compute_grouped_word_error_rate


def aggregate(manifest_path: Path, split_path: Path, prediction_files: list[Path]) -> dict:
    entries = [entry for entry in load_manifest(manifest_path) if entry["dataset_name"] == "psl"]
    split = load_split_manifest(split_path, entries)
    validate_psl_six_fold(split, entries)
    inventory = {entry["clip_id"]: entry for entry in entries}
    rows = []
    for fold, path in zip(split["folds"], prediction_files, strict=True):
        predictions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if sorted(row["clip_id"] for row in predictions) != fold["clips"]["test"]:
            raise ValueError(f"{path}: expected exactly the intended test clips of fold {fold['fold_index']}.")
        for row in predictions:
            entry = inventory[row["clip_id"]]
            if (row["fold_index"] != fold["fold_index"] or row["split_hash"] != split["split_hash"]
                    or row["signer_id"] != entry["signer_id"]
                    or row["annotated"] != (entry["annotation_status"] == "verified")
                    or row["reference_glosses"] != (entry.get("gloss_sequence") or [])):
                raise ValueError(f"{path}: fold, signer or reference mismatch for {row['clip_id']}.")
            if row["status"] == "failed_input" and (row["predicted_glosses"] or row["beam_glosses"]):
                raise ValueError(f"{path}: failed input {row['clip_id']} must have an empty hypothesis.")
        rows.extend(predictions)

    annotated = [row for row in rows if row["annotated"]]
    references = [row["reference_glosses"] for row in annotated]
    per_signer = compute_grouped_word_error_rate(annotated, "signer_id")
    for signer in range(1, 13):
        clips = [row for row in rows if row["signer_id"] == signer]
        failures = sum(row["status"] == "failed_input" for row in clips)
        per_signer.setdefault(str(signer), compute_corpus_word_error_rate([], [])).update(
            intended_clips=len(clips), failed_inputs=failures, coverage=(len(clips) - failures) / len(clips))
    signer_rates = [values["word_error_rate"] for values in per_signer.values() if values["word_error_rate"] is not None]
    failures = sum(row["status"] == "failed_input" for row in rows)
    report = {"split_hash": split["split_hash"], "intended_clips": len(rows), "annotated_clips": len(annotated),
              "failed_inputs": failures, "coverage": (len(rows) - failures) / len(rows),
              "recognition_greedy": compute_corpus_word_error_rate(references, [row["predicted_glosses"] for row in annotated]),
              "macro_signer_wer": mean(signer_rates) if signer_rates else None, "signers_with_scorable_wer": len(signer_rates),
              "per_signer": per_signer}
    if annotated and all(row["beam_glosses"] is not None for row in annotated):
        report["recognition_beam_search"] = compute_corpus_word_error_rate(references, [row["beam_glosses"] for row in annotated])
    return report


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs=6, required=True, help="Six test predictions.jsonl files in fold order 0–5.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = aggregate(args.manifest, args.split_manifest, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
