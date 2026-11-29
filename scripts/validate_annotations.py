"""Validate verified gloss/Urdu annotations and (optionally) write the closed-set sentence bank.

Checks: missing sentence IDs, duplicate or conflicting annotations, empty gloss sequences, invalid tokens, missing
Urdu for sentence-bank entries, Unicode problems, unknown clip IDs in clip overrides (with --manifest), and which
manifest sentences have no annotation. Exit code 1 when the annotations are invalid.

Example:
  python scripts/validate_annotations.py --dataset-name psl --annotations psl_sentences.csv --annotations psl_clip_overrides.csv \\
      --manifest /kaggle/working/manifests/psl_improved.jsonl --write-sentence-bank /kaggle/working/manifests/psl_sentence_bank.jsonl
"""

import argparse
import json
import sys

from script_setup import configure_logging

from raabta_mvs.annotation_loading import AnnotationError, build_sentence_bank, find_unknown_override_clips, load_annotations, save_sentence_bank
from raabta_mvs.dataset_manifest import load_manifest


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--annotations", required=True, action="append")
    parser.add_argument("--manifest", help="Dataset manifest to check clip overrides and annotation coverage against.")
    parser.add_argument("--write-sentence-bank", help="Write the closed-set sentence bank (.jsonl) here.")
    parser.add_argument("--no-urdu-required", action="store_true", help="For datasets without Urdu (Isharah).")
    parsed = parser.parse_args(arguments)
    try:
        annotations = load_annotations(parsed.annotations, parsed.dataset_name, require_urdu=not parsed.no_urdu_required)
    except AnnotationError as error:
        print(error)
        return 1
    report = annotations.describe()
    if parsed.manifest:
        entries = [entry for entry in load_manifest(parsed.manifest) if entry["dataset_name"] == parsed.dataset_name]
        report["unknown_override_clip_ids"] = find_unknown_override_clips(annotations, {entry["clip_id"] for entry in entries})
        report["manifest_sentences_without_annotation"] = sorted({e["sentence_id"] for e in entries} - set(annotations.variants_by_sentence))
        if report["unknown_override_clip_ids"]:
            print(f"ERROR: clip overrides for clips not in the manifest: {report['unknown_override_clip_ids'][:20]}")
    if parsed.write_sentence_bank:
        bank = build_sentence_bank(annotations)
        save_sentence_bank(bank, parsed.write_sentence_bank)
        report["sentence_bank_entries"] = len(bank)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 1 if report.get("unknown_override_clip_ids") else 0


if __name__ == "__main__":
    sys.exit(main())
