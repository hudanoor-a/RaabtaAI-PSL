"""Build the dataset manifest (pose-clip inventory joined with verified annotations) for ONE dataset.

Reads extracted poses from one or more roots (attached Kaggle datasets), in the raabta clip-folder layout or as flat
.npy files, plus optional annotations; writes <output>.jsonl and <output>_summary.json. Clips whose extraction failed
stay in the manifest (status extraction_failed) so evaluation can count them.

Examples:
  python scripts/build_dataset_manifest.py --dataset-name psl --pose-root /kaggle/input/psl-pose-signer01 \\
      --pose-root /kaggle/input/psl-pose-signer02 --extraction-label improved \\
      --annotations /kaggle/input/psl-annotations/psl_sentences.csv --output /kaggle/working/manifests/psl_improved.jsonl
  python scripts/build_dataset_manifest.py --dataset-name isharah --pose-root /kaggle/input/isharah1000-pose \\
      --extraction-label previous --isharah-annotation-mapping configs/isharah_annotation_mapping.yaml \\
      --output /kaggle/working/manifests/isharah_previous.jsonl
"""

import argparse
import json
import sys

from script_setup import configure_logging

from raabta_mvs.annotation_loading import AnnotationError, load_annotations, load_isharah_annotations
from raabta_mvs.dataset_manifest import build_manifest_entries, write_manifest
from raabta_mvs.pose_loading import discover_pose_clips, drop_failures_that_were_later_written

IDENTIFIER_WIDTHS = {"isharah": {"signer": 2, "sentence": 4}, "psl": {"signer": 2, "sentence": 2}, "arsl": {"signer": 2, "sentence": 2}}


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-name", required=True, choices=sorted(IDENTIFIER_WIDTHS))
    parser.add_argument("--pose-root", required=True, action="append", help="Folder with extracted poses (repeat for several datasets).")
    parser.add_argument("--extraction-label", required=True, help="Name of this extraction version, e.g. previous or improved.")
    parser.add_argument("--clip-name-pattern", help="Regex with (?P<signer>..) and (?P<sentence>..) [(?P<repetition>..)] for flat .npy files.")
    parser.add_argument("--annotations", action="append", default=[], help="Verified annotation CSV/JSONL (repeatable).")
    parser.add_argument("--isharah-annotation-mapping", help="YAML describing Isharah's annotation columns (see templates/).")
    parser.add_argument("--output", required=True, help="Manifest .jsonl to write.")
    parser.add_argument("--skip-quality-metrics", action="store_true", help="Do not read every clip (faster; no quality tiers).")
    parser.add_argument("--allow-duplicate-identities", action="store_true", help="Report duplicates but keep going (first one wins).")
    parsed = parser.parse_args(arguments)
    records, problems = discover_pose_clips(parsed.pose_root, parsed.dataset_name, parsed.extraction_label, parsed.clip_name_pattern,
                                            IDENTIFIER_WIDTHS[parsed.dataset_name])
    records = drop_failures_that_were_later_written(records)
    for problem in problems[:50]:
        print("PROBLEM:", problem)
    duplicates = [problem for problem in problems if problem.startswith("duplicate")]
    if duplicates and not parsed.allow_duplicate_identities:
        print(f"{len(duplicates)} duplicate clip identities: resolve them (or pass --allow-duplicate-identities).")
        return 1
    if duplicates:
        seen, kept = set(), []
        for record in records:
            if record.status == "available" and record.identity_key in seen:
                continue
            seen.add(record.identity_key)
            kept.append(record)
        records = kept
    annotations = None
    try:
        if parsed.isharah_annotation_mapping:
            import yaml
            with open(parsed.isharah_annotation_mapping, encoding="utf-8") as handle:
                annotations = load_isharah_annotations(yaml.safe_load(handle), parsed.dataset_name)
        elif parsed.annotations:
            annotations = load_annotations(parsed.annotations, parsed.dataset_name, require_urdu=parsed.dataset_name == "psl")
    except AnnotationError as error:
        print(error)
        return 1
    entries = build_manifest_entries(records, annotations, compute_quality=not parsed.skip_quality_metrics)
    summary = write_manifest(entries, parsed.output)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    if annotations is None:
        print("NOTE: no annotations given: this manifest supports extraction validation, not training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
