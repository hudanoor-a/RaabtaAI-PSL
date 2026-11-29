"""Compare a PREVIOUS and an IMPROVED pose extraction (PSL, ArabSign/arsl, Isharah), per dataset and combined.

Reads extracted poses only (never runs MediaPipe). For each dataset in the specification: per-clip metrics of both
versions, paired clip comparisons, per-signer and dataset-level summaries, visual skeleton comparisons; then a combined
summary over all datasets. Metrics the data cannot support are reported as unavailable, never estimated.

Specification (YAML or JSON), any subset of datasets; either version may be omitted (single-version validation):
  output_folder: /kaggle/working/pose_validation
  maximum_clips_per_signer: null      # e.g. 20 for a quick seeded sample
  visual_examples_per_kind: 3
  seed: 20261125
  datasets:
    psl:     {previous_roots: [...], improved_roots: [...], previous_clip_name_pattern: null, improved_clip_name_pattern: null}
    arsl:    {previous_roots: [...], improved_roots: [...]}
    isharah: {previous_roots: [...], improved_roots: [...]}

Example:
  python scripts/compare_pose_extractions.py --specification configs/pose_validation.yaml
"""

import argparse
import json
import sys

from script_setup import configure_logging

from raabta_mvs.pose_validation_runner import run_pose_validation


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specification", required=True)
    parsed = parser.parse_args(arguments)
    import yaml
    with open(parsed.specification, encoding="utf-8") as handle:
        specification = yaml.safe_load(handle)
    result = run_pose_validation(specification)
    print(json.dumps(result["combined_summary"], indent=1, default=str)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
