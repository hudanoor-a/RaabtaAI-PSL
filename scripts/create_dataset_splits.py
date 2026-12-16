"""Create a signer-independent split manifest (or grouped cross-validation folds / unseen-sentence protocols).

Group sizes adapt to the actual number of signers (default 7/2/3 for 12). Balancing uses only the inventory. Leakage
(signer, clip, duplicate source) is checked before writing. Use the SAME split file for every PSL comparison.

Examples:
  python scripts/create_dataset_splits.py --manifest psl_improved.jsonl --dataset-name psl --protocol signer_independent \\
      --output splits/psl_signer_independent.json
  python scripts/create_dataset_splits.py --manifest psl_improved.jsonl --dataset-name psl --protocol grouped_cross_validation \\
      --folds 4 --output splits/psl_4fold.json
  python scripts/create_dataset_splits.py --manifest psl_previous.jsonl --dataset-name psl \
      --fold-file configs/psl_three_fold_signers.json --output splits/psl_three_fold.json
"""

import argparse
import json
import sys

from script_setup import configure_logging

from raabta_mvs.dataset_manifest import load_manifest
from raabta_mvs.dataset_splitting import create_split_from_fold_file, create_split_manifest, write_split_manifest


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--protocol", default="signer_independent",
                        choices=("signer_independent", "grouped_cross_validation", "unseen_sentence", "unseen_signer_and_sentence"))
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--validation-signers", type=int)
    parser.add_argument("--test-signers", type=int)
    parser.add_argument("--held-out-sentence-fraction", type=float, default=0.2)
    parser.add_argument("--fold-file", help="hand-made signer folds (JSON); overrides --protocol, --folds and --seed")
    parser.add_argument("--output", required=True)
    parsed = parser.parse_args(arguments)
    if parsed.fold_file:
        manifest = create_split_from_fold_file(load_manifest(parsed.manifest), parsed.dataset_name, parsed.fold_file)
    else:
        manifest = create_split_manifest(load_manifest(parsed.manifest), parsed.dataset_name, parsed.protocol, parsed.seed, parsed.folds,
                                         parsed.validation_signers, parsed.test_signers, parsed.held_out_sentence_fraction)
    write_split_manifest(manifest, parsed.output)
    print(json.dumps({"split_hash": manifest["split_hash"], "folds": [{"fold_index": fold["fold_index"], "signers": fold["signers"],
                                                                       "clip_counts": fold["clip_counts"]} for fold in manifest["folds"]]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
