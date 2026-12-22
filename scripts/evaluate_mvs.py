"""Evaluate a checkpoint on the validation or test partition of its split.

Every intended clip is counted (failed extractions are failed inputs). Rejection thresholds can only be calibrated on
validation (--calibrate-rejection); pass the resulting rejection_calibration.json to the test evaluation unchanged.

Examples:
  python scripts/evaluate_mvs.py --checkpoint EXP/checkpoints/best.pt --manifest M --split-manifest S --partition validation \\
      --output-folder EXP/evaluation --calibrate-rejection
  python scripts/evaluate_mvs.py --checkpoint EXP/checkpoints/best.pt --manifest M --split-manifest S --partition test \\
      --output-folder EXP/evaluation --rejection-calibration-file EXP/evaluation/validation/rejection_calibration.json
"""

import argparse
import json
import sys

from script_setup import configure_logging

from raabta_mvs.evaluation import evaluate_partition
from raabta_mvs.sentence_matching import load_rejection_settings


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--partition", required=True, choices=("validation", "test", "train"))
    parser.add_argument("--output-folder", required=True)
    parser.add_argument("--sentence-bank", help="Override the sentence bank stored in the checkpoint.")
    parser.add_argument("--rejection-calibration-file", help="rejection_calibration.json produced on validation.")
    parser.add_argument("--calibrate-rejection", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-beam-search", action="store_true")
    parser.add_argument("--beam-width", type=int)
    parser.add_argument("--token-pruning-top-k", type=int)
    parser.add_argument("--cache-folder")
    parsed = parser.parse_args(arguments)
    rejection = load_rejection_settings(parsed.rejection_calibration_file) if parsed.rejection_calibration_file else None
    metrics = evaluate_partition(parsed.checkpoint, parsed.manifest, parsed.split_manifest, parsed.partition, parsed.output_folder,
                                 parsed.sentence_bank, rejection, parsed.device, False if parsed.no_beam_search else None,
                                 parsed.beam_width, parsed.token_pruning_top_k,
                                 calibrate_rejection=parsed.calibrate_rejection, cache_folder=parsed.cache_folder)
    summary = {"partition": parsed.partition, "intended_clips": metrics["intended_clips"], "failed_inputs": metrics["failed_inputs"],
               "wer_greedy": metrics["recognition_greedy"]["word_error_rate"],
               "wer_beam": (metrics["recognition_beam_search"] or {}).get("word_error_rate"),
               "sentence": {key: value for key, value in (metrics.get("sentence") or {}).items() if key != "per_sentence"},
               "rejection_thresholds_calibrated": metrics["rejection_thresholds_calibrated"]}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
