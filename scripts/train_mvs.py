"""Train RaabtaMVS: PSL from scratch, Isharah pretraining, PSL transfer fine-tuning, or Isharah intermediate training.

The mode and dataset come from the configuration (experiment.training_mode). Three DIFFERENT ways to start from a
checkpoint:
  --resume-checkpoint PATH     continue the SAME experiment exactly (optimizer, scheduler, scaler, RNG, epoch); overrides
                               may change e.g. the batch size after an out-of-memory error (the change is recorded)
  --initialize-from PATH       start a new experiment from all model weights (same vocabulary and feature schema)
  transfer.source_checkpoint_path (config)  psl_transfer / isharah_intermediate: copy the encoder only, new head
After training, best.pt is evaluated on VALIDATION (rejection thresholds calibrated there) unless
--skip-validation-evaluation. The test partition is evaluated separately and once, with scripts/evaluate_mvs.py.

Examples:
  python scripts/train_mvs.py --config configs/mvs_training.yaml --override data.manifest_path=M --override data.split_manifest_path=S
  python scripts/train_mvs.py --config configs/mvs_psl_transfer.yaml --override transfer.source_checkpoint_path=.../best.pt ...
  python scripts/train_mvs.py --config configs/mvs_training.yaml --resume-checkpoint .../MVS-1_PSL_SCRATCH/checkpoints/last.pt ...
"""

import argparse
import json
import sys
import time
from pathlib import Path

from script_setup import configure_logging

from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.evaluation import evaluate_partition
from raabta_mvs.experiment_pipeline import run_experiment
from raabta_mvs.training import select_device


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[], help="section.key=value (repeatable)")
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--initialize-from")
    parser.add_argument("--session-deadline-minutes", type=float, help="Save last.pt and stop before this many minutes from now.")
    parser.add_argument("--skip-validation-evaluation", action="store_true")
    parsed = parser.parse_args(arguments)
    if parsed.resume_checkpoint and parsed.initialize_from:
        parser.error("--resume-checkpoint and --initialize-from are different operations; give one.")
    configuration = load_training_configuration(parsed.config, parsed.override)
    deadline = time.time() + 60 * parsed.session_deadline_minutes if parsed.session_deadline_minutes else None
    result = run_experiment(configuration, parsed.resume_checkpoint, parsed.initialize_from, deadline)
    print(json.dumps(result["summary"], indent=1))
    folder = Path(configuration["experiment"]["output_root"]) / configuration["experiment"]["name"]
    best = folder / "checkpoints" / "best.pt"
    if result["summary"]["status"] == "completed" and not parsed.skip_validation_evaluation and best.exists():
        device = str(select_device(configuration["training"]["device"]))
        metrics = evaluate_partition(best, configuration["data"]["manifest_path"], configuration["data"]["split_manifest_path"], "validation",
                                     folder / "evaluation", configuration["data"]["sentence_bank_path"], device=device,
                                     calibrate_rejection=result["sentence_bank_source"] not in ("gloss recognition", "none (no Urdu text in the annotations)"),
                                     use_beam_search=configuration["decoding"]["beam_search"]["enabled"],
                                     beam_width=configuration["decoding"]["beam_search"]["beam_width"],
                                     token_pruning_top_k=configuration["decoding"]["beam_search"]["token_pruning_top_k"],
                                     cache_folder=configuration["data"]["cache_folder"],
                                     pose_path_remapping=configuration["data"]["pose_path_remapping"])
        print(json.dumps({"validation_wer_greedy": metrics["recognition_greedy"]["word_error_rate"],
                          "validation_sentence": (metrics.get("sentence") or {}).get("end_to_end_sentence_accuracy")}, indent=1))
    return 0 if result["summary"]["status"] in ("completed", "stopped_for_session_deadline") else 1


if __name__ == "__main__":
    sys.exit(main())
