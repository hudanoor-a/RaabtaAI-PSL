"""Train one PSL signer fold, then evaluate its best.pt on validation and test with the same code (greedy and beam).

Used by the fold notebooks, which may start two of these at once on a two-GPU session (CUDA_VISIBLE_DEVICES=0 and 1).
Writes the experiment folder under --output-root and copies fold<k>_summary.json and fold<k>_plots/ to --publish-folder.

Example:
  python scripts/run_psl_fold.py --fold 1 --config configs/mvs_training_folds.yaml --manifest psl_previous.jsonl \\
      --split psl_three_fold_split.json --sentence-bank psl_sentence_bank.jsonl --exclusions configs/psl_label_exclusions.csv \\
      --output-root /kaggle/working/raabta_mvs --publish-folder /kaggle/working --override data.num_workers=2
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from script_setup import configure_logging

from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.experiment_pipeline import run_experiment
from raabta_mvs.fold_evaluation import evaluate_fold


def run_fold(fold: int, config: str, manifest: str, split: str, sentence_bank: str, exclusions: str, output_root: str, publish_folder: str,
             overrides: list[str] | None = None, deadline_at: float | None = None, evaluation_clip_limit: int | None = None,
             device: str | None = None, name: str | None = None, publish_prefix: str | None = None, cache_folder: str | None = None,
             require_fresh_start: bool = False) -> dict:
    """`name` (default PSL_STJA_FOLD<fold>) is the experiment folder under `output_root`; give each arm of a comparison
    its own. `publish_prefix` (default fold<fold>) names the published summary, plots and log copies.
    `require_fresh_start` refuses an experiment folder that already holds checkpoints (no silent mixing of runs)."""
    import torch
    name = name or f"PSL_STJA_FOLD{fold}"
    publish_prefix = publish_prefix or f"fold{fold}"
    cache_folder = cache_folder or f"{output_root}/cache"
    experiment = Path(output_root) / name
    if require_fresh_start and any((experiment / "checkpoints").glob("*.pt")):
        raise RuntimeError(f"{experiment} already holds checkpoints: this run must start from scratch in an empty folder.")
    configuration = load_training_configuration(config, [
        f"experiment.name={name}", f"experiment.output_root={output_root}", f"data.manifest_path={manifest}",
        f"data.split_manifest_path={split}", f"data.fold_index={fold}", f"data.sentence_bank_path={sentence_bank}",
        f"data.label_exclusion_list_path={exclusions}", f"data.cache_folder={cache_folder}"] + list(overrides or []))
    started = time.time()
    result = run_experiment(configuration, session_deadline_at=deadline_at)
    print("TRAINING", json.dumps(result["summary"]), flush=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    common = dict(device=device, cache_folder=cache_folder, pose_path_remapping=configuration["data"]["pose_path_remapping"],
                  maximum_clips=evaluation_clip_limit, training_summary=result["summary"],
                  test_time_speeds=configuration["decoding"]["test_time_speeds"],
                  test_time_combination=configuration["decoding"]["test_time_combination"])
    bank_matcher = configuration["decoding"]["bank_matcher"]
    try:
        summary = evaluate_fold(experiment, manifest, split, sentence_bank, exclusions, bank_matcher=bank_matcher, **common)
    except Exception as error:   # the matcher is an extra score: never lose the model's own evaluation to it
        if not bank_matcher.get("enabled"):
            raise
        print(f"BANK MATCHER FAILED ({type(error).__name__}: {error}); evaluating best.pt again without it", flush=True)
        summary = evaluate_fold(experiment, manifest, split, sentence_bank, exclusions, bank_matcher=None, **common)
        summary["bank_matcher_error"] = f"{type(error).__name__}: {error}"
    summary.update(experiment_name=name, wall_seconds=round(time.time() - started, 1), training_summary=result["summary"],
                   repository_commit=os.environ.get("RAABTA_REPOSITORY_COMMIT"), configuration_file=str(config),
                   overrides=list(overrides or []))
    (experiment / "evaluation" / "fold_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    publish = Path(publish_folder)
    publish.mkdir(parents=True, exist_ok=True)
    (publish / f"{publish_prefix}_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copytree(experiment / "plots", publish / f"{publish_prefix}_plots", dirs_exist_ok=True)
    shutil.copyfile(experiment / "evaluation" / "plots" / "final_wer_by_signer.png", publish / f"{publish_prefix}_plots" / "final_wer_by_signer.png")
    for partition in ("validation", "test"):
        part = summary[partition]
        bank = part.get("bank_sentence") or {}
        matcher = part.get("bank_matcher") or {}
        print(f"{publish_prefix} {partition} signers {summary['signers'][partition]}: WER greedy {part['wer_greedy']} beam {part['wer_beam']} | "
              f"verified greedy {part['verified_wer_greedy']} beam {part['verified_wer_beam']} | per signer {part['per_signer_wer_greedy']} | "
              f"bank sentence {bank.get('wer')} | bank + matcher {matcher.get('bank_plus_matcher_wer')}", flush=True)
    print("RESULT", json.dumps({"run": publish_prefix, "experiment": name, "fold": fold, "status": summary["training_status"],
                                "best_epoch": summary["best_epoch"], "epochs_run": summary["epochs_run"],
                                "validation_wer": summary["validation"]["wer_greedy"], "test_wer": summary["test"]["wer_greedy"],
                                "wall_seconds": summary["wall_seconds"]}), flush=True)
    return summary


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("config", "manifest", "split", "sentence-bank", "exclusions", "output-root", "publish-folder"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--deadline-at", type=float)
    parser.add_argument("--evaluation-clip-limit", type=int)
    parser.add_argument("--name", help="experiment folder name (default PSL_STJA_FOLD<fold>)")
    parser.add_argument("--publish-prefix", help="prefix of the published files (default fold<fold>)")
    parser.add_argument("--cache-folder", help="prepared-clip cache (default <output-root>/cache)")
    parser.add_argument("--require-fresh-start", action="store_true", help="refuse an experiment folder that already holds checkpoints")
    parsed = parser.parse_args(arguments)
    run_fold(parsed.fold, parsed.config, parsed.manifest, parsed.split, parsed.sentence_bank, parsed.exclusions, parsed.output_root,
             parsed.publish_folder, parsed.override, parsed.deadline_at, parsed.evaluation_clip_limit, name=parsed.name,
             publish_prefix=parsed.publish_prefix, cache_folder=parsed.cache_folder, require_fresh_start=parsed.require_fresh_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
