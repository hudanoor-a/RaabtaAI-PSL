"""Compare test-time speed variants on the VALIDATION partition of a trained fold (greedy WER, overall and per signer).

Every clip runs once per speed in SPEEDS; each variant then combines a subset (evaluation.combine_speed_outputs).
Validation only: the variant is chosen here, then applied unchanged to validation and test in the next training run.

Example: python scripts/compare_test_time_speeds.py --checkpoint .../best.pt --manifest m.jsonl --split s.json --output out.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from script_setup import configure_logging

import torch

from raabta_mvs.ctc_decoding import greedy_decode
from raabta_mvs.dataset import PreparedSequenceStore
from raabta_mvs.dataset_manifest import load_manifest, remap_pose_paths
from raabta_mvs.dataset_splitting import load_split_manifest, select_fold
from raabta_mvs.evaluation import change_speed, combine_speed_outputs, load_model_bundle, run_model_on_sequence
from raabta_mvs.metrics import compute_corpus_word_error_rate

SPEEDS = (0.5, 0.67, 0.75, 1.0, 1.33, 1.5, 2.0)
VARIANTS = {"speed_1.0": ((1.0,), "average"),
            "average_0.75_1_1.33": ((0.75, 1.0, 1.33), "average"), "average_0.5_to_2": ((0.5, 0.75, 1.0, 1.33, 2.0), "average"),
            "confident_0.75_1_1.33": ((0.75, 1.0, 1.33), "most_confident"), "confident_0.5_to_2": ((0.5, 0.67, 1.0, 1.5, 2.0), "most_confident"),
            "speed_0.5": ((0.5,), "average"), "speed_0.67": ((0.67,), "average"), "speed_0.75": ((0.75,), "average"),
            "speed_1.33": ((1.33,), "average"), "speed_1.5": ((1.5,), "average"), "speed_2.0": ((2.0,), "average")}


def compare(checkpoint, manifest, split, partition, cache_folder, remapping, device, limit=None) -> dict:
    bundle = load_model_bundle(checkpoint, device)
    entries = remap_pose_paths([e for e in load_manifest(manifest) if e["dataset_name"] == "psl"], remapping)
    fold = select_fold(load_split_manifest(split, entries), bundle.metadata["fold_index"])
    by_id = {e["clip_id"]: e for e in entries}
    store = PreparedSequenceStore(bundle.preprocessing, cache_folder, bundle.schema.use_recovered_hands)
    rows = defaultdict(list)
    for entry in [by_id[c] for c in fold["clips"][partition]][:limit]:
        sequence, _ = store.prepare(entry)
        outputs = {}
        if sequence is not None:
            for speed in SPEEDS:
                log_probabilities, length, _ = run_model_on_sequence(bundle, change_speed(sequence, speed))
                outputs[speed] = (speed, log_probabilities, length)
        for name, (speeds, mode) in VARIANTS.items():
            hypothesis = []
            if outputs:
                combined, length = combine_speed_outputs([outputs[s] for s in speeds], mode)
                hypothesis = bundle.vocabulary.decode(greedy_decode(combined[:, None, :], torch.tensor([length]))[0])
            rows[name].append((str(entry["signer_id"]), entry["gloss_sequence"], hypothesis))
    report = {}
    for name, values in rows.items():
        by_signer = defaultdict(lambda: ([], []))
        for signer, reference, hypothesis in values:
            by_signer[signer][0].append(reference)
            by_signer[signer][1].append(hypothesis)
        report[name] = {"all": compute_corpus_word_error_rate([v[1] for v in values], [v[2] for v in values])["word_error_rate"],
                        **{signer: compute_corpus_word_error_rate(*pair)["word_error_rate"] for signer, pair in sorted(by_signer.items())}}
    return report


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("checkpoint", "manifest", "split", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--partition", default="validation")
    parser.add_argument("--cache-folder")
    parser.add_argument("--remapping", default="{}")
    parser.add_argument("--limit", type=int)
    parsed = parser.parse_args(arguments)
    report = compare(parsed.checkpoint, parsed.manifest, parsed.split, parsed.partition, parsed.cache_folder, json.loads(parsed.remapping),
                     "cuda" if torch.cuda.is_available() else "cpu", parsed.limit)
    Path(parsed.output).write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, values in report.items():
        print("TTA", name, json.dumps(values), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
