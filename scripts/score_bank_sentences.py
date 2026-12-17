"""Score every bank sentence for every clip of a fold's validation and test partitions with a saved checkpoint (CPU).

Why: predictions.jsonl keeps only the best and second-best sentence scores, which is not enough to rebuild the
no-match rule with a sentence taken out of the bank (the open-set proxy in scripts/stable_rejection.py). Nothing is
trained and nothing in the model's output changes: this is the same path as evaluation.evaluate_partition
(PreparedSequenceStore.prepare -> run_model_at_speeds at speed 1.0 -> greedy -> SentenceBank.score).

Output: one JSON line per clip with the CTC log-likelihood of every bank sentence (best variant, no length
normalisation), the output length, the greedy glosses, and a check against the saved prediction (same best sentence,
same greedy glosses, per-frame score difference).

  python scripts/score_bank_sentences.py --run-folder RUN/raabta_mvs/PSL_V3_A2_FOLD1 --manifest psl_previous.jsonl \\
      --sentence-bank psl_sentence_bank.jsonl --pose-root /home/ubuntu/data/raabta-psl --output scores_fold1.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))


def relative_pose_path(landmark_path: str) -> Path:
    parts = Path(landmark_path).parts
    return Path(*parts[max(index for index, part in enumerate(parts) if part == "psl"):])


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-folder", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sentence-bank", required=True)
    parser.add_argument("--pose-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--partitions", default="validation,test")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parsed = parser.parse_args(arguments)

    import torch
    torch.set_num_threads(parsed.threads)
    from raabta_mvs.annotation_loading import load_sentence_bank
    from raabta_mvs.ctc_decoding import greedy_decode
    from raabta_mvs.dataset import PreparedSequenceStore
    from raabta_mvs.evaluation import load_model_bundle, run_model_at_speeds
    from raabta_mvs.sentence_matching import SentenceBank

    run = Path(parsed.run_folder)
    bundle = load_model_bundle(run / "checkpoints" / "best.pt", "cpu")
    bank = SentenceBank(load_sentence_bank(parsed.sentence_bank), bundle.vocabulary)
    store = PreparedSequenceStore(bundle.preprocessing, None, bundle.schema.use_recovered_hands)
    manifest = {row["clip_id"]: row for row in map(json.loads, Path(parsed.manifest).read_text(encoding="utf-8").splitlines())
                if row.get("dataset_name") == "psl"}
    started, done = time.time(), 0
    with Path(parsed.output).open("w", encoding="utf-8") as handle:
        for partition in parsed.partitions.split(","):
            saved = [json.loads(line) for line in (run / "evaluation" / partition / "predictions.jsonl").open(encoding="utf-8")]
            for row in saved[:parsed.limit] if parsed.limit else saved:
                entry = dict(manifest[row["clip_id"]])
                entry["landmark_path"] = str(Path(parsed.pose_root) / relative_pose_path(entry["landmark_path"]))
                out = {"partition": partition, "clip_id": row["clip_id"], "signer_id": row["signer_id"],
                       "reference_sentence_id": str(row["reference_sentence_id"]), "reference_glosses": row["reference_glosses"],
                       "annotated": row.get("annotated"), "quality_tier": row.get("quality_tier"),
                       "saved_status": row.get("status"), "saved_rejection_reason": row.get("rejection_reason"),
                       "saved_best_sentence_id": row.get("best_candidate_sentence_id"),
                       "saved_per_frame": (row.get("signals") or {}).get("best_candidate_log_probability_per_output_frame"),
                       "saved_margin": (row.get("signals") or {}).get("top_two_score_margin"),
                       "saved_predicted_glosses": row.get("predicted_glosses")}
                sequence, information = store.prepare(entry)
                if sequence is None:
                    out.update(failed=f"{information.get('status')}: {information.get('reason')}")
                    handle.write(json.dumps(out, ensure_ascii=False) + "\n")
                    continue
                log_probabilities, output_length, _ = run_model_at_speeds(bundle, sequence, [1.0], "average")
                greedy = bundle.vocabulary.decode(greedy_decode(log_probabilities[:, None, :], torch.tensor([output_length]))[0])
                ranked = bank.score(log_probabilities, output_length, "none")
                scores = {item["sentence_id"]: (round(float(item["log_probability"]), 6) if math.isfinite(item["log_probability"]) else None)
                          for item in ranked}
                best = ranked[0]
                per_frame = best["log_probability"] / max(output_length, 1) if math.isfinite(best["log_probability"]) else None
                out.update(failed=None, output_length=int(output_length), normalization_reliable=bool(sequence.normalization_reliable),
                           predicted_glosses=greedy, scores=scores, best_sentence_id=best["sentence_id"],
                           check_same_best=best["sentence_id"] == row.get("best_candidate_sentence_id"),
                           check_same_glosses=greedy == row.get("predicted_glosses"),
                           check_per_frame_difference=(None if per_frame is None or out["saved_per_frame"] is None
                                                       else per_frame - out["saved_per_frame"]))
                handle.write(json.dumps(out, ensure_ascii=False) + "\n")
                done += 1
                if done % 100 == 0:
                    handle.flush()
                    print(f"{run.name} {done} clips, {time.time() - started:.0f} s", flush=True)
    print(f"{run.name} finished {done} clips in {time.time() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
