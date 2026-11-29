"""Manual review of hand recovery: write a review sheet from extracted poses, then score the filled-in sheet.

Reads extraction outputs only (hand_source.npy: 1 Holistic, 2 recovered); it does not change the extraction.

  template  seeded, stratified sample of (clip, frame, hand) rows: recovered hands, hands Holistic found, and empty slots on
            frames with a pose (where recovery was attempted but nothing was accepted). Machine columns are pre-filled;
            reviewers fill hand_visible, correct_hand_identity, acceptable_landmark_geometry (true/false) and reviewer_notes,
            using the source video frame (review images or scripts/... overlay) at frame_index.
  score     recovery precision = accepted recoveries that are a visible hand with the correct identity and acceptable geometry
                                 / accepted recoveries;
            recovery recall    = correct accepted recoveries / reviewed rows where Holistic missed a VISIBLE hand
                                 (needs hand_visible; without visibility annotations recall is NOT computed);
            F1; false-positive recovery rate = accepted recoveries on hands marked not visible / accepted recoveries;
            identity swap rate = accepted recoveries with correct_hand_identity=false / accepted recoveries;
            coverage improvement = recovered slots / Holistic slots over the sampled clips (from the files, not the review).
The sample is a review sample: report its size with every number.

Examples:
  python scripts/evaluate_hand_recovery.py template --pose-root /kaggle/input/pslpose-signer01 --output review.csv --clips 30
  python scripts/evaluate_hand_recovery.py score --review review_filled.csv
"""

import argparse
import csv
import json
import random
import sys

import numpy as np
from script_setup import configure_logging

from raabta_mvs.pose_loading import discover_pose_clips, read_pose_clip

REVIEW_COLUMNS = ("clip_id", "frame_index", "hand_side", "hand_visible", "holistic_detected", "recovery_attempted", "recovery_accepted",
                  "correct_hand_identity", "acceptable_landmark_geometry", "reviewer_notes", "dataset_name", "source_landmark_path", "stratum")


def write_template(pose_roots: list[str], dataset_name: str, output: str, clips: int, rows_per_stratum: int, seed: int) -> dict:
    records, _ = discover_pose_clips(pose_roots, dataset_name, "review")
    records = [record for record in records if record.status == "available" and record.hand_source_path]
    if not records:
        raise ValueError("no clips with hand_source.npy (hand provenance) under the pose roots")
    generator = random.Random(seed)
    chosen = generator.sample(records, min(clips, len(records)))
    rows, recovered_slots, holistic_slots = [], 0, 0
    for record in sorted(chosen, key=lambda r: r.clip_id):
        clip = read_pose_clip(record)
        recovered_slots += int((clip.hand_source == 2).sum())
        holistic_slots += int((clip.hand_source == 1).sum())
        strata = {"recovered": np.argwhere(clip.hand_source == 2), "holistic": np.argwhere(clip.hand_source == 1),
                  "empty_slot_with_pose": np.argwhere((clip.hand_source == 0) & clip.part_mask[:, [0]])}
        for stratum, positions in strata.items():
            for frame, slot in generator.sample([tuple(p) for p in positions], min(rows_per_stratum, len(positions))):
                source = int(clip.hand_source[frame, slot])
                rows.append({"clip_id": record.clip_id, "frame_index": int(frame), "hand_side": ("left_hand", "right_hand")[slot],
                             "hand_visible": "", "holistic_detected": source == 1, "recovery_attempted": source != 1,
                             "recovery_accepted": source == 2, "correct_hand_identity": "", "acceptable_landmark_geometry": "",
                             "reviewer_notes": "", "dataset_name": dataset_name, "source_landmark_path": record.landmark_path, "stratum": stratum})
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"review_rows": len(rows), "clips": len(chosen), "recovered_slots_in_sampled_clips": recovered_slots,
               "holistic_slots_in_sampled_clips": holistic_slots,
               "coverage_improvement_recovered_over_holistic": round(recovered_slots / holistic_slots, 5) if holistic_slots else None}
    with open(output + ".summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    return summary


def parse_boolean(value: str):
    text = str(value).strip().lower()
    return True if text in ("true", "1", "yes") else False if text in ("false", "0", "no") else None


def score_review(review_file: str) -> dict:
    rows = list(csv.DictReader(open(review_file, encoding="utf-8")))
    accepted = [r for r in rows if parse_boolean(r["recovery_accepted"])]
    reviewed_accepted = [r for r in accepted if parse_boolean(r["hand_visible"]) is not None]

    def correct(row) -> bool:
        return bool(parse_boolean(row["hand_visible"]) and parse_boolean(row["correct_hand_identity"]) and parse_boolean(row["acceptable_landmark_geometry"]))

    true_positive = sum(correct(r) for r in reviewed_accepted)
    precision = true_positive / len(reviewed_accepted) if reviewed_accepted else None
    missed_visible = [r for r in rows if not parse_boolean(r["holistic_detected"]) and parse_boolean(r["hand_visible"]) is True]
    visibility_annotated = any(parse_boolean(r["hand_visible"]) is not None for r in rows if not parse_boolean(r["holistic_detected"]))
    recall = true_positive / len(missed_visible) if missed_visible and visibility_annotated else None
    return {"review_rows": len(rows), "accepted_recoveries_reviewed": len(reviewed_accepted),
            "recovery_precision": precision, "recovery_recall": recall,
            "recovery_f1": (2 * precision * recall / (precision + recall)) if precision and recall else None,
            "false_positive_recovery_rate": (sum(parse_boolean(r["hand_visible"]) is False for r in reviewed_accepted) / len(reviewed_accepted)) if reviewed_accepted else None,
            "identity_swap_rate": (sum(parse_boolean(r["correct_hand_identity"]) is False for r in reviewed_accepted) / len(reviewed_accepted)) if reviewed_accepted else None,
            "recall_note": None if recall is not None else "recall not computed: no visibility annotations on rows where Holistic missed the hand",
            "note": "review sample, not the whole dataset; Holistic is not ground truth"}


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template")
    template.add_argument("--pose-root", action="append", required=True)
    template.add_argument("--dataset-name", default="psl")
    template.add_argument("--output", required=True)
    template.add_argument("--clips", type=int, default=30)
    template.add_argument("--rows-per-stratum", type=int, default=2)
    template.add_argument("--seed", type=int, default=20261125)
    score = commands.add_parser("score")
    score.add_argument("--review", required=True)
    parsed = parser.parse_args(arguments)
    if parsed.command == "template":
        result = write_template(parsed.pose_root, parsed.dataset_name, parsed.output, parsed.clips, parsed.rows_per_stratum, parsed.seed)
    else:
        result = score_review(parsed.review)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
