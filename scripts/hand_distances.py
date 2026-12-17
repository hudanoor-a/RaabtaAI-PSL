"""Hand-shape distances of every bank sentence for each clip of a fold (CPU, numpy matcher, no model run).

The bank matcher (raabta_mvs.bank_matcher) needs the hand distance of each candidate sentence. predictions.jsonl keeps
only the model's top 5; with a sentence taken out of the bank (the open-set proxy in scripts/stable_rejection.py) a 6th
can enter, so the distances of all sentences are saved here. Same raw input as evaluation.evaluate_partition:
read_pose_clip(..., the checkpoint's minimum_body_joint_visibility).landmarks -> templates.signature -> templates.distances.

  python scripts/hand_distances.py --run-folder RUN --manifest psl_previous.jsonl --pose-root POSES --output distances.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
sys.path.insert(0, str(REPOSITORY / "scripts"))


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-folder", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pose-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--partitions", default="test")
    parsed = parser.parse_args(arguments)
    from raabta_mvs.bank_matcher import TEMPLATE_FILE_NAME, HandShapeTemplates
    from raabta_mvs.evaluation import load_model_bundle
    from raabta_mvs.pose_loading import PoseClipRecord, PoseDataError, read_pose_clip
    from score_bank_sentences import relative_pose_path

    run = Path(parsed.run_folder)
    templates = HandShapeTemplates.load(run / "checkpoints" / TEMPLATE_FILE_NAME)
    visibility = load_model_bundle(run / "checkpoints" / "best.pt", "cpu").preprocessing["minimum_body_joint_visibility"]
    manifest = {row["clip_id"]: row for row in map(json.loads, Path(parsed.manifest).read_text(encoding="utf-8").splitlines())
                if row.get("dataset_name") == "psl"}
    checked = same = 0
    with Path(parsed.output).open("w", encoding="utf-8") as handle:
        for partition in parsed.partitions.split(","):
            for line in (run / "evaluation" / partition / "predictions.jsonl").open(encoding="utf-8"):
                row = json.loads(line)
                entry = dict(manifest[row["clip_id"]])
                entry["landmark_path"] = str(Path(parsed.pose_root) / relative_pose_path(entry["landmark_path"]))
                try:
                    raw = read_pose_clip(PoseClipRecord.from_dictionary(entry), visibility).landmarks
                    signature = templates.signature(raw)
                except (PoseDataError, OSError, ValueError):
                    signature = None
                distances = templates.distances(signature) if signature is not None else None
                saved = (row.get("bank_matcher") or {}).get("candidate_distances")
                if saved and distances:
                    checked += 1
                    same += all(abs(distances[sentence] - value) < 1e-6 for sentence, value in saved.items())
                handle.write(json.dumps({"partition": partition, "clip_id": row["clip_id"], "distances": distances}) + "\n")
    print(f"{run.name}: saved top-5 distances equal for {same} of {checked} clips", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
