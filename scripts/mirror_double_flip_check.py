"""Check of main's manual mirror switch (mirror_input): a clip flipped left to right twice must give the original words
and decision. Runs main's own code (--code: a checkout of main): pose_loading.mirror_pose_clip and
inference.infer_pose_clip with the stable no-match rule file and no bank matcher.

  original:  infer_pose_clip(clip, mirror_input=False)
  double:    infer_pose_clip(mirror_pose_clip(clip), mirror_input=True)       (the switch flips it a second time)

  python scripts/mirror_double_flip_check.py --code MAIN --runs configs/tt_screen_runs.json --manifest M --pose-root P \\
      --sentence-bank B --output mirror_check.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("--code", "--runs", "--manifest", "--pose-root", "--sentence-bank", "--output"):
        parser.add_argument(name, required=True)
    parser.add_argument("--clips-per-run", type=int, default=100)
    parser.add_argument("--all-test-clips-of", default="seed1_fold1")
    parsed = parser.parse_args()
    sys.path.insert(0, str(Path(parsed.code) / "src"))
    import torch
    torch.set_num_threads(1)
    from raabta_mvs.annotation_loading import load_sentence_bank
    from raabta_mvs.evaluation import load_model_bundle
    from raabta_mvs.inference import infer_pose_clip
    from raabta_mvs.sentence_matching import load_rejection_settings
    from raabta_mvs.pose_loading import PoseClipRecord, mirror_pose_clip, read_pose_clip
    from raabta_mvs.sentence_matching import SentenceBank

    runs = json.loads(Path(parsed.runs).read_text())["runs"]
    manifest = {r["clip_id"]: r for r in map(json.loads, Path(parsed.manifest).read_text(encoding="utf-8").splitlines()) if r.get("dataset_name") == "psl"}
    report = {}
    for name, run in runs.items():
        bundle = load_model_bundle(Path(run["run_folder"]) / "checkpoints" / "best.pt", "cpu")
        bank = SentenceBank(load_sentence_bank(parsed.sentence_bank), bundle.vocabulary)
        rejection = dict(bundle.rejection, **load_rejection_settings(run["rule_file"]))
        clips = []
        for partition in ("validation", "test"):
            ids = [json.loads(line)["clip_id"] for line in (Path(run["run_folder"]) / "evaluation" / partition / "predictions.jsonl").open(encoding="utf-8")]
            clips += ids if (partition == "test" and name == parsed.all_test_clips_of) else random.Random(0).sample(sorted(ids), parsed.clips_per_run // 2)
        counts = {"clips": 0, "same_words": 0, "same_status": 0, "same_sentence": 0, "same_ranked_top5": 0, "max_per_frame_difference": 0.0}
        mismatches = []
        for clip_id in clips:
            entry = dict(manifest[clip_id])
            parts = Path(entry["landmark_path"]).parts
            entry["landmark_path"] = str(Path(parsed.pose_root).joinpath(*parts[max(i for i, p in enumerate(parts) if p == "psl"):]))
            clip = read_pose_clip(PoseClipRecord.from_dictionary(entry), bundle.preprocessing["minimum_body_joint_visibility"], memory_map=False)
            first = infer_pose_clip(clip, bundle, bank, rejection, None, False)
            twice = infer_pose_clip(mirror_pose_clip(clip, bundle.preprocessing["minimum_body_joint_visibility"]), bundle, bank, rejection, None, True)
            words = lambda r: (r.get("signals") or {}).get("greedy_gloss_sequence")
            same = {"same_words": words(first) == words(twice), "same_status": first.get("status") == twice.get("status"),
                    "same_sentence": first.get("sentence_id") == twice.get("sentence_id"),
                    "same_ranked_top5": (first.get("ranked_sentence_ids") or [])[:5] == (twice.get("ranked_sentence_ids") or [])[:5]}
            counts["clips"] += 1
            for key, value in same.items():
                counts[key] += int(value)
            a = (first.get("signals") or {}).get("best_candidate_log_probability_per_output_frame")
            b = (twice.get("signals") or {}).get("best_candidate_log_probability_per_output_frame")
            if a is not None and b is not None:
                counts["max_per_frame_difference"] = max(counts["max_per_frame_difference"], abs(a - b))
            if not all(same.values()):
                mismatches.append({"clip_id": clip_id, **same, "original": [first.get("status"), first.get("sentence_id"), words(first)],
                                   "double_flip": [twice.get("status"), twice.get("sentence_id"), words(twice)]})
        report[name] = dict(counts, mismatches=mismatches)
        print(name, json.dumps(counts), len(mismatches), flush=True)
    Path(parsed.output).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
