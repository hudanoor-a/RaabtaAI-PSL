"""Proof that the hand-off zip works alone: unzip into an empty folder, translate real clips with only the zip contents
and the repository code, compare with the saved predictions of the same model (seed 1, fold 1)."""
import argparse, json, math, random, resource, sys, time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--package-folder", required=True)
parser.add_argument("--code", required=True)
parser.add_argument("--scores", required=True)
parser.add_argument("--pose-root", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--threads", type=int, default=None)
parser.add_argument("--speed-clips", type=int, default=40)
arguments = parser.parse_args()
sys.path.insert(0, str(Path(arguments.code) / "src"))
from raabta_mvs.model_package import SignLanguageTranslator  # noqa: E402

CUTOFF = json.loads(next(Path(arguments.package_folder).rglob("rejection_calibration_stable.json")).read_text())["minimum_best_log_probability_per_output_frame"]
rows = [json.loads(line) for line in open(arguments.scores, encoding="utf-8")]
rows = [row for row in rows if not row.get("failed")]


def expected_status(row):
    if row["quality_tier"] == "C" or not row["normalization_reliable"]:
        return "rejected"
    return "accepted" if row["saved_per_frame"] >= CUTOFF else "rejected"


def pose_path(clip_id):
    signer, sentence, take = clip_id.split("_")
    return Path(arguments.pose_root) / "psl" / f"signer{signer}" / f"sentence{int(sentence):04d}" / f"{signer}_{int(sentence):04d}_{take}.npy"


random.seed(7)
test = [row for row in rows if row["partition"] == "test"]
wrong = [row for row in test if expected_status(row) == "accepted" and row["saved_best_sentence_id"] != row["reference_sentence_id"]]
no_match = [row for row in test if expected_status(row) == "rejected"]
correct = [row for row in test if expected_status(row) == "accepted" and row["saved_best_sentence_id"] == row["reference_sentence_id"]]
validation = [row for row in rows if row["partition"] == "validation"]
chosen = wrong[:2] + random.sample(no_match, 3) + random.sample(correct, 5) + random.sample(validation, 3)

started = time.perf_counter()
translator = SignLanguageTranslator(arguments.package_folder, threads=arguments.threads)
load_seconds = time.perf_counter() - started
memory_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
checks = []
for row in chosen:
    frames = np.load(pose_path(row["clip_id"]))
    answer = translator.translate_landmarks(frames, frames_per_second=30, include_details=True)
    details = answer["details"]
    per_frame = details["signals"]["best_candidate_log_probability_per_output_frame"]
    checks.append({
        "clip_id": row["clip_id"], "partition": row["partition"], "frames": int(frames.shape[0]),
        "reference_sentence": row["reference_sentence_id"], "saved_best_sentence": row["saved_best_sentence_id"],
        "package_best_sentence": details["best_candidate_sentence_id"], "package_sentence_shown": answer["sentence_id"],
        "package_no_match": answer["no_match"], "expected_no_match": expected_status(row) == "rejected",
        "same_glosses": answer["glosses"] == row["saved_predicted_glosses"],
        "per_frame_difference": abs(per_frame - row["saved_per_frame"]), "confidence": answer["confidence"],
        "seconds": answer["seconds"]})
for check in checks:
    check["all_match"] = (check["same_glosses"] and check["package_best_sentence"] == check["saved_best_sentence"]
                          and check["package_no_match"] == check["expected_no_match"] and check["per_frame_difference"] < 1e-3)

from raabta_mvs.pose_loading import mirror_pose_clip, read_pose_file  # noqa: E402
mirror_checks = []
for row in chosen[:8]:
    path = pose_path(row["clip_id"])
    normal = translator.translate_landmarks(np.load(path), include_details=True)
    mirrored_frames = mirror_pose_clip(read_pose_file(path)).landmarks       # a mirrored camera image of the same clip
    switched = translator.translate_landmarks(mirrored_frames, mirror_input=True, include_details=True)
    unswitched = translator.translate_landmarks(mirrored_frames, include_details=True)
    per_frame = lambda answer: answer["details"]["signals"].get("best_candidate_log_probability_per_output_frame")
    mirror_checks.append({"clip_id": row["clip_id"], "normal_sentence": normal["sentence_id"], "normal_no_match": normal["no_match"],
                          "mirrored_switch_on_sentence": switched["sentence_id"], "mirrored_switch_on_no_match": switched["no_match"],
                          "same_glosses": switched["glosses"] == normal["glosses"],
                          "per_frame_difference": abs(per_frame(switched) - per_frame(normal)),
                          "mirrored_switch_off_sentence": unswitched["sentence_id"], "mirrored_switch_off_no_match": unswitched["no_match"]})
for check in mirror_checks:
    check["matches_normal"] = (check["same_glosses"] and check["mirrored_switch_on_sentence"] == check["normal_sentence"]
                               and check["mirrored_switch_on_no_match"] == check["normal_no_match"] and check["per_frame_difference"] < 1e-4)

speed_rows = random.sample(test, arguments.speed_clips)
lengths, seconds = [], []
for row in speed_rows:
    frames = np.load(pose_path(row["clip_id"]))
    began = time.perf_counter()
    translator.translate_landmarks(frames)
    seconds.append(time.perf_counter() - began)
    lengths.append(frames.shape[0])
seconds_array = np.array(seconds)
report = {"package": arguments.package_folder, "model_version": translator.model_version, "threads": arguments.threads,
          "stable_cutoff_per_frame": CUTOFF, "clips_checked": len(checks), "clips_all_match": sum(c["all_match"] for c in checks),
          "checks": checks, "mirror_clips_checked": len(mirror_checks), "mirror_clips_matching_normal": sum(c["matches_normal"] for c in mirror_checks),
          "mirror_checks": mirror_checks,
          "speed": {"model_load_seconds": round(load_seconds, 2), "clips": len(seconds), "median_frames": float(np.median(lengths)),
                    "max_frames": int(max(lengths)),
                    "median_seconds_per_clip": round(float(np.median(seconds_array)), 3),
                    "p95_seconds_per_clip": round(float(np.quantile(seconds_array, 0.95)), 3),
                    "max_seconds_per_clip": round(float(seconds_array.max()), 3),
                    "peak_memory_mb_after_load": round(memory_after_load), "peak_memory_mb_end": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}}
Path(arguments.output).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k not in ("checks", "mirror_checks")}, indent=1))
for c in mirror_checks:
    print("mirror", c["clip_id"], "normal", c["normal_sentence"], "switch on", c["mirrored_switch_on_sentence"], "switch off",
          c["mirrored_switch_off_sentence"], "(no match)" if c["mirrored_switch_off_no_match"] else "", "OK" if c["matches_normal"] else "MISMATCH")
for c in checks:
    print(c["clip_id"], c["partition"], "ref", c["reference_sentence"], "saved", c["saved_best_sentence"], "package", c["package_best_sentence"],
          "shown", c["package_sentence_shown"], "no_match", c["package_no_match"], "expected", c["expected_no_match"],
          "glosses_same", c["same_glosses"], "diff %.2e" % c["per_frame_difference"], "OK" if c["all_match"] else "MISMATCH")
