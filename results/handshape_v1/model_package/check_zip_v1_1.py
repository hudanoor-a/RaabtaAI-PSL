"""Proof that the handshape-v1.1 zip gives the screen's answers: unzip into an empty folder, translate real test clips
(clean, frames dropped, tilted) with only the zip contents and the repository code, and compare with the screen
records of the same model (seed 1, fold 1; helm/tt-screen, ~/tt-screen/final/records_test_*_fold1.jsonl on the VM).

Fixes on (the package default, with the frame rate an app would send) is compared with the screen's
"fill+level_frame" rows; fixes off (and no timing) with its "plain" rows. The app decision uses the package's rule
for each setting."""
import argparse, json, random, sys, tempfile, time, zipfile
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--zip", required=True)
parser.add_argument("--code", required=True)
parser.add_argument("--records-folder", required=True)
parser.add_argument("--pose-root", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--threads", type=int, default=1)
arguments = parser.parse_args()
sys.path.insert(0, str(Path(arguments.code) / "src"))
from raabta_mvs import pose_perturbations as perturb  # noqa: E402
from raabta_mvs.model_package import SignLanguageTranslator  # noqa: E402

RUN = "seed1_fold1"
folder = Path(tempfile.mkdtemp(prefix="v1_1_proof_"))
with zipfile.ZipFile(arguments.zip) as archive:
    archive.extractall(folder)
translator = SignLanguageTranslator(folder, threads=arguments.threads)
cutoffs = {True: translator.rejection_by_leveling[True]["minimum_best_log_probability_per_output_frame"],
           False: translator.rejection_by_leveling[False]["minimum_best_log_probability_per_output_frame"]}


def read(name):
    return [json.loads(line) for line in open(Path(arguments.records_folder) / name, encoding="utf-8") if f'"{RUN}"' in line]


def expected_no_match(row, fixes_on):
    return row["tier"] == "C" or not row["normalization_reliable"] or row["per_frame"] is None or row["per_frame"] < cutoffs[fixes_on]


def pose_path(clip_id):
    signer, sentence, take = clip_id.split("_")
    return Path(arguments.pose_root) / "psl" / f"signer{signer}" / f"sentence{int(sentence):04d}" / f"{signer}_{int(sentence):04d}_{take}.npy"


def stressed(raw, stress):
    if stress.startswith("keep_1_of_"):
        step = int(stress.rsplit("_", 1)[1])
        return perturb.keep_every(raw, None, step), 30.0 / step
    if stress.startswith("rotate_"):
        return perturb.rotate(raw, None, float(stress.split("_", 1)[1])), 30.0
    return np.array(raw, dtype=np.float32, copy=True), 30.0


clean, stress = read("records_test_clean_fold1.jsonl"), read("records_test_stress_fold1.jsonl")
rows = {(row["clip_id"], row["stress"], row["fix"]): row for row in clean + stress if not row["failed"]}
random.seed(17)
fixed_clean = [row for row in clean if row["fix"] == "fill+level_frame" and not row["failed"]]
changed = [row for row in fixed_clean if expected_no_match(row, True) != expected_no_match(rows[(row["clip_id"], "clean", "plain")], False)
           or row["best_sentence_id"] != rows[(row["clip_id"], "clean", "plain")]["best_sentence_id"]]
chosen = [(row["clip_id"], "clean") for row in changed[:4]]
chosen += [(row["clip_id"], "clean") for row in random.sample([row for row in fixed_clean if expected_no_match(row, True)], 2)]
chosen += [(row["clip_id"], "clean") for row in random.sample([row for row in fixed_clean if not expected_no_match(row, True)], 4)]
for name, count in (("keep_1_of_2", 4), ("keep_1_of_3", 4), ("rotate_10", 2), ("rotate_-10", 2), ("rotate_15", 2), ("rotate_-15", 2)):
    clips = sorted({row["clip_id"] for row in stress if row["stress"] == name})
    helped = [clip for clip in clips if rows[(clip, name, "plain")]["best_sentence_id"] != rows[(clip, name, "plain")]["reference_sentence_id"]
              and rows[(clip, name, "fill+level_frame")]["best_sentence_id"] == rows[(clip, name, "plain")]["reference_sentence_id"]]
    pick = helped[:1]
    pick += random.sample([clip for clip in clips if clip not in pick], count - len(pick))
    chosen += [(clip, name) for clip in pick]

checks, seconds = [], []
for clip_id, stress_name in chosen:
    clip, rate = stressed(np.load(pose_path(clip_id)).astype(np.float32), stress_name)
    for fixes_on in (True, False):
        row = rows[(clip_id, stress_name, "fill+level_frame" if fixes_on else "plain")]
        started = time.perf_counter()
        if fixes_on:
            answer = translator.translate_landmarks(clip, frames_per_second=rate, include_details=True)
        else:
            answer = translator.translate_landmarks(clip, include_details=True, frame_fill=False, shoulder_leveling=False)
        seconds.append(time.perf_counter() - started)
        details = answer["details"]
        per_frame = details["signals"]["best_candidate_log_probability_per_output_frame"]
        check = {"clip_id": clip_id, "stress": stress_name, "fixes": "on" if fixes_on else "off", "frames_sent": int(clip.shape[0]),
                 "frames_per_second_sent": rate if fixes_on else None, "frames_filled": answer["input_fixes"]["frames_filled"],
                 "reference_sentence": row["reference_sentence_id"], "screen_best_sentence": row["best_sentence_id"],
                 "package_best_sentence": details["best_candidate_sentence_id"], "package_sentence_shown": answer["sentence_id"],
                 "package_no_match": answer["no_match"], "screen_no_match": expected_no_match(row, fixes_on),
                 "same_glosses": answer["glosses"] == row["predicted_glosses"], "same_tier": details["quality_tier"] == row["tier"],
                 "per_frame_difference": abs(per_frame - row["per_frame"])}
        check["all_match"] = (check["same_glosses"] and check["same_tier"] and check["package_best_sentence"] == check["screen_best_sentence"]
                              and check["package_no_match"] == check["screen_no_match"] and check["per_frame_difference"] < 1e-5
                              and check["frames_filled"] == (fixes_on and stress_name.startswith("keep")))
        checks.append(check)

report = {"zip": arguments.zip, "model_version": translator.model_version, "defaults": {"frame_fill": translator.frame_fill,
          "shoulder_leveling": translator.shoulder_leveling}, "cutoff_with_fixes": cutoffs[True], "cutoff_plain": cutoffs[False],
          "clips": len(chosen), "checks": len(checks), "checks_all_match": sum(check["all_match"] for check in checks),
          "by_stress": {name: f"{sum(c['all_match'] for c in checks if c['stress'] == name)}/{sum(c['stress'] == name for c in checks)}"
                        for name in dict.fromkeys(c["stress"] for c in checks)},
          "largest_per_frame_difference": max(check["per_frame_difference"] for check in checks),
          "median_seconds_per_clip_one_thread": round(float(np.median(seconds)), 3), "details": checks}
Path(arguments.output).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=1))
for check in checks:
    print(check["clip_id"], check["stress"], "fixes", check["fixes"], "ref", check["reference_sentence"], "screen", check["screen_best_sentence"],
          "package", check["package_best_sentence"], "no_match", check["package_no_match"], "filled", check["frames_filled"],
          "diff %.1e" % check["per_frame_difference"], "OK" if check["all_match"] else "MISMATCH")
