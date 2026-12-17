"""CPU screen of scoring-time fixes for the a2 hand-shape model (no training). Bank matcher OFF everywhere.

Each clip goes through the checkpoint's own path (as scripts/score_bank_sentences.py and evaluation.evaluate_partition):
read_pose_clip -> normalise -> rest trimming -> resampling -> length policy -> features -> model at speed 1.0 -> greedy
glosses -> CTC score of every bank sentence. The app view uses the stable no-match rule (per-frame score cutoff of the
fold and seed, plus the hard rules: quality tier C, unreliable normalisation, no feasible sentence). The quality tier is
measured on the array that is fed in, as the app would.

A condition is (stress, fix). Stresses (pose_perturbations, fixed draws: generator keyed on clip and STRESS name, so
every fix under one stress sees the same noise): clean, jitter_0.03 (all points), jitter_body_0.03 (body points),
keep_1_of_2, keep_1_of_3 (frames dropped), rotate_15 (15 degree tilt).
Fixes: plain; s5_raw_all, s5_norm_all, s5_raw_bodyface, s3_raw_bodyface (moving average over 5 or 3 frames; raw = on
the raw points before normalisation, norm = on the normalised points after gap interpolation, as helm/robust-fixes
preprocessing.temporal_smoothing); fill (dropped frames filled back to the original rate by linear interpolation);
level_frame (each frame rotated so the shoulders are level), level_clip (one rotation per clip, median shoulder angle).

  python scripts/tt_screen.py run --runs RUNS.json --partition validation --plan screen --output OUT --workers 2
  python scripts/tt_screen.py summarise --runs RUNS.json --output OUT
  python scripts/tt_screen.py select --runs RUNS.json --output OUT --rule configs/tt_screen_selection_rule.json --choice CHOICE.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from raabta_mvs import pose_perturbations as perturb  # noqa: E402

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
STRESSES = ("clean", "jitter_0.03", "jitter_body_0.03", "keep_1_of_2", "keep_1_of_3", "rotate_15")
SMOOTHING = ("s5_raw_all", "s5_norm_all", "s5_raw_bodyface", "s3_raw_bodyface")
LEVELING = ("level_frame", "level_clip")
PLANS = {
    # every (stress, fix) pair scored in the validation screen
    "screen": [("clean", f) for f in ("plain",) + SMOOTHING + LEVELING]
              + [(s, f) for s in ("jitter_0.03", "jitter_body_0.03") for f in ("plain",) + SMOOTHING]
              + [(s, f) for s in ("keep_1_of_2", "keep_1_of_3") for f in ("plain", "fill")]
              + [("rotate_15", f) for f in ("plain",) + LEVELING],
    "clean": [("clean", "plain")],
}
STATE: dict = {}


# ---- input changes (raw (T, 1662) arrays) ----------------------------------------------------------------------------

def stress(raw: np.ndarray, name: str, generator) -> np.ndarray:
    if name == "clean":
        return np.array(raw, dtype=np.float32, copy=True)
    if name == "jitter_0.03":
        return perturb.jitter(raw, generator, 0.03)
    if name == "jitter_body_0.03":
        return perturb.jitter_parts(raw, generator, 0.03, ("body",))
    if name.startswith("keep_1_of_"):
        return perturb.keep_every(raw, generator, int(name.rsplit("_", 1)[1]))
    if name == "rotate_15":
        return perturb.rotate(raw, generator, 15)
    raise ValueError(name)


def smooth_parts(raw: np.ndarray, window: int, names: tuple[str, ...]) -> np.ndarray:
    """perturb.smooth (centred moving average of x, y over the frames where the part is detected), named parts only."""
    out = np.array(raw, dtype=np.float32, copy=True)
    parts = perturb.views(out)
    kernel = np.ones(window, dtype=np.float32)
    for name in names:
        points = parts[name]
        detected = perturb.present(points).astype(np.float32)
        values = points[..., :2] * detected[:, None, None]
        total = np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="same"), 0, values.reshape(len(values), -1))
        weight = np.convolve(detected, kernel, mode="same")
        averaged = (total / np.maximum(weight, 1)[:, None]).reshape(values.shape)
        keep = detected.astype(bool)
        points[keep, :, :2] = averaged[keep]
    return out


def fill_dropped(kept: np.ndarray, step: int) -> np.ndarray:
    """Frames kept at 1 of `step`: fill back to the original rate by linear interpolation between neighbouring kept
    frames (all values of a part, body visibility included), only where that part is detected in both neighbours;
    otherwise the nearer kept frame is copied (a missing part stays missing). (len - 1) * step + 1 frames: nothing is
    invented after the last kept frame."""
    count = kept.shape[0]
    if count < 2 or step < 2:
        return np.array(kept, dtype=np.float32, copy=True)
    length = (count - 1) * step + 1
    index = np.arange(length)
    left = np.minimum(index // step, count - 2)
    weight = (index - left * step) / step
    right = left + 1
    out = np.empty((length, kept.shape[1]), dtype=np.float32)
    for part in (perturb.BODY_SLICE, perturb.LEFT_SLICE, perturb.RIGHT_SLICE, perturb.FACE_SLICE):
        block = kept[:, part].astype(np.float64)
        detected = np.any(block != 0, axis=1)
        both = detected[left] & detected[right]
        nearest = np.where(weight < 0.5, left, right)
        blended = (1 - weight)[:, None] * block[left] + weight[:, None] * block[right]
        out[:, part] = np.where(both[:, None], blended, block[nearest])
    return out


def shoulder_angles(raw: np.ndarray, minimum_visibility: float) -> np.ndarray:
    """(T,) angle of the line right shoulder -> left shoulder in image x, y (nan where a shoulder is not usable)."""
    body = perturb.views(np.asarray(raw))["body"]
    usable = (body[:, LEFT_SHOULDER, 3] >= minimum_visibility) & (body[:, RIGHT_SHOULDER, 3] >= minimum_visibility)
    usable &= np.any(body[:, :, :2] != 0, axis=(1, 2))
    vector = body[:, LEFT_SHOULDER, :2].astype(np.float64) - body[:, RIGHT_SHOULDER, :2]
    angle = np.arctan2(vector[:, 1], vector[:, 0])
    return np.where(usable, angle, np.nan)


def level_shoulders(raw: np.ndarray, minimum_visibility: float, per_frame: bool) -> np.ndarray:
    """Rotate each frame's detected points about the shoulder midpoint so the shoulder line is level.
    per_frame: each frame's own angle (frames without both shoulders use the clip median); else the clip median for all."""
    out = np.array(raw, dtype=np.float32, copy=True)
    angles = shoulder_angles(out, minimum_visibility)
    if not np.isfinite(angles).any():
        return out
    median = float(np.nanmedian(angles))
    angles = np.where(np.isfinite(angles), angles, median) if per_frame else np.full(len(angles), median)
    parts = perturb.views(out)
    body = parts["body"]
    usable = np.isfinite(shoulder_angles(out, minimum_visibility))
    middle = (body[:, LEFT_SHOULDER, :2].astype(np.float64) + body[:, RIGHT_SHOULDER, :2]) / 2
    if usable.any():
        middle[~usable] = np.median(middle[usable], axis=0)
    else:
        middle[:] = 0.5
    cos, sin = np.cos(-angles), np.sin(-angles)
    for points in parts.values():
        detected = perturb.present(points)
        xy = points[..., :2].astype(np.float64) - middle[:, None, :]
        rotated = np.stack([cos[:, None] * xy[..., 0] - sin[:, None] * xy[..., 1],
                            sin[:, None] * xy[..., 0] + cos[:, None] * xy[..., 1]], axis=-1) + middle[:, None, :]
        points[detected, :, :2] = rotated[detected].astype(np.float32)
    return out


def raw_fix(raw: np.ndarray, fix: str, stress_name: str, minimum_visibility: float) -> np.ndarray:
    if fix in ("plain", "s5_norm_all"):
        return raw
    if fix == "s5_raw_all":
        return smooth_parts(raw, 5, ("body", "left", "right", "face"))
    if fix == "s5_raw_bodyface":
        return smooth_parts(raw, 5, ("body", "face"))
    if fix == "s3_raw_bodyface":
        return smooth_parts(raw, 3, ("body", "face"))
    if fix == "fill":
        return fill_dropped(raw, int(stress_name.rsplit("_", 1)[1])) if stress_name.startswith("keep_1_of_") else raw
    if fix in LEVELING:
        return level_shoulders(raw, minimum_visibility, fix == "level_frame")
    raise ValueError(fix)


def smooth_positions(positions: np.ndarray, joint_mask: np.ndarray, window_frames: int) -> np.ndarray:
    """helm/robust-fixes a69df42 pose_preprocessing.smooth_positions (copied unchanged): centred moving average per joint
    over the frames where that joint is usable; unusable entries stay as they are."""
    window = int(window_frames)
    if window == 1 or positions.shape[0] == 0:
        return positions.copy()
    half = window // 2
    weight = joint_mask.astype(np.float64)
    values = np.where(joint_mask[..., None], positions.astype(np.float64), 0.0)

    def window_sum(array: np.ndarray) -> np.ndarray:
        padded = np.concatenate([np.zeros((half + 1,) + array.shape[1:]), array, np.zeros((half,) + array.shape[1:])])
        total = np.cumsum(padded, axis=0)
        return total[window:] - total[:-window]

    counts = window_sum(weight)
    averaged = window_sum(values) / np.maximum(counts, 1.0)[..., None]
    return np.where(joint_mask[..., None], averaged, positions).astype(positions.dtype)


# ---- scoring ---------------------------------------------------------------------------------------------------------

def relative_pose_path(landmark_path: str) -> Path:
    parts = Path(landmark_path).parts
    return Path(*parts[max(index for index, part in enumerate(parts) if part == "psl"):])


def load_runs(path: str) -> dict:
    return json.loads(Path(path).read_text())["runs"]


def start_worker(runs: dict, bank_path: str, threads: int) -> None:
    import torch
    torch.set_num_threads(threads)
    from raabta_mvs.annotation_loading import load_sentence_bank
    from raabta_mvs.evaluation import load_model_bundle
    from raabta_mvs.sentence_matching import SentenceBank
    folder = "/dev/shm" if Path("/dev/shm").is_dir() else None
    STATE["folder"] = Path(tempfile.mkdtemp(prefix=f"tt_screen_{os.getpid()}_", dir=folder))
    for key, run in runs.items():
        bundle = load_model_bundle(Path(run["run_folder"]) / "checkpoints" / "best.pt", "cpu")
        bank = SentenceBank(load_sentence_bank(bank_path), bundle.vocabulary)
        assert not bank.indistinguishable, "the app view below assumes no indistinguishable sentences"
        STATE[key] = {"bundle": bundle, "bank": bank}


def score_clip(task: tuple) -> list[dict]:
    import torch
    from raabta_mvs.ctc_decoding import greedy_decode
    from raabta_mvs.evaluation import run_model_at_speeds
    from raabta_mvs.pose_extraction_comparison import assign_quality_tier, measure_clip_metrics
    from raabta_mvs.pose_loading import PoseClipRecord, PoseDataError, read_pose_clip
    from raabta_mvs.pose_preprocessing import normalise_pose_clip
    from raabta_mvs.temporal_resampling import SequenceLengthError, apply_sequence_length_policy, resample_to_frame_rate, trim_rest_frames
    run_keys, entry, pose_path, conditions, seed = task
    raw = np.load(pose_path).astype(np.float32)
    temporary = STATE["folder"] / f"{entry['clip_id']}.npy"
    out = []
    for key in run_keys:
        bundle, bank = STATE[key]["bundle"], STATE[key]["bank"]
        preprocessing = dict(bundle.preprocessing)
        visibility = preprocessing["minimum_body_joint_visibility"]
        stressed: dict = {}
        for stress_name, fix in conditions:
            if stress_name not in stressed:
                stressed[stress_name] = stress(raw, stress_name, perturb.condition_generator(entry["clip_id"], stress_name, seed))
            fed = raw_fix(stressed[stress_name], fix, stress_name, visibility)
            row = {"run": key, "clip_id": entry["clip_id"], "signer_id": entry["signer_id"], "reference_sentence_id": str(entry["sentence_id"]),
                   "reference_glosses": entry["gloss_sequence"], "stress": stress_name, "fix": fix, "raw_frames": int(fed.shape[0])}
            np.save(temporary, fed)
            record = PoseClipRecord.from_dictionary(dict(entry, landmark_path=str(temporary)))
            try:
                clip = read_pose_clip(record, visibility, memory_map=False)
                tier = assign_quality_tier(measure_clip_metrics(clip))["tier"]
                sequence = normalise_pose_clip(clip, preprocessing)
                if fix == "s5_norm_all":
                    sequence.positions = smooth_positions(sequence.positions, sequence.joint_mask, 5)
                sequence, trim_note = trim_rest_frames(sequence, preprocessing.get("rest_trimming") or {})
                sequence, _ = resample_to_frame_rate(sequence, record.frames_per_second, preprocessing["temporal"])
                sequence, _ = apply_sequence_length_policy(sequence, preprocessing["sequence_length"])
            except (PoseDataError, OSError, ValueError, SequenceLengthError) as error:
                row.update(failed=f"{type(error).__name__}: {error}")
                out.append(row)
                continue
            log_probabilities, output_length, _ = run_model_at_speeds(bundle, sequence, [1.0], "average")
            greedy = bundle.vocabulary.decode(greedy_decode(log_probabilities[:, None, :], torch.tensor([output_length]))[0])
            ranked = bank.score(log_probabilities, output_length, "none")
            best = ranked[0]
            finite = math.isfinite(best["log_probability"])
            row.update(failed=None, tier=tier, normalization_reliable=bool(sequence.normalization_reliable), output_length=int(output_length),
                       predicted_glosses=greedy, best_sentence_id=best["sentence_id"] if finite else None,
                       per_frame=best["log_probability"] / max(int(output_length), 1) if finite else None,
                       top5=[item["sentence_id"] for item in ranked[:5]])
            out.append(row)
    temporary.unlink(missing_ok=True)
    return out


def choose_clips(predictions: list[dict], takes: int | None, seed: int) -> list[str]:
    groups: dict = {}
    for row in predictions:
        if row.get("annotated", True):
            groups.setdefault((row["signer_id"], str(row["reference_sentence_id"])), []).append(row["clip_id"])
    generator, chosen = random.Random(seed), []
    for key in sorted(groups, key=lambda key: (key[0], int(key[1]))):
        clips = sorted(groups[key])
        chosen += clips if takes is None else sorted(generator.sample(clips, min(takes, len(clips))))
    return chosen


def run(parsed) -> int:
    started = time.time()
    runs = load_runs(parsed.runs)
    conditions = PLANS[parsed.plan] if parsed.plan in PLANS else [tuple(item.split(":")) for item in parsed.plan.split(",")]
    manifest = {row["clip_id"]: row for row in map(json.loads, Path(parsed.manifest).read_text(encoding="utf-8").splitlines())
                if row.get("dataset_name") == "psl"}
    by_fold: dict = {}
    for key, run_info in runs.items():
        by_fold.setdefault(run_info["fold"], []).append(key)
    tasks = []
    for fold, keys in sorted(by_fold.items()):
        predictions = [json.loads(line) for line in
                       (Path(runs[keys[0]]["run_folder"]) / "evaluation" / parsed.partition / "predictions.jsonl").open(encoding="utf-8")]
        clips = choose_clips(predictions, parsed.takes_per_sentence, parsed.seed + fold)[:parsed.limit or None]
        for clip in clips:
            entry = dict(manifest[clip])
            if entry.get("status") != "available":
                continue
            tasks.append((sorted(keys), entry, str(Path(parsed.pose_root) / relative_pose_path(entry["landmark_path"])), conditions, parsed.seed))
    output = Path(parsed.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"plan_{parsed.partition}.json").write_text(json.dumps({
        "partition": parsed.partition, "conditions": conditions, "clips": len(tasks), "takes_per_sentence": parsed.takes_per_sentence,
        "seed": parsed.seed, "runs": runs}, indent=1))
    print(f"{len(tasks)} clips x {len(conditions)} conditions x runs per fold, {parsed.workers} workers", flush=True)
    done = 0
    with (output / f"records_{parsed.partition}.jsonl").open("w", encoding="utf-8") as handle, \
            ProcessPoolExecutor(parsed.workers, initializer=start_worker, initargs=(runs, parsed.sentence_bank, parsed.threads)) as pool:
        for rows in pool.map(score_clip, tasks, chunksize=1):
            for row in rows:
                row["partition"] = parsed.partition
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            if done % 50 == 0 or done == len(tasks):
                handle.flush()
                print(f"{done}/{len(tasks)} clips, {time.time() - started:.0f} s", flush=True)
    print(f"finished in {time.time() - started:.0f} s", flush=True)
    return 0


# ---- summary ---------------------------------------------------------------------------------------------------------

def edit_distance(first, second) -> int:
    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def app_answer(row: dict, cutoff: float) -> str:
    """correct / wrong / none under the stable no-match rule (matcher off)."""
    if row.get("failed") or row.get("tier") == "C" or not row.get("normalization_reliable", True) or row.get("per_frame") is None:
        return "none"
    if row["per_frame"] < cutoff:
        return "none"
    return "correct" if row["best_sentence_id"] == row["reference_sentence_id"] else "wrong"


def summarise_rows(rows: list[dict], cutoff_of) -> dict:
    """WER (greedy model words, %) per signer and signer mean; app correct / wrong / no match (% of clips)."""
    errors, words, answers = {}, {}, {"correct": 0, "wrong": 0, "none": 0}
    for row in rows:
        signer = row["signer_id"]
        predicted = [] if row.get("failed") else row["predicted_glosses"]
        errors[signer] = errors.get(signer, 0) + edit_distance(row["reference_glosses"], predicted)
        words[signer] = words.get(signer, 0) + len(row["reference_glosses"])
        answers[app_answer(row, cutoff_of(row["run"]))] += 1
    per_signer = {str(s): 100 * errors[s] / words[s] for s in sorted(errors)}
    count = max(len(rows), 1)
    return {"clips": len(rows), "wer_per_signer": per_signer, "wer_mean": float(np.mean(list(per_signer.values()))) if per_signer else None,
            "app_correct": 100 * answers["correct"] / count, "app_wrong": 100 * answers["wrong"] / count, "app_no_match": 100 * answers["none"] / count,
            "app_counts": answers, "failed": sum(bool(r.get("failed")) for r in rows), "tier_c": sum(r.get("tier") == "C" for r in rows)}


def load_cutoffs(runs: dict) -> dict:
    return {key: json.loads(Path(run["rule_file"]).read_text())["minimum_best_log_probability_per_output_frame"] for key, run in runs.items()}


def summarise(parsed) -> int:
    runs = load_runs(parsed.runs)
    cutoffs = load_cutoffs(runs)
    output = Path(parsed.output)
    rows = [json.loads(line) for line in (output / f"records_{parsed.partition}.jsonl").open(encoding="utf-8")]
    groups: dict = {}
    for row in rows:
        seed = runs[row["run"]]["seed"]
        groups.setdefault((seed, row["stress"], row["fix"]), []).append(row)
    table = {f"seed{seed}|{stress_name}|{fix}": summarise_rows(group, cutoffs.get) for (seed, stress_name, fix), group in sorted(groups.items())}
    # reproduction check: clean plain vs the saved predictions (same greedy words, same best sentence, same per-frame score)
    checks = {}
    for key, run_info in runs.items():
        saved = {r["clip_id"]: r for r in map(json.loads, (Path(run_info["run_folder"]) / "evaluation" / parsed.partition / "predictions.jsonl").open(encoding="utf-8"))}
        mine = [r for r in rows if r["run"] == key and r["stress"] == "clean" and r["fix"] == "plain"]
        same_words = sum(r.get("predicted_glosses") == saved[r["clip_id"]]["predicted_glosses"] for r in mine)
        same_best = sum(r.get("best_sentence_id") == saved[r["clip_id"]].get("best_candidate_sentence_id") for r in mine)
        same_tier = sum(r.get("tier") == saved[r["clip_id"]].get("quality_tier") for r in mine)
        differences = [abs(r["per_frame"] - saved[r["clip_id"]]["signals"]["best_candidate_log_probability_per_output_frame"])
                       for r in mine if r.get("per_frame") is not None and (saved[r["clip_id"]].get("signals") or {}).get("best_candidate_log_probability_per_output_frame") is not None]
        checks[key] = {"clips": len(mine), "same_greedy_words": same_words, "same_best_sentence": same_best, "same_quality_tier": same_tier,
                       "failed": sum(bool(r.get("failed")) for r in mine), "max_per_frame_difference": max(differences) if differences else None}
    result = {"partition": parsed.partition, "conditions": table, "reproduction": checks}
    (output / f"summary_{parsed.partition}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(checks, indent=1))
    print("| seed | stress | fix | clips | WER mean | " + " | ".join(f"s{s}" for s in sorted({int(s) for v in table.values() for s in v["wer_per_signer"]})) + " | app correct / wrong / none |")
    for name, value in table.items():
        print(f"| {' | '.join(name.split('|'))} | {value['clips']} | {value['wer_mean']:.2f} | "
              + " | ".join(f"{w:.2f}" for w in value["wer_per_signer"].values())
              + f" | {value['app_correct']:.2f} / {value['app_wrong']:.2f} / {value['app_no_match']:.2f} |")
    return 0


# ---- selection (validation only) -------------------------------------------------------------------------------------

def select(parsed) -> int:
    rule = json.loads(Path(parsed.rule).read_text())
    summary = json.loads((Path(parsed.output) / "summary_validation.json").read_text())
    assert summary["partition"] == "validation"
    table = summary["conditions"]
    seeds = sorted({name.split("|")[0] for name in table})
    verdicts = {}
    for fix, targets in rule["targets"].items():
        checks, improvement = [], []
        for seed in seeds:
            plain, mine = table[f"{seed}|clean|plain"], table.get(f"{seed}|clean|{fix}") or table[f"{seed}|clean|plain"]
            clean_delta = mine["wer_mean"] - plain["wer_mean"]
            signer_delta = max(mine["wer_per_signer"][s] - plain["wer_per_signer"][s] for s in plain["wer_per_signer"])
            wrong_clean = mine["app_wrong"] - plain["app_wrong"]
            checks.append({"seed": seed, "clean_mean_delta": clean_delta, "worst_signer_delta": signer_delta, "app_wrong_delta_clean": wrong_clean})
            for target in targets:
                base, fixed = table[f"{seed}|{target}|plain"], table[f"{seed}|{target}|{fix}"]
                checks[-1][f"{target}_improvement"] = base["wer_mean"] - fixed["wer_mean"]
                checks[-1][f"{target}_app_wrong_delta"] = fixed["app_wrong"] - base["app_wrong"]
                improvement.append(base["wer_mean"] - fixed["wer_mean"])
        limits = rule["default_on"]
        helps = all(c[f"{t}_improvement"] >= limits["minimum_targeted_stress_improvement"] for c in checks for t in targets)
        safe = all(c["clean_mean_delta"] <= limits["maximum_clean_mean_wer_increase"] and c["worst_signer_delta"] <= limits["maximum_clean_signer_wer_increase"]
                   and c["app_wrong_delta_clean"] <= limits["maximum_app_wrong_increase"]
                   and all(c[f"{t}_app_wrong_delta"] <= limits["maximum_app_wrong_increase"] for t in targets) for c in checks)
        verdicts[fix] = {"targets": targets, "checks": checks, "mean_targeted_improvement": float(np.mean(improvement)),
                         "passes_default_on": helps and safe, "passes_option": helps}
    choice = {}
    for group, members in rule["alternatives"].items():
        passing = sorted([m for m in members if verdicts[m]["passes_default_on"]],
                         key=lambda m: (-verdicts[m]["mean_targeted_improvement"], members.index(m)))
        for member in members:
            state = "off"
            if passing and member == passing[0]:
                state = "on"
            elif verdicts[member]["passes_option"]:
                state = "option"
            choice[member] = {"group": group, "state": state}
    frozen = {"frozen_before_test": True, "rule_file": parsed.rule, "choices": choice, "verdicts": verdicts}
    Path(parsed.choice).write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    print(json.dumps({k: v["state"] for k, v in choice.items()}, indent=1))
    return 0


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "summarise", "select"))
    parser.add_argument("--runs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--partition", default="validation")
    parser.add_argument("--plan", default="screen")
    parser.add_argument("--manifest")
    parser.add_argument("--sentence-bank")
    parser.add_argument("--pose-root")
    parser.add_argument("--takes-per-sentence", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rule")
    parser.add_argument("--choice")
    parsed = parser.parse_args(arguments)
    return {"run": run, "summarise": summarise, "select": select}[parsed.action](parsed)


if __name__ == "__main__":
    sys.exit(main())
