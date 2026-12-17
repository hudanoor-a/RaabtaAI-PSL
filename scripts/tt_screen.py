"""CPU screen of scoring-time fixes for the a2 hand-shape model (no training). Bank matcher OFF everywhere.

Each clip goes through the checkpoint's own path (as scripts/score_bank_sentences.py and evaluation.evaluate_partition):
read_pose_clip -> normalise -> rest trimming -> resampling -> length policy -> features -> model at speed 1.0 -> greedy
glosses -> CTC score of every bank sentence. The app view uses the stable no-match rule (per-frame score cutoff of the
fold and seed, plus the hard rules: quality tier C, unreliable normalisation, no feasible sentence). The quality tier is
measured on the array that is fed in, as the app would.

A condition is (stress, fix). Stresses (pose_perturbations, fixed draws: generator keyed on clip and STRESS name, so
every fix under one stress sees the same noise): clean, jitter_0.03 (all points), jitter_body_0.03 (body points),
keep_1_of_2, keep_1_of_3 (frames dropped), rotate_+-10 and rotate_+-15 (tilt both ways).
jitter_body_0.03 is still available as a stress but is not in the plans.
Fixes: plain; s5_raw_all, s5_norm_all, s5_raw_bodyface, s3_raw_bodyface (moving average over 5 or 3 frames; raw = on
the raw points before normalisation, norm = on the normalised points after gap interpolation, as helm/robust-fixes
preprocessing.temporal_smoothing); fill (dropped frames filled back to the original rate by linear interpolation);
level_frame (each frame rotated so the shoulders are level), level_clip (one rotation per clip, median shoulder angle).

  python scripts/tt_screen.py run --runs RUNS.json --partition validation --plan clean --tag clean --output OUT ...
  python scripts/tt_screen.py run --runs RUNS.json --partition validation --plan stress --tag stress --takes-per-sentence 2 ...
  then scripts/tt_screen_select.py (choice on validation only, then the one test report).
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
STRESSES = ("clean", "jitter_0.03", "keep_1_of_2", "keep_1_of_3", "rotate_10", "rotate_-10", "rotate_15", "rotate_-15")
SMOOTHING = ("s3_raw_bodyface", "s5_raw_bodyface", "s5_raw_all", "s5_norm_all")      # fewer changes first
LEVELING = ("level_clip", "level_frame")                                              # fewer changes first
SINGLE_FIXES = SMOOTHING + LEVELING + ("fill",)
PLANS = {
    # clean clips: every fix that changes a clean clip (fill does nothing without missing frames)
    "clean": [("clean", f) for f in ("plain",) + SMOOTHING + LEVELING],
    # stressed copies: every fix on every stress (targets and regression checks); fill only where timing shows missing frames
    "stress": [(s, f) for s in STRESSES[1:] for f in ("plain",) + SMOOTHING + LEVELING + (("fill",) if s.startswith("keep") else ())],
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
    if name.startswith("rotate_"):
        return perturb.rotate(raw, generator, float(name.split("_", 1)[1]))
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
    """A fix or a combination "a+b": frame fill first (only when frames are missing), then shoulder leveling, then raw
    smoothing. s5_norm_all acts later, on the normalised points."""
    parts = fix.split("+")
    unknown = set(parts) - set(SINGLE_FIXES) - {"plain"}
    if unknown:
        raise ValueError(fix)
    out = raw
    if "fill" in parts and stress_name.startswith("keep_1_of_"):
        out = fill_dropped(out, int(stress_name.rsplit("_", 1)[1]))
    for level in LEVELING:
        if level in parts:
            out = level_shoulders(out, minimum_visibility, level == "level_frame")
    if "s5_raw_all" in parts:
        out = smooth_parts(out, 5, ("body", "left", "right", "face"))
    if "s5_raw_bodyface" in parts:
        out = smooth_parts(out, 5, ("body", "face"))
    if "s3_raw_bodyface" in parts:
        out = smooth_parts(out, 3, ("body", "face"))
    return out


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
            started = time.perf_counter()
            fed = raw_fix(stressed[stress_name], fix, stress_name, visibility)
            row = {"run": key, "clip_id": entry["clip_id"], "signer_id": entry["signer_id"], "reference_sentence_id": str(entry["sentence_id"]),
                   "reference_glosses": entry["gloss_sequence"], "stress": stress_name, "fix": fix, "raw_frames": int(fed.shape[0])}
            np.save(temporary, fed)
            record = PoseClipRecord.from_dictionary(dict(entry, landmark_path=str(temporary)))
            try:
                clip = read_pose_clip(record, visibility, memory_map=False)
                tier = assign_quality_tier(measure_clip_metrics(clip))["tier"]
                sequence = normalise_pose_clip(clip, preprocessing)
                if "s5_norm_all" in fix.split("+"):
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
                       top5=[item["sentence_id"] for item in ranked[:5]], seconds=round(time.perf_counter() - started, 4))
            if stress_name == "clean":       # every bank sentence, for refitting the stable no-match cutoff
                row["scores"] = {item["sentence_id"]: (round(float(item["log_probability"]), 6) if math.isfinite(item["log_probability"]) else None)
                                 for item in ranked}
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
    (output / f"plan_{parsed.partition}_{parsed.tag}.json").write_text(json.dumps({
        "partition": parsed.partition, "conditions": conditions, "clips": len(tasks), "takes_per_sentence": parsed.takes_per_sentence,
        "seed": parsed.seed, "runs": runs}, indent=1))
    print(f"{len(tasks)} clips x {len(conditions)} conditions x runs per fold, {parsed.workers} workers", flush=True)
    done = 0
    with (output / f"records_{parsed.partition}_{parsed.tag}.jsonl").open("w", encoding="utf-8") as handle, \
            ProcessPoolExecutor(parsed.workers, initializer=start_worker, initargs=(runs, parsed.sentence_bank, parsed.threads)) as pool:
        for rows in pool.map(score_clip, tasks, chunksize=1):
            for row in rows:
                row.update(partition=parsed.partition, seed=runs[row["run"]]["seed"], fold=runs[row["run"]]["fold"])
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            if done % 50 == 0 or done == len(tasks):
                handle.flush()
                print(f"{done}/{len(tasks)} clips, {time.time() - started:.0f} s", flush=True)
    print(f"finished in {time.time() - started:.0f} s", flush=True)
    return 0


# ---- analysis: see scripts/tt_screen_select.py ----


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run",))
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
    parser.add_argument("--tag", required=True, help="records_<partition>_<tag>.jsonl")
    parsed = parser.parse_args(arguments)
    return run(parsed)


if __name__ == "__main__":
    sys.exit(main())
