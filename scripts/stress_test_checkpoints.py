"""Stress test of saved fold checkpoints on CPU: each fold's model on its own TEST signers' clips, with one input change
at a time (raabta_mvs.pose_perturbations). Nothing is trained.

Per clip and condition the perturbed raw array goes through the checkpoint's own path, as in evaluation.py and
inference.py: read_pose_clip -> quality tier -> normalise -> rest trimming -> resampling -> length policy -> features ->
model -> greedy glosses -> CTC scores of every bank sentence -> the fold's calibrated no-match rule (test metrics.json
rejection_settings) -> the bank matcher with the fold's saved, validation-tuned templates (hand distances from the
perturbed clip). The quality tier is measured on the perturbed clip, as the app does.

Output: <output>/records_fold<k>.jsonl, one line per (clip, condition) with the greedy glosses, all 65 sentence scores
(bank order), the output length, the decision and the hand distances. `summarise` turns them into WER tables.

  python scripts/stress_test_checkpoints.py run --runs-root RUNS --templates-root TEMPLATES --pose-root POSES \\
      --manifest psl_previous.jsonl --sentence-bank psl_sentence_bank.jsonl --output OUT --takes-per-sentence 1 --workers 2
  python scripts/stress_test_checkpoints.py run ... --conditions clean --all-test-clips --output OUT_CLEAN   # Check 2 input
  python scripts/stress_test_checkpoints.py run ... --conditions clean --all-test-clips --partition validation \
      --output OUT_CLEAN_VALIDATION   # validation signers' clips (scripts/safe_matcher_check.py tunes on these)
  python scripts/stress_test_checkpoints.py summarise --output OUT --sentence-bank psl_sentence_bank.jsonl
"""

from __future__ import annotations

import argparse
import json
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

from raabta_mvs import bank_matcher as matcher  # noqa: E402
from raabta_mvs import pose_perturbations as perturb  # noqa: E402

FOLD_FOLDERS = {0: "raabta-psl-stja-v2-folds-0-1/raabta_mvs/PSL_STJA_FOLD0", 1: "raabta-psl-stja-v2-folds-0-1/raabta_mvs/PSL_STJA_FOLD1",
                2: "raabta-psl-stja-v2-fold-2/raabta_mvs/PSL_STJA_FOLD2"}
STATE: dict = {}


def relative_pose_path(landmark_path: str) -> Path:
    parts = Path(landmark_path).parts
    return Path(*parts[max(index for index, part in enumerate(parts) if part == "psl"):])


def load_bank(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def start_worker(runs_root: str, templates_root: str, bank_path: str, folds: list[int], threads: int) -> None:
    import torch
    torch.set_num_threads(threads)
    from raabta_mvs.evaluation import load_model_bundle
    from raabta_mvs.sentence_matching import SentenceBank
    STATE["folder"] = Path(tempfile.mkdtemp(prefix=f"raabta_stress_{os.getpid()}_"))
    STATE["conditions"] = perturb.build_conditions()
    for fold in folds:
        folder = Path(runs_root) / FOLD_FOLDERS[fold]
        bundle = load_model_bundle(folder / "checkpoints" / "best.pt", "cpu")
        rejection = json.loads((folder / "evaluation" / "test" / "metrics.json").read_text())["rejection_settings"]
        templates = matcher.HandShapeTemplates.load(Path(templates_root) / f"fold{fold}" / matcher.TEMPLATE_FILE_NAME)
        STATE[fold] = {"bundle": bundle, "bank": SentenceBank(load_bank(bank_path), bundle.vocabulary), "rejection": rejection,
                       "templates": templates}


def run_clip(task: tuple) -> list[dict]:
    """All requested conditions for one clip of one fold."""
    import torch
    from raabta_mvs.ctc_decoding import greedy_decode
    from raabta_mvs.evaluation import run_model_on_sequence
    from raabta_mvs.pose_extraction_comparison import assign_quality_tier, measure_clip_metrics
    from raabta_mvs.pose_loading import PoseClipRecord, PoseDataError, read_pose_clip
    from raabta_mvs.pose_preprocessing import normalise_pose_clip
    from raabta_mvs.sentence_matching import match_sentence
    from raabta_mvs.temporal_resampling import SequenceLengthError, apply_sequence_length_policy, resample_to_frame_rate, trim_rest_frames
    fold, entry, pose_path, conditions, seed = task
    state = STATE[fold]
    bundle, bank, rejection, templates = state["bundle"], state["bank"], state["rejection"], state["templates"]
    preprocessing = bundle.preprocessing
    raw = np.load(pose_path).astype(np.float32)
    temporary = STATE["folder"] / f"{entry['clip_id']}.npy"
    out = []
    for name in conditions:
        _, _, function = STATE["conditions"][name]
        record_out = {"fold": fold, "clip_id": entry["clip_id"], "signer_id": entry["signer_id"], "reference_sentence_id": str(entry["sentence_id"]),
                      "reference_glosses": entry["gloss_sequence"], "condition": name, "manifest_quality_tier": entry.get("quality_tier")}
        started = time.perf_counter()
        changed = function(raw, perturb.condition_generator(entry["clip_id"], name, seed))
        np.save(temporary, changed)
        record = PoseClipRecord.from_dictionary(dict(entry, landmark_path=str(temporary), hand_source_path=None, report_path=None))
        try:
            clip = read_pose_clip(record, preprocessing["minimum_body_joint_visibility"], memory_map=False)
            tier = assign_quality_tier(measure_clip_metrics(clip))["tier"]
            sequence = normalise_pose_clip(clip, preprocessing)
            sequence, trim_note = trim_rest_frames(sequence, preprocessing.get("rest_trimming") or {})
            if trim_note:
                sequence.notes = sequence.notes + [trim_note]
            sequence, _ = resample_to_frame_rate(sequence, record.frames_per_second, preprocessing["temporal"])
            sequence, _ = apply_sequence_length_policy(sequence, preprocessing["sequence_length"])
        except (PoseDataError, OSError, ValueError, SequenceLengthError) as error:
            record_out.update(failed=f"{type(error).__name__}: {error}", predicted_glosses=[], ranked_sentence_ids=[], status="rejected",
                              rejection_reason="failed_input", fused_sentence_id=None, fused_accepted=False)
            out.append(record_out)
            continue
        log_probabilities, output_length, _ = run_model_on_sequence(bundle, sequence)
        greedy = bundle.vocabulary.decode(greedy_decode(log_probabilities[:, None, :], torch.tensor([output_length]))[0])
        result = match_sentence(bank, log_probabilities, output_length, rejection, tier, sequence.notes, sequence.normalization_reliable)
        scores = {item["sentence_id"]: item["log_probability"] for item in bank.score(log_probabilities, output_length, rejection["length_normalization"])}
        signature = templates.signature(changed)
        distances = templates.distances(signature) if signature is not None else None
        hard = result["rejection_reason"] in matcher.HARD_REJECTION_REASONS
        block = matcher.describe_clip(templates, changed, result["ranked_sentence_ids"], result["signals"].get("top_two_score_margin"),
                                      result["status"] == "accepted", hard)
        record_out.update(failed=None, tier=tier, normalization_reliable=bool(sequence.normalization_reliable), output_length=output_length,
                          prepared_frames=int(sequence.frame_count), raw_frames=int(changed.shape[0]), predicted_glosses=greedy,
                          ranked_sentence_ids=result["ranked_sentence_ids"], status=result["status"], rejection_reason=result["rejection_reason"],
                          model_margin=result["signals"].get("top_two_score_margin"), hard_rejected=hard,
                          scores={sid: (round(v, 4) if np.isfinite(v) else None) for sid, v in scores.items()},
                          distances=None if distances is None else {sid: round(v, 6) for sid, v in distances.items()},
                          right_hand_coverage=block["right_hand_coverage"],
                          fused_sentence_id=block["choice"]["sentence_id"], fused_decided_by=block["choice"]["decided_by"],
                          fused_accepted=block["accepted"], fused_rejection_reason=block["rejection_reason"],
                          seconds=round(time.perf_counter() - started, 3))
        out.append(record_out)
    temporary.unlink(missing_ok=True)
    return out


def choose_clips(predictions: list[dict], manifest_by_id: dict, takes_per_sentence: int | None, seed: int) -> list[dict]:
    """The same clips for every condition: per (signer, sentence) `takes_per_sentence` random takes (None = all)."""
    groups: dict = {}
    for row in predictions:
        groups.setdefault((row["signer_id"], str(row["reference_sentence_id"])), []).append(row["clip_id"])
    chosen = []
    generator = random.Random(seed)
    for key in sorted(groups, key=lambda key: (key[0], int(key[1]))):
        clips = sorted(groups[key])
        picked = clips if takes_per_sentence is None else sorted(generator.sample(clips, min(takes_per_sentence, len(clips))))
        chosen += [manifest_by_id[clip] for clip in picked if manifest_by_id[clip].get("status") == "available"]
    return chosen


def run(parsed) -> int:
    started = time.time()
    folds = [int(fold) for fold in parsed.folds.split(",")]
    conditions = ([name for name, (group, _, _) in perturb.build_conditions().items() if group != "jitter follow-up"]
                  if parsed.conditions == "all" else parsed.conditions.split(","))
    manifest = {row["clip_id"]: row for row in map(json.loads, Path(parsed.manifest).read_text(encoding="utf-8").splitlines())
                if row.get("dataset_name") == "psl"}
    output = Path(parsed.output)
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    for fold in folds:
        predictions = [json.loads(line) for line in
                       (Path(parsed.runs_root) / FOLD_FOLDERS[fold] / "evaluation" / parsed.partition / "predictions.jsonl").open()]
        clips = choose_clips(predictions, manifest, None if parsed.all_test_clips else parsed.takes_per_sentence, parsed.seed + fold)
        clips = clips[:parsed.limit] if parsed.limit else clips
        tasks += [(fold, entry, str(Path(parsed.pose_root) / relative_pose_path(entry["landmark_path"])), conditions, parsed.seed) for entry in clips]
    (output / "plan.json").write_text(json.dumps({"folds": folds, "partition": parsed.partition, "conditions": conditions, "clips": len(tasks),
                                                  "clips_by_fold": {f: sum(t[0] == f for t in tasks) for f in folds},
                                                  "takes_per_sentence": None if parsed.all_test_clips else parsed.takes_per_sentence,
                                                  "seed": parsed.seed}, indent=1))
    print(f"{len(tasks)} clips x {len(conditions)} conditions, {parsed.workers} workers", flush=True)
    handles = {fold: (output / f"records_fold{fold}.jsonl").open("w", encoding="utf-8") for fold in folds}
    done = 0
    with ProcessPoolExecutor(parsed.workers, initializer=start_worker,
                             initargs=(parsed.runs_root, parsed.templates_root, parsed.sentence_bank, folds, parsed.threads)) as pool:
        for records in pool.map(run_clip, tasks, chunksize=1):
            for record in records:
                handles[record["fold"]].write(json.dumps(record, ensure_ascii=False) + "\n")
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} clips, {time.time() - started:.0f} s", flush=True)
                for handle in handles.values():
                    handle.flush()
    for handle in handles.values():
        handle.close()
    print(f"finished in {time.time() - started:.0f} s", flush=True)
    return 0


# ---- summary ---------------------------------------------------------------------------------------------------------

def signer_mean(records: list[dict], errors_of) -> float:
    errors, words = {}, {}
    for record in records:
        signer = record["signer_id"]
        errors[signer] = errors.get(signer, 0) + errors_of(record)
        words[signer] = words.get(signer, 0) + len(record["reference_glosses"])
    return 100 * float(np.mean([errors[s] / words[s] for s in errors]))


def summarise(parsed) -> int:
    bank = {}
    for entry in load_bank(parsed.sentence_bank):
        bank.setdefault(str(entry["sentence_id"]), entry["gloss_sequence"])
    output = Path(parsed.output)
    records = [json.loads(line) for path in sorted(output.glob("records_fold*.jsonl")) for line in path.open(encoding="utf-8")]
    groups = perturb.build_conditions()
    by_condition: dict = {}
    for record in records:
        by_condition.setdefault(record["condition"], []).append(record)
    table = {}
    for name, (group, strength, _) in groups.items():
        recs = by_condition.get(name)
        if not recs:
            continue
        clips = len(recs)
        table[name] = {
            "group": group, "strength": strength, "clips": clips,
            "model_words": signer_mean(recs, lambda r: matcher.edit_distance(r["reference_glosses"], r["predicted_glosses"])),
            "bank_sentence": signer_mean(recs, lambda r: matcher.edit_distance(r["reference_glosses"], bank.get((r["ranked_sentence_ids"] or [None])[0], []))),
            "bank_plus_matcher": signer_mean(recs, lambda r: matcher.edit_distance(r["reference_glosses"], bank.get(r["fused_sentence_id"], []))),
            "app_shown_correct": 100 * sum(r["fused_accepted"] and r["fused_sentence_id"] == r["reference_sentence_id"] for r in recs) / clips,
            "app_shown_wrong": 100 * sum(r["fused_accepted"] and r["fused_sentence_id"] != r["reference_sentence_id"] for r in recs) / clips,
            "app_no_match": 100 * sum(not r["fused_accepted"] for r in recs) / clips,
            "failed_inputs": sum(bool(r.get("failed")) for r in recs),
            "tier_c": sum(r.get("tier") == "C" for r in recs),
            "unreliable_normalisation": sum(r.get("normalization_reliable") is False for r in recs),
            "no_hand_signature": sum(r.get("distances") is None and not r.get("failed") for r in recs),
            "matcher_decided": sum(r.get("fused_decided_by") == "matcher" for r in recs),
        }
        per_signer = {}
        for signer in sorted({r["signer_id"] for r in recs}):
            mine = [r for r in recs if r["signer_id"] == signer]
            per_signer[signer] = {
                "model_words": signer_mean(mine, lambda r: matcher.edit_distance(r["reference_glosses"], r["predicted_glosses"])),
                "bank_plus_matcher": signer_mean(mine, lambda r: matcher.edit_distance(r["reference_glosses"], bank.get(r["fused_sentence_id"], [])))}
        table[name]["per_signer"] = per_signer
    (output / "summary.json").write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    clean = table.get("clean")
    print("| Change | Strength | Model words WER | Bank sentence WER | Bank + matcher WER | App: correct / wrong / no match (%) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, row in table.items():
        def cell(key):
            delta = f" ({row[key] - clean[key]:+.1f})" if clean and name != "clean" else ""
            return f"{row[key]:.1f}{delta}"
        print(f"| {row['group']} | {row['strength']} | {cell('model_words')} | {cell('bank_sentence')} | {cell('bank_plus_matcher')} | "
              f"{row['app_shown_correct']:.1f} / {row['app_shown_wrong']:.1f} / {row['app_no_match']:.1f} |")
    return 0


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "summarise"))
    parser.add_argument("--runs-root")
    parser.add_argument("--templates-root")
    parser.add_argument("--pose-root")
    parser.add_argument("--manifest")
    parser.add_argument("--sentence-bank", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--folds", default="0,1,2")
    parser.add_argument("--conditions", default="all")
    parser.add_argument("--takes-per-sentence", type=int, default=1)
    parser.add_argument("--all-test-clips", action="store_true", help="every clip of the partition (not a sample)")
    parser.add_argument("--partition", choices=("test", "validation"), default="test",
                        help="whose clips: each fold's test signers (default) or its validation signers")
    parser.add_argument("--limit", type=int, help="first clips per fold only (timing checks)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parsed = parser.parse_args(arguments)
    return run(parsed) if parsed.action == "run" else summarise(parsed)


if __name__ == "__main__":
    sys.exit(main())
