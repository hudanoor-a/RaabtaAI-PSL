"""Per-signer test-time adaptation (raabta_mvs.test_time_adaptation): an opt-in, TRANSDUCTIVE second number.

The normal number (best.pt scored once, evaluation.py) stays the headline. This script adds, per unseen signer, the
WER after the model adapted itself to that signer's own unlabelled clips. Cross-fitted: the clips with odd take
numbers are scored by a model adapted on the even takes only, and the other way round, so no clip teaches the model
its own answer. Reported per signer: greedy WER (the model's own words), bank-sentence WER without and with the
fold's no-match rule (thresholds calibrated on validation by the normal evaluation; a refused clip counts as an
empty answer), each before and after adaptation. The bank matcher is not used. Protocol, in this order:

  tune       validation signers only: the frozen model's scores once per signer, then every setting of the grid.
             Writes <output>/tune_fold<k>.jsonl (one line per signer and setting, plus a "none" line).
  choose     reads every tune_fold*.jsonl, picks the setting with the lowest mean validation WER (each signer counts
             equally; ties go to the earlier, milder setting; no adaptation if nothing beats it) and writes
             <output>/frozen_settings.json. Nothing about test signers is read.
  test       the frozen settings, once, on the test signers (--partition validation re-runs the validation signers
             with the frozen settings for per-clip outputs). Writes <output>/transductive/<partition>_fold<k>.json
             and ..._predictions.jsonl. Refuses to run if that result already exists (test is scored once).
  summarise  the per-signer table (before and after, validation and test, CPU seconds) as markdown and JSON.

A run is FOLD=EXPERIMENT_FOLDER: the folder holds checkpoints/best.pt (or best.pt) and
evaluation/<partition>/predictions.jsonl from the normal evaluation (the clip list and the reference labels used to
measure WER afterwards; the adaptation itself never sees a label).

Example (VM, CPU):
  python scripts/evaluate_test_time_adaptation.py tune --run 0=/data/PSL_V3_A2_FOLD0 --manifest psl_previous.jsonl \\
      --sentence-bank psl_sentence_bank.jsonl --pose-path-remapping '{"/kaggle/input/...": "/home/ubuntu/data/raabta-psl"}' \\
      --cache-folder /tmp/tta-cache --output tta --workers 2 --threads 1
  python scripts/evaluate_test_time_adaptation.py choose --output tta
  python scripts/evaluate_test_time_adaptation.py test --run 0=... --frozen tta/frozen_settings.json ... --output tta
  python scripts/evaluate_test_time_adaptation.py summarise --output tta
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
for folder in (REPOSITORY / "src", REPOSITORY / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

PARTITION_SIGNERS = {0: {"validation": [1, 6], "test": [9, 12]}, 1: {"validation": [2, 8], "test": [5, 7]},
                     2: {"validation": [3, 10], "test": [4, 11]}}   # configs/psl_three_fold_signers.json (checked against predictions)


# ---- inputs ------------------------------------------------------------------------------------------------------

def find_checkpoint(folder: Path) -> Path:
    for candidate in (folder / "checkpoints" / "best.pt", folder / "best.pt"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no best.pt in {folder} or {folder / 'checkpoints'}")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_runs(values: list[str]) -> dict[int, Path]:
    runs = {}
    for value in values:
        fold, folder = value.split("=", 1)
        runs[int(fold)] = Path(folder)
    return runs


def load_partition_rows(folder: Path, partition: str, fold: int, signers: list[int] | None, clip_limit: int | None) -> dict:
    """{signer: [prediction rows of the normal evaluation]} for the partition, in file order."""
    rows = read_jsonl(folder / "evaluation" / partition / "predictions.jsonl")
    found = sorted({int(row["signer_id"]) for row in rows})
    expected = PARTITION_SIGNERS.get(fold, {}).get(partition)
    if expected is not None and found != expected:
        raise ValueError(f"fold {fold} {partition} predictions hold signers {found}, the fold file says {expected}")
    by_signer: dict = {}
    for row in rows:
        signer = int(row["signer_id"])
        if signers and signer not in signers:
            continue
        by_signer.setdefault(signer, []).append(row)
    if clip_limit:
        by_signer = {signer: values[:clip_limit] for signer, values in by_signer.items()}
    return by_signer


def take_part(entry: dict | None, position: int) -> int:
    """Cross-fitting part: odd takes 0, even takes 1 (file metadata, not a label); clip order if the take is unknown."""
    take = (entry or {}).get("repetition_id")
    return (int(take) + 1) % 2 if isinstance(take, int) or str(take).isdigit() else position % 2


def load_rejection(folder: Path, partition: str | None = None) -> dict:
    """The no-match rule. Default: the normal evaluation's thresholds calibrated on VALIDATION
    (evaluation/validation/metrics.json rejection_calibration). With `partition`: the settings that partition's saved
    predictions were made with (only for the reproduction check)."""
    from raabta_mvs.sentence_matching import DEFAULT_REJECTION
    metrics = json.loads((folder / "evaluation" / (partition or "validation") / "metrics.json").read_text(encoding="utf-8"))
    if partition:
        return dict(DEFAULT_REJECTION, **metrics["rejection_settings"])
    calibration = metrics.get("rejection_calibration") or {}
    settings = dict(DEFAULT_REJECTION, **metrics.get("rejection_settings", {}), thresholds_calibrated=bool(calibration.get("thresholds_calibrated")))
    for key in ("minimum_best_log_probability_per_output_frame", "minimum_top_two_score_margin", "maximum_normalized_greedy_edit_distance"):
        if calibration.get(key) is not None:
            settings[key] = calibration[key]
    return settings


def build_signer_clips(bundle, store, rows: list[dict], manifest_by_id: dict) -> tuple[list, dict]:
    """SignerClip per prediction row (same order). Failed inputs of the normal evaluation stay failed inputs."""
    from raabta_mvs.feature_extraction import extract_features
    from raabta_mvs.sentence_matching import DEFAULT_REJECTION
    from raabta_mvs.test_time_adaptation import SignerClip
    rejection = dict(DEFAULT_REJECTION, **(bundle.rejection or {}))
    clips, counts = [], {"clips": len(rows), "failed_inputs": 0, "unusable_for_pseudo_labels": 0}
    for position, row in enumerate(rows):
        entry = manifest_by_id.get(row["clip_id"])
        part = take_part(entry, position)
        sequence = None
        if row.get("status") != "failed_input" and entry is not None:
            sequence, _ = store.prepare(entry)
        if sequence is None:
            counts["failed_inputs"] += 1
            clips.append(SignerClip(row["clip_id"], None, False, part, row.get("quality_tier"), False))
            continue
        features, valid = extract_features(sequence, bundle.schema)
        features = bundle.standardizer.apply(features, valid).astype("float32")
        usable = (row.get("quality_tier") not in rejection["reject_quality_tiers"]
                  and (sequence.normalization_reliable or not rejection["reject_unreliable_normalization"]))
        counts["unusable_for_pseudo_labels"] += not usable
        clips.append(SignerClip(row["clip_id"], features, bool(usable), part, row.get("quality_tier"), bool(sequence.normalization_reliable)))
    return clips, counts


# ---- measuring (labels are read only here, after the adaptation) -------------------------------------------------

def measure(rows: list[dict], scored: list[dict], vocabulary, bank_glosses: dict, clips: list | None = None, rejection: dict | None = None) -> dict:
    """Greedy WER; bank-sentence WER without the no-match rule and with it (a refused clip = empty answer)."""
    from raabta_mvs.metrics import compute_corpus_word_error_rate
    from raabta_mvs.test_time_adaptation import rejection_reason
    reasons = [rejection_reason(clip, result, rejection) for clip, result in zip(clips, scored)] if clips is not None else [None] * len(rows)
    keep = [index for index, row in enumerate(rows) if row.get("annotated", True)]
    annotated = [(rows[i], scored[i]) for i in keep]
    references = [row["reference_glosses"] for row, _ in annotated]
    greedy = [vocabulary.decode(result["greedy_token_ids"]) for _, result in annotated]
    bank = [list(bank_glosses.get(result["best_sentence_id"], [])) if result["best_sentence_id"] else [] for _, result in annotated]
    shown = [hypothesis if reasons[i] is None else [] for i, hypothesis in zip(keep, bank)]
    kept = [index for index, (row, _) in enumerate(annotated) if not row.get("label_exclusion_reasons")]
    wer = lambda hyp, idx=None: compute_corpus_word_error_rate([references[i] for i in idx] if idx is not None else references,
                                                                 [hyp[i] for i in idx] if idx is not None else hyp)["word_error_rate"]
    accepted = [reasons[i] is None for i in keep]
    return {"clips": len(annotated), "wer_greedy": wer(greedy), "wer_bank_sentence": wer(bank),
            "wer_bank_sentence_after_no_match_rule": wer(shown) if clips is not None else None,
            "accepted_share": round(sum(accepted) / max(len(accepted), 1), 4) if clips is not None else None,
            "accepted_correct_share": (round(sum(a and result["best_sentence_id"] == str(row["reference_sentence_id"])
                                                 for a, (row, result) in zip(accepted, annotated)) / max(len(annotated), 1), 4)
                                       if clips is not None else None),
            "sentence_accuracy": round(sum(result["best_sentence_id"] == str(row["reference_sentence_id"]) for row, result in annotated)
                                       / max(len(annotated), 1), 6),
            "verified_clips": len(kept), "verified_wer_greedy": wer(greedy, kept) if kept else None}


def pseudo_label_quality(rows: list[dict], result: dict) -> dict:
    reference = {row["clip_id"]: str(row["reference_sentence_id"]) for row in rows}
    labels = result["pseudo_labels"]
    correct = sum(reference[label["clip_id"]] == label["sentence_id"] for label in labels)
    return {"pseudo_labels": len(labels), "pseudo_label_share": round(len(labels) / max(len(rows), 1), 4),
            "pseudo_label_precision": round(correct / len(labels), 4) if labels else None}


def reproduction_check(rows: list[dict], before: list[dict], vocabulary, clips: list, saved_rejection: dict) -> dict:
    """How many clips the frozen model decodes, ranks and accepts exactly as the saved normal evaluation did."""
    from raabta_mvs.test_time_adaptation import rejection_reason
    same = sum(vocabulary.decode(result["greedy_token_ids"]) == (row.get("predicted_glosses") or []) for row, result in zip(rows, before))
    same_best = sum(result["best_sentence_id"] == row.get("best_candidate_sentence_id") for row, result in zip(rows, before))
    same_decision = sum((rejection_reason(clip, result, saved_rejection) is None) == (row.get("status") == "accepted")
                        for clip, row, result in zip(clips, rows, before))
    return {"same_greedy_as_saved_predictions": same, "same_best_sentence": same_best, "same_accept_decision": same_decision, "clips": len(rows)}


# ---- one worker task: one signer, one or more settings ------------------------------------------------------------

def run_signer_task(task: dict) -> list[dict]:
    import torch
    torch.set_num_threads(task["threads"])
    from raabta_mvs.dataset import PreparedSequenceStore
    from raabta_mvs.dataset_manifest import remap_pose_paths
    from raabta_mvs.evaluation import load_model_bundle
    from raabta_mvs.sentence_matching import DEFAULT_REJECTION, SentenceBank
    from raabta_mvs.annotation_loading import load_sentence_bank
    from raabta_mvs.test_time_adaptation import (AdaptationSettings, adapt_and_rescore_signer, embed_clips, rejection_reason, score_clips,
                                                 state_fingerprint)
    started = time.perf_counter()
    bundle = load_model_bundle(task["checkpoint"], "cpu")
    bank_entries = load_sentence_bank(task["sentence_bank"]) if task["sentence_bank"] else bundle.sentence_bank_entries
    bank = SentenceBank(bank_entries, bundle.vocabulary)
    bank_glosses = {}
    for entry in bank_entries:
        bank_glosses.setdefault(str(entry["sentence_id"]), list(entry["gloss_sequence"]))
    length_normalization = dict(DEFAULT_REJECTION, **(bundle.rejection or {}))["length_normalization"]
    rows = task["rows"]
    rejection, saved_rejection = task["rejection"], task["saved_rejection"]
    ids = {row["clip_id"] for row in rows}
    entries = remap_pose_paths([e for e in read_jsonl(task["manifest"]) if e["clip_id"] in ids and e["dataset_name"] == "psl"],
                               task["pose_path_remapping"])
    store = PreparedSequenceStore(bundle.preprocessing, task["cache_folder"], bundle.schema.use_recovered_hands)
    clips, counts = build_signer_clips(bundle, store, rows, {e["clip_id"]: e for e in entries})
    preparation_seconds = round(time.perf_counter() - started, 1)
    fingerprint = state_fingerprint(bundle.model)
    base_cpu = time.process_time()
    # The frozen model's scores via the cached graph-encoder output (one full forward per clip, shared by all settings).
    embedded = embed_clips(bundle.model, clips, torch.device("cpu"), task["batch_size"])
    before = score_clips(bundle.model, embedded, bank, torch.device("cpu"), task["batch_size"], length_normalization, from_spatial=True)
    base = {"cpu_seconds": round(time.process_time() - base_cpu, 2)}
    common = {"fold": task["fold"], "partition": task["partition"], "signer": task["signer"], "threads": task["threads"],
              "checkpoint": task["checkpoint"], "checkpoint_identity": bundle.checkpoint_identity, **counts,
              "preparation_seconds": preparation_seconds, "no_match_rule": rejection,
              "reproduction": reproduction_check(rows, before, bundle.vocabulary, clips, saved_rejection),
              "cross_fitting_parts": {str(part): sum(clip.part == part for clip in clips) for part in (0, 1)}}
    measured = measure(rows, before, bundle.vocabulary, bank_glosses, clips, rejection)
    out = [dict(common, setting="none", grid_index=-1, before=measured, after=measured, base_scoring=base)] if task["include_none"] else []
    for grid_index, values in task["settings"]:
        settings = AdaptationSettings.from_description(values)
        # In tune mode the frozen scores and graph-encoder outputs are shared between settings; test mode times the
        # whole per-signer step from the features.
        share = task["share_before"]
        result = adapt_and_rescore_signer(bundle.model, clips, bank, bundle.vocabulary, settings, "cpu",
                                          before=before if share else None, batch_size=task["batch_size"],
                                          length_normalization=length_normalization, embedded=embedded if share else None)
        if state_fingerprint(bundle.model) != fingerprint:
            raise RuntimeError("the model was not restored after adapting to a signer")
        line = dict(common, setting=settings.name, grid_index=grid_index, settings=result["settings"],
                    before=measure(rows, result["before"], bundle.vocabulary, bank_glosses, clips, rejection),
                    after=measure(rows, result["after"], bundle.vocabulary, bank_glosses, clips, rejection),
                    **pseudo_label_quality(rows, result), adaptation=result["adaptation"],
                    cpu_seconds=result["cpu_seconds"], wall_seconds=result["wall_seconds"])
        if task.get("keep_predictions"):
            labelled = {p["clip_id"] for p in result["pseudo_labels"]}
            line["predictions"] = [{"clip_id": row["clip_id"], "reference_sentence_id": str(row["reference_sentence_id"]),
                                    "reference_glosses": row["reference_glosses"],
                                    "before_greedy": bundle.vocabulary.decode(b["greedy_token_ids"]), "before_sentence_id": b["best_sentence_id"],
                                    "after_greedy": bundle.vocabulary.decode(a["greedy_token_ids"]), "after_sentence_id": a["best_sentence_id"],
                                    "before_margin": b["margin"], "after_margin": a["margin"], "part": clip.part,
                                    "before_no_match_reason": rejection_reason(clip, b, rejection),
                                    "after_no_match_reason": rejection_reason(clip, a, rejection),
                                    "pseudo_labelled": row["clip_id"] in labelled}
                                   for row, clip, b, a in zip(rows, clips, result["before"], result["after"])]
        out.append(line)
        print(f"fold {task['fold']} signer {task['signer']} {settings.name}: WER {line['before']['wer_greedy']} -> {line['after']['wer_greedy']} "
              f"(labels {line['pseudo_labels']}, precision {line['pseudo_label_precision']}, cpu {line['cpu_seconds']} s)", flush=True)
    return out


def run_tasks(tasks: list[dict], workers: int, sink) -> None:
    if workers <= 1:
        for task in tasks:
            for line in run_signer_task(task):
                sink(line)
        return
    with multiprocessing.get_context("spawn").Pool(workers) as pool:   # spawn: no forked OpenMP state
        for lines in pool.imap_unordered(run_signer_task, tasks):
            for line in lines:
                sink(line)


def build_tasks(arguments, partition: str, settings: list[tuple[int, dict]], share_before: bool, keep_predictions: bool) -> list[dict]:
    tasks = []
    for fold, folder in sorted(parse_runs(arguments.run).items()):
        by_signer = load_partition_rows(folder, partition, fold, arguments.signers, arguments.clip_limit)
        chunks = split_settings(settings, getattr(arguments, "settings_per_task", None))
        for (signer, rows), (chunk_index, chunk) in ((item, chunk) for item in sorted(by_signer.items()) for chunk in enumerate(chunks)):
            tasks.append({"fold": fold, "partition": partition, "signer": signer, "rows": rows, "checkpoint": str(find_checkpoint(folder)),
                          "include_none": chunk_index == 0,
                          "manifest": arguments.manifest, "sentence_bank": arguments.sentence_bank,
                          "pose_path_remapping": json.loads(arguments.pose_path_remapping), "cache_folder": arguments.cache_folder,
                          "threads": arguments.threads, "batch_size": arguments.batch_size, "settings": chunk,
                          "rejection": load_rejection(folder), "saved_rejection": load_rejection(folder, partition),
                          "share_before": share_before, "keep_predictions": keep_predictions})
    # Longest tasks first (full-depth settings, then long signers) keeps the workers busy to the end.
    return sorted(tasks, key=lambda task: (-sum(is_full_depth(values) for _, values in task["settings"]), -len(task["rows"])))


def is_full_depth(values: dict) -> bool:
    return values["parameters"] in ("norm", "norm_head")


def split_settings(settings: list[tuple[int, dict]], size: int | None) -> list[list[tuple[int, dict]]]:
    """Cheap settings in chunks of `size`; with a size, every full-depth setting (graph encoder updated) is its own
    task, because one of them costs about as much as all the cheap ones together."""
    if not size:
        return [settings] if settings else [[]]
    cheap = [item for item in settings if not is_full_depth(item[1])]
    chunks = [cheap[start:start + size] for start in range(0, len(cheap), size)]
    chunks += [[item] for item in settings if is_full_depth(item[1])]
    return chunks or [[]]


# ---- subcommands ---------------------------------------------------------------------------------------------------

def command_tune(arguments) -> int:
    from raabta_mvs.test_time_adaptation import build_default_grid
    grid = [(index, settings.describe()) for index, settings in enumerate(build_default_grid())]
    if arguments.grid_indices:
        grid = [grid[int(index)] for index in arguments.grid_indices.split(",")]
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    handles = {}

    def sink(line):
        if line["fold"] not in handles:
            handles[line["fold"]] = (output / f"tune_fold{line['fold']}.jsonl").open("a", encoding="utf-8")
        handles[line["fold"]].write(json.dumps(line, ensure_ascii=False) + "\n")
        handles[line["fold"]].flush()

    started = time.time()
    run_tasks(build_tasks(arguments, "validation", grid, share_before=True, keep_predictions=False), arguments.workers, sink)
    for handle in handles.values():
        handle.close()
    print(f"tune done in {time.time() - started:.0f} s: {sorted(handles)}", flush=True)
    return 0


def choose_settings(lines: list[dict]) -> dict:
    """Lowest mean validation greedy WER over signers (each signer equal). Only settings run on every signer count.
    Ties (within 1e-9) go to the lower grid index (milder). If no setting beats no adaptation, the choice is none."""
    signers = sorted({(line["fold"], line["signer"]) for line in lines})
    table: dict = {}
    for line in lines:
        if line["partition"] != "validation":
            raise ValueError("choose reads validation lines only")
        entry = table.setdefault(line["setting"], {"grid_index": line["grid_index"], "settings": line.get("settings"), "after": {}})
        entry["after"][f"{line['fold']}:{line['signer']}"] = line["after"]["wer_greedy"]
    complete = {name: entry for name, entry in table.items() if len(entry["after"]) == len(signers)}
    for entry in complete.values():
        entry["mean_wer"] = round(sum(entry["after"].values()) / len(entry["after"]), 6)
    if "none" not in complete:
        raise ValueError("no complete 'none' (no adaptation) line: run tune on every validation signer first")
    best_name = min(complete, key=lambda name: (round(complete[name]["mean_wer"], 9), complete[name]["grid_index"]))
    if complete[best_name]["mean_wer"] >= complete["none"]["mean_wer"]:
        best_name = "none"
    return {"chosen": best_name, "chosen_settings": complete[best_name]["settings"], "validation_signers": [f"{f}:{s}" for f, s in signers],
            "mean_validation_wer_without_adaptation": complete["none"]["mean_wer"],
            "mean_validation_wer_with_chosen": complete[best_name]["mean_wer"],
            "rule": "lowest mean validation greedy WER over the validation signers (each signer equal); ties to the milder setting; "
                    "none if nothing beats no adaptation. Test signers were not read.",
            "table": dict(sorted(complete.items(), key=lambda item: item[1]["mean_wer"])),
            "incomplete_settings": sorted(set(table) - set(complete))}


def command_choose(arguments) -> int:
    output = Path(arguments.output)
    files = sorted(output.glob("tune_fold*.jsonl"))
    lines = [line for path in files for line in read_jsonl(path)]
    choice = choose_settings(lines)
    choice["tune_files"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    choice["chosen_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    (output / "frozen_settings.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print("chosen:", choice["chosen"], "mean validation WER", choice["mean_validation_wer_without_adaptation"], "->",
          choice["mean_validation_wer_with_chosen"], flush=True)
    for name, entry in list(choice["table"].items())[:8]:
        print(f"  {name}: {entry['mean_wer']}", flush=True)
    return 0


def command_test(arguments) -> int:
    frozen = json.loads(Path(arguments.frozen).read_text(encoding="utf-8"))
    if frozen["chosen"] == "none":
        print("the frozen choice is no adaptation: the transductive number equals the normal one", flush=True)
        settings = []
    else:
        settings = [(frozen["table"][frozen["chosen"]]["grid_index"], frozen["chosen_settings"])]
    folder = Path(arguments.output) / "transductive"
    folder.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(arguments, arguments.partition, settings, share_before=False, keep_predictions=True)
    for fold in sorted({task["fold"] for task in tasks}):
        if (folder / f"{arguments.partition}_fold{fold}.json").exists() and arguments.partition == "test":
            raise RuntimeError(f"{folder}/test_fold{fold}.json exists: test signers are scored once with the frozen settings")
    results: dict = {}
    run_tasks(tasks, arguments.workers, lambda line: results.setdefault(line["fold"], []).append(line))
    frozen_hash = hashlib.sha256(Path(arguments.frozen).read_bytes()).hexdigest()
    for fold, lines in results.items():
        predictions = [dict(p, signer=line["signer"]) for line in lines for p in line.pop("predictions", [])]
        with (folder / f"{arguments.partition}_fold{fold}_predictions.jsonl").open("w", encoding="utf-8") as handle:
            for row in predictions:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        (folder / f"{arguments.partition}_fold{fold}.json").write_text(json.dumps(
            {"label": "TRANSDUCTIVE: adapted to each signer's own unlabelled clips; report next to the normal number, never instead",
             "frozen_settings_file_sha256": frozen_hash, "chosen": frozen["chosen"], "lines": lines}, indent=1, ensure_ascii=False), encoding="utf-8")
        for line in lines:
            if line["setting"] != "none" or not settings:
                print(f"{arguments.partition} fold {fold} signer {line['signer']}: WER {line['before']['wer_greedy']} -> {line['after']['wer_greedy']} "
                      f"cpu {line.get('cpu_seconds')} s", flush=True)
    return 0


def command_summarise(arguments) -> int:
    output = Path(arguments.output)
    frozen = json.loads((output / "frozen_settings.json").read_text(encoding="utf-8"))
    rows = []
    for path in sorted((output / "transductive").glob("*_fold*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for line in payload["lines"]:
            if frozen["chosen"] == "none" or line["setting"] != "none":
                rows.append(line)
    tune = {(line["fold"], line["signer"]): line for path in output.glob("tune_fold*.jsonl") for line in read_jsonl(path)
            if line["setting"] == frozen["chosen"]}
    for (fold, signer), line in tune.items():
        if not any(r["fold"] == fold and r["signer"] == signer and r["partition"] == "validation" for r in rows):
            rows.append(line)
    rows.sort(key=lambda line: (line["partition"] != "validation", line["fold"], line["signer"]))
    keys = ("wer_greedy", "wer_bank_sentence", "wer_bank_sentence_after_no_match_rule", "accepted_share")
    table = ["| Partition | Fold | Signer | Clips | Model words WER before -> after | Bank sentence WER before -> after | "
             "Bank sentence with no-match rule before -> after | Shown share before -> after | Pseudo-labels (share, correct) | CPU s (threads) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    means = {}
    for line in rows:
        pairs = [(line["before"][key] * 100, line["after"][key] * 100) for key in keys]
        means.setdefault(line["partition"], []).append(pairs)
        cells = " | ".join(f"{b:.1f} -> {a:.1f}" for b, a in pairs)
        table.append(f"| {line['partition']} | {line['fold']} | {line['signer']} | {line['before']['clips']} | {cells} | "
                     f"{line.get('pseudo_labels', 0)} ({line.get('pseudo_label_share', 0):.2f}, {line.get('pseudo_label_precision')}) | "
                     f"{line.get('cpu_seconds')} ({line['threads']}) |")
    for partition, values in means.items():
        cells = " | ".join(f"{sum(v[k][0] for v in values) / len(values):.1f} -> {sum(v[k][1] for v in values) / len(values):.1f}"
                           for k in range(len(keys)))
        table.append(f"| {partition} mean | | {len(values)} signers | | {cells} | | |")
    text = f"Chosen on validation: {frozen['chosen']}\n\n" + "\n".join(table) + "\n"
    (output / "summary.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return 0


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "test"):
        sub = commands.add_parser(name)
        sub.add_argument("--run", action="append", required=True, help="FOLD=EXPERIMENT_FOLDER (repeatable)")
        sub.add_argument("--manifest", required=True)
        sub.add_argument("--sentence-bank", help="default: the bank stored in the checkpoint")
        sub.add_argument("--pose-path-remapping", default="{}")
        sub.add_argument("--cache-folder")
        sub.add_argument("--output", required=True)
        sub.add_argument("--workers", type=int, default=1)
        sub.add_argument("--threads", type=int, default=1)
        sub.add_argument("--batch-size", type=int, default=16, help="scoring batch size (the adaptation batch is in the settings)")
        sub.add_argument("--signers", type=lambda text: [int(v) for v in text.split(",")], help="only these signers (timing checks)")
        sub.add_argument("--clip-limit", type=int, help="first clips per signer only (smoke checks; not for results)")
        if name == "tune":
            sub.add_argument("--grid-indices", help="comma-separated indices of the default grid (default: all)")
            sub.add_argument("--settings-per-task", type=int, help="split each signer's settings into tasks of this size (more parallel workers)")
        else:
            sub.add_argument("--frozen", required=True)
            sub.add_argument("--partition", default="test", choices=["test", "validation"])
    for name in ("choose", "summarise"):
        commands.add_parser(name).add_argument("--output", required=True)
    parsed = parser.parse_args(arguments)
    return {"tune": command_tune, "choose": command_choose, "test": command_test, "summarise": command_summarise}[parsed.command](parsed)


if __name__ == "__main__":
    sys.exit(main())
