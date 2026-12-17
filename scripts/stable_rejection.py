"""A more stable "no match" rule for the sentence app, chosen on validation signers only (numpy only, no model).

Input: the per-clip scores of every bank sentence from scripts/score_bank_sentences.py (validation and test clips of
each fold and seed). The app's decision is rebuilt exactly as sentence_matching.match_sentence makes it (hard rules:
quality tier C, unreliable normalisation, no feasible sentence; then the per-frame score, top-two margin and greedy
edit distance thresholds). Nothing about the model changes: its glosses and word error rate are untouched.

Two views of every clip:
  known    the full 65-sentence bank (normal use): correct shown, wrong shown, or "no match".
  unknown  the clip's own sentence taken out of the bank (leave-one-sentence-out open-set proxy, as in
           /tmp/raabta-robust scripts/open_set_check.py): anything shown is a wrong answer.

Steps (run in this order, `select` never reads test clips):
  check    rebuild the saved decisions with the saved thresholds; reproduce the current calibration
  select   compare rule designs on validation signers only (leave-one-validation-signer-out and bootstrap), write the
           frozen choice to --choice
  report   apply the current rule and the frozen choice to the test signers once; per-signer tables, seed changes

  python scripts/stable_rejection.py check  --scores SCORES --runs RUNS.json --sentence-bank BANK --output OUT
  python scripts/stable_rejection.py select --scores SCORES --runs RUNS.json --sentence-bank BANK --output OUT --choice choice.json
  python scripts/stable_rejection.py report --scores SCORES --runs RUNS.json --sentence-bank BANK --output OUT --choice choice.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raabta_mvs import bank_matcher as matcher  # noqa: E402  (numpy only)

REJECT_TIERS = ("C",)
INF = math.inf


# ---- data -----------------------------------------------------------------------------------------------------------

def edit_distance(first, second) -> int:
    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def load_bank(path: str) -> tuple[list[str], dict]:
    order, glosses = [], {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            sentence = str(entry["sentence_id"])
            if sentence not in glosses:
                order.append(sentence)
                glosses[sentence] = tuple(entry["gloss_sequence"])
    return order, glosses


def view_of(record: dict, removed: str | None, order: list[str], glosses: dict) -> dict:
    """The app's signals for one clip with `removed` taken out of the bank (None = full bank)."""
    if record.get("failed"):
        return {"hard": "failed_input", "best": None, "per_frame": None, "margin": None, "ned": None, "top5": []}
    scores = record["scores"]
    items = [(sentence, -INF if scores.get(sentence) is None else scores[sentence]) for sentence in order if sentence != removed]
    ranked = sorted(items, key=lambda item: item[1], reverse=True)      # stable: ties keep bank order, as SentenceBank.rank
    best_id, best = ranked[0]
    finite = math.isfinite(best)
    second = next((value for sentence, value in ranked[1:] if glosses[sentence] != glosses[best_id]), None)
    margin = (best - second if finite and second is not None and math.isfinite(second) else (INF if finite else None))
    per_frame = best / max(int(record["output_length"]), 1) if finite else None
    ned = edit_distance(glosses[best_id], record["predicted_glosses"]) / max(len(glosses[best_id]), 1) if finite else None
    hard = None
    if record.get("quality_tier") in REJECT_TIERS:
        hard = "insufficient_input_quality"
    elif not record.get("normalization_reliable", True):
        hard = "unreliable_normalization"
    elif not finite:
        hard = "no_feasible_candidate"
    top5 = [sentence for sentence, value in ranked[:5] if math.isfinite(value)]
    return {"hard": hard, "best": best_id if finite else None, "per_frame": per_frame, "margin": margin, "ned": ned, "top5": top5}


class Partition:
    """Arrays for one run's partition: known view and unknown view of every annotated clip."""

    def __init__(self, records: list[dict], order: list[str], glosses: dict):
        self.records = records
        self.signer = np.array([r["signer_id"] for r in records])
        self.sentence = np.array([r["reference_sentence_id"] for r in records])
        for name, removed in (("k", lambda r: None), ("u", lambda r: r["reference_sentence_id"])):
            views = [view_of(r, removed(r), order, glosses) for r in records]
            setattr(self, name + "_hard", np.array([v["hard"] is not None for v in views]))
            setattr(self, name + "_usable", np.array([v["per_frame"] is not None for v in views]))
            setattr(self, name + "_pf", np.array([-INF if v["per_frame"] is None else v["per_frame"] for v in views]))
            setattr(self, name + "_mg", np.array([-INF if v["margin"] is None else v["margin"] for v in views]))
            setattr(self, name + "_ned", np.array([INF if v["ned"] is None else v["ned"] for v in views]))
            setattr(self, name + "_best", np.array([v["best"] or "" for v in views]))
            top5 = np.empty(len(views), dtype=object)
            top5[:] = [v["top5"] for v in views]
            setattr(self, name + "_top5", top5)
        self.k_correct = self.k_best == self.sentence

    def subset(self, mask: np.ndarray) -> "Partition":
        other = object.__new__(Partition)
        index = np.flatnonzero(mask) if mask.dtype == bool else mask
        other.records = [self.records[i] for i in index]
        for key, value in vars(self).items():
            if isinstance(value, np.ndarray):
                setattr(other, key, value[mask])
        return other

    def accept(self, rule: dict, view: str) -> np.ndarray:
        pf, mg, ned, hard = (getattr(self, f"{view}_{name}") for name in ("pf", "mg", "ned", "hard"))
        return (~hard & (pf >= rule.get("frame", -INF)) & (mg >= rule.get("margin", -INF)) & (ned <= rule.get("edit", INF)))

    def outcome_with_matcher(self, rule: dict, settings: dict, distances: dict) -> dict:
        """The app with the bank matcher on (inference.infer_pose_clip): fused choice and acceptance per clip, both views.
        distances: clip_id -> {sentence: hand distance} or None (no hand signature)."""
        counts = {"clips": len(self.records), "correct": 0, "wrong": 0, "rejected": 0, "unknown_shown": 0, "changed_by_matcher": 0}
        for view in ("k", "u"):
            model_accepted = self.accept(rule, view)
            for i, record in enumerate(self.records):
                margin = getattr(self, f"{view}_mg")[i]
                choice = matcher.fuse_sentence_choice(list(getattr(self, f"{view}_top5")[i]), None if margin == -INF else float(margin),
                                                      distances.get(record["clip_id"]), settings)
                accepted, _ = matcher.decide_acceptance(choice, bool(model_accepted[i]), settings, bool(getattr(self, f"{view}_hard")[i]))
                if view == "u":
                    counts["unknown_shown"] += bool(accepted)
                elif not accepted:
                    counts["rejected"] += 1
                else:
                    counts["correct" if choice["sentence_id"] == self.sentence[i] else "wrong"] += 1
                    counts["changed_by_matcher"] += choice["changed"]
        return counts

    def outcome(self, rule: dict) -> dict:
        known = self.accept(rule, "k")
        unknown = self.accept(rule, "u")
        return {"clips": int(len(known)), "correct": int((known & self.k_correct).sum()), "wrong": int((known & ~self.k_correct).sum()),
                "rejected": int((~known).sum()), "unknown_shown": int(unknown.sum())}


def load_runs(parsed, order, glosses, partitions: tuple = ("validation", "test")) -> dict:
    """{(seed, fold): {partition: Partition, "saved": {partition: ...}, "templates": ...}} for the given partitions only.
    `select` passes ("validation",): test clips are dropped as they are read (before any view is built) and no test file
    (metrics, distances, templates) is opened, so the choice cannot depend on test data."""
    runs = json.loads(Path(parsed.runs).read_text())
    out = {}
    for run in runs:
        records = []
        for line in (Path(parsed.scores) / f"{run['name']}.jsonl").open(encoding="utf-8"):
            record = json.loads(line)
            if record["partition"] in partitions and record.get("annotated"):
                records.append(record)
        entry = {"name": run["name"], "saved": {}, "templates": None, "distances": None}
        for partition in partitions:
            metrics = json.loads((Path(run["run_folder"]) / "evaluation" / partition / "metrics.json").read_text())
            entry["saved"][partition] = {"rejection_settings": metrics["rejection_settings"], "calibration": metrics.get("rejection_calibration")}
            entry[partition] = Partition([r for r in records if r["partition"] == partition], order, glosses)
        if "test" in partitions:
            # the app's matcher: templates saved next to the checkpoint (inference.py "auto") and all-sentence distances
            templates = Path(run["run_folder"]) / "checkpoints" / matcher.TEMPLATE_FILE_NAME
            distances = Path(parsed.scores) / f"{run['name']}_distances.jsonl"
            if templates.is_file() and distances.is_file():
                entry["templates"] = matcher.HandShapeTemplates.load(templates).settings
                entry["distances"] = {row["clip_id"]: row["distances"] for row in map(json.loads, distances.open(encoding="utf-8"))}
        out[(run["seed"], run["fold"])] = entry
    return out


def saved_rule(settings: dict) -> dict:
    rule = {}
    if settings.get("minimum_best_log_probability_per_output_frame") is not None:
        rule["frame"] = settings["minimum_best_log_probability_per_output_frame"]
    if settings.get("minimum_top_two_score_margin") is not None:
        rule["margin"] = settings["minimum_top_two_score_margin"]
    if settings.get("maximum_normalized_greedy_edit_distance") is not None:
        rule["edit"] = settings["maximum_normalized_greedy_edit_distance"]
    return rule


def describe_rule(rule: dict) -> str:
    parts = []
    if "frame" in rule and rule["frame"] != -INF:
        parts.append(f"per-frame >= {rule['frame']:.3g}")
    if "margin" in rule and rule["margin"] != -INF:
        parts.append(f"gap >= {rule['margin']:.3g}")
    if "edit" in rule and rule["edit"] != INF:
        parts.append(f"edit <= {rule['edit']:.2f}")
    return ", ".join(parts) or "hard rules only"


# ---- calibrators (validation only) ------------------------------------------------------------------------------------

def calibrate_current(part: Partition, quantile_grid: int = 25) -> dict:
    """sentence_matching.calibrate_rejection_thresholds, unchanged: balanced accuracy of accept-iff-correct on the known
    view, 25-quantile grids, no unknown sentences. Returns the rule and the number of wrong examples it saw."""
    usable = part.k_usable
    per_frame, margins, label = part.k_pf[usable], part.k_mg[usable], part.k_correct[usable]
    if not label.any() or label.all():   # no correct or no wrong examples: not calibrated (sentence_matching does the same)
        return {"rule": {}, "wrong_examples": int((~label).sum())}
    finite_margins = margins[np.isfinite(margins)]
    frame_grid = np.unique(np.quantile(per_frame, np.linspace(0, 1, quantile_grid)))
    margin_grid = np.unique(np.concatenate([[-np.inf], np.quantile(finite_margins, np.linspace(0, 1, quantile_grid)) if finite_margins.size else []]))
    best = None
    for frame_threshold in np.concatenate([[-np.inf], frame_grid]):
        for margin_threshold in margin_grid:
            accept = (per_frame >= frame_threshold) & (margins >= margin_threshold)
            score = ((accept & label).sum() / label.sum() + (~accept & ~label).sum() / (~label).sum()) / 2
            if best is None or score > best[0] + 1e-12:
                best = (score, frame_threshold, margin_threshold)
    rule = {}
    if best[1] != -np.inf:
        rule["frame"] = float(best[1])
    if best[2] != -np.inf:
        rule["margin"] = float(best[2])
    return {"rule": rule, "wrong_examples": int((~label).sum())}


def threshold_grid(values: np.ndarray, points: int) -> np.ndarray:
    values = values[np.isfinite(values)]
    return np.unique(np.concatenate([[-np.inf], np.quantile(values, np.linspace(0, 1, points))])) if values.size else np.array([-np.inf])


EDIT_GRID = (INF, 0.0, 0.34, 0.5)


def calibrate_design(part: Partition, design: dict) -> dict:
    """design: {"signals": subset of frame/margin/edit, "objective": balanced | capped, "unknown_cap": u, "wrong_cap": w}.
    Negatives include every validation clip seen as an unknown sentence (leave-one-sentence-out)."""
    usable = ~part.k_hard
    known_correct = usable & part.k_correct
    known_wrong = usable & ~part.k_correct
    unknown = ~part.u_hard
    grids = {}
    points = design.get("grid_points", 101 if len(design["signals"]) == 1 else 41)
    if "frame" in design["signals"]:
        grids["frame"] = threshold_grid(np.concatenate([part.k_pf[usable], part.u_pf[unknown]]), points)
    if "margin" in design["signals"]:
        grids["margin"] = threshold_grid(np.concatenate([part.k_mg[usable], part.u_mg[unknown]]), points)
    frame_grid = grids.get("frame", np.array([-np.inf]))
    margin_grid = grids.get("margin", np.array([-np.inf]))
    edit_grid = EDIT_GRID if "edit" in design["signals"] else (INF,)
    # per-clip pass flags, evaluated on the grid with broadcasting
    kf = part.k_pf[:, None] >= frame_grid[None, :]
    km = part.k_mg[:, None] >= margin_grid[None, :]
    uf = part.u_pf[:, None] >= frame_grid[None, :]
    um = part.u_mg[:, None] >= margin_grid[None, :]
    n_known = max(int(usable.sum()), 1)
    n_correct, n_wrong_total, n_unknown = max(int(known_correct.sum()), 1), int(known_wrong.sum()), max(len(part.u_pf), 1)
    best = None
    for edit in edit_grid:
        ke = (part.k_ned <= edit)
        ue = (part.u_ned <= edit)
        # [clips, frames, margins] is large; loop over margins instead
        for j, margin in enumerate(margin_grid):
            k_accept = kf & (km[:, j] & ke & usable)[:, None]
            u_accept = uf & (um[:, j] & ue & unknown)[:, None]
            correct = (k_accept & known_correct[:, None]).sum(0)
            wrong = (k_accept & known_wrong[:, None]).sum(0)
            unknown_shown = u_accept.sum(0)
            if design["objective"] == "balanced":
                # negatives: known wrong answers and unknown sentences pooled, one weight per example
                specificity = 1 - (wrong + unknown_shown) / (n_wrong_total + n_unknown)
                score = (correct / n_correct + specificity) / 2
            else:
                shown = np.maximum(correct + wrong, 1)
                ok = (unknown_shown / n_unknown <= design["unknown_cap"]) & (wrong / shown <= design["wrong_cap"])
                score = np.where(ok, correct / n_correct, -1.0)
            i = int(np.argmax(score))
            if best is None or score[i] > best[0] + 1e-12:
                best = (float(score[i]), float(frame_grid[i]), float(margin), float(edit))
    rule = {}
    if best[1] != -INF:
        rule["frame"] = best[1]
    if best[2] != -INF:
        rule["margin"] = best[2]
    if best[3] != INF:
        rule["edit"] = best[3]
    return {"rule": rule, "wrong_examples": int(known_wrong.sum()), "unknown_examples": int(unknown.sum()), "objective_value": best[0]}


def build_designs() -> dict:
    designs = {}
    for signals in (("frame",), ("margin",), ("frame", "margin"), ("frame", "edit"), ("frame", "margin", "edit")):
        key = "+".join(signals)
        designs[f"{key} | balanced+unknown"] = {"signals": signals, "objective": "balanced"}
        for cap in (0.02, 0.05, 0.10):
            designs[f"{key} | unknown<={int(cap * 100)}%"] = {"signals": signals, "objective": "capped", "unknown_cap": cap, "wrong_cap": 0.01}
    return designs


def calibrate(part: Partition, name: str, designs: dict) -> dict:
    return calibrate_current(part) if name == "current" else calibrate_design(part, designs[name])


# ---- helpers ------------------------------------------------------------------------------------------------------------

def known_rejection_rate(part: Partition, rule: dict) -> float:
    return float((~part.accept(rule, "k")).mean())


def fold_signers(fold: int) -> dict:
    folds = json.loads((Path(__file__).resolve().parents[1] / "configs" / "psl_three_fold_signers.json").read_text())["folds"]
    return folds[fold]


def percent(a, b) -> str:
    return f"{100 * a / b:.1f}" if b else "-"


# ---- actions --------------------------------------------------------------------------------------------------------------

def action_check(parsed, runs) -> dict:
    """The rebuild must equal the saved decisions with the saved thresholds; the reproduced calibration must equal the saved one."""
    out = {}
    for key, run in sorted(runs.items()):
        entry = {}
        for partition in ("validation", "test"):
            part = run[partition]
            rule = saved_rule(run["saved"]["test"]["rejection_settings"])
            accept = part.accept(rule, "k")
            saved = np.array([r.get("saved_status") == "accepted" for r in part.records])
            same_best = np.array([r.get("check_same_best", False) for r in part.records])
            differences = np.array([abs(r["check_per_frame_difference"]) for r in part.records if r.get("check_per_frame_difference") is not None])
            entry[partition] = {"clips": len(part.records), "same_best_sentence": int(same_best.sum()),
                                "same_glosses": int(sum(r.get("check_same_glosses", False) for r in part.records)),
                                "max_per_frame_difference": float(differences.max()) if differences.size else None,
                                "same_accept_decision": int((accept == saved).sum()) if partition == "test" else None}
        reproduced = calibrate_current(run["validation"])
        entry["saved_rule"] = describe_rule(saved_rule(run["saved"]["test"]["rejection_settings"]))
        entry["reproduced_rule"] = describe_rule(reproduced["rule"])
        entry["reproduced_wrong_examples"] = reproduced["wrong_examples"]
        entry["saved_wrong_examples"] = (run["saved"]["validation"]["calibration"] or {}).get("negatives")
        out[f"seed{key[0]}_fold{key[1]}"] = entry
    return out


def action_select(parsed, runs) -> dict:
    """Validation only. For each design: (a) leave-one-validation-signer-out: choose on one validation signer, score
    the other; (b) seed agreement of the rule chosen on the full validation set, measured on validation clips;
    (c) bootstrap of the validation clips: how often the rule type changes and how much the validation rejection moves."""
    designs = build_designs()
    names = ["current"] + list(designs)
    generator = np.random.default_rng(0)
    table = {}
    for name in names:
        held = {"correct": 0, "wrong": 0, "rejected": 0, "clips": 0, "unknown_shown": 0}
        held_worst_wrong_rate, held_worst_unknown_rate = 0.0, 0.0
        type_flips, rate_spread, seed_rate_change = [], [], []
        for (seed, fold), run in sorted(runs.items()):
            part = run["validation"]
            signers = fold_signers(fold)["validation"]
            for chosen, other in ((signers[0], signers[1]), (signers[1], signers[0])):
                rule = calibrate(part.subset(part.signer == chosen), name, designs)["rule"]
                result = part.subset(part.signer == other).outcome(rule)
                for k in held:
                    held[k] += result[k]
                shown = result["correct"] + result["wrong"]
                held_worst_wrong_rate = max(held_worst_wrong_rate, result["wrong"] / max(shown, 1))
                held_worst_unknown_rate = max(held_worst_unknown_rate, result["unknown_shown"] / max(result["clips"], 1))
            if parsed.bootstrap:
                full = calibrate(part, name, designs)["rule"]
                types, rates = [], []
                for _ in range(parsed.bootstrap):
                    sample = part.subset(generator.integers(0, len(part.records), len(part.records)))
                    rule = calibrate(sample, name, designs)["rule"]
                    types.append(tuple(sorted(k for k, v in rule.items() if abs(v) != INF)))
                    rates.append(known_rejection_rate(part, rule))
                main_type = tuple(sorted(k for k, v in full.items() if abs(v) != INF))
                type_flips.append(float(np.mean([t != main_type for t in types])))
                rate_spread.append(float(np.percentile(rates, 90) - np.percentile(rates, 10)))
        for fold in sorted({fold for _, fold in runs}):
            if all((seed, fold) in runs for seed in (1, 2)):
                rules = [calibrate(runs[(seed, fold)]["validation"], name, designs)["rule"] for seed in (1, 2)]
                # validation rejection of each seed's own rule on its own validation clips
                rates = [known_rejection_rate(runs[(seed, fold)]["validation"], rule) for seed, rule in zip((1, 2), rules)]
                seed_rate_change.append(abs(rates[0] - rates[1]))
        table[name] = {"held_out_signer": held, "held_out_correct_rate": held["correct"] / max(held["clips"], 1),
                       "held_out_wrong_among_shown": held["wrong"] / max(held["correct"] + held["wrong"], 1),
                       "held_out_unknown_shown_rate": held["unknown_shown"] / max(held["clips"], 1),
                       "worst_signer_wrong_among_shown": held_worst_wrong_rate, "worst_signer_unknown_shown": held_worst_unknown_rate,
                       "bootstrap_rule_type_change": float(np.mean(type_flips)) if type_flips else None,
                       "bootstrap_rejection_spread_10_90": float(np.mean(rate_spread)) if rate_spread else None,
                       "seed_validation_rejection_change": float(np.mean(seed_rate_change)) if seed_rate_change else None}
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in table[name].items() if k != "held_out_signer"}), flush=True)
    return table


def action_report(parsed, runs, choice: dict) -> dict:
    designs = build_designs()
    out = {"choice": choice, "runs": {}}
    for (seed, fold), run in sorted(runs.items()):
        rules = {"current": saved_rule(run["saved"]["test"]["rejection_settings"]),
                 "chosen": calibrate(run["validation"], choice["design"], designs)["rule"]}
        reproduced = calibrate_current(run["validation"])
        chosen_info = calibrate(run["validation"], choice["design"], designs)
        entry = {"rules": {k: v for k, v in rules.items()}, "rule_text": {k: describe_rule(v) for k, v in rules.items()},
                 "current_wrong_examples": reproduced["wrong_examples"],
                 "chosen_wrong_examples": chosen_info["wrong_examples"], "chosen_unknown_examples": chosen_info.get("unknown_examples"),
                 "validation": {k: run["validation"].outcome(v) for k, v in rules.items()},
                 "test_per_signer": {}}
        part = run["test"]
        for signer in sorted(set(part.signer.tolist())):
            mine = part.subset(part.signer == signer)
            entry["test_per_signer"][int(signer)] = {k: mine.outcome(v) for k, v in rules.items()}
            # with the bank matcher on: the app default for the current rule; for the chosen rule only when the matcher
            # file is named explicitly (its rule file turns "auto" off). None = no templates saved: matcher off
            entry["test_per_signer"][int(signer)].update(
                {f"{k}_with_matcher": (mine.outcome_with_matcher(v, run["templates"], run["distances"]) if run["templates"] else None)
                 for k, v in rules.items()})
        out["runs"][f"seed{seed}_fold{fold}"] = entry
        # the chosen rule in the app's calibration file format (inference.py --rejection-calibration-file)
        calibration = {"thresholds_calibrated": True, "design": choice["design"], "use_with_bank_matcher": False,
                       "minimum_best_log_probability_per_output_frame": rules["chosen"].get("frame"),
                       "minimum_top_two_score_margin": rules["chosen"].get("margin"),
                       "maximum_normalized_greedy_edit_distance": rules["chosen"].get("edit"),
                       "validation_wrong_known_examples": chosen_info["wrong_examples"],
                       "validation_unknown_sentence_examples": chosen_info.get("unknown_examples"),
                       "provenance": {"run_folder": run["name"], "partition": "validation"}}
        (Path(parsed.output) / f"rejection_calibration_stable_seed{seed}_fold{fold}.json").write_text(json.dumps(calibration, indent=1))
    return out


def write_report_tables(report: dict) -> str:
    lines = ["| Seed | Fold | Signer | Clips | Current: correct / wrong / no match / unknown shown % | Chosen: correct / wrong / no match / unknown shown % |",
             "| --- | --- | --- | --- | --- | --- |"]
    totals = {}
    for name, entry in report["runs"].items():
        seed, fold = name.split("_")
        for signer, results in entry["test_per_signer"].items():
            cells = []
            for rule in ("current", "chosen"):
                r = results[rule]
                cells.append(f"{r['correct']} / {r['wrong']} / {r['rejected']} / {percent(r['unknown_shown'], r['clips'])}")
                total = totals.setdefault((seed, rule), {"clips": 0, "correct": 0, "wrong": 0, "rejected": 0, "unknown_shown": 0})
                for key in total:
                    total[key] += r[key]
            lines.append(f"| {seed[4:]} | {fold[4:]} | {signer} | {results['current']['clips']} | {cells[0]} | {cells[1]} |")
    for seed in ("seed1", "seed2"):
        cells = []
        for rule in ("current", "chosen"):
            t = totals.get((seed, rule))
            cells.append(f"{t['correct']} / {t['wrong']} / {t['rejected']} / {percent(t['unknown_shown'], t['clips'])}" if t else "-")
        lines.append(f"| {seed[4:]} | all | all 6 | {totals.get((seed, 'current'), {}).get('clips', '-')} | {cells[0]} | {cells[1]} |")
    lines += ["", "| Seed | Rule | Bank matcher | Correct | Wrong | No match | Simulated missing-sentence shown % |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for seed in ("seed1", "seed2"):
        for rule in ("current", "chosen"):
            for suffix, label in (("", "off"), ("_with_matcher", "on (app default)" if rule == "current" else "on (explicit override: matcher file named)")):
                total = {"clips": 0, "correct": 0, "wrong": 0, "rejected": 0, "unknown_shown": 0}
                missing = False
                for name, entry in report["runs"].items():
                    if not name.startswith(seed):
                        continue
                    for results in entry["test_per_signer"].values():
                        r = results.get(rule + suffix)
                        if r is None:   # no templates saved next to this checkpoint: the app runs without the matcher
                            missing = True
                            r = results[rule]
                        for key in total:
                            total[key] += r[key]
                note = " (no templates saved: same as off)" if suffix and missing else ""
                lines.append(f"| {seed[4:]} | {rule} | {label}{note} | {total['correct']} | {total['wrong']} | {total['rejected']} | "
                             f"{percent(total['unknown_shown'], total['clips'])} |")
    return "\n".join(lines)


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("check", "select", "report"))
    parser.add_argument("--scores", required=True, help="folder of <run name>.jsonl from score_bank_sentences.py")
    parser.add_argument("--runs", required=True, help="JSON list of {name, seed, fold, run_folder}")
    parser.add_argument("--sentence-bank", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--choice", help="frozen choice JSON (written by select's operator, read by report)")
    parser.add_argument("--bootstrap", type=int, default=50)
    parsed = parser.parse_args(arguments)
    order, glosses = load_bank(parsed.sentence_bank)
    runs = load_runs(parsed, order, glosses, ("validation",) if parsed.action == "select" else ("validation", "test"))
    output = Path(parsed.output)
    output.mkdir(parents=True, exist_ok=True)
    if parsed.action == "check":
        result = action_check(parsed, runs)
    elif parsed.action == "select":
        result = action_select(parsed, runs)
    else:
        result = action_report(parsed, runs, json.loads(Path(parsed.choice).read_text()))
        (output / "report_table.md").write_text(write_report_tables(result), encoding="utf-8")
        print(write_report_tables(result))
    (output / f"{parsed.action}.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    if parsed.action == "check":
        print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
