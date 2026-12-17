"""Choice of scoring-time fixes from scripts/tt_screen.py records, by configs/tt_screen_selection_rule.json (numpy only).

  select  reads VALIDATION records only (records_validation_*.jsonl): checks every option, picks family winners, asks
          for the combined pipeline run when two or more families win (then run again), writes the frozen choice with
          the per fold and seed cutoffs (fitted on clean validation clips of both validation signers).
  test    the frozen choice against plain on the TEST records (records_test_*.jsonl), once.

  python scripts/tt_screen_select.py select --records OUT --runs configs/tt_screen_runs.json --sentence-bank BANK \\
      --rule configs/tt_screen_selection_rule.json --choice configs/tt_screen_choice.json --output OUT/select.json
  python scripts/tt_screen_select.py test --records OUT --runs ... --sentence-bank BANK --rule ... --choice ... --output OUT/test.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stable_rejection as sr  # noqa: E402  (main's no-match rule code, numpy only)

DESIGN = {"signals": ("frame",), "objective": "balanced"}       # "frame | balanced+unknown", the design of the rule files
FOLDS = json.loads((Path(__file__).resolve().parents[1] / "configs" / "psl_three_fold_signers.json").read_text())["folds"]


# ---- records ----------------------------------------------------------------------------------------------------------

class Records:
    def __init__(self, folder: Path, partition: str, order, glosses):
        self.rows: dict = {}
        for path in sorted(folder.glob(f"records_{partition}_*.jsonl")):
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                assert row["partition"] == partition
                row["quality_tier"] = row.get("tier")
                row["annotated"] = True
                self.rows.setdefault((row["seed"], row["stress"], row["fix"]), []).append(row)
        self.seeds = sorted({key[0] for key in self.rows})
        self.order, self.glosses = order, glosses
        self.sample = {seed: {r["clip_id"] for r in self.rows.get((seed, "jitter_0.03", "plain"), [])} for seed in self.seeds}

    def get(self, seed: int, stress: str, fix: str) -> list[dict]:
        if (seed, stress, fix) in self.rows:
            return self.rows[(seed, stress, fix)]
        parts = [p for p in fix.split("+") if p != "fill"] if not stress.startswith("keep") else fix.split("+")
        reduced = "+".join(parts) or "plain"
        if reduced != fix:          # fill changes nothing when no frames are missing
            return self.get(seed, stress, reduced)
        raise KeyError((seed, stress, fix))

    def has(self, seed, stress, fix) -> bool:
        try:
            self.get(seed, stress, fix)
            return True
        except KeyError:
            return False


def signer_wer(rows: list[dict]) -> dict:
    errors, words = {}, {}
    for row in rows:
        predicted = [] if row.get("failed") else row["predicted_glosses"]
        errors[row["signer_id"]] = errors.get(row["signer_id"], 0) + sr.edit_distance(row["reference_glosses"], predicted)
        words[row["signer_id"]] = words.get(row["signer_id"], 0) + len(row["reference_glosses"])
    return {s: 100 * errors[s] / words[s] for s in sorted(errors)}


def mean(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def wer_mean(rows) -> float:
    return mean(signer_wer(rows).values())


# ---- app view -------------------------------------------------------------------------------------------------------

def fit_cutoff(rows: list[dict], order, glosses) -> float:
    part = sr.Partition(rows, order, glosses)
    rule = sr.calibrate_design(part, DESIGN)["rule"]
    return rule.get("frame", -math.inf)


def answers(rows: list[dict], cutoff: float) -> dict:
    counts = {"clips": len(rows), "correct": 0, "wrong": 0, "none": 0}
    for row in rows:
        if row.get("failed") or row.get("tier") == "C" or not row.get("normalization_reliable", True) or row.get("per_frame") is None \
                or row["per_frame"] < cutoff:
            counts["none"] += 1
        elif row["best_sentence_id"] == row["reference_sentence_id"]:
            counts["correct"] += 1
        else:
            counts["wrong"] += 1
    return counts


def unknown_shown(rows: list[dict], cutoff: float, order, glosses) -> int:
    part = sr.Partition(rows, order, glosses)
    return int(part.accept({"frame": cutoff}, "u").sum())


def add(total: dict, more: dict) -> None:
    for key, value in more.items():
        total[key] = total.get(key, 0) + value


def rates(counts: dict) -> dict:
    clips, shown = max(counts["clips"], 1), max(counts["correct"] + counts["wrong"], 1)
    out = {"correct_per_input": 100 * counts["correct"] / clips, "wrong_per_input": 100 * counts["wrong"] / clips,
           "no_match_per_input": 100 * counts["none"] / clips, "wrong_among_shown": 100 * counts["wrong"] / shown}
    if "unknown_shown" in counts:
        out["missing_sentence_shown"] = 100 * counts["unknown_shown"] / clips
    return dict(out, **counts)


def cross_fit_app(records: Records, fix: str, stresses: list[str]) -> dict:
    """Validation app view: per fold and seed, fit on one validation signer's clean clips, score the other, swap.
    {seed: {"clean": counts, stress: counts, "per_signer": {signer: counts}}}."""
    out = {}
    for seed in records.seeds:
        clean_rows = records.get(seed, "clean", fix)
        result = {"clean": {}, "per_signer": {}}
        for fold in FOLDS:
            first, second = fold["validation"]
            for fitted_on, scored in ((first, second), (second, first)):
                cutoff = fit_cutoff([r for r in clean_rows if r["signer_id"] == fitted_on], records.order, records.glosses)
                mine = [r for r in clean_rows if r["signer_id"] == scored]
                counts = dict(answers(mine, cutoff), unknown_shown=unknown_shown(mine, cutoff, records.order, records.glosses))
                add(result["clean"], counts)
                result["per_signer"][scored] = rates(counts)
                for stress in stresses:
                    rows = [r for r in records.get(seed, stress, fix) if r["signer_id"] == scored]
                    add(result.setdefault(stress, {}), answers(rows, cutoff))
        out[seed] = {key: (rates(value) if key != "per_signer" else value) for key, value in result.items()}
    return out


def final_cutoffs(records: Records, fix: str, runs: dict) -> dict:
    """Cutoff per run, fitted on the clean clips of both validation signers of the fold (for the app and the test)."""
    out = {}
    for name, run in runs.items():
        rows = [r for r in records.get(run["seed"], "clean", fix) if r["run"] == name]
        out[name] = fit_cutoff(rows, records.order, records.glosses)
    return out


# ---- checks ---------------------------------------------------------------------------------------------------------

def families_of(fix: str, rule: dict) -> list[str]:
    return [name for name, family in rule["families"].items() if any(part in family["options"] for part in fix.split("+"))]


def evaluate(records: Records, fix: str, rule: dict, app_baseline: dict | None, app: dict | None, partition_signers=None) -> dict:
    """Every rule check for one option (or combination) against plain on the given records."""
    stresses = [s for levels in rule["stresses"].values() for s in levels]
    limits = rule["clean_limits"]
    seeds = records.seeds
    out = {"fix": fix, "checks": {}}
    # clean (all clips)
    plain_clean = {seed: signer_wer(records.get(seed, "clean", "plain")) for seed in seeds}
    fix_clean = {seed: signer_wer(records.get(seed, "clean", fix)) for seed in seeds}
    rise_seed = {seed: mean(fix_clean[seed].values()) - mean(plain_clean[seed].values()) for seed in seeds}
    signers = sorted(plain_clean[seeds[0]])
    rise_signer = {s: mean(fix_clean[seed][s] - plain_clean[seed][s] for seed in seeds) for s in signers}
    out["clean"] = {"plain_mean": mean(mean(plain_clean[s].values()) for s in seeds), "fix_mean": mean(mean(fix_clean[s].values()) for s in seeds),
                    "rise_mean": mean(rise_seed.values()), "rise_per_seed": rise_seed, "rise_per_signer": rise_signer,
                    "plain_per_signer": {s: mean(plain_clean[seed][s] for seed in seeds) for s in signers},
                    "fix_per_signer": {s: mean(fix_clean[seed][s] for seed in seeds) for s in signers}}
    out["checks"]["clean_mean"] = out["clean"]["rise_mean"] <= limits["maximum_mean_rise"]
    out["checks"]["clean_per_seed"] = all(v <= limits["maximum_rise_per_seed"] for v in rise_seed.values())
    out["checks"]["clean_per_signer"] = all(v <= limits["maximum_rise_per_signer_seed_mean"] for v in rise_signer.values())
    # stresses (sample clips)
    level = {}
    for stress in stresses:
        per_seed = {seed: (wer_mean(records.get(seed, stress, "plain")), wer_mean(records.get(seed, stress, fix))) for seed in seeds}
        level[stress] = {"plain": mean(p for p, _ in per_seed.values()), "fix": mean(f for _, f in per_seed.values()), "per_seed": per_seed}
        level[stress]["rise"] = level[stress]["fix"] - level[stress]["plain"]
    out["stress"] = level
    out["checks"]["no_regression"] = all(v["rise"] <= 0.50 for v in level.values())
    sample_clean = {seed: [r for r in records.get(seed, "clean", "plain") if r["clip_id"] in records.sample[seed]] for seed in seeds}
    sample_clean_fix = {seed: [r for r in records.get(seed, "clean", fix) if r["clip_id"] in records.sample[seed]] for seed in seeds}
    out["targets"] = {}
    for family in families_of(fix, rule):
        target = rule["families"][family]["target"]
        levels = rule["stresses"][target]
        b_seed = {seed: mean(level[s]["per_seed"][seed][0] for s in levels) for seed in seeds}
        f_seed = {seed: mean(level[s]["per_seed"][seed][1] for s in levels) for seed in seeds}
        c = mean(wer_mean(sample_clean[seed]) for seed in seeds)
        b, f = mean(b_seed.values()), mean(f_seed.values())
        need = max(0.5, 0.25 * max(0.0, b - c))
        item = {"target": target, "B": b, "C": c, "fix": f, "gain": b - f, "needed_gain": need, "B_minus_C": b - c,
                "gain_per_seed": {seed: b_seed[seed] - f_seed[seed] for seed in seeds},
                "plain_barely_degrades": b - c < 0.5}
        item["passes"] = (not item["plain_barely_degrades"]) and item["gain"] >= need and all(g > 0 for g in item["gain_per_seed"].values())
        if family == "smoothing":
            own_clean = mean(wer_mean(sample_clean_fix[seed]) for seed in seeds)
            item["noisy_minus_own_clean"] = f - own_clean
            item["passes"] = item["passes"] and item["noisy_minus_own_clean"] <= 3.0
        out["targets"][family] = item
    out["checks"]["target_gain"] = bool(out["targets"]) and all(t["passes"] for t in out["targets"].values())
    # app
    if app is not None:
        out["app"] = app
        out["app_baseline"] = app_baseline
        clean_ok = all(app[s]["clean"]["wrong_among_shown"] <= 1.0 and app[s]["clean"]["missing_sentence_shown"] <= 5.0
                       and app_baseline[s]["clean"]["correct_per_input"] - app[s]["clean"]["correct_per_input"] <= 0.5 for s in seeds)
        stress_ok = True
        out["app_stress"] = {}
        for stress in stresses:
            wrong_up = mean(app[s][stress]["wrong_per_input"] - app_baseline[s][stress]["wrong_per_input"] for s in seeds)
            correct_down = mean(app_baseline[s][stress]["correct_per_input"] - app[s][stress]["correct_per_input"] for s in seeds)
            out["app_stress"][stress] = {"wrong_shown_rise": wrong_up, "correct_shown_drop": correct_down}
            stress_ok = stress_ok and wrong_up <= 0.5 and correct_down <= 0.5
        out["checks"]["app_clean"] = clean_ok
        out["checks"]["app_stress"] = stress_ok
    out["passes"] = all(out["checks"].values())
    return out


def targeted_wer(result: dict) -> float:
    return mean(t["fix"] for t in result["targets"].values())


def targeted_gain(result: dict) -> float:
    return mean(t["gain"] for t in result["targets"].values())


# ---- actions ----------------------------------------------------------------------------------------------------------

def load_common(parsed):
    order, glosses = sr.load_bank(parsed.sentence_bank)
    runs = json.loads(Path(parsed.runs).read_text())["runs"]
    rule = json.loads(Path(parsed.rule).read_text())
    return order, glosses, runs, rule


def action_select(parsed) -> int:
    order, glosses, runs, rule = load_common(parsed)
    records = Records(Path(parsed.records), "validation", order, glosses)
    stresses = [s for levels in rule["stresses"].values() for s in levels]
    # check: refitting plain on both validation signers gives the cutoffs of the rule files
    rule_check = {}
    plain_cutoffs = final_cutoffs(records, "plain", runs)
    for name, run in runs.items():
        saved = json.loads(Path(run["rule_file"]).read_text())["minimum_best_log_probability_per_output_frame"]
        rule_check[name] = {"refit": plain_cutoffs[name], "rule_file": saved, "difference": plain_cutoffs[name] - saved}
    app_plain = cross_fit_app(records, "plain", stresses)
    results = {}
    options = [o for family in rule["families"].values() for o in family["options"]]
    for fix in options:
        app = cross_fit_app(records, fix, stresses)     # fill: clean rows are plain's, so are its cutoffs
        results[fix] = evaluate(records, fix, rule, app_plain, app)
    winners = {}
    for family_name, family in rule["families"].items():
        passing = [o for o in family["options"] if results[o]["passes"]]
        if not passing:
            continue
        best = min(targeted_wer(results[o]) for o in passing)
        winners[family_name] = next(o for o in family["options"] if o in passing and targeted_wer(results[o]) <= best + 0.1)
    decision = {"family_winners": winners}
    combination = None
    if len(winners) >= 2:
        combination = "+".join(sorted(winners.values(), key=lambda o: ("fill" not in o, "level" not in o, o)))
        decision["combination"] = combination
        # scored when its own rows exist on every stress where all of its parts act (fill acts only on frame drops)
        needed = ["clean"] + [s for s in stresses if s.startswith("keep")] if "fill" in combination else ["clean"] + stresses
        if all((seed, stress, combination) in records.rows or (stress == "clean" and "fill" in combination)
               for seed in records.seeds for stress in needed):
            results[combination] = evaluate(records, combination, rule, app_plain, cross_fit_app(records, combination, stresses))
            decision["combination_passes"] = results[combination]["passes"]
        else:
            decision["combination_needs_scoring"] = True
    if not winners:
        winner = "plain"
    elif len(winners) == 1:
        winner = next(iter(winners.values()))
    elif decision.get("combination_needs_scoring"):
        winner = None
    elif decision["combination_passes"]:
        winner = combination
    else:
        winner = max(winners.values(), key=lambda o: targeted_gain(results[o]))
    decision["winner"] = winner
    report = {"partition": "validation", "rule_file_check": rule_check, "app_plain": app_plain, "results": results, "decision": decision,
              "sample_clips_per_seed": {s: len(c) for s, c in records.sample.items()}}
    Path(parsed.output).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    if winner is None:
        print(f"combination needs scoring: {combination}")
        return 0
    choice = {"frozen_before_test": True, "rule": parsed.rule, "winner": winner,
              "settings": describe(winner), "family_winners": winners,
              "combination": combination, "combination_passes": decision.get("combination_passes"),
              "cutoffs_per_run": final_cutoffs(records, winner, runs) if winner != "plain" else plain_cutoffs,
              "plain_cutoffs_per_run": plain_cutoffs,
              "validation_summary": {fix: {"passes": r["passes"], "checks": r["checks"]} for fix, r in results.items()}}
    Path(parsed.choice).write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print(json.dumps({"winner": winner, "family_winners": winners, "checks": choice["validation_summary"]}, indent=1))
    return 0


def describe(fix: str) -> dict:
    text = {"plain": "no fix",
            "s3_raw_bodyface": "3-frame centred moving average of x, y of body and face points on the raw landmarks, hands untouched",
            "s5_raw_bodyface": "5-frame centred moving average of x, y of body and face points on the raw landmarks, hands untouched",
            "s5_raw_all": "5-frame centred moving average of x, y of all points on the raw landmarks",
            "s5_norm_all": "5-frame centred moving average of all points after normalisation (helm/robust-fixes temporal_smoothing)",
            "fill": "missing frames filled back to the training frame rate by linear interpolation; trigger: timing known and the camera rate below the training rate",
            "level_clip": "rotate the clip so the median shoulder line is level",
            "level_frame": "rotate each frame so its shoulder line is level"}
    return {part: text[part] for part in fix.split("+")}


def action_test(parsed) -> int:
    order, glosses, runs, rule = load_common(parsed)
    choice = json.loads(Path(parsed.choice).read_text())
    winner = choice["winner"]
    validation = Records(Path(parsed.records), "validation", order, glosses)
    test = Records(Path(parsed.records), "test", order, glosses)
    stresses = [s for levels in rule["stresses"].values() for s in levels]
    report = {"partition": "test", "winner": winner}
    # frozen cutoffs, app view on test
    app, app_base = {}, {}
    for seed in test.seeds:
        for fix, target, cutoffs in ((winner, app, choice["cutoffs_per_run"]), ("plain", app_base, choice["plain_cutoffs_per_run"])):
            result = {"clean": {}, "per_signer": {}}
            for name, run in runs.items():
                if run["seed"] != seed:
                    continue
                cutoff = cutoffs[name]
                clean = [r for r in test.get(seed, "clean", fix) if r["run"] == name]
                for signer in sorted({r["signer_id"] for r in clean}):
                    mine = [r for r in clean if r["signer_id"] == signer]
                    counts = dict(answers(mine, cutoff), unknown_shown=unknown_shown(mine, cutoff, order, glosses))
                    add(result["clean"], counts)
                    result["per_signer"][signer] = rates(counts)
                for stress in stresses:
                    if test.has(seed, stress, fix):
                        add(result.setdefault(stress, {}), answers([r for r in test.get(seed, stress, fix) if r["run"] == name], cutoff))
            target[seed] = {key: (rates(value) if key != "per_signer" else value) for key, value in result.items()}
    report["app"], report["app_plain"] = app, app_base
    if winner == "plain":
        report["passes"] = True
    else:
        result = evaluate(test, winner, rule, app_base, app)
        report["result"] = result
        # overall (12 signers) and test clean means
        overall = {}
        for fix in ("plain", winner):
            per_seed = []
            for seed in test.seeds:
                both = {**signer_wer(validation.get(seed, "clean", fix)), **signer_wer(test.get(seed, "clean", fix))}
                per_seed.append(mean(both.values()))
            overall[fix] = mean(per_seed)
        report["overall_clean_mean"] = overall
        report["test_clean_mean"] = {"plain": result["clean"]["plain_mean"], winner: result["clean"]["fix_mean"]}
        extra = {"overall_within_0.30_of_2.73": abs(overall[winner] - 2.73) <= 0.30,
                 "test_within_0.30_of_2.40": abs(result["clean"]["fix_mean"] - 2.40) <= 0.30}
        # fold 1 seed 1 alone (packaged model)
        name = next(n for n, r in runs.items() if r["seed"] == 1 and r["fold"] == 1)
        own_plain = signer_wer([r for r in test.get(1, "clean", "plain") if r["run"] == name])
        own_fix = signer_wer([r for r in test.get(1, "clean", winner) if r["run"] == name])
        rise = {s: own_fix[s] - own_plain[s] for s in own_plain}
        packaged = {"plain": own_plain, "fix": own_fix, "rise_mean": mean(rise.values()), "rise_per_signer": rise,
                    "wrong_among_shown": {s: app[1]["per_signer"][s]["wrong_among_shown"] for s in own_plain}}
        extra["packaged_clean_mean"] = packaged["rise_mean"] <= rule["clean_limits"]["maximum_mean_rise"]
        extra["packaged_clean_per_signer"] = all(v <= rule["clean_limits"]["maximum_rise_per_signer_seed_mean"] for v in rise.values())
        extra["packaged_wrong_among_shown"] = all(v <= 1.0 for v in packaged["wrong_among_shown"].values())
        report["packaged_fold1_seed1"] = packaged
        report["test_only_checks"] = extra
        report["passes"] = result["passes"] and all(extra.values())
    report["final"] = winner if report["passes"] else "plain"
    Path(parsed.output).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"winner": winner, "passes": report["passes"], "final": report["final"],
                      "checks": report.get("result", {}).get("checks"), "test_only": report.get("test_only_checks")}, indent=1))
    return 0


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("select", "test"))
    for name in ("--records", "--runs", "--sentence-bank", "--rule", "--choice", "--output"):
        parser.add_argument(name, required=True)
    parsed = parser.parse_args(arguments)
    return action_select(parsed) if parsed.action == "select" else action_test(parsed)


if __name__ == "__main__":
    sys.exit(main())
