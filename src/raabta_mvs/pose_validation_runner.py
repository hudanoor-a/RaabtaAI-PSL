"""Run the extraction validation for any subset of PSL, ArabSign (arsl) and Isharah, one by one and combined.

Pipeline position: notebooks/pose_extraction/validate_pose_extraction.ipynb and scripts/compare_pose_extractions.py. See
pose_extraction_comparison.py for the metrics. Outputs (in specification.output_folder):
  <dataset>/<dataset>_per_clip.csv, _paired_per_clip.csv, _per_signer.csv, _paired_per_signer.csv, _dataset_level.csv,
  <dataset>/<dataset>_summary.json, <dataset>/integrity.json, <dataset>/visual_comparisons/*.png
  combined/combined_per_clip.csv, combined_dataset_level.csv, combined_paired_dataset_level.csv, combined_summary.json
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from raabta_mvs.pose_extraction_comparison import (
    aggregate_rows,
    compare_extractions,
    measure_extraction,
    sample_records,
    summarise_paired_rows,
    write_comparison_reports,
    write_rows_csv,
    write_visual_comparisons,
)
from raabta_mvs.pose_loading import discover_pose_clips, drop_failures_that_were_later_written

LOGGER = logging.getLogger("raabta_mvs")
IDENTIFIER_WIDTHS = {"isharah": {"signer": 2, "sentence": 4}, "psl": {"signer": 2, "sentence": 2}, "arsl": {"signer": 2, "sentence": 2}}
KNOWN_DATASETS = tuple(IDENTIFIER_WIDTHS)


def discover_version(dataset_name: str, roots: list, label: str, pattern: str | None) -> tuple[list, list]:
    if not roots:
        return [], []
    records, problems = discover_pose_clips(roots, dataset_name, label, pattern, IDENTIFIER_WIDTHS[dataset_name])
    return drop_failures_that_were_later_written(records), problems


def deduplicate(records: list) -> list:
    """Keep the first available record per identity (duplicates are listed in integrity.json, not hidden)."""
    seen, kept = set(), []
    for record in records:
        if record.identity_key in seen:
            continue
        seen.add(record.identity_key)
        kept.append(record)
    return kept


def run_pose_validation(specification: dict) -> dict:
    output_folder = Path(specification["output_folder"])
    seed = int(specification.get("seed", 20261125))
    maximum = specification.get("maximum_clips_per_signer")
    visual_count = int(specification.get("visual_examples_per_kind", 3))
    tier_settings = specification.get("tier_settings")
    unknown = set(specification["datasets"]) - set(KNOWN_DATASETS)
    if unknown:
        raise ValueError(f"unknown datasets {sorted(unknown)}; use {KNOWN_DATASETS}")
    all_rows, all_paired, per_dataset = [], [], {}
    for dataset_name, settings in specification["datasets"].items():
        folder = output_folder / dataset_name
        folder.mkdir(parents=True, exist_ok=True)
        previous, previous_problems = discover_version(dataset_name, settings.get("previous_roots") or [], "previous",
                                                       settings.get("previous_clip_name_pattern"))
        improved, improved_problems = discover_version(dataset_name, settings.get("improved_roots") or [], "improved",
                                                       settings.get("improved_clip_name_pattern"))
        integrity = {"previous_discovery_problems": previous_problems[:500], "improved_discovery_problems": improved_problems[:500],
                     "previous_records": len(previous), "improved_records": len(improved)}
        previous_counts = Counter(record.identity_key for record in previous)
        improved_counts = Counter(record.identity_key for record in improved)
        shared = previous_counts.keys() & improved_counts.keys()
        integrity.update(
            matched_ids=len(shared),
            previous_only_ids=sorted(previous_counts.keys() - improved_counts.keys(), key=str),
            improved_only_ids=sorted(improved_counts.keys() - previous_counts.keys(), key=str),
            previous_duplicates=[{"identity": key, "count": count} for key, count in previous_counts.items() if count > 1],
            improved_duplicates=[{"identity": key, "count": count} for key, count in improved_counts.items() if count > 1],
            sample_seed=seed,
        )
        # Sample the union once so a selected clip is measured in both versions when available.
        candidates = deduplicate(previous + improved)
        selected = {record.identity_key for record in sample_records(candidates, maximum, seed)}
        integrity["selected_ids"] = sorted(selected, key=str)
        previous = [record for record in deduplicate(previous) if record.identity_key in selected]
        improved = [record for record in deduplicate(improved) if record.identity_key in selected]
        if previous and improved:
            result = compare_extractions(previous, improved, tier_settings=tier_settings)
            visuals = write_visual_comparisons(result["paired_rows"], previous, improved, folder / "visual_comparisons", visual_count, seed=seed)
        else:
            result = {"previous_rows": measure_extraction(previous, tier_settings=tier_settings) if previous else [],
                      "improved_rows": measure_extraction(improved, tier_settings=tier_settings) if improved else [],
                      "paired_rows": [], "pairing": {"paired_clips": 0, "note": "only one extraction version given: no paired comparison"}}
            visuals = []
        rows = result["previous_rows"] + result["improved_rows"]
        integrity["incompatible_or_corrupt_files"] = [{"clip_id": r["clip_id"], "label": r["extraction_label"], "reason": r["failure_reason"]}
                                                      for r in rows if r["status"] == "incompatible_or_corrupt"][:200]
        integrity["extraction_failures_listed_by_the_extraction"] = sum(r["status"] == "extraction_failed" for r in rows)
        (folder / "integrity.json").write_text(json.dumps(integrity, indent=1, default=str), encoding="utf-8")
        summary = write_comparison_reports(result, folder, dataset_name)
        summary["visual_comparisons"] = visuals
        summary["sampled_clips_per_signer"] = maximum
        summary["integrity"] = integrity
        per_dataset[dataset_name] = summary
        all_rows.extend(rows)
        all_paired.extend(result["paired_rows"])
        LOGGER.info("%s: %d previous rows, %d improved rows, %d paired", dataset_name, len(result["previous_rows"]),
                    len(result["improved_rows"]), len(result["paired_rows"]))
    combined_folder = output_folder / "combined"
    combined_folder.mkdir(parents=True, exist_ok=True)
    write_rows_csv(all_rows, combined_folder / "combined_per_clip.csv")
    dataset_level = aggregate_rows(all_rows, ("dataset_name", "extraction_label")) + aggregate_rows(all_rows, ("extraction_label",))
    paired_level = summarise_paired_rows(all_paired, ("dataset_name",)) + [dict(summarise_paired_rows(all_paired, ())[0], dataset_name="all")
                                                                           if all_paired else {}]
    write_rows_csv(dataset_level, combined_folder / "combined_dataset_level.csv")
    write_rows_csv([row for row in paired_level if row], combined_folder / "combined_paired_dataset_level.csv")
    combined = {"datasets": list(per_dataset), "dataset_level": dataset_level, "paired_dataset_level": [row for row in paired_level if row],
                "notes": ["Holistic hands are a pseudo-reference: higher coverage is not proof of more accurate landmarks.",
                          "Frame-level comparisons need equal frame counts; mismatches are counted, not aligned.",
                          "Metrics unavailable for a dataset (e.g. hand provenance in older extractions) are None, not estimated."]}
    (combined_folder / "combined_summary.json").write_text(json.dumps(combined, indent=1, default=str), encoding="utf-8")
    failed = [row for row in all_rows if row["status"] != "available"]
    regressions = [row for row in all_paired
                   if (row["previous_status"] == "available" and row["improved_status"] != "available")
                   or (row["improved_quality_tier"] or "C") > (row["previous_quality_tier"] or "C")
                   or any((row.get(f"delta_{part}_coverage") or 0) < 0 for part in ("left_hand", "right_hand", "face", "pose"))]
    write_rows_csv(dataset_level, output_folder / "dataset_comparison.csv")
    write_rows_csv(all_rows, output_folder / "per_clip_metrics.csv")
    write_rows_csv(aggregate_rows(all_rows, ("dataset_name", "extraction_label", "signer_id")),
                   output_folder / "per_signer_metrics.csv")
    write_rows_csv(failed, output_folder / "failed_samples.csv")
    write_rows_csv(regressions, output_folder / "regression_samples.csv")
    (output_folder / "summary.json").write_text(json.dumps({"per_dataset": per_dataset, **combined}, indent=1, default=str), encoding="utf-8")
    reasons = []
    if not all_paired or not per_dataset or any(not summary["pairing"]["paired_clips"] for summary in per_dataset.values()):
        reasons.append("Paired evidence is missing for at least one configured dataset.")
    if maximum:
        reasons.append("Sampling is enabled. A full comparison is required before dataset freeze.")
    if failed or any(any(summary["integrity"][field] for field in (
        "previous_only_ids", "improved_only_ids", "previous_duplicates", "improved_duplicates",
        "previous_discovery_problems", "improved_discovery_problems",
    )) for summary in per_dataset.values()):
        reasons.append("Resolve or explain discovered inventory and integrity differences.")
    gate = {"status": "blocked" if reasons else "pending_review", "reasons": reasons,
            "paired_clips": len(all_paired), "failed_samples": len(failed), "regression_samples": len(regressions),
            "review_required": "Review paired anatomical and temporal quality and record approval in DECISIONS.md."}
    (output_folder / "quality_gate_report.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
    return {"per_dataset": per_dataset, "combined_summary": combined}
