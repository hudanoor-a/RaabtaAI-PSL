"""Re-check an earlier extraction against the current gates, without extracting again.

Extracting one signer takes hours (signer 00: 5.6 h on Kaggle). When only the gates change, the saved
arrays are still valid, so this module:
  1. finds the signer in an earlier output (passed or failed folder);
  2. refuses it if that output was made with different extraction settings (Holistic or hand recovery):
     a signer's arrays must all come from the extraction in configs/pose_extraction.yaml;
  3. re-measures every clip from its saved <clip>.npy and hand_source.npy (nothing is detected again);
  4. applies the current gates and writes the signer to <dataset>/ or <dataset>_FAILED_VALIDATION/
     exactly as an extraction would, copying arrays, hand sources and review images unchanged.
A clip missing from the earlier output counts as not written, as in an extraction.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from raabta_pose_extraction.clip_discovery import NamedClip
from raabta_pose_extraction.extraction_pipeline import decide_signer_outcomes, write_run_outputs
from raabta_pose_extraction.kaggle_chain import find_earlier_signer_folder
from raabta_pose_extraction.quality_validation import (
    aggregate_by_signer,
    check_clip_integrity,
    evaluate_dataset_gates,
    measure_clip_quality,
)

LOGGER = logging.getLogger(__name__)
SETTINGS_THAT_MAKE_THE_ARRAYS = ("holistic", "hand_recovery")
REPORT_FIELDS_KEPT = ("frames_per_second", "frame_width_in_pixels", "frame_height_in_pixels", "frames_read", "seconds",
                      "settings_used", "retry_reasons", "recovery_counts", "primary_quality", "enhanced_quality", "review_images")


class RevalidationError(RuntimeError):
    """The earlier output cannot be reused without mixing extractions or guessing."""


def read_earlier_run(signer_folder: Path) -> tuple[dict, dict]:
    """(the summary of the earlier run that extracted this signer, its clip reports by clip identifier).
    Several runs may share an output folder, so the run summary that lists this signer is used."""
    run_folder, signer = signer_folder.parent, signer_folder.name
    candidates = sorted((run_folder / "run_summaries").glob("*.json")) + [run_folder / "extraction_summary.json"]
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in candidates if path.is_file()]
    summaries = [summary for summary in summaries if signer in summary.get("signer_outcomes", {})]
    if not summaries:
        raise RevalidationError(f"No run summary in {run_folder} lists {signer}: cannot tell which settings made these arrays.")
    summary = summaries[0]   # the run_summaries entry when there is one, else the latest-run copy
    reports = {}
    reports_file = run_folder / "clip_reports.jsonl"
    if reports_file.is_file():
        for line in reports_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                report = json.loads(line)
                reports[report["clip_identifier"]] = report     # later lines (later runs) win
    return summary, reports


def revalidate_earlier_signers(dataset_name: str, clips: list[NamedClip], earlier_output_folders: list[Path],
                               output_root: Path, configuration: dict) -> dict:
    """Re-gate the selected clips from an earlier output; returns a summary like run_dataset_extraction's."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    signers = sorted({clip.signer_folder_name for clip in clips})
    earlier = {}
    for signer in signers:
        folder = find_earlier_signer_folder([Path(f) for f in earlier_output_folders], dataset_name, signer)
        if folder is None:
            raise RevalidationError(f"{signer} is not in any earlier output: {[str(f) for f in earlier_output_folders]}")
        summary, reports = read_earlier_run(folder)
        for section in SETTINGS_THAT_MAKE_THE_ARRAYS:
            if summary.get("configuration", {}).get(section) != configuration[section]:
                raise RevalidationError(f"{folder} was extracted with different '{section}' settings; extract {signer} again.")
        earlier[signer] = {"folder": folder, "summary": summary, "reports": reports}
        LOGGER.info("%s: re-checking the earlier extraction in %s (no new detection).", signer, folder)

    staging = output_root / f"{dataset_name}_in_progress"
    shutil.rmtree(staging, ignore_errors=True)
    outlier_settings = configuration["quality"]["pose_outlier"]
    reports = []
    for clip in clips:
        identifier, source = clip.clip_identifier, earlier[clip.signer_folder_name]
        report = {"clip_identifier": identifier, "signer_folder_name": clip.signer_folder_name, "signer_number": clip.signer_number,
                  "sentence_number": clip.sentence_number, "repetition_number": clip.repetition_number,
                  "source": clip.relative_name, "source_kind": clip.source_kind}
        clip_source = source["folder"] / identifier
        rows_file, hand_file = clip_source / f"{identifier}.npy", clip_source / "hand_source.npy"
        if not (rows_file.is_file() and hand_file.is_file()):
            earlier_report = source["reports"].get(identifier, {})
            report.update(status=earlier_report.get("status") if earlier_report.get("status") not in (None, "written")
                          else "missing_in_earlier_output", error=earlier_report.get("error"))
            reports.append(report)
            continue
        rows, hand_source = np.load(rows_file), np.load(hand_file)
        report_file = clip_source / "extraction_report.json"
        earlier_report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.is_file() else {}
        report.update({key: earlier_report.get(key) for key in REPORT_FIELDS_KEPT})
        problems = check_clip_integrity(rows)
        if hand_source.shape != (rows.shape[0], 2):
            problems.append(f"hand_source shape {hand_source.shape} does not match {rows.shape[0]} frames")
        report["integrity_problems"] = problems
        if problems:
            report["status"] = "integrity_failed"
            reports.append(report)
            continue
        report["quality"] = measure_clip_quality(rows, hand_source, outlier_settings)
        report["revalidated_from"] = str(clip_source)
        target = staging / dataset_name / clip.signer_folder_name / identifier
        shutil.copytree(clip_source, target)
        report["status"] = "written"
        (target / "extraction_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        reports.append(report)

    written = [report for report in reports if report["status"] == "written"]
    signer_summary = aggregate_by_signer(written)
    gates = evaluate_dataset_gates(signer_summary, configuration["quality"]["dataset_gates"], has_reference=False)
    signer_outcomes = decide_signer_outcomes(clips, reports, gates,
                                             configuration["quality"]["dataset_gates"]["maximum_unwritten_clip_percent"])
    first = earlier[signers[0]]["summary"]
    summary = {
        "dataset_name": dataset_name, "revalidated_from_earlier_output": {s: str(e["folder"]) for s, e in earlier.items()},
        "clips_selected": len(clips), "clips_written": len(written),
        "status_counts": {status: sum(r["status"] == status for r in reports) for status in sorted({r["status"] for r in reports})},
        "passed_signers": sorted(s for s, o in signer_outcomes.items() if o["passed"]),
        "failed_signers": sorted(s for s, o in signer_outcomes.items() if not o["passed"]),
        "signer_outcomes": signer_outcomes, "passed": all(o["passed"] for o in signer_outcomes.values()),
        "signers": signer_summary, "gates": gates, "configuration": configuration,
        "hand_recovery_calibration": first.get("hand_recovery_calibration"),
        "hand_recovery_applied": first.get("hand_recovery_applied"), "mediapipe_version": first.get("mediapipe_version"),
        "earlier_extraction_input_folders": first.get("input_folders"),
    }
    write_run_outputs(output_root, dataset_name, staging, signer_outcomes, summary, reports, first.get("hand_recovery_calibration"))
    LOGGER.info("Dataset %s (re-checked): %d signers passed %s, %d failed %s.", dataset_name, len(summary["passed_signers"]),
                summary["passed_signers"], len(summary["failed_signers"]), summary["failed_signers"])
    return summary
