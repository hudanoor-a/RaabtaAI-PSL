"""Dataset manifest: the pose-clip inventory joined with verified annotations, one JSON line per intended clip.

Pipeline position: scripts/build_dataset_manifest.py writes it; splits, training, evaluation and the
validation notebooks read it. Statistics (signers, sentences, clips, vocabulary) are computed from the
actual data, never hardcoded.

Every intended clip stays in the manifest, including clips whose extraction failed (status
`extraction_failed`) and clips without a verified annotation (`annotation_status` != "verified"), so
evaluation can count them instead of silently evaluating only the easy clips. Each available clip also
gets downstream quality metrics and a provisional quality tier (A/B/C) computed from its arrays.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from raabta_mvs.annotation_loading import AnnotationSet, MissingAnnotationError
from raabta_mvs.pose_loading import PoseClipRecord, PoseDataError, read_pose_clip
from raabta_mvs.run_provenance import compute_json_hash

MANIFEST_FORMAT_VERSION = "mvs_dataset_manifest_v1"


def build_manifest_entries(records: list[PoseClipRecord], annotations: AnnotationSet | None, compute_quality: bool = True,
                           minimum_body_joint_visibility: float = 0.5, tier_settings: dict | None = None) -> list[dict]:
    from raabta_mvs.pose_extraction_comparison import assign_quality_tier, measure_clip_metrics
    entries = []
    for record in sorted(records, key=lambda item: (item.dataset_name, item.signer_id, item.sentence_id, item.repetition_id or 0)):
        entry = record.to_dictionary()
        entry["gloss_sequence"], entry["urdu_text"], entry["annotation_status"], entry["annotation_provenance"] = None, None, "missing", None
        if annotations is not None:
            try:
                glosses, urdu, provenance = annotations.resolve_clip_target(record.clip_id, record.sentence_id)
                entry.update(gloss_sequence=list(glosses), urdu_text=urdu, annotation_status="verified", annotation_provenance=provenance)
            except MissingAnnotationError as error:
                entry["annotation_status"] = f"missing: {error}"
        entry["quality"], entry["quality_tier"] = None, None
        if record.status == "available" and compute_quality:
            try:
                clip = read_pose_clip(record, minimum_body_joint_visibility)
                metrics = measure_clip_metrics(clip)
                entry["frame_count"] = clip.frame_count
                entry["quality"] = metrics
                entry["quality_tier"] = assign_quality_tier(metrics, tier_settings)["tier"]
                entry["read_notes"] = clip.notes
            except PoseDataError as error:
                entry.update(status="unreadable", failure_reason=str(error), quality_tier="C")
        elif record.status != "available":
            entry["quality_tier"] = "C"
        entries.append(entry)
    return entries


def summarise_manifest(entries: list[dict]) -> dict:
    available = [entry for entry in entries if entry["status"] == "available"]
    annotated = [entry for entry in available if entry["annotation_status"] == "verified"]
    by_dataset: dict = {}
    for dataset in sorted({entry["dataset_name"] for entry in entries}):
        subset = [entry for entry in entries if entry["dataset_name"] == dataset]
        usable = [entry for entry in subset if entry["status"] == "available" and entry["annotation_status"] == "verified"]
        by_dataset[dataset] = {
            "intended_clips": len(subset), "available_clips": sum(entry["status"] == "available" for entry in subset),
            "failed_or_unreadable_clips": sum(entry["status"] != "available" for entry in subset),
            "annotated_available_clips": len(usable), "signers": sorted({entry["signer_id"] for entry in subset}),
            "sentences": len({entry["sentence_id"] for entry in subset}),
            "vocabulary_size_in_annotations": len({gloss for entry in usable for gloss in entry["gloss_sequence"]}),
            "quality_tier_counts": dict(Counter(entry["quality_tier"] for entry in subset)),
            "extraction_labels": sorted({entry["extraction_label"] for entry in subset}),
            "layouts": sorted({str(entry["layout"]) for entry in subset}),
            "frames_per_second_known_clips": sum(entry.get("frames_per_second") is not None for entry in subset),
            "frame_size_known_clips": sum(bool(entry.get("frame_width_in_pixels")) for entry in subset),
            "total_frames": sum(int(entry.get("frame_count") or 0) for entry in subset),
        }
    labels = {(entry["dataset_name"], entry["extraction_label"], str(entry["layout"])) for entry in available}
    per_dataset_versions = Counter(dataset for dataset, _, _ in labels)
    return {"format_version": MANIFEST_FORMAT_VERSION, "intended_clips": len(entries), "available_clips": len(available),
            "annotated_available_clips": len(annotated), "datasets": by_dataset,
            "mixed_extraction_versions_within_a_dataset": any(count > 1 for count in per_dataset_versions.values())}


def compute_manifest_hash(entries: list[dict]) -> str:
    return compute_json_hash([{key: entry.get(key) for key in ("dataset_name", "clip_id", "status", "landmark_path", "gloss_sequence",
                                                               "urdu_text", "extraction_label")} for entry in entries])


def write_manifest(entries: list[dict], output_file: Path) -> dict:
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("".join(json.dumps(entry, ensure_ascii=False, default=str) + "\n" for entry in entries), encoding="utf-8")
    summary = summarise_manifest(entries)
    summary["manifest_hash"] = compute_manifest_hash(entries)
    output_file.with_name(output_file.stem + "_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def load_manifest(path: Path) -> list[dict]:
    entries = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [(entry["dataset_name"], entry["clip_id"]) for entry in entries]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ValueError(f"manifest {path} has duplicate clip IDs: {duplicates[:10]}")
    return entries


def remap_pose_paths(entries: list[dict], remapping: dict | None) -> list[dict]:
    """Replace path prefixes (e.g. a Kaggle mount that moved from /kaggle/input/<slug> to /kaggle/input/datasets/<owner>/<slug>).
    The mapping is explicit configuration and is recorded with the experiment; nothing is guessed."""
    if not remapping:
        return entries
    remapped = []
    for entry in entries:
        entry = dict(entry)
        for key in ("landmark_path", "hand_source_path", "report_path"):
            value = entry.get(key)
            for old, new in remapping.items():
                if value and value.startswith(old):
                    entry[key] = new + value[len(old):]
                    break
        remapped.append(entry)
    return remapped


def check_extraction_version_consistency(entries: list[dict], allow_mixed: bool) -> None:
    """Refuse to mix extraction versions (labels/layouts) of one dataset in one experiment unless explicitly allowed."""
    versions: dict = {}
    for entry in entries:
        if entry["status"] == "available":
            versions.setdefault(entry["dataset_name"], set()).add((entry["extraction_label"], str(entry["layout"])))
    mixed = {dataset: sorted(found) for dataset, found in versions.items() if len(found) > 1}
    if mixed and not allow_mixed:
        raise ValueError(f"the manifest mixes extraction versions within a dataset: {mixed}. Build one manifest per extraction "
                         "version, or set data.allow_mixed_extraction_versions: true for a deliberate experiment.")
