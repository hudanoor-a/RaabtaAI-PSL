"""Audit and prepare one extraction version per dataset without modifying pose inputs."""

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

from build_dataset_manifest import IDENTIFIER_WIDTHS
from raabta_mvs.annotation_loading import (
    MissingAnnotationError, build_sentence_bank, find_unknown_override_clips, load_annotations,
    load_isharah_annotations, save_sentence_bank,
)
from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.dataset_manifest import build_manifest_entries, write_manifest
from raabta_mvs.dataset_splitting import create_split_manifest, load_split_manifest, write_split_manifest
from raabta_mvs.experiment_pipeline import prepare_experiment_data
from raabta_mvs.pose_loading import (
    CLIP_REPORTS_FILE_NAME, discover_pose_clips, drop_failures_that_were_later_written, format_clip_identifier,
)
from raabta_pose_extraction.dataset_packaging import declared_signer


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_dataset(name, settings, repository, output, commit):
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output / "integrity.json"
    audit = {"dataset": name, "repository_commit": commit, "status": "failed", "settings": settings}
    try:
        return run_stages(name, settings, repository, output, audit)
    except Exception as error:
        audit["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(audit_path, audit)


def run_stages(name, settings, repository, output, audit):
    roots = settings["pose_roots"]
    label = settings.get("extraction_label", "previous")
    records, problems = discover_pose_clips(roots, name, label, settings.get("clip_name_pattern"), IDENTIFIER_WIDTHS[name])
    records = drop_failures_that_were_later_written(records)
    known = {record.clip_id for record in records}
    reported_written = set()
    for root in roots:
        for report_path in Path(root).rglob(CLIP_REPORTS_FILE_NAME):
            for line in report_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("status") == "written" and row.get("signer_number") is not None:
                    reported_written.add(format_clip_identifier(
                        int(row["signer_number"]), row["sentence_number"], row.get("repetition_number"), IDENTIFIER_WIDTHS[name],
                    ))
    available = {record.clip_id for record in records if record.status == "available"}
    for record in records:
        if record.status != "available":
            continue
        pose = Path(record.landmark_path)
        root = next(Path(root) for root in roots if pose.is_relative_to(root))
        try:
            signer = declared_signer(name, root, pose)
            if signer is not None and signer != record.signer_id:
                problems.append(f"{pose}: signer directory indicates {signer}, clip indicates {record.signer_id}")
        except ValueError as error:
            problems.append(str(error))
    if source_index := settings.get("pose_source_index"):
        with Path(source_index).open(encoding="utf-8-sig", newline="") as handle:
            indexed = [Path(row["output"]).stem for row in csv.DictReader(handle) if Path(row["output"]).parts[0] == name]
        audit["missing_indexed_poses"] = sorted(set(indexed) - available)
        audit["unindexed_poses"] = sorted(available - set(indexed))
        if not indexed or len(set(indexed)) != len(indexed) or audit["missing_indexed_poses"] or audit["unindexed_poses"]:
            problems.append("The packaging source index does not match the attached pose files.")
    audit["written_reports_without_pose"] = sorted(reported_written - available)
    if audit["written_reports_without_pose"]:
        problems.append("Extraction logs report written poses that are missing from the attachment.")
    inventory = settings.get("expected_inventory")
    if inventory:
        with Path(inventory).open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["dataset_name"] == name]
        expected = {row["clip_id"].strip(): int(row["signer_id"]) for row in rows}
        if not expected or "" in expected or len(expected) != len(rows):
            raise ValueError("Expected inventory needs unique, nonempty clip IDs for this dataset.")
        missing = sorted(expected.keys() - known)
        unexpected = sorted(known - expected.keys())
        wrong_signers = sorted({r.clip_id for r in records if r.clip_id in expected and expected[r.clip_id] != r.signer_id})
        audit.update(missing_inventory_clips=missing, unexpected_inventory_clips=unexpected, wrong_inventory_signers=wrong_signers)
        if missing or unexpected or wrong_signers:
            problems.append("Clip identities or signer IDs differ from the expected inventory.")
    audit.update(discovery_problems=problems, expected_inventory_checked=bool(inventory))
    if len(known) != len(records):
        raise ValueError("Duplicate clip identities prevent auditing the manifest.")

    entries = build_manifest_entries(records, None)
    manifest = output / f"{name}_{label}.jsonl"
    audit["manifest"] = write_manifest(entries, manifest)
    audit["expected_pose_shape"] = "(T > 0, 1662)"
    audit["clips_by_signer"] = dict(sorted(Counter(entry["signer_id"] for entry in entries).items()))
    audit["failed_or_unreadable"] = [{key: entry.get(key) for key in ("clip_id", "landmark_path", "status", "failure_reason")}
                                     for entry in entries if entry["status"] != "available"]
    if problems or not audit["manifest"]["available_clips"] or any(entry["status"] == "unreadable" for entry in entries):
        raise ValueError("Pose integrity check failed. Review integrity.json before freezing a split.")

    annotation_files = settings.get("annotations") or []
    mapping_file = settings.get("annotation_mapping")
    if annotation_files and mapping_file:
        raise ValueError("Choose canonical annotations or a source-column mapping.")
    if not annotation_files and not mapping_file:
        audit["status"] = "awaiting_annotations"
        return audit
    if mapping_file:
        mapping_path = Path(mapping_file)
        mapping = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
        mapping["path"] = str(mapping_path.parent / mapping["path"])
        annotations = load_isharah_annotations(mapping, name)
    else:
        annotations = load_annotations(annotation_files, name, require_urdu=name == "psl")
    unknown = find_unknown_override_clips(annotations, known)
    for entry in entries:
        try:
            glosses, urdu, provenance = annotations.resolve_clip_target(entry["clip_id"], entry["sentence_id"])
        except MissingAnnotationError:
            continue
        entry.update(gloss_sequence=list(glosses), urdu_text=urdu, annotation_status="verified", annotation_provenance=provenance)
    missing = [entry["clip_id"] for entry in entries if entry["status"] == "available"
               and (entry["annotation_status"] != "verified" or (name == "psl" and not entry["urdu_text"]))]
    audit.update(annotation_summary=annotations.describe(), unknown_override_clip_ids=unknown, missing_annotations=missing)
    audit["manifest"] = write_manifest(entries, manifest)
    if unknown or missing:
        raise ValueError("Annotations do not cover the usable pose inventory. Review integrity.json.")
    if name == "psl":
        bank = build_sentence_bank(annotations, {entry["sentence_id"] for entry in entries})
        if not bank:
            raise ValueError("PSL needs verified sentence-level Urdu and glosses for the sentence bank.")
        save_sentence_bank(bank, output / "psl_sentence_bank.jsonl")

    split_path = output / f"{name}_signer_independent.json"
    frozen = settings.get("frozen_split") or (split_path if split_path.exists() else None)
    if frozen:
        split = load_split_manifest(Path(frozen), entries)
        if split["dataset_name"] != name or split["protocol"] != "signer_independent" or len(split["folds"]) != 1:
            raise ValueError("Expected this dataset's frozen signer-independent split.")
        fold = split["folds"][0]
        signer_by_clip = {entry["clip_id"]: entry["signer_id"] for entry in entries}
        if {clip for clips in fold["clips"].values() for clip in clips} != known or any(
            signer_by_clip[clip] not in fold["signers"][partition]
            for partition, clips in fold["clips"].items() for clip in clips
        ):
            raise ValueError("The inventory differs from the frozen split. Restore the original clip identities.")
        if Path(frozen).resolve() != split_path.resolve():
            shutil.copyfile(frozen, split_path)
    else:
        split = create_split_manifest(entries, name, "signer_independent", settings.get("seed", 20261125))
        write_split_manifest(split, split_path)
    audit["split_hash"] = split["split_hash"]
    audit["split_signers"] = split["folds"][0]["signers"]

    config_name = "mvs_isharah_pretraining.yaml" if name == "isharah" else "mvs_training.yaml"
    config = load_training_configuration(repository / "configs" / config_name, [
        f"data.manifest_path={manifest}", f"data.split_manifest_path={split_path}", f"data.cache_folder={output / 'cache'}",
    ])
    # ArabSign uses the same feature preparation, with no registered training mode.
    config["data"]["dataset_name"] = name
    data = prepare_experiment_data(config)
    audit["readiness"] = data.summary
    write_json(output / "readiness.json", data.summary)
    if not data.validation_entries or not any(entry["annotation_status"] == "verified" for entry in data.ready["test"]):
        raise ValueError("The frozen split needs usable annotated validation and test clips.")
    audit["status"] = "prepared"
    return audit
