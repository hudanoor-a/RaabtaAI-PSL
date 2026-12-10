"""Audit and prepare one extraction version per dataset without modifying pose inputs."""

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

from build_dataset_manifest import IDENTIFIER_WIDTHS
from psl_baseline_inputs import load_psl_baseline_manifest, psl_clip_identity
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
    split_path = output / f"{name}_signer_independent.json"
    frozen = settings.get("frozen_split") or (split_path if split_path.exists() else None)
    audit["stage"] = "input_preflight"
    annotations, split = preflight_inputs(name, settings, frozen)
    baseline_clips, baseline_signers = None, None
    if baseline_manifest := settings.get("baseline_manifest"):
        annotations, baseline_clips, baseline_signers = load_psl_baseline_manifest(baseline_manifest)

    audit["stage"] = "pose_inventory"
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
        if name == "psl":
            indexed = [psl_clip_identity(stem)[0] for stem in indexed]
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
    if problems or not available:
        raise ValueError(f"Pose inventory check failed ({len(available)} available candidates): "
                         + ("; ".join(problems[:5]) if problems else "no pose files discovered."))

    if baseline_clips is not None:
        missing = sorted(baseline_clips.keys() - known)
        unexpected = sorted(known - baseline_clips.keys())
        audit.update(baseline_missing_clips=missing, baseline_unexpected_clips=unexpected)
        if missing or unexpected:
            raise ValueError(f"PSL baseline and pose inventories differ: {len(missing)} missing {missing[:5]}, "
                             f"{len(unexpected)} unexpected {unexpected[:5]}. Attach the matching pose version.")
        if split is not None and any(set(split["folds"][0]["signers"][name]) != signers
                                     for name, signers in baseline_signers.items()):
            raise ValueError("The frozen split and PSL baseline manifest assign different signer groups.")

    if split is not None:
        fold = split["folds"][0]
        expected = {clip for clips in fold["clips"].values() for clip in clips}
        signer_by_clip = {record.clip_id: record.signer_id for record in records}
        missing = sorted(expected - known)
        unexpected = sorted(known - expected)
        wrong = sorted(clip for partition, clips in fold["clips"].items() for clip in clips
                       if clip in known and signer_by_clip[clip] not in fold["signers"][partition])
        audit.update(missing_frozen_clips=missing, unexpected_frozen_clips=unexpected, wrong_frozen_signers=wrong)
        if missing or unexpected or wrong:
            raise ValueError(f"Frozen split differs from pose inventory: {len(missing)} missing {missing[:5]}, "
                             f"{len(unexpected)} unexpected {unexpected[:5]}, {len(wrong)} wrong signer assignments {wrong[:5]}.")

    if annotations is not None:
        unknown = find_unknown_override_clips(annotations, known)
        audit["unknown_override_clip_ids"] = unknown
        if unknown:
            raise ValueError(f"{len(unknown)} annotation clip IDs are absent from the pose inventory: {unknown[:5]}.")

    audit["stage"] = "pose_integrity"

    entries = build_manifest_entries(records, None)
    manifest = output / f"{name}_{label}.jsonl"
    audit["manifest"] = write_manifest(entries, manifest)
    audit["expected_pose_shape"] = "(T > 0, 1662)"
    audit["clips_by_signer"] = dict(sorted(Counter(entry["signer_id"] for entry in entries).items()))
    audit["failed_or_unreadable"] = [{key: entry.get(key) for key in ("clip_id", "landmark_path", "status", "failure_reason")}
                                     for entry in entries if entry["status"] != "available"]
    unreadable = [entry for entry in audit["failed_or_unreadable"] if entry["status"] == "unreadable"]
    if unreadable:
        first = unreadable[0]
        raise ValueError(f"{len(unreadable)} unreadable poses. First: {first['landmark_path']}: {first['failure_reason']}")

    if annotations is None:
        audit["status"] = "awaiting_annotations"
        return audit
    audit["stage"] = "annotation_coverage"
    for entry in entries:
        try:
            glosses, urdu, provenance = annotations.resolve_clip_target(entry["clip_id"], entry["sentence_id"])
        except MissingAnnotationError:
            continue
        entry.update(gloss_sequence=list(glosses), urdu_text=urdu, annotation_status="verified", annotation_provenance=provenance)
    missing = [entry["clip_id"] for entry in entries if entry["status"] == "available"
               and (entry["annotation_status"] != "verified" or (name == "psl" and not entry["urdu_text"]))]
    audit.update(annotation_summary=annotations.describe(), missing_annotations=missing)
    audit["manifest"] = write_manifest(entries, manifest)
    if missing:
        raise ValueError("Annotations do not cover the usable pose inventory. Review integrity.json.")
    if name == "psl":
        bank = build_sentence_bank(annotations, {entry["sentence_id"] for entry in entries})
        if not bank:
            raise ValueError("PSL needs verified sentence-level Urdu and glosses for the sentence bank.")
        save_sentence_bank(bank, output / "psl_sentence_bank.jsonl")

    audit["stage"] = "split_validation"
    if frozen:
        split = load_split_manifest(Path(frozen), entries)
        if Path(frozen).resolve() != split_path.resolve():
            shutil.copyfile(frozen, split_path)
    else:
        split = create_split_manifest(entries, name, "signer_independent", settings.get("seed", 20261125),
                                      signer_partitions=baseline_signers)
        write_split_manifest(split, split_path)
    audit["split_hash"] = split["split_hash"]
    audit["split_signers"] = split["folds"][0]["signers"]

    audit["stage"] = "feature_preparation"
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


def preflight_inputs(name, settings, frozen):
    annotation_files = settings.get("annotations") or []
    mapping_file = settings.get("annotation_mapping")
    baseline_manifest = settings.get("baseline_manifest")
    if baseline_manifest and (name != "psl" or annotation_files or mapping_file):
        raise ValueError("baseline_manifest is a PSL-only alternative to annotations and annotation_mapping.")
    if annotation_files and mapping_file:
        raise ValueError("Choose canonical annotations or a source-column mapping.")
    if not isinstance(annotation_files, (list, tuple)) or not isinstance(settings["pose_roots"], (list, tuple)):
        raise ValueError("Set annotations and pose_roots to lists of paths.")
    files = {f"annotations[{index}]": path for index, path in enumerate(annotation_files)}
    for key in ("annotation_mapping", "baseline_manifest", "expected_inventory", "pose_source_index"):
        if settings.get(key):
            files[key] = settings[key]
    if frozen:
        files["frozen_split"] = frozen
    problems = [f"pose_roots[{index}] is not a directory: {path}"
                for index, path in enumerate(settings["pose_roots"]) if not Path(path).is_dir()]
    problems.extend(f"{key} is not a file: {path}" for key, path in files.items() if not Path(path).is_file())
    if problems:
        raise ValueError("Input preflight failed. Copy the exact mounted paths from Kaggle's Input pane.\n" + "\n".join(problems))

    split = None
    if frozen:
        split = load_split_manifest(Path(frozen))
        if split["dataset_name"] != name or split["protocol"] != "signer_independent" or len(split["folds"]) != 1:
            raise ValueError("Expected this dataset's frozen signer-independent split.")
    annotations = None
    if mapping_file:
        mapping_path = Path(mapping_file)
        mapping = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict) or not isinstance(mapping.get("path"), str) or not mapping["path"].strip():
            raise ValueError(f"{mapping_path}: annotation mapping requires a nonempty source path.")
        mapping["path"] = str(mapping_path.parent / mapping["path"])
        annotations = load_isharah_annotations(mapping, name)
    elif annotation_files:
        annotations = load_annotations(annotation_files, name, require_urdu=name == "psl")
    return annotations, split
