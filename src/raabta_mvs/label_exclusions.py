"""Clip-level label exclusion list: clips whose label or recording is known to be wrong.

Pipeline position: experiment_pipeline.py drops matching clips from TRAINING (data.label_exclusion_list_path);
training.py and evaluation.py keep every validation and test clip but also report a second, "verified only" WER
without the matching clips. The rules live in a CSV file (configs/psl_label_exclusions.csv), never in code.

CSV columns (one rule per row, lines starting with # are comments):
  signer_id            integer signer id; empty = any signer (then another column must narrow the rule)
  sentence_id          optional; the sentence id (leading zeros ignored); empty = any sentence of the signer
  clip_id              optional; one exact clip id; empty = any clip of the signer (and sentence)
  minimum_frame_count  optional; the clip matches only if its manifest frame_count is at least this value
  maximum_any_hand_coverage  optional; the clip matches only if its manifest quality.any_hand_coverage (share of
                       frames with at least one hand) is BELOW this value
  scope                optional; "all" (default: out of training AND out of the clean-data score) or "evaluation"
                       (kept in training, left out of the clean-data score only)
  reason               required; short label, reported in the logs and metrics
The two optional columns maximum_any_hand_coverage and scope may be left out of the header (older files).
A clip matches a rule when every filled column matches. A clip may match several rules (all reasons are kept).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from raabta_mvs.run_provenance import compute_json_hash

COLUMNS = ("signer_id", "sentence_id", "clip_id", "minimum_frame_count", "maximum_any_hand_coverage", "scope", "reason")
LEGACY_COLUMNS = ("signer_id", "sentence_id", "clip_id", "minimum_frame_count", "reason")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class LabelExclusionError(ValueError):
    """The exclusion list is malformed or cannot be applied to an entry."""


def normalise_identifier(value) -> str:
    text = str(value).strip()
    return str(int(text)) if text.isdigit() else text


@dataclass(frozen=True)
class ExclusionRule:
    signer_id: str | None
    sentence_id: str | None
    clip_id: str | None
    minimum_frame_count: int | None
    reason: str
    maximum_any_hand_coverage: float | None = None
    scope: str = "all"

    def matches(self, entry: dict) -> bool:
        if self.signer_id is not None and normalise_identifier(entry["signer_id"]) != self.signer_id:
            return False
        if self.sentence_id is not None and normalise_identifier(entry["sentence_id"]) != self.sentence_id:
            return False
        if self.clip_id is not None and str(entry["clip_id"]) != self.clip_id:
            return False
        if self.minimum_frame_count is not None:
            frames = entry.get("frame_count")
            if frames is None:
                raise LabelExclusionError(f"rule {self} needs frame_count, but clip {entry['clip_id']} has none in the manifest.")
            if int(frames) < self.minimum_frame_count:
                return False
        if self.maximum_any_hand_coverage is not None:
            coverage = (entry.get("quality") or {}).get("any_hand_coverage")
            if coverage is None:
                raise LabelExclusionError(f"rule {self} needs quality.any_hand_coverage, but clip {entry['clip_id']} has none in the manifest.")
            return float(coverage) < self.maximum_any_hand_coverage
        return True


class LabelExclusions:
    def __init__(self, rules: list[ExclusionRule], source: str):
        self.rules, self.source = list(rules), source
        self.hash = compute_json_hash([rule.__dict__ for rule in self.rules])[:16]

    def active(self, training: bool) -> list[ExclusionRule]:
        return [rule for rule in self.rules if rule.scope == "all"] if training else self.rules

    def reasons(self, entry: dict, training: bool = False) -> list[str]:
        """Matching reasons; training=True uses only rules that also remove clips from training (scope all)."""
        return sorted({rule.reason for rule in self.active(training) if rule.matches(entry)})

    def is_excluded(self, entry: dict, training: bool = False) -> bool:
        return any(rule.matches(entry) for rule in self.active(training))

    def flagged_clip_ids(self, entries: list[dict]) -> set:
        return {entry["clip_id"] for entry in entries if self.is_excluded(entry)}

    def describe(self) -> dict:
        return {"source": self.source, "rules": len(self.rules), "hash": self.hash,
                "reasons": sorted({rule.reason for rule in self.rules}),
                "evaluation_only_reasons": sorted({rule.reason for rule in self.rules if rule.scope == "evaluation"})}


def resolve_list_path(path: str | Path) -> Path:
    """Absolute paths as given; relative paths from the working folder, else from the repository root."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return REPOSITORY_ROOT / candidate


def load_label_exclusions(path: str | Path | None) -> LabelExclusions | None:
    if not path:
        return None
    resolved = resolve_list_path(path)
    if not resolved.is_file():
        raise LabelExclusionError(f"label exclusion list not found: {path}")
    lines = [line for line in resolved.read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    if tuple(reader.fieldnames or ()) not in (COLUMNS, LEGACY_COLUMNS):
        raise LabelExclusionError(f"{resolved}: columns must be {','.join(COLUMNS)}, found {reader.fieldnames}")
    rules = []
    for number, row in enumerate(reader, start=2):
        values = {key: (row.get(key) or "").strip() for key in COLUMNS}
        narrowing = [values[key] for key in ("signer_id", "sentence_id", "clip_id", "minimum_frame_count", "maximum_any_hand_coverage")]
        if (values["signer_id"] and not values["signer_id"].isdigit()) or not values["reason"] or not any(narrowing):
            raise LabelExclusionError(f"{resolved} rule {number}: a reason and at least one criterion are required (signer_id an integer).")
        if values["minimum_frame_count"] and not values["minimum_frame_count"].isdigit():
            raise LabelExclusionError(f"{resolved} rule {number}: minimum_frame_count must be an integer.")
        if values["scope"] not in ("", "all", "evaluation"):
            raise LabelExclusionError(f"{resolved} rule {number}: scope must be all or evaluation.")
        try:
            coverage = float(values["maximum_any_hand_coverage"]) if values["maximum_any_hand_coverage"] else None
        except ValueError:
            raise LabelExclusionError(f"{resolved} rule {number}: maximum_any_hand_coverage must be a number.") from None
        rules.append(ExclusionRule(normalise_identifier(values["signer_id"]) if values["signer_id"] else None,
                                   normalise_identifier(values["sentence_id"]) if values["sentence_id"] else None,
                                   values["clip_id"] or None,
                                   int(values["minimum_frame_count"]) if values["minimum_frame_count"] else None,
                                   values["reason"], coverage, values["scope"] or "all"))
    if not rules:
        raise LabelExclusionError(f"{resolved}: no rules.")
    return LabelExclusions(rules, str(path))
