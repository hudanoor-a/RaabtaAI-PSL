"""Verified gloss and Urdu annotations: loading, validation, clip-level precedence, sentence bank, Isharah adapter.

Pipeline position: scripts/validate_annotations.py, the dataset manifest (annotation join) and the
sentence bank used for closed-set Urdu retrieval.

Canonical annotation rows (UTF-8 CSV or JSONL; templates in templates/):
  sentence-level  dataset_name, sentence_id, gloss_sequence, urdu_text[, variant_id][, is_training_default][, notes]
  clip override   dataset_name, clip_id, gloss_sequence[, urdu_text][, notes]   (legitimate signer variation)
gloss_sequence is a JSON list (["GLOSS_A", "GLOSS_B"]) or space-separated tokens.

Precedence for a clip's training target: clip-specific verified annotation -> the sentence's training-default
gloss variant -> an explicit MissingAnnotationError. Several verified gloss variants per sentence are allowed
(all are sentence-bank candidates); when there is more than one, exactly one must be marked
is_training_default unless every clip of that sentence has an override.

Never: fabricate PSL glosses, split Urdu text into glosses, or generate real-looking annotations. Synthetic
annotations exist only in tests and the smoke test, and are marked SYNTHETIC.

Urdu text is kept exactly as verified (UTF-8). Normalisation for metrics is a separate, documented function
(metrics.normalise_urdu_text_for_metrics).
"""

from __future__ import annotations

import csv
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from raabta_mvs.pose_loading import normalise_identifier

ANNOTATION_FIELDS = ("dataset_name", "sentence_id", "clip_id", "gloss_sequence", "urdu_text", "variant_id", "is_training_default",
                     "notes", "verified_by")
ARABIC_SCRIPT_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


class AnnotationError(ValueError):
    """Annotations are invalid (every problem is listed)."""


class MissingAnnotationError(KeyError):
    """A clip has no verified gloss sequence."""


@dataclass(frozen=True)
class GlossVariant:
    sentence_id: str                # normalised
    variant_id: str
    gloss_sequence: tuple[str, ...]
    urdu_text: str
    is_training_default: bool


@dataclass
class AnnotationSet:
    dataset_name: str
    variants_by_sentence: dict[str, list[GlossVariant]] = field(default_factory=dict)
    clip_overrides: dict[str, tuple[tuple[str, ...], str | None]] = field(default_factory=dict)   # clip_id -> (glosses, urdu or None)
    source_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def resolve_clip_target(self, clip_id: str, sentence_id: str) -> tuple[tuple[str, ...], str | None, str]:
        """(gloss sequence, urdu text, provenance) following the precedence in the module docstring."""
        if clip_id in self.clip_overrides:
            glosses, urdu = self.clip_overrides[clip_id]
            # every variant of a sentence has the same verified Urdu (checked when loading)
            sentence_urdu = self.variants_by_sentence[sentence_id][0].urdu_text if sentence_id in self.variants_by_sentence else None
            return glosses, urdu or sentence_urdu, "clip_override"
        if sentence_id not in self.variants_by_sentence:
            raise MissingAnnotationError(f"{self.dataset_name} clip {clip_id}: no verified annotation for sentence {sentence_id!r}.")
        variant = self.default_variant(sentence_id)
        return variant.gloss_sequence, variant.urdu_text, f"sentence:{variant.variant_id}"

    def default_variant(self, sentence_id: str) -> GlossVariant:
        variants = self.variants_by_sentence[sentence_id]
        if len(variants) == 1:
            return variants[0]
        defaults = [variant for variant in variants if variant.is_training_default]
        if len(defaults) != 1:
            raise MissingAnnotationError(f"sentence {sentence_id!r} has {len(variants)} gloss variants and {len(defaults)} marked "
                                         "is_training_default; mark exactly one or give clip overrides.")
        return defaults[0]

    def describe(self) -> dict:
        return {"dataset_name": self.dataset_name, "sentences": len(self.variants_by_sentence),
                "gloss_variants": sum(len(v) for v in self.variants_by_sentence.values()), "clip_overrides": len(self.clip_overrides),
                "source_files": self.source_files, "warnings": self.warnings}


def read_rows(path: Path) -> list[dict]:
    """Rows of a UTF-8 CSV/TSV or JSONL file; a file that is not valid UTF-8 is an AnnotationError."""
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise AnnotationError(f"{path} is not valid UTF-8 ({error}); save it as UTF-8.") from None
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        for number, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise AnnotationError(f"{path} line {number}: invalid JSON ({error}).") from None
        return rows
    if suffix in (".csv", ".tsv"):
        return list(csv.DictReader(text.splitlines(), delimiter="\t" if suffix == ".tsv" else ","))
    raise AnnotationError(f"{path}: annotation files must be .csv, .tsv or .jsonl.")


def parse_gloss_sequence(value) -> tuple[list[str] | None, str | None]:
    """(tokens, problem)."""
    if value is None or value == "":
        return None, "empty gloss_sequence"
    if isinstance(value, list):
        tokens = value
    else:
        text = str(value).strip()
        if text.startswith("["):
            try:
                tokens = json.loads(text)
            except json.JSONDecodeError:
                return None, f"gloss_sequence is not valid JSON: {text[:60]!r}"
        else:
            tokens = text.split()
    if not tokens:
        return None, "empty gloss_sequence"
    for token in tokens:
        if not isinstance(token, str) or not token.strip() or token != token.strip() or any(c.isspace() for c in token):
            return None, f"invalid gloss token {token!r} (tokens are non-empty strings without spaces)"
    return list(tokens), None


def find_unicode_problems(text: str) -> list[str]:
    problems = []
    if "�" in text:
        problems.append("contains U+FFFD replacement characters (text was decoded with the wrong encoding)")
    if any(0xD800 <= ord(character) <= 0xDFFF for character in text):
        problems.append("contains unpaired surrogates")
    if any(unicodedata.category(character) == "Cc" and character not in "\t" for character in text):
        problems.append("contains control characters")
    return problems


def contains_arabic_script(text: str) -> bool:
    return any(low <= ord(character) <= high for character in text for low, high in ARABIC_SCRIPT_RANGES)


def parse_boolean(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes") if value not in (None, "") else False


def load_annotations(paths: list[str | Path], dataset_name: str, require_urdu: bool = True) -> AnnotationSet:
    """Load and validate; raises AnnotationError listing EVERY problem."""
    annotations = AnnotationSet(dataset_name)
    problems: list[str] = []
    sentence_keys: dict = {}
    for path in [Path(path) for path in paths]:
        if not path.is_file():
            problems.append(f"{path}: file not found")
            continue
        annotations.source_files.append(str(path))
        for line, row in enumerate(read_rows(path), start=2):
            where = f"{path.name} row {line}"
            unknown = set(row) - set(ANNOTATION_FIELDS)
            if unknown:
                problems.append(f"{where}: unknown fields {sorted(unknown)} (allowed: {list(ANNOTATION_FIELDS)})")
            if row.get("dataset_name") and row["dataset_name"] != dataset_name:
                continue   # rows of another dataset in a shared file
            tokens, problem = parse_gloss_sequence(row.get("gloss_sequence"))
            if problem:
                problems.append(f"{where}: {problem}")
                continue
            urdu = row.get("urdu_text") or None
            if urdu is not None:
                for unicode_problem in find_unicode_problems(urdu):
                    problems.append(f"{where}: urdu_text {unicode_problem}")
                if dataset_name == "psl" and not contains_arabic_script(urdu):
                    annotations.warnings.append(f"{where}: urdu_text has no Arabic-script characters: {urdu[:40]!r}")
            clip_id = str(row.get("clip_id") or "").strip()
            if clip_id:
                if clip_id in annotations.clip_overrides:
                    previous = annotations.clip_overrides[clip_id][0]
                    problems.append(f"{where}: duplicate clip override {clip_id}" + ("" if previous == tuple(tokens) else
                                                                                       f" with a conflicting gloss sequence {previous}"))
                annotations.clip_overrides[clip_id] = (tuple(tokens), urdu)
                continue
            sentence = str(row.get("sentence_id") or "").strip()
            if not sentence:
                problems.append(f"{where}: missing sentence_id (and no clip_id)")
                continue
            sentence = normalise_identifier(sentence)
            variant_id = str(row.get("variant_id") or "default").strip()
            key = (sentence, variant_id)
            if key in sentence_keys:
                previous = sentence_keys[key]
                problems.append(f"{where}: duplicate annotation for sentence {sentence} variant {variant_id}"
                                + ("" if previous == tuple(tokens) else f" with a conflicting gloss sequence {list(previous)} vs {tokens}"))
                continue
            sentence_keys[key] = tuple(tokens)
            if require_urdu and not urdu:
                problems.append(f"{where}: sentence {sentence} has no urdu_text (every sentence-bank entry needs its verified Urdu)")
            existing_urdu = {v.urdu_text for v in annotations.variants_by_sentence.get(sentence, [])}
            if urdu and existing_urdu and urdu not in existing_urdu:
                problems.append(f"{where}: sentence {sentence} has different urdu_text in two variants")
            annotations.variants_by_sentence.setdefault(sentence, []).append(
                GlossVariant(sentence, variant_id, tuple(tokens), urdu or "", parse_boolean(row.get("is_training_default"))))
    for sentence, variants in annotations.variants_by_sentence.items():
        if len(variants) > 1 and sum(v.is_training_default for v in variants) > 1:
            problems.append(f"sentence {sentence}: more than one variant marked is_training_default")
    if not annotations.variants_by_sentence and not annotations.clip_overrides:
        problems.append(f"no annotations for dataset {dataset_name!r} in {[str(p) for p in paths]}")
    if problems:
        raise AnnotationError(f"{len(problems)} annotation problems:\n  " + "\n  ".join(problems[:200]))
    return annotations


def find_unknown_override_clips(annotations: AnnotationSet, known_clip_ids: set[str]) -> list[str]:
    return sorted(set(annotations.clip_overrides) - known_clip_ids)


# ---- sentence bank -----------------------------------------------------------------------------------------

def build_sentence_bank(annotations: AnnotationSet, allowed_sentence_ids: set[str] | None = None) -> list[dict]:
    """Closed-set candidates: one entry per (sentence, distinct gloss variant). allowed_sentence_ids restricts the bank
    for protocols with held-out sentences (their translations must NOT be candidates)."""
    bank = []
    for sentence, variants in sorted(annotations.variants_by_sentence.items()):
        if allowed_sentence_ids is not None and sentence not in allowed_sentence_ids:
            continue
        seen = set()
        for variant in variants:
            if variant.gloss_sequence in seen:
                continue
            seen.add(variant.gloss_sequence)
            bank.append({"sentence_id": sentence, "variant_id": variant.variant_id, "gloss_sequence": list(variant.gloss_sequence),
                         "urdu_text": variant.urdu_text})
    return bank


def save_sentence_bank(bank: list[dict], path: Path) -> None:
    Path(path).write_text("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in bank), encoding="utf-8")


def load_sentence_bank(path: Path) -> list[dict]:
    bank = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for entry in bank:
        if not entry.get("sentence_id") or not entry.get("gloss_sequence") or "urdu_text" not in entry:
            raise AnnotationError(f"sentence bank entry {entry} needs sentence_id, gloss_sequence and urdu_text.")
        entry["sentence_id"] = normalise_identifier(entry["sentence_id"])
    return bank


# ---- Isharah adapter -----------------------------------------------------------------------------------

def load_isharah_annotations(mapping: dict, dataset_name: str = "isharah") -> AnnotationSet:
    """Isharah's annotation files are not in this repository, so their format is described by a mapping (YAML,
    templates/isharah_annotation_mapping.TEMPLATE.yaml) instead of being assumed:
        path, delimiter (',' / '\\t'), gloss_separator (' '), columns: {sentence_id, gloss_sequence, clip_id (optional),
        urdu_text (optional: Isharah has no Urdu; leave out)}
    Glosses are Saudi Sign Language glosses: they get their OWN vocabulary and classification head."""
    if not mapping or not mapping.get("path"):
        raise AnnotationError("Isharah annotations are not configured: supervised Isharah pretraining needs them "
                              "(set ISHARAH_ANNOTATIONS_PATH and the column mapping).")
    path = Path(mapping["path"])
    if not path.is_file():
        raise AnnotationError(f"Isharah annotation file {path} not found.")
    columns = mapping.get("columns", {})
    if "gloss_sequence" not in columns or not ({"sentence_id", "clip_id"} & set(columns)):
        raise AnnotationError("Isharah mapping needs columns.gloss_sequence and columns.sentence_id and/or columns.clip_id.")
    text = path.read_bytes().decode("utf-8-sig")
    reader = csv.DictReader(text.splitlines(), delimiter=mapping.get("delimiter", ","))
    separator = mapping.get("gloss_separator", " ")
    converted, problems = [], []
    for line, row in enumerate(reader, start=2):
        missing = [column for column in columns.values() if column not in row]
        if missing:
            problems.append(f"{path.name} row {line}: columns {missing} not found (available: {sorted(row)})")
            break
        glosses = [token for token in str(row[columns["gloss_sequence"]]).split(separator) if token.strip()]
        converted.append({"dataset_name": dataset_name, "gloss_sequence": json.dumps([token.strip() for token in glosses]),
                          "sentence_id": row.get(columns.get("sentence_id", ""), ""), "clip_id": row.get(columns.get("clip_id", ""), ""),
                          "urdu_text": row.get(columns.get("urdu_text", ""), "")})
    if problems:
        raise AnnotationError("\n".join(problems))
    return load_annotation_rows(converted, dataset_name, f"{path} (via mapping)", require_urdu=False)


def load_annotation_rows(rows: list[dict], dataset_name: str, source_name: str, require_urdu: bool) -> AnnotationSet:
    """Validate canonical rows already in memory (same rules as load_annotations)."""
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "annotations.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        annotations = load_annotations([path], dataset_name, require_urdu=require_urdu)
    annotations.source_files = [source_name]
    return annotations
