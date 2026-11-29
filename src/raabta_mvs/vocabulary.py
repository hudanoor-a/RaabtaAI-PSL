"""Gloss vocabulary per dataset: CTC blank = 0, glosses from 1, built from TRAINING annotations only.

Pipeline position: built by the experiment pipeline from the training split, saved as vocabulary.json next
to every checkpoint and checked when a checkpoint is loaded. PSL and Isharah have separate vocabularies and
separate classification heads, even where gloss labels look alike.

There is no unknown-gloss token. A gloss absent from the training vocabulary cannot be a CTC target: training
clips are built from training annotations so this cannot happen there; at evaluation the ORIGINAL reference
strings are kept (so WER counts an out-of-vocabulary gloss as an error) and OOV coverage is reported.
Flattened CTC targets never contain the blank index (it is not used as padding).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from raabta_mvs.run_provenance import compute_json_hash

VOCABULARY_FORMAT_VERSION = "gloss_vocabulary_v1"
BLANK_INDEX = 0
BLANK_TOKEN = "<blank>"


class VocabularyError(ValueError):
    """Out-of-vocabulary glosses or incompatible vocabularies."""


@dataclass(frozen=True)
class GlossVocabulary:
    dataset_name: str
    glosses: tuple[str, ...]            # index i + 1 -> glosses[i]

    @property
    def size_including_blank(self) -> int:
        return len(self.glosses) + 1

    @property
    def identity(self) -> str:
        return compute_json_hash({"dataset_name": self.dataset_name, "glosses": list(self.glosses)})[:16]

    def index_of(self, gloss: str) -> int:
        try:
            return self._indices()[gloss]
        except KeyError:
            raise VocabularyError(f"gloss {gloss!r} is not in the {self.dataset_name} training vocabulary") from None

    def _indices(self) -> dict:
        cache = self.__dict__.get("_index_cache")
        if cache is None:
            cache = {gloss: index + 1 for index, gloss in enumerate(self.glosses)}
            object.__setattr__(self, "_index_cache", cache)
        return cache

    def contains(self, gloss: str) -> bool:
        return gloss in self._indices()

    def encode(self, glosses) -> list[int]:
        missing = [gloss for gloss in glosses if not self.contains(gloss)]
        if missing:
            raise VocabularyError(f"glosses not in the {self.dataset_name} vocabulary: {missing}")
        return [self._indices()[gloss] for gloss in glosses]

    def decode(self, indices) -> list[str]:
        return [self.glosses[int(index) - 1] for index in indices if int(index) != BLANK_INDEX]

    def describe(self) -> dict:
        return {"format_version": VOCABULARY_FORMAT_VERSION, "dataset_name": self.dataset_name, "blank_index": BLANK_INDEX,
                "blank_token": BLANK_TOKEN, "glosses": list(self.glosses), "size_including_blank": self.size_including_blank,
                "identity": self.identity, "first_gloss_index": 1}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.describe(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def from_description(cls, values: dict) -> "GlossVocabulary":
        if values.get("format_version") != VOCABULARY_FORMAT_VERSION or values.get("blank_index") != BLANK_INDEX:
            raise VocabularyError(f"unsupported vocabulary description: {values.get('format_version')}")
        vocabulary = cls(values["dataset_name"], tuple(values["glosses"]))
        if values.get("identity") and values["identity"] != vocabulary.identity:
            raise VocabularyError("vocabulary identity does not match its glosses (file edited?)")
        return vocabulary

    @classmethod
    def load(cls, path: Path) -> "GlossVocabulary":
        return cls.from_description(json.loads(Path(path).read_text(encoding="utf-8")))


def build_vocabulary(dataset_name: str, training_gloss_sequences) -> GlossVocabulary:
    """Sorted unique glosses of the training targets (deterministic)."""
    glosses = sorted({gloss for sequence in training_gloss_sequences for gloss in sequence})
    if not glosses:
        raise VocabularyError(f"no training glosses for {dataset_name}: cannot build a vocabulary.")
    return GlossVocabulary(dataset_name, tuple(glosses))


def measure_out_of_vocabulary(vocabulary: GlossVocabulary, gloss_sequences) -> dict:
    tokens = [gloss for sequence in gloss_sequences for gloss in sequence]
    unknown = [gloss for gloss in tokens if not vocabulary.contains(gloss)]
    return {"reference_glosses": len(tokens), "out_of_vocabulary_glosses": len(unknown),
            "out_of_vocabulary_rate": round(len(unknown) / len(tokens), 5) if tokens else 0.0,
            "out_of_vocabulary_types": sorted(set(unknown))}


def check_vocabulary_compatibility(expected: GlossVocabulary, found: GlossVocabulary) -> None:
    if expected.identity != found.identity:
        raise VocabularyError(f"vocabulary mismatch: checkpoint {found.dataset_name}/{found.identity} "
                              f"vs current {expected.dataset_name}/{expected.identity} "
                              f"({found.size_including_blank} vs {expected.size_including_blank} classes).")
