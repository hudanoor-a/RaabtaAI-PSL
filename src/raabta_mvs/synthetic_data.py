"""SYNTHETIC pose datasets and annotations for tests, the smoke test and pipeline self-checks — never for results.

Pipeline position: tests/, scripts/run_smoke_test.py and the preflight's self-check. Everything written here is
labelled SYNTHETIC (gloss names SYNTHETIC_GLOSS_NN, Urdu text "مصنوعی جملہ N" = "synthetic sentence N"); it verifies
that the code works, not that PSL is recognised.

Each gloss is a distinct right-hand location and handshape held for a few frames; sentences are short gloss
sequences. Clips are written in the layout of raabta_pose_extraction (commit faacf89): signer<SS>/<id>/<id>.npy +
hand_source.npy + extraction_report.json, or as flat <id>.npy files (`legacy_flat=True`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

SYNTHETIC_FRAME_SIZES = ((1280, 720), (720, 1280), (720, 720))   # landscape, portrait, square


def synthetic_gloss_name(index: int) -> str:
    return f"SYNTHETIC_GLOSS_{index:02d}"


def build_synthetic_sentences(sentence_count: int, gloss_count: int, seed: int = 0) -> dict[str, list[str]]:
    generator = np.random.default_rng(seed)
    sentences = {}
    for sentence in range(1, sentence_count + 1):
        length = int(generator.integers(2, 5))
        sentences[str(sentence)] = [synthetic_gloss_name(int(index)) for index in generator.integers(0, gloss_count, size=length)]
    return sentences


def make_synthetic_hand(wrist: np.ndarray, size_in_pixels: float, spread: float, angle: float) -> np.ndarray:
    """(21, 2) pixel hand: five fingers fanning from the wrist."""
    hand = np.zeros((21, 2))
    hand[0] = wrist
    for finger in range(5):
        direction = angle + (finger - 2) * spread
        for joint in range(4):
            hand[1 + finger * 4 + joint] = wrist + (joint + 1) * size_in_pixels * 0.3 * np.array([np.cos(direction), -np.sin(direction)])
    return hand


def make_synthetic_clip(glosses: list[str], gloss_count: int, frame_size: tuple[int, int], generator: np.random.Generator,
                        frames_per_gloss: int = 12, missing_left_hand_fraction: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(landmarks (T, 1662) float32, hand_source (T, 2) uint8)."""
    width, height = frame_size
    shoulder_width = 0.25 * min(width, height)
    centre = np.array([width / 2, height * 0.45])
    frames = []
    sources = []
    for gloss in glosses:
        index = int(gloss.rsplit("_", 1)[1])
        angle = 2 * np.pi * index / gloss_count
        target = centre + shoulder_width * np.array([0.6 + 0.5 * np.cos(angle), 0.8 * np.sin(angle)])
        hold = frames_per_gloss + int(generator.integers(-2, 3))
        for _ in range(hold):
            row = np.zeros(1662, dtype=np.float64)
            body = np.zeros((33, 4))
            body[:, 3] = 1.0
            body[:, :2] = centre + generator.normal(0, 0.01 * shoulder_width, size=(33, 2))
            body[0, :2] = centre + np.array([0, -0.6 * shoulder_width])
            body[11, :2] = centre + np.array([0.5 * shoulder_width, 0])
            body[12, :2] = centre + np.array([-0.5 * shoulder_width, 0])
            body[13, :2] = centre + np.array([0.7 * shoulder_width, 0.5 * shoulder_width])
            body[14, :2] = centre + np.array([-0.7 * shoulder_width, 0.5 * shoulder_width])
            body[16, :2] = target + generator.normal(0, 0.01 * shoulder_width, size=2)
            body[15, :2] = centre + np.array([0.6 * shoulder_width, 1.0 * shoulder_width])
            body[25:, 3] = 0.1
            right = make_synthetic_hand(body[16, :2], 0.6 * shoulder_width, 0.15 + 0.1 * (index % 3), angle)
            left = make_synthetic_hand(body[15, :2], 0.6 * shoulder_width, 0.2, np.pi / 2)
            face = centre + np.array([0, -0.7 * shoulder_width]) + generator.normal(0, 0.15 * shoulder_width, size=(468, 2))
            scale = np.array([width, height])
            row[:132] = np.concatenate([body[:, :2] / scale, np.zeros((33, 1)), body[:, 3:]], axis=1).reshape(-1)
            left_missing = generator.random() < missing_left_hand_fraction
            if not left_missing:
                row[132:195] = np.concatenate([left / scale, np.zeros((21, 1))], axis=1).reshape(-1)
            row[195:258] = np.concatenate([right / scale, np.zeros((21, 1))], axis=1).reshape(-1)
            row[258:] = np.concatenate([face / scale, np.zeros((468, 1))], axis=1).reshape(-1)
            frames.append(row)
            sources.append([0 if left_missing else 1, 1])
    return np.asarray(frames, dtype=np.float32), np.asarray(sources, dtype=np.uint8)


def write_synthetic_pose_dataset(root: Path, dataset_name: str, signers: list[int], sentences: dict[str, list[str]], gloss_count: int,
                                 repetitions: int = 1, seed: int = 0, legacy_flat: bool = False, frames_per_second: float | None = 30.0,
                                 missing_left_hand_fraction: float = 0.05) -> list[Path]:
    generator = np.random.default_rng(seed)
    written = []
    for signer in signers:
        frame_size = SYNTHETIC_FRAME_SIZES[signer % len(SYNTHETIC_FRAME_SIZES)]
        for sentence, glosses in sentences.items():
            for repetition in range(1, repetitions + 1):
                identifier = f"{signer:02d}_{int(sentence):02d}" + (f"_{repetition:02d}" if repetitions > 1 else "")
                landmarks, hand_source = make_synthetic_clip(glosses, gloss_count, frame_size, generator,
                                                             missing_left_hand_fraction=missing_left_hand_fraction)
                if legacy_flat:
                    path = Path(root) / f"{identifier}.npy"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, landmarks)
                else:
                    folder = Path(root) / dataset_name / f"signer{signer:02d}" / identifier
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f"{identifier}.npy"
                    np.save(path, landmarks)
                    np.save(folder / "hand_source.npy", hand_source)
                    report = {"clip_identifier": identifier, "signer_folder_name": f"signer{signer:02d}", "signer_number": signer,
                              "sentence_number": int(sentence), "repetition_number": repetition if repetitions > 1 else None,
                              "status": "written", "frames_per_second": frames_per_second, "frame_width_in_pixels": frame_size[0],
                              "frame_height_in_pixels": frame_size[1], "frames_read": int(landmarks.shape[0]), "seconds": 0.01 * landmarks.shape[0],
                              "settings_used": "primary", "quality": {"frame_count": int(landmarks.shape[0])}, "note": "SYNTHETIC"}
                    (folder / "extraction_report.json").write_text(json.dumps(report), encoding="utf-8")
                written.append(path)
    return written


def write_synthetic_annotations(path: Path, dataset_name: str, sentences: dict[str, list[str]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset_name", "sentence_id", "gloss_sequence", "urdu_text", "notes"])
        writer.writeheader()
        for sentence, glosses in sentences.items():
            writer.writerow({"dataset_name": dataset_name, "sentence_id": sentence, "gloss_sequence": json.dumps(glosses),
                             "urdu_text": f"مصنوعی جملہ {sentence}", "notes": "SYNTHETIC annotation for tests only"})
    return path
