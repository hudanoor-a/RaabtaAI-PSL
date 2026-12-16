"""Sentence-bank choice fused with a training-free hand-shape matcher (Stage 0 of .helm-research/bold-plan-fable.md).

Pipeline position: after sentence_matching ranks the bank sentences by CTC likelihood (evaluation.py, inference.py,
scripts/reproduce_bank_matcher.py). numpy only (runs where the raw poses are, without PyTorch).

1. Bank choice: the model's best of the bank sentences (sentence_matching.match_sentence `ranked_sentence_ids`).
2. Hand signature of ONE clip, from its raw (frames, 1662) MediaPipe row before any trimming: in frames where the right
   hand is detected (at least `minimum_hand_frames`), `sampled_frames` evenly spaced samples of
     - the body right wrist relative to the shoulder midpoint, divided by the clip's median shoulder width, then centred
       on its own mean (the path's shape, not where the signer holds the hand),
     - the five right fingertips relative to the hand's own wrist, divided by the same shoulder width.
   2 x 32 + 5 x 2 x 32 = 384 values. Distance = mean squared wrist difference + mean squared fingertip difference.
3. Templates: per (training signer, sentence) the mean signature of that signer's takes, built ONLY from the fold's
   training clips after the label exclusion list. A sentence's distance is its closest training signer's template.
4. Fusion: if the model's top-two score margin is below `maximum_model_margin` and the clip has a signature, the answer
   is the model candidate (among its top `candidates`) with the smallest hand distance; otherwise the model's best.
   The two numbers are tuned on VALIDATION signers only (`tune_fusion`).
   Safety switches (off when None; tuned on VALIDATION signers by scripts/safe_matcher_check.py): the matcher acts only
   when the model's margin is at least `minimum_model_margin` (a floor: below it the model is lost, the right sentence
   may not be in the list, and the model's own rule says "no match"), and only when the right hand is detected in at
   least `minimum_right_hand_coverage` of the clip's frames (the matcher reads only the right hand; with the right hand
   missing for 25-50% of the frames it was worse than the bank sentence alone in the stress test).
5. Rejection for answers the matcher decided: accept iff the relative distance gap between the best and the second-best
   candidate is at least `minimum_relative_distance_gap` and the best distance is at most `maximum_hand_distance`,
   both calibrated on VALIDATION signers (`calibrate_matcher_rejection`, balanced accuracy of accept-iff-correct, the
   same objective as sentence_matching.calibrate_rejection_thresholds). Answers the model decided keep the model's
   calibrated rule. Without calibration, matcher-decided answers are rejected (the safe default).

The app needs one complete clip, the template file saved next to the checkpoint and nothing about the signer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIGNATURE_VERSION = "right_wrist_path_and_fingertips_v1"
TEMPLATE_FILE_NAME = "bank_matcher_templates.npz"
DEFAULT_BANK_MATCHER = {"enabled": False, "sampled_frames": 32, "minimum_hand_frames": 8, "maximum_model_margin": 8.0, "candidates": 5,
                        "minimum_relative_distance_gap": None, "maximum_hand_distance": None, "rejection_calibrated": False,
                        "minimum_model_margin": None, "minimum_right_hand_coverage": None}
FUSION_GRID = {"maximum_model_margin": (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf")), "candidates": (2, 3, 5)}
BODY_VALUES, RIGHT_HAND_FIRST_VALUE = 132, 195
LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_WRIST = 11, 12, 16
FINGERTIPS = (4, 8, 12, 16, 20)
HARD_REJECTION_REASONS = ("insufficient_input_quality", "unreliable_normalization", "indistinguishable_sentences", "no_feasible_candidate")


def compute_hand_signature(raw_clip: np.ndarray, sampled_frames: int = 32, minimum_hand_frames: int = 8) -> np.ndarray | None:
    """(384,) float32 signature of a raw (frames, 1662) clip, or None with fewer than `minimum_hand_frames` right-hand frames."""
    raw = np.asarray(raw_clip, dtype=np.float32)
    body = raw[:, :BODY_VALUES].reshape(-1, 33, 4)
    hand = raw[:, RIGHT_HAND_FIRST_VALUE:RIGHT_HAND_FIRST_VALUE + 63].reshape(-1, 21, 3)
    detected = np.flatnonzero(np.any(hand != 0, axis=(1, 2)))
    if len(detected) < minimum_hand_frames:
        return None
    chosen = detected[np.linspace(0, len(detected) - 1, sampled_frames).round().astype(int)]
    midpoint = (body[:, LEFT_SHOULDER, :2] + body[:, RIGHT_SHOULDER, :2]) / 2
    # median over all frames, as measured in Stage 0 (frames without shoulders count as width 0)
    shoulder_width = np.median(np.linalg.norm(body[:, LEFT_SHOULDER, :2] - body[:, RIGHT_SHOULDER, :2], axis=1)) + 1e-6
    wrist = (body[chosen, RIGHT_WRIST, :2] - midpoint[chosen]) / shoulder_width
    wrist = wrist - wrist.mean(axis=0)
    tips = (hand[chosen][:, list(FINGERTIPS), :2] - hand[chosen][:, [0], :2]) / shoulder_width
    return np.concatenate([wrist.ravel(), tips.ravel()]).astype(np.float32)


def compute_right_hand_coverage(raw_clip: np.ndarray) -> float:
    """Share of the raw clip's frames in which the right hand is detected (0 for an empty clip)."""
    raw = np.asarray(raw_clip)
    if raw.shape[0] == 0:
        return 0.0
    hand = raw[:, RIGHT_HAND_FIRST_VALUE:RIGHT_HAND_FIRST_VALUE + 63]
    return float(np.any(hand != 0, axis=1).mean())


def compute_signature_distances(templates: np.ndarray, signature: np.ndarray, sampled_frames: int = 32) -> np.ndarray:
    """Distance of one signature to each template row: wrist part and fingertip part weighted equally."""
    split = 2 * sampled_frames
    return (((templates[..., :split] - signature[:split]) ** 2).mean(-1)
            + ((templates[..., split:] - signature[split:]) ** 2).mean(-1))


class HandShapeTemplates:
    """Per (training signer, sentence) mean signatures plus the fusion and rejection settings tuned for them."""

    def __init__(self, signatures: np.ndarray, sentence_ids: list[str], signer_ids: list, settings: dict | None = None,
                 provenance: dict | None = None):
        self.signatures = np.asarray(signatures, dtype=np.float32)
        self.sentence_ids = [str(sentence) for sentence in sentence_ids]
        self.signer_ids = list(signer_ids)
        self.settings = dict(DEFAULT_BANK_MATCHER, **(settings or {}))
        self.provenance = dict(provenance or {})
        self.rows_by_sentence: dict = {}
        for row, sentence in enumerate(self.sentence_ids):
            self.rows_by_sentence.setdefault(sentence, []).append(row)

    @classmethod
    def build(cls, clips, settings: dict | None = None, provenance: dict | None = None) -> "HandShapeTemplates":
        """clips: iterable of (signer_id, sentence_id, signature or None) from TRAINING clips only."""
        grouped: dict = {}
        for signer, sentence, signature in clips:
            if signature is not None:
                grouped.setdefault((signer, str(sentence)), []).append(signature)
        keys = sorted(grouped, key=lambda key: (str(key[0]), key[1]))
        if not keys:
            raise ValueError("no training clip has a hand signature: templates cannot be built.")
        matrix = np.stack([np.mean(grouped[key], axis=0) for key in keys])
        details = dict(provenance or {}, signature_version=SIGNATURE_VERSION, template_count=len(keys),
                       clips_with_signature=int(sum(len(values) for values in grouped.values())),
                       training_signers=sorted({key[0] for key in keys}, key=str), sentences=len({key[1] for key in keys}))
        return cls(matrix, [key[1] for key in keys], [key[0] for key in keys], settings, details)

    def distances(self, signature: np.ndarray) -> dict:
        """sentence_id -> distance to the closest training signer's template."""
        values = compute_signature_distances(self.signatures, signature, self.settings["sampled_frames"])
        return {sentence: float(values[rows].min()) for sentence, rows in self.rows_by_sentence.items()}

    def signature(self, raw_clip: np.ndarray) -> np.ndarray | None:
        return compute_hand_signature(raw_clip, self.settings["sampled_frames"], self.settings["minimum_hand_frames"])

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"signature_version": SIGNATURE_VERSION, "sentence_ids": self.sentence_ids, "signer_ids": self.signer_ids,
                    "settings": self.settings, "provenance": self.provenance}
        temporary = path.with_name(f".{path.name}.writing.npz")
        np.savez(temporary, signatures=self.signatures, metadata=np.array(json.dumps(metadata, default=str)))
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "HandShapeTemplates":
        with np.load(Path(path), allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata"]))
            signatures = stored["signatures"]
        if metadata["signature_version"] != SIGNATURE_VERSION:
            raise ValueError(f"{path}: templates use {metadata['signature_version']}, this code computes {SIGNATURE_VERSION}")
        return cls(signatures, metadata["sentence_ids"], metadata["signer_ids"], metadata["settings"], metadata["provenance"])


def find_templates_next_to(checkpoint_path: Path) -> Path | None:
    """The template file saved beside a checkpoint (checkpoints/bank_matcher_templates.npz), if any."""
    candidate = Path(checkpoint_path).parent / TEMPLATE_FILE_NAME
    return candidate if candidate.is_file() else None


def matcher_may_act(model_margin: float, right_hand_coverage: float | None, settings: dict) -> bool:
    """The safety switches: the model's margin is at or above the floor and the right hand covers enough of the clip
    (an unknown coverage counts as too low when a coverage limit is set)."""
    floor, coverage = settings.get("minimum_model_margin"), settings.get("minimum_right_hand_coverage")
    if floor is not None and model_margin < floor:
        return False
    if coverage is not None and (right_hand_coverage is None or right_hand_coverage < coverage):
        return False
    return True


def fuse_sentence_choice(ranked_sentence_ids: list[str], model_margin: float | None, distances: dict | None, settings: dict,
                         right_hand_coverage: float | None = None) -> dict:
    """The fused answer for one clip and the signals of the decision.

    decided_by: model (margin high enough, no hand signature, or a safety switch said no), matcher (the hand distance
    picked among the model's top candidates; it may equal the model's best) or none (no feasible candidate)."""
    ranked = [str(sentence) for sentence in ranked_sentence_ids or []]
    if not ranked:
        return {"sentence_id": None, "decided_by": "none", "changed": False}
    margin = float("inf") if model_margin is None else float(model_margin)
    if distances is None or margin >= settings["maximum_model_margin"] or not matcher_may_act(margin, right_hand_coverage, settings):
        return {"sentence_id": ranked[0], "decided_by": "model", "changed": False}
    candidates = ranked[:settings["candidates"]]
    ordered = sorted(candidates, key=lambda sentence: distances.get(sentence, np.inf))
    best = distances.get(ordered[0], np.inf)
    second = distances.get(ordered[1], np.inf) if len(ordered) > 1 else np.inf
    gap = (second - best) / second if np.isfinite(second) and second > 0 else 1.0
    return {"sentence_id": ordered[0], "decided_by": "matcher", "changed": ordered[0] != ranked[0],
            "hand_distance": float(best), "relative_distance_gap": float(gap), "candidates": candidates}


def decide_acceptance(choice: dict, model_accepted: bool, settings: dict, hard_rejected: bool = False) -> tuple[bool, str | None]:
    """(accepted, rejection reason). Hard input rules always reject; model-decided answers keep the model's rule;
    matcher-decided answers need the calibrated matcher rule."""
    if choice["decided_by"] == "none":
        return False, "no_feasible_candidate"
    if hard_rejected:
        return False, "hard_rule"
    if choice["decided_by"] == "model":
        return model_accepted, None if model_accepted else "model_rule"
    if not settings.get("rejection_calibrated"):
        return False, "matcher_rejection_not_calibrated"
    gap, distance = settings["minimum_relative_distance_gap"], settings["maximum_hand_distance"]
    if gap is not None and choice["relative_distance_gap"] < gap:
        return False, "insufficient_hand_distance_gap"
    if distance is not None and choice["hand_distance"] > distance:
        return False, "hand_shape_too_far"
    return True, None


# ---- tuning on validation records -----------------------------------------------------------------------------------
# A record is one clip: {"signer_id", "reference_glosses", "ranked_sentence_ids", "model_margin", "distances" (or None),
# "model_accepted" (bool), "is_known_sentence", optional "right_hand_coverage"}. `bank` maps sentence_id -> gloss sequence.

def edit_distance(first: list, second: list) -> int:
    previous = list(range(len(second) + 1))
    for row, item in enumerate(first, 1):
        current = [row]
        for column, other in enumerate(second, 1):
            current.append(min(previous[column] + 1, current[column - 1] + 1, previous[column - 1] + (item != other)))
        previous = current
    return previous[-1]


def mean_signer_word_error_rate(records: list[dict], choices: list[str | None], bank: dict) -> float:
    """Word error rate of the chosen bank sentences, per signer, then averaged with equal signer weight."""
    errors, words = {}, {}
    for record, choice in zip(records, choices):
        signer = record["signer_id"]
        errors[signer] = errors.get(signer, 0) + edit_distance(record["reference_glosses"], bank.get(choice, []))
        words[signer] = words.get(signer, 0) + len(record["reference_glosses"])
    return float(np.mean([errors[signer] / words[signer] for signer in errors]))


def choose(records: list[dict], settings: dict) -> list[dict]:
    return [fuse_sentence_choice(record["ranked_sentence_ids"], record["model_margin"], record["distances"], settings,
                                 record.get("right_hand_coverage")) for record in records]


def tune_fusion(records: list[dict], bank: dict, settings: dict | None = None) -> dict:
    """The (maximum_model_margin, candidates) pair with the lowest mean per-signer bank WER on VALIDATION records."""
    settings = dict(DEFAULT_BANK_MATCHER, **(settings or {}))
    table = {}
    for margin in FUSION_GRID["maximum_model_margin"]:
        for candidates in FUSION_GRID["candidates"]:
            trial = dict(settings, maximum_model_margin=margin, candidates=candidates)
            table[(margin, candidates)] = mean_signer_word_error_rate(records, [c["sentence_id"] for c in choose(records, trial)], bank)
    best = min(table, key=lambda key: (table[key], key[0], key[1]))
    return dict(settings, maximum_model_margin=best[0], candidates=best[1],
                fusion_validation_wer={f"{margin:g},{candidates}": round(value, 6) for (margin, candidates), value in table.items()})


def calibrate_matcher_rejection(records: list[dict], settings: dict, quantile_grid: int = 25) -> dict:
    """Thresholds for matcher-decided answers on VALIDATION records (balanced accuracy of accept-iff-correct)."""
    decided = [(record, choice) for record, choice in zip(records, choose(records, settings)) if choice["decided_by"] == "matcher"]
    correct = np.array([record["is_known_sentence"] and choice["sentence_id"] == record["reference_sentence_id"] for record, choice in decided])
    report = {"matcher_decided_validation_clips": len(decided), "correct": int(correct.sum()) if decided else 0}
    if not decided or correct.all() or not correct.any():
        return dict(settings, rejection_calibrated=False, minimum_relative_distance_gap=None, maximum_hand_distance=None,
                    rejection_calibration=dict(report, reason="no correct or no incorrect matcher-decided validation answers"))
    gaps = np.array([choice["relative_distance_gap"] for _, choice in decided])
    distances = np.array([choice["hand_distance"] for _, choice in decided])
    best = None
    for gap in np.unique(np.concatenate([[-np.inf], np.quantile(gaps, np.linspace(0, 1, quantile_grid))])):
        for distance in np.unique(np.concatenate([[np.inf], np.quantile(distances, np.linspace(0, 1, quantile_grid))])):
            accept = (gaps >= gap) & (distances <= distance)
            score = ((accept & correct).sum() / correct.sum() + (~accept & ~correct).sum() / (~correct).sum()) / 2
            if best is None or score > best[0] + 1e-12:
                best = (score, gap, distance)
    score, gap, distance = best
    return dict(settings, rejection_calibrated=True, minimum_relative_distance_gap=None if gap == -np.inf else float(gap),
                maximum_hand_distance=None if distance == np.inf else float(distance),
                rejection_calibration=dict(report, balanced_accuracy=round(float(score), 6)))


def summarise_answers(records: list[dict], settings: dict, use_matcher: bool = True) -> dict:
    """Accepted answers, their accuracy, and the rejection rate (the user sees only accepted answers)."""
    choices = choose(records, settings) if use_matcher else [
        fuse_sentence_choice(record["ranked_sentence_ids"], None, None, settings) for record in records]
    accepted = correct = changed = 0
    for record, choice in zip(records, choices):
        ok, _ = decide_acceptance(choice, record["model_accepted"], settings, record.get("hard_rejected", False))
        accepted += ok
        correct += ok and choice["sentence_id"] == record["reference_sentence_id"]
        changed += choice["changed"]
    total = len(records)
    return {"clips": total, "accepted": accepted, "accepted_correct": correct, "accepted_wrong": accepted - correct,
            "rejected": total - accepted, "rejection_rate": round((total - accepted) / total, 6) if total else None,
            "accepted_answer_accuracy": round(correct / accepted, 6) if accepted else None,
            "correct_answers_shown_rate": round(correct / total, 6) if total else None, "answers_changed_by_matcher": changed}


# ---- evaluation rows (evaluation.evaluate_partition, fold_evaluation) -----------------------------------------------

def describe_clip(templates: HandShapeTemplates, raw_clip: np.ndarray | None, ranked_sentence_ids: list[str], model_margin,
                  model_accepted: bool, hard_rejected: bool = False) -> dict:
    """Everything the fusion needs for one clip, kept in the prediction row: the hand distances of the model's top
    candidates, the fused choice with the templates' settings and its accept decision."""
    signature = templates.signature(raw_clip) if raw_clip is not None else None
    distances = templates.distances(signature) if signature is not None else None
    coverage = compute_right_hand_coverage(raw_clip) if raw_clip is not None else None
    ranked = [str(sentence) for sentence in ranked_sentence_ids or []]
    choice = fuse_sentence_choice(ranked, model_margin, distances, templates.settings, coverage)
    accepted, reason = decide_acceptance(choice, model_accepted, templates.settings, hard_rejected)
    return {"has_hand_signature": signature is not None, "right_hand_coverage": coverage, "ranked_sentence_ids": ranked,
            "hard_rejected": bool(hard_rejected),
            "model_margin": None if model_margin is None or not np.isfinite(model_margin) else float(model_margin),
            "candidate_distances": None if distances is None else {sentence: distances[sentence] for sentence in ranked if sentence in distances},
            "model_accepted": bool(model_accepted), "choice": choice, "accepted": accepted, "rejection_reason": reason}


def records_from_rows(rows: list[dict]) -> list[dict]:
    """Tuning records from evaluation rows that carry a `bank_matcher` block (failed inputs have none)."""
    records = []
    for row in rows:
        block = row.get("bank_matcher")
        if not block:
            continue
        margin = block["model_margin"]
        records.append({"signer_id": row["signer_id"], "reference_sentence_id": str(row["reference_sentence_id"]),
                        "reference_glosses": row["reference_glosses"], "ranked_sentence_ids": block["ranked_sentence_ids"],
                        "model_margin": float("inf") if margin is None else margin, "distances": block["candidate_distances"],
                        "model_accepted": block["model_accepted"], "hard_rejected": block.get("hard_rejected", False),
                        "is_known_sentence": row.get("is_known_sentence", True), "right_hand_coverage": block.get("right_hand_coverage")})
    return records


def summarise_rows(rows: list[dict], settings: dict, bank: dict) -> dict:
    """Partition summary: bank-sentence WER of the model's best and of the fused choice (pooled over words and averaged
    over signers; failed inputs count as empty answers), and the answers a user would see."""
    records = records_from_rows(rows)
    failed = [row for row in rows if not row.get("bank_matcher")]
    model_choice = [(record["ranked_sentence_ids"] or [None])[0] for record in records]
    fused_choice = [choice["sentence_id"] for choice in choose(records, settings)]
    padded = records + [{"signer_id": row["signer_id"], "reference_glosses": row["reference_glosses"]} for row in failed]

    def pooled(choices):
        errors = sum(edit_distance(record["reference_glosses"], bank.get(choice, [])) for record, choice in zip(padded, choices))
        return errors / max(1, sum(len(record["reference_glosses"]) for record in padded))

    return {"settings": {key: settings.get(key) for key in DEFAULT_BANK_MATCHER},
            "bank_sentence_wer": pooled(model_choice + [None] * len(failed)),
            "bank_plus_matcher_wer": pooled(fused_choice + [None] * len(failed)),
            "bank_sentence_wer_mean_over_signers": mean_signer_word_error_rate(padded, model_choice + [None] * len(failed), bank),
            "bank_plus_matcher_wer_mean_over_signers": mean_signer_word_error_rate(padded, fused_choice + [None] * len(failed), bank),
            "clips_without_hand_signature": sum(not row["bank_matcher"]["has_hand_signature"] for row in rows if row.get("bank_matcher")),
            "failed_inputs": len(failed),
            "answers_model_rule": summarise_answers(records, settings, use_matcher=False),
            "answers_with_matcher": summarise_answers(records, settings)}


def tune_on_validation_rows(rows: list[dict], templates: HandShapeTemplates, bank: dict) -> HandShapeTemplates:
    """Fusion and matcher rejection tuned on VALIDATION evaluation rows; returns the templates with the new settings."""
    records = records_from_rows(rows)
    settings = tune_fusion(records, bank, templates.settings)
    settings = calibrate_matcher_rejection(records, settings)
    templates.settings = dict(settings, enabled=True)
    return templates


def build_templates_from_entries(entries: list[dict], settings: dict | None = None, provenance: dict | None = None,
                                 minimum_body_joint_visibility: float = 0.5) -> HandShapeTemplates:
    """Templates from manifest entries of TRAINING clips (the caller applies the fold split and the label exclusion list)."""
    from raabta_mvs.pose_loading import PoseClipRecord, PoseDataError, read_pose_clip
    settings = dict(DEFAULT_BANK_MATCHER, **(settings or {}))

    def clips():
        for entry in entries:
            if entry.get("status") != "available" or not entry.get("landmark_path"):
                continue
            try:
                raw = read_pose_clip(PoseClipRecord.from_dictionary(entry), minimum_body_joint_visibility).landmarks
            except (PoseDataError, OSError, ValueError):
                continue
            yield entry["signer_id"], entry["sentence_id"], compute_hand_signature(raw, settings["sampled_frames"], settings["minimum_hand_frames"])

    return HandShapeTemplates.build(clips(), settings, dict(provenance or {}, training_clips=len(entries)))
