"""Input fixes (src/raabta_mvs/input_fixes.py): the code is the screened code, frame fill does nothing without timing or
without missing frames, and on real clips the packaged model with the fixes gives the screen's answers.

The last test needs the hand-shape package (handshape-v1.1) and the PSL pose files; it runs when
RAABTA_TEST_PACKAGE (package folder or zip) and RAABTA_TEST_POSE_ROOT (the folder holding psl/signerNN/...) are set,
and is skipped otherwise. All other data here is SYNTHETIC."""

import importlib.util
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest

from raabta_mvs import input_fixes
from raabta_mvs import pose_perturbations as perturb

REPOSITORY = Path(__file__).resolve().parents[2]
RECORDS = REPOSITORY / "tests" / "data" / "tt_screen_packaged_model_records.json"


def load_screen_script():
    specification = importlib.util.spec_from_file_location("tt_screen_script", REPOSITORY / "scripts" / "tt_screen.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def synthetic_clip(frames: int = 40, seed: int = 3, tilt_degrees: float = 12.0) -> np.ndarray:
    """A (T, 1662) clip with body, both hands and a face; the left hand is missing in some frames, shoulders tilted."""
    generator = np.random.default_rng(seed)
    raw = np.zeros((frames, 1662), dtype=np.float32)
    parts = perturb.views(raw)
    angle = np.deg2rad(tilt_degrees)
    time = np.linspace(0, 1, frames)
    parts["body"][:, :, :2] = 0.5 + generator.normal(0, 0.1, (frames, 33, 2)).astype(np.float32)
    parts["body"][:, :, 3] = generator.uniform(0.6, 1.0, (frames, 33)).astype(np.float32)
    parts["body"][:, 11, :2] = np.stack([0.6 + 0 * time, 0.5 + 0.1 * np.tan(angle) + 0.01 * time], axis=1)
    parts["body"][:, 12, :2] = np.stack([0.4 + 0 * time, 0.5 + 0 * time], axis=1)
    parts["left"][:, :, :] = generator.uniform(0.3, 0.7, (frames, 21, 3)).astype(np.float32)
    parts["left"][frames // 3: frames // 2] = 0.0
    parts["right"][:, :, :] = generator.uniform(0.3, 0.7, (frames, 21, 3)).astype(np.float32)
    parts["face"][:, :, :] = generator.uniform(0.4, 0.6, (frames, 468, 3)).astype(np.float32)
    parts["body"][5, 11, 3] = 0.1        # one frame without a usable shoulder: uses the clip median angle
    return raw


def test_the_fix_functions_are_the_screened_code():
    screen = load_screen_script()
    for name in ("fill_dropped", "shoulder_angles", "level_shoulders"):
        assert inspect.getsource(getattr(input_fixes, name)) == inspect.getsource(getattr(screen, name)), name
    raw = synthetic_clip()
    for step in (2, 3):
        kept = raw[::step]
        assert np.array_equal(input_fixes.fill_dropped(kept, step), screen.fill_dropped(kept, step))
        assert np.array_equal(input_fixes.fix_landmarks(kept, 0.5, frame_fill=True, shoulder_leveling=True, frames_per_second=30 / step)[0],
                              screen.raw_fix(kept, "fill+level_frame", f"keep_1_of_{step}", 0.5))
    assert np.array_equal(input_fixes.fix_landmarks(raw, 0.5, frame_fill=True, shoulder_leveling=True)[0],
                          screen.raw_fix(raw, "fill+level_frame", "clean", 0.5))


def test_leveling_makes_the_shoulders_flat():
    raw = synthetic_clip(tilt_degrees=15)
    level = input_fixes.level_shoulders(raw, 0.5, per_frame=True)
    angles = input_fixes.shoulder_angles(level, 0.5)
    assert np.nanmax(np.abs(angles)) < 1e-5
    left_hand = perturb.views(level)["left"]
    assert not left_hand[len(raw) // 3: len(raw) // 2].any()          # a missing hand stays missing


def test_frame_fill_does_nothing_without_timing_or_without_missing_frames():
    raw = synthetic_clip()
    kept = raw[::3]
    for timing in ({}, {"frames_per_second": 30}, {"frames_per_second": 28}, {"frames_per_second": 60},
                   {"frame_timestamps": np.arange(len(kept)) / 30.0}, {"frame_timestamps": np.arange(len(kept)) / 30.0 + 0.002 * (np.arange(len(kept)) % 2)}):
        fixed, info, notes = input_fixes.fix_landmarks(kept, 0.5, frame_fill=True, shoulder_leveling=False, **timing)
        assert np.array_equal(fixed, kept) and not info["frame_fill_applied"] and info["frames_after_fill"] == len(kept), timing
        assert not notes
    for bad in ([0.0] * len(kept), list(range(len(kept) - 1)), [float("nan")] * len(kept)):
        fixed, info, notes = input_fixes.fix_landmarks(kept, 0.5, frame_fill=True, shoulder_leveling=False, frame_timestamps=bad)
        assert np.array_equal(fixed, kept) and not info["frame_fill_applied"] and notes
    fixed, info, notes = input_fixes.fix_landmarks(kept, 0.5, frame_fill=True, shoulder_leveling=False, frames_per_second=0.5)
    assert np.array_equal(fixed, kept) and not info["frame_fill_applied"] and "looks wrong" in notes[0]
    fixed, info, _ = input_fixes.fix_landmarks(kept, 0.5, frame_fill=False, shoulder_leveling=False, frames_per_second=10)
    assert np.array_equal(fixed, kept) and not info["frame_fill"]


def test_frame_fill_from_a_frame_rate_or_from_timestamps():
    raw = synthetic_clip()
    kept = raw[::3]
    by_rate, info, notes = input_fixes.fix_landmarks(kept, 0.5, frame_fill=True, shoulder_leveling=False, frames_per_second=10)
    assert info["frame_fill_applied"] and by_rate.shape[0] == (len(kept) - 1) * 3 + 1 and "frame fill" in notes[0]
    assert np.array_equal(by_rate[::3], kept)                         # kept frames are not changed
    by_times, _, _ = input_fixes.fix_landmarks(kept, 0.5, frame_fill=True, shoulder_leveling=False, frame_timestamps=np.arange(len(kept)) * 0.1)
    assert np.array_equal(by_times, by_rate)
    # the general rule equals the screened one on whole-number steps
    assert np.array_equal(input_fixes.fill_at_positions(kept, np.arange(len(kept)) * 3.0), input_fixes.fill_dropped(kept, 3))
    # one dropped frame in a 30 fps clip: only that frame is filled
    times = np.delete(np.arange(len(raw)) / 30.0, 7)
    dropped = np.delete(raw, 7, axis=0)
    filled, info, _ = input_fixes.fix_landmarks(dropped, 0.5, frame_fill=True, shoulder_leveling=False, frame_timestamps=times)
    assert info["frame_fill_applied"] and filled.shape[0] == len(raw)
    assert np.array_equal(np.delete(filled, 7, axis=0), dropped)
    body = slice(0, 132)
    assert np.allclose(filled[7, body], (raw[6, body] + raw[8, body]) / 2, atol=1e-6)
    # a 20 fps camera (not a whole-number step)
    twenty, info, _ = input_fixes.fix_landmarks(raw, 0.5, frame_fill=True, shoulder_leveling=False, frames_per_second=20)
    assert info["frame_fill_applied"] and twenty.shape[0] == int((len(raw) - 1) * 1.5) + 1 and np.array_equal(twenty[0], raw[0])


def stressed_clip(raw: np.ndarray, stress: str) -> tuple[np.ndarray, float]:
    """The screen's stressed copy (scripts/tt_screen.py stress) and the frame rate the app would report for it."""
    if stress.startswith("keep_1_of_"):
        step = int(stress.rsplit("_", 1)[1])
        return perturb.keep_every(raw, None, step), 30.0 / step
    if stress.startswith("rotate_"):
        return perturb.rotate(raw, None, float(stress.split("_", 1)[1])), 30.0
    return np.array(raw, dtype=np.float32, copy=True), 30.0


@pytest.mark.skipif(not (os.environ.get("RAABTA_TEST_PACKAGE") and os.environ.get("RAABTA_TEST_POSE_ROOT")),
                    reason="needs RAABTA_TEST_PACKAGE (handshape-v1.1) and RAABTA_TEST_POSE_ROOT (PSL pose files)")
def test_packaged_model_gives_the_screen_answers_on_real_clips():
    pytest.importorskip("torch")
    from raabta_mvs.model_package import SignLanguageTranslator
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    translator = SignLanguageTranslator(os.environ["RAABTA_TEST_PACKAGE"], threads=1)
    assert translator.frame_fill and translator.shoulder_leveling
    assert translator.rejection["minimum_best_log_probability_per_output_frame"] == records["cutoff_with_fixes"]
    root = Path(os.environ["RAABTA_TEST_POSE_ROOT"])
    for row in records["rows"]:
        signer, sentence, take = row["clip_id"].split("_")
        raw = np.load(root / "psl" / f"signer{signer}" / f"sentence{int(sentence):04d}" / f"{signer}_{int(sentence):04d}_{take}.npy").astype(np.float32)
        stressed, rate = stressed_clip(raw, row["stress"])
        fixes_on = row["fix"] == "fill+level_frame"
        if fixes_on:     # the package defaults, with the frame rate an app would send
            answer = translator.translate_landmarks(stressed, frames_per_second=rate, include_details=True)
        else:            # plain: no fixes and no timing (the screen's plain fed the clip as it was)
            answer = translator.translate_landmarks(stressed, include_details=True, frame_fill=False, shoulder_leveling=False)
        details = answer["details"]
        label = (row["clip_id"], row["stress"], row["fix"])
        assert answer["input_fixes"]["shoulder_leveling"] is fixes_on, label
        assert answer["input_fixes"]["frames_filled"] is (fixes_on and row["stress"].startswith("keep")), label
        assert details["predicted_glosses"] == row["predicted_glosses"], label
        assert details["best_candidate_sentence_id"] == row["best_sentence_id"], label
        assert details["quality_tier"] == row["tier"], label
        assert details["signals"]["best_candidate_log_probability_per_output_frame"] == pytest.approx(row["per_frame"], abs=1e-5), label
        cutoff = records["cutoff_with_fixes"] if fixes_on else records["cutoff_plain"]
        expected_no_match = row["tier"] == "C" or not row["normalization_reliable"] or row["per_frame"] is None or row["per_frame"] < cutoff
        assert answer["no_match"] == expected_no_match, label
