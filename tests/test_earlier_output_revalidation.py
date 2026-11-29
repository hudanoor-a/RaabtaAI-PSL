"""Re-checking an earlier extraction against the current gates, without extracting again."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from raabta_pose_extraction.clip_discovery import NamedClip
from raabta_pose_extraction.configuration import load_extraction_configuration
from raabta_pose_extraction.earlier_output_revalidation import RevalidationError, revalidate_earlier_signers
from raabta_pose_extraction.missing_hand_recovery import HAND_SOURCE_EMPTY, HAND_SOURCE_HOLISTIC
from synthetic_hand_clips import make_clip

CONFIGURATION = load_extraction_configuration(Path(__file__).resolve().parents[1] / "configs" / "pose_extraction.yaml")
RESTING = set(range(10)) | set(range(30, 40))      # hands lowered at both ends, present while signing


def write_earlier_output(root: Path, clip_count: int, configuration: dict, failed: bool = True) -> Path:
    """A chain output like signer00's first run: <root>/signer00/isharah_FAILED_VALIDATION/signer00/..."""
    run_folder = root / "signer00" / ("isharah_FAILED_VALIDATION" if failed else "isharah")
    signer_folder = run_folder / "signer00"
    for sentence in range(1, clip_count + 1):
        identifier = f"00_{sentence:04d}"
        clip = make_clip(40, left_missing=RESTING, right_missing=RESTING)
        clip[:, 258:] = 0.5
        hand_source = np.where(np.any(clip[:, 132:258].reshape(40, 2, 63) != 0, axis=2), HAND_SOURCE_HOLISTIC, HAND_SOURCE_EMPTY)
        folder = signer_folder / identifier
        folder.mkdir(parents=True)
        np.save(folder / f"{identifier}.npy", clip)
        np.save(folder / "hand_source.npy", hand_source.astype(np.uint8))
        (folder / "extraction_report.json").write_text(json.dumps({"settings_used": "primary", "seconds": 1.0}))
        (folder / "pose0005.jpg").write_bytes(b"jpg")
    summary = {"configuration": configuration, "signer_outcomes": {"signer00": {"passed": False}},
               "hand_recovery_calibration": {"maximum_wrist_distance_in_shoulder_widths": 0.49}, "mediapipe_version": "0.10.21"}
    (run_folder / "extraction_summary.json").write_text(json.dumps(summary))
    return root


def named_clips(count: int) -> list[NamedClip]:
    return [NamedClip(Path(f"/in/00_{n:04d}"), "frame_folder", f"signer0-isharah1000/00/00_{n:04d}", 0, n, None,
                      "signer00", f"00_{n:04d}") for n in range(1, count + 1)]


def test_a_failed_signer_passes_the_new_gates_without_extracting_again(tmp_path):
    earlier = write_earlier_output(tmp_path / "earlier" / "pose_extraction", 3, CONFIGURATION)
    summary = revalidate_earlier_signers("isharah", named_clips(3), [earlier], tmp_path / "out", CONFIGURATION)
    assert summary["passed_signers"] == ["signer00"] and summary["clips_written"] == 3
    assert summary["signers"]["signer00"]["any_hand_frame_percent"] == 50.0
    assert summary["signers"]["signer00"]["any_hand_in_signing_span_percent"] == 100.0
    clip_folder = tmp_path / "out" / "isharah" / "signer00" / "00_0001"
    original = np.load(earlier / "signer00" / "isharah_FAILED_VALIDATION" / "signer00" / "00_0001" / "00_0001.npy")
    assert np.array_equal(np.load(clip_folder / "00_0001.npy"), original) and (clip_folder / "pose0005.jpg").exists()
    report = json.loads((clip_folder / "extraction_report.json").read_text())
    assert report["settings_used"] == "primary" and report["quality"]["signing_span_frames"] == 20
    assert json.loads((tmp_path / "out" / "isharah" / "hand_recovery_calibration.json").read_text())["maximum_wrist_distance_in_shoulder_widths"] == 0.49
    assert not (tmp_path / "out" / "isharah_FAILED_VALIDATION").exists()


def test_a_clip_missing_from_the_earlier_output_counts_as_not_written(tmp_path):
    earlier = write_earlier_output(tmp_path / "earlier", 3, CONFIGURATION)
    summary = revalidate_earlier_signers("isharah", named_clips(4), [earlier], tmp_path / "out", CONFIGURATION)
    outcome = summary["signer_outcomes"]["signer00"]
    assert not outcome["passed"] and outcome["unwritten_clip_percent"] == 25.0
    assert outcome["clips_not_written"][0]["status"] == "missing_in_earlier_output"


def test_arrays_made_with_other_extraction_settings_are_refused(tmp_path):
    other = copy.deepcopy(CONFIGURATION)
    other["holistic"]["primary"]["model_complexity"] = 1
    earlier = write_earlier_output(tmp_path / "earlier", 2, other)
    with pytest.raises(RevalidationError, match="holistic"):
        revalidate_earlier_signers("isharah", named_clips(2), [earlier], tmp_path / "out", CONFIGURATION)


def test_a_signer_absent_from_every_earlier_output_is_refused(tmp_path):
    with pytest.raises(RevalidationError, match="not in any earlier output"):
        revalidate_earlier_signers("isharah", named_clips(1), [tmp_path], tmp_path / "out", CONFIGURATION)
