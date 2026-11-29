"""The downstream reader reads what the extraction in this repository really writes (real MediaPipe; skipped without it)."""

import copy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mediapipe")
cv2 = pytest.importorskip("cv2")

from raabta_mvs.dataset_manifest import build_manifest_entries  # noqa: E402
from raabta_mvs.pose_extraction_comparison import measure_clip_metrics  # noqa: E402
from raabta_mvs.pose_loading import discover_pose_clips, read_pose_clip  # noqa: E402
from raabta_mvs.pose_preprocessing import normalise_pose_clip  # noqa: E402
from raabta_pose_extraction.configuration import load_extraction_configuration  # noqa: E402
from raabta_pose_extraction.extraction_pipeline import run_dataset_extraction  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[2]


def test_real_extraction_output_is_read_with_its_metadata(tmp_path):
    configuration = copy.deepcopy(load_extraction_configuration(REPOSITORY / "configs" / "pose_extraction.yaml"))
    for name in ("primary", "enhanced"):
        configuration["holistic"][name]["model_complexity"] = 1      # the heavy model needs a download (see the extraction tests)
    configuration["runtime"]["worker_processes"] = 1
    image = cv2.imread(str(REPOSITORY / "tests" / "data" / "person_upper_body.png"))
    for signer in (1, 2):
        path = tmp_path / "psl" / f"Signer{signer}" / "sentence1.mp4"
        path.parent.mkdir(parents=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (image.shape[1], image.shape[0]))
        for frame in range(10):
            writer.write(np.roll(image, frame, axis=1))
        writer.release()
    run_dataset_extraction("psl", [tmp_path / "psl"], tmp_path / "out", tmp_path / "work", configuration)
    records, problems = discover_pose_clips([tmp_path / "out"], "psl", "improved")
    assert not problems and sorted(record.clip_id for record in records) == ["01_01", "02_01"]
    record = records[0]
    assert record.layout == "raabta_clip_folder" and record.frames_per_second == 25.0 and record.frame_width_in_pixels == 512
    assert record.hand_source_path is not None and record.signer_failed_validation        # the photo has no hands: signer gates fail
    clip = read_pose_clip(record)
    assert clip.frame_count == 10 and clip.part_mask[:, 0].all() and not clip.hand_source_inferred
    metrics = measure_clip_metrics(clip)
    assert metrics["pose_coverage"] == 1.0 and metrics["any_hand_coverage"] == 0.0 and metrics["recovered_hand_slot_fraction"] == 0.0
    assert normalise_pose_clip(clip).normalization_reliable
    entries = build_manifest_entries(records, None)
    assert all(entry["annotation_status"] == "missing" and entry["quality_tier"] == "C" for entry in entries)
