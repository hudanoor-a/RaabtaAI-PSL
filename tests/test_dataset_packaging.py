import csv
from pathlib import Path

import numpy as np
import pytest

from raabta_pose_extraction.dataset_packaging import discover_packages, plan_dataset, write_datasets


def test_combine_extraction_notebook_outputs(tmp_path):
    attached = tmp_path / "input"
    poses = np.arange(2 * 1662, dtype=np.float32).reshape(2, 1662)

    def save_pose(relative, array=poses):
        path = attached / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
        return path

    for signer in range(18):
        save_pose(f"datasets/owner/isharah{signer:02d}-pose/signer{signer:02d}-isharah1000/{signer:02d}_0001.npy")
    train = save_pose("Arabsign-01-poses/train/0007/0007_iter01.npy")
    test = save_pose("Arabsign-01-poses/test/0007/0007_iter01.npy", poses + 1)
    pose_raw = attached / "drive-export" / "pose_raw" / "psl" / "signer03"
    pose_raw.mkdir(parents=True)
    for recording, offset in [("b", 1), ("a", 0)]:
        np.savez_compressed(pose_raw / f"psl__signer03__sentence0065__{recording}.npz",
                            signer_number=np.int32(3), sentence_number=np.int32(65),
                            dataset_name=np.array("psl"), keypoints=poses + offset)

    packages = discover_packages(attached)
    with pytest.raises(ValueError, match="expected 18 signers, found 17"):
        plan_dataset("isharah", packages["isharah"][:-1], 18)

    plan = {}
    for dataset, roots in packages.items():
        paths, _ = plan_dataset(dataset, roots, 18 if dataset == "isharah" else None)
        plan.update(paths)
    assert len(plan) == 22
    output = tmp_path / "combined"
    write_datasets(plan, output)

    for relative, source in [
        ("isharah/signer12/sentence0001/12_0001.npy",
         attached / "datasets/owner/isharah12-pose/signer12-isharah1000/12_0001.npy"),
        ("arsl/signer01/sentence07/01_07_01.npy", train),
        ("arsl/signer01/sentence07/01_07_02.npy", test),
    ]:
        assert (output / relative).read_bytes() == source.read_bytes()
    for index in (1, 2):
        combined = np.load(output / f"psl/signer03/sentence65/03_65_{index:02d}.npy")
        np.testing.assert_array_equal(combined, poses + (index - 1))

    with (output / "pose_sources.csv").open(newline="", encoding="utf-8") as index:
        sources = {row["output"]: row["source"] for row in csv.DictReader(index)}
    assert Path(sources["arsl/signer01/sentence07/01_07_02.npy"]) == test
