"""The portable prepared-clip bundle: built in one place, reused in another session with another mount, and refused when
its settings fingerprint differs or a clip differs from a fresh preparation. SYNTHETIC data."""

import json
import os
import shutil
import time

import numpy as np

from raabta_mvs.annotation_loading import load_annotations
from raabta_mvs.dataset import PreparedSequenceStore
from raabta_mvs.dataset_manifest import build_manifest_entries
from raabta_mvs.pose_loading import discover_pose_clips
from raabta_mvs.pose_preprocessing import DEFAULT_PREPROCESSING
from raabta_mvs.prepared_cache_bundle import INDEX_NAME, build_bundle, install_bundle
from raabta_mvs.synthetic_data import build_synthetic_sentences, write_synthetic_annotations, write_synthetic_pose_dataset

V3_PREPROCESSING = dict(DEFAULT_PREPROCESSING, rest_trimming={"enabled": True, "margin_frames": 4, "raised_level_in_shoulder_widths": 0.75,
                                                                "maximum_trimmed_fraction": 0.5})


def manifest_for(root, sentences, annotations):
    records, problems = discover_pose_clips([root], "psl", "previous")
    assert not problems
    return build_manifest_entries(records, load_annotations([annotations], "psl"))


def make_mounts(tmp_path):
    sentences = build_synthetic_sentences(3, 5, seed=0)
    write_synthetic_pose_dataset(tmp_path / "first" / "psl", "psl", [1, 2, 3], sentences, 5, seed=1, legacy_flat=True)
    time.sleep(1.1)   # other modification times in the second mount: the store's own cache keys differ
    shutil.copytree(tmp_path / "first", tmp_path / "second" / "input" / "poses", copy_function=shutil.copy)
    annotations = write_synthetic_annotations(tmp_path / "annotations.csv", "psl", sentences)
    return (manifest_for(tmp_path / "first" / "psl", sentences, annotations),
            manifest_for(tmp_path / "second" / "input" / "poses" / "psl", sentences, annotations))


def equal(first, second):
    (a, a_info), (b, b_info) = first, second
    assert a_info["status"] == b_info["status"] == "ready" and a_info["frames"] == b_info["frames"]
    for key, value in a.to_arrays().items():
        np.testing.assert_array_equal(value, b.to_arrays()[key])


def test_bundle_reused_across_mounts_matches_a_fresh_build(tmp_path):
    built_entries, entries = make_mounts(tmp_path)
    builder = PreparedSequenceStore(V3_PREPROCESSING, None)
    index = build_bundle(built_entries, builder, tmp_path / "second" / "input" / "bundle", workers=2)
    assert len(index["clips"]) == len(built_entries) == 9
    # without the bundle, the first mount's cache would not match here (path and modification time are in the key)
    store = PreparedSequenceStore(V3_PREPROCESSING, tmp_path / "cache", keep_in_memory=False)
    report = install_bundle(store, entries, tmp_path / "second" / "input", verify_clips=3)
    assert report["used"] and report["linked"] == 9 and report["verified"] >= 3, report
    fresh = PreparedSequenceStore(V3_PREPROCESSING, None)
    for entry in entries:
        cache_file = store.cache_folder / f"psl_{entry['clip_id']}_{store.cache_key(entry)}.npz"
        assert cache_file.is_symlink()
        equal(store.prepare(entry), fresh.prepare_without_cache(entry))


def test_bundle_refused_on_other_settings_or_changed_content(tmp_path):
    built_entries, entries = make_mounts(tmp_path)
    folder = tmp_path / "second" / "input" / "bundle"
    build_bundle(built_entries, PreparedSequenceStore(V3_PREPROCESSING, None), folder)
    other = PreparedSequenceStore(dict(V3_PREPROCESSING, minimum_body_joint_visibility=0.6), tmp_path / "cache_other")
    report = install_bundle(other, entries, tmp_path / "second" / "input")
    assert not report["used"] and "fingerprint" in report["reason"] and not list(other.cache_folder.glob("*.npz"))
    # a bundle clip that no longer equals a fresh preparation: nothing is linked
    index = json.loads((folder / INDEX_NAME).read_text())
    first = sorted(index["clips"].values(), key=lambda record: record["file"])[0]
    with np.load(folder / first["file"]) as stored:
        arrays = {key: stored[key] for key in stored.files}
    arrays["positions"] = arrays["positions"] + np.float32(0.001)
    os.remove(folder / first["file"])
    np.savez_compressed(folder / first["file"], **arrays)
    store = PreparedSequenceStore(V3_PREPROCESSING, tmp_path / "cache")
    report = install_bundle(store, entries, tmp_path / "second" / "input", verify_clips=len(entries))
    assert not report["used"] and "differs" in report["reason"] and not list(store.cache_folder.glob("*.npz"))
