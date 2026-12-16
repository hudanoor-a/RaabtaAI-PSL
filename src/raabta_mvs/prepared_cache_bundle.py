"""A portable bundle of prepared clips, so a run can skip the clip preparation (read -> normalise -> trim -> resample).

Why: PreparedSequenceStore cache keys include each pose file's absolute path and modification time, so a cache built
in one session never matches another session's mount. A bundle records, per clip, the pose file's path relative to
its `psl/` folder and its size (plus the other cache-key inputs: hand source, frame rate, frame size), and the store's
settings fingerprint (configuration_hash: the preprocessing settings and PREPROCESSING_VERSION).

  build_bundle    prepare every available clip once (numpy only; the VM or a Kaggle CPU kernel) and write
                  <folder>/prepared_bundle_index.json and <folder>/clips/<dataset>_<clip>.npz (the store's own file format)
  install_bundle  in a new session: for a bundle whose fingerprint equals the store's, link each matching clip's file
                  under the store's own cache name. Before linking, a few clips are prepared again from the raw poses
                  and must equal the bundle exactly; otherwise nothing is linked and the run prepares clips itself.

The mvs_core and mvs_core_hand_shape schemas share one preprocessing (hand shape is computed after the cache), so one
bundle serves both v3 arms.
"""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath

import numpy as np

from raabta_mvs.dataset import PREPROCESSING_VERSION, PreparedSequenceStore

INDEX_NAME = "prepared_bundle_index.json"
BUNDLE_FORMAT = 1


def relative_identity(path: str | None) -> str | None:
    """'.../psl/signer01/sentence0001/01_0001_01.npy' -> 'psl/signer01/sentence0001/01_0001_01.npy' (the file name when
    there is no psl folder)."""
    if not path:
        return None
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    anchors = [index for index, part in enumerate(parts) if part == "psl"]
    return str(PurePosixPath(*parts[anchors[-1]:])) if anchors else parts[-1]


def clip_record(entry: dict) -> dict:
    return {"pose": relative_identity(entry["landmark_path"]), "size": Path(entry["landmark_path"]).stat().st_size,
            "hand_source": relative_identity(entry.get("hand_source_path")), "fps": entry.get("frames_per_second"),
            "frame_size": [entry.get("frame_width_in_pixels"), entry.get("frame_height_in_pixels")]}


def bundle_key(entry: dict) -> str:
    return f"{entry['dataset_name']}_{entry['clip_id']}"


def write_bundle_clip(store: PreparedSequenceStore, entry: dict, folder: Path) -> tuple[str, dict]:
    """Prepare one clip without the cache and write it in the store's file format; returns (key, index record)."""
    sequence, information = store.prepare_without_cache(entry)
    arrays = sequence.to_arrays() if sequence is not None else {}
    name = f"{bundle_key(entry)}.npz"
    np.savez_compressed(Path(folder) / "clips" / name, information=np.array(json.dumps(information)), **arrays)
    return bundle_key(entry), dict(clip_record(entry), file=f"clips/{name}", status=information["status"])


def build_bundle(entries: list[dict], store: PreparedSequenceStore, folder: str | Path, workers: int = 1, progress_every: int = 500) -> dict:
    """Prepare every available entry with the store's settings (no cache) and write the bundle. Returns the index."""
    folder = Path(folder)
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    usable = [entry for entry in entries if entry.get("status") == "available" and entry.get("landmark_path")]
    clips = {}
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(partial(write_bundle_clip, store, folder=folder), usable, chunksize=32)
            for number, (key, record) in enumerate(results, 1):
                clips[key] = record
                if progress_every and number % progress_every == 0:
                    print(f"bundle: {number}/{len(usable)} clips prepared", flush=True)
    else:
        for number, entry in enumerate(usable, 1):
            key, record = write_bundle_clip(store, entry, folder)
            clips[key] = record
            if progress_every and number % progress_every == 0:
                print(f"bundle: {number}/{len(usable)} clips prepared", flush=True)
    index = {"format": BUNDLE_FORMAT, "configuration_hash": store.configuration_hash, "preprocessing_version": PREPROCESSING_VERSION,
             "configuration": store.configuration, "clips": clips}
    (folder / INDEX_NAME).write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return index


def find_bundles(root: str | Path) -> list[Path]:
    return sorted(path.parent for path in Path(root).rglob(INDEX_NAME))


def load_stored(path: Path) -> tuple[dict, dict]:
    with np.load(path) as stored:
        return json.loads(str(stored["information"])), {key: stored[key] for key in stored.files if key != "information"}


def same_preparation(store: PreparedSequenceStore, entry: dict, bundle_file: Path) -> bool:
    """The bundle's clip equals a fresh preparation from the raw poses (every array exactly, and the information)."""
    stored_information, stored_arrays = load_stored(bundle_file)
    sequence, information = store.prepare_without_cache(entry)
    fresh_arrays = sequence.to_arrays() if sequence is not None else {}
    if json.dumps(json.loads(json.dumps(information)), sort_keys=True) != json.dumps(stored_information, sort_keys=True) \
            or set(fresh_arrays) != set(stored_arrays):
        return False
    return all(np.array_equal(np.asarray(fresh_arrays[key]), stored_arrays[key]) for key in fresh_arrays)


def install_bundle(store: PreparedSequenceStore, entries: list[dict], root: str | Path, verify_clips: int = 5) -> dict:
    """Link matching bundle clips into the store's cache folder. Returns a report; `used` is False when no bundle under
    `root` has the store's fingerprint, or when a verified clip differs from a fresh preparation (then the store
    prepares every clip itself, as without a bundle)."""
    report = {"used": False, "bundle": None, "configuration_hash": store.configuration_hash, "linked": 0, "verified": 0, "reason": None}
    if store.cache_folder is None:
        report["reason"] = "the store has no cache folder"
        return report
    candidates = []
    for folder in find_bundles(root):
        index = json.loads((folder / INDEX_NAME).read_text(encoding="utf-8"))
        if (index.get("format") == BUNDLE_FORMAT and index.get("configuration_hash") == store.configuration_hash
                and index.get("preprocessing_version") == PREPROCESSING_VERSION):
            candidates.append((folder, index))
    if not candidates:
        report["reason"] = "no bundle with this settings fingerprint: clips are prepared from the raw poses"
        return report
    if len(candidates) > 1:
        report["reason"] = f"several matching bundles ({[str(folder) for folder, _ in candidates]}): none used"
        return report
    folder, index = candidates[0]
    report["bundle"] = str(folder)
    matched = []
    for entry in entries:
        if entry.get("status") != "available" or not entry.get("landmark_path"):
            continue
        stored = index["clips"].get(bundle_key(entry))
        if stored is None or not Path(entry["landmark_path"]).is_file():
            continue
        record = clip_record(entry)
        if all(stored[key] == record[key] for key in record):
            matched.append((entry, folder / stored["file"]))
    report["matching_clips"] = len(matched)
    if not matched:
        report["reason"] = "no clip of this manifest matches the bundle (other pose files)"
        return report
    picks = sorted({0, len(matched) - 1, *np.linspace(0, len(matched) - 1, max(verify_clips, 2)).round().astype(int).tolist()})
    for pick in picks:
        entry, bundle_file = matched[pick]
        if not same_preparation(store, entry, bundle_file):
            report["reason"] = f"clip {entry['clip_id']} differs from a fresh preparation: bundle not used"
            return report
        report["verified"] += 1
    for entry, bundle_file in matched:
        target = store.cache_folder / f"{entry['dataset_name']}_{entry['clip_id']}_{store.cache_key(entry)}.npz"
        if not target.exists():
            os.symlink(bundle_file.resolve(), target)
            report["linked"] += 1
    report["used"] = True
    return report
