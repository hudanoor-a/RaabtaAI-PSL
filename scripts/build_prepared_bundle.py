"""Build the portable prepared-clip bundle (src/raabta_mvs/prepared_cache_bundle.py) where the raw poses are. numpy and
yaml only (no PyTorch), so it runs on the VM.

  python scripts/build_prepared_bundle.py --config configs/v3_ablations/mvs_v3_a0_baseline.yaml \\
      --manifest psl_previous.jsonl --pose-root /home/ubuntu/data/raabta-psl --output bundle \\
      --expected-configuration-hash b7503f3c918df56f --workers 2

The fingerprint printed must equal the one the training runs log ("prepared cache <hash>"); --expected-configuration-hash
stops the build otherwise. a0 and a2 share it (hand shape is computed after the cache).
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

import yaml  # noqa: E402

from raabta_mvs.dataset import PreparedSequenceStore  # noqa: E402
from raabta_mvs.dataset_manifest import load_manifest, remap_pose_paths  # noqa: E402
from raabta_mvs.feature_extraction import build_feature_schema  # noqa: E402
from raabta_mvs.prepared_cache_bundle import build_bundle  # noqa: E402


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("config", "manifest", "pose-root", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--expected-configuration-hash")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="first N clips only (a quick check)")
    parsed = parser.parse_args(arguments)
    configuration = yaml.safe_load(Path(parsed.config).read_text(encoding="utf-8"))
    schema = build_feature_schema(configuration["data"]["feature_schema"])
    store = PreparedSequenceStore(dict(configuration["preprocessing"], joint_selection=schema.joint_selection,
                                       coordinate_dimensions=schema.coordinate_dimensions), None, schema.use_recovered_hands)
    print("settings fingerprint (configuration hash):", store.configuration_hash, flush=True)
    if parsed.expected_configuration_hash and store.configuration_hash != parsed.expected_configuration_hash:
        raise SystemExit(f"fingerprint {store.configuration_hash} is not the expected {parsed.expected_configuration_hash}")
    entries = [entry for entry in load_manifest(parsed.manifest) if entry["dataset_name"] == "psl"]
    first = next(entry["landmark_path"] for entry in entries if entry.get("landmark_path"))
    parts = Path(first).parts
    old_prefix = str(Path(*parts[:max(index for index, part in enumerate(parts) if part == "psl")]))
    entries = remap_pose_paths(entries, {old_prefix: parsed.pose_root})
    if parsed.limit:
        entries = entries[:parsed.limit]
    started = time.time()
    index = build_bundle(entries, store, parsed.output, workers=parsed.workers)
    statuses = {}
    for record in index["clips"].values():
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1
    print(json.dumps({"bundle": parsed.output, "configuration_hash": index["configuration_hash"], "clips": len(index["clips"]),
                      "statuses": statuses, "seconds": round(time.time() - started, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
