"""Prepare (and cache) the compact normalised sequences of every train/validation/test clip and report readiness.

Runs the same preparation as training (pose reading, normalisation, resampling, length policy) and fills the compact
cache in data.cache_folder, so training does not re-read the raw 1,662-value poses. Prints the feature dimension,
exclusions by reason and the temporal sampling used.

Example:
  python scripts/prepare_mvs_features.py --config configs/mvs_training.yaml --override data.manifest_path=... \\
      --override data.split_manifest_path=... --override data.cache_folder=/kaggle/working/raabta_mvs/cache
"""

import argparse
import json
import sys

from script_setup import configure_logging

from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.experiment_pipeline import prepare_experiment_data


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[], help="section.key=value (repeatable)")
    parsed = parser.parse_args(arguments)
    configuration = load_training_configuration(parsed.config, parsed.override)
    print(json.dumps(prepare_experiment_data(configuration).summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
