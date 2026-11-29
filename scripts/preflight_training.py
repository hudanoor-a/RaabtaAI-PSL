"""Preflight checks on the real configuration and data before a full training run (see raabta_mvs/training_preflight.py).

Writes preflight_report.json and preflight_report.md; exit code 1 when any check FAILED.

Example:
  python scripts/preflight_training.py --config configs/mvs_training.yaml --override data.manifest_path=M \\
      --override data.split_manifest_path=S --output-folder /kaggle/working/raabta_mvs/preflight
"""

import argparse
import sys
from pathlib import Path

from script_setup import configure_logging

from raabta_mvs.configuration import load_training_configuration
from raabta_mvs.training_preflight import run_preflight


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", action="append", default=[], help="section.key=value (repeatable)")
    parser.add_argument("--output-folder")
    parser.add_argument("--overfit-clips", type=int, default=8)
    parser.add_argument("--overfit-steps", type=int, default=60)
    parser.add_argument("--session-budget-hours", type=float, default=11.5)
    parsed = parser.parse_args(arguments)
    configuration = load_training_configuration(parsed.config, parsed.override)
    output = parsed.output_folder or str(Path(configuration["experiment"]["output_root"]) / f"{configuration['experiment']['name']}_preflight")
    report = run_preflight(configuration, output, parsed.overfit_clips, parsed.overfit_steps, parsed.session_budget_hours)
    print(f"preflight {'PASSED' if report['passed'] else 'FAILED'}: {report['counts']} -> {output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
