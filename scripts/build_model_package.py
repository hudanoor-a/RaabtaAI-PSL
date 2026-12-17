"""Build a model package (one folder, optionally zipped) from a finished run, for hand-off to an app or backend.

The package holds best.pt (copied byte for byte), the "no match" rule file, readable copies of the settings stored
in best.pt (normalisation statistics, gloss vocabulary, sentence bank, feature schema, resolved configuration), a
README and model_package.json (defaults and checksums). Nothing in it depends on the training data. See
src/raabta_mvs/model_package.py and docs/INFERENCE_GUIDE.md.

Example (the hand-shape model, fold 1, seed 1):
  python scripts/build_model_package.py --checkpoint RUN/checkpoints/best.pt --resolved-config RUN/resolved_config.yaml \\
      --rejection-calibration-file rejection_calibration_stable_seed1_fold1.json --model-version handshape-v1 \\
      --expected-frames-per-second 30 --readme package_README.md --output-folder RaabtaAI-PSL-handshape-model \\
      --zip RaabtaAI-PSL-handshape-model.zip --description-json description.json

handshape-v1.1 adds the two input fixes, on by default, with the no-match rule fitted with them on:
  ... --model-version handshape-v1.1 --input-fixes-on \
      --rejection-calibration-file-with-fixes rejection_calibration_stable_fixes_seed1_fold1.json
"""

import argparse
import json
import sys
from pathlib import Path

from script_setup import configure_logging

from raabta_mvs.model_package import build_model_package, load_model_package, zip_model_package


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="best.pt of the run")
    parser.add_argument("--output-folder", required=True, help="New or empty folder; its name becomes the folder name inside the zip")
    parser.add_argument("--model-version", required=True, help="e.g. handshape-v1")
    parser.add_argument("--rejection-calibration-file", help="The stable no-match rule (scripts/stable_rejection.py); must say use_with_bank_matcher: false")
    parser.add_argument("--rejection-calibration-file-with-fixes",
                        help="The no-match rule fitted with frame fill and shoulder leveling on (configs/tt_screen_choice.json)")
    parser.add_argument("--input-fixes-on", action="store_true", help="Frame fill and shoulder leveling on by default in this package")
    parser.add_argument("--resolved-config", help="The run's resolved_config.yaml (default: written from the checkpoint)")
    parser.add_argument("--expected-frames-per-second", type=float, help="Frame rate of the training videos, if known")
    parser.add_argument("--readme", help="A README.md to include")
    parser.add_argument("--description-json", help="A JSON object with facts about the model (training signers, results)")
    parser.add_argument("--zip", help="Also write this zip file")
    parsed = parser.parse_args(arguments)
    description = json.loads(Path(parsed.description_json).read_text(encoding="utf-8")) if parsed.description_json else None
    readme = Path(parsed.readme).read_text(encoding="utf-8") if parsed.readme else None
    folder = build_model_package(parsed.checkpoint, parsed.output_folder, parsed.model_version, parsed.rejection_calibration_file,
                                 parsed.resolved_config, parsed.expected_frames_per_second, description, readme,
                                 parsed.rejection_calibration_file_with_fixes, parsed.input_fixes_on)
    package = load_model_package(folder)
    report = {"folder": str(folder), "files": package.manifest["files"], "defaults": package.manifest["defaults"]}
    if parsed.zip:
        report["zip"] = str(zip_model_package(folder, parsed.zip))
        load_model_package(parsed.zip)   # the zip opens as a package
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
