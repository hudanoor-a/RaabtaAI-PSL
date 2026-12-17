"""Translate ONE complete PSL clip (video or pre-extracted pose file) into a verified Urdu sentence, or reject it.

Closed-set: the output is always a sentence from the verified bank, or a rejection. Exactly one of --video / --pose-file.
--calibration-file is the REJECTION threshold calibration (rejection_calibration.json from validation);
--hand-recovery-calibration-file is the extraction's hand-recovery calibration, used only for --video.
For --video the existing extraction CLI runs in --pose-python (the Python 3.12 MediaPipe environment).

A model package (folder or zip from scripts/build_model_package.py) can replace --checkpoint: --model-package. It
brings its own "no match" rule file and keeps the bank matcher off; --calibration-file and --bank-matcher-templates
still override it.

Input fixes (src/raabta_mvs/input_fixes.py): --frame-fill / --no-frame-fill and --shoulder-leveling /
--no-shoulder-leveling. Default: the package's setting (on for handshape-v1.1, off for handshape-v1 and plain
checkpoints). Frame fill needs the clip's timing: --frames-per-second or --frame-timestamps (for --video, the
video's own frame rate is used); without it, or with no missing frames, it does nothing.

Examples:
  python scripts/run_inference.py --pose-file clip/01_01.npy --model-package RaabtaAI-PSL-handshape-model
  python scripts/run_inference.py --pose-file clip/01_01.npy --checkpoint best.pt --output-json result.json
  python scripts/run_inference.py --pose-file slow_clip.npy --model-package RaabtaAI-PSL-handshape-model-v1.1 --frames-per-second 15
  python scripts/run_inference.py --pose-file clip.npy --model-package RaabtaAI-PSL-handshape-model-v1.1 --no-frame-fill --no-shoulder-leveling
  python scripts/run_inference.py --video sign.mp4 --checkpoint best.pt --pose-python /tmp/pose_env/bin/python \\
      --hand-recovery-calibration-file hand_recovery_calibration.json --calibration-file rejection_calibration.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from script_setup import configure_logging

from raabta_mvs.inference import run_inference


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video")
    inputs.add_argument("--pose-file")
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--checkpoint", help="best.pt (a model package folder or zip also works here)")
    models.add_argument("--model-package", help="A model package folder or zip (scripts/build_model_package.py)")
    parser.add_argument("--sentence-bank", help="Override the sentence bank stored in the checkpoint.")
    parser.add_argument("--calibration-file", help="Rejection-threshold calibration (rejection_calibration.json).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bank-matcher-templates", default="auto",
                        help="auto = checkpoints/bank_matcher_templates.npz next to the checkpoint if present (off with a stable "
                             "no-match rule file, see scripts/stable_rejection.py, and off for a model package); a path; or none")
    parser.add_argument("--output-json")
    parser.add_argument("--generate-speech", action="store_true")
    parser.add_argument("--speech-provider", default="gtts", choices=("none", "gtts", "command"), help="gtts needs internet access.")
    parser.add_argument("--speech-command-template", help='e.g. "espeak-ng -v ur -w {output_file} {text}"')
    parser.add_argument("--pose-python", help="Python of the MediaPipe environment (video input).")
    parser.add_argument("--extraction-config", help="Extraction configuration (default configs/pose_extraction.yaml).")
    parser.add_argument("--hand-recovery-calibration-file")
    parser.add_argument("--mirror-input", action="store_true",
                        help="Flip the clip left to right first: a left-handed signer or a mirrored camera image (never automatic).")
    parser.add_argument("--video-as-flat-pose", action="store_true",
                        help="Ignore extracted pose sidecars to match flat PSL training poses.")
    parser.add_argument("--frame-fill", action=argparse.BooleanOptionalAction, default=None,
                        help="Fill missing frames back to the training frame rate when the timing shows them (default: the package's setting).")
    parser.add_argument("--shoulder-leveling", action=argparse.BooleanOptionalAction, default=None,
                        help="Turn each frame so the shoulders are level (default: the package's setting).")
    parser.add_argument("--frames-per-second", type=float, help="Frame rate of the clip, used only by frame fill.")
    parser.add_argument("--frame-timestamps", help="A .json list or .npy array with one time in seconds per frame, used only by frame fill.")
    parsed = parser.parse_args(arguments)
    timestamps = None
    if parsed.frame_timestamps:
        path = Path(parsed.frame_timestamps)
        timestamps = np.load(path, allow_pickle=False) if path.suffix == ".npy" else json.loads(path.read_text(encoding="utf-8"))
    result = run_inference(parsed.model_package or parsed.checkpoint, parsed.pose_file, parsed.video, parsed.sentence_bank, parsed.calibration_file, parsed.device,
                           parsed.generate_speech, parsed.speech_provider if parsed.generate_speech else "none", parsed.speech_command_template,
                           parsed.pose_python, parsed.extraction_config, parsed.hand_recovery_calibration_file,
                           Path(parsed.output_json).parent if parsed.output_json else None,
                           video_as_flat_pose=parsed.video_as_flat_pose,
                           bank_matcher_templates=None if parsed.bank_matcher_templates == "none" else parsed.bank_matcher_templates,
                           mirror_input=parsed.mirror_input, frame_fill=parsed.frame_fill, shoulder_leveling=parsed.shoulder_leveling,
                           frames_per_second=parsed.frames_per_second, frame_timestamps=timestamps)
    text = json.dumps(result, indent=1, ensure_ascii=False, default=str)
    if parsed.output_json:
        Path(parsed.output_json).write_text(text, encoding="utf-8")
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    return 0 if result["status"] in ("accepted", "rejected") else 1


if __name__ == "__main__":
    sys.exit(main())
