"""Lightweight local Gradio demo: upload (or record) a complete clip, or give a pose file -> glosses, Urdu (right-to-left),
rejection message, optional Urdu audio and extraction-quality warnings.

Optional: needs `pip install gradio`. Never creates a public share link. The core MVS (scripts/run_inference.py) works
without it. Video input needs the MediaPipe Python (--pose-python).

Example:
  python scripts/run_demo.py --checkpoint best.pt --calibration-file rejection_calibration.json --pose-python /tmp/pose_env/bin/python

Bank matcher: --bank-matcher-templates auto (default) uses the templates next to the checkpoint, EXCEPT with a stable
no-match rule file from scripts/stable_rejection.py ("use_with_bank_matcher": false): that rule was tested without the
matcher, so the demo turns it off. --bank-matcher-templates none always turns it off; a path always uses that file.

Model package: --model-package FOLDER_OR_ZIP (scripts/build_model_package.py) replaces --checkpoint and
--calibration-file: the package's own "no match" rule is used and the bank matcher stays off unless a path is given.
  python scripts/run_demo.py --model-package RaabtaAI-PSL-handshape-model.zip --pose-python /tmp/pose_env/bin/python
"""

import argparse
import json
import sys

from script_setup import configure_logging

from raabta_mvs.inference import resolve_bank_matcher_templates, run_inference
from raabta_mvs.model_package import is_model_package, package_inference_defaults


def launch_demo(checkpoint: str, rejection_calibration_file: str | None = None, pose_python: str | None = None,
                hand_recovery_calibration_file: str | None = None, speech_provider: str = "none", port: int = 7860,
                *, video_as_flat_pose: bool = False, bank_matcher_templates: str | None = "auto", mirror_input: bool = False) -> None:
    try:
        import gradio
    except ImportError as error:
        raise RuntimeError("The demo needs gradio (pip install gradio); scripts/run_inference.py works without it.") from error

    def translate(video, pose_file, speak, mirror):
        result = run_inference(checkpoint, pose_file.name if pose_file else None, None if pose_file else video, None, rejection_calibration_file,
                               "cpu", bool(speak), speech_provider if speak else "none", pose_python=pose_python,
                               hand_recovery_calibration_file=hand_recovery_calibration_file, video_as_flat_pose=video_as_flat_pose,
                               bank_matcher_templates=bank_matcher_templates, mirror_input=bool(mirror))
        text = result.get("urdu_text") or result.get("user_message_urdu") or result.get("error", "")
        audio = (result.get("speech") or {}).get("audio_file")
        return (" ".join(result.get("predicted_glosses") or []), f"<div dir='rtl' style='font-size:28px'>{text}</div>",
                result.get("status", "error") + (f" ({result.get('rejection_reason')})" if result.get("rejection_reason") else ""),
                "\n".join(result.get("quality_warnings") or []), audio, json.dumps(result, ensure_ascii=False, indent=1, default=str))

    with gradio.Blocks(title="Raabta MVS (closed-set PSL -> Urdu)") as demo:
        gradio.Markdown("Closed-set recognition: the answer is a verified sentence from the bank, or a rejection. Complete clips only.")
        video = gradio.Video(sources=["upload", "webcam"], label="Complete PSL clip")
        pose_file = gradio.File(label="...or a pre-extracted pose file (.npy)")
        speak = gradio.Checkbox(label=f"Urdu speech ({speech_provider}; may need internet)", value=False)
        mirror = gradio.Checkbox(label="Mirror input (left-handed signer, or a camera that shows a mirror image)", value=mirror_input)
        button = gradio.Button("Translate")
        outputs = [gradio.Textbox(label="Predicted glosses"), gradio.HTML(label="Urdu"), gradio.Textbox(label="Status"),
                   gradio.Textbox(label="Quality warnings"), gradio.Audio(label="Urdu audio"), gradio.Code(label="Full result", language="json")]
        button.click(translate, [video, pose_file, speak, mirror], outputs)
    demo.launch(share=False, server_name="127.0.0.1", server_port=port)


def main(arguments=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--checkpoint", help="best.pt (a model package folder or zip also works here)")
    models.add_argument("--model-package", help="A model package folder or zip (scripts/build_model_package.py)")
    parser.add_argument("--calibration-file", help="Rejection-threshold calibration (rejection_calibration.json).")
    parser.add_argument("--pose-python")
    parser.add_argument("--hand-recovery-calibration-file")
    parser.add_argument("--speech-provider", default="none", choices=("none", "gtts", "command"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--mirror-input", action="store_true", help="Start with the mirror input switch on (it can be changed in the page)")
    parser.add_argument("--bank-matcher-templates", default="auto",
                        help="auto = templates next to the checkpoint, off with a stable no-match rule file; a path; or none")
    parsed = parser.parse_args(arguments)
    model = parsed.model_package or parsed.checkpoint
    if is_model_package(model):   # the package's rule file and matcher setting, unless given here
        _, calibration_file, templates, _ = package_inference_defaults(model, parsed.calibration_file, parsed.bank_matcher_templates, False)
        print(f"model package: {model}; no-match rule: {calibration_file}", flush=True)
    else:
        calibration_file = parsed.calibration_file
        templates = resolve_bank_matcher_templates(parsed.calibration_file, parsed.bank_matcher_templates)
    templates = None if templates == "none" else templates
    print(f"bank matcher: {'off' if templates is None else templates}", flush=True)
    launch_demo(model, calibration_file and str(calibration_file), parsed.pose_python, parsed.hand_recovery_calibration_file, parsed.speech_provider, parsed.port,
                bank_matcher_templates=templates, mirror_input=parsed.mirror_input)
    return 0


if __name__ == "__main__":
    sys.exit(main())
