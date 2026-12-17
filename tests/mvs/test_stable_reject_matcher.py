"""The stable no-match rule was chosen and tested WITHOUT the bank matcher: the demo and inference must not switch the
matcher on behind it (resolve_bank_matcher_templates, scripts/run_demo.py --bank-matcher-templates)."""

import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts"))

from raabta_mvs.inference import resolve_bank_matcher_templates  # noqa: E402


def write(path: Path, values: dict) -> Path:
    path.write_text(json.dumps(values), encoding="utf-8")
    return path


def test_stable_rule_file_turns_the_auto_matcher_off(tmp_path):
    stable = write(tmp_path / "stable.json", {"thresholds_calibrated": True, "use_with_bank_matcher": False,
                                              "minimum_best_log_probability_per_output_frame": -0.06})
    assert resolve_bank_matcher_templates(stable, "auto") is None
    assert resolve_bank_matcher_templates(stable, "none") is None
    assert resolve_bank_matcher_templates(stable, "my_templates.npz") == "my_templates.npz"   # an explicit path still wins


def test_other_rule_files_keep_the_auto_matcher(tmp_path):
    current = write(tmp_path / "rejection_calibration.json", {"thresholds_calibrated": True, "minimum_top_two_score_margin": 10.0})
    assert resolve_bank_matcher_templates(current, "auto") == "auto"
    assert resolve_bank_matcher_templates(None, "auto") == "auto"
    assert resolve_bank_matcher_templates(current, None) is None


def test_demo_passes_no_templates_with_a_stable_rule_file(tmp_path, monkeypatch):
    import run_demo
    stable = write(tmp_path / "stable.json", {"thresholds_calibrated": True, "use_with_bank_matcher": False})
    seen = {}
    monkeypatch.setattr(run_demo, "launch_demo", lambda *arguments, **keywords: seen.update(keywords))
    run_demo.main(["--checkpoint", "best.pt", "--calibration-file", str(stable)])
    assert seen["bank_matcher_templates"] is None
    run_demo.main(["--checkpoint", "best.pt", "--calibration-file", str(stable), "--bank-matcher-templates", "t.npz"])
    assert seen["bank_matcher_templates"] == "t.npz"
    current = write(tmp_path / "current.json", {"thresholds_calibrated": True})
    run_demo.main(["--checkpoint", "best.pt", "--calibration-file", str(current)])
    assert seen["bank_matcher_templates"] == "auto"
