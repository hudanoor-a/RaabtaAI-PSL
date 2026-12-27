"""B1c archive safety and experiment isolation."""
from pathlib import Path

import pytest

from raabta_mvs import psl_b1c as b1c


def test_b1c_roundtrip(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    run = tmp_path / "work/fold_0"
    (run / "checkpoints").mkdir(parents=True)
    (run / "logs").mkdir()
    (run / "logs/training_history.csv").write_text("epoch\n1\n2\n")
    speed = dict(minimum=.7, maximum=1.4, probability=.4)
    for kind in ("last", "best"):
        (run / "checkpoints" / (kind+".pt")).write_text(kind)

    def fake_load(path):
        kind = Path(path).read_text()
        return dict(epoch=2 if kind == "last" else 1, metadata=dict(
            feature_schema=dict(name=b1c.PALM_FEATURE_SCHEMA), checkpoint_kind=kind,
            split_manifest_hash="split", fold_index=0,
            training_configuration=dict(augmentation=dict(temporal_speed=speed))))

    monkeypatch.setattr(b1c, "load_checkpoint", fake_load)
    archive = b1c.backup(run, "split", inputs)
    dest = tmp_path / "new/fold_0"
    with pytest.raises(ValueError):
        b1c.restore(inputs, dest, 0, "split")
    with pytest.raises(ValueError):
        b1c.restore(inputs, dest, 25, "split", archive)
    assert b1c.restore(inputs, dest, 2, "split") == ["--resume-checkpoint", dest / "checkpoints/last.pt"]
    assert b1c.verify(dest, "split") == {"last":2,"best":1}
    speed.update(minimum=.85,maximum=1.15)
    with pytest.raises(ValueError, match="B1c"):
        b1c.verify(dest, "split")
