"""A blank penalty can reveal a missing gloss or create an insertion."""
from types import SimpleNamespace

import pytest
import torch

from raabta_mvs.psl_decoder_sweep import decode_setting, metrics


@pytest.mark.parametrize("width", [0, 5])
def test_penalty_sweep_reuses_original_scores(width):
    bundle = SimpleNamespace(vocabulary=SimpleNamespace(decode=lambda ids: ["A" for i in ids]))
    raw = torch.tensor([[0., -1.], [0., -10.], [0., -3.]]).log_softmax(-1)
    saved = raw.clone()
    clips = [("clip", 1, ["A"], raw)]
    before, recovered, excessive = [metrics(decode_setting(bundle, clips, width, p, 2)) for p in (0, 2, 6)]
    assert before["deletions"] == before["empty_predictions"] == 1
    assert recovered["word_error_rate"] == 0 and recovered["length_ratio"] == 1
    assert excessive["insertions"] == 1 and excessive["length_ratio"] == 2
    assert torch.equal(raw, saved)
