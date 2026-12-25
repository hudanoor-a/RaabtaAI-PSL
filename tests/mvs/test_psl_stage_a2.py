from types import SimpleNamespace

import numpy as np

from raabta_mvs.psl_stage_a2 import (HAND_SOURCE_INTERPOLATED, HAND_SOURCE_RECOVERED,
                                     coverage_bin, gloss_tables, hand_features, compare_checkpoints)


def test_gloss_counts_include_repeats_and_unsupported_tokens():
    rows = [dict(reference=["a","a","b"], prediction=["a","a","c"]),
            dict(reference=["d"], prediction=[]), dict(reference=[], prediction=["a"])]
    table, pairs = gloss_tables(rows, [{"gloss_sequence":["a","a","e"]}])
    by = {r["gloss"]: r for r in table}
    assert pairs == [dict(reference="b", predicted="c", count=1)]
    assert by["a"]["training_count"] == by["a"]["matches"] == 2
    assert by["a"]["precision"] == 2/3 and by["a"]["recall"] == 1
    assert by["d"]["deletions"] == 1 and by["d"]["never_correct"]
    assert by["b"]["substitutions"] == 1 and by["c"]["recall"] is None
    assert not by["e"]["never_correct"] and by["e"]["f1"] is None


def test_hand_rates_exclude_unusable_slots():
    seq = SimpleNamespace(part_mask=np.array([[1,1,1,1],[1,1,0,1],[1,0,0,1]], dtype=bool),
                          hand_source=np.array([[1,HAND_SOURCE_RECOVERED],[HAND_SOURCE_INTERPOLATED,0],
                                                [HAND_SOURCE_RECOVERED,0]]))
    rates = hand_features(seq)
    assert rates["left"] == 2/3 and rates["right"] == rates["both"] == rates["neither"] == 1/3
    assert rates["missing_slots"] == .5 and rates["recovered_slots"] == rates["interpolated_slots"] == 1/6
    assert coverage_bin(0) != coverage_bin(.25) != coverage_bin(.26)


def test_missing_sessions_are_reported(tmp_path):
    audit = SimpleNamespace(bundle=SimpleNamespace(checkpoint_identity="fixture"))
    rows = [dict(reference=["a"], prediction=["a"], frames=2, blank_frames=1)]
    results = compare_checkpoints([], audit, {}, rows, tmp_path)["checkpoints"]
    assert [r["epoch"] for r in results if r["status"] == "missing"] == [15,20,36,40,60]
    assert results[4]["word_error_rate"] == 0
