from types import SimpleNamespace

import numpy as np

from raabta_mvs.feature_extraction import HYPER_GCN_FEATURE_SCHEMA, build_feature_schema
from raabta_mvs.pose_loading import discover_pose_clips, read_pose_clip
from raabta_mvs.pose_preprocessing import merge_preprocessing_configuration, normalise_pose_clip
from raabta_mvs.psl_implementation_audit import inspect_clip, signer_probe
from raabta_mvs.synthetic_data import synthetic_gloss_name, write_synthetic_pose_dataset


def test_signer_probe_holds_out_sentences():
    ids = [1, 2] * 6
    sentences = np.repeat(np.arange(6), 2)
    result = signer_probe([[i, 1] for i in ids], ids, sentences)
    assert result == dict(accuracy=1., samples=12, majority_baseline=.5)
    assert signer_probe([[1],[2]], [1,2], ["same","same"])["accuracy"] is None


def test_clip_geometry(tmp_path):
    write_synthetic_pose_dataset(tmp_path, "psl", [1], {"1": [synthetic_gloss_name(0)]}, 2)
    records, problems = discover_pose_clips([tmp_path], "psl", "improved")
    assert not problems
    config = merge_preprocessing_configuration({"strict_hand_frame_bounds": True})
    bundle = SimpleNamespace(schema=build_feature_schema(HYPER_GCN_FEATURE_SCHEMA), preprocessing=config,
                             standardizer=SimpleNamespace(apply=lambda x, valid: x))
    seq = normalise_pose_clip(read_pose_clip(records[0]), config)
    from dataclasses import asdict
    stats, x = inspect_clip(bundle, asdict(records[0]), seq)
    assert x.shape == (seq.frame_count, 890)
    assert np.isclose(stats["normalized_width"], 1, atol=.01)
    assert stats["midpoint_residual"] < .001
