"""B1 changes local hand units only, including when a palm scale is unavailable."""
from types import SimpleNamespace

import numpy as np

from raabta_mvs.feature_extraction import (HYPER_GCN_FEATURE_SCHEMA, PALM_FEATURE_SCHEMA,
                                           build_feature_schema, extract_features)


def test_palm_scale_and_missing_hands():
    original = build_feature_schema(HYPER_GCN_FEATURE_SCHEMA)
    palm = build_feature_schema(PALM_FEATURE_SCHEMA)
    assert palm.identity != original.identity
    assert np.array_equal(palm.binary_columns(), original.binary_columns())
    left, right = palm.hand_positions()
    mask = np.ones((3,89), dtype=bool)
    mask[:,right] = False
    xy = np.zeros((3,89,2),dtype=np.float32)
    xy[:,left[9],0] = [.1,.2,.3]
    seq = SimpleNamespace(positions=xy,joint_mask=mask,observed_joint_mask=mask,frame_count=3)
    def values(schema):
        return extract_features(seq,schema)[0].reshape(3,89,10)
    old, new = values(original), values(palm)
    np.testing.assert_array_equal(old[:,:,:2],new[:,:,:2])
    np.testing.assert_array_equal(old[:,:,4:],new[:,:,4:])
    np.testing.assert_allclose(new[:,left[9],2],[.5,1,1.5])
    assert not new[:,right].any()
    xy[:,left] *= 1.7
    np.testing.assert_allclose(values(palm)[:,left,2:4],new[:,left,2:4],rtol=1e-5)
    xy[:,left] = 0
    assert not values(palm)[:,left,8].any()
    assert np.isfinite(values(palm)).all()
