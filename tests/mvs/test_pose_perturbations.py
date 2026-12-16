"""Stress-test input changes on raw (frames, 1662) clips. Synthetic, numpy only."""

import numpy as np

from raabta_mvs import pose_perturbations as perturb


def make_raw(frames=30, seed=0):
    generator = np.random.default_rng(seed)
    raw = np.zeros((frames, 1662), dtype=np.float32)
    parts = perturb.views(raw)
    parts["body"][..., :2] = 0.3 + 0.4 * generator.random((frames, 33, 2))
    parts["body"][..., 3] = 1.0
    parts["body"][:, 11, :2], parts["body"][:, 12, :2] = [0.6, 0.4], [0.4, 0.4]
    parts["right"][..., :2] = 0.35 + 0.05 * generator.random((frames, 21, 2))
    parts["left"][:10, :, :2] = 0.85 + 0.05 * generator.random((10, 21, 2))   # left hand seen in the first 10 frames only
    parts["face"][..., :2] = 0.45 + 0.1 * generator.random((frames, 468, 2))
    return raw


def test_mirror_twice_is_identity_and_swaps_hands():
    raw = make_raw()
    once = perturb.mirror(raw, None)
    assert perturb.present(perturb.views(once)["right"]).sum() == 10      # the left hand moved to the right slot
    np.testing.assert_allclose(perturb.views(once)["body"][:, 12, 0], 1 - perturb.views(raw)["body"][:, 11, 0], atol=1e-6)
    np.testing.assert_allclose(perturb.mirror(once, None), raw, atol=1e-6)


def test_missing_parts_stay_missing_and_crop_drops_hands_outside_the_frame():
    raw = make_raw()
    moved = perturb.shift(raw, None, dx=0.2)
    parts = perturb.views(moved)
    assert not perturb.present(parts["left"]).any()                     # pushed past x = 1: dropped
    assert perturb.present(parts["right"]).all()
    assert (parts["left"][10:] == 0).all()
    assert (parts["body"][:, :, 3][parts["body"][:, :, 0] > 1] == 0).all()


def test_drop_hand_span_and_frame_rate_and_same_draws():
    raw = make_raw()
    dropped = perturb.drop_hand(raw, perturb.condition_generator("clip", "drop"), "right", 0.5)
    assert perturb.present(perturb.views(dropped)["right"]).sum() == 15
    assert perturb.keep_every(raw, None, 3).shape[0] == 10
    first = perturb.jitter(raw, perturb.condition_generator("clip", "jitter_0.03"), 0.03)
    second = perturb.jitter(raw, perturb.condition_generator("clip", "jitter_0.03"), 0.03)
    np.testing.assert_array_equal(first, second)
    assert (perturb.views(first)["left"][10:] == 0).all()
    assert set(perturb.build_conditions()) >= {"clean", "mirror", "keep_1_of_2", "rotate_10", "zoom_1.4"}
