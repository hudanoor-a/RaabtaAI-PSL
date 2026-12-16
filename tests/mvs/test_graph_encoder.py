import pytest
import torch

from raabta_mvs.feature_extraction import build_feature_schema
from raabta_mvs.model import RaabtaMVS


@pytest.mark.parametrize("encoder", ["ctr_gcn", "ctr_gcn_stja"])
def test_graph_encoder_validity_padding_gradients_and_reload(encoder):
    schema = build_feature_schema("mvs_core").describe()
    configuration = {"spatial_encoder": encoder, "graph_channels": [8, 12], "projection_dimension": 16,
                     "temporal_channels": 16, "lstm_hidden_dimension": 8}
    model = RaabtaMVS(schema["dimension"], 5, configuration, schema).eval()
    spatial = model.encoder.spatial_encoder
    positions = {index: offset for offset, index in enumerate(schema["joint_selection"]["joint_indices"])}
    assert spatial.adjacency[positions[15], positions[33]] == 1
    assert spatial.adjacency[positions[16], positions[54]] == 1
    assert spatial.adjacency[positions[15], positions[54]] == 0

    features = torch.randn(2, 9, schema["dimension"])
    features[..., spatial.validity] = 1
    features[..., spatial.validity.start] = 0
    lengths = torch.tensor([5, 9])
    if encoder == "ctr_gcn_stja":
        baseline = RaabtaMVS(schema["dimension"], 5, dict(configuration, spatial_encoder="ctr_gcn"), schema).eval()
        baseline.load_state_dict({key: value for key, value in model.state_dict().items() if ".attention." not in key})
        torch.testing.assert_close(model(features, lengths)[0], baseline(features, lengths)[0])
        with torch.no_grad():
            spatial.attention.frame_gate.weight.fill_(0.25)
            spatial.attention.joint_gate.weight.fill_(0.25)
        assert not torch.allclose(model(features, lengths)[0], baseline(features, lengths)[0])
    original, output_lengths = model(features, lengths)
    modified = features.clone()
    modified[..., :2] = float("nan")
    modified[0, 5:] = float("nan")
    actual, _ = model(modified, lengths)
    assert output_lengths.tolist() == [3, 5]
    torch.testing.assert_close(actual, original)
    torch.testing.assert_close(model(features[:1, :5], lengths[:1])[0], original[:3, :1])
    missing = features.clone()
    missing[..., spatial.validity] = 0
    empty = spatial(missing, torch.zeros_like(missing[..., 0], dtype=torch.bool))
    assert torch.count_nonzero(empty) == 0
    original.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    reloaded = RaabtaMVS(schema["dimension"], 5, configuration, schema).eval()
    reloaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(reloaded(features, lengths)[0], original)


def test_graph_rejects_a_schema_without_validity():
    schema = build_feature_schema("r1").describe()
    with pytest.raises(ValueError, match="explicit joint validity"):
        RaabtaMVS(schema["dimension"], 5, {"spatial_encoder": "ctr_gcn"}, schema)


@pytest.mark.parametrize("hand_shape", [False, True])
def test_skip_padding_preserves_draws_gradients_and_eval(hand_shape):
    torch.manual_seed(210)
    schema = build_feature_schema("mvs_core_hand_shape" if hand_shape else "mvs_core").describe()
    configuration = dict(spatial_encoder="ctr_gcn_stja", graph_channels=[8, 12], projection_dimension=16,
                         temporal_channels=16, lstm_hidden_dimension=8, hand_shape_branch=hand_shape,
                         graph_readout="part_concat" if hand_shape else "mean", part_dropout=0.2 if hand_shape else 0.)
    model = RaabtaMVS(schema["dimension"], 9, configuration, schema)
    for block in model.encoder.spatial_encoder.blocks:
        block.refinement_scale.detach().fill_(0.5)
    x = torch.randn(3, 17, schema["dimension"])
    lengths = torch.tensor([7, 17, 12])
    x[0, 7:] = float("nan")
    x[1, 1] = 0
    original = x.clone()
    shapes = []
    hook = model.encoder.spatial_encoder.blocks[0].values.register_forward_pre_hook(
        lambda module, inputs: shapes.append(inputs[0].shape))
    for skip in (False, True):
        model.encoder.skip_graph_padding = skip
        model.zero_grad(set_to_none=True)
        torch.manual_seed(69)
        scores, sizes = model(x, lengths)
        scores.square().mean().backward()
        results = [scores.detach(), sizes, torch.get_rng_state()] + [p.grad for p in model.parameters()]
        if not skip:
            reference = results
        else:
            for actual, expected in zip(results, reference):
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    hook.remove()
    assert shapes == [(3, 17, 89, 2), (36, 89, 2)]
    model.eval()
    with torch.no_grad():
        expected = model(x, lengths)
    with torch.inference_mode():
        torch.testing.assert_close(model(x, lengths), expected, rtol=0, atol=0)
    torch.testing.assert_close(x, original, equal_nan=True)
