import pytest
import torch

from raabta_mvs.feature_extraction import build_feature_schema
from raabta_mvs.model import RaabtaMVS


def test_graph_encoder_validity_padding_gradients_and_reload():
    schema = build_feature_schema("mvs_core").describe()
    configuration = {"spatial_encoder": "ctr_gcn", "graph_channels": [8, 12], "projection_dimension": 16,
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
    original, output_lengths = model(features, lengths)
    modified = features.clone()
    modified[..., :2] = float("nan")
    modified[0, 5:] = float("nan")
    actual, _ = model(modified, lengths)
    assert output_lengths.tolist() == [3, 5]
    torch.testing.assert_close(actual, original)
    torch.testing.assert_close(model(features[:1, :5], lengths[:1])[0], original[:3, :1])
    original.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    reloaded = RaabtaMVS(schema["dimension"], 5, configuration, schema).eval()
    reloaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(reloaded(features, lengths)[0], original)


def test_graph_rejects_a_schema_without_validity():
    schema = build_feature_schema("r1").describe()
    with pytest.raises(ValueError, match="explicit joint validity"):
        RaabtaMVS(schema["dimension"], 5, {"spatial_encoder": "ctr_gcn"}, schema)
