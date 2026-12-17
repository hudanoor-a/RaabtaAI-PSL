"""RaabtaMVS: single-stream TCN-BiLSTM-CTC recogniser over one global frame vector.

Pipeline position: built by experiment_pipeline.py from the training configuration and the feature schema;
used by training, evaluation and inference.

    features [B, T, D]  (D = FeatureSchema.dimension, never hardcoded)
      -> spatial encoder (default `linear_projection`: Linear D->256, LayerNorm, GELU, Dropout 0.20)
      -> temporal convolution block 1 (k5, s1, p2) and block 2 (k5, s2, p2): Conv1d, LayerNorm over channels, GELU,
         Dropout 0.15, residual (identity, or a strided 1x1 projection for the stride-2 block); padded steps are
         zeroed after every block and lengths propagate with floor((L + 2p - k) / s) + 1
      -> 2-layer BiLSTM (128 per direction, dropout 0.25) on PACKED sequences (padding never reaches valid steps)
      -> LayerNorm, Dropout
      -> classification head (Dropout 0.20, Linear 256 -> vocabulary size + blank)
      -> log-softmax: log_probabilities [T', B, C], output_lengths [B]
The linear projection is the default. The optional CTR-GCN front end produces the same per-frame
embedding interface and shares the temporal encoder, CTC head, and downstream machinery.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from raabta_mvs.graph_encoder import CTRGCNSpatialEncoder

DEFAULT_MODEL_CONFIGURATION = {
    "spatial_encoder": "linear_projection",
    "graph_topology": "compact_89_v1",
    "graph_channels": [64, 128],
    "graph_dropout": 0.1,
    "projection_dimension": 256,
    "projection_dropout": 0.20,
    "temporal_channels": 256,
    "temporal_kernel_sizes": [5, 5],
    "temporal_strides": [1, 2],
    "temporal_dropout": 0.15,
    "lstm_hidden_dimension": 128,
    "lstm_num_layers": 2,
    "lstm_bidirectional": True,
    "lstm_dropout": 0.25,
    "classifier_dropout": 0.20,
    # v3 switches (graph encoders only; see graph_encoder.py). Defaults reproduce the v2 model exactly.
    "graph_readout": "mean",            # mean | part_concat | part_attention
    "part_token_dimension": 64,
    "part_dropout": 0.0,                # whole-clip drop of the left hand, right hand or face token (training only)
    "hand_shape_branch": False,         # needs a *_hand_shape feature preset
    "hand_shape_dimension": 128,
    "hand_shape_dropout": 0.1,
}
V3_GRAPH_KEYS = {"graph_readout": "mean", "part_dropout": 0.0, "hand_shape_branch": False}


def build_padding_mask(lengths: torch.Tensor, maximum_length: int) -> torch.Tensor:
    """[B, T] True at padded positions."""
    return torch.arange(maximum_length, device=lengths.device)[None, :] >= lengths[:, None]


def compute_convolution_output_lengths(lengths: torch.Tensor, kernel_size: int, stride: int, padding: int) -> torch.Tensor:
    return torch.div(lengths + 2 * padding - kernel_size, stride, rounding_mode="floor") + 1


class LinearProjectionSpatialEncoder(nn.Module):
    """One shared projection of the whole frame vector (all feature groups together)."""

    def __init__(self, input_dimension: int, output_dimension: int, dropout: float):
        super().__init__()
        self.output_dimension = output_dimension
        self.projection = nn.Linear(input_dimension, output_dimension)
        self.normalization = nn.LayerNorm(output_dimension)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        encoded = self.dropout(self.activation(self.normalization(self.projection(features))))
        return encoded.masked_fill(padding_mask[:, :, None], 0.0)


def build_linear_projection_spatial_encoder(configuration: dict, input_dimension: int, feature_schema_description: dict | None) -> nn.Module:
    return LinearProjectionSpatialEncoder(input_dimension, configuration["projection_dimension"], configuration["projection_dropout"])


SPATIAL_ENCODER_BUILDERS = {
    "linear_projection": build_linear_projection_spatial_encoder,
    "ctr_gcn": CTRGCNSpatialEncoder,
    "ctr_gcn_stja": CTRGCNSpatialEncoder,
}


class TemporalConvolutionBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, kernel_size: int, stride: int, dropout: float):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("temporal kernel sizes must be odd (symmetric padding keeps the residual aligned).")
        self.kernel_size, self.stride, self.padding = kernel_size, stride, kernel_size // 2
        self.convolution = nn.Conv1d(input_channels, output_channels, kernel_size, stride, self.padding)
        self.normalization = nn.LayerNorm(output_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (nn.Identity() if stride == 1 and input_channels == output_channels
                         else nn.Conv1d(input_channels, output_channels, 1, stride))

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return compute_convolution_output_lengths(lengths, self.kernel_size, self.stride, self.padding)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """inputs [B, T, C] with padded steps already zero."""
        channels_first = inputs.transpose(1, 2)
        encoded = self.convolution(channels_first).transpose(1, 2)
        encoded = self.dropout(self.activation(self.normalization(encoded)))
        residual = self.residual(channels_first)
        residual = residual.transpose(1, 2) if isinstance(self.residual, nn.Conv1d) else inputs
        output = encoded + residual
        output_lengths = self.output_lengths(lengths)
        return output.masked_fill(build_padding_mask(output_lengths, output.size(1))[:, :, None], 0.0), output_lengths


class RaabtaMVSEncoder(nn.Module):
    """Spatial encoder + temporal convolutions + BiLSTM (the transferable part)."""

    def __init__(self, input_dimension: int, configuration: dict, feature_schema_description: dict | None = None):
        super().__init__()
        builder = SPATIAL_ENCODER_BUILDERS.get(configuration["spatial_encoder"])
        if builder is None:
            raise ValueError(f"unknown spatial_encoder {configuration['spatial_encoder']!r}; known: {sorted(SPATIAL_ENCODER_BUILDERS)}")
        if configuration["spatial_encoder"] == "linear_projection":
            changed = sorted(key for key, default in V3_GRAPH_KEYS.items() if configuration.get(key, default) != default)
            if changed:
                raise ValueError(f"model {changed} need a graph spatial_encoder (ctr_gcn or ctr_gcn_stja)")
        self.skip_graph_padding = False
        self.spatial_encoder = builder(configuration, input_dimension, feature_schema_description)
        kernels, strides = configuration["temporal_kernel_sizes"], configuration["temporal_strides"]
        if len(kernels) != len(strides):
            raise ValueError("temporal_kernel_sizes and temporal_strides must have the same length.")
        blocks, channels = [], self.spatial_encoder.output_dimension
        for kernel, stride in zip(kernels, strides):
            blocks.append(TemporalConvolutionBlock(channels, configuration["temporal_channels"], kernel, stride, configuration["temporal_dropout"]))
            channels = configuration["temporal_channels"]
        self.temporal_blocks = nn.ModuleList(blocks)
        self.recurrent_encoder = nn.LSTM(channels, configuration["lstm_hidden_dimension"], num_layers=configuration["lstm_num_layers"],
                                         batch_first=True, bidirectional=configuration["lstm_bidirectional"],
                                         dropout=configuration["lstm_dropout"] if configuration["lstm_num_layers"] > 1 else 0.0)
        self.output_dimension = configuration["lstm_hidden_dimension"] * (2 if configuration["lstm_bidirectional"] else 1)
        self.output_normalization = nn.LayerNorm(self.output_dimension)
        self.output_dropout = nn.Dropout(configuration["classifier_dropout"])

    def compute_output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        for block in self.temporal_blocks:
            lengths = block.output_lengths(lengths)
        return lengths

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lengths_cpu = lengths
        lengths, host_lengths, return_host_lengths = self.place_lengths(lengths, features.device)
        padding_mask = build_padding_mask(lengths, features.size(1))
        features = features.masked_fill(padding_mask[:, :, None], 0.0)
        indices = None
        if (self.skip_graph_padding and self.training and return_host_lengths
                and isinstance(self.spatial_encoder, CTRGCNSpatialEncoder)):
            # Use host lengths to avoid a GPU synchronization for nonzero. The two
            # extra copies per block only pay off on batches with enough padding.
            slots = features.size(0) * features.size(1)
            if int(lengths_cpu.sum()) * 5 <= slots * 4:
                real = ~build_padding_mask(lengths_cpu, features.size(1))
                indices = real.flatten().nonzero().flatten().to(features.device, non_blocking=True)
        if indices is None:
            encoded = self.spatial_encoder(features, padding_mask)
        else:
            encoded = self.spatial_encoder(features, padding_mask, indices)
        return self.run_temporal(encoded, lengths, host_lengths, return_host_lengths)

    def forward_from_spatial(self, encoded: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The part after the spatial encoder, on its output [B, T, C] with padded steps zero (for example cached
        per-clip outputs, test_time_adaptation.py). Same result as forward for the same spatial output."""
        return self.run_temporal(encoded, *self.place_lengths(lengths, encoded.device))

    def place_lengths(self, lengths: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        # Packing and CTC both need lengths on the host. Keep the original
        # lengths there when the loader supplies them, even for CUDA features.
        host_lengths = None
        return_host_lengths = lengths.device.type == "cpu"
        if return_host_lengths and device.type != "cpu":
            host_lengths = self.compute_output_lengths(lengths)
            lengths = lengths.to(device, non_blocking=True)
        return lengths, host_lengths, return_host_lengths

    def run_temporal(self, encoded: torch.Tensor, lengths: torch.Tensor, host_lengths: torch.Tensor | None,
                     return_host_lengths: bool) -> tuple[torch.Tensor, torch.Tensor]:
        for block in self.temporal_blocks:
            encoded, lengths = block(encoded, lengths)
        if host_lengths is None:
            host_lengths = lengths.detach().cpu()
        packed = pack_padded_sequence(encoded, host_lengths.clamp(min=1), batch_first=True, enforce_sorted=False)
        recurrent, _ = self.recurrent_encoder(packed)
        recurrent, _ = pad_packed_sequence(recurrent, batch_first=True, total_length=encoded.size(1))
        output = self.output_dropout(self.output_normalization(recurrent))
        output = output.masked_fill(build_padding_mask(lengths, output.size(1))[:, :, None], 0.0)
        return output, host_lengths if return_host_lengths else lengths


class RaabtaMVS(nn.Module):
    def __init__(self, input_dimension: int, class_count_including_blank: int, configuration: dict | None = None,
                 feature_schema_description: dict | None = None):
        super().__init__()
        self.configuration = dict(DEFAULT_MODEL_CONFIGURATION, **(configuration or {}))
        unknown = set(self.configuration) - set(DEFAULT_MODEL_CONFIGURATION)
        if unknown:
            raise ValueError(f"unknown model configuration keys {sorted(unknown)}")
        self.input_dimension, self.class_count = input_dimension, class_count_including_blank
        self.encoder = RaabtaMVSEncoder(input_dimension, self.configuration, feature_schema_description)
        self.classifier_dropout = nn.Dropout(self.configuration["classifier_dropout"])
        self.classifier = nn.Linear(self.encoder.output_dimension, class_count_including_blank)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(log_probabilities [T', B, C] float32, output_lengths [B])."""
        return self.classify(*self.encoder(features, lengths))

    def encode_spatial(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """The spatial encoder's output [B, T, C] (padded steps zero): the input of forward_from_spatial."""
        padding_mask = build_padding_mask(lengths.to(features.device), features.size(1))
        return self.encoder.spatial_encoder(features.masked_fill(padding_mask[:, :, None], 0.0), padding_mask)

    def forward_from_spatial(self, encoded: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """forward, starting from encode_spatial's output."""
        return self.classify(*self.encoder.forward_from_spatial(encoded, lengths))

    def classify(self, encoded: torch.Tensor, output_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.classifier(self.classifier_dropout(encoded))
        return torch.log_softmax(logits.float(), dim=-1).transpose(0, 1), output_lengths

    def compute_output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return self.encoder.compute_output_lengths(lengths)

    def replace_classifier(self, class_count_including_blank: int) -> None:
        """New, freshly initialised head (transfer to another vocabulary)."""
        self.class_count = class_count_including_blank
        self.classifier = nn.Linear(self.encoder.output_dimension, class_count_including_blank).to(next(self.parameters()).device)


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
