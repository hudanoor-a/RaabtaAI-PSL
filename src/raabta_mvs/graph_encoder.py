"""Spatial graph encoder for the provisional compact 89-joint MVS layout."""

import torch
from torch import nn


class ChannelRefinementBlock(nn.Module):
    """Anatomical mixing plus a low-rank, frame-dependent topology per output channel."""

    def __init__(self, input_channels: int, output_channels: int, dropout: float):
        super().__init__()
        self.values = nn.Linear(input_channels, output_channels)
        self.receivers = nn.Linear(input_channels, 8)
        self.senders = nn.Linear(input_channels, 8)
        self.refinement = nn.Linear(8, output_channels, bias=False)
        self.refinement_scale = nn.Parameter(torch.zeros(()))
        self.residual = nn.Linear(input_channels, output_channels, bias=False)
        self.normalization = nn.LayerNorm(output_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, joints: torch.Tensor, valid: torch.Tensor, adjacency: torch.Tensor,
                degree: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        mask = valid.unsqueeze(-1)
        values = self.values(joints).masked_fill(~mask, 0)
        anatomical = (adjacency.to(values.dtype) @ values) / degree.unsqueeze(-1).to(values.dtype)
        senders = self.senders(joints).tanh().masked_fill(~mask, 0)
        receivers = self.receivers(joints).tanh()
        # Factor the dense relation to avoid allocating [B,T,joints,joints,channels].
        messages = senders.transpose(-1, -2) @ values
        refined = receivers @ (messages * self.refinement.weight.T.to(messages.dtype))
        mixed = anatomical + self.refinement_scale * refined / count.unsqueeze(-1)
        output = self.dropout(self.activation(self.normalization(mixed + self.residual(joints))))
        return output.masked_fill(~mask, 0)


class SpatioTemporalJointAttention(nn.Module):
    """Factorized channel-wise frame and joint gates over the valid skeleton."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(1, channels // 4)
        self.reduce = nn.Linear(channels, hidden)
        self.frame_gate = nn.Linear(hidden, channels)
        self.joint_gate = nn.Linear(hidden, channels)
        for gate in (self.frame_gate, self.joint_gate):
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)

    def forward(self, joints: torch.Tensor, valid: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        # The last graph block already zeroes invalid joints. Multiplication
        # by the finite gates preserves those zeros through pooling.
        by_frame = joints.sum(dim=2, dtype=torch.float32) / count
        by_joint = joints.sum(dim=1, dtype=torch.float32) / valid.sum(dim=1).clamp_min(1).unsqueeze(-1)
        frame_scores = self.frame_gate(nn.functional.hardswish(self.reduce(by_frame.to(joints.dtype))))
        joint_scores = self.joint_gate(nn.functional.hardswish(self.reduce(by_joint.to(joints.dtype))))
        # Scaling each sigmoid by two makes the initial gate an identity on valid joints.
        frame_weights = 2 * frame_scores.sigmoid().unsqueeze(2)
        joint_weights = 2 * joint_scores.sigmoid().unsqueeze(1)
        return joints * frame_weights * joint_weights


class CTRGCNSpatialEncoder(nn.Module):
    def __init__(self, configuration: dict, input_dimension: int, schema: dict | None):
        super().__init__()
        if configuration["graph_topology"] != "compact_89_v1":
            raise ValueError("ctr_gcn requires graph_topology compact_89_v1")
        from raabta_mvs.landmark_schema import JOINT_SELECTIONS

        selection = JOINT_SELECTIONS["compact_89_landmarks"]
        if (not schema or schema["dimension"] != input_dimension
                or tuple(schema["joint_selection"]["joint_indices"]) != selection.joint_indices
                or "joint_validity" not in schema["group_column_ranges"]):
            raise ValueError("ctr_gcn requires the compact 89-joint layout with explicit joint validity")
        ranges = schema["group_column_ranges"]
        self.coordinates = slice(*ranges["global_coordinates"])
        self.validity = slice(*ranges["joint_validity"])
        self.coordinate_dimensions = schema["coordinate_dimensions"]
        self.output_dimension = configuration["projection_dimension"]
        # Add wrist bridges and face connections in raw landmark indexing.
        raw_edges = [(15, 33), (16, 54), (0, 75 + 13), (2, 75 + 159), (5, 75 + 386)]
        for face_group in ((61, 13, 291, 14, 61, 0, 17), (33, 159, 133, 145, 33),
                           (263, 386, 362, 374, 263), (159, 70, 105, 107), (386, 300, 334, 336)):
            raw_edges.extend((75 + first, 75 + second) for first, second in zip(face_group, face_group[1:]))
        positions = {joint: index for index, joint in enumerate(selection.joint_indices)}
        adjacency = torch.eye(selection.joint_count)
        for first, second in (*selection.bone_edges, *((positions[a], positions[b]) for a, b in raw_edges)):
            adjacency[first, second] = adjacency[second, first] = 1
        self.register_buffer("adjacency", adjacency, persistent=False)
        graph_channels = configuration["graph_channels"]
        if not isinstance(graph_channels, (list, tuple)) or not graph_channels or any(
            type(width) is not int or width < 1 for width in graph_channels
        ):
            raise ValueError("model.graph_channels must be a non-empty sequence of positive integers")
        channels = [self.coordinate_dimensions, *graph_channels]
        self.blocks = nn.ModuleList(
            ChannelRefinementBlock(first, second, configuration["graph_dropout"])
            for first, second in zip(channels, channels[1:])
        )
        self.projection = nn.Linear(channels[-1], self.output_dimension)
        self.attention = None
        if configuration["spatial_encoder"] == "ctr_gcn_stja":
            # Match initialization of the shared layers in the seeded baseline.
            with torch.random.fork_rng(devices=[]):
                self.attention = SpatioTemporalJointAttention(channels[-1])

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        valid = (features[..., self.validity] > 0.5) & ~padding_mask.unsqueeze(-1)
        joints = features[..., self.coordinates].unflatten(-1, (-1, self.coordinate_dimensions))
        joints = joints.masked_fill(~valid.unsqueeze(-1), 0)
        # Neither the topology nor the validity mask changes across blocks.
        degree = (valid.to(self.adjacency.dtype) @ self.adjacency.T).clamp_min(1)
        count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
        for block in self.blocks:
            joints = block(joints, valid, self.adjacency, degree, count)
        if self.attention is not None:
            joints = self.attention(joints, valid, count)
        pooled = joints.sum(dim=-2) / count
        return self.projection(pooled).masked_fill(~valid.any(dim=-1, keepdim=True), 0)
