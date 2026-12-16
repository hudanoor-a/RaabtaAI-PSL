"""Spatial graph encoder for the provisional compact 89-joint MVS layout.

Readout (model.graph_readout) turns the per-joint features of a frame into one frame vector:
  mean            one mean over all valid joints (the original; a lost arm shifts every part's weight)
  part_concat     a masked mean per part (body, left hand, right hand, face) over that part's visible joints, one
                  linear layer per part (part_token_dimension), then the 4 tokens and their 4 presence flags are
                  concatenated and projected to projection_dimension
  part_attention  the same part tokens plus a part embedding; one learned query attends over the present tokens
                  (4 heads); the result and the presence flags are projected to projection_dimension
model.part_dropout (part readouts only, training only): each of left hand, right hand and face is dropped for the whole
clip with this probability (token and presence flag set to zero; the hand-shape branch drops the same hand). The
body token is never dropped.
model.hand_shape_branch: a small encoder shared by both hands over the hand_shape feature group (wrist-relative, palm
scaled, left hand mirrored, finger angles; feature presets *_hand_shape). Its two hand vectors and two presence
flags are projected to projection_dimension and ADDED to the graph readout. A missing hand gives a zero vector.
"""

import math

import torch
from torch import nn

GRAPH_READOUTS = ("mean", "part_concat", "part_attention")
PART_COUNT = 4   # body, left hand, right hand, face (landmark_schema.PART_NAMES order)


class PartTokenReadout(nn.Module):
    """Validity-masked mean per part, one linear token per part, then concatenation or attention over parts."""

    def __init__(self, part_of_joint, input_channels: int, token_dimension: int, output_dimension: int, mode: str, heads: int = 4):
        super().__init__()
        if mode not in ("part_concat", "part_attention"):
            raise ValueError(f"unknown part readout {mode!r}")
        if mode == "part_attention" and token_dimension % heads:
            raise ValueError("model.part_token_dimension must be divisible by 4 for part_attention")
        membership = nn.functional.one_hot(torch.as_tensor(part_of_joint, dtype=torch.long), PART_COUNT).float()
        self.register_buffer("membership", membership, persistent=False)
        self.mode, self.heads = mode, heads
        self.part_projections = nn.ModuleList(nn.Linear(input_channels, token_dimension) for _ in range(PART_COUNT))
        if mode == "part_concat":
            self.output = nn.Linear(PART_COUNT * token_dimension + PART_COUNT, output_dimension)
        else:
            self.part_embedding = nn.Parameter(torch.randn(PART_COUNT, token_dimension) * 0.02)
            self.query = nn.Parameter(torch.randn(heads, token_dimension // heads) * 0.02)
            self.key = nn.Linear(token_dimension, token_dimension)
            self.value = nn.Linear(token_dimension, token_dimension)
            self.output = nn.Linear(token_dimension + PART_COUNT, output_dimension)

    def forward(self, joints: torch.Tensor, valid: torch.Tensor, keep_parts: torch.Tensor | None = None) -> torch.Tensor:
        """joints [B, T, J, C] (zero at invalid joints), valid [B, T, J], keep_parts [B, 4] or None -> [B, T, output]."""
        membership = self.membership.to(joints.dtype)
        sums = torch.einsum("btjc,jp->btpc", joints, membership)
        counts = valid.to(joints.dtype) @ membership
        present = counts > 0
        if keep_parts is not None:
            present = present & keep_parts[:, None, :]
        means = sums / counts.clamp_min(1).unsqueeze(-1)
        tokens = torch.stack([projection(means[:, :, part]) for part, projection in enumerate(self.part_projections)], dim=2)
        flags = present.to(tokens.dtype)
        if self.mode == "part_concat":
            tokens = tokens.masked_fill(~present.unsqueeze(-1), 0)
            return self.output(torch.cat([tokens.flatten(-2), flags], dim=-1))
        tokens = tokens + self.part_embedding.to(tokens.dtype)
        keys = self.key(tokens).unflatten(-1, (self.heads, -1))
        values = self.value(tokens).unflatten(-1, (self.heads, -1))
        scores = (keys * self.query.to(keys.dtype)).sum(-1) / math.sqrt(keys.size(-1))          # [B, T, 4, heads]
        # absent parts get no weight; a frame with no part present pools to zero
        weights = scores.float().masked_fill(~present.unsqueeze(-1), -1e4).softmax(dim=2) * present.unsqueeze(-1)
        pooled = (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=2).flatten(-2)
        return self.output(torch.cat([pooled, flags], dim=-1))


class HandShapeBranch(nn.Module):
    """One encoder shared by both hands (the left hand arrives mirrored), fused by a linear layer."""

    def __init__(self, width: int, hidden: int, output_dimension: int, dropout: float):
        super().__init__()
        self.width = width
        self.encoder = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.fusion = nn.Linear(2 * hidden + 2, output_dimension)

    def forward(self, shape: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """shape [B, T, 2 * width], present [B, T, 2] bool -> [B, T, output]."""
        shape = shape.unflatten(-1, (2, self.width)).masked_fill(~present.unsqueeze(-1), 0)
        encoded = self.encoder(shape).masked_fill(~present.unsqueeze(-1), 0)
        return self.fusion(torch.cat([encoded.flatten(-2), present.to(encoded.dtype)], dim=-1))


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
                degree: torch.Tensor, count: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
        mask = valid.unsqueeze(-1)
        if indices is not None:
            joints = joints.flatten(0, 1).index_select(0, indices)
            mask = mask.flatten(0, 1).index_select(0, indices)
            degree = degree.flatten(0, 1).index_select(0, indices)
            count = count.flatten(0, 1).index_select(0, indices)
        # During CPU inference, overwrite only temporaries at their last use.
        # Training needs the original values for backpropagation.
        reuse = (torch.is_inference_mode_enabled() and not self.training and joints.device.type == "cpu"
                 and joints.dtype == torch.float32 and not torch.is_autocast_enabled("cpu"))
        values = self.values(joints)
        values = values.masked_fill_(~mask, 0) if reuse else values.masked_fill(~mask, 0)
        anatomical = adjacency.to(values.dtype) @ values
        divisor = degree.unsqueeze(-1).to(values.dtype)
        anatomical = anatomical.div_(divisor) if reuse else anatomical / divisor
        senders = self.senders(joints).tanh().masked_fill(~mask, 0)
        receivers = self.receivers(joints).tanh()
        # Factor the dense relation to avoid allocating [B,T,joints,joints,channels].
        messages = senders.transpose(-1, -2) @ values
        refined = receivers @ (messages * self.refinement.weight.T.to(messages.dtype))
        if reuse:
            refined.mul_(self.refinement_scale).div_(count.unsqueeze(-1))
            mixed = anatomical.add_(refined).add_(self.residual(joints))
        else:
            mixed = anatomical + self.refinement_scale * refined / count.unsqueeze(-1) + self.residual(joints)
        output = self.activation(self.normalization(mixed))
        if indices is not None:
            # Restore time and batch positions before dropout, so each joint gets
            # the same random draw and later attention sees the original clips.
            batch, time = valid.shape[:2]
            full = output.new_zeros(batch * time, *output.shape[1:])
            output = full.index_copy_(0, indices, output).unflatten(0, (batch, time))
        if reuse:
            return output.masked_fill_(~valid.unsqueeze(-1), 0)
        return self.dropout(output).masked_fill(~valid.unsqueeze(-1), 0)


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
        scaled = joints * frame_weights
        if torch.is_inference_mode_enabled() and not self.training and scaled.device.type == "cpu":
            return scaled.mul_(joint_weights)
        return scaled * joint_weights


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
        readout = configuration.get("graph_readout", "mean")
        if readout not in GRAPH_READOUTS:
            raise ValueError(f"model.graph_readout must be one of {GRAPH_READOUTS}, not {readout!r}")
        self.part_dropout = float(configuration.get("part_dropout", 0.0))
        if self.part_dropout and readout == "mean":
            raise ValueError("model.part_dropout needs a part readout (graph_readout part_concat or part_attention)")
        self.readout, self.hand_shape = None, None
        if configuration.get("hand_shape_branch") and ("hand_shape" not in ranges or "hand_shape_validity" not in ranges):
            raise ValueError("model.hand_shape_branch needs a feature schema with hand_shape groups (e.g. mvs_core_hand_shape)")
        # New layers draw from a forked generator, so the shared layers keep the seeded baseline's initial weights.
        with torch.random.fork_rng(devices=[]):
            if readout != "mean":
                self.readout = PartTokenReadout(selection.part_of_joint, channels[-1], configuration["part_token_dimension"],
                                                self.output_dimension, readout)
                self.projection = None
            if configuration.get("hand_shape_branch"):
                self.hand_shape_columns = slice(*ranges["hand_shape"])
                self.hand_shape_validity = slice(*ranges["hand_shape_validity"])
                width = (self.hand_shape_columns.stop - self.hand_shape_columns.start) // 2
                self.hand_shape = HandShapeBranch(width, configuration["hand_shape_dimension"], self.output_dimension,
                                                  configuration["hand_shape_dropout"])

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor,
                indices: torch.Tensor | None = None) -> torch.Tensor:
        valid = (features[..., self.validity] > 0.5) & ~padding_mask.unsqueeze(-1)
        joints = features[..., self.coordinates].unflatten(-1, (-1, self.coordinate_dimensions))
        joints = joints.masked_fill(~valid.unsqueeze(-1), 0)
        # Neither the topology nor the validity mask changes across blocks.
        degree = (valid.to(self.adjacency.dtype) @ self.adjacency.T).clamp_min(1)
        count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
        for block in self.blocks:
            joints = block(joints, valid, self.adjacency, degree, count, indices)
        if self.attention is not None:
            joints = self.attention(joints, valid, count)
        keep_parts = None
        if self.training and self.part_dropout > 0:
            keep_parts = torch.rand(features.size(0), PART_COUNT, device=features.device) >= self.part_dropout
            keep_parts[:, 0] = True   # the body token is never dropped
        if self.readout is None:
            encoded = self.projection(joints.sum(dim=-2) / count)
        else:
            encoded = self.readout(joints, valid, keep_parts)
        if self.hand_shape is not None:
            present = (features[..., self.hand_shape_validity] > 0.5) & ~padding_mask.unsqueeze(-1)
            if keep_parts is not None:
                present = present & keep_parts[:, None, 1:3]
            encoded = encoded + self.hand_shape(features[..., self.hand_shape_columns], present)
        return encoded.masked_fill(~valid.any(dim=-1, keepdim=True), 0)
