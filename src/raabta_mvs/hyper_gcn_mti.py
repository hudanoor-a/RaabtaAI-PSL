"""Frame-wise adaptive hypergraph convolution and joint-wise Cycle-FC for pose CSLR."""

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from raabta_mvs.feature_extraction import HYPER_GCN_SCHEMAS, JOINT_CHANNELS, build_feature_schema
from raabta_mvs.graph_encoder import build_compact_adjacency
from raabta_mvs.landmark_schema import PART_NAMES

HYPER_GCN_MTI = "hyper_gcn_mti"
EDGE_CENTER_TOPK = "edge_center_topk_v1"
VERTEX_TOPK = "vertex_topk_v2"
INCIDENCE_MODES = (EDGE_CENTER_TOPK, VERTEX_TOPK)
WIDTH = 64
HEADS = 4
VIRTUAL_JOINTS = 4
NEIGHBORS = 5
SPATIAL_DEPTH = 2
TEMPORAL_DEPTH = 2
CYCLE_WIDTHS = (1, 3, 5)
FUSION_WIDTH = 128
BLOCK_DROPOUT = 0.10
# Cap the number of dense spatial graphs retained by each layer for backward.
SPATIAL_CHECKPOINT_FRAME_THRESHOLD = 2048
OBSERVED_CHANNEL = JOINT_CHANNELS.index("observed")
USABLE_CHANNEL = JOINT_CHANNELS.index("usable")


def architecture_description(incidence_mode: str) -> dict:
    return {"joint_embedding_dimension": WIDTH, "spatial_blocks": SPATIAL_DEPTH, "heads": HEADS,
            "virtual_joints": VIRTUAL_JOINTS, "nearest_neighbors": NEIGHBORS, "topology": "compact_89_v1",
            "incidence": incidence_mode,
            "temporal_blocks": TEMPORAL_DEPTH, "cycle_widths": list(CYCLE_WIDTHS),
            "fusion_dimension": FUSION_WIDTH, "region_order": list(PART_NAMES), "block_dropout": BLOCK_DROPOUT}


def nearest_memberships(relations: torch.Tensor, eligible: torch.Tensor, self_edges: torch.Tensor,
                        neighbors: int) -> torch.Tensor:
    """Per-vertex soft assignments to eligible edge centers, including the vertex itself."""
    squared_norm = relations.square().sum(dim=-1, keepdim=True)
    distance_squared = squared_norm + squared_norm.transpose(-1, -2) - 2 * (relations @ relations.transpose(-1, -2))
    vertex_count = distance_squared.size(-1)
    count = min(neighbors, vertex_count)
    # Top-k indices are discrete. Retain gradients only for selected distances.
    with torch.no_grad():
        scores = -(distance_squared.clamp_min(1e-8).sqrt())
        scores = scores.masked_fill(self_edges, 0).masked_fill(~eligible[:, None, None, :], -torch.inf)
        scores, indices = scores.topk(count, dim=-1)
        valid_links = torch.isfinite(scores) & eligible[:, None, :, None]
    selected = distance_squared.gather(-1, indices).clamp_min(1e-8).sqrt().neg()
    diagonal = torch.arange(vertex_count, device=indices.device).view(-1, 1)
    selected = selected.masked_fill(indices == diagonal, 0)
    weights = selected.masked_fill(~valid_links, torch.finfo(selected.dtype).min).softmax(dim=-1)
    return torch.zeros_like(distance_squared).scatter(-1, indices, weights.masked_fill(~valid_links, 0))


def mean_hypergraph_messages(incidence: torch.Tensor, values: torch.Tensor,
                             matmul_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Apply Dv^-1 H De^-1 H^T. Keep the degree and normalization arithmetic in FP32 under AMP."""
    edge_degree = incidence.sum(dim=-2).unsqueeze(-1).clamp_min(1e-8)
    vertex_degree = incidence.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    if matmul_dtype is None:
        edge_values = (incidence.transpose(-1, -2) @ values) / edge_degree
        return (incidence @ edge_values) / vertex_degree

    # Normalize before casting so vertices with small degrees do not lose their incident weights.
    to_edge = (incidence.transpose(-1, -2) / edge_degree).to(matmul_dtype)
    to_vertex = (incidence / vertex_degree).to(matmul_dtype)
    return (to_vertex @ (to_edge @ values.to(matmul_dtype))).float()


class HyperGCNBlock(nn.Module):
    def __init__(self, adjacency: torch.Tensor, incidence_mode: str):
        super().__init__()
        self.incidence_mode = incidence_mode
        self.virtual = nn.Parameter(torch.empty(VIRTUAL_JOINTS, WIDTH))
        nn.init.normal_(self.virtual, std=0.02)
        self.relations = nn.Linear(WIDTH, WIDTH)
        self.values = nn.Linear(WIDTH, WIDTH)
        self.mixing = nn.Parameter(torch.zeros(HEADS, 1, 1))
        self.project = nn.Linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.dropout = nn.Dropout(BLOCK_DROPOUT)
        topology = torch.eye(adjacency.size(0) + VIRTUAL_JOINTS)
        topology[:adjacency.size(0), :adjacency.size(0)] = adjacency
        self.register_buffer("topology", topology, persistent=False)
        self.register_buffer("self_edges", torch.eye(topology.size(0), dtype=torch.bool), persistent=False)

    def forward(self, joints: torch.Tensor, usable: torch.Tensor) -> torch.Tensor:
        """Process independent frames shaped [frames, joints, channels]."""
        virtual = self.virtual.to(joints.dtype).expand(joints.size(0), -1, -1)
        nodes = torch.cat((joints, virtual), dim=1)
        eligible = torch.cat((usable, usable.any(dim=-1, keepdim=True).expand(-1, VIRTUAL_JOINTS)), dim=1)
        relations = self.relations(nodes).unflatten(-1, (HEADS, -1)).transpose(1, 2)
        values = self.values(nodes).unflatten(-1, (HEADS, -1)).transpose(1, 2)
        values = values.masked_fill(~eligible[:, None, :, None], 0)

        matmul_dtype = (values.dtype if joints.is_cuda and torch.is_autocast_enabled()
                        and self.incidence_mode == VERTEX_TOPK else None)
        with torch.autocast(device_type=joints.device.type, enabled=False):
            membership = nearest_memberships(relations.float(), eligible, self.self_edges, NEIGHBORS)
            if self.incidence_mode == EDGE_CENTER_TOPK:
                # Preserve the original operation order so earlier checkpoints reproduce their outputs.
                edge_values = membership @ values.float()
                incidence = membership.transpose(-1, -2)
                adaptive = (incidence @ edge_values) / incidence.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            else:
                adaptive = mean_hypergraph_messages(membership, values.float(), matmul_dtype)
            degree = eligible.float() @ self.topology.T
            if matmul_dtype is None:
                physical_sum = self.topology @ values.float()
            else:
                physical_sum = (self.topology.to(matmul_dtype) @ values).float()
            physical = physical_sum / degree[:, None, :, None].clamp_min(1)
            mixing = self.mixing.sigmoid()
            combined = (1 - mixing) * physical + mixing * adaptive

        message = combined.transpose(1, 2).flatten(-2)[:, :joints.size(1)].to(joints.dtype)
        return self.norm(joints + self.dropout(self.project(message))).masked_fill(~usable[..., None], 0)


class CycleFC(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.project = nn.Linear(WIDTH, WIDTH)
        self.width = width

    def shifted_projection(self, masked_joints: torch.Tensor) -> torch.Tensor:
        if self.width == 1:
            return self.project(masked_joints)
        time, channels = masked_joints.size(1), masked_joints.size(-1)
        radius = self.width // 2
        # Channels grouped by c mod K get the same zero-padded shift.
        padded = functional.pad(masked_joints, (0, -channels % self.width, 0, 0, radius, radius))
        groups = padded.unflatten(-1, (-1, self.width))
        shifted = torch.stack([groups[:, offset:offset + time, ..., offset] for offset in range(self.width)], dim=-1)
        return self.project(shifted.flatten(-2)[..., :channels])

    def forward(self, joints: torch.Tensor, usable: torch.Tensor) -> torch.Tensor:
        return self.shifted_projection(joints.masked_fill(~usable[..., None], 0))


class MTIBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(CycleFC(width) for width in CYCLE_WIDTHS)
        self.dropout = nn.Dropout(BLOCK_DROPOUT)
        self.norm = nn.LayerNorm(WIDTH)
        self.radius = max(CYCLE_WIDTHS) // 2
        channels = torch.arange(WIDTH)
        offsets = torch.arange(-self.radius, self.radius + 1)
        self.register_buffer("cycle_masks", torch.stack([
            (channels[:, None] % width - width // 2 == offsets) for width in CYCLE_WIDTHS
        ]), persistent=False)

    def fused_projection(self, masked_joints: torch.Tensor) -> torch.Tensor:
        # Each channel of a branch contributes at exactly one temporal kernel offset.
        weight = sum(branch.project.weight.unsqueeze(-1) * mask for branch, mask in zip(self.branches, self.cycle_masks))
        bias = sum(branch.project.bias for branch in self.branches)
        batch, time, count, channels = masked_joints.shape
        inputs = masked_joints.permute(0, 2, 3, 1).reshape(batch * count, channels, time)
        motion = functional.conv1d(inputs, weight, bias, padding=self.radius)
        return motion.unflatten(0, (batch, count)).permute(0, 3, 1, 2)

    def forward(self, joints: torch.Tensor, usable: torch.Tensor) -> torch.Tensor:
        masked_joints = joints.masked_fill(~usable[..., None], 0)
        if joints.is_cuda and torch.is_autocast_enabled():
            motion = self.fused_projection(masked_joints)
        else:
            motion = sum(branch.shifted_projection(masked_joints) for branch in self.branches)
        return self.norm(joints + self.dropout(motion)).masked_fill(~usable[..., None], 0)


class HyperGCNMTIEncoder(nn.Module):
    output_dimension = FUSION_WIDTH

    def __init__(self, input_dimension: int, description: dict | None, frame_chunk_size: int, incidence_mode: str):
        super().__init__()
        if not description or description.get("name") not in HYPER_GCN_SCHEMAS:
            raise ValueError(f"{HYPER_GCN_MTI} requires a structured 89-joint feature schema")
        schema = build_feature_schema(description["name"])
        if description["identity"] != schema.identity or input_dimension != schema.dimension:
            raise ValueError(f"{HYPER_GCN_MTI} requires {schema.name}")
        if type(frame_chunk_size) is not int or frame_chunk_size < 1:
            raise ValueError("model.hyper_gcn_frame_chunk_size must be a positive integer")
        if incidence_mode not in INCIDENCE_MODES:
            raise ValueError(f"model.hyper_gcn_incidence must be one of {INCIDENCE_MODES}")
        self.frame_chunk_size = frame_chunk_size
        selection = schema.selection
        self.joint_ids = nn.Parameter(torch.empty(selection.joint_count, WIDTH))
        nn.init.normal_(self.joint_ids, std=0.02)
        self.embed = nn.Linear(len(JOINT_CHANNELS), WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        adjacency = build_compact_adjacency(selection)
        self.spatial = nn.ModuleList(HyperGCNBlock(adjacency, incidence_mode) for _ in range(SPATIAL_DEPTH))
        self.temporal = nn.ModuleList(MTIBlock() for _ in range(TEMPORAL_DEPTH))
        self.region_sizes = [len(selection.positions_of_part(part)) for part in PART_NAMES]
        self.fuse = nn.Sequential(nn.Linear(len(PART_NAMES) * (WIDTH + 1), self.output_dimension),
                                  nn.LayerNorm(self.output_dimension), nn.GELU())

    def compute_output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return lengths

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, _ = features.shape
        features = features.unflatten(-1, (-1, len(JOINT_CHANNELS)))
        usable = features[..., USABLE_CHANNEL].bool() & (torch.arange(time, device=features.device) < lengths[:, None])[..., None]
        mask = usable[..., None]
        embedded = self.embed(features.masked_fill(~mask, 0))
        joints = self.norm(embedded + self.joint_ids.to(embedded.dtype)).masked_fill(~mask, 0)
        frames, frame_masks = joints.flatten(0, 1), usable.flatten(0, 1)
        recompute = torch.is_grad_enabled() and frames.size(0) > SPATIAL_CHECKPOINT_FRAME_THRESHOLD
        for block in self.spatial:
            chunks = zip(frames.split(self.frame_chunk_size), frame_masks.split(self.frame_chunk_size))
            frames = torch.cat([checkpoint(block, x, m, use_reentrant=False) if recompute else block(x, m)
                                for x, m in chunks])
        joints = frames.unflatten(0, (batch, time))
        for block in self.temporal:
            joints = block(joints, usable)
        counts = [m.sum(dim=-1, keepdim=True) for m in usable.split(self.region_sizes, dim=-1)]
        pools = [region.sum(dim=-2) / count.clamp_min(1)
                 for region, count in zip(joints.split(self.region_sizes, dim=-2), counts)]
        availability = torch.cat(counts, dim=-1) > 0
        fused = self.fuse(torch.cat([*pools, availability.to(joints.dtype)], dim=-1))
        if hasattr(self, "hand_branch"):
            fused = fused + self.hand_branch(features, usable, self.region_sizes)
        observed = features[..., OBSERVED_CHANNEL].bool() & usable
        return fused.masked_fill(~observed.any(dim=-1, keepdim=True), 0), lengths
