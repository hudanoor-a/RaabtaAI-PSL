"""B2 shared per-hand shape encoder and two-phase fine-tuning."""
import torch
from torch import nn

from raabta_mvs.feature_extraction import JOINT_CHANNELS
from raabta_mvs.landmark_schema import PART_NAMES
from raabta_mvs.training import TrainingPhase


class ResidualHands(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(63, 128), nn.LayerNorm(128), nn.GELU(),
                                    nn.Dropout(0.15), nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())
        self.project = nn.Linear(128, 128, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, features, usable, sizes):
        parts = features.split(sizes, dim=2)
        masks = usable.split(sizes, dim=2)
        embeddings = []
        for name in ("left_hand", "right_hand"):
            i = PART_NAMES.index(name)
            hand = parts[i]
            valid = masks[i] & hand[..., JOINT_CHANNELS.index("relative_valid")].bool()
            xy = hand[..., 2:4].masked_fill(~valid[..., None], 0)
            inputs = torch.cat((xy.flatten(-2), valid.to(xy.dtype)), dim=-1)
            embeddings.append(self.shared(inputs).masked_fill(~valid.any(-1, keepdim=True), 0))
        return self.project(torch.cat(embeddings, dim=-1))


def phases(training):
    common = (training["weight_decay"], training["gradient_clip_norm"], training["scheduler_patience"], None)
    return [TrainingPhase("hand_warmup", 5, None, 3e-4, *common),
            TrainingPhase("hand_finetune", 15, 1e-5, 1e-5, *common)]
