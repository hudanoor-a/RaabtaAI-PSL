"""Packed MVS-Core clips with batched augmentation on the model's device.

Schemas: mvs_core (271) and mvs_core_hand_shape (391: the hand-shape values are computed on the device from the
augmented positions, the same formulas as feature_extraction.compute_hand_shape, in FP64).

Draw parameters on the host with each clip's original NumPy stream. This includes
noise, since drawing it on another stream would change all later decisions.
Positions stay in FP32. Round to FP32 again after applying the transforms in FP64.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from raabta_mvs.batch_collation import collate_metadata
from raabta_mvs.data_augmentation import build_skeleton_tree, create_augmentation_generator
from raabta_mvs.dataset import sample_metadata
from raabta_mvs.feature_extraction import CORE_GROUPS, FINGER_BASE_AND_TIP, FINGER_CHAINS, HAND_SHAPE_GROUPS, HAND_SHAPE_WIDTH
from raabta_mvs.landmark_schema import HAND_MIDDLE_FINGER_MCP, HAND_WRIST


@dataclass
class Plan:
    frames: np.ndarray
    affine: tuple
    noise: np.ndarray | None
    keep: np.ndarray
    segments: np.ndarray
    factors: np.ndarray
    applied: list[str]


def draw_plan(n: int, minimum: int, settings: dict | None, rng: np.random.Generator, groups: np.ndarray) -> Plan:
    """Match augment_sequence in draw order, including the two distinct hand gap bounds."""
    applied = []
    scale, cosine, sine, dx, dy = 1., 1., 0., 0., 0.
    noise = None
    keep = np.ones((n, 4), dtype=bool)
    segments = keep.copy()
    factors = np.ones(len(groups))
    frames = np.arange(n)
    if settings and settings.get("enabled", True):
        if settings.get("horizontal_flip", {}).get("enabled"):
            raise ValueError("horizontal_flip is not implemented")
        cfg = settings["spatial_scale"]
        if rng.random() < cfg["probability"]:
            scale = rng.uniform(cfg["minimum"], cfg["maximum"])
            applied.append("spatial_scale")
        cfg = settings["rotation"]
        if rng.random() < cfg["probability"]:
            angle = np.deg2rad(rng.uniform(-1, 1) * cfg["maximum_degrees"])
            cosine, sine = np.cos(angle), np.sin(angle)
            applied.append("rotation")
        cfg = settings["spatial_translation"]
        if rng.random() < cfg["probability"]:
            limit = cfg["maximum_in_shoulder_widths"]
            dx, dy = rng.uniform(-limit, limit, size=2)
            applied.append("spatial_translation")
        cfg = settings["coordinate_noise"]
        if rng.random() < cfg["probability"]:
            noise = rng.normal(0, cfg["standard_deviation_in_shoulder_widths"], size=(n, len(groups), 2))
            applied.append("coordinate_noise")
        if rng.random() < settings["face_modality_dropout"]["probability"]:
            keep[:, 3] = False
            applied.append("face_modality_dropout")
        cfg = settings["short_hand_dropout"]
        if rng.random() < cfg["probability"] and n > 2:
            hand = 1 + rng.integers(0, 2)
            length = rng.integers(1, cfg["maximum_gap_in_frames"] + 1)
            start = rng.integers(0, max(1, n - length))
            keep[start:start + length, hand] = False
            applied.append("short_hand_dropout")
        cfg = settings.get("bone_length_jitter") or {}
        if cfg.get("probability", 0) > 0 and rng.random() < cfg["probability"]:
            limit = cfg["part_scale_maximum"]
            part = np.r_[1., rng.uniform(1 - limit, 1 + limit, size=3)]
            factors = part[groups] * np.exp(rng.normal(0, cfg["per_bone_standard_deviation"], size=len(groups)))
            factors[groups == 0] = 1.
            applied.append("bone_length_jitter")
        cfg = settings.get("hand_segment_dropout") or {}
        if cfg.get("probability", 0) > 0 and rng.random() < cfg["probability"] and n > 2:
            share = cfg.get("left_hand_share")

            def pick():
                return 1 + rng.integers(0, 2) if share is None else (1 if rng.random() < share else 2)

            if rng.random() < cfg["whole_clip_probability"]:
                segments[:, pick()] = False
            else:
                longest = max(1, int(cfg["maximum_segment_fraction"] * n))
                for _ in range(rng.integers(1, cfg["maximum_segments"] + 1)):
                    length = rng.integers(1, longest + 1)
                    hand = pick()
                    start = rng.integers(0, max(1, n - length + 1))
                    segments[start:start + length, hand] = False
            applied.append("hand_segment_dropout")
        cfg = settings["temporal_speed"]
        if rng.random() < cfg["probability"]:
            if cfg.get("distribution", "uniform") == "log_uniform":
                speed = np.exp(rng.uniform(np.log(cfg["minimum"]), np.log(cfg["maximum"])))
            elif cfg.get("distribution", "uniform") == "uniform":
                speed = rng.uniform(cfg["minimum"], cfg["maximum"])
            else:
                raise ValueError("temporal_speed.distribution must be uniform or log_uniform")
            length = round(n / float(speed))
            if cfg.get("maximum_output_frames"):
                length = min(length, max(int(cfg["maximum_output_frames"]), n))
            if length >= max(minimum, 1):
                frames = np.rint(np.linspace(0, n - 1, length)).astype(int)
                applied.append("temporal_speed")
    return Plan(frames, (scale, cosine, sine, dx, dy), noise, keep, segments, factors - 1., applied)


class DeviceBatches:
    """Store each source frame once. Gather repeated frames with identical masks and noise."""

    def __init__(self, dataset, sampler, device):
        if (dataset.schema.groups not in (CORE_GROUPS, CORE_GROUPS + HAND_SHAPE_GROUPS) or dataset.schema.coordinate_dimensions != 2
                or dataset.schema.joint_selection != "compact_89_landmarks" or dataset.schema.center_hand_paths):
            raise ValueError("data.device_batches requires the compact MVS-Core XY features (optionally with hand shape)")
        self.hand_shape = dataset.schema.groups == CORE_GROUPS + HAND_SHAPE_GROUPS
        # Refuse new transforms until the device path and parity test cover them.
        supported = {"enabled", "horizontal_flip", "spatial_scale", "rotation", "spatial_translation",
                     "coordinate_noise", "face_modality_dropout", "short_hand_dropout", "bone_length_jitter",
                     "hand_segment_dropout", "temporal_speed"}
        unsupported = [k for k, v in (dataset.augmentation or {}).items() if k not in supported
                       and (not isinstance(v, dict) or v.get("enabled", v.get("probability", True)))]
        if unsupported:
            raise ValueError(f"Turn off data.device_batches for these augmentations: {unsupported}")
        self.dataset, self.sampler, self.device = dataset, sampler, device
        self.lengths = dataset.lengths()
        self.offsets = np.cumsum([0, *self.lengths])
        positions = np.empty((self.offsets[-1], 89, 2), np.float32)
        masks = np.empty((self.offsets[-1], 93), bool)
        self.samples, self.minimum = [], []
        for i in range(len(dataset)):
            entry, seq, targets = dataset.prepared_sample(i)
            span = slice(self.offsets[i], self.offsets[i + 1])
            positions[span] = seq.positions
            masks[span, :89] = seq.joint_mask
            masks[span, 89:] = seq.part_mask
            self.samples.append(sample_metadata(entry, seq, targets, []))
            self.minimum.append(dataset.minimum_input_frames(targets) if dataset.minimum_input_frames and targets else 1)
        self.positions, self.masks = self.tensor(positions), self.tensor(masks)
        self.parts = self.tensor(dataset.part_of_joint)
        self.hands = [self.tensor(np.asarray(positions, dtype=np.int64)) for positions in dataset.schema.hand_positions()]
        order, parent, self.groups = build_skeleton_tree(dataset.part_of_joint, dataset.schema.selection.bone_edges)
        self.parents = self.tensor(np.maximum(parent, 0))
        # Each joint inherits the displacements along its path, even across missing links.
        paths = np.eye(len(parent))
        for joint in order:
            if parent[joint] >= 0:
                paths[joint] += paths[parent[joint]]
        self.paths = self.tensor(paths)
        standardizer = dataset.standardizer
        self.normalize = standardizer is not None and standardizer.enabled
        if self.normalize:
            if not standardizer.fitted:
                raise RuntimeError("FeatureStandardizer.apply before fitting on training data.")
            self.mean = self.tensor(standardizer.mean[:178].reshape(89, 2))
            self.std = self.tensor(standardizer.standard_deviation[:178].reshape(89, 2))
            self.limit = standardizer.clipping_standard_deviations
            shape_columns = slice(271, 271 + 2 * HAND_SHAPE_WIDTH)
            self.shape_mean = self.tensor(standardizer.mean[shape_columns].astype(np.float64))
            self.shape_std = self.tensor(standardizer.standard_deviation[shape_columns].astype(np.float64))

    def tensor(self, values: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(values).to(self.device, non_blocking=True)

    def __len__(self) -> int:
        return len(self.sampler)

    def __iter__(self):
        plans = [draw_plan(n, self.minimum[i], self.dataset.augmentation,
                           create_augmentation_generator(self.dataset.seed, self.dataset.epoch, i), self.groups)
                 for i, n in enumerate(self.lengths)]
        for indices in self.sampler:
            yield self.batch(indices, [plans[i] for i in indices])

    def batch(self, indices: list[int], plans: list[Plan]) -> dict:
        lengths = torch.tensor([len(p.frames) for p in plans])
        shape = (len(indices), int(lengths.max()))
        padding = torch.arange(shape[1])[None, :] >= lengths[:, None]
        rows = np.zeros(shape, dtype=np.int64)
        for b, (i, plan) in enumerate(zip(indices, plans)):
            rows[b, :len(plan.frames)] = self.offsets[i] + plan.frames
        gather = self.tensor(rows.ravel())
        xy = self.positions.index_select(0, gather).view(*shape, 89, 2)
        masks = self.masks.index_select(0, gather).view(*shape, 93)
        valid, parts = masks.split((89, 4), dim=-1)
        if self.dataset.augmentation:
            xy, valid, parts = self.transform(xy, valid, parts, plans, shape)
        pad = padding.to(self.device, non_blocking=True).unsqueeze(-1)
        valid = valid & ~pad
        shape_features = self.hand_shape_features(xy, valid) if self.hand_shape else None
        if self.normalize:
            xy = ((xy - self.mean) / self.std).clamp(-self.limit, self.limit)
        xy = xy.masked_fill(~valid.unsqueeze(-1), 0.)
        features = torch.cat((xy.flatten(2), valid, parts & ~pad) + (shape_features or ()), dim=-1)
        samples = [dict(self.samples[i], quality_metadata=dict(self.samples[i]["quality_metadata"], augmentations=p.applied))
                   for i, p in zip(indices, plans)]
        return dict(features=features, input_lengths=lengths, padding_mask=padding, **collate_metadata(samples))

    def hand_shape_features(self, xy: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, 118) standardised hand-shape values and (B, T, 2) validity, as compute_hand_shape + FeatureStandardizer.
        The palm scale is each clip's median palm length over its frames with all 21 joints of that hand (numpy's median:
        the mean of the two middle values for an even count)."""
        values, flags = [], []
        for side, positions in enumerate(self.hands):
            hand = xy.index_select(2, positions).double()                       # (B, T, 21, 2)
            present = valid.index_select(2, positions).all(dim=-1)              # (B, T)
            palm = torch.linalg.vector_norm(hand[:, :, HAND_MIDDLE_FINGER_MCP] - hand[:, :, HAND_WRIST], dim=-1)
            ordered = palm.masked_fill(~present, float("inf")).sort(dim=1).values
            count = present.sum(dim=1)
            low, high = ((count - 1).clamp(min=0) // 2).unsqueeze(1), (count // 2).unsqueeze(1)
            scale = torch.where(count > 0, (ordered.gather(1, low) + ordered.gather(1, high)).squeeze(1) / 2, torch.zeros_like(palm[:, 0]))
            usable = scale > 1e-6
            local = (hand - hand[:, :, [HAND_WRIST]]) / torch.where(usable, scale, torch.ones_like(scale))[:, None, None, None]
            if side == 0:
                local = local * local.new_tensor([-1.0, 1.0])                     # mirror the left hand in its own frame
            bends = []
            for chain in FINGER_CHAINS:
                bones = local[:, :, list(chain[1:])] - local[:, :, list(chain[:-1])]
                bends.append(signed_angle(bones[:, :, :-1], bones[:, :, 1:]))
            directions = torch.stack([local[:, :, tip] - local[:, :, base] for base, tip in FINGER_BASE_AND_TIP], dim=2)
            spreads = signed_angle(directions[:, :, :-1], directions[:, :, 1:])
            row = torch.cat([local[:, :, 1:].flatten(2)] + bends + [spreads], dim=-1)
            keep = present & usable[:, None]
            values.append(row.masked_fill(~keep.unsqueeze(-1), 0.))
            flags.append(keep)
        shape, flags = torch.cat(values, dim=-1), torch.stack(flags, dim=-1)
        if self.normalize:
            column_valid = flags.repeat_interleave(HAND_SHAPE_WIDTH, dim=-1)
            shape = ((shape - self.shape_mean) / self.shape_std).clamp(-self.limit, self.limit).masked_fill(~column_valid, 0.)
        return shape.float(), flags

    def transform(self, xy, valid, parts, plans, shape):
        scale, c, s, dx, dy = self.tensor(np.array([p.affine for p in plans]))[:, None, None, :].unbind(-1)
        x, y = (xy.double() * scale.unsqueeze(-1)).unbind(-1)
        xy = torch.stack((x * c - y * s + dx, y * c + x * s + dy), dim=-1)
        keep = np.ones((*shape, 8), bool)
        noise = np.zeros((*shape, 89, 2)) if any(p.noise is not None for p in plans) else None
        for b, plan in enumerate(plans):
            frames = plan.frames
            keep[b, :len(frames), :4] = plan.keep[frames]
            keep[b, :len(frames), 4:] = plan.segments[frames]
            if plan.noise is not None:
                noise[b, :len(frames)] = plan.noise[frames]
        if noise is not None:
            xy += self.tensor(noise)
        short, long = self.tensor(keep).chunk(2, dim=-1)
        valid = valid & short.index_select(2, self.parts)
        if any("bone_length_jitter" in p.applied for p in plans):
            delta = self.tensor(np.stack([p.factors for p in plans]))[:, None, :, None]
            both = valid & valid.index_select(2, self.parents)
            bones = (xy - xy.index_select(2, self.parents)) * delta
            # Flatten B,T,XY into columns to share one path matrix across all frames.
            cols = bones.masked_fill(~both.unsqueeze(-1), 0).movedim(2, 0)
            xy += (self.paths @ cols.flatten(1)).view_as(cols).movedim(0, 2)
        return xy.float(), valid & long.index_select(2, self.parts), parts & short & long


def signed_angle(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """feature_extraction.signed_angle on tensors: signed angle from `first` to `second` (..., 2) in units of pi."""
    cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    return torch.atan2(cross, (first * second).sum(dim=-1)) / torch.pi
