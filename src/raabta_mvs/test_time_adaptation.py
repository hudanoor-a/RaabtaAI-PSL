"""Per-signer test-time adaptation from sentence-bank pseudo-labels. TRANSDUCTIVE: an opt-in, separate number.

Pipeline position: after a fold has trained and best.pt was scored the normal way (evaluation.py). Driven by
scripts/evaluate_test_time_adaptation.py, which writes its results to a separate `transductive/` folder. The normal
(inductive) number is never changed by this module.

For ONE unseen signer, with that signer's clips and no labels:
  1. score every clip with the frozen model (greedy glosses, CTC log-likelihood of every bank sentence)
  2. keep the clips whose best bank sentence beats the second best (a different gloss sequence) by at least
     `minimum_margin` (CTC log-likelihood units, the same margin as sentence_matching.match_sentence); clips the
     normal rejection rules would refuse (quality tier C, unreliable normalisation) are never used
  3. use the best sentence's glosses as the CTC target of those clips (a pseudo-label)
  4. fine-tune a few parameters for `steps` Adam steps on mini-batches of those clips
       temporal_norm       the LayerNorm gains and biases after the graph encoder (temporal blocks, BiLSTM output)
       temporal_norm_head  the same plus the output layer (gloss classifier)
       norm                every LayerNorm gain and bias, graph encoder and hand-shape branch included
       norm_head           the same plus the output layer
     Dropout stays off (eval mode): the update is deterministic for a fixed seed and only the chosen numbers move.
     When no chosen number sits in the graph (spatial) encoder, its output is computed once per clip and the
     update and the new scores run on the part after it (model.forward_from_spatial): same numbers, many times
     cheaper on a CPU, because the graph encoder is most of the work.
  5. score every clip of the signer again with the adapted model
  6. restore the original weights exactly, before the next signer

Reference glosses are never read here. The caller measures WER afterwards. Every setting (margin, steps, learning
rate, parameter group) must be chosen on validation signers only, then frozen and run once on test signers.

Why these parameters: the gap between signers is mostly a shift of feature statistics (body proportions, hand
size, tempo, how much a hand is lost). LayerNorm gains and biases rescale and shift every channel, which is the
classic way to absorb such a shift (Tent, Wang et al. 2021), with too few numbers to memorise wrong pseudo-labels.
The output layer is the cheapest extra step (gloss biases, for example glosses this signer drops) but it is also
where wrong pseudo-labels are learned fastest, so it is a tuned option. The graph-encoder norms sit closest to the
signer's body and hands but need the full backward pass, so they are in the grid at fewer points.
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from raabta_mvs.batch_collation import collate_batch
from raabta_mvs.ctc_decoding import count_required_ctc_frames, greedy_decode
from raabta_mvs.training import compute_ctc_loss

PARAMETER_GROUPS = ("temporal_norm", "temporal_norm_head", "norm", "norm_head")


@dataclass(frozen=True)
class AdaptationSettings:
    minimum_margin: float = 20.0      # top-two bank margin a clip needs to become a pseudo-label
    steps: int = 30                   # Adam updates per signer
    learning_rate: float = 1e-3
    parameters: str = "temporal_norm"   # one of PARAMETER_GROUPS
    batch_size: int = 16
    gradient_clip_norm: float = 1.0
    seed: int = 0

    def __post_init__(self):
        if self.parameters not in PARAMETER_GROUPS:
            raise ValueError(f"parameters must be one of {PARAMETER_GROUPS}, not {self.parameters!r}")
        if self.steps < 0 or self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("steps >= 0, batch_size >= 1 and learning_rate > 0 are required")

    @property
    def name(self) -> str:
        return f"margin{self.minimum_margin:g}_steps{self.steps}_lr{self.learning_rate:g}_{self.parameters}"

    def describe(self) -> dict:
        return dict(asdict(self), name=self.name)

    @classmethod
    def from_description(cls, values: dict) -> "AdaptationSettings":
        return cls(**{key: values[key] for key in cls.__dataclass_fields__ if key in values})


def build_default_grid() -> list[AdaptationSettings]:
    """The validation grid, mildest first (ties in the choice go to the earlier, milder setting). The cheap groups
    (graph encoder frozen) get the full grid; the full-depth groups get the middle point only (CPU cost)."""
    grid = []
    for parameters in ("temporal_norm", "temporal_norm_head"):
        for steps, learning_rate in ((20, 1e-3), (60, 1e-3), (60, 3e-3)):
            for margin in (40.0, 20.0, 10.0):
                grid.append(AdaptationSettings(minimum_margin=margin, steps=steps, learning_rate=learning_rate, parameters=parameters))
    for parameters in ("norm", "norm_head"):
        grid.append(AdaptationSettings(minimum_margin=20.0, steps=30, learning_rate=1e-3, parameters=parameters))
    return grid


@dataclass
class SignerClip:
    """One clip of the signer: standardised features [T, D] (None = failed input, always an empty hypothesis) and
    whether the normal rejection rules would accept its input (tier, normalisation). No reference labels."""
    clip_id: str
    features: np.ndarray | None
    usable_for_pseudo_label: bool = True


def select_adaptation_parameters(model: nn.Module, group: str) -> list[tuple[str, nn.Parameter]]:
    if group not in PARAMETER_GROUPS:
        raise ValueError(f"unknown parameter group {group!r}; known: {PARAMETER_GROUPS}")
    chosen = {}
    spatial = {id(module) for module in model.encoder.spatial_encoder.modules()}
    for module_name, module in model.named_modules():
        if isinstance(module, nn.LayerNorm) and (group in ("norm", "norm_head") or id(module) not in spatial):
            for name, parameter in module.named_parameters(recurse=False):
                chosen[f"{module_name}.{name}"] = parameter
    if group.endswith("_head"):
        for name, parameter in model.classifier.named_parameters():
            chosen[f"classifier.{name}"] = parameter
    return sorted(chosen.items())


def touches_spatial_encoder(model: nn.Module, group: str) -> bool:
    spatial = {id(parameter) for parameter in model.encoder.spatial_encoder.parameters()}
    return any(id(parameter) in spatial for _, parameter in select_adaptation_parameters(model, group))


def embed_clips(model: nn.Module, clips: list[SignerClip], device: torch.device, batch_size: int = 16) -> list[SignerClip]:
    """The same clips with the graph encoder's output [T, C] in place of the features (frozen part, computed once)."""
    model.eval()
    embedded = [SignerClip(clip.clip_id, None, clip.usable_for_pseudo_label) for clip in clips]
    with torch.no_grad():
        for indices in length_batches(clips, batch_size):
            batch = make_batch(clips, indices)
            encoded = model.encode_spatial(batch["features"].to(device), batch["input_lengths"]).float().cpu().numpy()
            for position, index in enumerate(indices):
                embedded[index].features = encoded[position, :clips[index].features.shape[0]].copy()
    return embedded


def run_model(model: nn.Module, batch: dict, device: torch.device, from_spatial: bool):
    forward = model.forward_from_spatial if from_spatial else model
    return forward(batch["features"].to(device), batch["input_lengths"])


def length_batches(clips: list[SignerClip], batch_size: int) -> list[list[int]]:
    """Indices of the clips with features, sorted by length and cut into batches (less padding on the CPU)."""
    ready = sorted((index for index, clip in enumerate(clips) if clip.features is not None), key=lambda index: clips[index].features.shape[0])
    return [ready[start:start + batch_size] for start in range(0, len(ready), batch_size)]


def make_batch(clips: list[SignerClip], indices: list[int], targets: list[list[int]] | None = None) -> dict:
    samples = [{"features": clips[index].features, "targets": (targets[position] if targets else []), "clip_id": clips[index].clip_id,
                "signer_id": None, "sentence_id": None, "reference_gloss_sequence": [], "reference_urdu_text": "", "quality_metadata": {}}
               for position, index in enumerate(indices)]
    return collate_batch(samples)


def score_clips(model: nn.Module, clips: list[SignerClip], bank, device: torch.device, batch_size: int = 16,
                length_normalization: str = "none", from_spatial: bool = False) -> list[dict]:
    """Per clip: greedy gloss ids, the best bank sentence and its glosses, the top-two margin. Batched, no gradients.
    from_spatial: the clips hold embed_clips output, not features."""
    model.eval()
    results: list[dict] = [{"failed_input": True, "greedy_token_ids": [], "best_sentence_id": None, "best_gloss_sequence": None,
                            "margin": None, "output_length": 0} for _ in clips]
    with torch.no_grad():
        for indices in length_batches(clips, batch_size):
            log_probabilities, output_lengths = run_model(model, make_batch(clips, indices), device, from_spatial)
            log_probabilities, output_lengths = log_probabilities.float().cpu(), output_lengths.cpu()
            greedy = greedy_decode(log_probabilities, output_lengths)
            rankings = bank.score_batch(log_probabilities, output_lengths.tolist(), length_normalization)
            for position, index in enumerate(indices):
                results[index] = dict(failed_input=False, greedy_token_ids=greedy[position], output_length=int(output_lengths[position]),
                                      **describe_ranking(rankings[position]))
    return results


def describe_ranking(ranked: list[dict]) -> dict:
    """Best sentence and the margin to the best sentence with a DIFFERENT gloss sequence (as match_sentence)."""
    best = ranked[0] if ranked else None
    if best is None or not math.isfinite(best["log_probability"]):
        return {"best_sentence_id": None, "best_gloss_sequence": None, "margin": None}
    second = next((item for item in ranked[1:] if tuple(item["gloss_sequence"]) != tuple(best["gloss_sequence"])), None)
    margin = best["ranking_score"] - second["ranking_score"] if second and math.isfinite(second["ranking_score"]) else math.inf
    return {"best_sentence_id": best["sentence_id"], "best_gloss_sequence": list(best["gloss_sequence"]), "margin": float(margin)}


def choose_pseudo_labels(clips: list[SignerClip], scored: list[dict], vocabulary, minimum_margin: float) -> list[tuple[int, list[int]]]:
    """(clip index, CTC target token ids) for every confident clip whose target fits its output length."""
    chosen = []
    for index, (clip, result) in enumerate(zip(clips, scored)):
        if result["failed_input"] or not clip.usable_for_pseudo_label or result["margin"] is None or result["margin"] < minimum_margin:
            continue
        target = vocabulary.encode(result["best_gloss_sequence"])
        if target and result["output_length"] >= count_required_ctc_frames(target):
            chosen.append((index, target))
    return chosen


def adapt_model(model: nn.Module, clips: list[SignerClip], pseudo_labels: list[tuple[int, list[int]]], settings: AdaptationSettings,
                device: torch.device, from_spatial: bool = False) -> dict:
    """In-place update of the chosen parameters only. The caller restores the weights (adapt_and_rescore_signer)."""
    named = select_adaptation_parameters(model, settings.parameters)
    if not pseudo_labels or settings.steps == 0:
        return {"updates": 0, "trainable_parameters": int(sum(p.numel() for _, p in named)), "losses": []}
    flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    chosen = {id(parameter) for _, parameter in named}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in chosen)
    optimizer = torch.optim.Adam([parameter for _, parameter in named], lr=settings.learning_rate)
    generator = np.random.default_rng(settings.seed)
    order, cursor, losses = [], 0, []
    model.eval()   # dropout off; LayerNorm has no running statistics, so eval mode changes nothing else
    # cuDNN refuses the LSTM backward pass in eval mode; the plain kernels give the same numbers.
    flags_context = torch.backends.cudnn.flags(enabled=False) if device.type == "cuda" else nullcontext()
    try:
        with flags_context:
            for _ in range(settings.steps):
                if cursor + settings.batch_size > len(order) or not order:
                    order, cursor = list(generator.permutation(len(pseudo_labels))), 0
                picked = [pseudo_labels[int(position)] for position in order[cursor:cursor + settings.batch_size]]
                cursor += settings.batch_size
                batch = make_batch(clips, [index for index, _ in picked], [target for _, target in picked])
                log_probabilities, output_lengths = run_model(model, batch, device, from_spatial)
                loss, valid, _ = compute_ctc_loss(log_probabilities, output_lengths, batch)
                if loss is None or not torch.isfinite(loss):
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([parameter for _, parameter in named], settings.gradient_clip_norm)
                optimizer.step()
                losses.append(round(float(loss.detach()), 5))
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(flags[name])
    return {"updates": len(losses), "trainable_parameters": int(sum(p.numel() for _, p in named)), "losses": losses}


def adapt_and_rescore_signer(model: nn.Module, clips: list[SignerClip], bank, vocabulary, settings: AdaptationSettings,
                             device: torch.device | str = "cpu", before: list[dict] | None = None, batch_size: int = 16,
                             length_normalization: str = "none", embedded: list[SignerClip] | None = None) -> dict:
    """The whole per-signer step. `before` (the frozen model's scores of these clips) and `embedded` (embed_clips of
    these clips) may be passed in to share them between settings. The model's weights are restored exactly before
    returning, also after an error."""
    device = torch.device(device)
    original = {key: value.detach().clone() for key, value in model.state_dict().items()}
    wall_started, cpu_started = time.perf_counter(), time.process_time()
    from_spatial = not touches_spatial_encoder(model, settings.parameters)
    try:
        if from_spatial and embedded is None:
            embedded = embed_clips(model, clips, device, batch_size)
        working = embedded if from_spatial else clips
        if before is None:
            before = score_clips(model, working, bank, device, batch_size, length_normalization, from_spatial)
        pseudo_labels = choose_pseudo_labels(clips, before, vocabulary, settings.minimum_margin)
        adapt_started = time.process_time()
        adaptation = adapt_model(model, working, pseudo_labels, settings, device, from_spatial)
        adaptation["cpu_seconds"] = round(time.process_time() - adapt_started, 2)
        adaptation["graph_encoder_frozen_and_cached"] = from_spatial
        after = score_clips(model, working, bank, device, batch_size, length_normalization, from_spatial) if adaptation["updates"] else before
    finally:
        model.load_state_dict(original)
        model.eval()
    return {"settings": settings.describe(), "before": before, "after": after,
            "pseudo_labels": [{"clip_id": clips[index].clip_id, "sentence_id": before[index]["best_sentence_id"]} for index, _ in pseudo_labels],
            "adaptation": adaptation, "wall_seconds": round(time.perf_counter() - wall_started, 2),
            "cpu_seconds": round(time.process_time() - cpu_started, 2)}


def state_fingerprint(model: nn.Module) -> float:
    """A cheap number that changes when any weight changes (tests and the reset check)."""
    return float(sum(value.double().abs().sum() + value.double().sum() for value in model.state_dict().values() if value.is_floating_point()))
