"""CTC decoding and CTC sequence likelihoods.

Pipeline position: training (validation WER), evaluation, sentence matching and inference.

Greedy: argmax per VALID time step (actual output lengths, padding ignored) -> collapse consecutive repeats ->
remove blanks. Example: A A _ A B B _ -> A _ A B _ -> A A B (the two A separated by a blank are kept).

Prefix beam search: the standard CTC prefix search with separate blank-ending and non-blank-ending log
probabilities per prefix, in log space, with per-step token pruning (top-k). No language model.

Sequence likelihood: log P_CTC(target | frames) summed over all alignments, via torch CTC loss with
reduction='none' and zero_infinity=False (an impossible alignment gives -inf, never 0). A numpy forward
algorithm (`compute_ctc_log_likelihood_reference`) exists to test it.

Alignment feasibility: CTC needs output_length >= target_length + number of adjacent repeated labels.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as functional

from raabta_mvs.vocabulary import BLANK_INDEX


def count_required_ctc_frames(target: list[int] | tuple) -> int:
    """target length + adjacent repeats (each repeat needs a blank between)."""
    return len(target) + sum(1 for first, second in zip(target, target[1:]) if first == second)


def is_alignment_feasible(output_length: int, target: list[int] | tuple) -> bool:
    return int(output_length) >= count_required_ctc_frames(target)


def collapse_ctc_path(path) -> list[int]:
    collapsed, previous = [], None
    for token in path:
        token = int(token)
        if token != previous and token != BLANK_INDEX:
            collapsed.append(token)
        previous = token
    return collapsed


def greedy_decode(log_probabilities: torch.Tensor, output_lengths: torch.Tensor) -> list[list[int]]:
    """log_probabilities [T, B, C] -> token id sequences (blank removed)."""
    best = log_probabilities.argmax(dim=-1).transpose(0, 1).cpu().numpy()
    return [collapse_ctc_path(best[index, :int(length)]) for index, length in enumerate(output_lengths.cpu().tolist())]


def log_add(first: float, second: float) -> float:
    if first == -math.inf:
        return second
    if second == -math.inf:
        return first
    larger, smaller = max(first, second), min(first, second)
    return larger + math.log1p(math.exp(smaller - larger))


def prefix_beam_search(log_probabilities: np.ndarray, beam_width: int = 10, token_pruning_top_k: int = 20) -> list[tuple[tuple[int, ...], float]]:
    """log_probabilities [T, C] of ONE sequence (valid steps only) -> [(prefix, log probability)] best first."""
    beams = {(): (0.0, -math.inf)}   # prefix -> (log P ending in blank, log P ending in non-blank)
    for step in log_probabilities:
        candidates = np.argsort(step)[::-1][:token_pruning_top_k]
        updated: dict = {}

        def add(prefix, blank_value=-math.inf, nonblank_value=-math.inf):
            old_blank, old_nonblank = updated.get(prefix, (-math.inf, -math.inf))
            updated[prefix] = (log_add(old_blank, blank_value), log_add(old_nonblank, nonblank_value))

        for prefix, (blank, nonblank) in beams.items():
            total = log_add(blank, nonblank)
            for token in candidates:
                token = int(token)
                probability = float(step[token])
                if token == BLANK_INDEX:
                    add(prefix, blank_value=total + probability)
                    continue
                last = prefix[-1] if prefix else None
                extended = prefix + (token,)
                if token == last:
                    add(extended, nonblank_value=blank + probability)       # repeat needs a blank in between
                    add(prefix, nonblank_value=nonblank + probability)      # repeat collapses into the same prefix
                else:
                    add(extended, nonblank_value=total + probability)
        beams = dict(sorted(updated.items(), key=lambda item: log_add(*item[1]), reverse=True)[:beam_width])
    return sorted(((prefix, log_add(*values)) for prefix, values in beams.items()), key=lambda item: item[1], reverse=True)


def compute_ctc_log_likelihoods(log_probabilities: torch.Tensor, output_length: int, targets: list[list[int]]) -> list[float]:
    """log P_CTC(target | frames) for each target, for ONE sequence. log_probabilities [T, C] or [T, 1, C].
    Empty or impossible targets get -inf."""
    if log_probabilities.dim() == 3:
        log_probabilities = log_probabilities[:, 0]
    log_probabilities = log_probabilities[:int(output_length)].float()
    scores = [-math.inf] * len(targets)
    usable = [index for index, target in enumerate(targets) if target and is_alignment_feasible(output_length, target)]
    if not usable:
        return scores
    expanded = log_probabilities[:, None, :].expand(-1, len(usable), -1)
    flat = torch.tensor([token for index in usable for token in targets[index]], dtype=torch.long)
    target_lengths = torch.tensor([len(targets[index]) for index in usable], dtype=torch.long)
    input_lengths = torch.full((len(usable),), int(output_length), dtype=torch.long)
    losses = functional.ctc_loss(expanded.cpu(), flat, input_lengths, target_lengths, blank=BLANK_INDEX, reduction="none", zero_infinity=False)
    for index, loss in zip(usable, losses.tolist()):
        scores[index] = -loss if math.isfinite(loss) else -math.inf
    return scores


def compute_ctc_log_likelihoods_for_batch(log_probabilities: torch.Tensor, output_lengths, targets: list[list[int]]) -> list[list[float]]:
    """compute_ctc_log_likelihoods for EVERY sequence of a batch in one CPU CTC call (same values, far fewer calls).
    log_probabilities [T, B, C]; returns one score list per sequence, in the order of `targets`."""
    lengths = [int(length) for length in (output_lengths.tolist() if torch.is_tensor(output_lengths) else output_lengths)]
    scores = [[-math.inf] * len(targets) for _ in lengths]
    pairs = [(sequence, index) for sequence, length in enumerate(lengths) for index, target in enumerate(targets)
             if target and is_alignment_feasible(length, target)]
    if not pairs:
        return scores
    log_probabilities = log_probabilities.detach().float().cpu()
    expanded = log_probabilities[:max(lengths[sequence] for sequence, _ in pairs), [sequence for sequence, _ in pairs]]
    flat = torch.tensor([token for _, index in pairs for token in targets[index]], dtype=torch.long)
    target_lengths = torch.tensor([len(targets[index]) for _, index in pairs], dtype=torch.long)
    input_lengths = torch.tensor([lengths[sequence] for sequence, _ in pairs], dtype=torch.long)
    losses = functional.ctc_loss(expanded, flat, input_lengths, target_lengths, blank=BLANK_INDEX, reduction="none", zero_infinity=False)
    for (sequence, index), loss in zip(pairs, losses.tolist()):
        scores[sequence][index] = -loss if math.isfinite(loss) else -math.inf
    return scores


def compute_ctc_log_likelihood_reference(log_probabilities: np.ndarray, target: list[int]) -> float:
    """Plain forward algorithm in log space (tests only)."""
    extended = [BLANK_INDEX]
    for token in target:
        extended += [token, BLANK_INDEX]
    frames, states = log_probabilities.shape[0], len(extended)
    alpha = np.full(states, -np.inf)
    alpha[0] = log_probabilities[0, extended[0]]
    if states > 1:
        alpha[1] = log_probabilities[0, extended[1]]
    for time in range(1, frames):
        previous = alpha.copy()
        for state in range(states):
            total = previous[state]
            if state >= 1:
                total = np.logaddexp(total, previous[state - 1])
            if state >= 2 and extended[state] != BLANK_INDEX and extended[state] != extended[state - 2]:
                total = np.logaddexp(total, previous[state - 2])
            alpha[state] = total + log_probabilities[time, extended[state]]
    return float(np.logaddexp(alpha[-1], alpha[-2]) if states > 1 else alpha[-1])
