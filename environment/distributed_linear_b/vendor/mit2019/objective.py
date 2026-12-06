"""Flow-conditioned likelihood and alignment penalties from Luo et al. (2019)."""

from typing import NamedTuple

import torch
from torch import nn


class LexicalTerms(NamedTuple):
    log_probs: torch.Tensor
    source_penalties: torch.Tensor


def lexical_terms(scores, pair_penalties):
    """Reverse native known-to-lost scores over the full known vocabulary."""
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("Invalid native lexical score")
    if not torch.isfinite(scores).any(dim=1).all():
        raise ValueError("A source word has no reachable lexical candidate")
    log_probs = scores.log_softmax(dim=1)
    return LexicalTerms(log_probs, (log_probs.exp() * pair_penalties).sum(dim=1))


def flow_objective(log_probs, flow, alignment_sum, regularization_weight=0.5):
    """Rows are lost words, columns are the current block of known words."""
    if log_probs.shape != flow.shape or flow.requires_grad:
        raise ValueError("Expected a fixed flow on the same lexical axes as the scores")
    masses = flow.sum(dim=0)
    active = masses > 0
    denominator = masses.sum()
    if not active.any():
        raise ValueError("The known vocabulary block has no flow mass")
    weighted = log_probs[:, active] + (flow[:, active] + 1e-8).log()
    if not torch.isfinite(weighted).any(dim=0).all():
        raise ValueError("A known word carrying flow mass is unreachable")
    nll = -(weighted.logsumexp(dim=0) * masses[active]).sum() / denominator
    alignment = alignment_sum / denominator
    return nll + regularization_weight * alignment, nll, alignment


class NormControlledResidual(nn.Module):
    """Cap the contribution of the contextual vector for each position."""

    def __init__(self, ratio=0.2):
        super().__init__()
        if not 0 <= ratio <= 1:
            raise ValueError("Expected a relative norm ratio between 0 and 1")
        self.ratio = ratio

    def forward(self, local, contextual):
        local_norm = torch.linalg.vector_norm(local, dim=-1, keepdim=True)
        context_norm = torch.linalg.vector_norm(contextual, dim=-1, keepdim=True)
        divisor = torch.where(context_norm > 0, context_norm, torch.ones_like(context_norm))
        multiplier = (self.ratio * local_norm / divisor).clamp(max=1.0)
        return local + multiplier * contextual


def syllabic_penalty(positions, known_lengths, lost_lengths, mode):
    """Return one penalty per [known word, lost word] pair."""
    if mode == "off":
        return positions.new_zeros(positions.shape[:2])
    if mode == "lag1":
        # Public Trie.analyze uses a virtual position -1 and tapers at the
        # last lost position. This port also masks each known word's padding.
        start = positions.new_full((*positions.shape[:2], 1), -1.0)
        previous = torch.cat((start, positions[..., :-1]), dim=-1)
        taper = (lost_lengths[None, :, None] - 1 - previous).clamp(0, 1)
        delta = positions - previous - 1
        known_indices = torch.arange(positions.shape[-1], device=positions.device)
    elif mode == "lag2":
        # Equation (5) does not define negative indices. Only compare two
        # actual positions, including the final valid position of each word.
        delta = positions[..., 2:] - positions[..., :-2] - 1
        known_indices = torch.arange(positions.shape[-1], device=positions.device)[2:]
        taper = 1.0
    else:
        raise ValueError(f"Unknown alignment regularizer: {mode}")
    valid = known_indices[None, None, :] < known_lengths[:, None, None]
    delta = delta.masked_fill(~valid, 0.0)
    return (delta.square() * taper).sum(dim=-1)
