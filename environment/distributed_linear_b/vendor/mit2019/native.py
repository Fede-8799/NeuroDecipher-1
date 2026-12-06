"""Adapter for the pinned xib TACL model. The regularizer is external to its DP."""

from types import SimpleNamespace

import torch
from dev_misc import g
from xib.model.extract_model import Alignment, Costs, ExtractModelV2

from mit2019.inventory import UniversalInventory
from mit2019.objective import NormControlledResidual, lexical_terms, syllabic_penalty
from syllabic_alignment import expected_positions


class FlowExtractModel(ExtractModelV2):
    def __init__(self, lost_size, known_size, vocab, edit_penalty, residual_ratio):
        super().__init__(lost_size, known_size, vocab)
        if not g.use_base_embedding or not g.dense_embedding or g.use_feature_aligner:
            raise ValueError("This adapter requires the native dense IPA feature prior")
        # The joint basis replaces the original lost-to-known coefficient table.
        del self.unit_aligner
        self.inventory = UniversalInventory(known_size, lost_size, self.dim)
        self.context_residual = NormControlledResidual(residual_ratio)
        self.edit_penalty = edit_penalty

    @property
    def ins_del_cost(self):
        return self.edit_penalty

    @property
    def temperature(self):
        return g.init_temperature

    @property
    def global_baseline(self):
        return g.init_baseline

    @property
    def p_unmatched(self):
        return 1.0 / self.inventory.lost_weights.shape[0]

    def get_lost_unit_emb(self, known_unit_emb):
        _, lost = self.inventory(known_unit_emb.rename(None))
        return lost.rename("lost_unit", "char_emb")

    def _get_costs(self, vocab_unit_id_seqs, emb_repr):
        local = emb_repr.known_unit_emb.rename(None)[vocab_unit_id_seqs.rename(None)]
        lost = emb_repr.lost_unit_emb.rename(None)
        sub_repr = self.context_residual(local, emb_repr.known_ctx_repr.rename(None))
        ins_repr = self.context_residual(local, emb_repr.known_ins_ctx_repr.rename(None))
        sub = -self.get_log_probs(sub_repr, lost)
        ins = -self.get_log_probs(ins_repr, lost) + self.ins_del_cost

        # Use the same geometry as TACL for character correspondence.
        known = emb_repr.known_unit_emb.rename(None)
        vowel_mask = self._get_vowel_mask(torch.arange(known.shape[0]).rename("known_unit")).rename(None)
        weights = torch.where(vowel_mask, g.vowel_weight, 1.0)
        probabilities = (known @ lost.T / self.temperature).softmax(dim=1) * weights[:, None] + 1e-8
        forward = probabilities.rename("known_unit", "lost_unit")
        return Costs(sub, ins, Alignment(forward, forward.t(), None))

    def score_words(self, glyph_ids, lengths, lag_mode):
        """Score presegmented input types via the same lexical DP as extraction."""
        vocab = self.vocab
        representation = self._get_repr(SimpleNamespace(known_vocab=vocab))
        costs = self._get_costs(vocab.indexed_segments, representation)
        spans = SimpleNamespace(
            starts=torch.zeros_like(lengths).rename("viable"),
            lengths=lengths.rename("viable"),
            unit_id_seqs=glyph_ids.rename("viable", "len_w"),
        )
        matches = self._get_matches(costs, spans, vocab.vocab_length)
        scores = matches.ll.rename(None).T
        scores = scores.masked_fill(scores <= -9999.0, float("-inf"))
        if lag_mode == "off":
            return lexical_terms(scores, torch.zeros_like(scores))
        positions = expected_positions(costs.sub.rename(None), glyph_ids, lengths)
        penalties = syllabic_penalty(positions, vocab.vocab_length.rename(None), lengths, lag_mode)
        return lexical_terms(scores, penalties.T)
