"""An IPA-anchored common basis for the known and lost inventories."""

import torch
from torch import nn


class UniversalInventory(nn.Module):
    def __init__(self, known_size, lost_size, embedding_dim, inventory_size=100):
        super().__init__()
        if not 0 < known_size <= inventory_size:
            raise ValueError("The IPA inventory must fit in the shared basis")
        free_size = inventory_size - known_size
        self.free_basis = nn.Parameter(torch.empty(free_size, embedding_dim))
        self.lost_weights = nn.Parameter(torch.empty(lost_size, inventory_size))
        self.known_size = known_size
        self.reset_parameters()

    def reset_parameters(self):
        if self.free_basis.numel():
            nn.init.xavier_uniform_(self.free_basis)
        nn.init.xavier_uniform_(self.lost_weights)

    def forward(self, ipa_embeddings):
        if ipa_embeddings.shape[0] != self.known_size:
            raise ValueError("The IPA basis has a different inventory")
        basis = torch.cat((ipa_embeddings, self.free_basis), dim=0)
        # The IPA map is [I | 0]. It retains the TACL feature geometry while
        # both languages use rows of the same, jointly differentiable basis.
        return basis[:self.known_size], self.lost_weights @ basis
