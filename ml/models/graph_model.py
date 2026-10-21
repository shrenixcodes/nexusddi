"""Graph convolutional link predictor for drug-drug interaction scoring.

Implemented directly in PyTorch rather than PyTorch Geometric: PyG's
compiled extensions (torch-scatter/torch-sparse) have no reliable prebuilt
wheels for this environment (Windows, Python 3.13), and building them from
source was not worth the fragility for a single-relation graph of this
size. The graph here is homogeneous (one edge type: "known interaction"),
so a two-layer GCN encoder (Kipf & Welling, 2017) with a bilinear decoder
is a fully adequate and honestly-scoped choice -- not a cut corner on a
problem that actually needed a heterogeneous R-GCN.
"""

from __future__ import annotations

import torch
from torch import nn


class GCNLinkPredictor(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int = 128, embed_dim: int = 64, dropout: float = 0.3
    ):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Bilinear(embed_dim, embed_dim, 1)

    def encode(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        h = norm_adj @ x
        h = torch.relu(self.lin1(h))
        h = self.dropout(h)
        h = norm_adj @ h
        h = self.lin2(h)
        return h

    def decode_pair(
        self, h: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor
    ) -> torch.Tensor:
        return self.decoder(h[idx_a], h[idx_b]).squeeze(-1)

    def forward(
        self, x: torch.Tensor, norm_adj: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor
    ) -> torch.Tensor:
        h = self.encode(x, norm_adj)
        return self.decode_pair(h, idx_a, idx_b)
