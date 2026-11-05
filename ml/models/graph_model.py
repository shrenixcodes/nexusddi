"""Graph encoders and pair representations used by NexusDDI.

``GCNLinkPredictor`` is retained for compatibility with the current training
pipeline. The PyTorch Geometric encoders are deliberately imported lazily:
the Morgan/GCN baseline can run without the optional PyG installation, while
the production dual encoder fails explicitly if PyG is requested but missing.
"""

from __future__ import annotations

import torch
from torch import nn


def _require_pyg():
    """Return the PyG layers used by the optional dual-encoder models."""
    try:
        from torch_geometric.nn import GATConv, RGCNConv, global_mean_pool
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "PyTorch Geometric is required for MolecularGATEncoder and "
            "BiologicalRGCNEncoder. Install the optional 'graph' dependencies."
        ) from exc
    return GATConv, RGCNConv, global_mean_pool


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


class MolecularGATEncoder(nn.Module):
    """Encode batched molecular graphs into fixed-size ``z_struct`` vectors."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 64,
        heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        if heads < 1:
            raise ValueError("heads must be at least one")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")
        gat_conv, _, _ = _require_pyg()
        self.conv1 = gat_conv(
            in_channels,
            hidden_channels,
            heads=heads,
            dropout=dropout,
        )
        self.conv2 = gat_conv(
            hidden_channels * heads,
            out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph_batch) -> torch.Tensor:
        """Return one embedding per graph in a PyG ``Batch``."""
        _, _, global_mean_pool = _require_pyg()
        x = self.conv1(graph_batch.x, graph_batch.edge_index)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, graph_batch.edge_index)
        batch = getattr(graph_batch, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return global_mean_pool(x, batch)


class BiologicalRGCNEncoder(nn.Module):
    """Encode a multi-relational biological graph into node embeddings."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_relations: int = 1,
        num_bases: int | None = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        if num_relations < 1:
            raise ValueError("num_relations must be at least one")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")
        _, rgcn_conv, _ = _require_pyg()
        self.conv1 = rgcn_conv(
            in_channels,
            hidden_channels,
            num_relations=num_relations,
            num_bases=num_bases,
        )
        self.conv2 = rgcn_conv(
            hidden_channels,
            out_channels,
            num_relations=num_relations,
            num_bases=num_bases,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """Return one embedding per biological-graph node."""
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, number_of_edges]")
        if edge_type.ndim != 1 or edge_type.shape[0] != edge_index.shape[1]:
            raise ValueError("edge_type must align with edge_index columns")
        x = self.conv1(x, edge_index, edge_type)
        x = torch.relu(x)
        x = self.dropout(x)
        return self.conv2(x, edge_index, edge_type)

    @staticmethod
    def select_drug_embeddings(
        node_embeddings: torch.Tensor, drug_node_index: torch.Tensor
    ) -> torch.Tensor:
        """Select embeddings for drugs, including drugs with no relations."""
        if drug_node_index.ndim != 1:
            raise ValueError("drug_node_index must be a one-dimensional tensor")
        if torch.any(drug_node_index < 0) or torch.any(drug_node_index >= node_embeddings.size(0)):
            raise IndexError("drug_node_index contains an out-of-range node")
        return node_embeddings[drug_node_index]


class DrugPairFusion(nn.Module):
    """Fuse structural and biological embeddings into a shared pair vector."""

    def __init__(self, structural_dim: int, biological_dim: int, output_dim: int | None = None):
        super().__init__()
        if structural_dim < 1 or biological_dim < 1:
            raise ValueError("embedding dimensions must be positive")
        drug_dim = structural_dim + biological_dim
        pair_dim = drug_dim * 4
        self.output = nn.Identity() if output_dim is None else nn.Linear(pair_dim, output_dim)
        self.output_dim = pair_dim if output_dim is None else output_dim

    def combine_drug_embeddings(
        self, z_struct: torch.Tensor, z_kg: torch.Tensor
    ) -> torch.Tensor:
        if z_struct.ndim != 2 or z_kg.ndim != 2:
            raise ValueError("drug embeddings must have shape [batch, embedding_dim]")
        if z_struct.shape[0] != z_kg.shape[0]:
            raise ValueError("structural and biological batches must have equal length")
        return torch.cat([z_struct, z_kg], dim=-1)

    def forward(self, z_drug_a: torch.Tensor, z_drug_b: torch.Tensor) -> torch.Tensor:
        if z_drug_a.shape != z_drug_b.shape or z_drug_a.ndim != 2:
            raise ValueError("drug pair embeddings must have equal shape [batch, embedding_dim]")
        pair = torch.cat(
            [
                z_drug_a,
                z_drug_b,
                torch.abs(z_drug_a - z_drug_b),
                z_drug_a * z_drug_b,
            ],
            dim=-1,
        )
        return self.output(pair)
