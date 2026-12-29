"""3-layer GAT encoder for molecular graphs (G_mol) fused with chemical features.

Supports missing-modality gating: drugs without a valid RDKit structure
(``has_structure == False``) are routed through a learned missing-modality token
instead of dropping the drug or fabricating zero chemical features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool


class MolGATEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        chem_dim: int = 0,
        hidden: int = 128,
        heads: int = 4,
        out_dim: int = 256,
        dropout: float = 0.2,
        use_missing_modality: bool = False,
    ):
        super().__init__()
        self.dropout = dropout
        self.chem_dim = chem_dim
        self.use_missing_modality = bool(use_missing_modality)
        self.conv1 = GATv2Conv(in_dim, hidden, heads=heads, edge_dim=edge_dim)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=heads, edge_dim=edge_dim)
        self.conv3 = GATv2Conv(hidden * heads, hidden, heads=1, edge_dim=edge_dim)

        pool_dim = hidden * 2
        if chem_dim > 0:
            self.chem_proj = nn.Sequential(
                nn.Linear(chem_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            pool_dim += hidden
        else:
            self.chem_proj = None

        self.proj = nn.Linear(pool_dim, out_dim)
        if self.use_missing_modality:
            # Learned embedding for drugs whose structure modality is absent.
            self.missing_token = nn.Parameter(torch.zeros(1, out_dim))
            nn.init.normal_(self.missing_token, mean=0.0, std=0.02)

    def forward(
        self,
        x,
        edge_index,
        edge_attr,
        batch,
        chem_feat=None,
        return_attention=False,
        has_structure=None,
    ):
        mask = None
        if has_structure is not None:
            mask = torch.as_tensor(has_structure, device=x.device, dtype=torch.bool).reshape(-1)
            n_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
            if mask.numel() == 1 and n_graphs > 1:
                mask = mask.expand(n_graphs)
            if mask.numel() != n_graphs and n_graphs > 0:
                raise ValueError(
                    f"has_structure length {mask.numel()} != number of graphs {n_graphs}"
                )

        attn = None
        x = F.elu(self.conv1(x, edge_index, edge_attr))
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.conv2(x, edge_index, edge_attr))
        x = F.dropout(x, self.dropout, self.training)
        if return_attention:
            x, attn = self.conv3(x, edge_index, edge_attr, return_attention_weights=True)
        else:
            x = self.conv3(x, edge_index, edge_attr)
        x = F.elu(x)

        g = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)
        if self.chem_proj is not None and chem_feat is not None:
            if mask is not None:
                chem_feat = chem_feat * mask.unsqueeze(-1).to(dtype=chem_feat.dtype)
            chem_h = self.chem_proj(chem_feat)
            if mask is not None:
                chem_h = chem_h * mask.unsqueeze(-1).to(dtype=chem_h.dtype)
            g = torch.cat([g, chem_h], dim=-1)

        out = self.proj(g)
        if self.use_missing_modality and mask is not None:
            out = torch.where(mask.unsqueeze(-1), out, self.missing_token.expand_as(out))
        return (out, attn) if return_attention else out
