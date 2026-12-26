"""3-layer GAT encoder for molecular graphs (G_mol) fused with chemical features."""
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
    ):
        super().__init__()
        self.dropout = dropout
        self.chem_dim = chem_dim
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

    def forward(
        self,
        x,
        edge_index,
        edge_attr,
        batch,
        chem_feat=None,
        return_attention=False,
    ):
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
            g = torch.cat([g, self.chem_proj(chem_feat)], dim=-1)

        out = self.proj(g)
        return (out, attn) if return_attention else out
