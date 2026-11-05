"""3-layer GAT encoder for molecular graphs (G_mol)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class MolGATEncoder(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden: int = 128,
                 heads: int = 4, out_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATv2Conv(in_dim, hidden, heads=heads, edge_dim=edge_dim)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=heads, edge_dim=edge_dim)
        self.conv3 = GATv2Conv(hidden * heads, hidden, heads=1, edge_dim=edge_dim)
        self.proj = nn.Linear(hidden * 2, out_dim)  # mean || max pooling

    def forward(self, x, edge_index, edge_attr, batch, return_attention=False):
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
        out = self.proj(g)
        return (out, attn) if return_attention else out
