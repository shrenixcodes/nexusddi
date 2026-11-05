"""2-layer RGCN with basis decomposition over the biomedical KG (G_kg)."""
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class KGRGCNEncoder(nn.Module):
    def __init__(self, num_nodes: int, num_relations: int, hidden: int = 128,
                 out_dim: int = 256, num_bases: int = 30, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, hidden)
        self.conv1 = RGCNConv(hidden, hidden, num_relations, num_bases=num_bases)
        self.conv2 = RGCNConv(hidden, out_dim, num_relations, num_bases=num_bases)
        self.dropout = dropout

    def forward(self, edge_index, edge_type):
        x = self.emb.weight
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, self.dropout, self.training)
        return self.conv2(x, edge_index, edge_type)  # [num_nodes, out_dim]
