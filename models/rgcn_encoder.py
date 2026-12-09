"""2-layer RGCN with basis decomposition, chemical priors, and drug-ID dropout."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class KGRGCNEncoder(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        chem_dim: int = 0,
        n_drugs: int = 0,
        hidden: int = 128,
        out_dim: int = 256,
        num_bases: int = 30,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, hidden)
        self.n_drugs = n_drugs
        if chem_dim > 0 and n_drugs > 0:
            self.drug_chem_proj = nn.Sequential(
                nn.Linear(chem_dim, hidden),
                nn.ReLU(),
            )
        else:
            self.drug_chem_proj = None

        self.conv1 = RGCNConv(hidden, hidden, num_relations, num_bases=num_bases)
        self.conv2 = RGCNConv(hidden, out_dim, num_relations, num_bases=num_bases)
        self.dropout = dropout

    def forward(self, edge_index, edge_type, drug_chem_feat=None, id_dropout: float = 0.0, cold_mask=None):
        x = self.emb.weight.clone()

        if self.n_drugs > 0:
            k = min(self.n_drugs, x.size(0))
            if self.training and id_dropout > 0.0:
                keep = (torch.rand(k, 1, device=x.device) >= id_dropout).float()
                x[:k] = x[:k] * keep
            elif (not self.training) and cold_mask is not None:
                cm = cold_mask[:k].to(device=x.device, dtype=torch.bool).unsqueeze(-1)
                x[:k] = torch.where(cm, torch.zeros_like(x[:k]), x[:k])

        if self.drug_chem_proj is not None and drug_chem_feat is not None:
            k = min(self.n_drugs, drug_chem_feat.size(0), x.size(0))
            x[:k] = x[:k] + self.drug_chem_proj(drug_chem_feat[:k])

        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, self.dropout, self.training)
        return self.conv2(x, edge_index, edge_type)  # [num_nodes, out_dim]
