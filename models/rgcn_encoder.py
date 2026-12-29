"""2-layer RGCN with basis decomposition, chemical priors, and drug-ID dropout.

Symmetric reverse message-passing edges are added *inside* ``forward`` (never in
the stored dataset/split tables), so canonical undirected splits stay leak-free
while each split still receives bidirectional message passing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


def symmetric_reverse_edges(edge_index, edge_type, reverse_relation_ids=None):
    """Return ``edge_index``/``edge_type`` with reversed edges appended."""
    rev_index = edge_index.flip(0)
    if reverse_relation_ids is None:
        rev_type = edge_type
    else:
        if isinstance(reverse_relation_ids, dict):
            mapping = {int(k): int(v) for k, v in reverse_relation_ids.items()}
            rev_type = torch.tensor(
                [mapping[int(t)] for t in edge_type.detach().cpu().tolist()],
                dtype=edge_type.dtype,
                device=edge_type.device,
            )
        else:
            mapping_t = torch.as_tensor(reverse_relation_ids, dtype=torch.long, device=edge_type.device)
            rev_type = mapping_t[edge_type.long()]
    return torch.cat([edge_index, rev_index], dim=1), torch.cat([edge_type, rev_type], dim=0)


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
        add_reverse_edges: bool = False,
        reverse_relation_ids=None,
    ):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, hidden)
        self.n_drugs = n_drugs
        self.add_reverse_edges = bool(add_reverse_edges)
        self.reverse_relation_ids = reverse_relation_ids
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

    def forward(
        self,
        edge_index,
        edge_type,
        drug_chem_feat=None,
        id_dropout: float = 0.0,
        cold_mask=None,
        has_structure=None,
        add_reverse_edges: bool | None = None,
    ):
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
            cf = drug_chem_feat[:k]
            if has_structure is not None:
                hm = torch.as_tensor(has_structure[:k], device=x.device, dtype=torch.bool).unsqueeze(-1)
                cf = cf * hm.to(dtype=cf.dtype)
            chem_h = self.drug_chem_proj(cf)
            # Missing structures do not get a fabricated chemistry prior
            # (gate -> mask instead of treating zero rows as real features).
            if has_structure is not None:
                hm = torch.as_tensor(has_structure[:k], device=x.device, dtype=torch.bool).unsqueeze(-1)
                chem_h = chem_h * hm.to(dtype=chem_h.dtype)
            x[:k] = x[:k] + chem_h

        use_reverse = self.add_reverse_edges if add_reverse_edges is None else bool(add_reverse_edges)
        if use_reverse:
            edge_index, edge_type = symmetric_reverse_edges(
                edge_index, edge_type, self.reverse_relation_ids
            )

        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, self.dropout, self.training)
        return self.conv2(x, edge_index, edge_type)  # [num_nodes, out_dim]
