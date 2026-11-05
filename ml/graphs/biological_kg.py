"""Small multi-relational biological knowledge graph container."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

NODE_TYPES = ("drug", "target", "enzyme", "pathway", "side_effect", "disease")
RELATION_TYPES = ("targets", "inhibits", "induces", "participates_in", "causes", "associated_with")


@dataclass
class BiologicalKG:
    nodes: dict[str, dict[str, object]] = field(default_factory=dict)
    edges: list[tuple[str, str, str]] = field(default_factory=list)

    def add_node(self, node_id: str, node_type: str, **attributes: object) -> None:
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type: {node_type}")
        self.nodes[node_id] = {"type": node_type, **attributes}

    def add_edge(self, source: str, relation: str, target: str) -> None:
        if relation not in RELATION_TYPES:
            raise ValueError(f"unknown relation: {relation}")
        if source in self.nodes and target in self.nodes:
            self.edges.append((source, relation, target))

    def node_features(self, node_ids: Iterable[str], feature_dim: int = 1) -> torch.Tensor:
        """Return features with zero vectors for missing attributes."""
        import torch
        rows = []
        for node_id in node_ids:
            value = self.nodes.get(node_id, {}).get("features")
            rows.append(value if value is not None else [0.0] * feature_dim)
        return torch.tensor(rows, dtype=torch.float32)

    def relation_edges(self, node_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        import torch
        index = {node: i for i, node in enumerate(node_ids)}
        pairs, relations = [], []
        for source, relation, target in self.edges:
            if source in index and target in index:
                pairs.append((index[source], index[target]))
                relations.append(RELATION_TYPES.index(relation))
        edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous() if pairs else torch.empty((2, 0), dtype=torch.long)
        return edge_index, torch.tensor(relations, dtype=torch.long)
