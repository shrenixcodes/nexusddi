"""Assembles the whole recorded-interaction network for visualization.

Groups are found by Louvain community detection on recorded interactions
alone. They say which drugs interact mostly with each other in the source
data, not which pharmacological class a drug belongs to, so a group is
identified by its best-connected member instead of an invented label.
"""

from __future__ import annotations

import networkx as nx

from app.repositories.drug_repository import DrugRepository
from app.schemas.network import NetworkDrug, NetworkGroup, NetworkResponse

GROUPING_SEED = 42
MIN_GROUP_SIZE = 3


def _find_groups(n_drugs: int, interactions: list[tuple[int, int]]) -> list[tuple[int, set[int]]]:
    """Return (hub, members) per group, largest first."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n_drugs))
    graph.add_edges_from(interactions)

    groups = []
    for members in nx.community.louvain_communities(graph, seed=GROUPING_SEED):
        if len(members) < MIN_GROUP_SIZE:
            continue
        inside = graph.subgraph(members)
        hub = min(members, key=lambda i: (-inside.degree(i), i))
        groups.append((hub, members))
    groups.sort(key=lambda group: (-len(group[1]), group[0]))
    return groups


def build_network(repository: DrugRepository) -> NetworkResponse:
    drug_ids = repository.all_ids()
    position = {drug_id: i for i, drug_id in enumerate(drug_ids)}
    interactions = sorted(
        (i, position[partner])
        for i, drug_id in enumerate(drug_ids)
        for partner in repository.neighbors(drug_id)
        if position.get(partner, -1) > i
    )

    groups = _find_groups(len(drug_ids), interactions)
    group_of = {i: g for g, (_, members) in enumerate(groups) for i in members}

    drugs = []
    for i, drug_id in enumerate(drug_ids):
        record = repository.get(drug_id)
        drugs.append(
            NetworkDrug(
                drug_id=drug_id,
                name=record.name,
                formula=record.formula,
                known_interaction_count=repository.known_interaction_count(drug_id),
                group=group_of.get(i),
            )
        )

    return NetworkResponse(
        drugs=drugs,
        interactions=interactions,
        groups=[
            NetworkGroup(hub_drug_id=drug_ids[hub], size=len(members)) for hub, members in groups
        ],
    )
