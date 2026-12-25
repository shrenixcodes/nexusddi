from __future__ import annotations

import csv
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.deps import get_repository
from app.repositories.drug_repository import DrugRepository
from app.services.network_service import build_network
from tests.conftest import requires_data


def make_repository(root: Path, drug_ids: list[str], pairs: list[tuple[str, str]]):
    (root / "drug_id_index.json").write_text(
        json.dumps({drug_id: i for i, drug_id in enumerate(drug_ids)}), encoding="utf-8"
    )
    with open(root / "ddi_edges.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["drug_a", "drug_b", "label", "split"])
        writer.writerows([a, b, 1, "train"] for a, b in pairs)
        writer.writerow([drug_ids[0], drug_ids[-1], 0, "train"])
    return DrugRepository(root, root)


def test_network_is_empty_when_pipeline_has_not_run(tmp_path: Path) -> None:
    network = build_network(DrugRepository(tmp_path, tmp_path))
    assert network.drugs == []
    assert network.interactions == []
    assert network.groups == []


def test_network_lists_each_recorded_interaction_once(tmp_path: Path) -> None:
    repository = make_repository(tmp_path, ["A", "B", "C"], [("B", "A"), ("A", "B"), ("C", "B")])
    network = build_network(repository)
    assert network.interactions == [(0, 1), (1, 2)]
    assert [d.known_interaction_count for d in network.drugs] == [1, 2, 1]


def test_network_separates_groups_and_leaves_isolated_drugs_ungrouped(tmp_path: Path) -> None:
    pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("X", "Y"), ("Y", "Z")]
    repository = make_repository(tmp_path, ["A", "B", "C", "D", "X", "Y", "Z", "ALONE"], pairs)
    network = build_network(repository)
    assert [(g.hub_drug_id, g.size) for g in network.groups] == [("A", 4), ("Y", 3)]
    assert [d.group for d in network.drugs] == [0, 0, 0, 0, 1, 1, 1, None]


@requires_data
def test_network_endpoint_matches_the_loaded_drugs(client: TestClient) -> None:
    repository = get_repository()
    resp = client.get("/api/v1/network")
    assert resp.status_code == 200
    body = resp.json()

    assert [d["drug_id"] for d in body["drugs"]] == repository.all_ids()
    counted = [0] * len(body["drugs"])
    for a, b in body["interactions"]:
        assert a < b
        counted[a] += 1
        counted[b] += 1
    assert counted == [d["known_interaction_count"] for d in body["drugs"]]

    for position, group in enumerate(body["groups"]):
        members = [d["drug_id"] for d in body["drugs"] if d["group"] == position]
        assert len(members) == group["size"]
        assert group["hub_drug_id"] in members


@requires_data
def test_network_groups_are_reproducible() -> None:
    assert build_network(get_repository()) == build_network(get_repository())
