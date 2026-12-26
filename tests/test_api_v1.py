"""Contract tests for the workspace routes.

These run against the real artifacts, so they are skipped when the processed
catalogue or the checkpoint has not been built on this machine. What they check
is the contract the web interface depends on, not the quality of a prediction:
field names, identifier resolution, and that the recorded graph and the model's
verdict stay separable.
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = [
    ROOT / "data" / "processed" / "drug_graphs.pt",
    ROOT / "data" / "processed" / "kg.pt",
    ROOT / "data" / "processed" / "pairs.pt",
    ROOT / "checkpoints" / "model.pt",
]

pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED),
    reason="processed data and a checkpoint are needed; see README",
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as started:
        yield started


@pytest.fixture(scope="module")
def network(client):
    response = client.get("/api/v1/network")
    assert response.status_code == 200
    return response.json()


def test_network_reports_every_catalogued_drug(network):
    assert len(network["drugs"]) > 0
    for drug in network["drugs"][:20]:
        assert drug["drug_id"]
        assert set(drug) == {"drug_id", "name", "formula", "known_interaction_count", "group"}


def test_network_edges_are_ordered_pairs_of_positions(network):
    count = len(network["drugs"])
    for a, b in network["interactions"][:500]:
        assert 0 <= a < b < count


def test_degree_matches_the_edges_that_were_sent(network):
    degree = dict.fromkeys(range(len(network["drugs"])), 0)
    for a, b in network["interactions"]:
        degree[a] += 1
        degree[b] += 1
    for index, drug in enumerate(network["drugs"]):
        assert drug["known_interaction_count"] == degree[index]


def test_group_hubs_are_catalogued_drugs(network):
    known = {drug["drug_id"] for drug in network["drugs"]}
    for group in network["groups"]:
        assert group["hub_drug_id"] in known
        assert group["size"] >= 3


def test_prediction_separates_the_record_from_the_verdict(client, network):
    a, b = network["interactions"][0]
    drug_a = network["drugs"][a]["drug_id"]
    drug_b = network["drugs"][b]["drug_id"]

    body = client.post(
        "/api/v1/interactions/predict", json={"drug_a": drug_a, "drug_b": drug_b}
    ).json()

    assert body["status"] == "ok"
    assert body["recorded"] is True
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["predicted_label"] in {"likely_interaction", "below_threshold"}
    expected = "likely_interaction" if body["risk_score"] >= body["threshold"] else "below_threshold"
    assert body["predicted_label"] == expected


def test_unknown_drug_is_reported_rather_than_guessed(client, network):
    known = network["drugs"][0]["drug_id"]
    body = client.post(
        "/api/v1/interactions/predict", json={"drug_a": known, "drug_b": "not-a-drug"}
    ).json()

    assert body["status"] == "unknown_drug"
    assert body["unresolved_drug_ids"] == ["not-a-drug"]
    assert body["risk_score"] is None


def test_a_drug_cannot_be_paired_with_itself(client, network):
    known = network["drugs"][0]["drug_id"]
    response = client.post(
        "/api/v1/interactions/predict", json={"drug_a": known, "drug_b": known}
    )
    assert response.status_code == 400


def test_regimen_scores_every_pair_once(client, network):
    ids = [drug["drug_id"] for drug in network["drugs"][:4]]
    body = client.post("/api/v1/polypharmacy/analyze", json={"drug_ids": ids}).json()

    assert body["n_pairs_evaluated"] == 6
    assert len(body["pairwise_results"]) == 6
    assert body["n_likely_interactions"] == sum(
        1 for r in body["pairwise_results"] if r["predicted_label"] == "likely_interaction"
    )
    assert "not model combined" in body["higher_order_warning"]


def test_repeated_drugs_collapse_before_scoring(client, network):
    known = network["drugs"][0]["drug_id"]
    other = network["drugs"][1]["drug_id"]
    body = client.post(
        "/api/v1/polypharmacy/analyze", json={"drug_ids": [known, other, known]}
    ).json()

    assert body["drug_ids"] == [known, other]
    assert body["n_pairs_evaluated"] == 1


def test_model_info_describes_the_loaded_checkpoint(client):
    body = client.get("/api/v1/model/info").json()

    assert body["model_available"] is True
    assert body["n_drugs_known"] > 0
    assert body["n_recorded_interactions"] > 0
    assert body["capabilities"]
    assert 0.0 < body["threshold"] <= 1.0


def test_metrics_come_from_the_checkpoint_that_is_serving(client):
    from api.main import STATE

    body = client.get("/api/v1/model/metrics").json()

    assert body["model_available"] is True
    assert body["best_epoch"] == STATE.metrics.get("best_epoch")
    assert body["runs"], "the loaded checkpoint should report at least one evaluation run"

    run = body["runs"][0]
    assert run["overall"]["auc"] == STATE.metrics.get("test_cold_auc")
    assert {s["name"] for s in run["slices"]} == set(STATE.metrics.get("test_slices", {}))
    assert run["overall"]["n"] == sum(s["n"] for s in run["slices"])
