from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.deps import get_repository
from tests.conftest import requires_data


def test_analyze_rejects_too_few_drugs(client: TestClient) -> None:
    resp = client.post("/api/v1/polypharmacy/analyze", json={"drug_ids": ["A"]})
    assert resp.status_code == 422


def test_analyze_rejects_too_many_drugs(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/polypharmacy/analyze", json={"drug_ids": [f"D{i}" for i in range(20)]}
    )
    assert resp.status_code == 422


def test_analyze_unknown_drugs_reported_per_pair(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/polypharmacy/analyze", json={"drug_ids": ["NOT_REAL_1", "NOT_REAL_2"]}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_pairs_evaluated"] == 1
    assert body["pairwise_results"][0]["status"] == "unknown_drug"


@requires_data
def test_analyze_known_combination(client: TestClient) -> None:
    repository = get_repository()
    ids = repository.all_ids()[:3]
    resp = client.post("/api/v1/polypharmacy/analyze", json={"drug_ids": ids})
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_pairs_evaluated"] == 3
    assert len(body["pairwise_results"]) == 3
    assert len(body["higher_order_warning"]) > 0
