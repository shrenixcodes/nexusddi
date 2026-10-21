from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.deps import get_repository
from tests.conftest import requires_data


def test_search_requires_query_param(client: TestClient) -> None:
    resp = client.get("/api/v1/drugs/search")
    assert resp.status_code == 422


def test_search_rejects_limit_out_of_bounds(client: TestClient) -> None:
    assert client.get("/api/v1/drugs/search", params={"q": "a", "limit": 0}).status_code == 422
    assert client.get("/api/v1/drugs/search", params={"q": "a", "limit": 1000}).status_code == 422


def test_get_unknown_drug_returns_404(client: TestClient) -> None:
    resp = client.get("/api/v1/drugs/NOT_A_REAL_DRUG_ID")
    assert resp.status_code == 404


def test_get_neighbors_of_unknown_drug_returns_404(client: TestClient) -> None:
    resp = client.get("/api/v1/drugs/NOT_A_REAL_DRUG_ID/neighbors")
    assert resp.status_code == 404


@requires_data
def test_search_and_get_known_drug(client: TestClient) -> None:
    repository = get_repository()
    known_id = next(iter(repository.all_ids()))

    search_resp = client.get("/api/v1/drugs/search", params={"q": known_id})
    assert search_resp.status_code == 200
    body = search_resp.json()
    assert body["total_matches"] >= 1
    assert any(r["drug_id"] == known_id for r in body["results"])

    detail_resp = client.get(f"/api/v1/drugs/{known_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["drug_id"] == known_id
    assert detail["known_interaction_count"] >= 0

    neighbors_resp = client.get(f"/api/v1/drugs/{known_id}/neighbors")
    assert neighbors_resp.status_code == 200
    neighbors_body = neighbors_resp.json()
    assert neighbors_body["total_matches"] == detail["known_interaction_count"]
