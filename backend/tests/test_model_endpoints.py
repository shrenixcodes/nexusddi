from __future__ import annotations

from fastapi.testclient import TestClient


def test_model_info_reports_availability(client: TestClient) -> None:
    resp = client.get("/api/v1/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert "model_available" in body
    assert isinstance(body["n_drugs_known"], int)


def test_model_metrics_shape(client: TestClient) -> None:
    resp = client.get("/api/v1/model/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert "model_available" in body
    assert isinstance(body["baseline_metrics"], list)
    assert isinstance(body["graph_model_metrics"], list)
