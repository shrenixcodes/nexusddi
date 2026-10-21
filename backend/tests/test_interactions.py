from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.deps import get_model_service, get_repository
from app.core.config import Settings
from app.main import app
from app.services.model_service import ModelService
from tests.conftest import requires_data


def test_predict_rejects_missing_fields(client: TestClient) -> None:
    resp = client.post("/api/v1/interactions/predict", json={"drug_a": "DB1"})
    assert resp.status_code == 422


def test_predict_unknown_drug(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/interactions/predict", json={"drug_a": "NOT_REAL", "drug_b": "ALSO_NOT_REAL"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "unknown_drug"
    assert set(body["unresolved_drug_ids"]) == {"NOT_REAL", "ALSO_NOT_REAL"}
    assert body["risk_score"] is None


@requires_data
def test_predict_known_pair_returns_score(client: TestClient) -> None:
    repository = get_repository()
    ids = repository.all_ids()
    drug_a, drug_b = ids[0], ids[1]
    resp = client.post("/api/v1/interactions/predict", json={"drug_a": drug_a, "drug_b": drug_b})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["predicted_label"] in {"likely_interaction", "no_recorded_interaction"}
    assert 0.0 <= body["risk_score"] <= 1.0
    assert len(body["disclaimer"]) > 0


@requires_data
def test_predict_reports_model_unavailable_when_artifacts_missing(
    tmp_path: Path, client: TestClient
) -> None:
    repository = get_repository()
    drug_a, drug_b = repository.all_ids()[:2]

    empty_settings = Settings(
        model_dir=tmp_path / "nope", processed_data_dir=tmp_path / "also-nope"
    )
    fake_service = ModelService(empty_settings)
    assert fake_service.is_available is False

    app.dependency_overrides[get_model_service] = lambda: fake_service
    try:
        payload = {"drug_a": drug_a, "drug_b": drug_b}
        resp = client.post("/api/v1/interactions/predict", json=payload)
    finally:
        app.dependency_overrides.pop(get_model_service, None)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "model_unavailable"
    assert body["risk_score"] is None
