from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def has_real_data() -> bool:
    settings = get_settings()
    return (settings.processed_data_dir / "drug_id_index.json").exists()


requires_data = pytest.mark.skipif(
    not has_real_data(),
    reason="ml data pipeline has not been run; see ml/scripts/prepare_data.py",
)
