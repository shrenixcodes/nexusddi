from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.repositories.drug_repository import DrugRepository
from app.services.model_service import ModelService


@lru_cache
def get_repository() -> DrugRepository:
    settings = get_settings()
    return DrugRepository(settings.processed_data_dir, settings.raw_data_dir)


@lru_cache
def get_model_service() -> ModelService:
    settings = get_settings()
    return ModelService(settings)
