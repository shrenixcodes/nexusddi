"""Application settings, loaded from environment variables (see .env.example)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NEXUSDDI_", env_file=".env", extra="ignore")

    env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    database_url: str = f"sqlite:///{REPO_ROOT / 'ml' / 'data' / 'processed' / 'nexusddi.db'}"
    cors_origins: str = "http://localhost:5173"
    model_dir: Path = REPO_ROOT / "ml" / "models" / "artifacts"
    processed_data_dir: Path = REPO_ROOT / "ml" / "data" / "processed"
    raw_data_dir: Path = REPO_ROOT / "ml" / "data" / "raw"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
