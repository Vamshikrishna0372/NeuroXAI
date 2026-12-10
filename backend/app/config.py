"""Application configuration for the standalone NeuroXAI backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "NeuroXAI Clinical Diagnostics API"
    APP_VERSION: str = "1.0.0"

    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB_NAME: str = "neuroxai"

    JWT_SECRET: str = "neuroxai-dev-jwt-secret-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 720
    GOOGLE_CLIENT_ID: str = ""

    ARTIFACTS_DIR: Path = BACKEND_ROOT / "artifacts"
    UPLOADS_DIR: Path = BACKEND_ROOT / "uploads"

    FRONTEND_ORIGINS: str = (
        "https://neuro-xai-five.vercel.app,"
        "http://localhost:5173,"
        "http://127.0.0.1:5173,"
        "http://localhost:4173,"
        "http://127.0.0.1:4173"
    )
    CORS_ORIGINS: str = ""

    @field_validator("GOOGLE_CLIENT_ID", mode="before")
    @classmethod
    def _clean_google_client_id(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip().strip("\"'")

    @field_validator("ARTIFACTS_DIR", "UPLOADS_DIR", mode="before")
    @classmethod
    def _resolve_backend_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = (BACKEND_ROOT / path).resolve()
        return path

    @property
    def raw_uploads_dir(self) -> Path:
        return self.UPLOADS_DIR / "raw"

    @property
    def clahe_uploads_dir(self) -> Path:
        return self.UPLOADS_DIR / "clahe"

    @property
    def gradcam_uploads_dir(self) -> Path:
        return self.UPLOADS_DIR / "gradcam"

    @property
    def cors_origins(self) -> List[str]:
        raw_sources = [self.FRONTEND_ORIGINS, self.CORS_ORIGINS]
        origins: List[str] = []
        for source in raw_sources:
            for item in source.split(","):
                cleaned = item.strip().strip("\"'").rstrip("/")
                if cleaned and cleaned not in origins:
                    origins.append(cleaned)
        return origins

    @property
    def cors_origins_list(self) -> List[str]:
        return self.cors_origins

    def ensure_directories(self) -> None:
        """Create required artifacts and upload subdirectories if missing."""
        self.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        self.raw_uploads_dir.mkdir(parents=True, exist_ok=True)
        self.clahe_uploads_dir.mkdir(parents=True, exist_ok=True)
        self.gradcam_uploads_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
