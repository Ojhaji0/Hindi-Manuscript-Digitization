"""
Application settings.

Every value can be overridden with an environment variable prefixed with
``MANUSCRIPT_`` (for example ``MANUSCRIPT_WORKERS=8``) or through a ``.env``
file in the working directory. See ``.env.example`` for the full list.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional, cast

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})


# Placeholder for a path that model_post_init derives from data_dir. Typed as a
# Path because no Settings object ever exposes it as None.
_DERIVED = cast(Path, None)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MANUSCRIPT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage locations. Paths left unset are derived from data_dir after loading,
    # so every path below is a real Path once a Settings object exists.
    data_dir: Path = Path("data")
    db_path: Path = Field(default=_DERIVED, validate_default=False)
    cache_db_path: Path = Field(default=_DERIVED, validate_default=False)
    processing_log_path: Path = Field(default=_DERIVED, validate_default=False)
    best_params_path: Path = Field(default=_DERIVED, validate_default=False)
    # Any SQLAlchemy URL, e.g. postgresql+psycopg://user:pass@host/db. Unset means
    # the SQLite file at db_path.
    database_url: Optional[str] = None

    # Google Cloud
    google_credentials: Optional[Path] = Field(
        default=None,
        validation_alias=AliasChoices(
            "MANUSCRIPT_GOOGLE_CREDENTIALS", "GOOGLE_APPLICATION_CREDENTIALS"
        ),
    )

    # OCR engine
    ocr_backend: Literal["google", "tesseract"] = "google"
    ocr_max_retries: int = Field(default=3, ge=1, le=10)
    tesseract_lang: str = "hin"
    tesseract_cmd: Optional[str] = None

    # Pipeline behaviour
    workers: int = Field(default=4, ge=1, le=64)
    use_cache: bool = True
    use_preprocessing: bool = True
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # Web API
    # Every endpoint except /health needs this key in an X-API-Key header.
    api_key: Optional[SecretStr] = None
    # Without a key the API refuses requests, because the records hold people's
    # names, castes and family links. Set true only for synthetic demo data.
    api_open: bool = False
    max_upload_mb: int = Field(default=15, ge=1, le=200)

    # Logging
    log_level: str = "INFO"
    log_json: bool = False

    def model_post_init(self, __context: Any) -> None:
        defaults = {
            "db_path": "manuscripts.db",
            "cache_db_path": "ocr_cache.db",
            "processing_log_path": "processing_log.csv",
            "best_params_path": "best_params.json",
        }
        for attr, file_name in defaults.items():
            if getattr(self, attr) is None:
                setattr(self, attr, self.data_dir / file_name)

        # Google client libraries read credentials from this variable.
        if self.google_credentials and not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(self.google_credentials)

    def ensure_data_dir(self) -> None:
        for path in (
            self.db_path,
            self.cache_db_path,
            self.processing_log_path,
            self.best_params_path,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def has_google_credentials(self) -> bool:
        return bool(os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_data_dir()
    return settings
