"""Runtime configuration from environment variables (names only in
.env.example; no secret values are committed)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    database_url: str = "sqlite:///./demo.db"
    redis_url: str = ""
    jwt_secret: str = "demo-only-secret-change-me"
    llm_provider: str = "mock"  # mock | openai-compatible
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "mock-extractive"
    embedding_provider: str = "hashing"  # hashing | openai-compatible
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "hashing-256"
    embedding_dim: int = 256
    reranker_provider: str = "lexical"  # lexical | external (documented)
    reranker_model: str = "lexical-overlap"
    max_upload_mb: int = 20
    # Example prices for cost *estimation* only (USD per 1k tokens).
    # Mock mode does not call a paid API; these make the estimator visible.
    price_input_per_1k_usd: float = 0.00015
    price_output_per_1k_usd: float = 0.00060
    # Minimum IDF-weighted query coverage of the best chunk to answer;
    # below this the agent says «در اسناد مجاز پیدا نشد» instead of guessing.
    grounding_min_overlap: float = 0.45

    @classmethod
    def from_env(cls) -> Settings:
        def _int(name: str, default: int) -> int:
            try:
                return int(os.environ.get(name, default))
            except ValueError:
                return default

        def _float(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, default))
            except ValueError:
                return default

        return cls(
            database_url=os.environ.get("DATABASE_URL", cls.database_url),
            redis_url=os.environ.get("REDIS_URL", ""),
            jwt_secret=os.environ.get("JWT_SECRET", cls.jwt_secret),
            llm_provider=os.environ.get("LLM_PROVIDER", "mock"),
            llm_base_url=os.environ.get("LLM_BASE_URL", ""),
            llm_api_key=os.environ.get("LLM_API_KEY", ""),
            llm_model=os.environ.get("LLM_MODEL", "mock-extractive"),
            embedding_provider=os.environ.get("EMBEDDING_PROVIDER", "hashing"),
            embedding_base_url=os.environ.get("EMBEDDING_BASE_URL", ""),
            embedding_api_key=os.environ.get("EMBEDDING_API_KEY", ""),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "hashing-256"),
            embedding_dim=_int("EMBEDDING_DIM", 256),
            reranker_provider=os.environ.get("RERANKER_PROVIDER", "lexical"),
            reranker_model=os.environ.get("RERANKER_MODEL", "lexical-overlap"),
            max_upload_mb=_int("MAX_UPLOAD_MB", 20),
            price_input_per_1k_usd=_float("LLM_PRICE_INPUT_PER_1K_USD", 0.00015),
            price_output_per_1k_usd=_float("LLM_PRICE_OUTPUT_PER_1K_USD", 0.00060),
            grounding_min_overlap=_float("GROUNDING_MIN_OVERLAP", 0.45),
        )


settings = Settings.from_env()
