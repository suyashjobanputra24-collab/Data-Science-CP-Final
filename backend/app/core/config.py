"""
Backend Core Configuration for FoodOps AI
Reads settings from environment variables with safe local defaults.
Never stores or exposes production secrets in frontend code.
"""

import os
from pathlib import Path
from typing import List


ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
DEFAULT_SQLITE_PATH = ROOT_DIR / "foodops.db"


class Settings:
    PROJECT_NAME: str = "FoodOps AI — Delivery Operations & Intelligence Platform"
    VERSION: str = "2.0.0"
    API_V1_PREFIX: str = "/api/v1"

    # Database: PostgreSQL in production via DATABASE_URL, SQLite locally for zero-setup dev
    DATABASE_URL: str = os.getenv(
        "FOODOPS_DATABASE_URL",
        os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"),
    )

    # JWT Security
    SECRET_KEY: str = os.getenv(
        "FOODOPS_SECRET_KEY",
        "foodops-dev-only-secret-change-in-production-9f8e7d6c5b4a",
    )
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("FOODOPS_TOKEN_EXPIRE_MINUTES", "480"))

    # CORS
    CORS_ORIGINS: List[str] = os.getenv(
        "FOODOPS_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080,http://localhost:8000",
    ).split(",")

    # Optional External LLM API (used only if configured; deterministic backend fallback always active)
    LLM_API_KEY: str = os.getenv("OPENAI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    LLM_PROVIDER: str = os.getenv("FOODOPS_LLM_PROVIDER", "deterministic_fallback")

    # Optional Redis URL (for distributed caching / queues in production)
    REDIS_URL: str = os.getenv("REDIS_URL", "")

    # Rate limiting (requests per minute per IP)
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("FOODOPS_RATE_LIMIT_RPM", "300"))


settings = Settings()
