from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    llm_provider: Literal["azure", "openai"] = "azure"
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_key: Optional[str] = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = "gpt-4o-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    openai_api_key: Optional[str] = None
    openai_chat_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0

    # Retrieval
    retriever: Literal["local", "azure"] = "local"
    azure_search_endpoint: Optional[str] = None
    azure_search_api_key: Optional[str] = None
    azure_search_index: str = "compliance-policies"
    retrieval_top_k: int = 4
    policies_dir: Path = ROOT / "policies"

    # Azure AI Video Indexer (ARM-based account)
    azure_subscription_id: Optional[str] = None
    azure_resource_group: Optional[str] = None
    video_indexer_account_name: Optional[str] = None
    video_indexer_account_id: Optional[str] = None
    video_indexer_location: str = "eastus"
    video_indexer_timeout_s: int = 1800
    video_indexer_poll_s: int = 10

    # Cost tracking, USD per 1M tokens (optional)
    price_input_per_1m: Optional[float] = None
    price_output_per_1m: Optional[float] = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
