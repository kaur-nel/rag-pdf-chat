"""Load and validate project configuration from configs/config.yaml and .env."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, model_validator

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
PLACEHOLDER_KEY = "your-key-here"


class ConfigError(Exception):
    """Raised when configuration is missing, malformed or invalid."""


class PathsConfig(BaseModel):
    raw_dir: Path
    processed_dir: Path
    vector_store_dir: Path


class ChunkingConfig(BaseModel):
    chunk_tokens: int = Field(gt=0)
    overlap_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")
        return self


class EmbeddingsConfig(BaseModel):
    model_name: str = Field(min_length=1)
    max_seq_length: int = Field(gt=2)


RetrievalMethod = Literal["dense", "dense_mmr", "bm25", "hybrid", "dense_rerank", "hybrid_rerank"]


class RetrievalConfig(BaseModel):
    method: RetrievalMethod
    top_k: int = Field(ge=1, le=50)
    mmr_lambda: float = Field(ge=0.0, le=1.0)
    candidate_pool: int = Field(ge=1, le=200)
    reranker_model: str = Field(min_length=1)
    summary_chunks: int = Field(default=8, ge=1, le=50)

    @model_validator(mode="after")
    def _pool_at_least_top_k(self) -> RetrievalConfig:
        if self.candidate_pool < self.top_k:
            raise ValueError("candidate_pool must be at least top_k")
        return self


class LLMConfig(BaseModel):
    provider: Literal["gemini", "ollama", "mock"]
    model: str = Field(min_length=1)
    max_output_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0.0, le=2.0)
    max_retries: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    # kept below the provider's per-minute limit (Gemini free tier: 15 RPM)
    requests_per_minute: int = Field(default=10, ge=1)


class LimitsConfig(BaseModel):
    max_file_mb: int = Field(gt=0)
    max_pages: int = Field(gt=0)
    max_question_chars: int = Field(gt=0)
    # per chat session; defaults keep configs written before these keys existed valid
    max_docs_per_session: int = Field(default=5, ge=1)
    max_chunks_per_session: int = Field(default=1500, ge=1)
    max_questions_per_session: int = Field(default=20, ge=1)


class MemoryConfig(BaseModel):
    """Conversation memory. Defaults keep configs written before this block existed valid."""

    max_turns: int = Field(default=6, ge=1, le=20)
    max_chars_per_turn: int = Field(default=500, ge=50, le=5000)


class AppConfig(BaseModel):
    seed: int
    paths: PathsConfig
    embeddings: EmbeddingsConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    llm: LLMConfig
    limits: LimitsConfig
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    @model_validator(mode="after")
    def _chunks_fit_embedding_model(self) -> AppConfig:
        # 2 tokens are reserved for the model's special start and end tokens
        limit = self.embeddings.max_seq_length - 2
        if self.chunking.chunk_tokens > limit:
            raise ValueError(
                f"chunk_tokens ({self.chunking.chunk_tokens}) exceeds what the embedding model "
                f"can read ({limit}); longer chunks would be silently truncated"
            )
        return self


def load_config(path: Path | None = None) -> AppConfig:
    """Read the YAML config, validate it, and resolve relative paths against the project root."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    load_dotenv(PROJECT_ROOT / ".env")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Config file must contain a YAML mapping at the top level")

    try:
        config = AppConfig(**raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid config values: {exc}") from exc

    for name in ("raw_dir", "processed_dir", "vector_store_dir"):
        value = getattr(config.paths, name)
        if not value.is_absolute():
            setattr(config.paths, name, PROJECT_ROOT / value)

    logger.debug("Loaded config from %s", config_path)
    return config


def require_api_key(provider: str) -> str:
    """Return the API key for a provider, failing fast if it is missing."""
    if provider != "gemini":
        return ""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or key == PLACEHOLDER_KEY:
        raise ConfigError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return key