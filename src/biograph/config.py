"""Central configuration, read from the environment or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]


class Settings(BaseSettings):
    """Runtime settings.

    Every field has a default that works offline, so a fresh clone runs without
    a database, without a language model and without network access.
    """

    model_config = SettingsConfigDict(
        env_prefix="BIOGRAPH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- storage ---
    store: str = "memory"  # "memory" | "neo4j"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "biograph-local-dev"
    neo4j_database: str = "neo4j"

    # --- language model ---
    llm: str = "extractive"  # "extractive" | "ollama"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_s: float = 120.0

    # --- embeddings ---
    embedder: str = "hashing"  # "hashing" | "sentence-transformers"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_dim: int = 384

    # --- pubmed ---
    pubmed_email: str = ""
    pubmed_api_key: str = ""

    # --- paths ---
    data_dir: Path = PROJECT_ROOT / "data"
    reports_dir: Path = PROJECT_ROOT / "reports"

    # --- retrieval ---
    top_k_documents: int = 8
    top_k_graph: int = 50
    rrf_k: int = 60

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    def ensure_dirs(self) -> None:
        for path in (self.raw_dir, self.processed_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
