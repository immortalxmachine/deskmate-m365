"""Central settings for DeskMate.

Every value comes from an environment variable (loaded from `.env` if present),
so the same code runs locally, in Docker and in CI without edits.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env once at import time. Real environment variables win over the file.
load_dotenv()

# Project root = the folder that contains the `deskmate/` package.
ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    """Small helper: read an env var with a default."""
    return os.getenv(name, default)


@dataclass
class Settings:
    # Which chat model backend to use: ollama | azure | bedrock | hf | mock
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    # Which embedding backend to use: local (sentence-transformers) | hash (tests) | provider
    embed_provider: str = field(default_factory=lambda: _env("EMBED_PROVIDER", "local"))
    embed_model: str = field(
        default_factory=lambda: _env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    # Paths
    raw_dir: Path = field(default_factory=lambda: Path(_env("RAW_DIR", str(ROOT / "data" / "raw"))))
    index_dir: Path = field(
        default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT / "data" / "index")))
    )
    sources_file: Path = field(default_factory=lambda: ROOT / "data" / "sources.json")
    db_url: str = field(
        default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'tickets.db'}")
    )

    # RAG knobs
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    # Cosine similarity below this => "not confident" => offer a ticket instead of guessing.
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.45")))
    # How many past user/assistant turns to keep in memory.
    memory_turns: int = field(default_factory=lambda: int(_env("MEMORY_TURNS", "4")))
    prompt_version: str = field(default_factory=lambda: _env("PROMPT_VERSION", "v2"))


def get_settings() -> Settings:
    """Return a fresh Settings object (fresh so tests can monkeypatch env vars)."""
    return Settings()
