"""Shared fixtures. Everything runs offline: MockProvider + HashEmbedder, temp index and DB."""

import pytest
from fastapi.testclient import TestClient

from deskmate.api.main import create_app
from deskmate.config import Settings
from deskmate.ingest.build_index import build_index
from deskmate.llm.embeddings import HashEmbedder
from deskmate.llm.providers import MockProvider
from deskmate.rag.chain import DeskMate
from deskmate.tickets.db import TicketRepository


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("deskmate")
    s = Settings()
    s.embed_provider = "hash"
    s.llm_provider = "mock"
    s.index_dir = tmp / "index"
    s.db_url = f"sqlite:///{tmp / 'tickets.db'}"
    s.min_score = 0.05  # hash embeddings give lower cosine scores than MiniLM
    s.prompt_version = "v2"
    s.memory_turns = 4
    return s


@pytest.fixture(scope="session")
def store(settings):
    return build_index(settings, HashEmbedder())


@pytest.fixture()
def bot(settings, store):
    return DeskMate(MockProvider(), store, HashEmbedder(), settings)


@pytest.fixture()
def repo(settings):
    return TicketRepository(settings.db_url)


@pytest.fixture()
def client(bot, repo):
    return TestClient(create_app(bot, repo))
