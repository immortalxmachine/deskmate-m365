"""FastAPI service exposing the chatbot.

    POST /chat      ask a question (multi-turn via session_id)
    POST /ticket    turn the conversation into a validated SupportTicket and save it
    GET  /tickets   list saved tickets
    GET  /health    liveness + which provider/model is active

Run:  uvicorn deskmate.api.main:app --port 8010
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from deskmate.config import get_settings
from deskmate.ingest.build_index import build_index
from deskmate.llm.embeddings import get_embedder
from deskmate.llm.providers import get_provider
from deskmate.rag.chain import DeskMate
from deskmate.rag.vectorstore import VectorStore
from deskmate.tickets.db import TicketRepository
from deskmate.tickets.extract import create_ticket
from deskmate.tickets.models import TicketOut


# ---- request / response schemas (these also generate the Swagger docs) -------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, examples=["Outlook keeps asking for my password"])
    session_id: str = Field(default="default", max_length=64)
    prompt_version: Literal["v1", "v2"] | None = None


class Citation(BaseModel):
    n: int
    title: str
    product: str
    url: str
    file: str
    score: float
    cited: bool


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    standalone_question: str
    top_score: float
    confident: bool
    needs_ticket: bool
    latency_ms: float


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class TicketRequest(BaseModel):
    session_id: str = "default"
    # Optional explicit transcript; otherwise the server-side memory for session_id is used.
    conversation: list[Message] | None = None


def build_services(settings=None):
    """Wire provider + embedder + index + DB together. Builds the index on first run."""
    settings = settings or get_settings()
    provider = get_provider(settings.llm_provider)
    embedder = get_embedder(settings, provider)
    if (settings.index_dir / "index.faiss").exists():
        store = VectorStore.load(settings.index_dir)
    else:
        store = build_index(settings, embedder)
    bot = DeskMate(provider, store, embedder, settings)
    return bot, TicketRepository(settings.db_url)


def create_app(bot: DeskMate | None = None, repo: TicketRepository | None = None) -> FastAPI:
    """App factory. Tests pass in a bot/repo built with MockProvider; production builds them lazily."""
    app = FastAPI(title="DeskMate API", version="1.0.0",
                  description="Microsoft 365 IT-support chatbot (RAG over Microsoft Learn troubleshooting articles).")
    app.state.bot, app.state.repo = bot, repo

    def services(request: Request) -> tuple[DeskMate, TicketRepository]:
        if request.app.state.bot is None:  # lazy so `import` stays fast
            request.app.state.bot, request.app.state.repo = build_services()
        return request.app.state.bot, request.app.state.repo

    @app.get("/health")
    def health(request: Request):
        bot, _ = services(request)
        return {
            "status": "ok",
            "provider": bot.provider.name,
            "model": bot.provider.model,
            "chunks": len(bot.store.chunks),
            "prompt_version": bot.settings.prompt_version,
        }

    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request):
        bot, _ = services(request)
        return asdict(bot.ask(body.message, body.session_id, body.prompt_version))

    @app.post("/ticket", response_model=TicketOut)
    def ticket(body: TicketRequest, request: Request):
        bot, repo = services(request)
        if body.conversation:
            conversation = [m.model_dump() for m in body.conversation]
        else:
            conversation = bot.memory.history(body.session_id)
        support_ticket, source = create_ticket(bot.provider, conversation)
        return repo.save(support_ticket, body.session_id, source)

    @app.get("/tickets", response_model=list[TicketOut])
    def tickets(request: Request, limit: int = 50):
        _, repo = services(request)
        return repo.list(limit)

    return app


app = create_app()
