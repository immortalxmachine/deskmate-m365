"""The RAG pipeline: condense -> retrieve -> confidence gate -> prompt -> LLM -> cite.

    user question
        |  (if there is history) LLM rewrites follow-up into a standalone question
        v
    embed question -> FAISS top-k chunks with cosine scores
        |  best score < MIN_SCORE?  -> refuse + suggest ticket (no LLM call, no hallucination)
        v
    system prompt (versioned) + last N turns + numbered context + question -> LLM
        v
    answer with [n] citations  -> store turn in memory
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from deskmate.llm.providers import REFUSAL, LLMProvider
from deskmate.prompts import load_prompt, system_prompt
from deskmate.rag.memory import ConversationMemory
from deskmate.rag.vectorstore import VectorStore

# Phrases that mean "I want a human / a ticket" -> escalate immediately.
HELP_PATTERN = re.compile(r"\b(raise|open|create|log)\b.*\bticket\b|\b(human|agent|technician|escalate|helpdesk)\b", re.I)


@dataclass
class ChatResult:
    answer: str
    citations: list[dict] = field(default_factory=list)
    standalone_question: str = ""
    top_score: float = 0.0
    confident: bool = True
    needs_ticket: bool = False
    latency_ms: float = 0.0


class DeskMate:
    def __init__(self, provider: LLMProvider, store: VectorStore, embedder, settings, memory=None):
        self.provider = provider
        self.store = store
        self.embedder = embedder
        self.settings = settings
        self.memory = memory or ConversationMemory(settings.memory_turns)

    # ---- step 1: condense ---------------------------------------------------
    def condense(self, question: str, history: list[dict]) -> str:
        """Rewrite a follow-up ("still broken, what next?") into a standalone search query."""
        if not history:
            return question
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history)
        messages = [
            {"role": "system", "content": load_prompt("condense")},
            {"role": "user", "content": f"Chat history:\n{transcript}\n\nFollow-up question: {question}"},
        ]
        rewritten = self.provider.chat(messages).strip()
        return rewritten or question

    # ---- step 2: retrieve ---------------------------------------------------
    def retrieve(self, query: str, k: int | None = None):
        vector = self.embedder.embed([query])[0]
        return self.store.search(vector, k or self.settings.top_k)

    @staticmethod
    def build_context(hits) -> str:
        """Number each passage so the LLM can cite it as [1], [2], ..."""
        blocks = [f"[{n}] {chunk.title} ({chunk.product})\n{chunk.text}" for n, (chunk, _) in enumerate(hits, 1)]
        return "\n\n".join(blocks)

    @staticmethod
    def citations(hits, answer: str) -> list[dict]:
        """One citation per article (deduplicated), flagging which numbers the answer actually cited."""
        cited_numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        seen, result = set(), []
        for n, (chunk, score) in enumerate(hits, 1):
            if chunk.file in seen:
                continue
            seen.add(chunk.file)
            result.append(
                {
                    "n": n,
                    "title": chunk.title,
                    "product": chunk.product,
                    "url": chunk.url,
                    "file": chunk.file,
                    "score": round(score, 3),
                    "cited": n in cited_numbers,
                }
            )
        return result

    # ---- full turn ----------------------------------------------------------
    def ask(self, question: str, session_id: str = "default", prompt_version: str | None = None) -> ChatResult:
        start = time.perf_counter()
        history = self.memory.history(session_id)

        # The user explicitly wants a person: don't make them argue with the bot.
        if HELP_PATTERN.search(question):
            answer = "Sure — I'll raise a support ticket for you. Click 'Raise ticket' and I'll fill it in from our chat."
            self.memory.add(session_id, question, answer)
            return ChatResult(answer=answer, needs_ticket=True, confident=False,
                              latency_ms=(time.perf_counter() - start) * 1000)

        standalone = self.condense(question, history)
        hits = self.retrieve(standalone)
        top_score = hits[0][1] if hits else 0.0

        # Confidence gate: weak retrieval means the docs probably don't cover it.
        if top_score < self.settings.min_score:
            answer = f"{REFUSAL}. I couldn't find this in the Microsoft 365 articles I know."
            self.memory.add(session_id, question, answer)
            return ChatResult(answer=answer, citations=[], standalone_question=standalone, top_score=top_score,
                              confident=False, needs_ticket=True, latency_ms=(time.perf_counter() - start) * 1000)

        messages = [{"role": "system", "content": system_prompt(prompt_version or self.settings.prompt_version)}]
        messages += history
        messages.append({"role": "user", "content": f"Context:\n{self.build_context(hits)}\n\nQuestion: {standalone}"})
        answer = self.provider.chat(messages).strip()

        self.memory.add(session_id, question, answer)
        refused = "raise a ticket" in answer.lower()
        return ChatResult(
            answer=answer,
            citations=[] if refused else self.citations(hits, answer),
            standalone_question=standalone,
            top_score=top_score,
            confident=not refused,
            needs_ticket=refused,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
