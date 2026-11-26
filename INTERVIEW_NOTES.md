# DeskMate — interview notes

20 questions an interviewer is likely to ask, each tied to the file/function that answers it.

---

### 1. Walk me through what happens when a user sends a message.
`deskmate/rag/chain.py → DeskMate.ask()`:
1. If the message asks for a human/ticket (`HELP_PATTERN`), escalate straight away.
2. `condense()` rewrites a follow-up into a standalone question using the last N turns.
3. `retrieve()` embeds the question and pulls the top-k chunks from FAISS with cosine scores.
4. Confidence gate: if the best score `< MIN_SCORE`, return "I'm not sure — I'll raise a ticket" **without calling the LLM**.
5. Otherwise build messages = versioned system prompt + history + numbered context + question, call `provider.chat()`.
6. `citations()` maps `[n]` markers back to article titles/URLs; the turn is saved to memory.

### 2. Why RAG instead of fine-tuning?
The knowledge (troubleshooting steps) changes often and must be cited. RAG lets me update the index by re-running
`python -m deskmate.ingest.build_index`, keeps answers traceable to a source URL, and works with any model —
including small local ones. Fine-tuning teaches style, not reliable facts, and gives no citations.

### 3. How do you prepare the documents?
`deskmate/ingest/loader.py → clean_markdown()` strips the YAML front matter, docfx `:::image` tags, includes, HTML,
and link URLs (keeps link text). Metadata (title, product, Learn URL) comes from `data/sources.json`, which
`scripts/fetch_docs.py` generated while copying the articles.

### 4. How and why do you chunk?
`deskmate/ingest/chunker.py → chunk_documents()` uses LangChain `RecursiveCharacterTextSplitter`, 800 characters with
120 overlap, splitting first on `## ` headings, then paragraphs, lines, sentences. 800 chars ≈ 200 tokens: small enough
that one chunk is about one fix, big enough to hold a full numbered procedure. Overlap stops a step being cut in half.
Each chunk is prefixed with `[Product] Title` so even a short chunk carries its article context into the embedding.

### 5. What are embeddings and which model do you use?
An embedding maps text to a vector so that similar meanings are close together. Default is
`sentence-transformers/all-MiniLM-L6-v2` (`deskmate/llm/embeddings.py → LocalEmbedder`): 384 dimensions, ~90 MB,
fast on CPU, free. Vectors are L2-normalised (`_normalize`) so inner product = cosine similarity.
Tests use `HashEmbedder` (hashed bag-of-words) so CI never downloads a model.

### 6. Why FAISS and which index type?
`deskmate/rag/vectorstore.py` uses `IndexFlatIP` — exact inner-product search. The corpus is ~1k chunks, so exact search
takes well under a millisecond; approximate indexes (IVF, HNSW) only pay off at hundreds of thousands of vectors.
Metadata is stored alongside in `chunks.json`; FAISS just returns row ids.

### 7. What is tokenization and where does it matter here?
Models read tokens (sub-word pieces), not characters. It matters for (a) context limits — 4 chunks × ~200 tokens plus
prompt and history must fit the model's window; (b) cost/latency — cloud models bill per token and local CPU models
slow down with long prompts; (c) the HF provider uses `tokenizer.apply_chat_template()` (`HFLocalProvider.chat`) to turn
role/content messages into the exact token format the model was trained on, then strips the prompt tokens from the output.

### 8. How does multi-turn memory work?
`deskmate/rag/memory.py → ConversationMemory` keeps a `deque(maxlen=2*N)` per `session_id`, so only the last N turns
(default 4) are kept. Before retrieval, `DeskMate.condense()` asks the LLM to rewrite "it still doesn't work" into e.g.
"Teams presence shows Status unknown after re-signing in — what else can I try?". Without that, the search engine would
embed a question with no product or error in it.

### 9. What changed between prompt v1 and v2?
`deskmate/prompts/system_v1.md` is a three-line instruction. `system_v2.md` adds explicit rules: only use numbered
passages, never invent settings/registry keys, cause-then-numbered-steps format, cite after every step, an exact refusal
string, flag admin-only steps, and a 150-word limit. Prompts are files, so a change is a reviewable diff, and
`eval/run_eval.py --prompts v1,v2` measures the effect. With Qwen2.5-0.5B, v2 raised citation accuracy from 3% to 13% and
keyword recall from 65% to 67%, and cut in-scope refusals from 7% to 0% (`eval/metrics.json`).

### 10. How do you control hallucination?
Four layers: (1) the retrieval confidence gate in `DeskMate.ask()` refuses before the LLM can guess (it refused 9 of 10
off-topic eval questions; in-scope questions scored at least 0.66 cosine and off-topic ones mostly under 0.36, so `MIN_SCORE=0.45`);
(2) the v2 prompt forbids outside knowledge and requires citations; (3) temperature 0 in every provider;
(4) evaluation measures groundedness (LLM judge) and citation accuracy so regressions are visible. Refusals turn into a
ticket instead of a wrong answer.

### 11. How does escalation produce reliable structured data?
`deskmate/tickets/extract.py → create_ticket()` asks the LLM for JSON, extracts the first `{...}`, validates it with the
Pydantic `SupportTicket` model (`Literal` enums for product/category/severity, length limits). On failure it sends the
validation error back for one repair attempt, then falls back to a rule-based ticket. `source` records "llm" or
"fallback". Tickets are saved with SQLAlchemy in SQLite (`deskmate/tickets/db.py`).

### 12. Explain the provider abstraction.
`deskmate/llm/providers.py`: every backend implements `chat(messages) -> str` and `embed(texts)`. `get_provider()` picks one
from `LLM_PROVIDER`. The chain, API and eval never import a vendor SDK directly, so switching from local Ollama to Azure
or Bedrock is a config change, and `MockProvider` lets tests run with no network.

### 13. Azure AI Foundry vs Amazon Bedrock — what's the difference in your code?
`AzureFoundryProvider` uses the `openai` SDK's `AzureOpenAI` client against a Foundry/Azure OpenAI endpoint; you call a
*deployment name* you created, and messages are OpenAI-style. `BedrockProvider` uses `boto3` `bedrock-runtime.converse()`;
you call a *model ID*, auth is IAM, the system prompt goes in a separate `system` field and user/assistant turns must
alternate (`to_converse()` merges consecutive same-role messages). Embeddings: Azure `embeddings.create`, Bedrock Titan
via `invoke_model`. Both are fully implemented but were not run in this repo's eval because no cloud credentials were available.

### 14. Why have both Ollama and a Hugging Face provider?
Both run open-weight models locally for free. `OllamaProvider` talks to an Ollama server over REST (easiest for users).
`HFLocalProvider` runs `transformers` in-process. I used it for the evaluation (Qwen2.5-0.5B-Instruct, float32 on CPU,
about 10.6s median per answer) because Ollama could not be installed on the build machine. Same interface, so the eval script didn't change.

### 15. How did you evaluate the system?
`eval/run_eval.py` over 30 hand-written questions (`eval/questions.jsonl`), each labelled with the article that answers it
and 2 key terms. Metrics: retrieval hit-rate@1/3/5 and MRR (provider-independent), keyword recall, citation accuracy
(does an `[n]` point at a chunk from the expected article — `cites_expected()`), refusal rate, latency p50/mean, and an
LLM judge (`deskmate/prompts/judge.md`) scoring correctness and groundedness 1–5 against the reference article.
Providers that can't run are written as "not run". `eval/report.py` renders the README table and chart.

### 16. What are the weaknesses of LLM-as-judge here?
The judge is a small local model, and when it also generated the answers there is self-preference bias. Scores on a
1–5 scale from a 0.5B model are noisy. In my run it scored even the extractive baseline 4.9/5, so it barely tells answers
apart. That's why I also report deterministic metrics (keyword recall, citation accuracy,
retrieval hit-rate). With cloud access I'd use a stronger judge model and spot-check a sample by hand.

### 17. How is the API designed?
`deskmate/api/main.py → create_app()` is an app factory: tests inject a mock-backed bot and a temp DB, production builds
services lazily on the first request. Pydantic request/response models validate input (e.g. `prompt_version` must be v1/v2)
and generate the Swagger UI at `/docs`. Endpoints: `POST /chat`, `POST /ticket`, `GET /tickets`, `GET /health`.

### 18. How is it tested and shipped?
`tests/` (pytest) runs fully offline with `MockProvider` + `HashEmbedder`: ingestion, retrieval, the confidence gate,
condensing, memory window, ticket retry/fallback, every API endpoint, and provider adapters with faked SDK clients.
GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check` and `pytest` on Python 3.11 using the light
`requirements-ci.txt` (no torch). `Dockerfile` + `docker-compose.yml` run API (8010) and UI (8510).

### 19. How would you scale this to production?
Swap the in-process memory dict for Redis keyed by session; swap SQLite for Postgres; move the FAISS index to a managed
vector store (Azure AI Search / OpenSearch) once the corpus grows; add a re-ranker (cross-encoder) after retrieval;
stream tokens to the UI; add auth (Entra ID) and per-tenant document filtering; log prompts/answers for offline eval.

### 20. What are the limitations?
64 articles only (4 products, English). The evaluation set is small (30 questions) and written by me from the same
articles, so it's optimistic for out-of-scope questions. The local models are small, so answers are less polished than a
cloud model's. The confidence threshold is a single global number tuned by hand. Azure and Bedrock code paths are unit-tested
with fakes but not exercised against real endpoints here.
