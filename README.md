# DeskMate: Microsoft 365 IT-support chatbot

[![CI](https://github.com/immortalxmachine/deskmate-m365/actions/workflows/ci.yml/badge.svg)](https://github.com/immortalxmachine/deskmate-m365/actions/workflows/ci.yml)

![DeskMate demo](docs/screenshots/demo.gif)

DeskMate answers Outlook, Teams, OneDrive and SharePoint support questions. It uses **retrieval-augmented generation (RAG)**
over 64 real Microsoft Learn troubleshooting articles. Every answer cites its source articles. When the bot isn't confident,
it says *"I'm not sure — I'll raise a ticket"* and fills a validated support ticket.

You can switch the language model with one environment variable: **Azure AI Foundry**, **Amazon Bedrock**, a local open-source
model (**Ollama** or **Hugging Face transformers**), or a **mock** for tests.

## Screenshots

| | |
|---|---|
| ![Chat](docs/screenshots/01-chat.png) | ![Ticket](docs/screenshots/02-ticket.png) |
| **Chat with citations:** the Streamlit UI answers from retrieved articles and links each cited source | **Escalation:** the LLM fills a Pydantic-validated `SupportTicket`, which is saved to SQLite |
| ![Swagger](docs/screenshots/03-api-docs.png) | ![Eval](docs/screenshots/04-eval.png) |
| **API:** Swagger `/docs` showing a real `POST /chat` response | **Evaluation:** chart produced by `eval/report.py` from `eval/metrics.json` |
| ![CI](docs/screenshots/05-ci.png) | |
| **CI:** GitHub Actions running ruff and pytest | |

All images are real captures of this code running locally (Playwright), made with `scripts/capture.py`.
The local CPU model takes about 5 to 25 seconds per answer, so `demo.gif` is sped up 4.5x.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion (offline)"]
        A[data/raw/*.md<br/>Microsoft Learn articles] --> B[clean_markdown<br/>loader.py]
        B --> C[RecursiveCharacterTextSplitter<br/>800 chars / 120 overlap]
        C --> D[all-MiniLM-L6-v2<br/>embeddings]
        D --> E[(FAISS IndexFlatIP<br/>+ chunks.json)]
    end
    subgraph Chat["Per message: deskmate/rag/chain.py"]
        U[User] --> UI[Streamlit UI :8510]
        UI --> API[FastAPI :8010]
        API --> M[Memory<br/>last N turns]
        M --> Q[Condense follow-up<br/>to standalone question]
        Q --> R[Retrieve top-k]
        E --> R
        R --> G{best score<br/>≥ MIN_SCORE?}
        G -- no --> T[Refuse and offer ticket]
        G -- yes --> P[Versioned prompt<br/>system_v1 / v2]
        P --> L[LLM provider]
        L --> ANS[Answer + citations]
    end
    subgraph Providers["deskmate/llm/providers.py"]
        L -.-> AZ[Azure AI Foundry]
        L -.-> BR[Amazon Bedrock]
        L -.-> OL[Ollama]
        L -.-> HF[HF transformers]
        L -.-> MK[Mock]
    end
    T --> TK[LLM fills SupportTicket JSON<br/>Pydantic validation + retry]
    TK --> DB[(SQLite via SQLAlchemy)]
```

| Folder | What it does |
|---|---|
| `deskmate/ingest/` | Loads, cleans and chunks the markdown, then embeds it and builds the FAISS index (`python -m deskmate.ingest.build_index`) |
| `deskmate/llm/providers.py` | One interface, `chat(messages) -> str` and `embed(texts)`, with Azure / Bedrock / Ollama / HF / Mock providers |
| `deskmate/llm/embeddings.py` | Local sentence-transformers embeddings, a hashing embedder for CI, or the provider's own embeddings |
| `deskmate/prompts/` | Versioned prompts: `system_v1.md`, `system_v2.md`, `condense.md`, `ticket.md`, `judge.md` |
| `deskmate/rag/` | Vector store, conversation memory, and the RAG chain with a confidence gate and citations |
| `deskmate/tickets/` | `SupportTicket` Pydantic model, LLM extraction with retry and fallback, SQLAlchemy repository |
| `deskmate/api/main.py` | FastAPI: `POST /chat`, `POST /ticket`, `GET /tickets`, `GET /health` |
| `ui/app.py` | Streamlit chat UI with citations and a "Raise ticket" button |
| `eval/` | Hand-written question sets, evaluation runner, and the report/chart |
| `tests/` | Offline pytest suite (MockProvider + HashEmbedder, so no network or model downloads) |

## Evaluation

The eval uses 30 **hand-written** questions (`eval/questions.jsonl`). I wrote each one from a source article, and each is
labelled with the article that answers it and two key terms. There are also 10 off-topic questions (`eval/out_of_scope.jsonl`)
that the bot should refuse. Run it with `python -m eval.run_eval` and render the results with `python -m eval.report`.

**Retrieval** (all-MiniLM-L6-v2, 419 chunks, top-k 4): hit@1 **100%**, hit@3 100%,
hit@5 100%, MRR 1.00. The questions name the symptom or error code, so this set is easy for retrieval; read it
as a sanity check, not a benchmark.

**Answers** (from `eval/metrics.json`, generated 2026-11-26; judge = Qwen/Qwen2.5-0.5B-Instruct):

| Provider | Model | Prompt | Keyword recall | Citation acc. | Refusals | Judge correct. (1-5) | Judge grounded. (1-5) | Out-of-scope refused | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| hf | Qwen/Qwen2.5-0.5B-Instruct | v1 | 65% | 3% | 7% | 4.85 | 4.96 | 100% | 11.9s |
| hf | Qwen/Qwen2.5-0.5B-Instruct | v2 | 67% | 13% | 0% | 4.93 | 4.96 | 90% | 10.6s |
| mock | mock-extractive | v1 | 42% | 100% | 0% | 4.92 | 4.83 | 90% | 0.1s |
| mock | mock-extractive | v2 | 42% | 100% | 0% | 4.92 | 4.83 | 90% | 0.0s |
| azure | — | — | not run | not run | not run | not run | not run | not run | not run |
| bedrock | — | — | not run | not run | not run | not run | not run | not run | not run |
| ollama | — | — | not run | not run | not run | not run | not run | not run | not run |

How to read the table:
- `hf` is the open-source **Qwen2.5-0.5B-Instruct**, run locally on CPU through Hugging Face transformers. Ollama could not be
  installed on the build machine, so the Ollama row is **not run**. Azure AI Foundry and Bedrock are **not run** because no
  cloud credentials were available. Nothing in the table is estimated.
- `mock` is an extractive baseline. It copies the first sentences of the top passage and always cites `[1]`, so its citation
  accuracy is 100% by construction. It also shows how much keyword recall you get with no generation at all.
- **Prompt v1 vs v2:** with v2, keyword recall rose from 65% to 67%, citation accuracy from 3% to 13%, and in-scope refusals
  fell from 7% to 0%. The 0.5B model still rarely writes `[n]` markers, which is the main gap a larger model would close.
- **Out-of-scope:** the retrieval confidence gate (`MIN_SCORE=0.45`) refuses 9 of the 10 off-topic questions
  before any LLM call. With v1 the model also declined the 10th.
- **LLM judge caveat:** the 0.5B judge gives nearly every answer about 4.9/5, including the extractive baseline. Its scores are
  not discriminative, so use keyword recall and citation accuracy to compare runs. `judged_n` in `metrics.json` counts the
  verdicts the judge could parse (24 to 27 of 30).


## How to run

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                                   # choose LLM_PROVIDER here
python -m deskmate.ingest.build_index                  # builds data/index/ (first run downloads MiniLM, ~90 MB)
uvicorn deskmate.api.main:app --port 8010              # API + Swagger at http://localhost:8010/docs
streamlit run ui/app.py --server.port 8510             # UI at http://localhost:8510
```

**Local open-source only (no keys):**
- Ollama: install Ollama, run `ollama pull llama3.2:3b`, and set `LLM_PROVIDER=ollama`.
- Without Ollama: set `LLM_PROVIDER=hf`. This runs `Qwen/Qwen2.5-0.5B-Instruct` in-process on CPU (~1 GB download).

**Cloud:**
- Azure AI Foundry: deploy a chat model (for example gpt-4o-mini) in a Foundry project. Then set `LLM_PROVIDER=azure` and
  `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`.
- Amazon Bedrock: enable model access (for example Amazon Nova Lite) in your region. Then set `LLM_PROVIDER=bedrock`,
  `AWS_REGION`, `BEDROCK_MODEL_ID` and the usual AWS credentials.

**Docker:** run `docker compose up --build`. The API is on port 8010 and the UI on 8510; the compose project is named `deskmate`.
The API container reaches an Ollama server on the host through `host.docker.internal`.

**Tests:** run `ruff check . && pytest -q`. These run fully offline. CI uses `requirements-ci.txt`, which has no torch.

## Data sources and license

`data/raw/` holds 64 unmodified Microsoft Learn troubleshooting articles: 16 each for Outlook, Teams, OneDrive and SharePoint
Online. They come from the public repo [MicrosoftDocs/SupportArticles-docs](https://github.com/MicrosoftDocs/SupportArticles-docs),
which is licensed **CC BY 4.0** (© Microsoft). The full list, with repo paths and Learn URLs (each checked for HTTP 200), is in
[`data/SOURCES.md`](data/SOURCES.md). The older `OfficeDocs-Support` repo no longer exists on GitHub; its content now lives in
`SupportArticles-docs`.

## Limitations

- The corpus is small: 64 English articles. The eval set is small too, and it is in-domain because I wrote the questions from
  the same articles. Retrieval numbers are therefore optimistic.
- The LLM judge is a small local model. When it also generated the answers, it may favour them. Read the judge scores
  together with the deterministic metrics.
- The Azure AI Foundry and Bedrock providers are implemented and unit-tested with faked SDK clients. They are **not run** in
  the eval because no cloud credentials were available.

See [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md) for a design walkthrough.
