# Resume bullets: DeskMate

All numbers come from `eval/metrics.json` (30 hand-written questions, 10 off-topic questions) and the pytest suite.

- Built a Microsoft 365 IT-support RAG chatbot (FastAPI, Streamlit, FAISS) over 64 Microsoft Learn articles, reaching 100% retrieval hit@1 on 30 hand-written questions.
- Designed one LLM interface for Azure AI Foundry, Amazon Bedrock, Ollama and Hugging Face models, switchable by environment variable and covered by 33 offline tests.
- Cut hallucination risk with a retrieval confidence gate refusing 9/10 off-topic questions before any LLM call; prompt v2 raised citation accuracy from 3% to 13%.
- Built an LLM evaluation harness (hit-rate, keyword recall, citation accuracy, LLM judge, latency) benchmarking open-source Qwen2.5-0.5B on CPU at 10.6s median latency.
