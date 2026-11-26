"""DeskMate: Microsoft 365 IT-support chatbot (RAG over Microsoft Learn articles)."""

import os

# On many-core Windows machines OpenBLAS can fail to allocate per-thread buffers.
# Capping threads (before numpy/faiss load) keeps CPU inference stable.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
