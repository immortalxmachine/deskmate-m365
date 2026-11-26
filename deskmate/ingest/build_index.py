"""CLI: load articles -> clean -> chunk -> embed -> save FAISS index.

Run:  python -m deskmate.ingest.build_index
"""

import time

from deskmate.config import get_settings
from deskmate.ingest.chunker import chunk_documents
from deskmate.ingest.loader import load_documents
from deskmate.llm.embeddings import get_embedder
from deskmate.rag.vectorstore import VectorStore


def build_index(settings=None, embedder=None) -> VectorStore:
    settings = settings or get_settings()
    docs = load_documents(settings.raw_dir, settings.sources_file)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    embedder = embedder or get_embedder(settings)
    vectors = embedder.embed([c.text for c in chunks])
    store = VectorStore(vectors.shape[1])
    store.add(chunks, vectors)
    store.save(settings.index_dir, embedder.name)
    return store


if __name__ == "__main__":
    start = time.perf_counter()
    store = build_index()
    print(f"Indexed {len(store.chunks)} chunks in {time.perf_counter() - start:.1f}s")
