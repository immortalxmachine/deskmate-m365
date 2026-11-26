"""A minimal FAISS vector store: vectors in a FAISS index, metadata in a JSON file.

We use IndexFlatIP (exact inner-product search). Because every vector is
normalised to length 1, inner product equals cosine similarity, so scores are
in [-1, 1] and easy to threshold. With a few thousand chunks, exact search is
instant, so no approximate index (IVF/HNSW) is needed.
"""

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from deskmate.ingest.chunker import Chunk


class VectorStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Add chunks and their (already normalised) embedding vectors."""
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return the k most similar chunks with their cosine scores, best first."""
        scores, ids = self.index.search(np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32"), k)
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0], strict=False) if i != -1]

    def save(self, folder: Path, embedder_name: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        meta = {"embedder": embedder_name, "chunks": [asdict(c) for c in self.chunks]}
        (folder / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "VectorStore":
        index = faiss.read_index(str(folder / "index.faiss"))
        meta = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        store = cls(index.d)
        store.index = index
        store.chunks = [Chunk(**c) for c in meta["chunks"]]
        store.embedder_name = meta.get("embedder", "")
        return store
