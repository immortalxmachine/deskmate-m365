"""Embedding backends: text -> fixed-size vector.

- LocalEmbedder: sentence-transformers all-MiniLM-L6-v2 (384 dims, runs on CPU).
- HashEmbedder: a tiny bag-of-words hashing trick with no model download.
  Used in tests and CI so they never touch the network.
"""

import hashlib
import re

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic lexical embedding: each word is hashed into one of `dim` buckets."""

    name = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in TOKEN.findall(text.lower()):
                # md5 is stable across runs (Python's hash() is randomised per process).
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                vectors[row, bucket] += 1.0
        return _normalize(vectors)


class LocalEmbedder:
    """Wraps a sentence-transformers model. Imported lazily so CI never needs torch."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, keep it local

        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=32, show_progress_bar=False)
        return _normalize(np.asarray(vectors, dtype="float32"))


class ProviderEmbedder:
    """Use the chat provider's own embedding endpoint (Azure / Bedrock / Ollama)."""

    def __init__(self, provider):
        self.provider = provider
        self.name = f"{provider.name}-embeddings"

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self.provider.embed(texts), dtype="float32"))


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1 so inner product == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def get_embedder(settings, provider=None):
    """Pick an embedder from settings.embed_provider."""
    kind = settings.embed_provider
    if kind == "hash":
        return HashEmbedder()
    if kind == "provider":
        if provider is None:
            raise ValueError("EMBED_PROVIDER=provider needs a chat provider instance")
        return ProviderEmbedder(provider)
    return LocalEmbedder(settings.embed_model)
