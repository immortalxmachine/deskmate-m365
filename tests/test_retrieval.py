import numpy as np

from deskmate.llm.embeddings import HashEmbedder
from deskmate.rag.vectorstore import VectorStore


def test_index_has_chunks(store):
    assert len(store.chunks) > 100


def test_search_finds_relevant_article(bot):
    hits = bot.retrieve("OneDrive error 0x8007016a cloud file provider is not running", k=3)
    assert hits[0][0].file == "onedrive__copy-files-error-0x8007016a.md"
    assert hits[0][1] >= hits[-1][1]  # sorted best first


def test_save_and_load_roundtrip(store, settings):
    loaded = VectorStore.load(settings.index_dir)
    assert len(loaded.chunks) == len(store.chunks)
    vector = HashEmbedder().embed(["Teams presence status unknown"])[0]
    assert loaded.search(vector, 1)[0][0].chunk_id == store.search(vector, 1)[0][0].chunk_id


def test_hash_embeddings_are_normalised():
    vectors = HashEmbedder().embed(["hello world", ""])
    assert np.isclose(np.linalg.norm(vectors[0]), 1.0)
    assert np.linalg.norm(vectors[1]) == 0.0  # empty text stays a zero vector
