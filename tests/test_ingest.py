from deskmate.ingest.chunker import chunk_documents
from deskmate.ingest.loader import Document, clean_markdown, extract_title, load_documents

RAW = """---
title: Teams doesn't load
ms.date: 03/02/2026
---
# Teams doesn't load

> [!NOTE]
> Read the [docs](https://example.com/page).

:::image type="content" source="a.png" alt-text="x":::

Step one.
"""


def test_clean_markdown_strips_publishing_syntax():
    text = clean_markdown(RAW)
    assert "ms.date" not in text  # front matter removed
    assert ":::image" not in text
    assert "https://example.com" not in text and "docs" in text  # link text kept, URL dropped
    assert "[!NOTE]" not in text
    assert text.startswith("# Teams doesn't load")


def test_extract_title():
    assert extract_title(RAW) == "Teams doesn't load"


def test_load_documents_reads_real_corpus(settings):
    docs = load_documents(settings.raw_dir, settings.sources_file)
    assert len(docs) >= 40
    assert {d.product for d in docs} == {"Outlook", "Teams", "OneDrive", "SharePoint"}
    assert all(d.url.startswith("https://learn.microsoft.com/") for d in docs)


def test_chunks_carry_metadata_and_respect_size():
    doc = Document(text="word " * 2000, title="T", product="Teams", url="u", file="f.md")
    chunks = chunk_documents([doc], chunk_size=500, overlap=50)
    assert len(chunks) > 5
    assert all(c.text.startswith("[Teams] T\n") for c in chunks)
    assert all(len(c.text) <= 500 + len("[Teams] T\n") for c in chunks)
    assert chunks[0].chunk_id == "f.md#0"
