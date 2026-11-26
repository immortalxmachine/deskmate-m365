"""Split cleaned documents into overlapping chunks for retrieval.

We use LangChain's RecursiveCharacterTextSplitter: it tries to split on
paragraph breaks first, then lines, then sentences, then words, so chunks
end at natural boundaries instead of mid-sentence.
"""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from deskmate.ingest.loader import Document


@dataclass
class Chunk:
    """A piece of an article. `text` is what gets embedded and shown to the LLM."""

    chunk_id: str
    text: str
    title: str
    product: str
    url: str
    file: str


def chunk_documents(docs: list[Document], chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Split each document and prefix every chunk with its title.

    Prefixing the title ("[Teams] Teams doesn't load") gives every chunk the
    article context, which noticeably helps retrieval for short chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,  # max characters per chunk (~200 tokens)
        chunk_overlap=overlap,  # repeated characters so ideas aren't cut in half
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for doc in docs:
        for i, piece in enumerate(splitter.split_text(doc.text)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.file}#{i}",
                    text=f"[{doc.product}] {doc.title}\n{piece}",
                    title=doc.title,
                    product=doc.product,
                    url=doc.url,
                    file=doc.file,
                )
            )
    return chunks
