"""Load and clean the Microsoft Learn markdown articles in data/raw/.

Each article is a markdown file with a YAML "front matter" header. We keep the
human-readable text and drop publishing-only syntax (image tags, includes,
link URLs) so the embedding model only sees useful words.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    """One cleaned article plus the metadata we want to show as a citation."""

    text: str
    title: str
    product: str
    url: str
    file: str


# --- regexes used by clean_markdown -------------------------------------------
FRONT_MATTER = re.compile(r"^---\n.*?\n---\n", re.S)  # YAML header at top of file
TITLE_LINE = re.compile(r"^title:\s*(.+)$", re.M)
IMAGE_TAG = re.compile(r":::image.*?:::", re.S)  # :::image type="content" ... :::
DOCFX_TAG = re.compile(r":::[a-z-]*.*?:::", re.S)  # other docfx blocks
INCLUDE = re.compile(r"\[!INCLUDE[^\]]*\]\([^)]*\)")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")  # ![alt](src)
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")  # [text](url) -> text
ALERT = re.compile(r"\[!(NOTE|IMPORTANT|WARNING|TIP|CAUTION|div[^\]]*)\]", re.I)
KB_LINE = re.compile(r"^_Original (KB|product).*$", re.M)
HTML_TAG = re.compile(r"<[^>]+>")
MANY_BLANKS = re.compile(r"\n{3,}")


def extract_title(raw: str) -> str:
    """Return the `title:` value from the front matter (or an empty string)."""
    match = TITLE_LINE.search(raw)
    return match.group(1).strip().strip("'\"") if match else ""


def clean_markdown(raw: str) -> str:
    """Turn a docs markdown file into plain-ish text that keeps headings and lists."""
    text = raw.replace("\r\n", "\n")
    text = FRONT_MATTER.sub("", text, count=1)
    for pattern in (IMAGE_TAG, DOCFX_TAG, INCLUDE, HTML_COMMENT, MD_IMAGE, KB_LINE):
        text = pattern.sub("", text)
    text = MD_LINK.sub(r"\1", text)  # keep link text, drop the URL
    text = ALERT.sub("", text)
    text = HTML_TAG.sub(" ", text)
    text = text.replace("&nbsp;", " ")
    # Lines that are only a quote marker (">") carry no information.
    lines = [ln.rstrip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln.strip() not in (">",)]
    text = "\n".join(lines)
    return MANY_BLANKS.sub("\n\n", text).strip()


def load_sources(sources_file: Path) -> dict[str, dict]:
    """Map file name -> {title, product, url, ...} from data/sources.json."""
    if not sources_file.exists():
        return {}
    rows = json.loads(sources_file.read_text(encoding="utf-8"))
    return {row["file"]: row for row in rows}


def load_documents(raw_dir: Path, sources_file: Path) -> list[Document]:
    """Read every .md file in raw_dir and return cleaned Document objects."""
    sources = load_sources(sources_file)
    docs: list[Document] = []
    for path in sorted(raw_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta = sources.get(path.name, {})
        # File names look like "teams__sign-in-loop.md" -> product prefix before "__".
        product = meta.get("product") or path.name.split("__")[0].title()
        docs.append(
            Document(
                text=clean_markdown(raw),
                title=meta.get("title") or extract_title(raw) or path.stem,
                product=product,
                url=meta.get("url", ""),
                file=path.name,
            )
        )
    return docs
