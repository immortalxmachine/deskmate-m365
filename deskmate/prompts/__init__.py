"""Versioned prompt templates live next to this file as markdown.

Keeping prompts in files (not Python strings) means a prompt change is a
reviewable diff and versions (system_v1 vs system_v2) can be A/B evaluated.
"""

from pathlib import Path

PROMPT_DIR = Path(__file__).parent


def load_prompt(name: str) -> str:
    """Load e.g. load_prompt("system_v2") -> contents of system_v2.md."""
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def system_prompt(version: str) -> str:
    """Return the answer-generation system prompt for a version like "v1" or "v2"."""
    return load_prompt(f"system_{version}")
