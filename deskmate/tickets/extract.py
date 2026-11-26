"""Ask the LLM to fill a SupportTicket from the conversation, then validate it.

LLMs sometimes wrap JSON in ```fences``` or add a sentence before it, or pick a
value outside the allowed set. We (1) pull out the first {...} block,
(2) validate with Pydantic, (3) on failure retry once and show the model the
validation error, and (4) fall back to a simple rule-based ticket so the user
is never left without one.
"""

import json
import re

from pydantic import ValidationError

from deskmate.llm.providers import LLMProvider
from deskmate.prompts import load_prompt
from deskmate.tickets.models import SupportTicket

JSON_BLOCK = re.compile(r"\{.*\}", re.S)
PRODUCTS = ("Outlook", "Teams", "OneDrive", "SharePoint")


def parse_ticket(text: str) -> SupportTicket:
    """Extract and validate the JSON object inside an LLM reply. Raises ValueError/ValidationError."""
    match = JSON_BLOCK.search(text)
    if not match:
        raise ValueError("no JSON object found")
    return SupportTicket.model_validate(json.loads(match.group(0)))


def fallback_ticket(conversation: list[dict]) -> SupportTicket:
    """Rule-based ticket used only if the LLM fails twice."""
    text = " ".join(m["content"] for m in conversation).lower()
    product = next((p for p in PRODUCTS if p.lower() in text), "Other")
    user_msgs = [m["content"] for m in conversation if m["role"] == "user"]
    summary = (user_msgs[0] if user_msgs else "User requested IT support")[:200]
    return SupportTicket(product=product, category="other", severity="medium", summary=summary.ljust(5, "."))


def create_ticket(provider: LLMProvider, conversation: list[dict]) -> tuple[SupportTicket, str]:
    """Return (ticket, source) where source is "llm" or "fallback"."""
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in conversation) or "user: I need help."
    messages = [
        {"role": "system", "content": load_prompt("ticket") + "\nThe JSON must match the SupportTicket schema."},
        {"role": "user", "content": f"Conversation:\n{transcript}"},
    ]
    for _attempt in range(2):
        reply = provider.chat(messages)
        try:
            return parse_ticket(reply), "llm"
        except (ValueError, ValidationError) as error:
            # Show the model its own mistake and ask again (a cheap "self-repair" loop).
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"That JSON was invalid: {str(error)[:300]}. Return only corrected JSON."},
            ]
    return fallback_ticket(conversation), "fallback"
