"""The SupportTicket schema. Pydantic validates whatever JSON the LLM produces.

Using Literal types means an LLM answer like "severity": "urgent!!" is rejected
instead of silently landing in the database.
"""

from typing import Literal

from pydantic import BaseModel, Field

Product = Literal["Outlook", "Teams", "OneDrive", "SharePoint", "Other"]
Category = Literal["sign-in", "sync", "performance", "meetings", "sharing", "mail", "install", "other"]
Severity = Literal["low", "medium", "high", "critical"]


class SupportTicket(BaseModel):
    product: Product
    category: Category
    severity: Severity
    summary: str = Field(min_length=5, max_length=300)
    steps_tried: list[str] = Field(default_factory=list)


class TicketOut(SupportTicket):
    """A saved ticket as returned by the API (adds database fields)."""

    id: int
    created_at: str
    session_id: str
    source: str  # "llm" if the model produced valid JSON, "fallback" otherwise
