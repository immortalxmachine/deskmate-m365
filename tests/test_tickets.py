import json

import pytest
from pydantic import ValidationError

from deskmate.tickets.extract import create_ticket, parse_ticket
from deskmate.tickets.models import SupportTicket

GOOD = {
    "product": "Teams",
    "category": "sign-in",
    "severity": "high",
    "summary": "Teams client does not load in Edge",
    "steps_tried": ["cleared cache"],
}


def test_parse_ticket_handles_code_fences():
    ticket = parse_ticket("Here you go:\n```json\n" + json.dumps(GOOD) + "\n```")
    assert ticket.product == "Teams" and ticket.steps_tried == ["cleared cache"]


def test_invalid_enum_is_rejected():
    with pytest.raises(ValidationError):
        SupportTicket(**{**GOOD, "severity": "urgent"})


class FlakyLLM:
    """Returns bad JSON first, good JSON on the retry."""

    name, model = "flaky", "flaky"

    def __init__(self):
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        return "not json" if self.calls == 1 else json.dumps(GOOD)


class BrokenLLM:
    name, model = "broken", "broken"

    def chat(self, messages):
        return '{"product": "Fax machine"}'


def test_retry_repairs_invalid_json():
    llm = FlakyLLM()
    ticket, source = create_ticket(llm, [{"role": "user", "content": "Teams won't load"}])
    assert source == "llm" and llm.calls == 2 and ticket.severity == "high"


def test_fallback_after_two_failures():
    ticket, source = create_ticket(BrokenLLM(), [{"role": "user", "content": "OneDrive sync is stuck"}])
    assert source == "fallback" and ticket.product == "OneDrive"


def test_repository_roundtrip(repo):
    saved = repo.save(SupportTicket(**GOOD), session_id="s1")
    assert saved.id > 0
    assert any(t.id == saved.id and t.summary == GOOD["summary"] for t in repo.list())
