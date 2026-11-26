from deskmate.llm.providers import REFUSAL


def test_answer_has_citations(bot):
    result = bot.ask("Outlook keeps asking for my password when connecting to Microsoft 365", session_id="t1")
    assert result.confident and not result.needs_ticket
    assert result.citations and result.citations[0]["cited"]
    assert "[1]" in result.answer
    files = [c["file"] for c in result.citations]
    assert len(files) == len(set(files))  # one citation per article


def test_low_confidence_refuses_without_calling_llm(bot, monkeypatch):
    monkeypatch.setattr(bot.settings, "min_score", 0.99)
    called = []
    monkeypatch.setattr(bot.provider, "chat", lambda m: called.append(m) or "x")
    result = bot.ask("How do I bake sourdough bread?", session_id="t2")
    assert result.answer.startswith(REFUSAL)
    assert result.needs_ticket and not called


def test_help_request_escalates(bot):
    result = bot.ask("Please raise a ticket, I need a human", session_id="t3")
    assert result.needs_ticket


def test_follow_up_is_condensed_with_history(bot, monkeypatch):
    bot.ask("Teams contact presence shows status unknown", session_id="t4")
    seen = {}
    original = bot.provider.chat

    def spy(messages):
        if "standalone question" in messages[0]["content"]:
            seen["condense"] = messages[-1]["content"]
        return original(messages)

    monkeypatch.setattr(bot.provider, "chat", spy)
    bot.ask("it still does not work, what else?", session_id="t4")
    assert "presence" in seen["condense"]  # history was passed to the condense step


def test_memory_window_is_bounded(bot):
    for i in range(10):
        bot.memory.add("t5", f"q{i}", f"a{i}")
    history = bot.memory.history("t5")
    assert len(history) == bot.settings.memory_turns * 2
    assert history[-1]["content"] == "a9"


def test_prompt_versions_exist():
    from deskmate.prompts import system_prompt

    assert "raise a ticket" in system_prompt("v1")
    assert "Never" in system_prompt("v2")
