import io
import json
import sys
import types

import pytest

from deskmate.llm import providers
from deskmate.llm.providers import BedrockProvider, MockProvider, get_provider


def test_unknown_provider():
    with pytest.raises(ValueError):
        get_provider("gpt-banana")


def test_mock_embed_shape():
    vectors = MockProvider().embed(["a b", "c"])
    assert len(vectors) == 2 and len(vectors[0]) == 384


def test_bedrock_converse_format_merges_roles():
    system, turns = BedrockProvider.to_converse(
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": "c"},
        ]
    )
    assert system == [{"text": "S"}]
    assert [t["role"] for t in turns] == ["user", "assistant"]
    assert turns[0]["content"][0]["text"] == "a\n\nb"


def test_bedrock_chat_uses_converse(monkeypatch):
    class FakeClient:
        def converse(self, **kwargs):
            self.kwargs = kwargs
            return {"output": {"message": {"content": [{"text": "hello"}]}}}

        def invoke_model(self, modelId, body):
            return {"body": io.BytesIO(json.dumps({"embedding": [0.1, 0.2]}).encode())}

    fake = FakeClient()
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **k: fake))
    provider = BedrockProvider()
    assert provider.chat([{"role": "user", "content": "hi"}]) == "hello"
    assert fake.kwargs["inferenceConfig"]["temperature"] == 0
    assert provider.embed(["x"]) == [[0.1, 0.2]]


def test_azure_chat(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")

    class FakeAzure:
        def __init__(self, **kwargs):
            message = types.SimpleNamespace(content="ok")
            reply = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda **k: reply))

    fake_openai = types.SimpleNamespace(AzureOpenAI=FakeAzure)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    assert providers.AzureFoundryProvider().chat([{"role": "user", "content": "hi"}]) == "ok"


def test_ollama_chat(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "local answer"}}

    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, payload=json)
        return FakeResponse()

    monkeypatch.setattr(providers.requests, "post", fake_post)
    answer = providers.OllamaProvider().chat([{"role": "user", "content": "hi"}])
    assert answer == "local answer"
    assert captured["url"].endswith("/api/chat") and captured["payload"]["stream"] is False
