def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["provider"] == "mock" and body["chunks"] > 0


def test_chat_then_ticket_flow(client):
    r = client.post("/chat", json={"message": "OneDrive shows error 0x8004de40 when signing in", "session_id": "api1"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"] and body["citations"][0]["url"].startswith("https://learn.microsoft.com/")

    t = client.post("/ticket", json={"session_id": "api1"})
    assert t.status_code == 200
    ticket = t.json()
    assert ticket["product"] == "OneDrive" and ticket["source"] == "llm"

    listed = client.get("/tickets").json()
    assert any(x["id"] == ticket["id"] for x in listed)


def test_ticket_with_explicit_conversation(client):
    convo = [{"role": "user", "content": "SharePoint gives 403 forbidden"}]
    assert client.post("/ticket", json={"conversation": convo}).json()["product"] == "SharePoint"


def test_chat_validation(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "prompt_version": "v9"}).status_code == 422
