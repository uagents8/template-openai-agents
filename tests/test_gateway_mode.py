"""Mind's address (main._mind_url()) points the real OpenAI SDK client at Mind - without ever
needing or sending an API key. Only construction is checked here (`AsyncOpenAI` does not
connect until a real request); tests/test_mind_fallback.py covers when Mind is used."""

import main

MIND_URL = "http://workspace-gateway.uagents-mcp-abc.svc.cluster.local:8080"


def test_the_mind_client_points_at_minds_openai_path(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = main._mind_client(MIND_URL)
    assert str(client.base_url) == f"{MIND_URL}/providers/openai/"
    # A placeholder, never a credential: Mind adds the real key.
    assert client.api_key == "unused-gateway-injects-the-real-key"


def test_the_mind_client_does_not_retry_so_the_fallback_is_immediate():
    assert main._mind_client(MIND_URL).max_retries == 0
