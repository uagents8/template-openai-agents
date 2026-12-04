"""AGENTGATEWAY_BASE_URL (the Mind/Model Router connection) picks "gateway" mode and points the
real OpenAI SDK client at the platform's own gateway - checked first, ahead of OPENAI_API_KEY,
and without ever needing or sending one. Reloads main.py under each env to exercise the real
module-level mode selection, not a reimplementation of it; no network call is made here, only
construction (`AsyncOpenAI`/`OpenAIChatCompletionsModel` don't connect until a real request)."""

import importlib
import os
import sys

import pytest
from fastapi.testclient import TestClient

GATEWAY_BASE_URL = "http://workspace-gateway.uagents-mcp-abc.svc.cluster.local:8080"


@pytest.fixture
def reloaded_main():
    sys.modules.pop("main", None)
    try:
        import main
        yield main
    finally:
        sys.modules.pop("main", None)
        os.environ.pop("AGENTGATEWAY_BASE_URL", None)
        os.environ.pop("OPENAI_API_KEY", None)
        importlib.import_module("main")  # restore the shared `client`/stub-mode module other test files import


def test_gateway_base_url_wins_even_with_an_openai_api_key_also_set(reloaded_main, monkeypatch):
    monkeypatch.setenv("AGENTGATEWAY_BASE_URL", GATEWAY_BASE_URL)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-ignored-in-gateway-mode")
    import main
    importlib.reload(main)

    assert main.MODE == "gateway"
    assert str(main.gateway_client.base_url) == f"{GATEWAY_BASE_URL}/providers/openai/"
    assert isinstance(main.model, main.OpenAIChatCompletionsModel)


def test_gateway_mode_needs_no_api_key(reloaded_main, monkeypatch):
    monkeypatch.setenv("AGENTGATEWAY_BASE_URL", GATEWAY_BASE_URL)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import main
    importlib.reload(main)

    assert main.MODE == "gateway"
    response = TestClient(main.app).get("/")
    assert response.status_code == 200
