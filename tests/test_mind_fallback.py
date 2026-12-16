"""Mind first, then OPENAI_API_KEY, then the stub.

The platform sets Mind's address on every agent, also in a workspace that never connected a
model there (or has no Mind at all). Before this, the template then sent every question to Mind
and failed with a 500 - even with a perfectly good OPENAI_API_KEY on the agent.

These tests use the real OpenAI client and Agents SDK with a fake network (an httpx mock
transport), so what is checked is the real error the client raises for each answer Mind can give:
no such address, no answer to the connection, "route not found", "no backends available",
OpenAI's own JSON error. Only the network is fake.
"""

import httpx2
import pytest
from fastapi.testclient import TestClient

import main

MIND_URL = "http://mind.example.internal:8080"

OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-6-luna",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _not_there(request):
    raise httpx2.ConnectError("Name or service not known", request=request)


def _never_answers_the_connection(request):
    raise httpx2.ConnectTimeout("timed out", request=request)


def _answers(status, *, text=None, body=None):
    def handler(request):
        if text is not None:
            return httpx2.Response(status, text=text, headers={"content-type": "text/plain"})
        return httpx2.Response(status, json=body)

    return handler


class _Network:
    """Records which side was called: Mind, or OpenAI directly with the agent's own key."""

    def __init__(self, mind_handler, direct_handler):
        self.mind_handler = mind_handler
        self.direct_handler = direct_handler
        self.calls = []

    def _recording(self, side, inner):
        def handler(request):
            self.calls.append(side)
            return inner(request)

        return handler

    def install(self, monkeypatch):
        def mind_client(mind_url):
            transport = httpx2.MockTransport(self._recording("mind", self.mind_handler))
            return main.AsyncOpenAI(
                base_url=f"{mind_url}/providers/openai",
                api_key="unused-gateway-injects-the-real-key",
                max_retries=0,
                http_client=httpx2.AsyncClient(transport=transport),
            )

        def own_key_model():
            transport = httpx2.MockTransport(self._recording("direct", self.direct_handler))
            client = main.AsyncOpenAI(max_retries=0, http_client=httpx2.AsyncClient(transport=transport))
            return main.OpenAIChatCompletionsModel(model=main.MODEL_NAME, openai_client=client)

        monkeypatch.setattr(main, "_mind_client", mind_client)
        monkeypatch.setattr(main, "_own_key_model", own_key_model)


NO_MODEL_IN_MIND = {
    "no-mind": _not_there,
    "no-answer": _never_answers_the_connection,
    "route-not-found": _answers(404, text="route not found"),
    "no-backends": _answers(500, text="no backends available"),
}


def _ask(monkeypatch, *, mind_url=MIND_URL):
    if mind_url:
        monkeypatch.setenv("AGENTGATEWAY_BASE_URL", mind_url)
    return TestClient(main.app, raise_server_exceptions=False).post("/ask", json={"question": "capital of France?"})


@pytest.mark.parametrize("answer", NO_MODEL_IN_MIND)
def test_without_a_model_in_mind_the_agents_own_key_answers(monkeypatch, answer):
    network = _Network(NO_MODEL_IN_MIND[answer], _answers(200, body=OPENAI_REPLY))
    network.install(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch).json()

    assert body["mode"] == "model"
    assert body["answer"] == "Paris"
    assert network.calls == ["mind", "direct"]


@pytest.mark.parametrize("answer", NO_MODEL_IN_MIND)
def test_without_a_model_in_mind_or_a_key_the_stub_answers(monkeypatch, answer):
    network = _Network(NO_MODEL_IN_MIND[answer], _answers(200, body=OPENAI_REPLY))
    network.install(monkeypatch)

    body = _ask(monkeypatch).json()

    assert body["mode"] == "stub"
    assert body["answer"] == main.NO_KEY_MESSAGE.format(tool_output="3 words, 18 characters")
    assert network.calls == ["mind"]


def test_a_model_in_mind_answers_even_with_an_own_key_set(monkeypatch):
    network = _Network(_answers(200, body=OPENAI_REPLY), _answers(200, body=OPENAI_REPLY))
    network.install(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch).json()

    assert body["mode"] == "gateway"
    assert body["answer"] == "Paris"
    assert network.calls == ["mind"]


def test_openais_own_error_through_mind_is_not_hidden_by_a_fallback(monkeypatch):
    # An unknown MODEL_NAME: Mind has OpenAI, OpenAI says no. Falling back to the agent's own key
    # (or the stub) would hide what is actually wrong.
    unknown_model = {"error": {"message": "The model `x` does not exist", "type": "invalid_request_error"}}
    network = _Network(_answers(404, body=unknown_model), _answers(200, body=OPENAI_REPLY))
    network.install(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    response = _ask(monkeypatch)

    assert response.status_code == 200
    assert response.json()["mode"] == "error"
    assert response.json()["answer"] == main.MODEL_ERROR_MESSAGE.format(error="NotFoundError")
    assert network.calls == ["mind"]


def _openai_error(message, code=None):
    return {"error": {"message": message, "type": "invalid_request_error", "code": code}}


WRONG_KEY = _openai_error("Incorrect API key provided: sk-wron****-key.", "invalid_api_key")
MODEL_SHUT_DOWN = _openai_error("The model `gpt-4o-mini` does not exist.", "model_not_found")
RATE_LIMITED = _openai_error("Rate limit reached for requests", "rate_limit_exceeded")


@pytest.mark.parametrize(
    ("status", "error_body", "error_name"),
    [
        (401, WRONG_KEY, "AuthenticationError"),
        (404, MODEL_SHUT_DOWN, "NotFoundError"),
        (429, RATE_LIMITED, "RateLimitError"),
    ],
)
def test_a_failed_call_with_the_own_key_is_answered_with_mode_error(monkeypatch, status, error_body, error_name):
    # Before, a wrong key, a shut-down MODEL_NAME or a rate limit turned every question into a
    # bare 500, unlike the LangGraph and CrewAI templates.
    network = _Network(_not_there, _answers(status, body=error_body))
    network.install(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-wrong-key")

    response = _ask(monkeypatch, mind_url=None)

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "error"
    assert body["answer"] == main.MODEL_ERROR_MESSAGE.format(error=error_name)
    # The provider's own text (which can carry part of the key) never reaches the caller.
    assert "sk-" not in body["answer"]
    assert network.calls == ["direct"]


def test_with_no_mind_address_the_own_key_is_used_directly(monkeypatch):
    network = _Network(_not_there, _answers(200, body=OPENAI_REPLY))
    network.install(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch, mind_url=None).json()

    assert body["mode"] == "model"
    assert network.calls == ["direct"]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"AGENTGATEWAY_BASE_URL": "http://a:8080"}, "http://a:8080"),
        (
            {"AGENTGATEWAY_BASE_URL": "http://a:8080", "AGENTGATEWAY_LLM_BASE_URL": "http://a:8080/agents/1"},
            "http://a:8080/agents/1",
        ),
        (
            {
                "AGENTGATEWAY_BASE_URL": "http://a:8080",
                "AGENTGATEWAY_LLM_BASE_URL": "http://a:8080/agents/1",
                "MIND_MODEL_BASE_URL": "http://a:8080/agents/1/",
            },
            "http://a:8080/agents/1",
        ),
        ({"MIND_MODEL_BASE_URL": "  "}, None),
        ({}, None),
    ],
)
def test_mind_url_prefers_the_model_address(monkeypatch, env, expected):
    # The model address carries the per-agent prefix an agent with masking on needs; the plain
    # address is the older name, still read so an agent from an older deploy keeps working.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert main._mind_url() == expected


def test_the_stub_reply_names_both_ways_to_get_a_model():
    assert "Mind" in main.NO_KEY_MESSAGE
    assert "OPENAI_API_KEY" in main.NO_KEY_MESSAGE
