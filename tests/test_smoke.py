"""Smoke test: the agent answers GET /, and POST /ask runs the agent loop with no API key and no
network - the tool really executes and the no-key answer says so."""

import importlib.util
import os
from pathlib import Path

from fastapi.testclient import TestClient

from main import NO_KEY_MESSAGE, app

client = TestClient(app)


def test_root_answers_200():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_calls_the_tool_and_returns_the_labelled_stub():
    body = client.post("/ask", json={"question": "how long is this sentence"}).json()
    assert body["mode"] == "stub"
    # The stub model asked for word_count, the SDK ran it for real, and the stub answered from that real result.
    assert body["answer"] == NO_KEY_MESSAGE.format(tool_output="5 words, 25 characters")


def test_rejects_an_empty_or_oversized_question():
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_works_without_any_api_key():
    assert "OPENAI_API_KEY" not in os.environ


def test_the_weekly_deploy_check_expects_exactly_this_stub_answer():
    # scripts/deploy_check.py runs against the real platform with no key; a stub text changed here
    # but not there fails that weekly check for no real reason.
    path = Path(__file__).resolve().parent.parent / "scripts" / "deploy_check.py"
    spec = importlib.util.spec_from_file_location("deploy_check", path)
    deploy_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy_check)
    assert deploy_check.EXPECTED_ANSWER == NO_KEY_MESSAGE.format(tool_output="5 words, 25 characters")
