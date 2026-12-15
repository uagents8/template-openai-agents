"""An OpenAI Agents SDK agent behind FastAPI - the uAgents8 "OpenAI Agents SDK" template.

Kept deliberately close to a small, proven shape - same agent, same tool, same pinned
dependencies - so nothing about the measured footprint changes.

  GET  /      health - the platform only checks that the port accepts connections
  POST /ask   {"question": "..."} -> {"question", "answer", "mode"}

OpenAI-only by design: the SDK itself only talks to OpenAI's own API, so unlike the LangGraph
template there is no LLM_PROVIDER switch here. With no OpenAI model in Mind and no
OPENAI_API_KEY set, the agent still starts, still runs its one tool for real, and answers with
that real result plus an explicit nudge - see NO_KEY_MESSAGE below, a deliberately better first
impression than refusing to boot.

Three modes, tried in this order on every question (see ask()):
  "gateway" - the workspace connected OpenAI in Mind (Mind -> AI Models). The platform sets
              Mind's address on every agent (see _mind_url()); this template never reads
              OPENAI_API_KEY in this mode, and needs none - Mind holds the real key and adds it
              to the request, not this agent.
  "model"   - Mind has no OpenAI model (or this workspace has no Mind), and OPENAI_API_KEY is set
              on this agent directly.
  "stub"    - neither; see StubModel below.
A model connected in Mind later is used from the next question on, without a redeploy.

Make it yours: change the agent's instructions and tools. Delete StubModel when you no longer
want the offline mode.
"""

import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

import uvicorn
from agents import (
    Agent,
    AsyncOpenAI,
    Model,
    ModelResponse,
    OpenAIChatCompletionsModel,
    RunConfig,
    Runner,
    Usage,
    function_tool,
    set_tracing_disabled,
)
from fastapi import FastAPI
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
from pydantic import BaseModel, Field

AGENT_NAME = "template-openai-agents"

NO_KEY_MESSAGE = (
    "[stub: no model connected] Your question has {tool_output}. For a real model instead of this "
    "stub, connect OpenAI in Mind (AI Models, no redeploy needed) or add OPENAI_API_KEY under "
    "Environment Variables (Sensitive on), then redeploy."
)

logger = logging.getLogger(AGENT_NAME)

# Traces are uploaded to a hosted dashboard by default; this template keeps everything inside your agent.
set_tracing_disabled(True)


@function_tool
def word_count(text: str) -> str:
    """Count the words and characters in a piece of text."""
    return f"{len(text.split())} words, {len(text)} characters"


class StubModel(Model):
    """Offline stand-in for a model: calls `word_count` for real, then answers with NO_KEY_MESSAGE
    filled in from that real result. Deterministic, no network - this is what runs with no OpenAI
    model in Mind and no OPENAI_API_KEY set."""

    async def get_response(self, system_instructions: Any, input: Any, *args: Any, **kwargs: Any) -> ModelResponse:
        items = input if isinstance(input, list) else [{"role": "user", "content": input}]
        tool_output = next((i.get("output") for i in reversed(items) if i.get("type") == "function_call_output"), None)
        if tool_output is None:
            question = next((i["content"] for i in reversed(items) if i.get("role") == "user"), "")
            call = ResponseFunctionToolCall(
                type="function_call", call_id="stub-call-1", name="word_count", arguments=json.dumps({"text": question})
            )
            return ModelResponse(output=[call], usage=Usage(), response_id=None)
        answer = NO_KEY_MESSAGE.format(tool_output=tool_output)
        text = ResponseOutputText(type="output_text", text=answer, annotations=[])
        message = ResponseOutputMessage(
            id="stub-msg-1", type="message", role="assistant", status="completed", content=[text]
        )
        return ModelResponse(output=[message], usage=Usage(), response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise NotImplementedError("StubModel does not stream")


MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")

# Mind's address for model calls - set by the platform, never by you, on every agent of a
# workspace. Set does NOT mean a model is connected there: a workspace that never connected one
# (or has no Mind at all) has the address too, which is why ask() treats "Mind has no model" as
# "try OPENAI_API_KEY" rather than as an error. The first name is the current one; the other two
# are older names the platform still sets, read so an agent keeps working whichever one its
# deploy got.
_MIND_URL_VARS = ("MIND_MODEL_BASE_URL", "AGENTGATEWAY_LLM_BASE_URL", "AGENTGATEWAY_BASE_URL")


def _mind_url() -> str | None:
    for name in _MIND_URL_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value.rstrip("/")
    return None


def _mind_client(mind_url: str) -> AsyncOpenAI:
    """The OpenAI client for Mind. "/providers/openai" is the fixed path a connected OpenAI model
    answers on - same for every workspace. No API key of any kind is sent from this agent: Mind
    holds the real one and adds it server-side, so `api_key` is a required-but-unused
    placeholder, never a credential. max_retries=0: with no model in Mind, the question falls
    through to OPENAI_API_KEY at once, not after the client's own retries."""
    return AsyncOpenAI(
        base_url=f"{mind_url}/providers/openai", api_key="unused-gateway-injects-the-real-key", max_retries=0
    )


def _own_key_model() -> Model | str:
    """The model for mode "model": a model name, which the SDK runs with OPENAI_API_KEY."""
    return MODEL_NAME


# The plain-text answers Mind itself gives when it has no OpenAI model: no route for it
# ("route not found", 404) or a route left without a model ("no backends available"). OpenAI's
# own errors - an unknown MODEL_NAME, a wrong key - always come back as JSON.
_MIND_HAS_NO_MODEL_ANSWERS = {"route not found", "no backends available"}


def _mind_has_no_model(exc: Exception) -> bool:
    """True when a call to Mind never reached a model: Mind is not there (the address does not
    resolve, refuses the connection or never answers it) or has no OpenAI model
    connected. A timeout counts as "never answered": Mind ends a model call that runs longer
    than five minutes with an answer of its own, so the client's own ten-minute timeout only
    fires when Mind did not answer at all."""
    chain, todo = [], [exc]
    while todo and len(chain) < 20:
        error = todo.pop(0)
        if error is None or any(error is seen for seen in chain):
            continue
        chain.append(error)
        todo += [error.__cause__, error.__context__]
    names = {cls.__name__ for error in chain for cls in type(error).__mro__}
    if "APIConnectionError" in names:  # also its subclass APITimeoutError
        return True
    return any(
        isinstance(getattr(error, "body", None), str) and error.body.strip().lower() in _MIND_HAS_NO_MODEL_ANSWERS
        for error in chain
    )


agent = Agent(
    name="assistant",
    instructions="Answer briefly. Use the word_count tool when asked about the length of a text.",
    tools=[word_count],
    # No model here: ask() picks it for each question - Mind, OPENAI_API_KEY, or StubModel.
)

app = FastAPI(title=AGENT_NAME)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.get("/")
def index() -> dict[str, str]:
    """A friendly status route. The platform does not call it: its check is that the port accepts connections."""
    return {"status": "ok", "agent": AGENT_NAME}


async def _run(model: Model | str, question: str) -> str:
    result = await Runner.run(agent, question, run_config=RunConfig(model=model))
    return str(result.final_output)


@app.post("/ask")
async def ask(body: Ask) -> dict[str, str]:
    """Mind first, then OPENAI_API_KEY, then StubModel."""
    mind_url = _mind_url()
    if mind_url:
        try:
            model = OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=_mind_client(mind_url))
            return {"question": body.question, "answer": await _run(model, body.question), "mode": "gateway"}
        except Exception as exc:
            if not _mind_has_no_model(exc):
                raise
            logger.info("Mind has no OpenAI model; trying OPENAI_API_KEY")
    if os.environ.get("OPENAI_API_KEY"):
        return {"question": body.question, "answer": await _run(_own_key_model(), body.question), "mode": "model"}
    return {"question": body.question, "answer": await _run(StubModel(), body.question), "mode": "stub"}


if __name__ == "__main__":
    # The platform sets PORT; listen on all interfaces, not just localhost.
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
