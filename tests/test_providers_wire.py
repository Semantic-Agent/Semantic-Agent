"""Tests of the providers with the real libraries, against a stand-in server.

``test_providers.py`` replaces the libraries' clients by fakes. Here the
real ``anthropic`` and ``openai`` libraries are used, and only the server
at the other end is a stand-in: a small HTTP server on this machine that
answers the way Anthropic's API and an OpenAI-style server do. So these
tests check what is really sent over the wire, and that real replies and
real errors are read correctly. No request leaves this machine.

The last tests are about a proxy that is set in the shell: a model that is
served on this machine is reached straight, and a model elsewhere through
the proxy as before.
"""

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import openai
import pytest
from typer.testing import CliRunner

from conftest import write_models_file
from semantic_agent.agents import (
    AGENTS,
    Exchange,
    ProviderError,
    RunStore,
    ToolAnswer,
    ToolCall,
    ToolSpec,
)
from semantic_agent.agents.anthropic_provider import AnthropicProvider
from semantic_agent.agents.chat import ChatIO, ChatSession
from semantic_agent.agents.openai_provider import OpenAIProvider
from semantic_agent.agents.provider import (
    UNREADABLE_CALL,
    on_this_machine,
    straight_to_this_machine,
)
from semantic_agent.agents.providers import names_offered
from semantic_agent.cli import app
from semantic_agent.settings import ModelConfig
from semantic_agent.tools import default_registry
from semantic_agent.workspace import Workspace, write_manifest
from standin import StandIn, claude_stream, openai_answer, responses_answer

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

# A small ontology, for the tests that need one in a project.
LIBRARY_TTL = (
    "@prefix : <http://example.org/lib#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    ":Book a owl:Class .\n"
)

TOOLS = [
    ToolSpec(
        name="search_entities",
        description="Find things by words.",
        schema={"type": "object", "properties": {"text": {"type": "string"}}},
    )
]


# ---------------------------------------------------------------------------
# The stand-in server (see standin.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def server() -> Iterator[StandIn]:
    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


# ---------------------------------------------------------------------------
# Anthropic, with the real library
# ---------------------------------------------------------------------------


@pytest.fixture
def claude(server: StandIn, monkeypatch: pytest.MonkeyPatch) -> AnthropicProvider:
    """A provider for Claude whose requests go to the stand-in server."""

    monkeypatch.setenv("TEST_CLAUDE_KEY", "not-a-real-key")
    config = ModelConfig(
        provider="anthropic",
        model="claude-opus-5-5",
        effort="medium",
        base_url=server.url,
        api_key_env="TEST_CLAUDE_KEY",
    )
    return AnthropicProvider(config)


def test_a_conversation_with_claude_over_the_wire(
    server: StandIn, claude: AnthropicProvider
) -> None:
    server.answer_stream(
        claude_stream(
            {"type": "thinking", "signature": "sig-1"},
            {"type": "text", "text": "Let me look."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "search_entities",
                "input": {"text": "x"},
            },
            stop="tool_use",
        )
    )
    server.answer_stream(claude_stream({"type": "text", "text": "Found it."}))
    conversation = claude.start("Be useful.", TOOLS)

    first = conversation.send("Find x.")
    second = conversation.send(answers=[ToolAnswer("toolu_1", True, "class X")])

    # The streamed reply was put together correctly.
    assert first.text == "Let me look."
    assert [(call.id, call.name, call.arguments) for call in first.calls] == [
        ("toolu_1", "search_entities", {"text": "x"})
    ]
    assert first.stop == "tools"
    assert (first.usage.input_tokens, first.usage.cached_tokens, first.usage.output_tokens) == (
        540,
        500,
        25,
    )
    assert second.text == "Found it."

    # What was really sent, first request.
    request = server.requests[0]
    assert request["path"].startswith("/v1/messages")
    # The key from the environment variable was sent (the library picks the header).
    sent_key = request["headers"].get("x-api-key") or request["headers"].get("authorization")
    assert sent_key is not None
    assert "not-a-real-key" in sent_key
    assert "server-side-fallback-2026-07-01" in request["headers"]["anthropic-beta"]
    body = request["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["stream"] is True
    assert body["max_tokens"] == 32000
    assert body["system"] == "Be useful."
    assert body["fallbacks"] == "default"
    assert body["output_config"] == {"effort": "medium"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["tools"][0]["name"] == "search_entities"
    assert "tool_choice" not in body  # a call cannot be forced on current models
    assert "thinking" not in body  # thinking is always on; effort is the control

    # Second request: Claude's reply went back unchanged, thinking included,
    # followed by the answer to its call.
    messages = server.requests[1]["body"]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [
        {"type": "thinking", "thinking": "", "signature": "sig-1"},
        {"type": "text", "text": "Let me look."},
        {"type": "tool_use", "id": "toolu_1", "name": "search_entities", "input": {"text": "x"}},
    ]
    assert messages[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "class X", "is_error": False}
    ]


def test_claudes_words_arrive_piece_by_piece(server: StandIn, claude: AnthropicProvider) -> None:
    server.answer_stream(
        claude_stream(
            {"type": "thinking", "signature": "sig-1"},
            {"type": "text", "text": "Let me look."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "search_entities",
                "input": {"text": "x"},
            },
            stop="tool_use",
        )
    )
    conversation = claude.start("Be useful.", TOOLS)
    pieces: list[str] = []

    reply = conversation.send("Find x.", on_text=pieces.append)

    # The words came in one at a time; thinking and tool calls are not words.
    assert pieces == ["Let ", "me ", "look."]
    # The reply that is returned holds them whole, with the tool call.
    assert reply.text == "Let me look."
    assert [call.name for call in reply.calls] == ["search_entities"]


def test_the_openai_protocol_hands_the_words_over_whole(server: StandIn) -> None:
    server.answer_json(openai_answer("Found it."))
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1")
    conversation = OpenAIProvider(config).start("Be useful.", TOOLS)
    pieces: list[str] = []

    reply = conversation.send("Find x.", on_text=pieces.append)

    assert pieces == ["Found it."]  # this provider does not ask for the reply piece by piece
    assert reply.text == "Found it."
    assert "stream" not in server.requests[0]["body"]


def test_claudes_real_errors_are_explained(server: StandIn, claude: AnthropicProvider) -> None:
    def error(kind: str, message: str) -> dict[str, Any]:
        return {"type": "error", "error": {"type": kind, "message": message}}

    server.answer_json(error("not_found_error", "model: claude-opus-5-5"), status=404)
    server.answer_json(error("authentication_error", "invalid x-api-key"), status=401)
    server.answer_json(error("invalid_request_error", "tools.0: bad schema"), status=400)
    conversation = claude.start("", TOOLS)

    with pytest.raises(ProviderError, match="does not know the model 'claude-opus-5-5'"):
        conversation.send("Hi")
    with pytest.raises(ProviderError, match="did not accept the key in TEST_CLAUDE_KEY"):
        conversation.send("Hi")
    with pytest.raises(ProviderError, match=r"refused the request: .*bad schema"):
        conversation.send("Hi")


def test_claude_that_cannot_be_reached_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_CLAUDE_KEY", "not-a-real-key")
    config = ModelConfig(
        provider="anthropic",
        model="claude-opus-5-5",
        base_url="http://127.0.0.1:9",  # nothing listens on this port
        api_key_env="TEST_CLAUDE_KEY",
    )
    provider = AnthropicProvider(config)
    # Do not wait for the library's retries.
    provider._client = provider._get_client().with_options(max_retries=0)

    with pytest.raises(ProviderError, match="cannot reach Anthropic"):
        provider.start("", TOOLS).send("Hi")


# The events of a reply in which Claude says three words and then calls a tool.
# The tests below send only the first of them, to stand for a reply that
# never arrives whole.
LOOKING = claude_stream(
    {"type": "text", "text": "Let me look."},
    {"type": "tool_use", "id": "toolu_1", "name": "search_entities", "input": {"text": "x"}},
    stop="tool_use",
)


def test_a_claude_stream_that_breaks_off_is_explained_and_can_be_sent_again(
    server: StandIn, claude: AnthropicProvider
) -> None:
    # The connection is lost in the middle of Claude's words.
    server.answer_stream(LOOKING[:4], breaks_off=True)
    server.answer_stream(claude_stream({"type": "text", "text": "Found it."}))
    conversation = claude.start("Be useful.", TOOLS)

    with pytest.raises(ProviderError, match="connection to Anthropic was lost"):
        conversation.send("Find x.")
    reply = conversation.send("Find x.")

    assert reply.text == "Found it."
    # The send that failed left nothing behind: the message is there once.
    assert server.requests[1]["body"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Find x."}]}
    ]


def test_an_error_inside_a_reply_of_claude_is_told_in_anthropics_own_words(
    server: StandIn, claude: AnthropicProvider
) -> None:
    # The request is taken, Claude begins to write, and then Anthropic
    # sends an error in place of the rest.
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    server.answer_stream([*LOOKING[:3], overloaded])
    server.answer_stream(claude_stream({"type": "text", "text": "Found it."}))
    conversation = claude.start("Be useful.", TOOLS)

    with pytest.raises(ProviderError) as problem:
        conversation.send("Find x.")

    # Anthropic's sentence, without the status 200 and without the event's braces.
    assert str(problem.value) == "Anthropic broke off its reply with an error: Overloaded"
    # The send left nothing behind, and can be made again.
    assert conversation.send("Find x.").text == "Found it."
    assert server.requests[1]["body"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Find x."}]}
    ]


def test_a_claude_stream_without_its_end_is_not_taken_for_a_reply(
    server: StandIn, claude: AnthropicProvider
) -> None:
    # The stream ends in good order, but early: the tool call has begun and
    # its arguments have not come. Claude never said why it stopped.
    server.answer_stream(LOOKING[:7])
    server.answer_stream(claude_stream({"type": "text", "text": "Found it."}))
    conversation = claude.start("Be useful.", TOOLS)

    # No reply comes back, so no call without its arguments can be carried out.
    with pytest.raises(ProviderError, match="reply ended before it was complete"):
        conversation.send("Find x.")
    reply = conversation.send("Find x.")

    assert reply.text == "Found it."
    assert server.requests[1]["body"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Find x."}]}
    ]


# ---------------------------------------------------------------------------
# The OpenAI protocol, with the real library
# ---------------------------------------------------------------------------


def test_a_conversation_over_the_openai_protocol(server: StandIn) -> None:
    server.answer_json(openai_answer(None, [("c1", "search_entities", '{"text": "x"}')]))
    server.answer_json(openai_answer("Found it."))
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1")
    conversation = OpenAIProvider(config).start("Be useful.", TOOLS)

    first = conversation.send("Find x.")
    second = conversation.send(answers=[ToolAnswer("c1", True, "class X")])

    assert [(call.id, call.name, call.arguments) for call in first.calls] == [
        ("c1", "search_entities", {"text": "x"})
    ]
    assert second.text == "Found it."

    request = server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["model"] == "qwen"
    assert request["body"]["tools"][0]["function"]["name"] == "search_entities"
    assert "max_tokens" not in request["body"]
    # The second request carries the whole conversation.
    assert [message["role"] for message in server.requests[1]["body"]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]


def test_a_server_that_is_not_running_is_explained() -> None:
    config = ModelConfig(
        provider="openai-compatible", model="qwen", base_url="http://127.0.0.1:9/v1"
    )
    provider = OpenAIProvider(config)
    provider._client = provider._get_client().with_options(max_retries=0)

    with pytest.raises(
        ProviderError, match=r"cannot reach http://127\.0\.0\.1:9/v1; is the server"
    ):
        provider.start("", TOOLS).send("Hi")


def test_a_vllm_server_without_tool_calling_is_explained(server: StandIn) -> None:
    server.answer_json(
        {
            "error": {
                "message": '"auto" tool choice requires --enable-auto-tool-choice',
                "code": 400,
            }
        },
        status=400,
    )
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1")

    with pytest.raises(ProviderError, match="must be started with --enable-auto-tool-choice"):
        OpenAIProvider(config).start("", TOOLS).send("Hi")


# ---------------------------------------------------------------------------
# A model at OpenAI itself: the Responses protocol, with the real library
# ---------------------------------------------------------------------------

# A model at OpenAI itself is one whose settings name no base_url.
AT_OPENAI = ModelConfig(provider="openai", model="gpt-thinker")


def at_openai(server: StandIn, config: ModelConfig = AT_OPENAI) -> OpenAIProvider:
    """A provider for a model at OpenAI itself, whose requests go to the stand-in server.

    The settings name no address, as for OpenAI's own. Only the library's
    client is given the stand-in's, and told not to try a request twice.
    """

    client = openai.OpenAI(api_key="not-a-real-key", base_url=f"{server.url}/v1", max_retries=0)
    return OpenAIProvider(config, client)


def test_a_conversation_with_a_model_at_openai_goes_by_the_responses_protocol(
    server: StandIn,
) -> None:
    call = ("c1", "search_entities", '{"text": "x"}')
    server.answer_json(responses_answer(None, [call], sealed="what-it-thought"))
    server.answer_json(responses_answer("Found it."))
    conversation = at_openai(server).start("Be useful.", TOOLS)
    pieces: list[str] = []

    first = conversation.send("Find x.")
    second = conversation.send(answers=[ToolAnswer("c1", True, "class X")], on_text=pieces.append)

    assert first.stop == "tools"
    assert [(call.id, call.name, call.arguments) for call in first.calls] == [
        ("c1", "search_entities", {"text": "x"})
    ]
    assert second.stop == "end"
    assert second.text == "Found it."
    assert pieces == ["Found it."]  # the reply is asked for whole
    assert second.model == "gpt-thinker-2026-01-01"  # the model that answered
    assert (second.usage.input_tokens, second.usage.output_tokens) == (50, 7)
    assert second.usage.cached_tokens == 20

    request = server.requests[0]
    assert request["path"] == "/v1/responses"
    body = request["body"]
    assert body["model"] == "gpt-thinker"
    assert body["instructions"] == "Be useful."
    assert body["input"] == [{"role": "user", "content": "Find x."}]
    assert body["tools"] == [
        {
            "type": "function",
            "name": "search_entities",
            "description": "Find things by words.",
            "parameters": TOOLS[0].schema,
            "strict": False,
        }
    ]
    # OpenAI keeps nothing, and hands the model's reasoning back sealed.
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    # Nothing is said about how hard to think, about the length of a reply,
    # or about a stream.
    assert "reasoning" not in body
    assert "reasoning_effort" not in body
    assert "max_output_tokens" not in body
    assert "stream" not in body

    # The second request carries the whole conversation: our words, the
    # sealed reasoning as it came, the call, and our answer to it.
    items = server.requests[1]["body"]["input"]
    assert [item.get("type") or item["role"] for item in items] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert items[1]["encrypted_content"] == "what-it-thought"
    assert items[3] == {"type": "function_call_output", "call_id": "c1", "output": "class X"}


def test_a_limit_on_the_reply_goes_to_openai_under_this_protocols_name(server: StandIn) -> None:
    server.answer_json(responses_answer("Hello."))
    config = ModelConfig(provider="openai", model="gpt-thinker", max_tokens=2000)

    at_openai(server, config).start("", TOOLS).send("Hi")

    body = server.requests[0]["body"]
    assert body["max_output_tokens"] == 2000
    assert "max_tokens" not in body
    assert "max_completion_tokens" not in body


def test_how_hard_a_model_at_openai_thinks_is_sent_when_its_settings_say_it(
    server: StandIn,
) -> None:
    server.answer_json(responses_answer("Hello."))
    config = ModelConfig(provider="openai", model="gpt-thinker", effort="minimal")

    at_openai(server, config).start("", TOOLS).send("Hi")

    body = server.requests[0]["body"]
    assert body["reasoning"] == {"effort": "minimal"}
    assert "reasoning_effort" not in body  # that is the name in chat completions


def test_a_server_is_sent_nothing_about_effort_unless_its_settings_say_it(
    server: StandIn,
) -> None:
    server.answer_json(openai_answer("Hello."))
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1")

    OpenAIProvider(config).start("", TOOLS).send("Hi")

    # A local model whose table says nothing about effort is sent what it always was.
    body = server.requests[0]["body"]
    assert "reasoning_effort" not in body
    assert "reasoning" not in body


def test_how_hard_a_model_on_a_server_thinks_is_sent_under_the_name_chat_completions_has(
    server: StandIn,
) -> None:
    server.answer_json(openai_answer("Hello."))
    config = ModelConfig(
        provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1", effort="low"
    )

    OpenAIProvider(config).start("", TOOLS).send("Hi")

    request = server.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["reasoning_effort"] == "low"
    assert "reasoning" not in request["body"]  # that is the name in the Responses protocol


def test_a_server_that_does_not_take_a_level_of_effort_answers_in_its_own_words(
    server: StandIn,
) -> None:
    # As a model's chat template on a vLLM server refuses a level it does not know.
    said = "reasoning_effort must be one of ('xhigh', 'medium', 'low'), got 'high'"
    server.answer_json({"error": {"message": said, "code": 400}}, status=400)
    config = ModelConfig(
        provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1", effort="high"
    )

    with pytest.raises(ProviderError) as caught:
        OpenAIProvider(config).start("", TOOLS).send("Hi")

    assert f"{server.url}/v1 refused the request: " in str(caught.value)
    assert said in str(caught.value)
    assert "vLLM" not in str(caught.value)  # the hint about tool calling is not for this


def test_a_tool_that_failed_is_told_to_a_model_at_openai_in_words(server: StandIn) -> None:
    server.answer_json(responses_answer(None, [("c1", "search_entities", "{}")]))
    server.answer_json(responses_answer("I see."))
    conversation = at_openai(server).start("", TOOLS)

    conversation.send("Find x.")
    conversation.send("Never mind.", answers=[ToolAnswer("c1", False, "no such ontology")])

    # The answer first, then the person's words.
    assert server.requests[1]["body"]["input"][-2:] == [
        {"type": "function_call_output", "call_id": "c1", "output": "Error: no such ontology"},
        {"role": "user", "content": "Never mind."},
    ]


def test_a_reply_a_model_at_openai_refuses_is_not_kept(server: StandIn) -> None:
    server.answer_json(responses_answer(None, refusal="I cannot help with that."))
    server.answer_json(responses_answer(None, cut_off_by="content_filter"))
    server.answer_json(responses_answer("Hello."))
    conversation = at_openai(server).start("", TOOLS)

    refused = conversation.send("Something it declines.")
    filtered = conversation.send("Something the filter stops.")
    conversation.send("Hi")

    assert refused.stop == "refused"
    assert refused.text == "I cannot help with that."
    assert filtered.stop == "refused"
    # Neither refused exchange is in the conversation that goes on.
    assert server.requests[2]["body"]["input"] == [{"role": "user", "content": "Hi"}]


def test_a_reply_of_a_model_at_openai_that_is_cut_off_is_read_as_cut_off(server: StandIn) -> None:
    # The limit was reached while the model was still thinking: the reply
    # holds its sealed reasoning and nothing else.
    server.answer_json(
        responses_answer(None, sealed="half-a-thought", cut_off_by="max_output_tokens")
    )
    server.answer_json(responses_answer("Hello."))
    conversation = at_openai(server).start("", TOOLS)

    reply = conversation.send("Think hard.")
    conversation.send("Go on.")

    assert reply.stop == "cut_off"
    assert reply.text == ""
    # Reasoning with nothing after it is not sent back: OpenAI would refuse
    # every later request.
    assert server.requests[1]["body"]["input"] == [
        {"role": "user", "content": "Think hard."},
        {"role": "user", "content": "Go on."},
    ]


def test_a_call_a_model_at_openai_wrote_unreadably_is_not_sent_back_as_it_came(
    server: StandIn,
) -> None:
    server.answer_json(responses_answer(None, [("c1", "search_entities", '{"text": "x')]))
    server.answer_json(responses_answer("Sorry."))
    conversation = at_openai(server).start("", TOOLS)

    reply = conversation.send("Find x.")
    conversation.send(answers=[ToolAnswer("c1", False, "the arguments were not valid JSON")])

    # The loop is handed a call under a name no tool has, and does not run it.
    assert [(call.id, call.name, call.arguments) for call in reply.calls] == [
        ("c1", UNREADABLE_CALL, {})
    ]
    # The call is kept with empty arguments, under its own name.
    kept = server.requests[1]["body"]["input"][1]
    assert (kept["type"], kept["name"], kept["arguments"]) == (
        "function_call",
        "search_entities",
        "{}",
    )


def test_two_calls_with_one_id_from_a_model_at_openai_are_not_taken(server: StandIn) -> None:
    twice = [("c1", "search_entities", "{}"), ("c1", "search_entities", "{}")]
    server.answer_json(responses_answer(None, twice))

    with pytest.raises(ProviderError, match="two tool calls with the same id"):
        at_openai(server).start("", TOOLS).send("Find x.")


def test_a_send_to_openai_that_fails_leaves_the_conversation_as_it_was(server: StandIn) -> None:
    server.answer_json({"error": {"message": "The server had an error."}}, status=500)
    server.answer_json(responses_answer("Hello."))
    conversation = at_openai(server).start("", TOOLS)

    with pytest.raises(ProviderError, match=r"OpenAI answered with an error \(500\)"):
        conversation.send("Hi")
    conversation.send("Hi")

    # The same message was sent again, and is there once.
    assert server.requests[1]["body"]["input"] == [{"role": "user", "content": "Hi"}]


def test_a_response_openai_says_failed_is_an_error(server: StandIn) -> None:
    failed = responses_answer(None)
    failed["status"] = "failed"
    failed["error"] = {"code": "server_error", "message": "The model could not answer."}
    server.answer_json(failed)

    with pytest.raises(
        ProviderError, match=r"OpenAI reported an error: The model could not answer\."
    ):
        at_openai(server).start("", TOOLS).send("Hi")


def test_an_earlier_conversation_is_handed_to_a_model_at_openai_as_items(server: StandIn) -> None:
    server.answer_json(responses_answer("It has no parent."))
    history = [
        Exchange(
            text="Find x.",
            reply="Let me look.",
            calls=(ToolCall("call.1", "search_entities", {"text": "x"}),),
        ),
        Exchange(answers=(ToolAnswer("call.1", True, "class X"),), reply="There is one class, X."),
    ]

    at_openai(server).start("Be useful.", TOOLS, history).send("And its parent?")

    assert server.requests[0]["body"]["input"] == [
        {"role": "user", "content": "Find x."},
        {"role": "assistant", "content": "Let me look."},
        {
            "type": "function_call",
            "call_id": "call.1",
            "name": "search_entities",
            "arguments": '{"text": "x"}',
        },
        {"type": "function_call_output", "call_id": "call.1", "output": "class X"},
        {"role": "assistant", "content": "There is one class, X."},
        {"role": "user", "content": "And its parent?"},
    ]


def test_a_refusal_of_openai_about_tools_is_not_explained_as_a_vllm_server(
    server: StandIn,
) -> None:
    # What OpenAI answered on 11 December 2026, when a model that reasons was
    # sent tools in chat completions. It names tools, and is no vLLM server.
    said = "Function tools with reasoning_effort are not supported for gpt-thinker."
    server.answer_json({"error": {"message": said, "code": None}}, status=400)

    with pytest.raises(ProviderError) as caught:
        at_openai(server).start("", TOOLS).send("Hi")

    # OpenAI's own words, and nothing about how to start a vLLM server.
    assert str(caught.value) == f"OpenAI refused the request: Error code: 400 - {said}"


def test_a_model_at_openai_that_takes_no_effort_says_how_to_take_it_off(server: StandIn) -> None:
    # What OpenAI answered on 11 December 2026, when a model that does not
    # reason was sent a level.
    said = "Unsupported parameter: 'reasoning.effort' is not supported with this model."
    server.answer_json({"error": {"message": said, "code": None}}, status=400)
    with_a_level = AT_OPENAI.model_copy(update={"effort": "high"})

    with pytest.raises(ProviderError) as caught:
        at_openai(server, with_a_level).start("", TOOLS).send("Hi")

    assert server.requests[0]["body"]["reasoning"] == {"effort": "high"}
    assert str(caught.value) == (
        "OpenAI refused the request: Error code: 400 - Unsupported parameter: "
        "'reasoning.effort' is not supported with this model. This model takes no effort: "
        "type /effort off, or take the effort line out of the model's table"
    )


def test_a_level_that_a_model_at_openai_does_not_take_is_left_in_openais_words(
    server: StandIn,
) -> None:
    # The model takes an effort, and not this level: the hint would be false.
    said = "Unsupported value: 'reasoning.effort' does not support 'max' with this model."
    server.answer_json({"error": {"message": said, "code": None}}, status=400)
    with_a_level = AT_OPENAI.model_copy(update={"effort": "max"})

    with pytest.raises(ProviderError) as caught:
        at_openai(server, with_a_level).start("", TOOLS).send("Hi")

    assert str(caught.value) == f"OpenAI refused the request: Error code: 400 - {said}"


def test_a_chat_starts_though_its_model_has_no_key_and_says_which_variable_is_missing(
    server: StandIn, tmp_path: Path
) -> None:
    # A model at OpenAI itself, and no OPENAI_API_KEY in the shell.
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n',
    )

    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(tmp_path)], input="Which classes?\n/quit\n"
    )

    # The chat starts, with its model, and says what is missing and what to do...
    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())  # the terminal may break a long line
    assert "Semantic Agent chat · model 'thinker' (gpt-thinker, at OpenAI)" in said
    assert (
        "No key for 'thinker': OPENAI_API_KEY is not set in this shell. Set it and start the "
        "chat again, or go on with another model: /model NAME."
    ) in said
    # ...the message is not sent, with the provider's own words, and the chat goes on.
    assert "Error: no OpenAI key found; set OPENAI_API_KEY in your shell" in said
    assert server.requests == []


def test_a_chat_does_not_start_with_a_key_that_cannot_be_sent(
    server: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The key was pasted with the curly quotes around it. (A made-up key.)
    monkeypatch.setenv("MY_KEY", "\u201csk-SECRET-0123456789\u201d")
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n\n')
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\napi_key_env = "MY_KEY"\n',
    )

    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(tmp_path)], input="Which classes?\n/quit\n"
    )

    # It ends at once, with what is wrong and what to do; the key is not shown.
    assert result.exit_code == 1
    said = " ".join(result.output.split())  # the terminal may break a long line
    assert (
        "Error: the key in MY_KEY holds a character that is not plain ASCII, such as a curly "
        "quote; set MY_KEY again, to the key alone"
    ) in said
    assert "SECRET" not in result.output
    assert server.requests == []


def test_going_on_with_a_model_that_has_no_key_says_which_variable_is_missing(
    server: StandIn, tmp_path: Path
) -> None:
    # The chat begins with a server that is sent no key; the other model's
    # table names a variable, and the shell does not hold it.
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n[agents]\nmodel = "local"\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n\n'
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n'
        'api_key_env = "MY_OPENAI_KEY"\n\n',
    )

    result = runner.invoke(
        app, ["chat", "--plain", "--project", str(tmp_path)], input="/model thinker\n/quit\n"
    )

    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())  # the terminal may break a long line
    # Nothing about a key at the start; after the switch, the line follows the news of it.
    assert said.count("No key for") == 1
    assert (
        "Now using 'thinker': gpt-thinker, at OpenAI. It has been given the conversation so "
        "far. No key for 'thinker': MY_OPENAI_KEY is not set in this shell. Set it and start "
        "the chat again, or go on with another model: /model NAME."
    ) in said
    assert server.requests == []


def test_a_chat_whose_model_has_its_key_says_nothing_about_a_key(
    server: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n\n'
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )

    for model in ("thinker", "local"):  # a key that is there; a server that is sent none
        result = runner.invoke(
            app, ["chat", "--plain", "--model", model, "--project", str(tmp_path)], input="/quit\n"
        )
        assert result.exit_code == 0, result.output
        assert "No key for" not in result.output


def test_the_p_mode_stops_when_its_model_has_no_key(server: StandIn, tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n',
    )

    result = runner.invoke(app, ["-p", "Look.", "--project", str(tmp_path)])

    # Nobody is there to choose another model: the run ends, with the provider's words.
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "no OpenAI key found; set OPENAI_API_KEY in your shell" in result.stderr
    assert server.requests == []


def test_agent_run_from_the_command_line_to_openai_and_back(
    server: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The settings name no address: the model is at OpenAI itself. The
    # library is sent to the stand-in by its own environment variable.
    monkeypatch.setenv("OPENAI_BASE_URL", f"{server.url}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.thinker]\nprovider = "openai"\nmodel = "gpt-thinker"\n',
    )
    search = '{"ontology": "library", "text": "book"}'
    finish = json.dumps({"answer": "There is one class, Book.", "terms": [NS + "Book"]})
    server.answer_json(responses_answer(None, [("c1", "search_entities", search)], sealed="s1"))
    server.answer_json(responses_answer(None, [("c2", "finish", finish)], sealed="s2"))

    result = runner.invoke(
        app, ["agent", "run", "explorer", "What is there?", "--project", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert "Running explorer with model 'thinker' (gpt-thinker, at OpenAI)." in result.output
    assert "Finished." in result.output
    assert "answer: There is one class, Book." in result.output
    # Both requests went by the Responses protocol, with all the explorer's tools.
    assert [request["path"] for request in server.requests] == ["/v1/responses"] * 2
    first = server.requests[0]["body"]
    assert first["input"][0]["content"].endswith("Your task:\nWhat is there?")
    assert [tool["name"] for tool in first["tools"]][-2:] == ["finish", "give_up"]
    # The tool's real answer went back to the model, after its sealed reasoning and its call.
    items = server.requests[1]["body"]["input"]
    assert [item.get("type") or item["role"] for item in items] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert "class  Book" in items[-1]["output"]


# ---------------------------------------------------------------------------
# The whole way: the command, the manifest, the loop, the library, the wire
# ---------------------------------------------------------------------------


def test_agent_run_from_the_command_line_to_the_server_and_back(
    server: StandIn, tmp_path: Path
) -> None:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )
    search = '{"ontology": "library", "text": "book"}'
    finish = json.dumps({"answer": "There is one class, Book.", "terms": [NS + "Book"]})
    server.answer_json(openai_answer(None, [("c1", "search_entities", search)]))
    server.answer_json(openai_answer(None, [("c2", "finish", finish)]))

    result = runner.invoke(
        app, ["agent", "run", "explorer", "What is there?", "--project", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    assert f"Running explorer with model 'local' (qwen, at {server.url}/v1)." in result.output
    assert "Finished." in result.output
    assert "answer: There is one class, Book." in result.output
    # The model was sent the briefing and the goal, and all the explorer's tools.
    first = server.requests[0]["body"]
    assert "Ontology library" in first["messages"][1]["content"]
    assert first["messages"][1]["content"].endswith("Your task:\nWhat is there?")
    names = [tool["function"]["name"] for tool in first["tools"]]
    assert names[-2:] == ["finish", "give_up"]
    # The tool's real answer went back to the model.
    tool_message = server.requests[1]["body"]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert "class  Book" in tool_message["content"]


def test_a_call_with_unreadable_arguments_is_explained_and_not_sent_back_as_it_came(
    server: StandIn, tmp_path: Path
) -> None:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )
    broken = '{"ontology": "library", "text": "boo'  # the JSON breaks off
    finish = json.dumps({"answer": "There is one class, Book.", "terms": [NS + "Book"]})
    server.answer_json(openai_answer(None, [("c1", "search_entities", broken)]))
    server.answer_json(openai_answer(None, [("c2", "finish", finish)]))

    result = runner.invoke(
        app, ["agent", "run", "explorer", "What is there?", "--project", str(tmp_path)]
    )

    assert result.exit_code == 0, result.output
    messages = server.requests[1]["body"]["messages"]
    # The model was told what was wrong with its call, not that a tool is missing.
    assert messages[-1]["role"] == "tool"
    assert "the arguments of this call were not valid JSON" in messages[-1]["content"]
    assert "there is no tool" not in messages[-1]["content"]
    # Its call went back under its own name, without the text that cannot be read.
    (call,) = messages[-2]["tool_calls"]
    assert call["function"] == {"name": "search_entities", "arguments": "{}"}


def test_a_chat_from_the_terminal_to_the_server_and_back(server: StandIn, tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )
    propose = json.dumps({"ontology": "library", "turtle": ":Essay a owl:Class ."})
    server.answer_json(openai_answer(None, [("c1", "propose_add", propose)]))
    server.answer_json(openai_answer("I proposed adding the class Essay."))
    server.answer_json(openai_answer("Good, Essay is now in the ontology."))

    # What the person types: a request, "y" at the question, a second message, /quit.
    typed = "Add a class Essay.\ny\nThanks.\n/quit\n"
    result = runner.invoke(app, ["chat", "--by", "ann", "--project", str(tmp_path)], input=typed)

    assert result.exit_code == 0, result.output
    assert "I proposed adding the class Essay." in result.output
    assert "Accept p-" in result.output
    assert "Ontology 'library' has changed." in result.output
    assert "Good, Essay is now in the ontology." in result.output
    assert "Chat kept as r-" in result.output
    # The accepted change is in the ontology's overlay; the original is untouched.
    overlay = tmp_path / ".semantic-space" / "ontologies" / "library" / "accepted.ttl"
    assert ":Essay a owl:Class" in overlay.read_text(encoding="utf-8")
    # The model was told about the decision, in front of the person's next message.
    last_message = server.requests[2]["body"]["messages"][-1]
    assert last_message["role"] == "user"
    assert "The person accepted proposal p-" in last_message["content"]
    assert last_message["content"].endswith("Thanks.")


def _project_with_claude(folder: Path, server: StandIn) -> None:
    """Make a project in ``folder`` whose only model is Claude, at the stand-in server."""

    (folder / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        folder,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        folder,
        '[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
        f'base_url = "{server.url}"\napi_key_env = "TEST_CLAUDE_KEY"\n',
    )


def test_a_chat_goes_on_after_claudes_stream_broke_off(
    server: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_CLAUDE_KEY", "not-a-real-key")
    _project_with_claude(tmp_path, server)
    server.answer_stream(LOOKING[:4], breaks_off=True)  # the connection is lost
    server.answer_stream(LOOKING[:7])  # the stream ends without its end
    server.answer_stream(claude_stream({"type": "text", "text": "There is one class, Book."}))

    typed = "What is there?\nWhat is there?\nWhat is there?\n/quit\n"
    result = runner.invoke(app, ["chat", "--plain", "--project", str(tmp_path)], input=typed)

    # Both failures were reported, and neither ended the chat.
    assert result.exit_code == 0, result.output
    assert "Error: the connection to Anthropic was lost" in result.output
    assert "Error: Anthropic's reply ended before it was complete" in result.output
    assert "There is one class, Book." in result.output
    assert "Chat kept as r-" in result.output
    # The half tool call of the second answer was not carried out.
    assert "search_entities" not in result.output
    # The third request holds the message once, with the briefing that the
    # first two never delivered.
    (message,) = server.requests[2]["body"]["messages"]
    (words,) = message["content"]
    assert "Ontology library" in words["text"]
    assert words["text"].endswith("What is there?")


def test_a_run_ends_as_an_error_when_claudes_stream_breaks_off(
    server: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_CLAUDE_KEY", "not-a-real-key")
    _project_with_claude(tmp_path, server)
    server.answer_stream(LOOKING[:4], breaks_off=True)

    result = runner.invoke(
        app, ["agent", "run", "explorer", "What is there?", "--project", str(tmp_path)]
    )

    assert result.exit_code == 1, result.output
    assert "the connection to Anthropic was lost" in result.output
    # The record says how the run ended; it is not left as still running.
    (record,) = RunStore(Workspace.load(tmp_path).runs_dir).all()
    assert record.outcome == "error"
    assert record.ended_at is not None


# ---------------------------------------------------------------------------
# Reopening a chat, and changing its model, over the wire
# ---------------------------------------------------------------------------


def test_a_reopened_chat_sends_the_earlier_conversation(server: StandIn, tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )
    search = '{"ontology": "library", "text": "book"}'
    server.answer_json(openai_answer(None, [("c1", "search_entities", search)]))
    server.answer_json(openai_answer("There is one class, Book."))
    server.answer_json(openai_answer("It has no parent."))
    command = ["chat", "--plain", "--project", str(tmp_path)]

    first = runner.invoke(app, command, input="What is there?\n/quit\n")
    second = runner.invoke(app, [*command, "--continue"], input="And its parent?\n/quit\n")

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert "It has no parent." in second.output
    # The request of the reopened chat carries the whole earlier conversation:
    # the question, the tool call, its answer, and the reply.
    messages = server.requests[2]["body"]["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert messages[1]["content"].endswith("What is there?")
    assert messages[2]["tool_calls"][0]["function"]["name"] == "search_entities"
    assert "class  Book" in messages[3]["content"]
    assert messages[4]["content"] == "There is one class, Book."
    assert "this conversation was reopened" in messages[5]["content"]
    assert messages[5]["content"].endswith("And its parent?")


def test_a_chat_moves_from_a_local_model_to_claude(
    server: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_CLAUDE_KEY", "not-a-real-key")
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n[agents]\nmodel = "local"\n',
    )
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n\n'
        f'[models.claude]\nprovider = "anthropic"\nmodel = "claude-opus-5-5"\n'
        f'base_url = "{server.url}"\napi_key_env = "TEST_CLAUDE_KEY"\n\n',
    )
    search = '{"ontology": "library", "text": "book"}'
    server.answer_json(openai_answer(None, [("chatcmpl-tool.1", "search_entities", search)]))
    server.answer_json(openai_answer("There is one class, Book."))
    server.answer_stream(claude_stream({"type": "text", "text": "Yes, only Book."}))

    typed = "What is there?\n/model claude\nIs that all?\n/quit\n"
    result = runner.invoke(app, ["chat", "--plain", "--project", str(tmp_path)], input=typed)

    assert result.exit_code == 0, result.output
    assert "Now using 'claude': claude-opus-5-5" in result.output
    assert "Yes, only Book." in result.output
    # Claude was sent the conversation the local model had, in Anthropic's form.
    request = server.requests[2]
    assert request["path"].startswith("/v1/messages")
    messages = request["body"]["messages"]
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    call = messages[1]["content"][0]
    assert (call["type"], call["name"]) == ("tool_use", "search_entities")
    assert call["id"] == "chatcmpl-tool_1"  # the local model's id, made safe for Anthropic
    assert messages[2]["content"][0]["tool_use_id"] == "chatcmpl-tool_1"
    assert messages[3]["content"] == [{"type": "text", "text": "There is one class, Book."}]
    # The person's next message, with the program's note about the change in front of it.
    last = messages[4]["content"][-1]["text"]
    assert last.startswith("[Note from the program: The person changed the model.")
    assert last.endswith("Is that all?")


# ---------------------------------------------------------------------------
# Which models a service offers (the chat's /model asks)
# ---------------------------------------------------------------------------


class Person:
    """Stands in for the terminal: keeps what is shown."""

    def __init__(self) -> None:
        self.shown: list[str] = []

    def show(self, text: str) -> None:
        self.shown.append(text)

    def ask(self, _question: str) -> str:
        return ""


def test_anthropic_is_asked_which_models_it_offers(
    server: StandIn, claude: AnthropicProvider
) -> None:
    server.models = ["claude-opus-5-5", "claude-sonnet-5-5"]

    assert claude.offered() == ["claude-opus-5-5", "claude-sonnet-5-5"]

    # One question, with the key the settings name; and nothing went to a model.
    (question,) = server.questions
    # (The library sends the key in one of two headers, depending on its version.)
    sent_key = question.get("x-api-key") or question.get("authorization")
    assert sent_key is not None and "not-a-real-key" in sent_key
    assert server.requests == []


def test_without_a_key_anthropic_is_not_asked() -> None:
    # No key is in the shell of a test, and the address is Anthropic's own.
    # A try to reach it would fail this test (see conftest.py).
    config = ModelConfig(provider="anthropic", model="claude-opus-5-5")

    assert names_offered(config) == []


def test_a_server_is_asked_which_models_it_offers(
    server: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "a-key-for-openai-only")
    server.models = ["qwen", "llama"]
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1")

    assert names_offered(config) == ["qwen", "llama"]

    # The key for OpenAI's own API is not sent to a server at another address.
    (question,) = server.questions
    assert "a-key-for-openai-only" not in question["authorization"]
    assert server.requests == []


def test_a_server_that_does_not_list_its_models_offers_none(server: StandIn) -> None:
    # `server.models` is left as it is: the server answers that question with "not found".
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1")

    assert names_offered(config) == []


def test_a_server_that_is_not_running_offers_none() -> None:
    # Nothing listens on port 9 of this machine.
    config = ModelConfig(
        provider="openai-compatible", model="qwen", base_url="http://127.0.0.1:9/v1"
    )

    assert names_offered(config) == []


def test_without_a_key_openai_is_not_asked() -> None:
    config = ModelConfig(provider="openai", model="some-model")  # OpenAI's own address

    assert names_offered(config) == []


def test_model_lists_what_a_server_offers_and_takes_one_of_it(
    server: StandIn, tmp_path: Path
) -> None:
    server.models = ["qwen", *[f"model-{number}" for number in range(1, 16)]]
    write_manifest(tmp_path, "")
    write_models_file(
        tmp_path,
        '[models.local]\nprovider = "openai-compatible"\nmodel = "qwen"\n'
        f'base_url = "{server.url}/v1"\n',
    )
    person = Person()
    chat = ChatSession(
        Workspace.load(tmp_path),
        AGENTS["assistant"],
        default_registry(),
        ChatIO(show=person.show, ask=person.ask),
        person="ann",
    )

    chat.handle("/model")

    # Under the model, the others the server lists: the first twelve, and how many more.
    at = person.shown.index(f"  * local      qwen, at {server.url}/v1  [project]")
    first_twelve = ", ".join(f"model-{number}" for number in range(1, 13))
    assert person.shown[at + 1] == f"      also: {first_twelve}, and 3 more"
    assert "Use one listed after 'also' with: /model local MODEL-ID" in person.shown

    # One of them is taken, and the next message goes to it.
    chat.handle("/model local model-2")
    server.answer_json(openai_answer("Hello."))
    chat.handle("Hi")

    assert server.requests[0]["body"]["model"] == "model-2"
    assert person.shown[-1] == "Hello."


# ---------------------------------------------------------------------------
# A proxy that is set in the shell
# ---------------------------------------------------------------------------
#
# The libraries obey the shell's proxy variables for every address. A model
# that is served on this machine is reached straight all the same (see
# ``straight_to_this_machine`` in agents/provider.py): its conversation is
# not a proxy's to read.


@pytest.fixture
def proxy() -> Iterator[StandIn]:
    """A second stand-in, in the part of a proxy: it keeps what it is sent.

    No variable names it yet: a test does that. It answers as a model's
    server does, with what the test prepared, so that a test can tell by
    the answer who was asked.
    """

    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


@pytest.mark.parametrize(
    "address",
    [
        "http://localhost:8000/v1",
        "http://LOCALHOST:8000/v1",
        "https://localhost/v1",
        "http://ann:a-password@localhost:8000/v1",
        "http://127.0.0.1:11434/v1",
        "http://127.8.9.10:8000",
        "http://[::1]:8000/v1",
        # What a server prints when it listens at every address of its machine.
        "http://0.0.0.0:8000/v1",
        "http://[::]:8000/v1",
    ],
)
def test_these_addresses_are_on_this_machine(address: str) -> None:
    assert on_this_machine(address)


@pytest.mark.parametrize(
    "address",
    [
        "http://gpu-box.example:8000/v1",
        "https://api.anthropic.com",
        "http://192.168.1.20:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://[2001:db8::1]:8000/v1",
        # Names that only look alike.
        "http://localhost.example:8000/v1",
        "http://notlocalhost:8000/v1",
        "http://127.example:8000/v1",
        # Not an address that can be read.
        "http://[::1",
        "localhost:8000",
        "",
    ],
)
def test_these_addresses_are_not_on_this_machine(address: str) -> None:
    assert not on_this_machine(address)


# The stand-in listens at 127.0.0.1, and "localhost" is another way to
# write that. `no_proxy` with the other spelling did not help before.
PROXY_IN_THE_SHELL = pytest.mark.parametrize(
    ("written", "shell"),
    [
        ("127.0.0.1", {"http_proxy": "PROXY"}),
        ("127.0.0.1", {"HTTP_PROXY": "PROXY"}),
        ("127.0.0.1", {"all_proxy": "PROXY"}),
        ("127.0.0.1", {"http_proxy": "PROXY", "no_proxy": "localhost"}),
        ("localhost", {"http_proxy": "PROXY"}),
        ("localhost", {"all_proxy": "PROXY"}),
        ("localhost", {"http_proxy": "PROXY", "no_proxy": "127.0.0.1"}),
    ],
    ids=[
        "http_proxy",
        "in-capitals",
        "all_proxy",
        "no_proxy-names-localhost",
        "localhost-http_proxy",
        "localhost-all_proxy",
        "localhost-no_proxy-names-127.0.0.1",
    ],
)


def set_in_the_shell(
    monkeypatch: pytest.MonkeyPatch, shell: dict[str, str], proxy: StandIn
) -> None:
    """Set the variables of ``shell``; the value "PROXY" stands for the stand-in's address."""

    for variable, value in shell.items():
        monkeypatch.setenv(variable, proxy.url if value == "PROXY" else value)


@PROXY_IN_THE_SHELL
def test_a_conversation_with_a_server_on_this_machine_does_not_go_to_a_proxy(
    server: StandIn,
    proxy: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    written: str,
    shell: dict[str, str],
) -> None:
    set_in_the_shell(monkeypatch, shell, proxy)
    server.answer_json(openai_answer("The server answered."))
    proxy.answer_json(openai_answer("The proxy answered."))
    address = server.url.replace("127.0.0.1", written)
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{address}/v1")

    reply = OpenAIProvider(config).start("Be useful.", TOOLS).send("Find x.")

    assert reply.text == "The server answered."
    assert len(server.requests) == 1
    assert proxy.requests == []


@PROXY_IN_THE_SHELL
def test_a_conversation_with_a_gateway_for_claude_on_this_machine_does_not_go_to_a_proxy(
    server: StandIn,
    proxy: StandIn,
    monkeypatch: pytest.MonkeyPatch,
    written: str,
    shell: dict[str, str],
) -> None:
    set_in_the_shell(monkeypatch, shell, proxy)
    server.answer_stream(claude_stream({"type": "text", "text": "The gateway answered."}))
    proxy.answer_stream(claude_stream({"type": "text", "text": "The proxy answered."}))
    config = ModelConfig(
        provider="anthropic",
        model="claude-opus-5-5",
        base_url=server.url.replace("127.0.0.1", written),
    )

    reply = AnthropicProvider(config).start("Be useful.", TOOLS).send("Find x.")

    assert reply.text == "The gateway answered."
    assert len(server.requests) == 1
    assert proxy.requests == []


def test_a_server_on_this_machine_is_asked_for_its_models_without_the_proxy(
    server: StandIn, proxy: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("http_proxy", proxy.url)
    server.models = ["qwen", "llama"]
    proxy.models = ["from-the-proxy"]
    config = ModelConfig(provider="openai-compatible", model="qwen", base_url=f"{server.url}/v1")

    assert names_offered(config) == ["qwen", "llama"]
    assert proxy.questions == []


def test_a_server_elsewhere_is_reached_through_the_proxy_as_before(
    proxy: StandIn, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nothing leaves this machine: the proxy is the stand-in, and it is
    # handed the server's name as it is written. Nobody looks the name up.
    monkeypatch.setenv("http_proxy", proxy.url)
    proxy.answer_json(openai_answer("Answered by way of the proxy."))
    config = ModelConfig(
        provider="openai-compatible", model="qwen", base_url="http://model.example:8000/v1"
    )

    reply = OpenAIProvider(config).start("Be useful.", TOOLS).send("Find x.")

    assert reply.text == "Answered by way of the proxy."
    # A proxy is sent the whole address of the server it is to ask.
    assert proxy.requests[0]["path"] == "http://model.example:8000/v1/chat/completions"


def test_the_debug_log_is_told_once_for_each_address_and_without_a_password(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # `caplog` keeps what is written for the debug log during the test.
    caplog.set_level(logging.DEBUG, logger="semantic_agent.agents.provider")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # nobody listens there

    def on_a_server(model: str, base_url: str) -> ModelConfig:
        return ModelConfig(provider="openai-compatible", model=model, base_url=base_url)

    # Two models at one server, one of them used twice; a second server,
    # whose address holds a password; and a server elsewhere.
    for config in (
        on_a_server("qwen", "http://localhost:8000/v1"),
        on_a_server("qwen", "http://localhost:8000/v1"),
        on_a_server("llama", "http://localhost:8000/v1"),
        on_a_server("qwen", "http://ann:a-password@127.0.0.1:11434/v1"),
        on_a_server("qwen", "http://model.example:8000/v1"),
    ):
        straight_to_this_machine(config)

    rest = (
        " is on this machine: it is reached straight, "
        "and the proxy set in the shell is not used for it"
    )
    assert [record.getMessage() for record in caplog.records] == [
        "the model at http://localhost:8000/v1" + rest,
        "the model at http://ann:***@127.0.0.1:11434/v1" + rest,
    ]


def test_the_route_names_the_machine_of_the_address_and_nothing_else() -> None:
    def route_for(base_url: str | None) -> dict[str, None]:
        config = ModelConfig(provider="anthropic", model="claude-opus-5-5", base_url=base_url)
        return straight_to_this_machine(config)

    assert route_for("http://localhost:8000/v1") == {"all://localhost": None}
    assert route_for("http://ann:a-password@127.0.0.1:4000") == {"all://127.0.0.1": None}
    # In an address, an IPv6 number stands in square brackets.
    assert route_for("http://[::1]:4000") == {"all://[::1]": None}
    # No route for Anthropic itself, nor for a gateway elsewhere.
    assert route_for(None) == {}
    assert route_for("https://gateway.example/claude") == {}
