"""Tests for the providers: Claude through Anthropic, and the OpenAI protocol.

No test here reaches the network. Each provider is given a fake client
whose replies are built from the library's own types (``BetaMessage`` for
Anthropic, ``ChatCompletion`` for OpenAI), so the provider reads exactly
the shapes the real API sends. The fake client also keeps every request,
so the tests can check what would have been sent.
"""

import logging
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import openai
import pytest
from anthropic.types.beta import BetaMessage
from openai.types.chat import ChatCompletion

from semantic_agent.agents import (
    AGENTS,
    FINISH,
    GIVE_UP,
    Exchange,
    ProviderError,
    ToolAnswer,
    ToolCall,
    ToolSpec,
    run_agent,
)
from semantic_agent.agents.anthropic_provider import AnthropicProvider
from semantic_agent.agents.openai_provider import OpenAIConversation, OpenAIProvider
from semantic_agent.agents.provider import UNREADABLE_CALL, client_of, holds_a_key, key_in
from semantic_agent.blocks import BlockStore
from semantic_agent.settings import ModelConfig
from semantic_agent.tools import default_registry
from semantic_agent.workspace import Workspace, write_manifest

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

TOOLS = [
    ToolSpec(
        name="search_entities",
        description="Find things by words.",
        schema={"type": "object", "properties": {"text": {"type": "string"}}},
    )
]

CLAUDE = ModelConfig(provider="anthropic", model="claude-opus-5-5", effort="medium")
LOCAL = ModelConfig(provider="openai-compatible", model="qwen", base_url="http://localhost:8000/v1")


# ---------------------------------------------------------------------------
# Fake clients
# ---------------------------------------------------------------------------


class FakeAnthropic:
    """Stands in for ``anthropic.Anthropic``: hands out prepared replies, keeps requests."""

    def __init__(self, replies: list[dict[str, Any] | BaseException]) -> None:
        self.replies = replies
        self.requests: list[dict[str, Any]] = []
        # The provider calls `client.beta.messages.stream(...)`.
        self.beta = self
        self.messages = self

    def stream(self, **request: Any) -> "FakeStream":
        # Keep a copy: the provider goes on adding to the same message list.
        self.requests.append({**request, "messages": list(request["messages"])})
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return FakeStream(BetaMessage.model_validate(reply))


class FakeStream:
    """Stands in for the library's stream: used in a ``with`` block, gives the final message."""

    def __init__(self, message: BetaMessage) -> None:
        self.message = message

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *_exception: object) -> None:
        return None

    def get_final_message(self) -> BetaMessage:
        return self.message


def claude_reply(
    *blocks: dict[str, Any], stop: str = "end_turn", model: str = "claude-opus-5-5"
) -> dict[str, Any]:
    """A reply from Anthropic's API, as plain data."""

    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": list(blocks),
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 0,
        },
    }


def text(words: str) -> dict[str, Any]:
    return {"type": "text", "text": words}


def tool_use(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


THINKING = {"type": "thinking", "thinking": "", "signature": "kept-as-it-came"}


class FakeOpenAI:
    """Stands in for ``openai.OpenAI``: hands out prepared replies, keeps requests."""

    def __init__(self, replies: list[dict[str, Any] | BaseException]) -> None:
        self.replies = replies
        self.requests: list[dict[str, Any]] = []
        # The provider calls `client.chat.completions.create(...)`.
        self.chat = self
        self.completions = self

    def create(self, **request: Any) -> ChatCompletion:
        self.requests.append({**request, "messages": list(request["messages"])})
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return ChatCompletion.model_validate(reply)


def openai_reply(
    content: str | None = None,
    calls: list[tuple[str, str, str]] = (),  # type: ignore[assignment]
    finish: str = "stop",
) -> dict[str, Any]:
    """A reply in the OpenAI protocol, as plain data. Each call is (id, name, JSON text)."""

    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
            for call_id, name, arguments in calls
        ]
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": "qwen",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57},
    }


def status_error(kind: type[Exception], status: int, message: str) -> Exception:
    """An error as the library raises it for an HTTP answer with this status."""

    request = httpx2.Request("POST", "https://example.org/v1")
    return kind(message, response=httpx2.Response(status, request=request), body=None)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def test_claude_is_sent_the_instructions_tools_and_settings() -> None:
    client = FakeAnthropic([claude_reply(text("Hello."))])
    conversation = AnthropicProvider(CLAUDE, client).start("Be useful.", TOOLS)

    conversation.send("Hi")

    (request,) = client.requests
    assert request["model"] == "claude-opus-5-5"
    assert request["system"] == "Be useful."
    assert request["tools"] == [
        {
            "name": "search_entities",
            "description": "Find things by words.",
            "input_schema": TOOLS[0].schema,
        }
    ]
    assert request["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    assert request["max_tokens"] == 32000  # room for Claude's thinking and the reply
    assert request["cache_control"] == {"type": "ephemeral"}  # cheaper to send again
    assert request["output_config"] == {"effort": "medium"}
    # Refusal fallback is on unless switched off in the manifest.
    assert request["betas"] == ["server-side-fallback-2026-07-01"]
    assert request["fallbacks"] == "default"


def test_claudes_fallback_can_be_switched_off() -> None:
    client = FakeAnthropic([claude_reply(text("Hello."))])
    config = ModelConfig(provider="anthropic", model="claude-haiku-5-5", fallback=False)

    AnthropicProvider(config, client).start("Be useful.", TOOLS).send("Hi")

    assert "fallbacks" not in client.requests[0]
    assert "betas" not in client.requests[0]
    assert "output_config" not in client.requests[0]  # no effort set: the model's own


def test_claudes_reply_is_read() -> None:
    client = FakeAnthropic(
        [
            claude_reply(
                THINKING,
                text("Let me look."),
                tool_use("toolu_1", "search_entities", {"text": "pizza"}),
                stop="tool_use",
            )
        ]
    )

    reply = AnthropicProvider(CLAUDE, client).start("", TOOLS).send("Find pizzas.")

    assert reply.text == "Let me look."
    assert [(call.id, call.name, call.arguments) for call in reply.calls] == [
        ("toolu_1", "search_entities", {"text": "pizza"})
    ]
    assert reply.stop == "tools"
    assert reply.model == "claude-opus-5-5"
    # The cached part is counted in what was sent, and reported on its own too.
    assert (reply.usage.input_tokens, reply.usage.cached_tokens, reply.usage.output_tokens) == (
        1000,
        900,
        20,
    )


def test_claudes_reply_is_kept_as_it_came_and_answers_follow() -> None:
    first = claude_reply(
        THINKING,
        tool_use("toolu_1", "search_entities", {"text": "pizza"}),
        tool_use("toolu_2", "search_entities", {"text": "poem"}),
        stop="tool_use",
    )
    client = FakeAnthropic([first, claude_reply(text("Done."))])
    conversation = AnthropicProvider(CLAUDE, client).start("", TOOLS)

    conversation.send("Find things.")
    conversation.send(
        answers=[ToolAnswer("toolu_1", True, "class Pizza"), ToolAnswer("toolu_2", False, "none")]
    )

    messages = client.requests[1]["messages"]
    # Claude's reply, thinking included, exactly as it came.
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"][0].type == "thinking"
    assert messages[1]["content"][0].signature == "kept-as-it-came"
    # Both answers in one message; a failed call is marked as an error.
    assert messages[2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": "class Pizza",
                "is_error": False,
            },
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "none", "is_error": True},
        ],
    }


@pytest.mark.parametrize(
    ("stop_reason", "stop"),
    [
        ("refusal", "refused"),
        ("max_tokens", "cut_off"),
        # Not the reply but the whole conversation is too long: another reason.
        ("model_context_window_exceeded", "too_long"),
        ("end_turn", "end"),
    ],
)
def test_why_claude_stopped_is_read(stop_reason: str, stop: str) -> None:
    client = FakeAnthropic([claude_reply(text("..."), stop=stop_reason)])

    reply = AnthropicProvider(CLAUDE, client).start("", TOOLS).send("Hi")

    assert reply.stop == stop


def test_a_paused_reply_is_continued() -> None:
    client = FakeAnthropic(
        [claude_reply(text("Working"), stop="pause_turn"), claude_reply(text("Done."))]
    )

    reply = AnthropicProvider(CLAUDE, client).start("", TOOLS).send("Hi")

    assert reply.text == "Done."
    assert len(client.requests) == 2
    assert client.requests[1]["messages"][-1]["role"] == "assistant"  # the paused reply


def test_the_tokens_of_a_paused_reply_are_added_up() -> None:
    client = FakeAnthropic(
        [claude_reply(text("Working"), stop="pause_turn"), claude_reply(text("Done."))]
    )

    reply = AnthropicProvider(CLAUDE, client).start("", TOOLS).send("Hi")

    # Two requests were made and both are paid for. Each cost 1000 tokens in
    # (900 of them kept from before) and 20 out.
    assert (reply.usage.input_tokens, reply.usage.cached_tokens, reply.usage.output_tokens) == (
        2000,
        1800,
        40,
    )


def test_a_reply_that_stays_paused_is_not_taken_for_a_finished_one() -> None:
    paused = claude_reply(text("Working"), stop="pause_turn")
    client = FakeAnthropic([paused, paused, paused, paused, claude_reply(text("Hello."))])
    conversation = AnthropicProvider(CLAUDE, client).start("", TOOLS)

    # Asked three times to go on, and still paused: that is not an answer.
    with pytest.raises(ProviderError, match="paused its reply and had not finished it"):
        conversation.send("Hi")
    assert len(client.requests) == 4

    # The send was taken back whole: the next one carries none of the paused pieces.
    conversation.send("Hi")
    assert client.requests[4]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
    ]


def test_the_model_that_answered_is_reported() -> None:
    # If Claude's safety filter declined, another Claude model may have answered.
    client = FakeAnthropic([claude_reply(text("Hello."), model="claude-opus-4-8")])

    reply = AnthropicProvider(CLAUDE, client).start("", TOOLS).send("Hi")

    assert reply.model == "claude-opus-4-8"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            status_error(anthropic.NotFoundError, 404, "no"),
            "does not know the model 'claude-opus-5-5'",
        ),
        (status_error(anthropic.AuthenticationError, 401, "no"), "did not accept the key"),
        (status_error(anthropic.RateLimitError, 429, "slow down"), "rate limit was reached"),
        (
            status_error(anthropic.BadRequestError, 400, "bad tools"),
            "refused the request: bad tools",
        ),
        (
            anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")),
            "cannot reach Anthropic",
        ),
        (TypeError("Could not resolve authentication method."), "no Anthropic key found"),
    ],
)
def test_claudes_errors_are_explained(error: Exception, message: str) -> None:
    client = FakeAnthropic([error])

    with pytest.raises(ProviderError, match=message):
        AnthropicProvider(CLAUDE, client).start("", TOOLS).send("Hi")


def test_a_gateway_that_asks_for_a_key_is_told_how_to_name_one() -> None:
    # No key was sent to this address, so ANTHROPIC_API_KEY is not the thing to check.
    gateway = ModelConfig(
        provider="anthropic", model="claude-opus-5-5", base_url="https://gateway.example.org"
    )
    client = FakeAnthropic([status_error(anthropic.AuthenticationError, 401, "no key")])

    with pytest.raises(ProviderError, match="asks for a key") as told:
        AnthropicProvider(gateway, client).start("", TOOLS).send("Hi")
    assert "set api_key_env to the name of the environment variable" in str(told.value)
    assert "ANTHROPIC_API_KEY" not in str(told.value)


def test_a_failed_send_to_claude_leaves_the_conversation_as_it_was() -> None:
    client = FakeAnthropic(
        [
            claude_reply(tool_use("toolu_1", "search_entities", {"text": "x"}), stop="tool_use"),
            status_error(anthropic.RateLimitError, 429, "slow down"),
            KeyboardInterrupt(),
            claude_reply(text("Done.")),
        ]
    )
    conversation = AnthropicProvider(CLAUDE, client).start("", TOOLS)
    conversation.send("Find x.")
    answers = [ToolAnswer("toolu_1", True, "class X")]

    with pytest.raises(ProviderError):
        conversation.send(answers=answers)
    with pytest.raises(KeyboardInterrupt):
        conversation.send(answers=answers)
    conversation.send(answers=answers)  # the third try gets through

    # All three tries sent exactly the same conversation: nothing was left behind.
    sent = [request["messages"] for request in client.requests[1:]]
    assert sent[0] == sent[1] == sent[2]
    assert len(sent[2]) == 3  # our message, Claude's reply, the answers


def test_a_refusal_is_not_kept_in_the_conversation() -> None:
    client = FakeAnthropic([claude_reply(stop="refusal"), claude_reply(text("Hello."))])
    conversation = AnthropicProvider(CLAUDE, client).start("", TOOLS)

    refused = conversation.send("Something the filter declines.")
    conversation.send("Hi")

    assert refused.stop == "refused"
    # The refused message and the empty reply are gone; the API would not
    # accept an empty reply in the history.
    assert client.requests[1]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
    ]


def test_an_empty_reply_of_claude_is_an_ordinary_reply() -> None:
    client = FakeAnthropic([claude_reply(), claude_reply(text("Hello."))])
    conversation = AnthropicProvider(CLAUDE, client).start("", TOOLS)

    empty = conversation.send("Hi")
    conversation.send("Hi again")

    # A reply, not an error. (The chat then says that the model answered nothing.)
    assert (empty.text, empty.calls, empty.stop) == ("", (), "end")
    # The API accepts no empty reply in the history, so only our message is kept.
    assert [message["role"] for message in client.requests[1]["messages"]] == ["user", "user"]


def test_a_reply_of_claude_with_one_call_id_twice_is_not_taken() -> None:
    twice = claude_reply(
        tool_use("toolu_1", "search_entities", {"text": "x"}),
        tool_use("toolu_1", "search_entities", {"text": "y"}),
        stop="tool_use",
    )
    client = FakeAnthropic([twice, claude_reply(text("Hello."))])
    conversation = AnthropicProvider(CLAUDE, client).start("", TOOLS)

    # An answer is matched to its call by the id, so these two cannot both be answered.
    with pytest.raises(ProviderError, match="two tool calls with the same id"):
        conversation.send("Find x and y.")
    conversation.send("Find x and y.")

    # The reply was not kept: the conversation is as it was before.
    assert client.requests[1]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Find x and y."}]}
    ]


def test_claudes_max_tokens_follows_the_manifest() -> None:
    client = FakeAnthropic([claude_reply(text("Hello."))])
    config = ModelConfig(provider="anthropic", model="claude-opus-5-5", max_tokens=64000)

    AnthropicProvider(config, client).start("", TOOLS).send("Hi")

    # More than the library allows without streaming; the reply is streamed.
    assert client.requests[0]["max_tokens"] == 64000


def test_any_other_type_error_is_not_hidden() -> None:
    client = FakeAnthropic([TypeError("a real mistake")])

    with pytest.raises(TypeError, match="a real mistake"):
        AnthropicProvider(CLAUDE, client).start("", TOOLS).send("Hi")


def test_a_named_key_variable_must_be_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MY_CLAUDE_KEY", raising=False)
    config = ModelConfig(provider="anthropic", model="claude-opus-5-5", api_key_env="MY_CLAUDE_KEY")
    provider = AnthropicProvider(config)

    # A conversation can be begun: a chat starts, and says which variable is missing.
    conversation = provider.start("", TOOLS)
    assert provider.missing_key() == "MY_CLAUDE_KEY"

    # The first message is not sent.
    with pytest.raises(ProviderError, match="MY_CLAUDE_KEY is not set"):
        conversation.send("Hi")
    assert conversation._messages == []  # the send was taken back


def test_claude_with_its_key_or_a_gateway_without_one_misses_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claude = ModelConfig(provider="anthropic", model="claude-opus-5-5")
    gateway = ModelConfig(
        provider="anthropic", model="claude-opus-5-5", base_url="http://localhost:9000"
    )

    # No key in the shell, and no sign-in: the usual variable is the one missing.
    assert AnthropicProvider(claude).missing_key() == "ANTHROPIC_API_KEY"
    # A gateway whose settings name no variable is sent no key.
    assert AnthropicProvider(gateway).missing_key() is None

    monkeypatch.setenv("ANTHROPIC_API_KEY", "the-key-for-anthropic")
    assert AnthropicProvider(claude).missing_key() is None


@pytest.mark.parametrize(
    ("settings", "key", "address"),
    [
        # Anthropic's own API: the key in ANTHROPIC_API_KEY.
        pytest.param({}, "the-key-for-anthropic", "https://api.anthropic.com", id="anthropic"),
        # An address of one's own, and no variable named: no key is sent.
        pytest.param(
            {"base_url": "https://gateway.example.org"},
            "not-needed",
            "https://gateway.example.org",
            id="a-gateway-without-a-key",
        ),
        # An address of one's own, with the variable that holds its key.
        pytest.param(
            {"base_url": "https://gateway.example.org", "api_key_env": "MY_SERVER_KEY"},
            "the-key-for-my-server",
            "https://gateway.example.org",
            id="a-gateway-with-its-key",
        ),
    ],
)
def test_the_key_for_anthropic_goes_only_to_anthropic(
    settings: dict[str, str], key: str, address: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "the-key-for-anthropic")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "the-token-for-anthropic")
    monkeypatch.setenv("MY_SERVER_KEY", "the-key-for-my-server")
    config = ModelConfig(provider="anthropic", model="claude-opus-5-5", **settings)

    conversation = AnthropicProvider(config).start("", TOOLS)  # makes a real client; sends nothing

    assert conversation._get_client().api_key == key
    assert str(conversation._get_client().base_url).rstrip("/") == address
    if "base_url" in settings:
        # The sign-in token for Anthropic stays at home as well.
        assert conversation._get_client().auth_token is None


# ---------------------------------------------------------------------------
# The OpenAI protocol (OpenAI, vLLM, Ollama, ...)
# ---------------------------------------------------------------------------


def test_the_model_is_sent_the_instructions_and_tools() -> None:
    client = FakeOpenAI([openai_reply("Hello.")])

    OpenAIProvider(LOCAL, client).start("Be useful.", TOOLS).send("Hi")

    (request,) = client.requests
    assert request["model"] == "qwen"
    assert request["messages"] == [
        {"role": "system", "content": "Be useful."},
        {"role": "user", "content": "Hi"},
    ]
    assert request["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "search_entities",
                "description": "Find things by words.",
                "parameters": TOOLS[0].schema,
            },
        }
    ]
    # No limit on the reply is sent: a small local model would refuse the request.
    assert "max_tokens" not in request
    assert "max_completion_tokens" not in request


def test_the_models_reply_is_read() -> None:
    client = FakeOpenAI(
        [openai_reply(None, [("c1", "search_entities", '{"text": "pizza"}')], "tool_calls")]
    )

    reply = OpenAIProvider(LOCAL, client).start("", TOOLS).send("Find pizzas.")

    assert [(call.id, call.name, call.arguments) for call in reply.calls] == [
        ("c1", "search_entities", {"text": "pizza"})
    ]
    assert reply.stop == "tools"
    assert reply.text == ""
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (50, 7)


def test_arguments_that_are_not_json_become_an_unreadable_call() -> None:
    first = openai_reply(None, [("c1", "search_entities", "{text: pizza")], "tool_calls")
    client = FakeOpenAI([first, openai_reply("Done.")])
    conversation = OpenAIProvider(LOCAL, client).start("", TOOLS)

    reply = conversation.send("Find pizzas.")
    conversation.send(answers=[ToolAnswer("c1", False, "Not run.")])

    # No tool has this name: the loop does not run the call, and tells the model why.
    assert reply.calls[0].name == UNREADABLE_CALL
    assert default_registry().find(UNREADABLE_CALL) is None
    # The call is kept under its own name, without the text that could not be read.
    (kept,) = client.requests[1]["messages"][2]["tool_calls"]
    assert kept["function"] == {"name": "search_entities", "arguments": "{}"}


def test_answers_are_sent_as_tool_messages() -> None:
    first = openai_reply(None, [("c1", "search_entities", '{"text": "x"}')], "tool_calls")
    client = FakeOpenAI([first, openai_reply("Done.")])
    conversation = OpenAIProvider(LOCAL, client).start("", TOOLS)

    conversation.send("Find.")
    conversation.send(answers=[ToolAnswer("c1", False, "nothing found")])

    messages = client.requests[1]["messages"]
    assert messages[2]["role"] == "assistant"
    assert messages[2]["tool_calls"][0]["id"] == "c1"
    # The protocol cannot mark a failed call, so the text says it.
    assert messages[3] == {"role": "tool", "tool_call_id": "c1", "content": "Error: nothing found"}


def test_only_the_protocols_own_fields_are_sent_back() -> None:
    # Some servers add fields of their own to a reply, such as the model's reasoning.
    first = openai_reply("Let me look.", [("c1", "search_entities", '{"text": "x"}')], "tool_calls")
    first["choices"][0]["message"]["reasoning_content"] = "private reasoning"
    client = FakeOpenAI([first, openai_reply("Done.")])
    conversation = OpenAIProvider(LOCAL, client).start("", TOOLS)

    conversation.send("Find.")
    conversation.send(answers=[ToolAnswer("c1", True, "class X")])

    assert client.requests[1]["messages"][2] == {
        "role": "assistant",
        "content": "Let me look.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "search_entities", "arguments": '{"text": "x"}'},
            }
        ],
    }


def test_a_failed_send_leaves_the_conversation_as_it_was() -> None:
    unreachable = openai.APIConnectionError(request=httpx2.Request("POST", "http://localhost"))
    client = FakeOpenAI([unreachable, KeyboardInterrupt(), openai_reply("Hello.")])
    conversation = OpenAIProvider(LOCAL, client).start("Be useful.", TOOLS)

    with pytest.raises(ProviderError):
        conversation.send("Hi")
    with pytest.raises(KeyboardInterrupt):
        conversation.send("Hi")
    conversation.send("Hi")

    # The message is in the last request once, not three times.
    assert client.requests[2]["messages"] == [
        {"role": "system", "content": "Be useful."},
        {"role": "user", "content": "Hi"},
    ]


def test_an_empty_reply_is_an_ordinary_reply() -> None:
    client = FakeOpenAI([openai_reply(None), openai_reply("Hello.")])
    conversation = OpenAIProvider(LOCAL, client).start("Be useful.", TOOLS)

    empty = conversation.send("Hi")
    conversation.send("Hi again")

    # A reply, not an error. (The chat then says that the model answered nothing.)
    assert (empty.text, empty.calls, empty.stop) == ("", (), "end")
    assert client.requests[1]["messages"][2] == {"role": "assistant", "content": ""}


def test_a_reply_with_one_call_id_twice_is_not_taken() -> None:
    twice = openai_reply(
        None,
        [("c1", "search_entities", '{"text": "x"}'), ("c1", "search_entities", '{"text": "y"}')],
        "tool_calls",
    )
    client = FakeOpenAI([twice, openai_reply("Hello.")])
    conversation = OpenAIProvider(LOCAL, client).start("Be useful.", TOOLS)

    # An answer is matched to its call by the id, so these two cannot both be answered.
    with pytest.raises(ProviderError, match="two tool calls with the same id"):
        conversation.send("Find x and y.")
    conversation.send("Find x and y.")

    # The reply was not kept: the conversation is as it was before.
    assert client.requests[1]["messages"] == [
        {"role": "system", "content": "Be useful."},
        {"role": "user", "content": "Find x and y."},
    ]


def test_a_limit_on_the_reply_is_sent_only_when_the_manifest_sets_one() -> None:
    local = ModelConfig(
        provider="openai-compatible", model="qwen", base_url="http://x/v1", max_tokens=2000
    )
    client = FakeOpenAI([openai_reply("Hello.")])

    OpenAIProvider(local, client).start("", TOOLS).send("Hi")

    # Local servers know the limit as max_tokens. (For a model at OpenAI
    # itself, see test_providers_wire.py: it is reached in another protocol.)
    assert client.requests[0]["max_tokens"] == 2000


def test_a_request_too_large_for_the_model_is_explained() -> None:
    too_large = status_error(
        openai.BadRequestError, 400, "This model's maximum context length is 8192 tokens."
    )
    client = FakeOpenAI([too_large])

    with pytest.raises(ProviderError, match="too large for this model"):
        OpenAIProvider(LOCAL, client).start("", TOOLS).send("Hi")


def test_a_reply_cut_short_is_read_as_cut_off() -> None:
    client = FakeOpenAI([openai_reply("Half a", finish="length")])

    reply = OpenAIProvider(LOCAL, client).start("", TOOLS).send("Hi")

    assert reply.stop == "cut_off"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            openai.APIConnectionError(request=httpx2.Request("POST", "http://localhost:8000")),
            "cannot reach http://localhost:8000/v1; is the server running?",
        ),
        (status_error(openai.NotFoundError, 404, "no"), "does not know the model 'qwen'"),
        (
            status_error(openai.BadRequestError, 400, "tool choice is not enabled"),
            "--enable-auto-tool-choice",
        ),
    ],
)
def test_the_protocols_errors_are_explained(error: Exception, message: str) -> None:
    client = FakeOpenAI([error])

    with pytest.raises(ProviderError, match=message):
        OpenAIProvider(LOCAL, client).start("", TOOLS).send("Hi")


def test_a_local_server_needs_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    conversation = OpenAIProvider(LOCAL).start("", TOOLS)  # makes a real client; sends nothing

    assert conversation._get_client().api_key == "not-needed"


def test_openais_own_api_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = ModelConfig(provider="openai", model="gpt-something")
    provider = OpenAIProvider(config)

    # A conversation can be begun: a chat starts, and says which variable is missing.
    conversation = provider.start("", TOOLS)
    assert provider.missing_key() == "OPENAI_API_KEY"

    # The first message is not sent, and can be sent again once there is a key.
    with pytest.raises(ProviderError, match="no OpenAI key found; set OPENAI_API_KEY"):
        conversation.send("Hi")
    with pytest.raises(ProviderError, match="no OpenAI key found; set OPENAI_API_KEY"):
        conversation.send("Hi")


def test_a_server_misses_a_key_only_if_its_settings_name_a_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MY_SERVER_KEY", raising=False)
    named = ModelConfig(
        provider="openai-compatible",
        model="qwen",
        base_url="http://localhost:8000/v1",
        api_key_env="MY_SERVER_KEY",
    )

    assert OpenAIProvider(LOCAL).missing_key() is None  # a server that is sent no key
    assert OpenAIProvider(named).missing_key() == "MY_SERVER_KEY"
    with pytest.raises(ProviderError, match="MY_SERVER_KEY is not set"):
        OpenAIProvider(named).start("", TOOLS).send("Hi")

    monkeypatch.setenv("MY_SERVER_KEY", "the-key-for-my-server")
    assert OpenAIProvider(named).missing_key() is None


@pytest.mark.parametrize(
    ("settings", "key", "address"),
    [
        # OpenAI's own address is sent the key in OPENAI_API_KEY.
        ({"provider": "openai"}, "the-key-for-openai", "https://api.openai.com/v1/"),
        # A server at an address of its own that names no key gets the placeholder.
        (
            {"provider": "openai-compatible", "base_url": "http://localhost:8000/v1"},
            "not-needed",
            "http://localhost:8000/v1/",
        ),
        # A server at an address of its own that names its own variable gets that key.
        (
            {
                "provider": "openai-compatible",
                "base_url": "http://localhost:8000/v1",
                "api_key_env": "MY_SERVER_KEY",
            },
            "the-key-for-my-server",
            "http://localhost:8000/v1/",
        ),
    ],
)
def test_the_key_for_openai_goes_only_to_openai(
    settings: dict[str, str], key: str, address: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "the-key-for-openai")
    monkeypatch.setenv("MY_SERVER_KEY", "the-key-for-my-server")
    config = ModelConfig.model_validate({"model": "some-model", **settings})

    conversation = OpenAIProvider(config).start("", TOOLS)  # makes a real client; sends nothing

    assert conversation._get_client().api_key == key
    assert str(conversation._get_client().base_url) == address


def test_a_server_that_asks_for_a_key_is_told_how_to_name_one() -> None:
    # No key was sent to this server, so OPENAI_API_KEY is not the thing to check.
    client = FakeOpenAI([status_error(openai.AuthenticationError, 401, "no key")])

    with pytest.raises(ProviderError, match="asks for a key") as told:
        OpenAIProvider(LOCAL, client).start("", TOOLS).send("Hi")
    assert "set api_key_env to the name of the environment variable" in str(told.value)
    assert "OPENAI_API_KEY" not in str(told.value)


def test_an_error_of_a_server_does_not_show_the_password_in_its_address() -> None:
    behind_a_password = ModelConfig(
        provider="openai-compatible",
        model="qwen",
        base_url="https://ann:PASSWORD123@gateway.example/v1",
    )
    client = FakeOpenAI([status_error(openai.NotFoundError, 404, "no such model")])

    with pytest.raises(ProviderError, match="does not know the model") as told:
        OpenAIProvider(behind_a_password, client).start("", TOOLS).send("Hi")

    # The address is named, so that the person knows which server answered...
    assert "https://ann:***@gateway.example/v1" in str(told.value)
    # ...without the password: an error ends up on the screen and in a run's record.
    assert "PASSWORD123" not in str(told.value)


# ---------------------------------------------------------------------------
# A whole run, through a provider
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


def test_a_run_through_claude(workspace: Workspace) -> None:
    answer = {"answer": "There is one class, Book.", "terms": [NS + "Book"]}
    client = FakeAnthropic(
        [
            claude_reply(
                tool_use("toolu_1", "search_entities", {"ontology": "library", "text": "book"}),
                stop="tool_use",
            ),
            claude_reply(
                tool_use("toolu_2", FINISH, answer), stop="tool_use", model="claude-opus-4-8"
            ),
        ]
    )

    run = run_agent(
        AGENTS["explorer"],
        "What is there?",
        AnthropicProvider(CLAUDE, client),
        default_registry(),
        workspace,
    )

    assert run.outcome == "finished"
    assert run.result == answer
    assert run.model == "claude-opus-5-5"  # the model asked for
    assert [step.model for step in run.steps] == ["claude-opus-5-5", "claude-opus-4-8"]
    assert run.steps[0].cached_tokens == 900


def test_a_run_through_a_local_server(workspace: Workspace) -> None:
    finish = '{"answer": "Book.", "terms": ["http://example.org/lib#Book"]}'
    client = FakeOpenAI(
        [
            openai_reply(
                None,
                [("c1", "search_entities", '{"ontology": "library", "text": "book"}')],
                "tool_calls",
            ),
            openai_reply(None, [("c2", FINISH, finish)], "tool_calls"),
        ]
    )

    run = run_agent(
        AGENTS["explorer"],
        "What is there?",
        OpenAIProvider(LOCAL, client),
        default_registry(),
        workspace,
    )

    assert run.outcome == "finished"
    assert "class  Book" in run.steps[0].calls[0].answer


def test_two_calls_with_one_id_write_nothing_through_claude(workspace: Workspace) -> None:
    note = {"text": "Novels are books.", "ontology": "library"}
    client = FakeAnthropic(
        [
            claude_reply(
                tool_use("toolu_1", "write_block", note),
                tool_use("toolu_1", "write_block", note),
                stop="tool_use",
            ),
            # Asked for only if the reply above is taken.
            claude_reply(tool_use("toolu_2", GIVE_UP, {"reason": "Done."}), stop="tool_use"),
        ]
    )

    run = run_agent(
        AGENTS["editor"],
        "Write down what you know.",
        AnthropicProvider(CLAUDE, client),
        default_registry(),
        workspace,
    )

    # The reply was refused whole: neither call was carried out.
    assert BlockStore(workspace.blocks_dir).all() == []
    assert run.outcome == "error"
    assert "two tool calls with the same id" in run.problem


def test_two_calls_with_one_id_write_nothing_through_a_local_server(workspace: Workspace) -> None:
    note = '{"text": "Novels are books.", "ontology": "library"}'
    client = FakeOpenAI(
        [
            openai_reply(None, [("c1", "write_block", note), ("c1", "write_block", note)]),
            # Asked for only if the reply above is taken.
            openai_reply(None, [("c2", GIVE_UP, '{"reason": "Done."}')]),
        ]
    )

    run = run_agent(
        AGENTS["editor"],
        "Write down what you know.",
        OpenAIProvider(LOCAL, client),
        default_registry(),
        workspace,
    )

    # The reply was refused whole: neither call was carried out.
    assert BlockStore(workspace.blocks_dir).all() == []
    assert run.outcome == "error"
    assert "two tool calls with the same id" in run.problem


# ---------------------------------------------------------------------------
# Going on from an earlier conversation
# ---------------------------------------------------------------------------

EARLIER = [
    Exchange(
        text="Find x.",
        reply="Let me look.",
        calls=(ToolCall("call.1", "search_entities", {"text": "x"}),),
    ),
    Exchange(answers=(ToolAnswer("call.1", True, "class X"),), reply="Found it."),
]


def test_claude_goes_on_from_an_earlier_conversation() -> None:
    client = FakeAnthropic([claude_reply(text("Yes."))])

    AnthropicProvider(CLAUDE, client).start("Be useful.", TOOLS, EARLIER).send("Are you sure?")

    assert client.requests[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Find x."}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me look."},
                # An id another provider made up is made safe for Anthropic's API.
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "search_entities",
                    "input": {"text": "x"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": "class X",
                    "is_error": False,
                }
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Found it."}]},
        {"role": "user", "content": [{"type": "text", "text": "Are you sure?"}]},
    ]


def test_an_openai_style_model_goes_on_from_an_earlier_conversation() -> None:
    client = FakeOpenAI([openai_reply("Yes.")])

    OpenAIProvider(LOCAL, client).start("Be useful.", TOOLS, EARLIER).send("Are you sure?")

    assert client.requests[0]["messages"] == [
        {"role": "system", "content": "Be useful."},
        {"role": "user", "content": "Find x."},
        {
            "role": "assistant",
            "content": "Let me look.",
            "tool_calls": [
                {
                    "id": "call.1",
                    "type": "function",
                    "function": {"name": "search_entities", "arguments": '{"text": "x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call.1", "content": "class X"},
        {"role": "assistant", "content": "Found it."},
        {"role": "user", "content": "Are you sure?"},
    ]


# An earlier conversation that stopped right after the model asked for a
# tool: the tool had run, and its answer was never sent. The history ends
# with the call, and the answer comes with the first message (see
# ``agents/history.py``).
STOPPED_AT_A_CALL = [
    Exchange(
        text="Find x.",
        reply="Let me look.",
        calls=(ToolCall("call.1", "search_entities", {"text": "x"}),),
    )
]
THE_ANSWER_OWED = [ToolAnswer("call.1", True, "class X")]


def test_claude_gets_the_answer_to_a_call_of_an_earlier_conversation() -> None:
    client = FakeAnthropic([claude_reply(text("Found it."))])
    conversation = AnthropicProvider(CLAUDE, client).start("Be useful.", TOOLS, STOPPED_AT_A_CALL)

    conversation.send("Go on.", THE_ANSWER_OWED)

    # The call, and right after it its answer: the form the API asks for.
    assert client.requests[0]["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me look."},
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "search_entities",
                    "input": {"text": "x"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": "class X",
                    "is_error": False,
                },
                {"type": "text", "text": "Go on."},
            ],
        },
    ]


def test_an_openai_style_model_gets_the_answer_to_a_call_of_an_earlier_conversation() -> None:
    client = FakeOpenAI([openai_reply("Found it.")])
    conversation = OpenAIProvider(LOCAL, client).start("Be useful.", TOOLS, STOPPED_AT_A_CALL)

    conversation.send("Go on.", THE_ANSWER_OWED)

    assert client.requests[0]["messages"][2:] == [
        {
            "role": "assistant",
            "content": "Let me look.",
            "tool_calls": [
                {
                    "id": "call.1",
                    "type": "function",
                    "function": {"name": "search_entities", "arguments": '{"text": "x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call.1", "content": "class X"},
        {"role": "user", "content": "Go on."},
    ]


# ----- a send that is interrupted while its words are shown ------------------------------------


def test_ctrl_c_while_the_words_are_shown_leaves_the_conversation_as_it_was() -> None:
    client = FakeOpenAI([openai_reply("Hello.")])
    conversation = OpenAIProvider(LOCAL, client).start("Be useful.", TOOLS)
    assert isinstance(conversation, OpenAIConversation)  # a server at its own address
    messages_before = len(conversation._messages)  # the instructions alone

    def the_person_presses_ctrl_c(_words: str) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        conversation.send("Hi", on_text=the_person_presses_ctrl_c)

    # A send that did not end well is taken back whole. Whoever goes on
    # sends the same message again, and it must not be there twice.
    assert len(conversation._messages) == messages_before


# ----- a key, as it can be sent ---------------------------------------------------------------

# A made-up key. No message and no line of a log may ever hold it.
SECRET = "sk-SECRET-0123456789"


def test_white_space_at_the_ends_of_a_key_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    # The line break at its end is what a .env file made on Windows leaves behind.
    monkeypatch.setenv("MY_KEY", f"  {SECRET}\r\n")

    assert key_in("MY_KEY") == SECRET
    assert holds_a_key("MY_KEY")


@pytest.mark.parametrize("value", ["", "  ", "\r\n"])
def test_a_variable_of_white_space_alone_holds_no_key(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("MY_KEY", value)

    assert key_in("MY_KEY") is None
    assert not holds_a_key("MY_KEY")


@pytest.mark.parametrize(
    ("value", "what_is_wrong"),
    [
        pytest.param(
            "sk-SECRET\n0123456789",
            "holds a line break or another control character",
            id="a line break in its middle",
        ),
        pytest.param(
            "sk-SECRET-0123456789\x1b",
            "holds a line break or another control character",
            id="ESC at its end, which is no white space",
        ),
        pytest.param(
            "\u201csk-SECRET-0123456789\u201d",
            "holds a character that is not plain ASCII, such as a curly quote",
            id="pasted with its curly quotes",
        ),
    ],
)
def test_a_key_that_cannot_be_sent_is_refused_by_the_name_of_its_variable(
    monkeypatch: pytest.MonkeyPatch, value: str, what_is_wrong: str
) -> None:
    monkeypatch.setenv("MY_KEY", value)

    with pytest.raises(ProviderError) as told:
        key_in("MY_KEY")

    assert str(told.value) == (
        f"the key in MY_KEY {what_is_wrong}; set MY_KEY again, to the key alone"
    )
    assert "SECRET" not in str(told.value)  # the message never shows the key


def test_both_libraries_are_handed_a_key_without_the_white_space_at_its_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="semantic_agent")
    # Claude's usual variable, which the settings do not name, and a
    # variable that the settings of a server name.
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET + "\r")
    monkeypatch.setenv("MY_SERVER_KEY", SECRET + "\n")
    claude = AnthropicProvider(ModelConfig(provider="anthropic", model="claude-opus-5-5"))
    server = OpenAIProvider(
        ModelConfig(
            provider="openai-compatible",
            model="qwen",
            base_url="http://localhost:8000/v1",
            api_key_env="MY_SERVER_KEY",
        )
    )

    assert claude._get_client().api_key == SECRET
    assert server._get_client().api_key == SECRET
    # The debug log names each variable, and never the key.
    about_keys = [
        record.getMessage() for record in caplog.records if "the key in" in record.getMessage()
    ]
    assert about_keys == [
        "the key in ANTHROPIC_API_KEY had white space at its start or its end; "
        "it is used without it",
        "the key in MY_SERVER_KEY had white space at its start or its end; it is used without it",
    ]


@pytest.mark.parametrize(
    ("provider_class", "provider", "model"),
    [
        pytest.param(AnthropicProvider, "anthropic", "claude-opus-5-5", id="Claude"),
        pytest.param(OpenAIProvider, "openai", "gpt-thinker", id="a model at OpenAI"),
    ],
)
def test_no_client_is_made_with_a_key_that_cannot_be_sent(
    monkeypatch: pytest.MonkeyPatch,
    provider_class: type[AnthropicProvider] | type[OpenAIProvider],
    provider: str,
    model: str,
) -> None:
    monkeypatch.setenv("MY_KEY", "\u201csk-SECRET-0123456789\u201d")
    config = ModelConfig.model_validate(
        {"provider": provider, "model": model, "api_key_env": "MY_KEY"}
    )
    with_that_key = provider_class(config)

    # The HTTP library is never handed the key, so no error of its own can quote it.
    with pytest.raises(ProviderError, match="the key in MY_KEY holds a character that is not"):
        with_that_key._get_client()
    # The variable is set: what is wrong with it is not that a key is missing.
    assert with_that_key.missing_key() is None


# ---------------------------------------------------------------------------
# The client of a library, for a model on this machine and for any other
# ---------------------------------------------------------------------------
#
# ``client_of`` makes it. The two classes below stand in for a library's
# client and for the HTTP connection below it. What really goes over the
# wire, with a proxy set in the shell, is tested in test_providers_wire.py.


# The routes of each stand-in connection that was closed.
closed_connections: list[dict[str, None]] = []


class ConnectionOfOurs:
    """Stands in for a library's HTTP connection; says when it is closed."""

    def __init__(self, mounts: dict[str, None]) -> None:
        self.mounts = mounts

    def close(self) -> None:
        closed_connections.append(self.mounts)


class LibraryClient:
    """Stands in for a library's client; keeps what it was made with."""

    def __init__(self, **made_with: Any) -> None:
        self.made_with = made_with


def test_a_model_on_this_machine_gets_a_connection_of_ours_that_closes_itself() -> None:
    closed_connections.clear()
    config = ModelConfig(
        provider="openai-compatible", model="qwen", base_url="http://localhost:8000/v1"
    )

    client = client_of(LibraryClient, ConnectionOfOurs, config, "a-key")

    # The library is handed the key, the address, and a connection with the
    # one route that leads straight to this machine.
    connection = client.made_with["http_client"]
    assert client.made_with == {
        "api_key": "a-key",
        "base_url": "http://localhost:8000/v1",
        "http_client": connection,
    }
    assert connection.mounts == {"all://localhost": None}
    # A library's client can be copied, and the copies share the
    # connection. It stays open while one of them is used, and closes
    # itself when the last is thrown away.
    a_copy = LibraryClient(http_client=connection)
    del connection, client
    assert closed_connections == []
    del a_copy
    assert closed_connections == [{"all://localhost": None}]


@pytest.mark.parametrize("base_url", [None, "https://gateway.example/claude"])
def test_a_model_elsewhere_gets_the_client_the_library_makes_by_itself(
    base_url: str | None,
) -> None:
    config = ModelConfig(provider="anthropic", model="claude-opus-5-5", base_url=base_url)

    def no_connection_is_made(**_: Any) -> None:
        pytest.fail("a connection of ours was made for a model that is not on this machine")

    client = client_of(LibraryClient, no_connection_is_made, config, "a-key")

    # Exactly what the library was given before: a key and the address.
    assert client.made_with == {"api_key": "a-key", "base_url": base_url}
