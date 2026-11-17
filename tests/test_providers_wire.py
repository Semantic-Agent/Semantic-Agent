"""Tests of the providers with the real libraries, against a stand-in server.

``test_providers.py`` replaces the libraries' clients by fakes. Here the
real ``anthropic`` and ``openai`` libraries are used, and only the server
at the other end is a stand-in: a small HTTP server on this machine that
answers the way Anthropic's API and an OpenAI-style server do. So these
tests check what is really sent over the wire, and that real replies and
real errors are read correctly. No request leaves this machine.
"""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from semantic_agent.agents import ProviderError, ToolAnswer, ToolSpec
from semantic_agent.agents.anthropic_provider import AnthropicProvider
from semantic_agent.agents.openai_provider import OpenAIProvider
from semantic_agent.cli import app
from semantic_agent.workspace import MANIFEST_NAME, ModelConfig

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

TOOLS = [
    ToolSpec(
        name="search_entities",
        description="Find things by words.",
        schema={"type": "object", "properties": {"text": {"type": "string"}}},
    )
]


# ---------------------------------------------------------------------------
# The stand-in server
# ---------------------------------------------------------------------------


class StandIn:
    """A small HTTP server that hands out prepared answers and keeps the requests."""

    def __init__(self) -> None:
        self.answers: list[tuple[int, str, bytes]] = []  # status, content type, body
        self.requests: list[dict[str, Any]] = []  # each: path, headers, body (parsed JSON)
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                # Header names are kept in lower case, whatever way they were sent.
                headers = {name.lower(): value for name, value in self.headers.items()}
                stand_in.requests.append({"path": self.path, "headers": headers, "body": body})
                status, content_type, answer = stand_in.answers.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *_arguments: object) -> None:
                pass  # keep the test output quiet

        # Port 0 lets the operating system pick a free port.
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer_json(self, data: dict[str, Any], status: int = 200) -> None:
        self.answers.append((status, "application/json", json.dumps(data).encode()))

    def answer_stream(self, events: list[dict[str, Any]]) -> None:
        """Prepare a streamed answer: one event after the other, as Anthropic sends them."""

        text = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        self.answers.append((200, "text/event-stream", text.encode()))

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def server() -> Iterator[StandIn]:
    stand_in = StandIn()
    yield stand_in
    stand_in.stop()


def claude_stream(*blocks: dict[str, Any], stop: str = "end_turn") -> list[dict[str, Any]]:
    """The events of one streamed reply from Anthropic's API, holding these content blocks."""

    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 40,
                    "output_tokens": 1,
                    "cache_read_input_tokens": 500,
                    "cache_creation_input_tokens": 0,
                },
            },
        }
    ]
    for index, block in enumerate(blocks):
        start: dict[str, Any]
        delta: dict[str, Any]
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        elif block["type"] == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            delta = {"type": "signature_delta", "signature": block["signature"]}
        else:  # tool_use: the arguments arrive as pieces of JSON text
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events.append({"type": "content_block_delta", "index": index, "delta": delta})
        events.append({"type": "content_block_stop", "index": index})
    events.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 25},
        }
    )
    events.append({"type": "message_stop"})
    return events


def openai_answer(content: str | None, calls: list[tuple[str, str, str]] = ()) -> dict[str, Any]:  # type: ignore[assignment]
    """One reply of an OpenAI-style server. Each call is (id, name, JSON text)."""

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
        "choices": [
            {"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57},
    }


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


# ---------------------------------------------------------------------------
# The OpenAI protocol, with the real library
# ---------------------------------------------------------------------------


def test_a_conversation_over_the_openai_protocol(server: StandIn) -> None:
    server.answer_json(openai_answer(None, [("c1", "search_entities", '{"text": "x"}')]))
    server.answer_json(openai_answer("Found it."))
    config = ModelConfig(provider="openai", model="qwen", base_url=f"{server.url}/v1")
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
    config = ModelConfig(provider="openai", model="qwen", base_url="http://127.0.0.1:9/v1")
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
    config = ModelConfig(provider="openai", model="qwen", base_url=f"{server.url}/v1")

    with pytest.raises(ProviderError, match="must be started with --enable-auto-tool-choice"):
        OpenAIProvider(config).start("", TOOLS).send("Hi")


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
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.library]\nsource = "library.ttl"\n\n'
        f'[models.local]\nprovider = "openai"\nmodel = "qwen"\nbase_url = "{server.url}/v1"\n',
        encoding="utf-8",
    )
    search = '{"ontology": "library", "text": "book"}'
    finish = json.dumps({"answer": "There is one class, Book.", "terms": [NS + "Book"]})
    server.answer_json(openai_answer(None, [("c1", "search_entities", search)]))
    server.answer_json(openai_answer(None, [("c2", "finish", finish)]))

    result = runner.invoke(
        app, ["agent", "run", "explorer", "What is there?", "--workspace", str(tmp_path)]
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


def test_a_chat_from_the_terminal_to_the_server_and_back(server: StandIn, tmp_path: Path) -> None:
    (tmp_path / "library.ttl").write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":Book a owl:Class .\n",
        encoding="utf-8",
    )
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.library]\nsource = "library.ttl"\n\n'
        f'[models.local]\nprovider = "openai"\nmodel = "qwen"\nbase_url = "{server.url}/v1"\n',
        encoding="utf-8",
    )
    propose = json.dumps({"ontology": "library", "turtle": ":Essay a owl:Class ."})
    server.answer_json(openai_answer(None, [("c1", "propose_add", propose)]))
    server.answer_json(openai_answer("I proposed adding the class Essay."))
    server.answer_json(openai_answer("Good, Essay is now in the ontology."))

    # What the person types: a request, "y" at the question, a second message, /quit.
    typed = "Add a class Essay.\ny\nThanks.\n/quit\n"
    result = runner.invoke(
        app, ["chat", "--by", "ann", "--workspace", str(tmp_path)], input=typed
    )

    assert result.exit_code == 0, result.output
    assert "I proposed adding the class Essay." in result.output
    assert "Accept p-" in result.output
    assert "Ontology 'library' has changed." in result.output
    assert "Good, Essay is now in the ontology." in result.output
    assert "Chat kept as r-" in result.output
    # The accepted change is in the ontology's overlay; the original is untouched.
    assert ":Essay a owl:Class" in (tmp_path / "library.accepted.ttl").read_text(encoding="utf-8")
    # The model was told about the decision, in front of the person's next message.
    last_message = server.requests[2]["body"]["messages"][-1]
    assert last_message["role"] == "user"
    assert "The person accepted proposal p-" in last_message["content"]
    assert last_message["content"].endswith("Thanks.")
