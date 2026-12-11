"""A stand-in for a model's server, shared by the tests that need one.

It is a small HTTP server on this machine that hands out prepared answers
and keeps every request it receives. With it, the real ``anthropic`` and
``openai`` libraries can be used in tests: only the server at the other end
is a stand-in, and no request leaves this machine.

* ``StandIn``        the server
* ``claude_stream``  the events of one streamed reply, as Anthropic's API sends them
* ``openai_answer``  one reply of an OpenAI-style server
* ``responses_answer``  one reply of OpenAI itself, in its Responses protocol
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class StandIn:
    """A small HTTP server that hands out prepared answers and keeps the requests."""

    def __init__(self) -> None:
        # Each answer: status, content type, body, and how many bytes of the
        # body the headers announce (more than the body has, for an answer
        # that breaks off).
        self.answers: list[tuple[int, str, bytes, int]] = []
        self.requests: list[dict[str, Any]] = []  # each: path, headers, body (parsed JSON)
        # The models the server lists when it is asked which it offers, and
        # the headers of each such question. None: it does not answer that
        # question (as a server that only knows how to chat).
        self.models: list[str] | None = None
        self.questions: list[dict[str, str]] = []
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                # Header names are kept in lower case, whatever way they were sent.
                headers = {name.lower(): value for name, value in self.headers.items()}
                stand_in.requests.append({"path": self.path, "headers": headers, "body": body})
                status, content_type, answer, announced = stand_in.answers.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(announced))
                self.end_headers()
                self.wfile.write(answer)

            def do_GET(self) -> None:
                # The one question answered: "which models do you offer?",
                # in a form that both the Anthropic and the OpenAI library read.
                if stand_in.models is None or not self.path.split("?")[0].endswith("/models"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                headers = {name.lower(): value for name, value in self.headers.items()}
                stand_in.questions.append(headers)
                listed = [
                    {
                        "id": model,
                        "object": "model",
                        "type": "model",
                        "display_name": model,
                        "created": 0,
                        "created_at": "2026-01-01T00:00:00Z",
                        "owned_by": "stand-in",
                    }
                    for model in stand_in.models
                ]
                answer = {"object": "list", "data": listed, "has_more": False}
                if stand_in.models:
                    answer["first_id"] = stand_in.models[0]
                    answer["last_id"] = stand_in.models[-1]
                body = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_arguments: object) -> None:
                pass  # keep the test output quiet

        # Port 0 lets the operating system pick a free port.
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer_json(self, data: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.answers.append((status, "application/json", body, len(body)))

    def answer_stream(self, events: list[dict[str, Any]], breaks_off: bool = False) -> None:
        """Prepare a streamed answer: one event after the other, as Anthropic sends them.

        With ``breaks_off``, the connection is lost after these events: the
        headers announce a longer answer than is sent, and the server hangs up.
        """

        text = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        body = text.encode()
        announced = len(body) + 100 if breaks_off else len(body)
        self.answers.append((200, "text/event-stream", body, announced))

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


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
        deltas: list[dict[str, Any]]
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            # Words arrive one at a time, each with the space after it.
            deltas = [
                {"type": "text_delta", "text": piece}
                for piece in re.findall(r"\S+\s*|\s+", block["text"])
            ]
        elif block["type"] == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [{"type": "signature_delta", "signature": block["signature"]}]
        else:  # tool_use: the arguments arrive as pieces of JSON text
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        for delta in deltas:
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


def responses_answer(
    text: str | None,
    calls: list[tuple[str, str, str]] = (),  # type: ignore[assignment]
    *,
    sealed: str | None = None,
    refusal: str | None = None,
    cut_off_by: str | None = None,
) -> dict[str, Any]:
    """One reply of OpenAI itself, in its Responses protocol. Each call is (id, name, JSON text).

    ``sealed`` is the model's reasoning as OpenAI hands it over: a text we
    cannot read, which comes first in the reply. ``refusal`` is what the
    model says when it declines. ``cut_off_by`` names why the reply did not
    come to its end, such as "max_output_tokens".
    """

    output: list[dict[str, Any]] = []
    if sealed is not None:
        output.append(
            {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": sealed}
        )
    parts: list[dict[str, Any]] = []
    if text is not None:
        parts.append({"type": "output_text", "text": text, "annotations": []})
    if refusal is not None:
        parts.append({"type": "refusal", "refusal": refusal})
    if parts:
        output.append(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": parts,
            }
        )
    for call_id, name, arguments in calls:
        output.append(
            {
                "id": f"fc_{call_id}",
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "status": "completed",
            }
        )
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "incomplete" if cut_off_by else "completed",
        "incomplete_details": {"reason": cut_off_by} if cut_off_by else None,
        "model": "gpt-thinker-2026-01-01",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 50,
            "input_tokens_details": {"cached_tokens": 20},
            "output_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 3},
            "total_tokens": 57,
        },
    }
