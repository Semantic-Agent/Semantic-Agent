"""Run the existing agent loop with the user's authorized ChatGPT plan.

This is the third provider, beside ``anthropic_provider.py`` and
``openai_provider.py``. It reaches OpenAI's models with the session of
``semantic-agent chatgpt login`` (see ``chatgpt_auth.py``) where the other OpenAI
provider uses an API key, and what it uses is counted against the person's
ChatGPT plan.

It speaks OpenAI's "Responses" protocol, with two rules that plan usage
imposes: OpenAI keeps nothing of the conversation (``store`` is false), and
the reply arrives as a stream of events. So:

* **Each request carries its own history.** The conversation is a list of
  items (messages, tool calls, tool answers) that grows with every turn and
  is sent whole each time.
* **A turn only becomes part of that history after OpenAI confirms it
  completed**, with the event ``response.completed``. A stream that breaks
  off half-way leaves the conversation as it was, and in particular, a
  partial tool call can never reach the registry.

The parts, in the order of the file:

* ``ChatGPTProvider``, ``ChatGPTConversation``: what the loop talks to (see
  ``provider.py`` for the interface every provider has).
* ``plan_models``: which models the plan offers, for the chat's ``/model``.
* ``_input_items``: our tool answers and the person's words, as items.
* ``_reply_events``, ``_first_reply_bytes``, ``_json_reply_events``: reading
  the reply's events, also when a proxy between us and OpenAI has changed
  how the reply is labelled or framed.
* ``_completed_response``: waiting for the event that completes the reply.
* ``_read_reply``: turning the completed reply into our ``Reply``.
* ``_arguments_of``, ``_items_to_keep``: reading the arguments of a tool
  call, and what of a completed reply joins the history.
"""

from __future__ import annotations

import json
import logging
from codecs import BOM_UTF8
from contextlib import closing
from itertools import chain
from time import monotonic
from typing import TYPE_CHECKING, Any

from semantic_agent import chatgpt_auth, chatgpt_oauth
from semantic_agent.agents.provider import (
    UNREADABLE_CALL,
    ProviderError,
    Reply,
    Stop,
    ToolCall,
    Usage,
)
from semantic_agent.debug import DETAIL, as_json

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    import httpx2

    from semantic_agent.agents.provider import Exchange, ToolAnswer, ToolSpec

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# Our tools are declared to the model as one group, a "namespace", of this name.
NAMESPACE = "semantic_agent"

# The largest single event we accept in a reply.
# A completed Responses event can include every output item and its encrypted reasoning.
MAX_EVENT_BYTES = 16 * 1024 * 1024

# How a line of an event stream can begin ("server-sent events", SSE). Used
# to recognise a stream by its first bytes.
_SSE_FIELDS = (b"data:", b"event:", b":", b"id:", b"retry:")


class ChatGPTProvider:
    """Reaches a model through the person's ChatGPT plan."""

    def __init__(self, model: str, report: Callable[[str], None] | None = None) -> None:
        self.model = model  # the model's ID, as OpenAI lists it for the account
        # Shows the person a line of text. Used to say, before anything is
        # sent, which account and which plan a conversation will use.
        self.report = report

    def start(
        self, instructions: str, tools: Sequence[ToolSpec], history: Sequence[Exchange] = ()
    ) -> ChatGPTConversation:
        """Begin a conversation. Nothing is sent to the model yet.

        Raises:
            ProviderError: if nobody is signed in.
        """

        # Showing the saved account needs only a currently valid session. Renew
        # ahead of expiry when the user actually sends their message.
        session = chatgpt_auth.active_session(renew_early=False)
        if self.report is not None:
            self.report(
                f"Using ChatGPT plan · {session.label} · {self.model}\n"
                f"Manage usage: {chatgpt_oauth.USAGE_URL}"
            )
        return ChatGPTConversation(self.model, session.client_id, instructions, tools, history)


class ChatGPTConversation:
    """One conversation with a model, on the plan of the account it was started with."""

    def __init__(
        self,
        model: str,
        client_id: str,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange],
    ) -> None:
        self.model = model
        # The account the conversation began with. If another account
        # becomes active meanwhile, the conversation stops, not switches.
        self.client_id = client_id
        self.instructions = instructions

        # The tools, in the form the Responses protocol wants: each one a
        # "function", all of them grouped in one namespace. (So `self.tools`
        # holds one entry, the group; the debug log wants the number of tools.)
        self.number_of_tools = len(tools)
        self.tools = []
        if tools:
            functions = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema,
                    "strict": False,
                }
                for tool in tools
            ]
            self.tools.append(
                {
                    "type": "namespace",
                    "name": NAMESPACE,
                    "description": "Tools for working with this ontology project.",
                    "tools": functions,
                }
            )
        # Everything said and done so far, as the items sent with each
        # request. An earlier conversation that is reopened, or carried
        # over from another model, is written out in the same form.
        self.history: list[dict[str, Any]] = []
        for exchange in history:
            self.history.extend(_input_items(exchange.text, exchange.answers))
            if exchange.reply:
                self.history.append({"role": "assistant", "content": exchange.reply})
            for call in exchange.calls:
                self.history.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "namespace": NAMESPACE,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    }
                )

    def send(
        self,
        text: str = "",
        answers: Sequence[ToolAnswer] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        """Send the person's words and the answers to tool calls; return the model's reply.

        If this raises, or the model refuses, the conversation is left as
        it was before, so the same thing can be sent again. ``on_text`` is
        called with each piece of the model's words as it arrives (see
        ``Conversation.send``).

        Raises:
            ProviderError: if the session has ended, OpenAI cannot be
                reached or declines, or the reply cannot be read.
        """

        if not text and not answers:
            raise ValueError("there is nothing to send")

        # The access token to use now; renewed first if it is about to run out.
        session = chatgpt_auth.active_session(self.client_id)

        # What this turn adds. It joins the history only once the reply is complete.
        pending = _input_items(text, answers)
        payload = {
            "model": self.model,
            "instructions": self.instructions,
            "tools": self.tools,
            "input": self.history + pending,
            "store": False,
            "stream": True,
            # Because OpenAI stores nothing, the model's private reasoning
            # comes back to us in sealed form, to be sent along next time.
            "include": ["reasoning.encrypted_content"],
        }
        endpoint = f"{chatgpt_oauth.RESOURCE}/responses"

        # The debug log: what goes over the wire, and what comes back. The
        # payload holds no token: that travels in a header, which is never
        # written down. (Asking first keeps the text from being made when
        # the mode is off.)
        if log.isEnabledFor(logging.DEBUG):
            size = len(as_json(payload, packed=True).encode("utf-8"))
            log.debug(
                "request to %s on a ChatGPT plan, at %s: %d item(s), %d tool(s), about %d bytes",
                self.model,
                endpoint,
                len(self.history) + len(pending),
                self.number_of_tools,
                size,
            )
            if log.isEnabledFor(DETAIL):
                log.log(DETAIL, "the request in full:\n%s", as_json(payload))
        started = monotonic()

        with chatgpt_oauth.connection("receive the ChatGPT reply", endpoint) as client:
            import httpx2

            request = client.build_request(
                "POST",
                endpoint,
                headers={
                    "Authorization": f"Bearer {session.access_token}",
                    "Accept": "text/event-stream",
                    "Accept-Encoding": "identity",
                    "Cache-Control": "no-store",
                },
                json=payload,
                timeout=httpx2.Timeout(30, read=120),
            )
            # Once response headers arrive the model may be running. Read the stream
            # outside the retry so an interruption cannot submit the same turn twice.
            with closing(chatgpt_oauth.send(client, request, stream=True)) as response:
                data = _completed_response(_reply_events(response), on_text)
        if log.isEnabledFor(DETAIL):
            log.log(
                DETAIL,
                "the reply in full, after %.2f s:\n%s",
                monotonic() - started,
                as_json(data),
            )
        try:
            reply = _read_reply(data, self.model)
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ProviderError("OpenAI returned an unreadable ChatGPT reply.") from None
        if reply.stop != "refused":
            # Preserve completed output items, including encrypted reasoning between
            # tool calls. The run record keeps only the public text and tool calls.
            self.history = self.history + pending + _items_to_keep(data["output"])
        return reply


def plan_models() -> list[tuple[str, str]]:
    """Return the models that the signed-in ChatGPT plan offers, as (ID, name) pairs.

    Returns an empty list if nobody is signed in; then nothing is sent.

    Raises:
        ProviderError: if somebody is signed in and OpenAI cannot be asked.
    """

    client_id = chatgpt_auth.signed_in()
    if client_id is None:
        return []
    return chatgpt_auth.available_models(client_id)


def _input_items(text: str, answers: Sequence[ToolAnswer]) -> list[dict[str, Any]]:
    """Write tool answers and the person's words as items of a request.

    The answers come first: the model asked for them before the person
    spoke again.
    """

    items: list[dict[str, Any]] = [
        {
            "type": "function_call_output",
            "call_id": answer.call_id,
            "output": answer.text if answer.ok else f"Error: {answer.text}",
        }
        for answer in answers
    ]
    if text:
        items.append({"role": "user", "content": text})
    return items


def _first_reply_bytes(chunks: Iterator[bytes]) -> bytes:
    """Recognize a framing prefix even if the server splits it across network reads."""
    prefix = b""
    for chunk in chunks:
        prefix += chunk
        if BOM_UTF8.startswith(prefix) and prefix != BOM_UTF8:
            continue
        prefix = prefix.removeprefix(BOM_UTF8).lstrip()
        if prefix and not any(
            field.startswith(prefix) and field != prefix for field in _SSE_FIELDS
        ):
            return prefix
    return prefix


def _reply_events(response: httpx2.Response) -> Iterator[httpx2.ServerSentEvent]:
    """Read the original response once. Its body can be correctly framed despite a wrong header."""
    import httpx2

    chatgpt_oauth.check_response(response)
    media_type = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
    if media_type == "text/event-stream":
        log.log(DETAIL, "the reply has status %d and is a stream of events", response.status_code)
        yield from httpx2.EventSource(response, max_event_size=MAX_EVENT_BYTES)
        return

    # Out of the ordinary, so it is in the less detailed log as well: the
    # reply is not labelled as the stream of events it should be.
    log.debug(
        "the reply has status %d and is labelled '%s', not 'text/event-stream': "
        "it is read by what its first bytes say",
        response.status_code,
        media_type,
    )

    chunks = response.iter_bytes()
    prefix = _first_reply_bytes(chunks)
    body = chain((prefix,), chunks)
    if prefix.startswith(_SSE_FIELDS):
        # Replay the inspected bytes to the SSE parser. These bytes are already
        # decompressed, and the original response and socket stay open while we read.
        with closing(
            httpx2.Response(
                response.status_code,
                headers={"Content-Type": "text/event-stream"},
                content=body,
                request=response.request,
            )
        ) as stream:
            yield from httpx2.EventSource(stream, max_event_size=MAX_EVENT_BYTES)
        return
    if prefix.startswith(b"{"):
        yield from _json_reply_events(body)
        return

    if not prefix:
        kind = "an empty body"
    elif prefix.startswith(b"<") or media_type == "text/html":
        kind = "an HTML or XML page"
    else:
        kind = "a body without recognizable ChatGPT reply data"
    # Only report known media types. Header parameters and body text can be private.
    header = "unrecognized Content-Type" if media_type else "no Content-Type header"
    if media_type in ("text/plain", "text/html", "application/json", "application/octet-stream"):
        header = f"Content-Type {media_type}"
    raise ProviderError(
        f"api.openai.com returned {kind} (HTTP {response.status_code}, {header}). "
        "Check whether a network proxy is replacing the model reply."
    )


def _json_reply_events(chunks: Iterable[bytes]) -> Iterator[httpx2.ServerSentEvent]:
    """Accept a complete Responses document or JSON events with the same completion checks."""
    import httpx2

    body = bytearray()
    for chunk in chunks:
        if len(body) + len(chunk) > MAX_EVENT_BYTES:
            raise ProviderError("The JSON reply from api.openai.com exceeded 16 MiB.")
        body.extend(chunk)
    # A single formatted JSON document may span lines. Some gateways instead
    # deliver one complete Responses event per line.
    try:
        message = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        for line in body.splitlines():
            if line.strip():
                try:
                    yield httpx2.ServerSentEvent(data=line.decode("utf-8"))
                except UnicodeDecodeError:
                    raise ProviderError(
                        "The ChatGPT endpoint returned invalid UTF-8 JSON."
                    ) from None
        return
    if isinstance(message, dict) and message.get("object") == "response":
        status = message.get("status")
        if status not in ("completed", "failed", "incomplete"):
            raise ProviderError("OpenAI did not confirm completion of the ChatGPT reply.")
        message = {"type": f"response.{status}", "response": message}
    elif isinstance(message, dict) and "error" in message and "type" not in message:
        message = {"type": "error", "error": message["error"]}
    yield httpx2.ServerSentEvent(data=json.dumps(message))


def _completed_response(
    events: Iterable[httpx2.ServerSentEvent], on_text: Callable[[str], None] | None = None
) -> dict[str, Any]:
    """Read events until the one that completes the reply, and return the reply.

    ``on_text`` is called with each piece of the model's words on the way.

    Raises:
        PlanError: if OpenAI reports an error in the stream.
        ProviderError: if the stream ends, or the reply is cut short, before
            OpenAI has confirmed that it is complete.
    """

    # Some streams send the final items separately and omit them from the final envelope.
    # So the finished items are collected as they arrive, by their position.
    items: dict[int, dict[str, Any]] = {}
    for event in events:
        if not event.data:
            continue
        if event.data == "[DONE]":
            break
        try:
            message = event.json()
        except ValueError:
            raise ProviderError("OpenAI returned an unreadable ChatGPT stream event.") from None
        if not isinstance(message, dict):
            raise ProviderError("OpenAI returned an invalid ChatGPT stream event.")
        kind = message.get("type", event.event)
        if kind == "response.output_text.delta":
            # A piece of the model's words. It is only passed on for reading
            # along; the reply itself is taken from the completed items.
            piece = message.get("delta")
            if on_text is not None and isinstance(piece, str) and piece:
                on_text(piece)
        elif kind == "response.output_item.done":
            item, index = message.get("item"), message.get("output_index")
            if isinstance(item, dict) and isinstance(index, int):
                items[index] = item
        elif kind == "response.completed":
            final = message.get("response")
            if not isinstance(final, dict) or final.get("status") != "completed":
                raise ProviderError("OpenAI did not confirm completion of the ChatGPT reply.")
            if not final.get("output") and items:
                final["output"] = [items[index] for index in sorted(items)]
            return final
        elif kind in ("error", "response.failed"):
            response = message.get("response")
            error = response.get("error") if isinstance(response, dict) else None
            error = error or message.get("error") or message
            code = error.get("code", "") if isinstance(error, dict) else ""
            raise chatgpt_oauth.PlanError(code if isinstance(code, str) else "")
        elif kind == "response.incomplete":
            raise ProviderError(
                "The ChatGPT reply was incomplete. Try again with a shorter request."
            )
    raise ProviderError("The ChatGPT stream ended before the reply completed. Try again.")


def _read_reply(data: dict[str, Any], model: str) -> Reply:
    """Turn a completed reply from OpenAI into our ``Reply``.

    A reply holds a list of items: messages (text for the person, or a
    refusal) and tool calls. Items of other kinds, such as the sealed
    reasoning, are not for us to read.
    """

    text = []
    calls = []
    refused = False
    output = data["output"]
    if not isinstance(output, list):
        raise ValueError
    for item in output:
        if item["type"] == "message":
            for part in item["content"]:
                if part["type"] == "output_text":
                    text.append(part["text"])
                elif part["type"] == "refusal":
                    refused = True
                    text.append(part["refusal"])
        elif item["type"] == "function_call":
            call_id, name = item["call_id"], item["name"]
            if not isinstance(call_id, str) or not call_id or not isinstance(name, str):
                raise ValueError
            if item.get("namespace") not in (None, NAMESPACE) or item.get("status") not in (
                None,
                "completed",
            ):
                raise ProviderError("OpenAI returned an unexpected ChatGPT tool call.")
            args = _arguments_of(item)
            if args is None:
                # As with Chat Completions: a call under a name no tool has. The
                # loop does not run it, and tells the model what was wrong.
                name = UNREADABLE_CALL
                args = {}
            calls.append(ToolCall(call_id, name, args))
    if not calls and not text:
        raise ProviderError("OpenAI returned a ChatGPT reply without text or tool calls.")
    if len({call.id for call in calls}) != len(calls):
        raise ProviderError("OpenAI returned duplicate ChatGPT tool call IDs.")
    # Why the model stopped, in our words.
    stop: Stop
    if refused:
        stop = "refused"
    elif calls:
        stop = "tools"
    else:
        stop = "end"

    # Token counts, where OpenAI gives them; zero where it does not.
    usage = data.get("usage") or {}
    details = usage.get("input_tokens_details") or {}
    return Reply(
        text="\n".join(text),
        calls=tuple(calls),
        stop=stop,
        model=data.get("model") or model,
        usage=Usage(
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            details.get("cached_tokens", 0),
        ),
    )


def _arguments_of(item: dict[str, Any]) -> dict[str, Any] | None:
    """Read the arguments of a tool call, which arrive as JSON text.

    Returns:
        The arguments, or ``None`` if the text is not a JSON object.
    """

    try:
        arguments = json.loads(item["arguments"])
    except (ValueError, TypeError):
        return None
    return arguments if isinstance(arguments, dict) else None


def _items_to_keep(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the items of a completed reply as they join the history.

    They are kept as they came, with one exception. The arguments of a tool
    call that could not be read as JSON are not sent back with every later
    request: such a call is kept with empty arguments, and the answer to it
    says what was wrong.
    """

    kept = []
    for item in output:
        if item["type"] == "function_call" and _arguments_of(item) is None:
            # A copy with other arguments; the reply itself is not changed.
            item = {**item, "arguments": "{}"}
        kept.append(item)
    return kept
