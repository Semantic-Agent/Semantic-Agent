"""A conversation with a model at OpenAI itself, in OpenAI's "Responses" protocol.

``openai_provider.py`` reaches a model with the protocol called "chat
completions", which OpenAI and many local servers speak. OpenAI's own
models that reason before they answer refuse tools there, and take them
with the newer "Responses" protocol only. So a model at OpenAI itself
(``provider = "openai"``) has its conversation here, and a server at an
address of its own (``provider = "openai-compatible"``) keeps the one in
``openai_provider.py``. ``OpenAIProvider.start`` chooses between the two;
the client of the library and the reading of errors are the same for both.

How a conversation is kept
--------------------------
OpenAI is asked to keep nothing of it (``store`` is false). So every
request sends the whole conversation again, as a list of items: the
person's words, the model's words, its tool calls, our answers to them.

The model's reasoning is one more kind of item. It comes back sealed: we
cannot read it. It is sent along with the next request as it came, so that
the model can go on from what it thought before it called a tool.

A turn joins the list only after its reply has been read whole. A send
that fails, or that the model refuses, leaves the conversation as it was.

The reply is asked for whole, not piece by piece, as in
``openai_provider.py``. How hard the model thinks is sent only when the
model's settings say it (``effort``).

The parts, in the order of the file:

* ``OpenAIResponsesConversation``: what the loop talks to (see
  ``provider.py`` for the interface every conversation has).
* ``_input_items``: our tool answers and the person's words, as items.
* ``_reply_from``: turning OpenAI's response into our ``Reply``.
* ``_arguments_of``, ``_items_to_keep``: reading the arguments of a tool
  call, and what of a reply joins the conversation.

(``chatgpt_provider.py`` speaks the same protocol for a ChatGPT plan, with
its own sign-in and a stream of events. The two files do not share code:
that one is proven with a real sign-in, and is left as it is.)
"""

from __future__ import annotations

import json
import logging
from time import monotonic
from typing import TYPE_CHECKING, Any

from semantic_agent.agents.openai_provider import explained
from semantic_agent.agents.provider import (
    UNREADABLE_CALL,
    ProviderError,
    Reply,
    Stop,
    ToolCall,
    Usage,
    log_reply,
    log_request,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from semantic_agent.agents.provider import Exchange, ToolAnswer, ToolSpec
    from semantic_agent.settings import ModelConfig

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


class OpenAIResponsesConversation:
    """One conversation with a model at OpenAI. It keeps every item sent so far."""

    def __init__(
        self,
        get_client: Callable[[], Any],
        config: ModelConfig,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange] = (),
    ) -> None:
        # How the library's client is had: asked for at each send, and made
        # at the first (see ``OpenAIProvider.start``).
        self._get_client = get_client
        self._config = config
        self._instructions = instructions
        # The tools, in the shape the Responses protocol expects.
        self._tools = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.schema,
                # "Strict" would oblige a tool to require every one of its
                # arguments. Ours have arguments that may be left out.
                "strict": False,
            }
            for tool in tools
        ]
        # Everything said and done so far, as the items sent with each
        # request. An earlier conversation to go on from is written into
        # the list as if it had taken place here: what we sent, then the
        # model's words and its tool calls.
        self._items: list[dict[str, Any]] = []
        for exchange in history:
            self._items.extend(_input_items(exchange.text, exchange.answers))
            if exchange.reply:
                self._items.append({"role": "assistant", "content": exchange.reply})
            for call in exchange.calls:
                self._items.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        # The protocol carries the arguments as JSON text.
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    }
                )

    def send(
        self,
        text: str = "",
        answers: Sequence[ToolAnswer] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        """Send the next message and return the model's reply.

        If sending fails, or the model refuses, the conversation is left as
        it was before the call. ``on_text`` is called once, with all the
        model's words: the reply is asked for whole.

        Raises:
            ProviderError: if the model cannot be reached, the request is
                refused, or the reply cannot be taken.
        """

        if not answers and not text:
            msg = "there is nothing to send"
            raise ValueError(msg)

        # A key that is missing is found here, before anything is sent.
        client = self._get_client()

        # What this turn adds. It joins the conversation only at the end,
        # once the reply is read, so there is nothing to take back if
        # anything goes wrong on the way, Ctrl-C included.
        pending = _input_items(text, answers)

        request: dict[str, Any] = {
            "model": self._config.model,
            "instructions": self._instructions,
            "input": self._items + pending,
            # OpenAI keeps nothing of the conversation.
            "store": False,
            # Because it keeps nothing, the model's reasoning must come back
            # to us, sealed, to be sent along next time.
            "include": ["reasoning.encrypted_content"],
        }
        if self._tools:
            request["tools"] = self._tools
        if self._config.max_tokens is not None:
            # This protocol's name for the limit on one reply. The model's
            # reasoning counts towards it.
            request["max_output_tokens"] = self._config.max_tokens
        if self._config.effort is not None:
            # How hard the model thinks. Left out of the settings, nothing is
            # sent, and the model thinks as OpenAI has set it to.
            request["reasoning"] = {"effort": self._config.effort}

        # The debug log: what goes over the wire, and what comes back. The
        # request holds no key: the library sends that in a header of its own.
        log_request(
            log,
            self._config.model,
            f"at {self._config.location}",
            f"{len(self._items) + len(pending)} item(s)",
            len(self._tools),
            request,
        )
        started = monotonic()

        response = explained(lambda: client.responses.create(**request), self._config)
        log_reply(log, started, response)

        # The library's object, written out as plain dictionaries and
        # lists: the items of the reply are sent back in that form.
        data: dict[str, Any] = response.to_dict(mode="json")
        reply = _reply_from(data, self._config)
        if on_text is not None and reply.text:
            on_text(reply.text)

        if reply.stop != "refused":
            # A refused exchange is not kept. Any other is.
            self._items = self._items + pending + _items_to_keep(data.get("output") or [])
        return reply


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _input_items(text: str, answers: Sequence[ToolAnswer]) -> list[dict[str, Any]]:
    """Write our part of one step as items: one per answer to a tool call, then any text.

    The answers come first: the model asked for them before the person
    spoke again.
    """

    items: list[dict[str, Any]] = []
    for answer in answers:
        # The protocol has no field that marks a failed call, so the text says it.
        output = answer.text if answer.ok else f"Error: {answer.text}"
        items.append({"type": "function_call_output", "call_id": answer.call_id, "output": output})
    if text:
        items.append({"role": "user", "content": text})
    return items


def _arguments_of(item: dict[str, Any]) -> dict[str, Any] | None:
    """Read the arguments of a tool call, which arrive as JSON text.

    Returns:
        The arguments, or ``None`` if the text is not a JSON object.
    """

    try:
        arguments = json.loads(item.get("arguments") or "{}")
    except (ValueError, TypeError):
        return None
    return arguments if isinstance(arguments, dict) else None


def _reply_from(data: dict[str, Any], config: ModelConfig) -> Reply:
    """Turn OpenAI's response into a ``Reply``.

    A response holds a list of items: messages (words for the person, or a
    refusal), tool calls, and the sealed reasoning, which is not for us to
    read.

    Raises:
        ProviderError: if OpenAI says the response failed, or two tool
            calls of the reply carry the same id.
    """

    if data.get("status") == "failed":
        # The request was taken, and the model then could not answer it.
        error = data.get("error") or {}
        said = error.get("message") or "the response failed"
        msg = f"{config.location} reported an error: {said}"
        raise ProviderError(msg)

    words = []
    calls = []
    refused = False
    for item in data.get("output") or []:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    words.append(part.get("text") or "")
                elif part.get("type") == "refusal":
                    refused = True
                    words.append(part.get("refusal") or "")
        elif item.get("type") == "function_call":
            call_id = item.get("call_id") or ""
            arguments = _arguments_of(item)
            if arguments is None:
                # Not readable: a call under a name no tool has. The loop does
                # not run it, and tells the model, which can write the call again.
                calls.append(ToolCall(id=call_id, name=UNREADABLE_CALL, arguments={}))
                continue
            calls.append(ToolCall(id=call_id, name=item.get("name") or "", arguments=arguments))

    if len({call.id for call in calls}) != len(calls):
        # An answer is matched to its call by the id, so two calls with one
        # id cannot both be answered. Such a reply is not taken at all.
        msg = "the model's reply holds two tool calls with the same id; try again"
        raise ProviderError(msg)

    # Why the model stopped, in our words. A response that did not come to
    # its end is "incomplete", and says why.
    incomplete = data.get("status") == "incomplete"
    filtered = (data.get("incomplete_details") or {}).get("reason") == "content_filter"
    stop: Stop
    if refused or (incomplete and filtered):
        stop = "refused"
    elif incomplete:
        stop = "cut_off"
    elif calls:
        stop = "tools"
    else:
        stop = "end"

    # Token counts, where OpenAI gives them; zero where it does not.
    usage = data.get("usage") or {}
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
    return Reply(
        text="\n".join(words),
        calls=tuple(calls),
        stop=stop,
        model=data.get("model") or config.model,
        usage=Usage(
            input_tokens=usage.get("input_tokens") or 0,
            output_tokens=usage.get("output_tokens") or 0,
            cached_tokens=cached,
        ),
    )


def _items_to_keep(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the items of a reply as they join the conversation.

    They are kept as they came, with two exceptions.

    * The arguments of a tool call that could not be read as JSON are not
      sent back with every later request. Such a call is kept with empty
      arguments; the answer to it says what was wrong.
    * Sealed reasoning is kept only when something follows it. OpenAI
      refuses a request in which reasoning stands with nothing after it,
      which is what a reply that was cut off while the model was still
      thinking leaves behind.
    """

    kept = []
    for item in output:
        if item.get("type") == "function_call" and _arguments_of(item) is None:
            # A copy with other arguments; the reply itself is not changed.
            item = {**item, "arguments": "{}"}
        kept.append(item)
    while kept and kept[-1].get("type") == "reasoning":
        kept.pop()
    return kept
