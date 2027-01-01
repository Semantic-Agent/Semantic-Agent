"""The interface between the agent loop and a language model.

The loop never talks to a model's own library. It talks to two small
interfaces defined here, and every model (Claude, an OpenAI-style server, a
ChatGPT plan, the scripted model used in tests) is written to fit them:

* a ``Provider`` starts a ``Conversation``, given the instructions and the
  tools the model may use;
* a ``Conversation`` takes what we want to say next (some text, and the
  answers to the tool calls the model made) and returns the model's ``Reply``.

The conversation object keeps the history itself, in whatever form its
model needs. That matters because some models return parts that must be
sent back exactly as they came.

The other classes here are the plain pieces that travel across the
interface: a tool the model may use (``ToolSpec``), a call the model makes
(``ToolCall``), our answer to it (``ToolAnswer``), how many tokens a reply
cost (``Usage``), and one step of a past conversation (``Exchange``).

Beside the interface, two small things that the providers share for asking
a service which models it offers: ``SECONDS_FOR_A_LIST`` and ``ids_in``. And
the reading of an API key from its environment variable, which is the same
for every provider that is sent one: ``key_in``, ``key_to_send`` and
``holds_a_key``.
"""

from __future__ import annotations

import logging
import os
import unicodedata
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Protocol

from semantic_agent.debug import DETAIL, as_json
from semantic_agent.errors import SemanticAgentError

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

log = logging.getLogger(__name__)

# Why a model stopped writing:
#   "tools"    it asked for one or more tools and waits for the answers
#   "end"      it finished what it wanted to say
#   "cut_off"  it ran into the limit on the length of one reply
#   "too_long" the whole conversation has grown longer than the model can
#              read, so the reply broke off. (Told apart from "cut_off"
#              because the remedy differs: a shorter conversation, not a
#              longer reply. Only a provider whose service says which of
#              the two it was reports it.)
#   "refused"  the model, or its provider's safety filter, declined
Stop = Literal["tools", "end", "cut_off", "too_long", "refused"]


def log_request(
    provider_log: logging.Logger, model: str, where: str, parts: str, tools: int, request: object
) -> None:
    """Write a request to a model into the debug log.

    Every provider calls this just before it sends, with its own logger, so
    that the three write the same lines. At the less detailed level it is
    one line: the model, where the request goes, how much it holds and
    about how large it is. At the detailed level the request follows in
    full. A request holds no key and no token: those travel in a header.

    ``where`` says where it goes, such as "at Anthropic". ``parts`` says how
    much of a conversation it holds, such as "3 message(s)".

    (Asking first, with ``isEnabledFor``, keeps the texts from being made
    when the debug mode is off.)
    """

    if not provider_log.isEnabledFor(logging.DEBUG):
        return
    size = len(as_json(request, packed=True).encode("utf-8"))
    provider_log.debug(
        "request to %s %s: %s, %d tool(s), about %d bytes", model, where, parts, tools, size
    )
    if provider_log.isEnabledFor(DETAIL):
        provider_log.log(DETAIL, "the request in full:\n%s", as_json(request))


def log_reply(provider_log: logging.Logger, started: float, reply: object) -> None:
    """Write a model's reply into the debug log, in full: at the detailed level only.

    ``started`` is what ``time.monotonic()`` gave when the request was sent;
    the line says how long the reply took.
    """

    if provider_log.isEnabledFor(DETAIL):
        provider_log.log(
            DETAIL, "the reply in full, after %.2f s:\n%s", monotonic() - started, as_json(reply)
        )


# How long a service is given to say which models it offers. That is asked
# while a person waits for a list (the chat's /model), so not long.
SECONDS_FOR_A_LIST = 5.0


def ids_in(listed: object) -> list[str]:
    """Return the IDs in a list of models, as the Anthropic and OpenAI libraries hand it over.

    Both give an object whose ``data`` is a list of models, each with an
    ``id``. Anything of another shape is passed over: a server may answer
    the question with something else than a list.
    """

    data = getattr(listed, "data", None)
    if not isinstance(data, list):
        return []
    ids = [getattr(model, "id", None) for model in data]
    return [model_id for model_id in ids if isinstance(model_id, str) and model_id]


# The name a provider gives to a tool call whose arguments it could not read:
# a model sometimes writes them as text that is not valid JSON. No tool has
# this name. The loop does not run such a call; it tells the model what was
# wrong, so that the model can write the call again.
UNREADABLE_CALL = "unreadable_tool_call"


class ProviderError(SemanticAgentError):
    """A model could not be reached or refused the request.

    The message is written for the user: a missing key, an unknown model
    name, a server that is not running.
    """


def holds_a_key(variable: str) -> bool:
    """True if the environment variable ``variable`` holds more than white space."""

    return bool(os.environ.get(variable, "").strip())


def key_in(variable: str) -> str | None:
    """Return the API key that the environment variable ``variable`` holds, as it can be sent.

    ``None`` if the variable is not set, or holds nothing but white space.

    A key travels in a line of the request's head, and such a line takes
    plain ASCII without line breaks. White space at the two ends of the
    value is never part of a key (a space, or the line break of a ``.env``
    file made on Windows), so it is left out. A key that cannot be sent even
    then is refused here, by the name of its variable. Handed on as it is,
    the HTTP library would refuse it with an error that quotes the key whole.

    Raises:
        ProviderError: if the key holds a control character, or a
            character that is not plain ASCII. The message names the
            variable and never shows the key.
    """

    key = os.environ.get(variable, "").strip()
    if not key:
        return None
    # (Unicode's category "Cc": a line break, a tab, ESC and the like.)
    if any(unicodedata.category(character) == "Cc" for character in key):
        msg = (
            f"the key in {variable} holds a line break or another control character; "
            f"set {variable} again, to the key alone"
        )
        raise ProviderError(msg)
    if not key.isascii():
        msg = (
            f"the key in {variable} holds a character that is not plain ASCII, such as a "
            f"curly quote; set {variable} again, to the key alone"
        )
        raise ProviderError(msg)
    return key


def key_to_send(variable: str) -> str | None:
    """Return the key in ``variable`` for a client that is being made (see ``key_in``).

    If white space was left out, the debug log says so, by the variable's
    name: that explains why a key that looks wrong in the shell works.
    """

    key = key_in(variable)
    if key is not None and key != os.environ.get(variable):
        log.debug(
            "the key in %s had white space at its start or its end; it is used without it",
            variable,
        )
    return key


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class ToolSpec:
    """What a model is told about one tool."""

    name: str
    description: str
    schema: dict[str, Any]  # the JSON Schema of the tool's arguments


@dataclass(frozen=True)
class ToolCall:
    """One tool call made by the model."""

    id: str  # given by the model; our answer must carry the same id
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolAnswer:
    """Our answer to one tool call."""

    call_id: str  # the id of the call this answers
    ok: bool  # False if the tool could not do what was asked
    text: str


@dataclass(frozen=True)
class Usage:
    """How many tokens one reply cost. (A token is roughly three quarters of a word.)"""

    input_tokens: int = 0  # what we sent, counted in full
    output_tokens: int = 0  # what the model wrote
    cached_tokens: int = 0  # the part of what we sent that the provider had kept from before


@dataclass(frozen=True)
class Reply:
    """What the model said in one step."""

    text: str  # its words; may be empty when it only calls tools
    calls: tuple[ToolCall, ...]  # the tools it asks for
    stop: Stop
    model: str  # the model that actually answered
    usage: Usage = Usage()


@dataclass(frozen=True)
class Exchange:
    """One step of a past conversation, in a form every provider understands.

    A conversation normally lives inside its provider, in that provider's
    own format. To hand a conversation to a provider again (to reopen a
    chat, or to go on with another model), it is written as a list of
    exchanges, and the provider turns them into its own format.

    One exchange is: what we sent, and what the model replied.
    """

    # What we sent: the answers to the tool calls of the exchange before,
    # and any text.
    answers: tuple[ToolAnswer, ...] = ()
    text: str = ""
    # What the model replied: its words, and the tools it asked for.
    reply: str = ""
    calls: tuple[ToolCall, ...] = ()


# A `Protocol` is a checklist of methods. Any class that has these methods
# counts as a Conversation or a Provider; it does not need to inherit.
class Conversation(Protocol):
    """One conversation with a model. It remembers everything said so far."""

    def send(
        self,
        text: str = "",
        answers: Sequence[ToolAnswer] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        """Say the next thing to the model and return its reply.

        ``answers`` are our answers to the tool calls of the model's last
        reply; every call must be answered before the conversation can go
        on. ``text`` is anything else we want to say.

        ``on_text``, if given, is called with each piece of the model's
        words as it arrives, so that a person can read along. The pieces
        together are the model's words as they were written. The reply that
        is returned at the end holds the text whole, and is the one that
        counts: a provider may join separate parts of the text there with a
        line break that never came as a piece. A provider that
        cannot hand the words over piece by piece calls ``on_text`` once,
        with all of them.

        Two rules every conversation keeps, so that a failure never leaves
        it half-finished:

        * If sending fails (an error is raised, or Ctrl-C is pressed), the
          conversation is left exactly as it was before the call. The same
          message can then be sent again.
        * If the model refuses (the reply's ``stop`` is "refused"), the
          refused exchange is not kept either.

        Raises:
            ProviderError: if the model cannot be reached or refuses the request.
        """
        ...


class Provider(Protocol):
    """A way to reach one model."""

    # The name of the model, as it is written in records.
    model: str

    def start(
        self,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange] = (),
    ) -> Conversation:
        """Begin a conversation in which the model has these instructions and tools.

        ``history`` is an earlier conversation to go on from: the model is
        shown it as if it had taken part. Its last exchange may hold tool
        calls. Their answers are then still owed, and must come with the
        first message that is sent (see ``history.py``).
        """
        ...
