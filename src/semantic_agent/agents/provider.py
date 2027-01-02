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

And the rule that a model which is served on this machine is reached
straight, never through a proxy, at the end of this file: ``client_of``
makes a library's client by that rule, with ``on_this_machine`` and
``straight_to_this_machine``.
"""

from __future__ import annotations

import contextlib
import ipaddress
import logging
import os
import unicodedata
import urllib.request
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import urlsplit

from semantic_agent.debug import DETAIL, as_json
from semantic_agent.errors import SemanticAgentError

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from semantic_agent.settings import ModelConfig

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


# ---------------------------------------------------------------------------
# A model on this machine is reached straight, never through a proxy
# ---------------------------------------------------------------------------

# The addresses of which the debug log has been told, in this run, that a
# proxy is left aside for them (see ``straight_to_this_machine``). Each is
# said once, however many conversations go to it.
_said_to_go_straight: set[str] = set()


def on_this_machine(address: str) -> bool:
    """Say whether the address of a server, such as a ``base_url``, names this machine.

    These do, and nothing else:

    * the name ``localhost``;
    * an address that begins with 127, and ``::1``: by definition they are
      the machine that asks;
    * ``0.0.0.0`` and ``::``. A server prints this when it listens at every
      address of its machine ("running on http://0.0.0.0:8000"), and a user
      may copy it. On Linux and macOS a request to it reaches this machine.

    The machine's own name, and its address in the network, could only be
    told by asking the system. They are not looked at: such an address is
    treated as any other.

    Examples::

        on_this_machine("http://localhost:8000/v1")       # True
        on_this_machine("http://127.0.0.1:11434/v1")      # True
        on_this_machine("http://[::1]:8000/v1")           # True
        on_this_machine("http://gpu-box.example:8000/v1") # False
        on_this_machine("http://192.168.1.20:8000/v1")    # False
    """

    try:
        # The machine's part of the address, in small letters, without the
        # port and without the square brackets of an IPv6 address.
        host = urlsplit(address).hostname
    except ValueError:
        return False  # not an address that can be read; the library will say so
    if host is None:
        return False
    if host == "localhost":
        return True
    try:
        number = ipaddress.ip_address(host)
    except ValueError:
        return False  # a name, not a number: that machine may be anywhere
    # "loopback" is 127.x.x.x and ::1; "unspecified" is 0.0.0.0 and ::.
    return number.is_loopback or number.is_unspecified


def straight_to_this_machine(config: ModelConfig) -> dict[str, None]:
    """Return what makes a library reach a model on this machine straight, never through a proxy.

    The Anthropic and OpenAI libraries obey the proxy that the shell names
    (the variables ``http_proxy``, ``https_proxy`` and ``all_proxy``) for
    every address, this machine's own too. A model that is served here, at
    ``http://localhost:8000/v1`` say, then had its whole conversation sent
    to the proxy: what the model is told, what the tools answered, and the
    model's key if it has one. ``no_proxy`` helped only where it named the
    machine in the same way as the address does.

    Both libraries keep a table of routes: an address that begins *so* is
    sent *this way*. The way ``None`` means straight, and the libraries
    themselves write such a route for each name in ``no_proxy``. This
    function returns the table for one model:

    * one route, for the machine that the model's address names, if that is
      this machine (``on_this_machine``);
    * an empty table for a model anywhere else, which is reached as before:
      through the proxy, where one is set.

    ``client_of`` hands the table to the library when it makes a client.
    Example, for ``base_url = "http://localhost:8000/v1"``::

        {"all://localhost": None}      # "all": http and https alike

    When a proxy is set, the debug log is told that it is left aside, once
    for each address in a run. The line shows the model's address as the
    tool always shows it, a password in it as ``***``, and nothing of the
    proxy's address, which can hold a password as well.
    """

    if config.base_url is None or not on_this_machine(config.base_url):
        return {}

    if config.location not in _said_to_go_straight and _a_proxy_is_set():
        _said_to_go_straight.add(config.location)
        log.debug(
            "the model at %s is on this machine: it is reached straight, "
            "and the proxy set in the shell is not used for it",
            config.location,
        )

    # `on_this_machine` has read the address, so it has a machine's part.
    host = urlsplit(config.base_url).hostname or ""
    # In an address, an IPv6 number stands in square brackets: [::1].
    if ":" in host:
        host = f"[{host}]"
    return {f"all://{host}": None}


def client_of(
    make_client: Callable[..., Any],
    make_connection: Callable[..., Any],
    config: ModelConfig,
    key: str | None,
) -> Any:
    """Make the client of the Anthropic or the OpenAI library for the model ``config``.

    ``make_client`` is the library's class for a client, such as
    ``openai.OpenAI``; ``make_connection`` is its class for the HTTP
    connection below the client, ``openai.DefaultHttpxClient``; ``key`` is
    the API key to send.

    For a model on this machine, the library is handed a connection of
    ours, with the one route that leads straight there
    (``straight_to_this_machine``). For any other model the library makes
    its usual connection by itself, as it always did.
    """

    routes = straight_to_this_machine(config)
    if not routes:
        return make_client(api_key=key, base_url=config.base_url)
    connection = _closing_itself(make_connection)(mounts=routes)
    return make_client(api_key=key, base_url=config.base_url, http_client=connection)


def _closing_itself(connection_class: Any) -> Any:
    """Return a library's class for a connection, with one thing added: it closes itself.

    The connection that a library makes by itself closes itself when
    nothing uses it any more. One that the library is handed it leaves
    open, and Python would then close it later and warn about it. So ours
    does as the library's own does.

    It is the connection that closes itself, not the client that closes it.
    A library's client can be copied (``client.with_options(...)``), and
    the copies share one connection: closed with the first client that is
    thrown away, it would be missing under the others.
    """

    # (The "type: ignore": mypy cannot know a class that is handed over.)
    class ClosesItself(connection_class):  # type: ignore[misc]
        # Python calls `__del__` on an object that nothing refers to any more.
        def __del__(self) -> None:
            # While the program ends, closing may fail: not worth a word.
            with contextlib.suppress(Exception):
                self.close()

    return ClosesItself


def _a_proxy_is_set() -> bool:
    """Say whether a proxy is set for this program, as the model libraries see it.

    They ask Python, which reads the shell's variables ``http_proxy``,
    ``https_proxy`` and ``all_proxy`` (in capitals too), and on macOS the
    system's settings.
    """

    proxies = urllib.request.getproxies()
    return any(proxies.get(kind) for kind in ("http", "https", "all"))
