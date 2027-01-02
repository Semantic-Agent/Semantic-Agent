"""Claude, through Anthropic's API.

This file fits Anthropic's library (the ``anthropic`` package, an optional
extra: ``uv sync --extra anthropic``) to the interface in ``provider.py``.

How a conversation is kept
--------------------------
Anthropic's API keeps no conversation: every request sends all of it again.
So the conversation object keeps the list of messages, and appends:

* our message: the answers to the tool calls (``tool_result`` blocks, one
  per call, all in one message), then any text;
* Claude's reply, exactly as it came. A reply can hold parts that must be
  sent back unchanged, such as Claude's thinking, so it is never rebuilt.

Sending everything again would be costly, so each request asks the API to
keep what it has seen (``cache_control``); the part sent before is then
read from the cache, at a fraction of the price.

Nothing already in the list is ever changed. Claude's thinking is tied to
the exact conversation it was produced in, and the API refuses a
conversation whose earlier messages were edited. The list only grows, with
two exceptions. A send that fails or is refused is taken back whole, so that
the conversation is as it was before. And a reply that holds nothing is not
added: the API accepts no empty reply in the history.

The reply is read as a stream. Claude can think for minutes before it
answers, and a streamed reply keeps the connection alive meanwhile; the
library refuses long requests that are not streamed.

Choices made here, following Anthropic's current guidance for Claude Opus 5.5
--------------------------------------------------------------------------------
* Claude decides itself whether to call a tool; a call cannot be forced on
  current models. The loop reminds Claude to finish instead.
* ``effort`` (from the manifest) sets how hard Claude thinks.
* ``fallback``: if Claude's safety filter declines a request, the API answers
  it with another Claude model instead of stopping. Each reply says which
  model answered, and the run records it.
"""

from __future__ import annotations

import logging
import re
from time import monotonic
from typing import TYPE_CHECKING, Any

from semantic_agent.agents.provider import (
    SECONDS_FOR_A_LIST,
    ProviderError,
    Reply,
    Stop,
    ToolCall,
    Usage,
    client_of,
    holds_a_key,
    ids_in,
    key_to_send,
    log_reply,
    log_request,
)
from semantic_agent.errors import how_to_add_a_part

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from semantic_agent.agents.provider import Exchange, ToolAnswer, ToolSpec
    from semantic_agent.settings import ModelConfig

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The beta feature that lets the API answer a declined request with another
# Claude model. "default" lets Anthropic choose that model by the kind of refusal.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# The most one reply may be, in tokens, when the manifest does not say.
# Claude's thinking counts towards it, so it is generous; it is a limit,
# not a cost.
_DEFAULT_MAX_TOKENS = 32000

# How many times in a row a paused reply is continued. (A reply pauses only
# when the API runs tools of its own on its side; we use none, so this is a
# safety net.) A reply that is still paused after that is not finished, and
# is reported as an error.
_MAX_CONTINUATIONS = 3

# Why Claude stopped, in our words. Anything not listed is read as "end".
_STOP = {
    "tool_use": "tools",
    "max_tokens": "cut_off",
    "model_context_window_exceeded": "too_long",
    "refusal": "refused",
}


class AnthropicProvider:
    """A way to reach one Claude model."""

    def __init__(self, config: ModelConfig, client: Any | None = None) -> None:
        self.config = config
        self.model = config.model
        # The library's client. Made on first use; a test can pass its own.
        self._client = client

    def start(
        self,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange] = (),
    ) -> AnthropicConversation:
        """Begin a conversation in which Claude has these instructions and tools.

        ``history`` is an earlier conversation to go on from (see ``Exchange``).
        """

        # The client of the library is made when the first message is sent,
        # not here, if the variable that the settings name for the key is
        # not set: so a chat starts all the same, and says so. Everything
        # else that can be wrong is found at once: the library not being
        # installed, or a key that cannot be sent.
        named_and_not_set = self.config.api_key_env is not None and self.missing_key() is not None
        if not named_and_not_set:
            self._get_client()
        return AnthropicConversation(self._get_client, self.config, instructions, tools, history)

    def missing_key(self) -> str | None:
        """Return the name of the variable that should hold this model's key and holds none.

        ``None`` if a key or a sign-in is there, or the model is sent none:
        a gateway whose settings name no variable. Nothing is sent to find
        this out, and the key itself is never returned.
        """

        if self._client is not None:
            return None  # a client was handed over, with whatever key it has
        if self.config.api_key_env is not None:
            variable = self.config.api_key_env
            return None if holds_a_key(variable) else variable
        if self.config.base_url is not None:
            return None  # a gateway or a proxy that is sent no key
        # Anthropic itself, the usual way: a key in ANTHROPIC_API_KEY is enough.
        if holds_a_key("ANTHROPIC_API_KEY"):
            return None
        # Without one, the library looks for a token, or a sign-in made with
        # Anthropic's `ant auth login`, and says on its client what it found.
        try:
            client = self._get_client()
        except ProviderError:
            return "ANTHROPIC_API_KEY"  # the library is not installed: nothing else to look at
        found = (
            # (A key the library found by itself. White space alone is none.)
            str(getattr(client, "api_key", None) or "").strip()
            or getattr(client, "auth_token", None)
            or getattr(client, "credentials", None)
        )
        return None if found else "ANTHROPIC_API_KEY"

    def offered(self) -> list[str]:
        """Return the IDs of the models that can be had where this one is, as far as known.

        Anthropic's API, or the gateway at ``base_url``, is asked for its
        list of models: one small request, which goes to no model and costs
        nothing. The list is empty, and nothing is sent, if there is no key
        to ask with; and it is empty if the question fails for any reason.
        A person looking at the models they can choose from should not be
        stopped by a list that cannot be had.
        """

        # Anthropic's own API needs a key. Without one in the shell nothing
        # is asked. (A gateway is asked: whether it wants a key is its affair.)
        variable = self.config.api_key_env or "ANTHROPIC_API_KEY"
        if self.config.base_url is None and not holds_a_key(variable):
            return []
        try:
            client = self._get_client()
        except ProviderError:
            return []  # the library is not installed, or the key cannot be sent

        import anthropic

        try:
            # One try, and not long: this is asked while a person waits.
            asking = client.with_options(timeout=SECONDS_FOR_A_LIST, max_retries=0)
            listed = asking.models.list(limit=100)
        except anthropic.AnthropicError:
            return []
        return ids_in(listed)

    def _get_client(self) -> Any:
        """Return the library's client, making it on first use.

        Raises:
            ProviderError: if the library is not installed, a variable that
                the settings name for the key is not set, or the key cannot
                be sent (see ``key_in``).
        """

        if self._client is None:
            try:
                # Imported here, not at the top, because the library is an
                # optional extra: the rest of the program works without it.
                import anthropic
            except ImportError:
                msg = how_to_add_a_part("the anthropic library is", "anthropic")
                raise ProviderError(msg) from None

            if self.config.api_key_env is None and self.config.base_url is not None:
                # ANTHROPIC_API_KEY, and a sign-in made with Anthropic's
                # `ant auth login`, are for Anthropic's own API and go
                # nowhere else. A gateway or a proxy at another address is
                # sent a key only when the settings name the variable that
                # holds it. The library looks for those itself unless it is
                # given a key, so it gets a placeholder.
                key: str | None = "not-needed"
            else:
                # The key of the variable the settings name, or else the one
                # in ANTHROPIC_API_KEY. With no key given, the library looks
                # for a token, or a sign-in made with Anthropic's `ant auth login`.
                key = _key_from(self.config.api_key_env)
            # A gateway on this machine is reached straight, never through
            # a proxy; Anthropic itself, and a gateway elsewhere, as the
            # library does it (see ``client_of``).
            self._client = client_of(
                anthropic.Anthropic, anthropic.DefaultHttpxClient, self.config, key
            )
        return self._client


class AnthropicConversation:
    """One conversation with Claude. It keeps every message sent so far."""

    def __init__(
        self,
        get_client: Callable[[], Any],
        config: ModelConfig,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange] = (),
    ) -> None:
        # How the library's client is had: asked for at each send, and made
        # at the first (see ``AnthropicProvider.start``).
        self._get_client = get_client
        self._config = config
        self._instructions = instructions
        # The tools, in the shape Anthropic's API expects. Kept in the same
        # order for every request, so that the cached part stays the same.
        self._tools = [
            {"name": tool.name, "description": tool.description, "input_schema": tool.schema}
            for tool in tools
        ]
        self._messages: list[dict[str, Any]] = []

        # An earlier conversation to go on from is written into the list as
        # if it had taken place here: our message, then Claude's reply.
        for exchange in history:
            ours = _our_content(exchange.text, exchange.answers)
            if ours:
                self._messages.append({"role": "user", "content": ours})
            theirs: list[dict[str, Any]] = []
            if exchange.reply:
                theirs.append({"type": "text", "text": exchange.reply})
            for call in exchange.calls:
                theirs.append(
                    {
                        "type": "tool_use",
                        "id": _safe_id(call.id),
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
            if theirs:  # the API accepts no empty reply in the history
                self._messages.append({"role": "assistant", "content": theirs})

    def send(
        self,
        text: str = "",
        answers: Sequence[ToolAnswer] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        """Send the next message and return Claude's reply.

        If sending fails, or Claude refuses, the conversation is left as it
        was before the call. ``on_text`` is called with each piece of
        Claude's words as it arrives (see ``Conversation.send``).

        Raises:
            ProviderError: if Claude cannot be reached, the request is
                refused, or the reply does not arrive whole.
        """

        content = _our_content(text, answers)
        if not content:
            msg = "there is nothing to send"
            raise ValueError(msg)

        # Remember how long the history is, to be able to take this send back.
        length_before = len(self._messages)
        self._messages.append({"role": "user", "content": content})
        try:
            response = self._request(on_text)
            # The responses that were paused, before the one that ends the reply.
            paused: list[Any] = []
            for _ in range(_MAX_CONTINUATIONS):
                if response.stop_reason != "pause_turn":
                    break
                # A paused reply is continued by sending everything again,
                # with the paused reply at the end.
                self._messages.append({"role": "assistant", "content": response.content})
                paused.append(response)
                response = self._request(on_text)
            if response.stop_reason == "pause_turn":
                # Continued as often as we allow, and paused once more: the
                # reply is not finished, and is not handed on as if it were.
                msg = (
                    "Claude paused its reply and had not finished it after being asked "
                    f"{_MAX_CONTINUATIONS} times to go on; try again"
                )
                raise ProviderError(msg)
            # Read inside the "try": a reply that cannot be taken (see
            # ``_reply_from``) is a failed send, and is taken back like one.
            reply = _reply_from(response, paused)
        except BaseException:
            # Anything at all went wrong, Ctrl-C included: take the send back
            # and pass the error on.
            del self._messages[length_before:]
            raise

        if response.stop_reason == "refusal":
            # A refused exchange is not kept: the refusal has no content, and
            # the API would not accept an empty reply in the history.
            del self._messages[length_before:]
        elif response.content:
            # Claude's reply goes into the history exactly as it came.
            self._messages.append({"role": "assistant", "content": response.content})
        return reply

    def _request(self, on_text: Callable[[str], None] | None = None) -> Any:
        """Send the whole conversation to the API and return its response.

        ``on_text`` is called with each piece of text as Claude writes it.
        """

        # A variable that the settings name for the key, and that is not
        # set, is found here, before anything is sent. (The caller takes
        # the send back, as for any other failure.)
        client = self._get_client()

        request: dict[str, Any] = {
            "model": self._config.model,
            "max_tokens": self._config.max_tokens or _DEFAULT_MAX_TOKENS,
            "system": self._instructions,
            "messages": self._messages,
            # Keep what was sent, so that it is cheaper to send again.
            "cache_control": {"type": "ephemeral"},
        }
        if self._tools:
            request["tools"] = self._tools
        if self._config.effort is not None:
            request["output_config"] = {"effort": self._config.effort}
        if self._config.fallback:
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = "default"

        def ask() -> Any:
            # `stream` reads the reply piece by piece as Claude writes it;
            # `get_final_message` waits for the end and returns it whole.
            with client.beta.messages.stream(**request) as stream:
                if on_text is not None:
                    # `text_stream` gives the pieces of Claude's words, one
                    # after another, and ends when the reply is complete.
                    for piece in stream.text_stream:
                        on_text(piece)
                return stream.get_final_message()

        # The debug log: what goes over the wire, and what comes back. The
        # request holds no key: the library sends that in a header of its own.
        log_request(
            log,
            self._config.model,
            f"at {self._config.location}",
            f"{len(self._messages)} message(s)",
            len(self._tools),
            request,
        )
        started = monotonic()
        response = _explained(ask, self._config)
        log_reply(log, started, response)
        if response.stop_reason is None:
            # The stream ended before Claude said why it stopped, so the reply
            # is not whole: it may end in the middle of a sentence, or hold a
            # tool call without its arguments. Such a reply is not handed on.
            msg = "Anthropic's reply ended before it was complete; try again"
            raise ProviderError(msg)
        return response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _own_sentence(error: Any) -> str:
    """Return Anthropic's own sentence about an error that arrived inside a reply.

    The event is ``{"type": "error", "error": {"type": ..., "message": ...}}``,
    and the library keeps it as the error's ``body``. If it has another
    shape, the library's message is all there is.
    """

    body = error.body if isinstance(error.body, dict) else {}
    details = body.get("error")
    sentence = details.get("message") if isinstance(details, dict) else None
    return sentence if isinstance(sentence, str) and sentence else str(error.message)


def _our_content(text: str, answers: Sequence[ToolAnswer]) -> list[dict[str, Any]]:
    """Build the content of one message of ours: answers to tool calls, then any text."""

    content: list[dict[str, Any]] = [
        {
            "type": "tool_result",
            "tool_use_id": _safe_id(answer.call_id),
            "content": answer.text,
            # Tells Claude the call failed, so that it can try something else.
            "is_error": not answer.ok,
        }
        for answer in answers
    ]
    if text:
        content.append({"type": "text", "text": text})
    return content


def _safe_id(call_id: str) -> str:
    """Return a tool call's id with only the characters Anthropic's API accepts.

    Claude's own ids are fine as they are. An id that another provider made
    up (when a conversation is carried over from another model) may hold
    other characters; those are replaced by "_".
    """

    return re.sub(r"[^a-zA-Z0-9_-]", "_", call_id) or "call"


def _reply_from(response: Any, paused: Sequence[Any] = ()) -> Reply:
    """Turn the API's response into a ``Reply``.

    ``paused`` holds the responses that came before it in the same send:
    each was paused, and continued by a further request. What they cost is
    counted with the reply.

    Raises:
        ProviderError: if two tool calls of the reply carry the same id.
    """

    words = []
    calls = []
    for block in response.content:
        if block.type == "text":
            words.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        # Other blocks (thinking, a note that another model took over) are
        # kept in the history but are not part of what Claude says.

    if len({call.id for call in calls}) != len(calls):
        # An answer is matched to its call by the id, so two calls with one
        # id cannot both be answered. Such a reply is not taken at all.
        msg = "Anthropic's reply holds two tool calls with the same id; try again"
        raise ProviderError(msg)

    stop: Stop = _STOP.get(response.stop_reason or "", "end")  # type: ignore[assignment]
    if stop == "end" and calls:
        stop = "tools"

    return Reply(
        text="\n".join(words),
        calls=tuple(calls),
        stop=stop,
        # The model that actually answered: another one, if a fallback took over.
        model=response.model,
        usage=_usage_of([*paused, response]),
    )


def _usage_of(responses: Sequence[Any]) -> Usage:
    """Add up how many tokens these responses of the API cost.

    A reply usually comes in one response. One that was paused comes in
    several, each to a request of its own, and every request is paid for.
    """

    input_tokens = 0
    output_tokens = 0
    cached_tokens = 0
    for response in responses:
        usage = response.usage
        cache_read = usage.cache_read_input_tokens or 0
        cache_written = usage.cache_creation_input_tokens or 0
        # The API counts the cached part separately; we report the whole.
        input_tokens += usage.input_tokens + cache_read + cache_written
        output_tokens += usage.output_tokens
        cached_tokens += cache_read
    return Usage(
        input_tokens=input_tokens, output_tokens=output_tokens, cached_tokens=cached_tokens
    )


def _explained(ask: Any, config: ModelConfig) -> Any:
    """Call ``ask()``, turning the library's errors into readable ones.

    The library already retries what is worth retrying (a busy server, a
    lost connection) a few times before it gives up. It does not ask again
    once a reply has begun to arrive.
    """

    import anthropic
    import httpx2  # the library Anthropic's own is built on; installed with it

    # In each branch `cause` remembers the library's own error. It is attached
    # to ours at the end ("raise ... from cause"), so that the debug log can
    # show where the error first arose.
    cause: Exception
    try:
        return ask()
    except anthropic.AuthenticationError as error:
        cause = error
        if config.api_key_env is None and config.base_url is not None:
            # No key was sent (see ``_get_client``), so there is none to check.
            msg = (
                f"{config.location} asks for a key, and the settings of this model name none; "
                "set api_key_env to the name of the environment variable that holds the key"
            )
        else:
            msg = (
                f"Anthropic did not accept the key in {config.api_key_env or 'ANTHROPIC_API_KEY'}; "
                "check that it is correct"
            )
    except anthropic.PermissionDeniedError as error:
        cause = error
        msg = f"this key may not use model '{config.model}': {error.message}"
    except anthropic.NotFoundError as error:
        cause = error
        msg = f"Anthropic does not know the model '{config.model}'; check the name in the manifest"
    except anthropic.RateLimitError as error:
        cause = error
        msg = "Anthropic's rate limit was reached; wait a minute and try again"
    except anthropic.BadRequestError as error:
        cause = error
        msg = f"Anthropic refused the request: {error.message}"
    except anthropic.APIStatusError as error:
        cause = error
        if error.status_code == 200:
            # The request was taken (that is the 200), and the error came
            # inside the reply, while Claude was writing: for example when
            # Anthropic is overloaded. The number says nothing then, and the
            # library's message is the whole event as it arrived.
            msg = f"Anthropic broke off its reply with an error: {_own_sentence(error)}"
        else:
            msg = f"Anthropic answered with an error ({error.status_code}): {error.message}"
    except anthropic.APIConnectionError as error:
        cause = error
        msg = "cannot reach Anthropic; check the network connection"
    except httpx2.HTTPError as error:
        cause = error
        # The library turns a lost connection into an error of its own only
        # until the reply begins. One that is lost while the reply is being
        # read comes out as the error of the HTTP library below it.
        msg = "the connection to Anthropic was lost before the reply was complete; try again"
    except anthropic.APIError as error:
        cause = error
        # Any other error of the library, such as one that arrives in the
        # middle of a streamed reply.
        msg = f"Anthropic reported an error: {error.message}"
    except TypeError as error:
        # The library raises a TypeError, before sending anything, when it
        # finds no key and no sign-in. Any other TypeError is a bug: pass it on.
        if "authentication method" not in str(error):
            raise
        cause = error
        msg = (
            "no Anthropic key found; set ANTHROPIC_API_KEY in your shell "
            "(or sign in with Anthropic's 'ant auth login')"
        )
    raise ProviderError(msg) from cause


def _key_from(variable: str | None) -> str | None:
    """Return the key for the library's client, as it can be sent (see ``key_in``).

    With a variable named in the settings, it is the key that variable
    holds. With none named, it is the key in ANTHROPIC_API_KEY, or None if
    that is not set: the library then looks for a token or a sign-in itself.
    The key is read here and not left to the library, so that white space
    at its ends is left out and a key that cannot be sent is refused.

    Raises:
        ProviderError: if a variable is named but not set, or if the key
            cannot be sent.
    """

    if variable is None:
        return key_to_send("ANTHROPIC_API_KEY")
    key = key_to_send(variable)
    if not key:
        msg = f"the environment variable {variable} is not set; it should hold the key"
        raise ProviderError(msg)
    return key
