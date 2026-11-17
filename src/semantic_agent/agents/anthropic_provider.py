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

import os
from typing import TYPE_CHECKING, Any

from semantic_agent.agents.provider import ProviderError, Reply, Stop, ToolCall, Usage

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.agents.provider import ToolAnswer, ToolSpec
    from semantic_agent.workspace import ModelConfig

# The beta feature that lets the API answer a declined request with another
# Claude model. "default" lets Anthropic choose that model by the kind of refusal.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# How many times in a row a paused reply is continued. (A reply pauses only
# when the API runs tools of its own on its side; we use none, so this is a
# safety net.)
_MAX_CONTINUATIONS = 3

# Why Claude stopped, in our words. Anything not listed is read as "end".
_STOP = {
    "tool_use": "tools",
    "max_tokens": "cut_off",
    "model_context_window_exceeded": "cut_off",
    "refusal": "refused",
}


class AnthropicProvider:
    """A way to reach one Claude model."""

    def __init__(self, config: ModelConfig, client: Any | None = None) -> None:
        self.config = config
        self.model = config.model
        # The library's client. Made on first use; a test can pass its own.
        self._client = client

    def start(self, instructions: str, tools: Sequence[ToolSpec]) -> AnthropicConversation:
        """Begin a conversation in which Claude has these instructions and tools."""

        return AnthropicConversation(self._get_client(), self.config, instructions, tools)

    def _get_client(self) -> Any:
        """Return the library's client, making it on first use."""

        if self._client is None:
            try:
                # Imported here, not at the top, because the library is an
                # optional extra: the rest of the program works without it.
                import anthropic
            except ImportError:
                msg = "the anthropic library is not installed; run 'uv sync --extra anthropic'"
                raise ProviderError(msg) from None

            # With no key given, the library looks for ANTHROPIC_API_KEY or a
            # sign-in made with Anthropic's `ant auth login`.
            key = _key_from(self.config.api_key_env)
            self._client = anthropic.Anthropic(api_key=key, base_url=self.config.base_url)
        return self._client


class AnthropicConversation:
    """One conversation with Claude. It keeps every message sent so far."""

    def __init__(
        self, client: Any, config: ModelConfig, instructions: str, tools: Sequence[ToolSpec]
    ) -> None:
        self._client = client
        self._config = config
        self._instructions = instructions
        # The tools, in the shape Anthropic's API expects. Kept in the same
        # order for every request, so that the cached part stays the same.
        self._tools = [
            {"name": tool.name, "description": tool.description, "input_schema": tool.schema}
            for tool in tools
        ]
        self._messages: list[dict[str, Any]] = []

    def send(self, text: str = "", answers: Sequence[ToolAnswer] = ()) -> Reply:
        """Send the next message and return Claude's reply.

        Raises:
            ProviderError: if Claude cannot be reached or the request is refused.
        """

        # The answers to Claude's tool calls come first, then any text.
        content: list[dict[str, Any]] = [
            {
                "type": "tool_result",
                "tool_use_id": answer.call_id,
                "content": answer.text,
                # Tells Claude the call failed, so that it can try something else.
                "is_error": not answer.ok,
            }
            for answer in answers
        ]
        if text:
            content.append({"type": "text", "text": text})
        if not content:
            msg = "there is nothing to send"
            raise ValueError(msg)
        self._messages.append({"role": "user", "content": content})

        response = self._request()
        for _ in range(_MAX_CONTINUATIONS):
            if response.stop_reason != "pause_turn":
                break
            # A paused reply is continued by sending everything again, with
            # the paused reply at the end.
            self._messages.append({"role": "assistant", "content": response.content})
            response = self._request()

        # Claude's reply goes into the history exactly as it came.
        self._messages.append({"role": "assistant", "content": response.content})
        return _reply_from(response)

    def _request(self) -> Any:
        """Send the whole conversation to the API and return its response."""

        request: dict[str, Any] = {
            "model": self._config.model,
            "max_tokens": self._config.max_tokens,
            "system": self._instructions,
            "tools": self._tools,
            "messages": self._messages,
            # Keep what was sent, so that it is cheaper to send again.
            "cache_control": {"type": "ephemeral"},
        }
        if self._config.effort is not None:
            request["output_config"] = {"effort": self._config.effort}
        if self._config.fallback:
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = "default"

        return _call(self._client.beta.messages.create, request, self._config)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reply_from(response: Any) -> Reply:
    """Turn the API's response into a ``Reply``."""

    words = []
    calls = []
    for block in response.content:
        if block.type == "text":
            words.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        # Other blocks (thinking, a note that another model took over) are
        # kept in the history but are not part of what Claude says.

    stop: Stop = _STOP.get(response.stop_reason or "", "end")  # type: ignore[assignment]
    if stop == "end" and calls:
        stop = "tools"

    usage = response.usage
    cache_read = usage.cache_read_input_tokens or 0
    cache_written = usage.cache_creation_input_tokens or 0
    return Reply(
        text="\n".join(words),
        calls=tuple(calls),
        stop=stop,
        # The model that actually answered: another one, if a fallback took over.
        model=response.model,
        usage=Usage(
            # The API counts the cached part separately; we report the whole.
            input_tokens=usage.input_tokens + cache_read + cache_written,
            output_tokens=usage.output_tokens,
            cached_tokens=cache_read,
        ),
    )


def _call(create: Any, request: dict[str, Any], config: ModelConfig) -> Any:
    """Make one request, turning the library's errors into readable ones.

    The library already retries what is worth retrying (a busy server, a
    lost connection) a few times before it gives up.
    """

    import anthropic

    try:
        return create(**request)
    except anthropic.AuthenticationError:
        msg = (
            f"Anthropic did not accept the key in {config.api_key_env or 'ANTHROPIC_API_KEY'}; "
            "check that it is correct"
        )
    except anthropic.PermissionDeniedError as error:
        msg = f"this key may not use model '{config.model}': {error.message}"
    except anthropic.NotFoundError:
        msg = f"Anthropic does not know the model '{config.model}'; check the name in the manifest"
    except anthropic.RateLimitError:
        msg = "Anthropic's rate limit was reached; wait a minute and try again"
    except anthropic.BadRequestError as error:
        msg = f"Anthropic refused the request: {error.message}"
    except anthropic.APIStatusError as error:
        msg = f"Anthropic answered with an error ({error.status_code}): {error.message}"
    except anthropic.APIConnectionError:
        msg = "cannot reach Anthropic; check the network connection"
    except TypeError as error:
        # The library raises a TypeError, before sending anything, when it
        # finds no key and no sign-in. Any other TypeError is a bug: pass it on.
        if "authentication method" not in str(error):
            raise
        msg = (
            "no Anthropic key found; set ANTHROPIC_API_KEY in your shell "
            "(or sign in with Anthropic's 'ant auth login')"
        )
    raise ProviderError(msg)


def _key_from(variable: str | None) -> str | None:
    """Return the key in the environment variable ``variable``; None if no variable is named.

    Raises:
        ProviderError: if a variable is named but not set.
    """

    if variable is None:
        return None
    key = os.environ.get(variable)
    if not key:
        msg = f"the environment variable {variable} is not set; it should hold the key"
        raise ProviderError(msg)
    return key
