"""Models reached with the ``openai`` library: OpenAI itself, and servers of one's own.

Many servers that run models on your own machines (vLLM, Ollama, LM Studio)
speak a protocol of OpenAI's API, so the same library reaches them. This
file fits the ``openai`` package (an optional extra: ``uv sync --extra
openai``) to the interface in ``provider.py``.

Two providers of the settings, one class
----------------------------------------
* ``provider = "openai-compatible"``: a server at an address of its own
  (its table names a ``base_url``). It is reached with the protocol called
  "chat completions", which every such server speaks. That conversation is
  ``OpenAIConversation``, in this file.
* ``provider = "openai"``: a model at OpenAI itself. It is reached with
  OpenAI's newer "Responses" protocol: OpenAI's models that reason before
  they answer refuse tools with chat completions. That conversation is in
  ``openai_responses.py``.

``OpenAIProvider.start`` chooses between the two by the provider's name.
Both use the same client of the library and ``explained`` for the
library's errors. The settings see to it that a server always has an
address and that OpenAI itself never has one (``settings.py``).

How a conversation is kept
--------------------------
The API keeps no conversation: every request sends all of it again. The
conversation object keeps the list of messages: first the instructions (a
"system" message), then each reply of the model, our answers to its tool
calls (one "tool" message per call), and our text. A send that fails or is
refused is taken back whole, so that the conversation is as it was before.

What to expect from a local server
----------------------------------
* The server must be started with tool calling switched on. For vLLM that
  means ``--enable-auto-tool-choice`` and a ``--tool-call-parser`` that fits
  the model; without them, the model cannot use any tool.
* Smaller models sometimes write the arguments of a call as text that is not
  valid JSON. Such a call is answered with an error the model can read, and
  it can try again. The text that could not be read is not sent back to the
  server: the call is kept in the conversation with empty arguments.
* No limit on the length of a reply is sent unless the manifest sets
  ``max_tokens``: a model with a small context refuses a request that asks
  for more than fits.
* How hard the model thinks is sent only when the manifest sets ``effort``,
  as ``reasoning_effort``. vLLM hands it to the model's chat template, so
  what a level does depends on the model: some take only some levels and
  refuse the others, and some ignore the setting.
"""

from __future__ import annotations

import json
import logging
from time import monotonic
from typing import TYPE_CHECKING, Any

from semantic_agent.agents.provider import (
    SECONDS_FOR_A_LIST,
    UNREADABLE_CALL,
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

    from semantic_agent.agents.openai_responses import OpenAIResponsesConversation
    from semantic_agent.agents.provider import Exchange, ToolAnswer, ToolSpec
    from semantic_agent.settings import ModelConfig

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# Why the model stopped, in our words. Anything not listed is read as "end".
_STOP = {
    "tool_calls": "tools",
    "function_call": "tools",
    "length": "cut_off",
    "content_filter": "refused",
}


class OpenAIProvider:
    """A way to reach one model that speaks the OpenAI protocol."""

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
    ) -> OpenAIConversation | OpenAIResponsesConversation:
        """Begin a conversation in which the model has these instructions and tools.

        ``history`` is an earlier conversation to go on from (see ``Exchange``).

        A model at OpenAI itself gets a conversation that speaks the
        Responses protocol; a server at an address of its own gets one
        that speaks chat completions (see the top of the file).
        """

        # The client of the library is made when the first message is sent,
        # not here: so a chat starts though the model's key is not in the
        # shell, and says so, as it does for Claude. Everything else that
        # can be wrong is found at once: the library not being installed,
        # or a key that cannot be sent.
        if self.missing_key() is None:
            self._get_client()
        if self.config.provider == "openai-compatible":
            return OpenAIConversation(self._get_client, self.config, instructions, tools, history)

        # Imported here, not at the top: that file imports ``explained`` from
        # this one, and two files cannot each import the other at the top.
        from semantic_agent.agents.openai_responses import OpenAIResponsesConversation

        log.debug("the model is at OpenAI itself: the Responses protocol is used")
        return OpenAIResponsesConversation(
            self._get_client, self.config, instructions, tools, history
        )

    def offered(self) -> list[str]:
        """Return the IDs of the models the server offers, as far as known.

        The server is asked for its list of models: one small request,
        which goes to no model and costs nothing. The list is empty, and
        nothing is sent, if a key is needed and there is none; and it is
        empty if the question fails for any reason (the server is not
        running, or does not answer it). A person looking at the models
        they can choose from should not be stopped by a list that cannot
        be had.
        """

        try:
            client = self._get_client()
        except ProviderError:
            return []  # no key, a key that cannot be sent, or the library is not installed

        import openai

        try:
            # One try, and not long: this is asked while a person waits.
            asking = client.with_options(timeout=SECONDS_FOR_A_LIST, max_retries=0)
            listed = asking.models.list()
        except openai.OpenAIError:
            return []
        return ids_in(listed)

    def missing_key(self) -> str | None:
        """Return the name of the variable that should hold this model's key and holds none.

        ``None`` if the key is there, or the model is sent none: a server
        at an address of its own whose settings name no variable. Nothing
        is sent to find this out, and the key itself is never returned.
        """

        if self._client is not None:
            return None  # a client was handed over, with whatever key it has
        if self.config.api_key_env is None and self.config.base_url is not None:
            return None  # a server that is sent no key
        variable = self.config.api_key_env or "OPENAI_API_KEY"
        return None if holds_a_key(variable) else variable

    def _get_client(self) -> Any:
        """Return the library's client, making it on first use.

        Raises:
            ProviderError: if the library is not installed, the model needs
                a key and there is none (see ``missing_key``), or the key
                cannot be sent (see ``key_in``).
        """

        if self._client is None:
            try:
                # Imported here, not at the top, because the library is an
                # optional extra: the rest of the program works without it.
                import openai
            except ImportError:
                msg = how_to_add_a_part("the openai library is", "openai")
                raise ProviderError(msg) from None

            variable = self.config.api_key_env or "OPENAI_API_KEY"
            if self.config.api_key_env is None and self.config.base_url is not None:
                # OPENAI_API_KEY holds the key for OpenAI's own API, and goes
                # nowhere else. A server at another address is sent a key
                # only when the settings name the variable that holds it.
                key = None
            else:
                # Without white space at its ends; refused, by the variable's
                # name, if it cannot be sent (see ``key_in``).
                key = key_to_send(variable)
            if not key:
                if self.config.base_url is None:
                    # OpenAI's own API always needs a key.
                    msg = f"no OpenAI key found; set {variable} in your shell"
                    raise ProviderError(msg)
                if self.config.api_key_env is not None:
                    msg = f"the environment variable {variable} is not set; it should hold the key"
                    raise ProviderError(msg)
                # A local server usually needs no key, but the library wants
                # some text there, so it gets a placeholder.
                key = "not-needed"
            # A server on this machine is reached straight, never through a
            # proxy; any other as the library does it (see ``client_of``).
            self._client = client_of(openai.OpenAI, openai.DefaultHttpxClient, self.config, key)
        return self._client


class OpenAIConversation:
    """One conversation in chat completions, with a server at an address of its own.

    It keeps every message sent so far.
    """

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
        # The tools, in the shape the OpenAI protocol expects.
        self._tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema,
                },
            }
            for tool in tools
        ]
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": instructions}]

        # An earlier conversation to go on from is written into the list as
        # if it had taken place here: our messages, then the model's reply.
        for exchange in history:
            self._messages.extend(_our_messages(exchange.text, exchange.answers))
            entry: dict[str, Any] = {"role": "assistant", "content": exchange.reply}
            if exchange.calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        # The protocol carries the arguments as JSON text.
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in exchange.calls
                ]
            self._messages.append(entry)

    def send(
        self,
        text: str = "",
        answers: Sequence[ToolAnswer] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        """Send the next message and return the model's reply.

        If sending fails, or the model refuses, the conversation is left as
        it was before the call.

        This provider asks for the reply whole, not piece by piece: a
        streamed reply would have to be put together from fragments, tool
        calls included, and servers differ in how they send those. So
        ``on_text`` is called once, with all the model's words.

        Raises:
            ProviderError: if the model cannot be reached or the request is refused.
        """

        if not answers and not text:
            msg = "there is nothing to send"
            raise ValueError(msg)

        # A key that is missing is found here, before anything is kept or sent.
        client = self._get_client()

        # Remember how long the history is, to be able to take this send back.
        length_before = len(self._messages)

        self._messages.extend(_our_messages(text, answers))

        request: dict[str, Any] = {"model": self._config.model, "messages": self._messages}
        if self._tools:
            request["tools"] = self._tools
        if self._config.max_tokens is not None:
            # Servers at an address of their own know the limit as "max_tokens".
            # (A model at OpenAI itself has its conversation in
            # ``openai_responses.py``, where the limit has another name.)
            request["max_tokens"] = self._config.max_tokens
        if self._config.effort is not None:
            # How hard the model thinks, under this protocol's name for it.
            # Sent only when the model's settings say it: a server whose
            # model knows no such thing is sent nothing new.
            request["reasoning_effort"] = self._config.effort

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

        try:
            response = explained(lambda: client.chat.completions.create(**request), self._config)
            log_reply(log, started, response)
            if not response.choices:
                msg = f"the server sent no reply for model '{self._config.model}'"
                raise ProviderError(msg)
            # Read inside the "try": a reply that cannot be taken (see
            # ``_reply_from``) is a failed send, and is taken back like one.
            choice = response.choices[0]
            reply = _reply_from(response, choice, choice.message)
            # The words are shown inside the "try" as well, and before the
            # exchange is kept: a person may press Ctrl-C while they are
            # printed, and that send is taken back like any other that did
            # not end well. Whoever goes on sends the same message again,
            # and it must not be in the conversation twice.
            if on_text is not None and reply.text:
                on_text(reply.text)
        except BaseException:
            # Anything at all went wrong, Ctrl-C included: take the send back
            # and pass the error on.
            del self._messages[length_before:]
            raise

        if reply.stop == "refused":
            # A refused exchange is not kept.
            del self._messages[length_before:]
        else:
            self._messages.append(_as_history(choice.message))
        return reply


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _our_messages(text: str, answers: Sequence[ToolAnswer]) -> list[dict[str, Any]]:
    """Build our messages for one step: one per answer to a tool call, then any text."""

    messages: list[dict[str, Any]] = []
    for answer in answers:
        # The protocol has no field that marks a failed call, so the text says it.
        content = answer.text if answer.ok else f"Error: {answer.text}"
        messages.append({"role": "tool", "tool_call_id": answer.call_id, "content": content})
    if text:
        messages.append({"role": "user", "content": text})
    return messages


def _as_history(message: Any) -> dict[str, Any]:
    """Write the model's reply as a message for the history.

    Only the parts the protocol defines are kept. Some servers add fields of
    their own to a reply (a model's reasoning, for example) and then refuse
    to receive them back.

    Arguments of a tool call that could not be read are not kept as they
    came either: a server may read the arguments of earlier calls as JSON,
    and would then refuse every later request. Such a call is kept with
    empty arguments; the answer to it says what was wrong.
    """

    entry: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        entry["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": (
                        call.function.arguments if _arguments_of(call) is not None else "{}"
                    ),
                },
            }
            for call in message.tool_calls
        ]
    return entry


def _arguments_of(call: Any) -> dict[str, Any] | None:
    """Read the arguments of a tool call, which arrive as JSON text.

    Returns:
        The arguments, or ``None`` if the text is not a JSON object.
    """

    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        return None
    return arguments if isinstance(arguments, dict) else None


def _reply_from(response: Any, choice: Any, message: Any) -> Reply:
    """Turn the API's response into a ``Reply``.

    Raises:
        ProviderError: if two tool calls of the reply carry the same id.
    """

    calls = []
    for call in message.tool_calls or []:
        arguments = _arguments_of(call)
        if arguments is None:
            # Not readable: a call under a name no tool has. The loop does not
            # run it, and tells the model, which can write the call again.
            calls.append(ToolCall(id=call.id, name=UNREADABLE_CALL, arguments={}))
            continue
        calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))

    if len({call.id for call in calls}) != len(calls):
        # An answer is matched to its call by the id, so two calls with one
        # id cannot both be answered. Such a reply is not taken at all.
        msg = "the model's reply holds two tool calls with the same id; try again"
        raise ProviderError(msg)

    stop: Stop = _STOP.get(choice.finish_reason or "", "end")  # type: ignore[assignment]
    if stop == "end" and calls:
        stop = "tools"
    if message.refusal:
        stop = "refused"

    usage = response.usage
    cached = 0
    if usage is not None and usage.prompt_tokens_details is not None:
        cached = usage.prompt_tokens_details.cached_tokens or 0
    return Reply(
        text=message.content or "",
        calls=tuple(calls),
        stop=stop,
        model=response.model or "",
        usage=Usage(
            input_tokens=usage.prompt_tokens if usage is not None else 0,
            output_tokens=usage.completion_tokens if usage is not None else 0,
            cached_tokens=cached,
        ),
    )


def explained(ask: Any, config: ModelConfig) -> Any:
    """Call ``ask()``, turning the library's errors into readable ones.

    The library already retries what is worth retrying a few times before
    it gives up. Both conversations use this: the one in this file and the
    one in ``openai_responses.py``.
    """

    import openai

    # Where the request went, in words. A password written into the address
    # is not repeated: these messages end up on the screen and in a record.
    where = config.location
    # In each branch `cause` remembers the library's own error. It is attached
    # to ours at the end ("raise ... from cause"), so that the debug log can
    # show where the error first arose.
    cause: Exception
    try:
        return ask()
    except openai.AuthenticationError as error:
        cause = error
        if config.api_key_env is None and config.base_url is not None:
            # No key was sent (see ``_get_client``), so there is none to check.
            msg = (
                f"{where} asks for a key, and the settings of this model name none; "
                "set api_key_env to the name of the environment variable that holds the key"
            )
        else:
            msg = f"{where} did not accept the key; check {config.api_key_env or 'OPENAI_API_KEY'}"
    except openai.NotFoundError as error:
        cause = error
        msg = f"{where} does not know the model '{config.model}'; check the name in the manifest"
    except openai.RateLimitError as error:
        cause = error
        msg = f"the rate limit of {where} was reached; wait a minute and try again"
    except openai.BadRequestError as error:
        cause = error
        msg = f"{where} refused the request: {error.message}"
        if "tool" in error.message.lower() and config.base_url is not None:
            # Only a server at an address of its own can be a vLLM server.
            # OpenAI itself is not told how to start one.
            msg += (
                ". If this is a vLLM server, it must be started with "
                "--enable-auto-tool-choice and a --tool-call-parser"
            )
        if "reasoning.effort" in error.message and "unsupported parameter" in error.message.lower():
            # A model that takes no effort at all was sent one, because the
            # model's settings set a level. (A level that a model does not
            # take is another refusal, and is left in OpenAI's words.)
            msg = msg.rstrip(".") + (
                ". This model takes no effort: type /effort off, "
                "or take the effort line out of the model's table"
            )
        if "context length" in error.message.lower() or "max_tokens" in error.message.lower():
            msg += ". The conversation, or max_tokens in the manifest, is too large for this model"
    except openai.APIStatusError as error:
        cause = error
        msg = f"{where} answered with an error ({error.status_code}): {error.message}"
    except openai.APIConnectionError as error:
        cause = error
        msg = f"cannot reach {where}; is the server running?"
    except openai.APIError as error:
        cause = error
        msg = f"{where} reported an error: {error.message}"
    raise ProviderError(msg) from cause
