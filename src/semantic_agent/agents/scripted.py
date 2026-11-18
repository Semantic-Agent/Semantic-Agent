"""A model that says what a list tells it to say.

The agent loop is tested without any real model: a ``ScriptedProvider`` is
given the replies in advance and hands them out one by one. It also writes
down everything it was sent, so that a test can check what the loop said to
the "model".

A reply that depends on what happened before (for example the id of a
proposal made a step earlier) can be given as a function instead. It is
called when its turn comes, and returns the reply.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from semantic_agent.agents.provider import (
    Exchange,
    ProviderError,
    Reply,
    ToolAnswer,
    ToolCall,
    ToolSpec,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def says(text: str) -> Reply:
    """Build a reply in which the model only says something."""

    return Reply(text=text, calls=(), stop="end", model="scripted")


def calls(*tool_calls: tuple[str, dict[str, Any]], text: str = "") -> Reply:
    """Build a reply in which the model asks for tools.

    Each call is written as ``("tool_name", {arguments})``. The calls get
    the ids "call-1", "call-2", ... within the reply.
    """

    made = tuple(
        ToolCall(id=f"call-{number}", name=name, arguments=arguments)
        for number, (name, arguments) in enumerate(tool_calls, start=1)
    )
    return Reply(text=text, calls=made, stop="tools", model="scripted")


@dataclass
class Sent:
    """One thing the loop sent to the scripted model."""

    text: str
    answers: tuple[ToolAnswer, ...]


@dataclass
class ScriptedProvider:
    """A provider whose replies are fixed in advance."""

    # The replies, in order. Each is a Reply, or a function that returns one.
    replies: list[Reply | Callable[[], Reply]]
    model: str = "scripted"

    # Filled in while it is used, for tests to look at.
    instructions: str = ""
    tools: list[ToolSpec] = field(default_factory=list)
    history: list[Exchange] = field(default_factory=list)  # the earlier conversation it was given
    sent: list[Sent] = field(default_factory=list)

    def start(
        self,
        instructions: str,
        tools: Sequence[ToolSpec],
        history: Sequence[Exchange] = (),
    ) -> ScriptedProvider:
        """Begin the conversation. The provider is its own conversation."""

        self.instructions = instructions
        self.tools = list(tools)
        self.history = list(history)
        return self

    def send(
        self,
        text: str = "",
        answers: Sequence[ToolAnswer] = (),
        on_text: Callable[[str], None] | None = None,
    ) -> Reply:
        """Write down what was sent, and hand out the next prepared reply.

        If ``on_text`` is given, the reply's words are passed to it one
        word at a time, as a real model's would arrive.
        """

        self.sent.append(Sent(text=text, answers=tuple(answers)))
        if not self.replies:
            msg = "the scripted model has no reply left"
            raise ProviderError(msg)
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply()  # worked out now, when its turn has come
        if on_text is not None:
            # Each piece is a word with the space after it, so that the
            # pieces put together are exactly the text.
            for piece in re.findall(r"\S+\s*|\s+", reply.text):
                on_text(piece)
        return reply
