"""Rebuild a conversation from its record.

The record of a chat (``record.py``) holds every step: what was sent, what
the model said, which tools it called with which arguments, and what came
back. That is everything that was said and done, so a conversation can be
rebuilt from it and handed to a provider again. Two features rest on this:

* **reopening a chat** that was closed, perhaps days ago;
* **switching model** in the middle of a chat, also from one provider to
  another, so that the new model sees the conversation so far.

``history_of`` turns a record into a list of ``Exchange`` objects, the form
every provider understands (see ``provider.py``).

What is not carried over is a model's private thinking: the history holds
what was said and done, not how the model reasoned.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from semantic_agent.agents.provider import Exchange, ToolAnswer, ToolCall

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.agents.record import Run


def history_of(record: Run) -> list[Exchange]:
    """Return the conversation a record holds, as a list of exchanges.

    The result always ends at a point where nothing is owed: if the model's
    last reply asked for tools and their answers were never sent, those
    calls are left out. (A conversation cannot be continued from the middle
    of a tool call.)
    """

    exchanges: list[Exchange] = []

    # The answers to the tool calls of one step are sent with the next
    # step, so they are carried from one round of the loop to the next.
    owed: list[ToolAnswer] = []

    for number, step in enumerate(record.steps, start=1):
        if step.stop == "refused":
            # A refused exchange was not kept in the conversation. What was
            # owed at that moment stayed owed, and went with the next step.
            continue

        calls = []
        answers_to_these = []
        for index, call in enumerate(step.calls, start=1):
            # Older records did not keep the id of a call, so one is made up;
            # all that matters is that a call and its answer carry the same one.
            call_id = call.id or f"call_{number}_{index}"
            calls.append(ToolCall(id=call_id, name=call.name, arguments=call.arguments))
            if call.ok is not None:
                answers_to_these.append(ToolAnswer(call_id, ok=call.ok, text=call.answer))

        exchanges.append(
            Exchange(answers=tuple(owed), text=step.sent, reply=step.reply, calls=tuple(calls))
        )
        owed = answers_to_these

    # If the last reply asked for tools, their answers were never sent on.
    # Leave those calls out, so that the history ends with nothing owed.
    if exchanges and exchanges[-1].calls:
        exchanges[-1] = replace(exchanges[-1], calls=())

    return exchanges
