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

A chat may have stopped right after the model asked for tools: at Ctrl-C, at
a limit on the steps, or because the chat was closed. The tools were carried
out, but their answers never reached the model. The history then ends with
those calls, as the model made them, and ``answers_owed`` gives their
answers, which whoever goes on sends with the next message. So the model
learns what its calls did, and makes none of them a second time.

What is not carried over is a model's private thinking: the history holds
what was said and done, not how the model reasoned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.agents.provider import Exchange, ToolAnswer, ToolCall

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.agents.record import Run


# What a model is told about a call of its last reply that was never
# carried out. (The loop answers such a call in the same words.)
_NEVER_RUN = "Not run: the person interrupted."


def history_of(record: Run) -> list[Exchange]:
    """Return the conversation a record holds, as a list of exchanges.

    If the model's last reply asked for tools, the last exchange holds
    those calls, and their answers are still owed: see ``answers_owed``.
    """

    exchanges, _owed = _read(record)
    return exchanges


def answers_owed(record: Run) -> list[ToolAnswer]:
    """Return the answers the model of a record has not received yet.

    They belong to the tool calls with which ``history_of(record)`` ends,
    one for each call and in the same order: the tool's result, or the
    word that the call was never carried out. The list is empty if the
    conversation ended with the model's words.
    """

    _exchanges, owed = _read(record)
    return owed


def _read(record: Run) -> tuple[list[Exchange], list[ToolAnswer]]:
    """Return the exchanges of a record, and the answers that were never sent."""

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

    # What is owed now belongs to the calls of the last reply: their answers
    # were never sent on. A conversation can only go on if every one of
    # these calls gets an answer, so a call that was never carried out (the
    # record holds no result for it) is answered too.
    if exchanges:
        answered = {answer.call_id for answer in owed}
        owed = [
            next(answer for answer in owed if answer.call_id == call.id)
            if call.id in answered
            else ToolAnswer(call.id, ok=False, text=_NEVER_RUN)
            for call in exchanges[-1].calls
        ]

    return exchanges, owed
