"""What the model is still owed.

A conversation with a model can only go on if the model receives everything
it is owed. That is two things:

* **text** that is to stand in front of the person's next message: the
  briefing on the project at first, later notes from the program (a
  proposal was accepted, the model was changed) and attached files;
* **answers** to tool calls the model has made and not yet been answered,
  because the turn stopped before they could be sent: at Ctrl-C, at a limit
  on the steps or the time, or when the model could not be reached.

A chat (``chat.py``) keeps both in one ``Owed`` and changes them nowhere
else. That is the point of this file: there is one place to read when the
question is "what will the model be sent next, and why". Three things
happen to what is owed:

* something is added (``add``, ``note``), or taken over from the record of
  a conversation that is rebuilt (``take_over``);
* it is put together with the person's words to be sent (``with_words``,
  and ``answers`` for the tool calls);
* when the turn is over, it is settled (``settle``): what arrived is let go
  of, what did not arrive stays for the next message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.agents.loop import Turn
    from semantic_agent.agents.provider import ToolAnswer


@dataclass
class Owed:
    """What the model of one conversation has not received yet."""

    # What goes in front of the person's next message. Empty if nothing waits.
    text: str = ""
    # The answers to tool calls of the model's last reply that were not sent.
    answers: list[ToolAnswer] = field(default_factory=list)

    def add(self, text: str) -> None:
        """Put ``text`` in front of the person's next message, after what waits there already."""

        self.text = f"{self.text}\n{text}" if self.text else text

    def note(self, text: str) -> None:
        """Add a note from the program, which the model reads with the person's next message."""

        self.add(f"[Note from the program: {text}]")

    def take_over(self, answers: Sequence[ToolAnswer]) -> None:
        """Owe the model these answers, and no others.

        For a conversation that has just been rebuilt from its record, to
        reopen a chat or to go on with another model: ``answers`` are the
        ones the record says were never sent (``answers_owed`` in
        ``history.py``). The text in front of the next message stays.
        """

        self.answers = list(answers)

    def with_words(self, words: str) -> str:
        """Return the message to send: what waits in front, then the person's words."""

        return f"{self.text}\n\n{words}" if self.text else words

    def settle(self, turn: Turn) -> None:
        """Settle what is owed after a turn that was begun with ``with_words``.

        The answers the turn could not send are owed now. The text in front
        was sent with the turn's first message: it is let go of if that
        message arrived, and stays if it did not. (The person's own words
        are never kept: they will type again.)
        """

        self.answers = list(turn.unsent)
        # A turn says which text it could not send. Text is only sent with
        # a turn's first message, so if any is left, that message did not
        # arrive: the model could not be reached, Ctrl-C was pressed while
        # it was sent, or the model declined it (a declined exchange is not
        # kept in the conversation). What stood in front of it then stays.
        if not turn.unsent_text:
            self.text = ""
