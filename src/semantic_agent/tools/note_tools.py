"""The tool with which the large matcher keeps notes on its run.

One tool, ``add_note``: it adds a note at the end of the notes of the run
that calls it (``agents/notetaker.py``). It is made so narrow on purpose,
since it writes into the project folder, the user's, and asks nobody:

* it names no file. The program chose the file when the run began, made it
  anew, and never takes one that is there;
* it only adds. What stands in the notes cannot be changed or taken out;
* only a run that keeps notes can use it. That is a run of the large
  matcher, and only until it ends. Everybody else is refused: another
  agent, the assistant, another chat program, and a person who tries it by
  hand with ``tool run``, who can write into the file with an editor.

It has no terminal command, for the same reason.
"""

from __future__ import annotations

import logging

from pydantic import Field

from semantic_agent.tools.registry import Arguments, Tool, ToolContext, ToolError

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# How long one note may be, in characters.
LONGEST_NOTE = 5_000


class AddNoteArguments(Arguments):
    text: str = Field(
        description=f"The note, as Markdown without a heading. At most {LONGEST_NOTE} characters."
    )


def add_note(context: ToolContext, arguments: AddNoteArguments) -> str:
    """Add a note at the end of the notes of this run.

    Raises:
        ToolError: if whoever calls keeps no notes, or the note is empty or
            too long.
        NotesError: if the file cannot be written.
    """

    if context.notes is None:
        log.debug("no note was added: %s is not a run that keeps notes", context.caller)
        msg = "only the large matcher adds notes, to the notes of its own run, while it works"
        raise ToolError(msg)
    text = arguments.text.strip()
    if not text:
        msg = "the note is empty"
        raise ToolError(msg)
    if len(text) > LONGEST_NOTE:
        msg = (
            f"the note has {len(text)} characters, and one has at most {LONGEST_NOTE}. Keep to "
            "what matters later; what became of each thing is in the program's table"
        )
        raise ToolError(msg)
    return f"Added to {context.notes.add(text)}."


TOOLS = [
    Tool(
        name="add_note",
        group="runs",
        effect="write",
        description=(
            "Add a note at the end of the notes you keep on this run. They are a file that the "
            "user can read while you work and that a later run on the same alignment is given. "
            "Write down your plan, what you decided where it was doubtful and why, and what you "
            "learned about the two ontologies. What stands there cannot be changed: to correct "
            "something, add a new note. Do not list what you have been through: the program "
            "keeps a table of that."
        ),
        parameters=AddNoteArguments,
        not_in_the_log=("text",),
        handler=add_note,
    ),
]
