"""The tools with which an assistant writes a file and changes one, in the project folder.

Two tools, with the pi agent's division of work:

* ``write_file``  writes a new text file whole: a report, a note, a small
                  table.
* ``edit_file``   changes pieces of a file that is there: each piece names
                  the text that stands there and the text that is to stand
                  there.

**The rules** (``assistant_files.py`` has them in full). A project folder
is the user's. So the two tools differ in what they may touch, and the
program holds that, whatever a model asks for:

* A **new** file may be written anywhere in the project folder. That
  loses nothing of the user's, so ``write_file`` is free in every mode: its
  effect is "write", working material, as a block is. Where the user
  names no place, the model is told to write into the folder
  ``assistant/``.
* A file that **is there** is never written again whole. Only pieces of
  it are changed, by ``edit_file``, and only after the user's yes: in a
  chat they are shown what would change, line by line, and it is done only
  if they say yes. Where nobody can be asked (the -p mode, a specialist's
  run, the MCP server) it is not done at all. In a chat that its user
  switched to auto mode it is done at the assistant's own judgement. Its
  effect is "outside": it reaches outside the workspace, into the user's
  own files.
* **Never, by either tool:** anything in the hidden workspace, where the
  tool keeps the records that the levels protect; a place outside the
  project folder; a file of an ontology, which is changed by proposals; a
  name on the list of files that are never read; a file or folder whose
  name begins with a dot; and ``CLAUDE.md``, ``AGENTS.md`` and
  ``GEMINI.md``, which give instructions to models. A place is judged by
  where the file would really be, with every link followed.

Another chat program is offered neither tool (``mcp_server.py``): a
program that is not the user's gets no way to put files on their disk.

**A file that is changed is kept as it was.** Before ``edit_file`` writes,
the earlier content is kept in the workspace, and the answer says where:
a yes that was a mistake can be taken back by hand.

**What is checked before anything is written:** the place; that the text
is UTF-8 of at most ``MOST_CHARACTERS`` characters; and that it has the
form its file's ending claims (``.json``, the endings of RDF, ``.csv`` and
``.tsv``). For an edit these hold for the file as it would be afterwards.
If a check fails nothing is written, and the model reads why. For
``edit_file`` every check is made before the user is asked.

**How an edit finds its text** (``with_the_edits`` in
``assistant_files.py``): the pi agent's rules, without its second, looser
try. Each old text must stand in the file exactly once, as it is given,
with its spaces and line breaks; no two pieces may overlap; all are looked
for in the file as it was; all are made or none. An error says what to put
right.

**How a file is written:** under a temporary name and then moved into
place, so that a file is never seen half-written; under the project's
lock, so that two programs do not write at once. Folders that are missing
are made.

**What goes into the debug log.** At the less detailed level: every file
written or changed, with where it really is, its size, and for a change
how many pieces and where the earlier content is kept; and a file that is
not written or changed, with the rule that refused it. At the detailed
level: the check of the form, and what it found. These lines hold no word
of what a file holds. (The registry writes one line for every call of
every tool, with the beginning of its arguments, cut after 200 characters:
so the beginning of a file's text is in the less detailed log, as the
beginning of a block's text is when a block is written.)

Neither tool has a terminal command: at the terminal a person writes and
changes a file with their own programs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.assistant_files import (
    ASSISTANT_FOLDER,
    MOST_PIECES,
    Piece,
    difference_as_lines,
    keep_earlier,
    why_not_in_the_project,
    why_not_of_its_form,
    why_not_under_this_name,
    with_the_edits,
)
from semantic_agent.files import MOST_CHARACTERS
from semantic_agent.lock import project_lock
from semantic_agent.ontology.formats import write_safely
from semantic_agent.tools.registry import (
    Arguments,
    Question,
    Tool,
    ToolContext,
    ToolError,
    the_file,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

# What this file writes into the debug log (see ``debug.py``).
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------


class WriteFileArguments(Arguments):
    file: str = Field(
        description=(
            "The path of the new file, counted from the project folder, such as "
            f"{ASSISTANT_FOLDER}/report.md."
        )
    )
    content: str = Field(description="The whole text of the file.")


def write_file(context: ToolContext, arguments: WriteFileArguments) -> str:
    """Write a new text file whole into the project folder, and say what was written.

    Everything is checked before anything is written.

    Raises:
        ToolError: if the place may not be written to, a file is there
            already, the place is a folder, the text is too long or is not
            what the file's ending claims, or the file cannot be written.
        LockError: if another program holds the project's lock for too long.
    """

    workspace = context.workspace
    target = _where_to_write(context, arguments.file, "written")
    shown = _as_counted_from_the_project(context, target)
    content = arguments.content
    as_bytes = _as_utf_8(shown, target.name, content, "written")

    # One program writes at a time. A file that is there is never replaced.
    try:
        with project_lock(workspace.space):
            if target.exists():
                if target.is_file() and target.read_bytes() == as_bytes:
                    return f"{shown} holds exactly this already: nothing was written."
                log.debug("not written for a model: %s (a file is there already)", target.resolve())
                msg = (
                    f"{shown} is there already, and a file that is there is never written "
                    "again whole. To change it, give the pieces to edit_file, which asks "
                    "the user; or write a new file under another name"
                )
                raise ToolError(msg)
            write_safely(target, as_bytes)
    except OSError as error:
        msg = f"{shown} cannot be written: {error.strerror or error}"
        raise ToolError(msg) from error

    log.debug("wrote %s, a new file: %d bytes", target.resolve(), len(as_bytes))
    return f"Wrote {shown}: {_size_in_words(content, len(as_bytes))}."


# ---------------------------------------------------------------------------
# edit_file
# ---------------------------------------------------------------------------


class PieceToChange(Arguments):
    """One piece of ``edit_file``: the text that stands in the file, and what is to stand there."""

    old: str = Field(
        description=(
            "The text to replace, exactly as it stands in the file, with its spaces and "
            "line breaks. It must stand there exactly once, and must not overlap with the "
            "old text of another piece of this call."
        )
    )
    new: str = Field(description="The text that is to stand in its place. Empty takes it out.")


class EditFileArguments(Arguments):
    file: str = Field(
        description="The path of a file that is there, counted from the project folder."
    )
    edits: list[PieceToChange] = Field(
        description=(
            f"One to {MOST_PIECES} pieces to change. Every old text is looked for in the "
            "file as it is now, not after the pieces before it were changed."
        )
    )


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class _Edit:
    """A change to a file, checked and ready to be made."""

    target: Path  # the file
    shown: str  # its path as it is counted from the project folder
    before: str  # the text it holds now
    after: str  # the text it would hold
    as_bytes: bytes  # that text, as it would be written


def _the_edit(context: ToolContext, arguments: EditFileArguments) -> _Edit:
    """Work out the change a call asks for, and check all of it. Nothing is written.

    Everything that makes the change impossible is looked for here, so that
    it is found before the user is asked and before anything is kept.

    Raises:
        ToolError: if the place may not be written to, there is no such
            file, it is not text, or the file after the change would be too
            long or would not have the form its ending claims.
        EditError: if a piece cannot be found exactly once, two pieces
            overlap, or a piece changes nothing (see ``with_the_edits``).
    """

    target = _where_to_write(context, arguments.file, "changed")
    shown = _as_counted_from_the_project(context, target)
    if not target.is_file():
        msg = f"there is no file {shown} to change; write a new file with write_file"
        raise ToolError(msg)
    # The file is read as it is, with its own line endings.
    try:
        before = target.read_bytes().decode("utf-8")
    except UnicodeDecodeError as error:
        msg = f"{shown} is not text in UTF-8, so no piece of it can be changed"
        raise ToolError(msg) from error
    except OSError as error:
        msg = f"{shown} cannot be read: {error.strerror or error}"
        raise ToolError(msg) from error

    pieces = [Piece(old=one.old, new=one.new) for one in arguments.edits]
    after = with_the_edits(before, pieces, shown)
    as_bytes = _as_utf_8(shown, target.name, after, "changed")
    return _Edit(target=target, shown=shown, before=before, after=after, as_bytes=as_bytes)


def _to_edit(context: ToolContext, arguments: EditFileArguments) -> Question:
    """Say what the change would be, as a question for the user.

    The user is shown the lines that would be taken out and put in, with
    their line numbers, and the file with its full path: the assistant may
    have named it by a short one, and they say yes to a file on their disk.

    Raises:
        ToolError, EditError: if the change cannot be made. Then the user
            is not asked, and the model reads the error.
    """

    edit = _the_edit(context, arguments)
    # (It begins with a word, since it may come to stand at the head of a
    # sentence, where a path would get a capital letter.)
    not_changed = f"the file {edit.shown} was not changed."
    return Question(
        shown="\n".join(difference_as_lines(edit.before, edit.after)),
        line=(
            f"The assistant asks to change {_so_many_pieces(len(arguments.edits))} of the "
            f"file {edit.target.resolve()}."
        ),
        not_done=not_changed,
        undecided=not_changed,
        subject=edit.shown,
    )


def edit_file(context: ToolContext, arguments: EditFileArguments) -> str:
    """Change pieces of a file in the project folder, and say what was changed.

    For a model this runs only after the user's yes (see ``_to_edit``), or,
    in auto mode, at the assistant's own judgement.
    Everything is checked again here, since the file may have changed in
    the meantime: all pieces are made, or none.

    Raises:
        ToolError, EditError: if the change cannot be made (see ``_the_edit``),
            or the file cannot be written.
        LockError: if another program holds the project's lock for too long.
    """

    workspace = context.workspace
    try:
        with project_lock(workspace.space):
            edit = _the_edit(context, arguments)
            kept = keep_earlier(workspace, edit.target)
            write_safely(edit.target, edit.as_bytes)
    except OSError as error:
        msg = f"{arguments.file} cannot be changed: {error.strerror or error}"
        raise ToolError(msg) from error

    # A person who runs the tool by hand was asked nothing, and so was not
    # shown what changes: they see it now. (A user who said yes in a chat
    # has just read it in the question; and where the assistant changes the
    # file at its own judgement, in auto mode, the registry shows them what
    # the question would have shown.)
    if context.mode is None:
        for line in difference_as_lines(edit.before, edit.after):
            context.show_line(f"  {line}")

    in_pieces = _so_many_pieces(len(arguments.edits))
    log.debug(
        "changed %s of %s: %d bytes; the earlier content is kept as %s",
        in_pieces,
        edit.target.resolve(),
        len(edit.as_bytes),
        kept,
    )
    size = _size_in_words(edit.after, len(edit.as_bytes))
    return f"Changed {in_pieces} of {edit.shown}: {size}. The earlier content is kept as {kept}."


def _so_many_pieces(count: int) -> str:
    """Write a count of pieces: ``1 piece``, ``3 pieces``."""

    return "1 piece" if count == 1 else f"{count} pieces"


# ---------------------------------------------------------------------------
# What the two tools share
# ---------------------------------------------------------------------------


def _where_to_write(context: ToolContext, written: str, done: str) -> Path:
    """Return the file that ``written`` names, if the assistant may write or change it there.

    ``done`` is the word of the tool that asks, for the messages: a file is
    "written" by ``write_file`` and "changed" by ``edit_file``.

    Raises:
        ToolError: if the place is not in the project folder, the file may
            not have its name (see ``assistant_files.py``), or the place is
            a folder.
    """

    workspace = context.workspace
    target = the_file(context, written)

    # Each refusal names the rule in the debug log, at the less detailed
    # level, and tells the model that the place is not its to write.
    elsewhere = why_not_in_the_project(workspace, target)
    if elsewhere:
        log.debug("not %s for a model: %s (%s)", done, target.resolve(), elsewhere)
        msg = (
            f"{written} was not {done}: {elsewhere}. You write and change files only "
            "inside the project folder, and never in its hidden workspace"
        )
        raise ToolError(msg)
    this_name = why_not_under_this_name(workspace, target)
    if this_name:
        log.debug("not %s for a model: %s (%s)", done, target.resolve(), this_name)
        advice = "Give the file another name" if done == "written" else "It is not yours to change"
        msg = f"{written} was not {done}: {this_name}. {advice}"
        raise ToolError(msg)
    if target.is_dir():
        msg = f"{written} is a folder; name a file"
        raise ToolError(msg)
    return target


def _as_utf_8(shown: str, name: str, text: str, done: str) -> bytes:
    """Return ``text`` as it is written into a file, if a file may hold it.

    ``name`` is the file's name, whose ending says which form the text must
    have; ``shown`` and ``done`` are for the messages.

    Raises:
        ToolError: if the text is too long, has not the form the file's
            ending claims, or cannot be written as UTF-8.
    """

    if len(text) > MOST_CHARACTERS:
        msg = (
            f"{shown} would have {len(text):,} characters; at most {MOST_CHARACTERS:,} can be "
            "written. Write a shorter file, or several"
        )
        raise ToolError(msg)
    try:
        as_bytes = text.encode("utf-8")
    except UnicodeEncodeError as error:
        msg = f"{shown} cannot be written as UTF-8: {error.reason}"
        raise ToolError(msg) from error
    not_its_form = why_not_of_its_form(name, text)
    if not_its_form:
        msg = f"{shown} was not {done}: {not_its_form}. Put it right and give it again"
        raise ToolError(msg)
    return as_bytes


def _as_counted_from_the_project(context: ToolContext, target: Path) -> str:
    """Write the path of a file in the project folder as it is counted from that folder.

    ``assistant/notes/report.md``, however the model wrote it: with
    ``<workspace>`` in front, as a full path, or with ``..`` in it.
    """

    return target.resolve().relative_to(context.workspace.root.resolve()).as_posix()


def _size_in_words(content: str, number_of_bytes: int) -> str:
    """Write how large a file is: ``120 lines, 14 KB``; ``1 line, 312 bytes``."""

    lines = len(content.splitlines())
    in_lines = "1 line" if lines == 1 else f"{lines:,} lines"
    if number_of_bytes < 1024:
        in_bytes = "1 byte" if number_of_bytes == 1 else f"{number_of_bytes} bytes"
    else:
        in_bytes = f"{number_of_bytes / 1024:.0f} KB"
    return f"{in_lines}, {in_bytes}"


# What both descriptions say of the places that are never written to.
_NEVER = (
    "Never written or changed: anything in the hidden workspace or outside the project "
    "folder; a file of an ontology (propose a change instead); a file or folder whose name "
    "begins with a dot; a file that may hold a key or a password; CLAUDE.md, AGENTS.md and "
    "GEMINI.md."
)

TOOLS = [
    Tool(
        name="write_file",
        group="files",
        # A new file is working material, as a block is: nothing of the
        # user's is changed.
        effect="write",
        description=(
            "Write a new text file into the project folder: a report, a note, a small "
            "table. Give its path, counted from the project folder, and the whole text. "
            f"Where the user names no place, write into the folder {ASSISTANT_FOLDER}/, "
            f"such as {ASSISTANT_FOLDER}/report.md. Folders that are missing are made. A "
            "file that is there is never written again whole: to change one, use "
            f"edit_file. Only text, at most {MOST_CHARACTERS:,} characters. A file whose "
            "name ends in .json, .ttl, .nt, .owl, .rdf, .jsonld, .csv or .tsv must have "
            f"that form, or nothing is written and you are told what is wrong. {_NEVER} Do "
            "not type a long table of pairs: export_alignment writes one from the records."
        ),
        parameters=WriteFileArguments,
        handler=write_file,
    ),
    Tool(
        name="edit_file",
        group="files",
        # It reaches outside the workspace, into the user's own files: they
        # are asked, and where nobody can be asked it is not done.
        effect="outside",
        description=(
            "Ask to change pieces of a text file that is there in the project folder, by "
            "exact replacement. The user is shown the lines that would change, and the "
            "file is changed only if they say yes; where nobody can be asked it is not "
            "done. Put all the changes to one file into one call. Each piece gives the old "
            "text, exactly as it stands in the file with its spaces and line breaks, and "
            "the new text. Every old text must stand in the file exactly once, and no two "
            "may overlap; all are looked for in the file as it is now, not one after the "
            "other. Keep an old text short, and long enough to stand there only once. If "
            "one piece cannot be made, none is, and you are told what to put right: read "
            "the file again with read_file if a text is not found. The file after the "
            f"change must be at most {MOST_CHARACTERS:,} characters and must still have "
            "the form its ending claims. The earlier content is kept, and you are told "
            f"where. To make a new file, use write_file. {_NEVER}"
        ),
        parameters=EditFileArguments,
        handler=edit_file,
        question=_to_edit,
        # There is no command for a person to type in its place. What the
        # model can still do where nobody can be asked: leave the file as
        # it is, and write the changed text beside it.
        instead=(
            "Write what you would have changed into a new file with write_file, under "
            "another name, and say so in your result."
        ),
    ),
]
