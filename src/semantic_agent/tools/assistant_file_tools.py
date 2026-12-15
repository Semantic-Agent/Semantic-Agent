"""The tool with which an assistant writes a file: into its own folder of the project.

One tool:

* ``write_file``  writes a text file whole: a new one, or one that is there
                  again. A report, a note, a small table.

**The one rule** (``assistant_files.py`` has it in full): the assistant
writes only in the folder ``assistant/`` of the project, which is its own.
Nothing else in the project folder is ever written or changed by it: not
the user's files, not an ontology (that is what proposals are for), and
never anything in the hidden workspace, where the tool keeps the records
that the levels protect. The program holds this, whatever a model asks
for, and judges a place by where the file would really be, with every link
followed.

Because the folder is the assistant's own and nothing of the user's can be
reached, the tool is free in every mode: its effect is "write", working
material, as a block is. A project that wants to see every file first
writes ``write_file = "ask"`` under ``[levels]``; the user is then shown the
whole content with the question. Another chat program is not offered the
tool (``mcp_server.py``): a program that is not the user's gets no way to
put files on their disk.

**A file that is there is replaced, and nothing is lost.** The earlier
content is first kept in the workspace, and the answer says where. So a
file the user corrected by hand in that folder can be brought back.

**What is checked before anything is written:** the place; that the text
is UTF-8 of at most ``MOST_CHARACTERS`` characters; and that it has the
form its file's ending claims (``.json``, the endings of RDF, ``.csv`` and
``.tsv``). If a check fails nothing is written, and the model reads why.

**How it is written:** under a temporary name and then moved into place,
so that a file is never seen half-written; under the project's lock, so
that two programs do not write at once. Folders that are missing are made.

This is the pi agent's ``write``, with the three things a folder of the
user's own files needs: one place to write in, a copy of what is replaced,
and a check of the form. As there, the tool is for a new file or a
complete rewrite; a tool that changes pieces of a file is a second one.

**What goes into the debug log.** At the less detailed level: every file
written, with where it really is, its size, whether it is new or written
again, and where the earlier content is kept; and a file that is not
written, with the rule that refused it. At the detailed level: the check of
the form, and what it found. These lines hold no word of what a file holds.
(The registry writes one line for every call of every tool, with the
beginning of its arguments, cut after 200 characters: so the beginning of
a file's text is in the less detailed log, as the beginning of a block's
text is when a block is written.)

The tool has no terminal command: at the terminal a person writes a file
with their own programs.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.assistant_files import (
    ASSISTANT_FOLDER,
    assistant_folder,
    keep_earlier,
    why_not_in_the_folder,
    why_not_of_its_form,
    why_not_under_this_name,
)
from semantic_agent.files import MOST_CHARACTERS
from semantic_agent.lock import project_lock
from semantic_agent.ontology.formats import write_safely
from semantic_agent.tools.registry import Arguments, Tool, ToolContext, ToolError, the_file

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

# What this file writes into the debug log (see ``debug.py``).
log = logging.getLogger(__name__)


class WriteFileArguments(Arguments):
    file: str = Field(
        description=(
            "The path of the file, counted from the project folder. It lies in the folder "
            f"{ASSISTANT_FOLDER}/, such as {ASSISTANT_FOLDER}/report.md."
        )
    )
    content: str = Field(description="The whole text of the file.")


def write_file(context: ToolContext, arguments: WriteFileArguments) -> str:
    """Write a text file whole into the assistant's folder, and say what was written.

    Everything is checked before anything is written.

    Raises:
        ToolError: if the place may not be written to, the place is a
            folder, the text is too long or is not what the file's ending
            claims, or the file cannot be written.
        LockError: if another program holds the project's lock for too long.
    """

    workspace = context.workspace
    target = _where_to_write(context, arguments.file)
    shown = _as_counted_from_the_project(context, target)
    content = arguments.content

    # What is written, checked before anything is: its length and its form.
    if len(content) > MOST_CHARACTERS:
        msg = (
            f"{shown} would have {len(content):,} characters; at most {MOST_CHARACTERS:,} can "
            "be written. Write a shorter file, or several"
        )
        raise ToolError(msg)
    try:
        as_bytes = content.encode("utf-8")
    except UnicodeEncodeError as error:
        msg = f"{shown} cannot be written as UTF-8: {error.reason}"
        raise ToolError(msg) from error
    not_its_form = why_not_of_its_form(target.name, content)
    if not_its_form:
        msg = f"{shown} was not written: {not_its_form}. Put it right and write it again"
        raise ToolError(msg)

    # One program writes at a time. A file that is there is kept as it was
    # before it is replaced.
    try:
        with project_lock(workspace.space):
            if target.is_file() and target.read_bytes() == as_bytes:
                return f"{shown} holds exactly this already: nothing was written."
            kept = keep_earlier(workspace, target)
            write_safely(target, as_bytes)
    except OSError as error:
        msg = f"{shown} cannot be written: {error.strerror or error}"
        raise ToolError(msg) from error

    size = _size_in_words(content, len(as_bytes))
    real = target.resolve()
    if kept is None:
        log.debug("wrote %s, a new file: %d bytes", real, len(as_bytes))
        return f"Wrote {shown}: {size}."
    log.debug(
        "wrote %s again: %d bytes; the earlier content is kept as %s", real, len(as_bytes), kept
    )
    return f"Wrote {shown} again: {size}. The earlier content is kept as {kept}."


def _where_to_write(context: ToolContext, written: str) -> Path:
    """Return the file that ``written`` names, if the assistant may write it.

    Raises:
        ToolError: if the place is not in the assistant's folder, the file
            may not have its name there (see ``assistant_files.py``), or
            the place is a folder.
    """

    workspace = context.workspace
    target = the_file(context, written)

    # Each refusal names the rule in the debug log, at the less detailed
    # level, and tells the model what it can do in place of this.
    elsewhere = why_not_in_the_folder(workspace, target)
    if elsewhere:
        log.debug("not written for a model: %s (%s)", target.resolve(), elsewhere)
        msg = (
            f"{written} was not written: {elsewhere}. You write only in the folder "
            f"{ASSISTANT_FOLDER}/ of the project, such as {ASSISTANT_FOLDER}/report.md; "
            "nothing else in the project folder is yours to write"
        )
        raise ToolError(msg)
    this_name = why_not_under_this_name(workspace, target)
    if this_name:
        log.debug("not written for a model: %s (%s)", target.resolve(), this_name)
        msg = f"{written} was not written: {this_name}. Give the file another name"
        raise ToolError(msg)
    if target.is_dir():
        msg = f"{written} is a folder; name a file to write"
        raise ToolError(msg)
    return target


def _as_counted_from_the_project(context: ToolContext, target: Path) -> str:
    """Write the path of a file in the assistant's folder as it is counted from the project folder.

    ``assistant/notes/report.md``, however the model wrote it: with
    ``<workspace>`` in front, as a full path, or with ``..`` in it.
    """

    inside = target.resolve().relative_to(assistant_folder(context.workspace))
    return f"{ASSISTANT_FOLDER}/{inside.as_posix()}"


def _size_in_words(content: str, number_of_bytes: int) -> str:
    """Write how large a file is: ``120 lines, 14 KB``; ``1 line, 312 bytes``."""

    lines = len(content.splitlines())
    in_lines = "1 line" if lines == 1 else f"{lines:,} lines"
    if number_of_bytes < 1024:
        in_bytes = "1 byte" if number_of_bytes == 1 else f"{number_of_bytes} bytes"
    else:
        in_bytes = f"{number_of_bytes / 1024:.0f} KB"
    return f"{in_lines}, {in_bytes}"


TOOLS = [
    Tool(
        name="write_file",
        group="files",
        # A file in the assistant's own folder is working material, as a
        # block is: nothing of the user's is changed.
        effect="write",
        description=(
            f"Write a text file into the folder {ASSISTANT_FOLDER}/ of the project, which is "
            "yours to write in: a report, a note, a small table. Give its path, counted "
            f"from the project folder, such as {ASSISTANT_FOLDER}/report.md, and the whole "
            "text. Use it for a new file, or to write a file again whole. Folders that are "
            "missing are made. A file that is there is replaced; its earlier content is "
            f"kept, and you are told where. Nothing outside {ASSISTANT_FOLDER}/ can be "
            "written: the user's own files are never changed, and an ontology is changed "
            f"by a proposal. Only text, at most {MOST_CHARACTERS:,} characters. A file "
            "whose name ends in .json, .ttl, .nt, .owl, .rdf, .jsonld, .csv or .tsv must "
            "have that form, or nothing is written and you are told what is wrong. Do not "
            "type a long table of pairs: export_alignment writes one from the records."
        ),
        parameters=WriteFileArguments,
        handler=write_file,
    ),
]
