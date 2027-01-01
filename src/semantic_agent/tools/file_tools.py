"""Tools that read a file of the user's: one for the project folder, one for anywhere else.

A project folder often holds more than ontologies: notes, a specification,
a table. With these tools the assistant can read such a file itself. Two
tools, because a tool has one effect, and its level follows from that
(see ``levels.py``):

* ``read_file``          reads a file inside the project folder. It only
                         looks at what the project already holds: the
                         effect is "read", and it is free in every mode.
* ``read_outside_file``  reads a file anywhere else on this machine. That
                         reaches outside the project: the effect is
                         "outside". For a model it is run only after the
                         user's yes in a chat, and not at all where nobody
                         can be asked.

Whether a file is inside the project is decided by where it really is:
every link is followed first. A link in the project folder that points to
a file elsewhere is a file outside the project.

**Some files are never read**, by either tool, in any mode, whatever the
user would answer: those that may hold a key or a password, and this
program's own files (``files.py`` has the list and says how a file is
looked at). They are refused before any question is put. This does not
rely on the model: it may ask for any path, and the check is made on the
real one.

**A private key is never shown**, in whatever file it stands. The file is
read all the same, with a mark in place of the key
(``without_private_keys`` in ``files.py``).

**A file is read a page at a time**, in the way of the pi agent's reader
(``page_of`` in ``files.py``). A page is whole lines, up to 2,000 lines or
50 KB, whichever comes first, and it is the text as it stands in the file:
no line numbers, nothing around it. If the file goes on, one notice
follows after an empty line, and says where::

    [Showing lines 1-2000 of 8412. Use offset=2001 to continue.]

The model asks for the next page with ``offset``, and may ask for fewer
lines with ``limit``. So a file of any length can be read, and a page costs
about what any tool's answer costs. The tools limit their own answer; the
usual cut of a tool's answer is not laid on top of it (``Tool.whole``).

Only text in UTF-8 is read. A line is never cut: one that is by itself
longer than a page is not given, and the notice says so.

**What goes into the debug log.** A file that is not read, with the rule
that held it back and where the file really is; a file outside the project
that was read after the user's yes; and, at the detailed level, every page
that was read. These lines hold no word of what a file holds. (At the
detailed level the registry writes the answer of every tool in full, as it
always has, and so the page of a file too; the less detailed log never
holds it.)

Neither tool has a terminal command: at the terminal a person reads a file
with their own programs, and in a chat they attach one with ``/file``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.debug import level_for
from semantic_agent.files import (
    KEY_NOT_SHOWN,
    MOST_BYTES,
    MOST_LINES,
    is_an_ordinary_file,
    page_of,
    why_never_read,
)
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

    from semantic_agent.files import Page

# What this file writes into the debug log (see ``debug.py``).
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# What the two tools share
# ---------------------------------------------------------------------------


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class _Found:
    """A file that a tool was asked for, looked at and found fit to be read."""

    written: str  # the path as it was given to the tool
    name: str  # the file's name alone, as it was given: "loans.md"
    real: Path  # where the file really is, with every link followed
    inside: bool  # whether that place is inside the project folder


def _never_read(written: str, real: Path, why: str) -> ToolError:
    """Return the error for a file that is never read, and write down why.

    The model is told that the file is on the list, not which rule put it
    there. The rule goes into the debug log, for the person who wants to
    know what held a file back.
    """

    log.debug("not read for a model: %s (%s)", real, why)
    return ToolError(
        f"{written} is never read: it is on the list of files that may hold a key or a "
        "password. The user can attach it with /file."
    )


def _find(context: ToolContext, written: str) -> _Found:
    """Look at the file that ``written`` names, before anything of it is read.

    The order matters. The list of files that are never read comes first,
    so that a refusal does not tell whether such a file is there.

    Raises:
        ToolError: if the file is never read, is not there, is a folder, or
            is not an ordinary file.
    """

    file = the_file(context, written)
    real = file.resolve()  # every link followed, ".." taken out
    why = why_never_read(file)
    if why:
        raise _never_read(written, real, why)

    if not real.exists():
        msg = f"there is no file {written}"
        raise ToolError(msg)
    if real.is_dir():
        msg = f"{written} is a folder; name a file to read"
        raise ToolError(msg)
    # A device, a pipe or a socket: reading one may never end.
    if not is_an_ordinary_file(real):
        raise _never_read(written, real, "it is not an ordinary file")

    inside = real.is_relative_to(context.workspace.root.resolve())
    return _Found(written=written, name=file.name, real=real, inside=inside)


def _page(found: _Found, offset: int | None, limit: int | None) -> Page:
    """Read a page of a file that was found.

    A private key is no part of the page: a mark stands in its place (see
    ``files.py``).

    Raises:
        FileError: if the file is not text in UTF-8.
        ToolError: if it has no line ``offset``.
    """

    began = monotonic()
    page = page_of(found.real, offset=offset or 1, limit=limit, called=found.written)
    seconds = monotonic() - began
    # A step that only reads is a detail of the log, unless it was slow.
    log.log(
        level_for(seconds),
        "read %s: lines %d to %d of %d, %d of its %d bytes (%.2f s)",
        found.real,
        page.first,
        page.last,
        page.lines,
        len(page.text.encode("utf-8")),
        page.size,
        seconds,
    )
    # A line that is not there. (An empty file has no line 1 either, and is
    # given as what it is: nothing.)
    if page.first > page.lines and page.first > 1:
        msg = f"Offset {page.first} is beyond end of file ({page.lines} lines total)"
        raise ToolError(msg)
    return page


def _note_keys_not_shown(found: _Found, page: Page) -> None:
    """Write into the debug log where a private key of a page is not shown.

    Holding a key back is out of the ordinary, so it is a line of the less
    detailed log: at which line the mark stands, and nothing of the key.

    It is written when a page is given, not when it is read: a page of a
    file outside the project is read once before the user is asked, and
    they may say no.
    """

    for line in page.key_lines:
        log.debug("not shown to a model: a private key at line %d of %s", line, found.real)


def _size(number_of_bytes: int) -> str:
    """Write a size as the notices do: "50KB", "310KB", "1.2MB"."""

    kilobytes = number_of_bytes / 1024
    if kilobytes < 1024:
        return f"{kilobytes:.0f}KB"
    return f"{kilobytes / 1024:.1f}MB"


def _answer(page: Page) -> str:
    """Return a page as the model gets it: the text, and a notice if the file goes on.

    The words of the notices are the pi agent's.
    """

    if page.line_too_long:
        # The first line asked for is by itself longer than a page. A line
        # is never cut, so nothing is given.
        return (
            f"[Line {page.first} is {_size(page.line_too_long)}, exceeds "
            f"{_size(MOST_BYTES)} limit. The user can attach the file with /file.]"
        )

    following = page.last + 1  # the line the next page begins at
    if page.ended_by == "lines":
        notice = (
            f"[Showing lines {page.first}-{page.last} of {page.lines}. "
            f"Use offset={following} to continue.]"
        )
    elif page.ended_by == "bytes":
        notice = (
            f"[Showing lines {page.first}-{page.last} of {page.lines} "
            f"({_size(MOST_BYTES)} limit). Use offset={following} to continue.]"
        )
    elif page.ended_by == "limit":
        notice = (
            f"[{page.lines - page.last} more lines in file. Use offset={following} to continue.]"
        )
    else:
        return page.text  # the page ends with the file
    return f"{page.text}\n\n{notice}"


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------


# What both tools say of the two arguments that choose the lines.
_OFFSET = "The line to begin at, counted from 1. Leave out to begin at the first line."
_LIMIT = (
    f"The most lines to give. Leave out for as many as an answer holds: up to {MOST_LINES:,} "
    f"lines or {MOST_BYTES // 1024} KB."
)


class ReadFileArguments(Arguments):
    file: str = Field(
        description="The path of the file, counted from the project folder, such as notes/loans.md."
    )
    offset: int | None = Field(default=None, ge=1, description=_OFFSET)
    limit: int | None = Field(default=None, ge=1, description=_LIMIT)


def read_file(context: ToolContext, arguments: ReadFileArguments) -> str:
    """Return a page of a file that lies inside the project folder.

    Raises:
        ToolError, FileError: if the file is never read, is not there, lies
            outside the project, is not text, or has no line ``offset``.
    """

    found = _find(context, arguments.file)
    if not found.inside:
        if context.mode == "-p":
            # The -p mode, a specialist's run, the MCP server: the other
            # tool is not run here, so naming it would lead nowhere.
            msg = (
                f"{arguments.file} is outside the project. A file outside it is read only "
                "after the user's yes, and nobody can be asked here."
            )
        else:
            msg = f"{arguments.file} is outside the project; ask the user with read_outside_file"
        raise ToolError(msg)
    page = _page(found, arguments.offset, arguments.limit)
    _note_keys_not_shown(found, page)
    return _answer(page)


# ---------------------------------------------------------------------------
# read_outside_file
# ---------------------------------------------------------------------------


class ReadOutsideFileArguments(Arguments):
    file: str = Field(
        description=(
            "The full path of the file, or one that begins with ~ for the user's home folder."
        )
    )
    offset: int | None = Field(default=None, ge=1, description=_OFFSET)
    limit: int | None = Field(default=None, ge=1, description=_LIMIT)


def _outside(context: ToolContext, arguments: ReadOutsideFileArguments) -> tuple[_Found, Page]:
    """Find the file outside the project that is asked for, and read the page of it.

    Everything that makes the reading impossible is looked for here, so
    that it is found before the user is asked.

    Raises:
        ToolError, FileError: if the file is never read, is not there, lies
            inside the project, is not text, or has no line ``offset``.
    """

    found = _find(context, arguments.file)
    if found.inside:
        msg = f"{arguments.file} is inside the project: read it with read_file, which asks nobody"
        raise ToolError(msg)
    return found, _page(found, arguments.offset, arguments.limit)


def read_outside_file(context: ToolContext, arguments: ReadOutsideFileArguments) -> str:
    """Return a page of a file that lies outside the project folder.

    For a model this runs only after the user's yes (see ``_to_read``): a
    yes holds for this one call, so each page is asked about.
    """

    found, page = _outside(context, arguments)
    # Reaching outside the project is worth a line of the less detailed
    # log. (When a model called, the user has just said yes.)
    log.debug(
        "read %s, a file outside the project: lines %d to %d of %d",
        found.real,
        page.first,
        page.last,
        page.lines,
    )
    _note_keys_not_shown(found, page)
    return _answer(page)


def _to_read(context: ToolContext, arguments: ReadOutsideFileArguments) -> Question:
    """Say which file would be read, as a question for the user.

    The user is shown the file with its full path, as it really is, how
    many lines it has, and from which line it would be read: the assistant
    may have named it by a short path or by a link, and what it holds goes
    to the model once they say yes.

    Raises:
        ToolError, FileError: if the file cannot be read. Then the user is
            not asked, and the model reads the error.
    """

    found, page = _outside(context, arguments)
    # A later page is named by the line it begins at.
    from_line = f" from line {page.first}" if page.first > 1 else ""
    how_long = "1 line" if page.lines == 1 else f"{page.lines} lines"
    not_read = f"the file '{found.name}' was not read."
    return Question(
        shown="",  # there is nothing to read first: the question says it all
        line=(
            f"The assistant asks to read the file {found.real}{from_line} ({how_long}). "
            "Its content goes to the model."
        ),
        not_done=not_read,
        undecided=not_read,
    )


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

# What both descriptions say about the files that can be read, and how.
#
# Its last three sentences tell the model to try, and what it will meet. A
# model is not to judge which files hold a secret: the tools do that. (The
# sentence that stood here, "Files that may hold a key or a password are
# never read", was taken by a model for a rule of its own: it would not
# read a file named project-key.json.)
_WHAT_IS_READ = (
    f"Only text is read. An answer holds up to {MOST_LINES:,} lines or {MOST_BYTES // 1024} KB, "
    "whichever comes first, and says so when the file goes on. Use offset and limit for a "
    "large file; when you need the whole file, continue with offset until it ends. Ask for "
    "the file the user means, whatever its name: do not decide yourself that a file cannot "
    "be read. The tool refuses the few files it never reads, and says so. A private key "
    f"inside a file is not shown: {KEY_NOT_SHOWN} stands in its place, and the rest of the "
    "file is given."
)

TOOLS = [
    Tool(
        name="read_file",
        group="files",
        effect="read",
        description=(
            "Read a text file that lies in the project folder, such as notes or a "
            "document beside the ontologies, and get its text as it stands in the file. "
            f"Give its path, counted from the project folder. {_WHAT_IS_READ} The tool's own "
            "records in .semantic-space are never read: you have other tools for what they "
            "hold. Do not "
            "read an ontology this way: inspect_ontology, search_entities and "
            "describe_entity know what its statements mean. For a file outside the "
            "project folder there is read_outside_file, which asks the user first."
        ),
        parameters=ReadFileArguments,
        handler=read_file,
        whole=True,
    ),
    Tool(
        name="read_outside_file",
        group="files",
        effect="outside",
        description=(
            "Ask to read a text file that lies outside the project folder, anywhere on "
            "this machine. The user is shown the file with its full path and its length, "
            "and it is read only if they say yes; they are asked again for each further "
            "part of it. Give its full path, or one that begins "
            "with ~ for the user's home folder. Use it when the user names such a file or "
            f"wants you to work with it; do not go looking through their disk. {_WHAT_IS_READ} "
            "For a file in the project folder use read_file, which asks nobody."
        ),
        parameters=ReadOutsideFileArguments,
        handler=read_outside_file,
        question=_to_read,
        whole=True,
    ),
]
