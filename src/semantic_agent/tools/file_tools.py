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

What is read is what ``/file`` takes in a chat: text in UTF-8 of at most
200,000 characters (``text_of`` in ``files.py``). The answer is given to
the model whole: the usual cut of a tool's answer does not hold here,
because half a file is of no use.

Neither tool has a terminal command: at the terminal a person reads a file
with their own programs, and in a chat they attach one with ``/file``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.files import (
    MOST_CHARACTERS,
    holds_a_private_key,
    is_an_ordinary_file,
    never_read_for_a_model,
    text_of,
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


def _never_read(written: str) -> ToolError:
    """Return the error for a file that is on the list of files that are never read."""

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
    if never_read_for_a_model(file):
        raise _never_read(written)

    real = file.resolve()  # every link followed, ".." taken out
    if not real.exists():
        msg = f"there is no file {written}"
        raise ToolError(msg)
    if real.is_dir():
        msg = f"{written} is a folder; name a file to read"
        raise ToolError(msg)
    # A device, a pipe or a socket: reading one may never end.
    if not is_an_ordinary_file(real):
        raise _never_read(written)

    inside = real.is_relative_to(context.workspace.root.resolve())
    return _Found(written=written, name=file.name, real=real, inside=inside)


def _text(found: _Found) -> str:
    """Read the text of a file that was found, and look at what it holds.

    Raises:
        FileError: if the file is not text in UTF-8, or is too long.
        ToolError: if it holds a private key.
    """

    text = text_of(found.real, done="read", called=found.written)
    if holds_a_private_key(text):
        raise _never_read(found.written)
    return text


def _framed(found: _Found, text: str) -> str:
    """Return a file's text between two lines that say which file it is.

    The same frame as that of a file the person attached with ``/file``
    (``ChatSession.attach_file``). Only the file's name is given, not
    where it is on this machine.
    """

    # A line break is added only if the file ends without one, so that the
    # line about the file's end stands on its own.
    ends_its_last_line = text.endswith("\n") or not text
    line_break = "" if ends_its_last_line else "\n"
    return (
        f"[The file '{found.name}'. Its content:]\n"
        f"{text}{line_break}[End of the file '{found.name}'.]"
    )


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------


class ReadFileArguments(Arguments):
    file: str = Field(
        description="The path of the file, counted from the project folder, such as notes/loans.md."
    )


def read_file(context: ToolContext, arguments: ReadFileArguments) -> str:
    """Return the text of a file that lies inside the project folder.

    Raises:
        ToolError, FileError: if the file is never read, is not there, lies
            outside the project, is not text, or is too long.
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
    return _framed(found, _text(found))


# ---------------------------------------------------------------------------
# read_outside_file
# ---------------------------------------------------------------------------


class ReadOutsideFileArguments(Arguments):
    file: str = Field(
        description=(
            "The full path of the file, or one that begins with ~ for the user's home folder."
        )
    )


def _outside(context: ToolContext, arguments: ReadOutsideFileArguments) -> tuple[_Found, str]:
    """Find the file outside the project that is asked for, and read it.

    Everything that makes the reading impossible is looked for here, so
    that it is found before the user is asked.

    Raises:
        ToolError, FileError: if the file is never read, is not there, lies
            inside the project, is not text, or is too long.
    """

    found = _find(context, arguments.file)
    if found.inside:
        msg = f"{arguments.file} is inside the project: read it with read_file, which asks nobody"
        raise ToolError(msg)
    return found, _text(found)


def read_outside_file(context: ToolContext, arguments: ReadOutsideFileArguments) -> str:
    """Return the text of a file that lies outside the project folder.

    For a model this runs only after the user's yes (see ``_to_read``).
    """

    found, text = _outside(context, arguments)
    return _framed(found, text)


def _to_read(context: ToolContext, arguments: ReadOutsideFileArguments) -> Question:
    """Say which file would be read, as a question for the user.

    The user is shown the file with its full path, as it really is, and
    how long it is: the assistant may have named it by a short path or by
    a link, and what it holds goes to the model once they say yes.

    Raises:
        ToolError, FileError: if the file cannot be read. Then the user is
            not asked, and the model reads the error.
    """

    found, text = _outside(context, arguments)
    not_read = f"the file '{found.name}' was not read."
    return Question(
        shown="",  # there is nothing to read first: the question says it all
        line=(
            f"The assistant asks to read the file {found.real} ({len(text)} characters). "
            "Its content goes to the model."
        ),
        not_done=not_read,
        undecided=not_read,
    )


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

# What both descriptions say about the files that can be read.
_WHAT_IS_READ = (
    f"Only text of at most {MOST_CHARACTERS:,} characters is read. Files that may hold a "
    "key or a password are never read."
)

TOOLS = [
    Tool(
        name="read_file",
        group="files",
        effect="read",
        description=(
            "Read a text file that lies in the project folder, such as notes or a "
            "document beside the ontologies, and get its content whole. Give its path, "
            f"counted from the project folder. {_WHAT_IS_READ} Neither are the tool's own "
            "records in .semantic-space: you have other tools for what they hold. Do not "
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
            "and it is read only if they say yes. Give its full path, or one that begins "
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
