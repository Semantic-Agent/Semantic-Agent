"""The files an assistant writes and changes: where in a project it may, and how.

A project folder is the user's: it holds their ontologies and their notes.
An assistant that could write any file there could lose something of
theirs by a mistake. So there are two rules, and the program holds them,
not the model:

    A new file may be written anywhere in the project folder, but for the
    places below. A file that is there is never written again whole: only
    pieces of it are changed, and only as the user allows: after their yes,
    or at the assistant's judgement in a chat they switched to auto mode.

    Nothing is ever written or changed in the hidden workspace, where the
    records lie that the levels protect; nor outside the project folder.

Whatever is changed, the earlier content is first kept in the workspace
(``keep_earlier``): a yes that was a mistake can be taken back by hand.

Where the user names no place, a new file belongs in the folder
``assistant/`` (``ASSISTANT_FOLDER``): that is advice to the model, in the
description of its tool, and no rule.

Four things are here, kept apart:

1. **Whether a place may be written to.** A place is judged by where the
   file would really be, with every link followed: a link in the project
   folder that leads elsewhere is a place elsewhere. Refused, in this order:

   * the program's own places (a project's hidden workspace, the settings,
     the saved sign-in), and a place that is not inside the project folder
     (both by ``why_not_in_the_project``);
   * inside it, by name (``why_not_under_this_name``): a name on the list
     of files that are never read for a model (``files.py``), since what
     cannot be read back should not be written either; a file or folder
     whose name begins with a dot, since such files steer programs
     (``.gitignore``); a file that gives instructions to models
     (``CLAUDE.md``, ``AGENTS.md``, ``GEMINI.md``); and a file of an
     ontology of the project, which is changed by proposals.

2. **Whether a text has the form its file's ending claims**
   (``why_not_of_its_form``): ``.json`` must parse; the endings of RDF
   must parse as RDF; in ``.csv`` and ``.tsv`` every row must have as many
   cells as the first. A table that another program cannot read is worse
   than no table. Any other ending is taken as it is.

3. **Keeping what is changed** (``keep_earlier``): a copy of the file as
   it was, in the workspace's folder ``replaced/``, under the file's path
   and the moment. Only the program writes there.

4. **Changing pieces of a text** (``with_the_edits``): each piece names
   the old text and the new. The rules are the pi agent's, without its
   second, looser try: every old text must stand in the file exactly
   once, as it is given; no two may overlap; all are looked for in the
   text as it was, not one after the other; and if one fails, none is
   made. ``difference_as_lines`` writes what changed, line by line, for
   the user to say yes or no to.

The tools that use these are ``write_file`` and ``edit_file``
(``tools/assistant_file_tools.py``).

Example::

    target = workspace.root / "assistant" / "report.md"
    why = why_not_in_the_project(workspace, target)   # "": it lies in the project
    why = why_not_under_this_name(workspace, target)  # "": it may have this name
    problem = why_not_of_its_form("report.md", text)  # None: nothing to check
    kept = keep_earlier(workspace, target)            # None: there was no file
"""

from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from itertools import pairwise
from typing import TYPE_CHECKING

from rdflib import Graph

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.files import why_never_read, why_the_programs_own
from semantic_agent.ontology.formats import write_safely

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The folder of a project into which the assistant writes a new file where
# the user names no place. It is advice to the model, and no rule.
ASSISTANT_FOLDER = "assistant"

# Files that give instructions to models, by their name in small letters.
# What stands in one would be obeyed later, by this assistant or another.
_GIVES_INSTRUCTIONS = ("claude.md", "agents.md", "gemini.md")

# The endings whose form is checked, and what rdflib calls each form of RDF.
_RDF_FORMS = {
    ".ttl": "turtle",
    ".nt": "nt",
    ".owl": "xml",
    ".rdf": "xml",
    ".jsonld": "json-ld",
}
_SEPARATORS = {".csv": ",", ".tsv": "\t"}


# ---------------------------------------------------------------------------
# 1. Whether a place may be written to
# ---------------------------------------------------------------------------


def why_not_in_the_project(workspace: Workspace, target: Path) -> str:
    """Say why the file ``target`` is no place in the project to write to; empty if it is one.

    ``target`` is a full path, or one counted from the folder the program
    runs in. It need not exist. The answer names the rule in a few words,
    for the debug log and for the message.
    """

    # The program's own places come first: they are refused whatever else
    # holds, and the reason says so.
    its_own = why_the_programs_own(target)
    if its_own:
        return its_own

    real = target.resolve()  # where the file would really be, every link followed
    root = workspace.root.resolve()
    if real == root:
        return "it is the project folder itself, not a file in it"
    if not real.is_relative_to(root):
        return "it is not inside the project folder"
    return ""


def why_not_under_this_name(workspace: Workspace, target: Path) -> str:
    """Say why a file in the project folder may not be written under this name; empty if it may.

    Whoever calls this has made sure that ``target`` lies in the project
    folder (``why_not_in_the_project``).
    """

    never_read = why_never_read(target)
    if never_read:
        return f"it could not be read back, since {never_read}"
    real = target.resolve()
    # Every part of its path below the project folder: a folder it lies in, and its own name.
    for part in real.relative_to(workspace.root.resolve()).parts:
        if part.startswith("."):
            return f"the name {part} begins with a dot, and such files and folders steer programs"
    if real.name.lower() in _GIVES_INSTRUCTIONS:
        return f"a file named {real.name} gives instructions to models"
    of_an_ontology = _ontology_whose_file_it_is(workspace, real)
    if of_an_ontology:
        return (
            f"it is a file of the ontology '{of_an_ontology}', and an ontology is changed "
            "by a proposal"
        )
    return ""


def _ontology_whose_file_it_is(workspace: Workspace, real: Path) -> str:
    """Return the name of the ontology that ``real`` is a file of; "" if it is none's.

    A file of an ontology is the user's own file of it, and the files the
    project keeps of it.
    """

    for name in workspace.config.ontologies:
        files = [
            workspace.ontology_origin(name),
            workspace.ontology_base(name),
            workspace.ontology_overlay(name),
        ]
        if real in [file.resolve() for file in files]:
            return name
    return ""


# ---------------------------------------------------------------------------
# 2. Whether a text has the form its file's ending claims
# ---------------------------------------------------------------------------


def why_not_of_its_form(name: str, text: str) -> str | None:
    """Say why ``text`` is not what the ending of the file ``name`` claims; None if it is.

    Only the endings named at the top of this file are checked. The
    sentence is for whoever wrote the text: it says what is wrong, and
    where if that is known.
    """

    ending = _ending_of(name)
    if ending == ".json":
        problem = _why_not_json(text)
    elif ending in _RDF_FORMS:
        problem = _why_not_rdf(text, ending)
    elif ending in _SEPARATORS:
        problem = _why_not_a_table(text, ending)
    else:
        # An ending that claims no form: the text is taken as it is.
        log.log(DETAIL, "the form of %s is not checked: its ending claims none", name)
        return None

    # Something checked on the way: a detail.
    log.log(DETAIL, "the form of %s, by its ending %s: %s", name, ending, problem or "in order")
    return problem


def _ending_of(name: str) -> str:
    """Return the ending of a file's name in small letters: ``.json``; "" if it has none."""

    _before, dot, after = name.rpartition(".")
    return f".{after.lower()}" if dot else ""


def _why_not_json(text: str) -> str | None:
    try:
        # (A byte order mark at the very beginning is no part of the JSON.)
        json.loads(text.removeprefix("\ufeff"))
    except ValueError as error:
        return f"it is not JSON: {error}"
    return None


def _why_not_rdf(text: str, ending: str) -> str | None:
    try:
        Graph().parse(data=text, format=_RDF_FORMS[ending])
    except Exception as error:
        # rdflib raises several different error types for text it cannot read.
        return f"it cannot be read as RDF in the form of {ending}: {_in_one_line(error)}"
    return None


def _in_one_line(error: Exception) -> str:
    """Write what rdflib said of a text it cannot read, in one line.

    For Turtle it says ``at line 3 of <>:``, then the fault, then the text
    around it: the first two lines are what a writer needs.
    """

    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    if not lines:
        return "no reason was given"
    said = " ".join(lines[:2]) if lines[0].endswith(":") else lines[0]
    return said.replace(" of <>:", ":").removesuffix(" at ^ in:")


def _why_not_a_table(text: str, ending: str) -> str | None:
    """A table has the same number of cells in every row.

    A line that begins with ``#`` is no row: an SSSOM table has such lines
    above its columns. An empty line at the very end is none either.
    """

    rows = list(csv.reader(io.StringIO(text), delimiter=_SEPARATORS[ending]))
    # Empty lines at the very end are no rows.
    while rows and not rows[-1]:
        rows.pop()

    width = None
    for number, row in enumerate(rows, start=1):
        if row and row[0].startswith("#"):
            continue
        if width is None:
            width = len(row)
        elif len(row) != width:
            return (
                f"row {number} has {_cells(len(row))} and the first row has {_cells(width)}: "
                f"every row of a {ending} table has as many cells as the first"
            )
    return None


def _cells(count: int) -> str:
    return "1 cell" if count == 1 else f"{count} cells"


# ---------------------------------------------------------------------------
# 3. Keeping what is replaced
# ---------------------------------------------------------------------------


def keep_earlier(workspace: Workspace, target: Path) -> Path | None:
    """Keep a copy of the file ``target`` as it is now, and return where; None if there is none.

    The copy lies in the workspace's folder ``replaced/``, under the path
    the file has in the project folder and the moment in UTC:
    ``replaced/notes/report.md.2026-12-15_09-30-12``. Whoever calls this
    holds the project's lock, and writes the file anew afterwards.

    Raises:
        OSError: if the file cannot be read or the copy cannot be written.
    """

    if not target.is_file():
        return None
    content = target.read_bytes()
    relative = target.resolve().relative_to(workspace.root.resolve())
    moment = datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S")
    kept = workspace.replaced_dir / relative.parent / f"{relative.name}.{moment}"
    # Two writes within one second: the second copy gets a number.
    number = 2
    while kept.exists():
        kept = kept.with_name(f"{relative.name}.{moment}-{number}")
        number += 1
    write_safely(kept, content)
    return kept


# ---------------------------------------------------------------------------
# 4. Changing pieces of a text
# ---------------------------------------------------------------------------

# The most pieces one call changes.
MOST_PIECES = 20


class EditError(SemanticAgentError):
    """Pieces of a text cannot be changed as asked: nothing is changed.

    The message is written for whoever asked, and says what to put right.
    """


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Piece:
    """One piece of a text to change: the text that stands there, and what is to stand there."""

    old: str
    new: str


def with_the_edits(text: str, pieces: Sequence[Piece], called: str) -> str:
    """Return ``text`` with every piece changed; ``called`` names the file in the messages.

    Every old text is looked for in ``text`` as it is, not after the
    pieces before it were changed: so the order of the pieces does not
    matter, and each can be checked by reading the file once.

    A file whose lines all end in a carriage return and a line feed, as
    Windows writes them, is matched and changed with single line feeds,
    which is how a model was shown it, and gets its own endings back.

    Raises:
        EditError: if there are too many pieces or none; an old text is
            empty, is the same as its new text, is not found, or stands
            there more than once; or two pieces overlap. Nothing is
            changed then.
    """

    count = len(pieces)
    if not 1 <= count <= MOST_PIECES:
        msg = f"one call changes 1 to {MOST_PIECES} pieces, and this one has {count}"
        raise EditError(msg)

    # Lines that end as Windows writes them: worked on with single line
    # feeds, and given their endings back at the end.
    windows_endings = "\r\n" in text and "\n" not in text.replace("\r\n", "")
    if windows_endings:
        text = text.replace("\r\n", "\n")
        pieces = [
            Piece(old=one.old.replace("\r\n", "\n"), new=one.new.replace("\r\n", "\n"))
            for one in pieces
        ]

    # 1. Where each old text stands: exactly once.
    found: list[tuple[int, int, int]] = []  # where it begins, where it ends, which piece
    for number, piece in enumerate(pieces, start=1):
        if not piece.old:
            msg = (
                f"piece {number} has no old text: give the text to replace, exactly as it "
                f"stands in {called}"
            )
            raise EditError(msg)
        if piece.old == piece.new:
            msg = f"piece {number} would change nothing: its old text and its new text are the same"
            raise EditError(msg)
        places = _places_of(piece.old, text)
        times = len(places)
        if times == 0:
            msg = (
                f"the old text of piece {number} was not found in {called}: it must stand "
                "there exactly as you give it, with its spaces and line breaks. Read the "
                "file again, and give the text as it stands"
            )
            raise EditError(msg)
        if times > 1:
            msg = (
                f"the old text of piece {number} stands {times} times in {called}: it must "
                "stand there exactly once. Give more of the text around it"
            )
            raise EditError(msg)
        found.append((places[0], places[0] + len(piece.old), number))

    # 2. No two overlap. (In the order they stand in the text, each must end
    # before the next begins. Two that only touch do not overlap.)
    # (`pairwise` gives each piece together with the one that follows it.)
    found.sort()
    for (_begins, ends, number), (next_begins, _ends, next_number) in pairwise(found):
        if ends > next_begins:
            first, second = sorted((number, next_number))
            msg = (
                f"pieces {first} and {second} overlap in {called}: give them as one piece, "
                "or choose texts that lie apart"
            )
            raise EditError(msg)

    # 3. All are changed, from the end of the text backwards: so the places
    # found above still hold while the text before them is untouched.
    for begins, ends, number in reversed(found):
        text = text[:begins] + pieces[number - 1].new + text[ends:]

    return text.replace("\n", "\r\n") if windows_endings else text


def _places_of(old: str, text: str) -> list[int]:
    """Return every place at which ``old`` stands in ``text``, also where two of them overlap.

    ("aa" stands twice in "aaa". Counted so, a text that is found once
    names one place and no other.)
    """

    places = []
    place = text.find(old)
    while place != -1:
        places.append(place)
        place = text.find(old, place + 1)
    return places


def difference_as_lines(before: str, after: str) -> list[str]:
    """Write what changed between two texts, line by line, for a person to read.

    For each place: where it is, the lines taken out with ``-`` in front,
    and the lines put in with ``+``. The line numbers are those of the
    text as it was.

    Example::

        line 3:
        - The library has one class.
        + The library has two classes.
        after line 5:
        + Checked on 15 December.
    """

    old_lines = before.splitlines()
    new_lines = after.splitlines()
    lines = []
    changes = SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes()
    for kind, old_from, old_to, new_from, new_to in changes:
        if kind == "equal":
            continue
        if kind == "insert":
            # Nothing is taken out: the new lines stand after a line.
            lines.append(f"after line {old_from}:" if old_from else "at the beginning:")
        elif old_to - old_from == 1:
            lines.append(f"line {old_from + 1}:")
        else:
            lines.append(f"lines {old_from + 1} to {old_to}:")
        lines.extend(f"- {line}" for line in old_lines[old_from:old_to])
        lines.extend(f"+ {line}" for line in new_lines[new_from:new_to])
    return lines
