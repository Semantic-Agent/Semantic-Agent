"""The files an assistant writes: one folder of its own, and what may be written there.

A project folder is the user's: it holds their ontologies and their notes.
An assistant that could write any file there could lose something of
theirs by a mistake. So there is one rule, and the program holds it, not
the model:

    The assistant writes only in one folder of the project, which is its
    own: ``assistant/``. Nothing else in the project folder is ever
    written or changed by it.

In that folder it may make a file and write one again whole. Whatever it
replaces, the earlier content is first kept in the workspace
(``keep_earlier``), so that a file the user corrected by hand in that
folder is not lost.

Three things are here, kept apart:

1. **Whether a place may be written to.** A place is judged by where the
   file would really be, with every link followed: a link in the
   assistant's folder that leads elsewhere is a place elsewhere. Refused,
   in this order:

   * the program's own places (a project's hidden workspace, the settings,
     the saved sign-in): they hold the records that the levels protect;
   * a place that is not inside the assistant's folder
     (both by ``why_not_in_the_folder``);
   * inside it, by name (``why_not_under_this_name``): a name on the list
     of files that are never read for a model (``files.py``), since what
     cannot be read back should not be written either; a file that gives
     instructions to other programs (``CLAUDE.md``, ``AGENTS.md``,
     ``GEMINI.md``); and a file of an ontology of the project, which is
     changed by proposals.

2. **Whether a text has the form its file's ending claims**
   (``why_not_of_its_form``): ``.json`` must parse; the endings of RDF
   must parse as RDF; in ``.csv`` and ``.tsv`` every row must have as many
   cells as the first. A table that another program cannot read is worse
   than no table. Any other ending is taken as it is.

3. **Keeping what is replaced** (``keep_earlier``): a copy of the file as
   it was, in the workspace's folder ``replaced/``, under the file's path
   and the moment. Only the program writes there.

The tool that uses these is ``write_file`` (``tools/file_tools.py``).

Example::

    target = workspace.root / "assistant" / "report.md"
    why = why_not_in_the_folder(workspace, target)  # "": it lies in the folder
    why = why_not_under_this_name(workspace, target)  # "": it may have this name
    problem = why_not_of_its_form("report.md", text)  # None: nothing to check
    kept = keep_earlier(workspace, target)          # None: there was no file
"""

from __future__ import annotations

import csv
import io
import json
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from rdflib import Graph

from semantic_agent.debug import DETAIL
from semantic_agent.files import why_never_read, why_the_programs_own
from semantic_agent.ontology.formats import write_safely

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The folder of a project that is the assistant's own. (Your decision of 15
# December 2026: its name says whose it is, which is the rule.)
ASSISTANT_FOLDER = "assistant"

# Files that give instructions to other programs, by their name in small
# letters. What stands in one would be obeyed later by another model.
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


def assistant_folder(workspace: Workspace) -> Path:
    """Return the assistant's own folder of a project, as it really is. It may not exist yet.

    It is the folder of that name in the project folder itself. If the
    project folder holds a link of that name which leads elsewhere, this is
    still the place the link stands at, and not where it leads: what lies
    behind such a link is not inside this folder (see ``why_not_written``).
    """

    return workspace.root.resolve() / ASSISTANT_FOLDER


def why_not_in_the_folder(workspace: Workspace, target: Path) -> str:
    """Say why the file ``target`` does not lie in the assistant's folder; empty if it does.

    ``target`` is a full path, or one counted from the folder the program
    runs in. It need not exist. The answer names the rule in a few words,
    for the debug log and for the message.
    """

    # The program's own places come first: they are refused whatever the
    # folder is, and the reason says so.
    its_own = why_the_programs_own(target)
    if its_own:
        return its_own

    real = target.resolve()  # where the file would really be, every link followed
    folder = assistant_folder(workspace)
    if real == folder:
        return "it is the assistant's folder itself, not a file in it"
    if not real.is_relative_to(folder):
        return f"it is not inside the folder {ASSISTANT_FOLDER}/ of the project"
    return ""


def why_not_under_this_name(workspace: Workspace, target: Path) -> str:
    """Say why a file in the assistant's folder may not have this name; empty if it may.

    Whoever calls this has made sure that ``target`` lies in the folder
    (``why_not_in_the_folder``).
    """

    never_read = why_never_read(target)
    if never_read:
        return f"it could not be read back, since {never_read}"
    real = target.resolve()
    if real.name.lower() in _GIVES_INSTRUCTIONS:
        return f"a file named {real.name} gives instructions to other programs"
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
    project keeps of it. (A user may keep an ontology's file anywhere in
    the project folder, also in the assistant's folder.)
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
        json.loads(text)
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

    width = None
    reader = csv.reader(io.StringIO(text), delimiter=_SEPARATORS[ending])
    for number, row in enumerate(reader, start=1):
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
    ``replaced/assistant/report.md.2026-12-15_09-30-12``. Whoever calls
    this holds the project's lock, and writes the file anew afterwards.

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
