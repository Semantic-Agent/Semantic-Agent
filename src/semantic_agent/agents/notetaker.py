"""The notes of a run: two files that a run of the large matcher keeps while it works.

Matching two large ontologies takes hours. Two files say what is going on,
and what was done when it is over. They lie in the project folder, where the
user can open them, in a folder named after the run::

    matching/r-3f9a1c0b72/
        notes.md          what the agent writes: its plan, what it learned, its doubts
        considered.tsv    what the program writes: what became of every class and property

**Who writes what.** The agent has the tool ``add_note``, which adds a
paragraph at the end of ``notes.md`` and can do nothing else: it names no
file, and cannot change or take away what stands there. The table is the
program's. It knows what became of each thing from its own records
(``alignments/missing.py``), so nobody has to remember to write it down.

**Only this run, and only these files.** A ``NoteTaker`` belongs to one run
and is made when the run begins (``run_agent`` in ``loop.py``), for an agent
that takes notes (``Agent.takes_notes``). It makes both files anew. If there
is a file of that name already, whoever made it, it is left alone, and the
new one gets another name: ``notes-2026-12-16.md``, then
``notes-2026-12-16-2.md``. That holds while the run goes on, too: a table
that somebody put there, or changed, is not written over. And the place is
looked at before every write, so that nothing is written outside the project
folder or into the hidden workspace, also if a folder on the way becomes a
link. When the run has ended, the files are files like any other: the user's
to keep, change or delete, and an assistant changes them only as it may
change any file (``edit_file``, after the user's yes).

**Trouble with a file does not end a run.** Only where the notes cannot be
begun at all is the run not started, before anything is asked of a model.

**The record.** Which files the large matcher has made is written down in
the workspace, in ``large-matcher-files.json``: each file, its run, the
alignment it is about, and when. It is written as soon as there is an alignment,
so that it holds also for a run that is killed. A later run that goes on with
the alignment finds the notes of the earlier one by it (``notes_about``).
"""

from __future__ import annotations

import csv
import io
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semantic_agent.alignments import AlignmentStore
from semantic_agent.alignments.missing import candidates_for, turned_round, what_became_of
from semantic_agent.alignments.model import SIGN_OF
from semantic_agent.alignments.parts import parts_of
from semantic_agent.assistant_files import why_not_in_the_project, why_not_under_this_name
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.ontology.index import score_as_text
from semantic_agent.ontology.names import name_in
from semantic_agent.settings import describe_problems

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

    from semantic_agent.alignments import Alignment
    from semantic_agent.alignments.missing import WhatBecame
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The folder in the project that holds a folder for each run.
MATCHING_FOLDER = "matching"

# The record of the files, in the hidden workspace.
RECORD_FILE = "large-matcher-files.json"

# How much of earlier notes a later run is given, in characters.
_MOST_OF_EARLIER_NOTES = 20_000

# How many candidates of a thing the table names.
_CANDIDATES_IN_THE_TABLE = 3

# The tools after which something may have become of a thing. When one was
# called, the table is written again.
_CHANGE_THE_TABLE = frozenset(
    {
        "match_ontologies",
        "judge_candidates",
        "judge_pairs",
        "save_alignment",
        "add_pairs",
        "remove_pairs",
    }
)


class NotesError(SemanticAgentError):
    """The files of a run's notes cannot be written, or their record cannot be read."""


# ---------------------------------------------------------------------------
# The record of the files
# ---------------------------------------------------------------------------


class NotesFile(BaseModel):
    """One file that a run of the large matcher made."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str  # counted from the project folder, such as "matching/r-3f9a1c0b72/notes.md"
    agent: str  # whose file it is
    run: str  # the run that made it
    alignment: str = ""  # the alignment it is about; empty while there is none
    made_at: datetime


class _Record(BaseModel):
    """The whole of ``large-matcher-files.json``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    files: tuple[NotesFile, ...] = Field(default_factory=tuple)


def recorded_files(workspace: Workspace) -> tuple[NotesFile, ...]:
    """Return the files that runs of the large matcher made in this project, the oldest first.

    Raises:
        NotesError: if the record is there and cannot be read.
    """

    path = workspace.space / RECORD_FILE
    try:
        return _Record.model_validate_json(read_text_file(path, NotesError)).files
    except FileNotFoundError:
        return ()
    except ValidationError as error:
        msg = f"{path} is not a record of files as this version writes it:\n"
        raise NotesError(msg + describe_problems(error)) from error


def _record(workspace: Workspace, files: list[NotesFile]) -> None:
    """Write files into the record; what it said of one of them before is replaced."""

    with project_lock(workspace.space):
        names = {one.file for one in files}
        others = [one for one in recorded_files(workspace) if one.file not in names]
        text = _Record(files=(*others, *files)).model_dump_json(indent=2) + "\n"
        path = workspace.space / RECORD_FILE
        try:
            write_safely(path, text.encode("utf-8"))
        except OSError as error:
            msg = f"cannot write {path}: {error.strerror or error}"
            raise NotesError(msg) from error


def notes_about(workspace: Workspace, alignment_id: str) -> str:
    """Return what earlier runs noted about an alignment, the latest run first; "" if nothing.

    The files are the user's by now: one that was moved or deleted is
    passed over, and one that was changed is given as it is.
    """

    texts = []
    for one in reversed(recorded_files(workspace)):
        path = workspace.root / one.file
        if one.alignment != alignment_id or path.suffix != ".md" or path.is_symlink():
            continue
        try:
            texts.append(f"{one.file}:\n{read_text_file(path, NotesError).strip()}")
        except (FileNotFoundError, NotesError) as error:
            log.debug("the notes %s are passed over: %s", one.file, error)
    text = "\n\n".join(texts)
    if len(text) > _MOST_OF_EARLIER_NOTES:
        text = text[:_MOST_OF_EARLIER_NOTES] + "\n(The notes go on; they are cut here.)"
    return text


# ---------------------------------------------------------------------------
# The notes of one run
# ---------------------------------------------------------------------------


class NoteTaker:
    """Keeps the two files of one run. See the top of this file."""

    def __init__(
        self,
        workspace: Workspace,
        *,
        agent: str,
        run: str,
        caller: str,
        goal: str,
        goes_on_with: frozenset[str],
    ) -> None:
        """Make the file for the notes, with the task at its top.

        Raises:
            NotesError: if it cannot be made there. The message says what to
                do; nothing was made then, in the project or elsewhere.
        """

        self.workspace = workspace
        self.agent = agent
        self.run = run
        self.caller = caller
        self.goes_on_with = goes_on_with
        self.begun = datetime.now().astimezone()
        self.ended = False
        # The two ontologies, once a tool has named them, and the alignment
        # that was worked on last.
        self._pair: tuple[str, str] | None = None
        self._worked_on = ""
        self._folder = workspace.root / MATCHING_FOLDER / run
        self._files: dict[str, Path] = {}  # "notes" and "considered"
        # What the table was like when this run wrote it last (see ``_mark_of``).
        self._mark: tuple[int, int, int] | None = None
        # The alignments that the record names for the files, as last written.
        self._recorded: tuple[str, ...] | None = None

        # The first line of the notes says whose they are. It is also how the
        # file is known again (see ``_is_still_ours``).
        self._first_line = f"# Notes of the {agent}, run {run}"
        task = "\n".join(f"> {line}" for line in goal.splitlines())
        head = f"{self._first_line}\n\nBegun {self.begun:%Y-%m-%d %H:%M}. The task:\n\n{task}\n"
        try:
            self._make("notes", "notes.md", head)
        except NotesError as error:
            msg = f"{error}. Put that right, or run it without notes"
            raise NotesError(
                f"{msg}: --no-notes", for_a_model=f"{msg}: set no_notes to true"
            ) from error

    @property
    def files(self) -> list[str]:
        """The files of this run, counted from the project folder."""

        return [self._shown(path) for path in self._files.values()]

    def _shown(self, path: Path) -> str:
        return path.relative_to(self.workspace.root).as_posix()

    # ----- where the files are, and whose ---------------------------------------------

    def _must_be_a_place_for_it(self, path: Path) -> None:
        """Refuse a place that is not in the project folder, or that the program keeps for itself.

        A folder on the way to it can be a link that leads elsewhere, or
        become one while the run goes on. So this is asked before anything is
        made there, and again before every write.

        Raises:
            NotesError: naming the rule.
        """

        why = why_not_in_the_project(self.workspace, path) or why_not_under_this_name(
            self.workspace, path
        )
        if why:
            log.debug("the notes of run %s are not written to %s: %s", self.run, path, why)
            msg = f"the notes cannot be kept in {self._shown(path)}: {why}"
            raise NotesError(msg)

    def _make(self, which: str, name: str, text: str) -> None:
        """Make one of the files under ``name``, or under another name if that is taken.

        Raises:
            NotesError: if it may not be there, or cannot be written.
        """

        stem, _, ending = name.rpartition(".")
        day = f"{self.begun:%Y-%m-%d}"
        # notes.md, notes-2026-12-16.md, notes-2026-12-16-2.md, ...
        count = 0
        while True:
            count += 1
            more = "" if count == 1 else f"-{day}" if count == 2 else f"-{day}-{count - 1}"
            path = self._folder / f"{stem}{more}.{ending}"
            # First the question, then the folder: nothing is made in a
            # place that is refused.
            self._must_be_a_place_for_it(path)
            try:
                self._folder.mkdir(parents=True, exist_ok=True)
                # "x" makes a new file, and fails if there is one: a file
                # that is there is never touched, also if it came this moment.
                with path.open("x", encoding="utf-8", newline="\n") as file:
                    file.write(text)
                break
            except FileExistsError:
                # (The folder itself can be a file of the user's: then no
                # name would do.)
                if not self._folder.is_dir():
                    msg = f"{self._shown(self._folder)} is there already, and is no folder"
                    raise NotesError(msg) from None
                continue
            except OSError as error:
                msg = f"cannot write {self._shown(path)}: {error.strerror or error}"
                raise NotesError(msg) from error
        self._files[which] = path
        log.debug("run %s keeps its %s in %s", self.run, which, self._shown(path))
        self._recorded = None  # there is a file more to write down
        self._write_the_record()

    def _is_still_ours(self, which: str) -> bool:
        """Say whether a file of this run is still the one it made.

        It may have been moved or deleted while the run went on, and another
        put in its place: that one is not ours to write to. The notes are
        known by their first line, so that the user may write into them too.
        The table is known by being as the run left it, since it is written
        anew each time: whatever was changed in it would be lost.

        Raises:
            NotesError: if its place is now elsewhere than in the project.
        """

        path = self._files.get(which)
        if path is None:
            return False
        self._must_be_a_place_for_it(path)
        if path.is_symlink() or not path.is_file():
            return False
        if which == "considered":
            return _mark_of(path) == self._mark
        try:
            with path.open(encoding="utf-8") as file:
                return file.readline().rstrip("\n") == self._first_line
        except (OSError, UnicodeDecodeError):
            return False

    # ----- the record ----------------------------------------------------------------

    def _write_the_record(self) -> None:
        """Write down the files and the alignments they are about, if that has changed.

        It is done as soon as there is something to say, and not at the end:
        a run can be killed, and the next one is to find its notes.
        """

        about = tuple(one.id for one in self.its_alignments()) or ("",)
        if about == self._recorded:
            return
        _record(
            self.workspace,
            [
                NotesFile(
                    file=file,
                    agent=self.agent,
                    run=self.run,
                    alignment=alignment,
                    made_at=self.begun.astimezone(UTC),
                )
                for file in self.files
                for alignment in about
            ],
        )
        self._recorded = about

    # ----- what is written -----------------------------------------------------------

    def add(self, text: str) -> str:
        """Add a note at the end of the notes, with the time, and return the file's name.

        Raises:
            NotesError: if the run has ended, or the file cannot be written.
        """

        if self.ended:
            msg = "the run has ended, and its notes are closed"
            raise NotesError(msg)
        if not self._is_still_ours("notes"):
            # Somebody moved or deleted it while the run went on.
            self._make("notes", "notes.md", f"{self._first_line}\n")
        path = self._files["notes"]
        try:
            # "a" adds at the end; what stands there stays.
            with path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(f"\n## {datetime.now().astimezone():%H:%M}\n\n{text.strip()}\n")
        except OSError as error:
            msg = f"cannot write {self._shown(path)}: {error.strerror or error}"
            raise NotesError(msg) from error
        log.debug("run %s added a note of %d characters", self.run, len(text.strip()))
        return self._shown(path)

    def after_a_call(self, name: str, arguments: dict[str, Any]) -> None:
        """Bring the table and the record up to date after a call that worked.

        Trouble with a file is written into the debug log and goes no
        further: hours of matching do not end for the sake of a table.
        """

        source, target = arguments.get("source"), arguments.get("target")
        if isinstance(source, str) and isinstance(target, str) and source != target:
            known = self.workspace.config.ontologies
            if source in known and target in known:
                self._pair = (source, target)
        if name not in _CHANGE_THE_TABLE:
            return
        try:
            its_own = self.its_alignments()
            named = arguments.get("alignment")
            if named in [one.id for one in its_own]:
                self._worked_on = str(named)
            elif its_own and name in ("match_ontologies", "save_alignment"):
                self._worked_on = its_own[-1].id  # the one that was made just now
            self._write_the_record()
            self.write_the_table()
        except SemanticAgentError as error:
            log.debug("the table of run %s is not up to date: %s", self.run, error)

    def its_alignments(self) -> list[Alignment]:
        """Return the alignments this run made or goes on with, the latest last.

        A file that cannot be read is passed over: it may be anybody's.
        """

        return [
            one
            for one in AlignmentStore(self.workspace.alignments_dir).all(skip_unreadable=True)
            if one.created_by == self.caller or one.id in self.goes_on_with
        ]

    def write_the_table(self) -> None:
        """Write what became of every thing by now into ``considered.tsv``.

        Raises:
            SemanticAgentError: if an ontology cannot be read, or the file
                cannot be written.
        """

        from semantic_agent.agents.judge import JudgmentStore

        alignments = self.its_alignments()
        for one in alignments:
            if one.id == self._worked_on:
                self._pair = (one.source, one.target)
        if self._pair is None:
            return  # no tool has named two ontologies yet
        source, target = self._pair
        became = what_became_of(
            self.workspace.load_snapshot(source).ontology,
            self.workspace.load_snapshot(target).ontology,
            source,
            target,
            # One that was made in the other order counts too.
            [
                one if one.source == source else turned_round(one)
                for one in alignments
                if {one.source, one.target} == {source, target}
            ],
            JudgmentStore(self.workspace.judgments_dir).all(skip_unreadable=True),
        )
        text = _as_a_table(became)
        if not self._is_still_ours("considered"):
            self._make("considered", "considered.tsv", text)
        else:
            path = self._files["considered"]
            try:
                write_safely(path, text.encode("utf-8"))
            except OSError as error:
                msg = f"cannot write {self._shown(path)}: {error.strerror or error}"
                raise NotesError(msg) from error
        self._mark = _mark_of(self._files["considered"])

    def close(self, outcome: str, handed_in: str = "") -> None:
        """End the notes: the last table, how the run ended, and the record.

        ``handed_in`` is the alignment of the run's result, if it has one.
        Each of the three is done whatever became of the others.
        """

        if self.ended:
            return
        about = handed_in or self._worked_on
        kept = f"The pairs are in alignment {about}." if about else "No alignment was kept."
        for what, do_it in (
            ("the table", self.write_the_table),
            ("the last note", lambda: self.add(f"The run ended: {outcome}. {kept}")),
            ("the record", self._write_the_record),
        ):
            try:
                do_it()
            except SemanticAgentError as error:
                log.debug("at the end of run %s, %s was not written: %s", self.run, what, error)
        self.ended = True


def _mark_of(path: Path) -> tuple[int, int, int] | None:
    """Return what tells a file from any other, and from itself after a change.

    None if the file is gone.
    """

    try:
        about = path.stat(follow_symlinks=False)
    except OSError:
        return None
    return about.st_ino, about.st_mtime_ns, about.st_size


def _as_a_table(became: WhatBecame) -> str:
    """Write what became of every thing as a table, a row for each, with tabs between the cells."""

    found = {thing.iri: thing for thing in candidates_for(became).things}
    cells = io.StringIO()
    table = csv.writer(cells, delimiter="\t", lineterminator="\n")
    table.writerow(
        [
            "ontology",
            "part",
            "name",
            "what became of it",
            "relation",
            "partner",
            "confidence",
            "best candidates",
            "IRI",
        ]
    )
    for name, ontology, other, things in (
        (became.small_name, became.small, became.large, became.of_small),
        (became.large_name, became.large, became.small, became.of_large),
    ):
        part_of = {iri: part.number for part in parts_of(ontology) for iri in part.things}
        # A pair is read from the side of the thing that the row is about. Which
        # side that is, the ontology says, and not the IRI: both can have it.
        turned = (ontology is became.small) == became.turned
        for iri, one in things.items():
            relation = partner = confidence = ""
            if one.pair is not None:
                sign = SIGN_OF[one.pair.relation]
                relation = {"<": ">", ">": "<"}.get(sign, sign) if turned else sign
                partner = name_in(other, one.pair.source if turned else one.pair.target)
                confidence = f"{one.pair.confidence:.2f}"
            elif one.chosen:
                # A judgment chose it, and no pair was kept: no relation to give.
                partner = name_in(other, one.chosen)
            # (Only the smaller ontology was asked for its candidates.)
            thing = found.get(iri)
            best = "; ".join(
                f"{score_as_text(c.score)} {name_in(other, c.iri)}"
                for c in (thing.candidates[:_CANDIDATES_IN_THE_TABLE] if thing else ())
            )
            row = [name, part_of[iri], name_in(ontology, iri), one.what, relation, partner]
            table.writerow(
                # A label can hold a line break or a tab, which would spoil the table.
                [" ".join(str(cell).split()) for cell in (*row, confidence, best, iri)]
            )
    return cells.getvalue()
