"""The state of a project, and the steps that change it.

The state of a project is everything in its workspace ``.semantic-space/``:
the manifest, for each ontology the copy the tool works from and the changes
accepted since, and the records. This module does three things.

**Taking an ontology in.** ``add_ontology`` takes an ontology file of yours
into the project. It copies the file into the workspace (the *base*) and
declares the ontology in the manifest. From then on the tool reads its own
copy: you can edit, move or delete your file, and the project stays as it
was. Your file is only ever read.

**Taking an ontology out again.** ``remove_ontology`` is the other half. It
takes the ontology out of the manifest and of ``state.json``, and moves what
the project kept of it (the base and the accepted changes) aside, into
``.semantic-space/removed/``. Nothing is deleted, and your file is not
touched.

**Keeping a summary that can be checked.** The file ``state.json`` in the
workspace says where each ontology stands::

    {
      "format": 1,
      "ontologies": {
        "crm": {
          "base": "9f2c…",       fingerprint of the file the ontology is read from
          "current": "41ab…",    fingerprint of the ontology as it stands:
                                 that file, the removed list and the overlay
          "changes": 3           how many proposals have been accepted on it
        }
      }
    }

Every step that changes an ontology writes its entry (``record_state``).
The ``base`` of the tool's own copy is written once, when the ontology is
added; accepting a change keeps it as recorded.
Every command works the fingerprints out again when it starts and compares
(``state_problems``). A difference means the files are not as the tool left
them: someone edited one by hand, or a change was interrupted half-way. The
tool then says so before it does anything else, instead of working on a
state nobody intended.

``format`` is the number of the workspace's layout. There is one layout so
far, and no code that brings an older one up to date. This version refuses
a workspace that a newer one has written, instead of damaging it.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.ontology import OntologyError, fingerprint_of, load_graph
from semantic_agent.ontology.formats import read_text_file, write_safely
from semantic_agent.settings import describe_problems
from semantic_agent.workspace import Workspace, WorkspaceConfig

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path


# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The summary file, inside the project workspace.
STATE_FILE = "state.json"

# The number of the workspace's layout that this version of the tool writes.
STATE_FORMAT = 1


class StateError(SemanticAgentError):
    """A step that changes the state of a project could not be carried out."""


class OntologyState(BaseModel):
    """Where one ontology stands. See the top of this file."""

    # `extra="forbid"`: a field we do not know is an error.
    # `frozen=True`: a record cannot be changed after it was made.
    model_config = ConfigDict(extra="forbid", frozen=True)

    base: str  # fingerprint of the file the ontology is read from
    current: str  # fingerprint of that file together with the removed list and the overlay
    changes: int = Field(ge=0)  # how many proposals have been accepted on it


class ProjectState(BaseModel):
    """The whole of ``state.json``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: int = STATE_FORMAT
    ontologies: dict[str, OntologyState] = Field(default_factory=dict)


class _LayoutNumber(BaseModel):
    """Only the layout number of a ``state.json``. Everything else in the file is passed over.

    ``read_state`` reads the number with this class before it checks the
    rest of the file: a newer version of the tool may write fields that
    this one does not know.
    """

    # `extra="ignore"`: a field we do not know is passed over, not an error.
    model_config = ConfigDict(extra="ignore", frozen=True)

    format: int = STATE_FORMAT


def add_ontology(
    workspace: Workspace, file: Path, name: str | None = None
) -> tuple[Workspace, str]:
    """Take the ontology file ``file`` into the project.

    ``name`` is what the ontology is called in the project. Without it, the
    name is made from the file's name: ``Pizza Menu.owl`` becomes
    ``pizza-menu``.

    An ``add`` that stopped before its last step can be run again with the
    same file: the second run finishes the first (see
    ``_stopped_before_the_summary``).

    Returns:
        The workspace, loaded again with the new ontology in it, and the
        ontology's name.

    Raises:
        StateError: if the name is taken or cannot be used, if the folder of
            that name still holds the accepted changes of an earlier
            ontology, or if the manifest cannot be changed or ``state.json``
            cannot be written.
        OntologyError: if the file cannot be read as an ontology.
    """

    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        # Read the manifest again: another program may have changed it since
        # `workspace` was loaded.
        workspace = Workspace.load(workspace.root)

        # Steps 1 to 4 look and write nothing (see ``_what_to_add``).
        planned = _what_to_add(workspace, file, name)
        name = planned.name
        log.debug("taking the file %s into the project as the ontology '%s'", file, name)
        if planned.manifest is None:
            # An earlier 'add' of this file left its copy and its entry
            # in the manifest. Only the last step is missing: do it now.
            log.debug("an earlier 'add' of '%s' stopped before state.json: finishing it", name)
            record_state(workspace, name, changes=0)
            return workspace, name
        document = planned.manifest
        recorded = planned.recorded
        full_path = file.resolve()

        # Step 5: copy your file into the workspace, then write the manifest,
        # then the summary.
        # The copy comes first: a copy without an entry in the manifest is
        # ignored, an entry without its copy would not be.
        # The copy gets the ending of the file that the manifest names,
        # because that is where the tool looks for it afterwards (see
        # `Workspace.ontology_base`). If `file` is a link, that is the file it
        # points to, and the link may have another ending.
        base = workspace.ontology_dir(name) / f"base{full_path.suffix}"
        write_safely(base, file.read_bytes())
        log.log(DETAIL, "copied %s to %s: the tool's own copy", file, base)
        try:
            write_safely(workspace.manifest, document.encode("utf-8"))
            log.log(
                DETAIL,
                "declared '%s' in the manifest %s, with the source %s",
                name,
                workspace.manifest,
                recorded,
            )
        except OSError as error:
            base.unlink(missing_ok=True)  # leave nothing half-done behind
            msg = f"cannot write {workspace.manifest}: {error}"
            raise StateError(msg) from error

        workspace = Workspace.load(workspace.root)
        record_state(workspace, name, changes=0)  # nothing has been accepted on it yet
        return workspace, name


def name_to_add_as(workspace: Workspace, file: Path, name: str | None = None) -> str:
    """Return the name under which ``file`` would be added, and write nothing.

    Everything ``add_ontology`` refuses is refused here in the same words.
    Whoever asks a person first whether to add the file (the tool
    ``add_ontology``) looks here before asking.

    Raises:
        StateError, OntologyError: as ``add_ontology``, for what can be
            known without writing.
    """

    return _what_to_add(Workspace.load(workspace.root), file, name).name


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class _Planned:
    """What an ``add`` would do, found out without writing anything."""

    name: str  # what the ontology is called in the project
    recorded: str  # how the manifest names the user's file
    # The text of the manifest with the ontology declared in it. ``None`` if
    # an earlier ``add`` of this file wrote it already and stopped before its
    # last step: then only that step is left to do.
    manifest: str | None


def _what_to_add(workspace: Workspace, file: Path, name: str | None) -> _Planned:
    """Look at everything an ``add`` depends on, and say what it would do.

    These are steps 1 to 4 of ``add_ontology``. Nothing is written.

    Raises:
        StateError: if the name is taken or cannot be used, or the folder of
            that name still holds the accepted changes of an earlier ontology.
        OntologyError: if the file cannot be read as an ontology.
    """

    # Step 1: the name.
    if name is None:
        name = name_from(file)
    if name in workspace.config.ontologies:
        if _stopped_before_the_summary(workspace, name, file):
            return _Planned(name=name, recorded="", manifest=None)
        # A person chooses a name with an option of the command; a model
        # that uses the tool, with an argument (see errors.py).
        msg = f"the project already has an ontology named '{name}'; choose another name with "
        raise StateError(msg + "--name", for_a_model=msg + "the argument name")

    # Step 2: make sure the file is an ontology we can read, before anything
    # is written. (This raises OntologyError if it is not.)
    load_graph(file)

    # Step 3: how the manifest names your file. A file inside the project
    # folder is named relative to it, so that the project can be moved. A
    # file elsewhere keeps its full path; it only says where the ontology
    # came from, and the tool works from its copy.
    full_path = file.resolve()
    project = workspace.root.resolve()
    if full_path.is_relative_to(project):
        # `as_posix()` writes the path with "/" on every system.
        recorded = full_path.relative_to(project).as_posix()
    else:
        recorded = full_path.as_posix()

    # Step 4: declare the ontology in the manifest, in memory first.
    document = _manifest_with(workspace, name, recorded)

    # A name stands for one ontology. If the folder of this name still
    # holds an overlay or a removed list, an ontology of this name was
    # here before (and left the manifest by 'init --force' or by hand).
    # Its accepted changes would silently become changes of the new one.
    left_over = [
        path.name
        for path in (workspace.ontology_overlay(name), workspace.ontology_removed(name))
        if path.exists()
    ]
    if left_over:
        folder = shown_path(workspace.ontology_dir(name), workspace)
        msg = (
            f"the folder {folder} is left from an earlier ontology named '{name}' "
            f"and holds its accepted changes ({', '.join(left_over)}). "
            "Move the folder away and add the file again, "
            "or choose another name with "
        )
        raise StateError(msg + "--name", for_a_model=msg + "the argument name")

    return _Planned(name=name, recorded=recorded, manifest=document)


def _stopped_before_the_summary(workspace: Workspace, name: str, file: Path) -> bool:
    """Say whether an earlier ``add`` of ``file`` as ``name`` stopped before its last step.

    The last step of ``add_ontology`` writes the ontology's entry in
    ``state.json``. An ``add`` that stopped before it (the disk was full,
    the program was ended) has left the tool's copy and the entry in the
    manifest, and nothing else. This is the case only if all of this holds:

    * the tool has a copy, and it is still exactly ``file``;
    * ``state.json`` has no entry for the ontology;
    * no change has been accepted on it: no overlay and no removed list.

    Raises:
        StateError: if ``state.json`` cannot be read.
        OntologyError: if ``file`` cannot be read.
    """

    base = workspace.ontology_base(name)
    if not base.is_file():
        return False  # only declared in the manifest: no 'add' made a copy
    state = read_state(workspace)
    if state is not None and name in state.ontologies:
        return False  # the 'add' was finished
    if workspace.ontology_overlay(name).exists() or workspace.ontology_removed(name).exists():
        return False  # changes were accepted on it: it is in use
    return fingerprint_of(file) == fingerprint_of(base)


def name_from(file: Path) -> str:
    """Make an ontology name from a file's name: ``Pizza Menu.owl`` gives ``pizza-menu``.

    Raises:
        StateError: if nothing usable is left; the user must then give a name.
    """

    # `stem` is the file name without its ending. Lower-case letters, digits
    # and "_" are kept; everything else becomes "-".
    name = re.sub(r"[^a-z0-9_]+", "-", file.stem.lower()).strip("-")
    if not name:
        msg = f"cannot make a name from '{file.name}'; give one with "
        raise StateError(msg + "--name", for_a_model=msg + "the argument name")
    return name


def _manifest_with(workspace: Workspace, name: str, source: str) -> str:
    """Return the text of the manifest with one more ontology declared in it.

    Everything else in the manifest stays as it is, comments and layout
    included (see ``put_settings`` in ``settings.py`` on the tomlkit library).

    Raises:
        StateError: if the manifest cannot be read, or would not be valid
            with the new entry (for example because of the name).
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    # tomlkit's own types are loose, so the document is treated as `Any`:
    # it behaves like nested dictionaries.
    document: Any
    try:
        # A file that cannot be read, or is not UTF-8, is a StateError.
        document = tomlkit.parse(read_text_file(workspace.manifest, StateError))
    except (FileNotFoundError, TOMLKitError) as error:
        msg = f"cannot read {workspace.manifest}: {error}"
        raise StateError(msg) from error

    if "ontologies" not in document:
        # A "super table" only holds other tables: it gets no line of its own.
        document["ontologies"] = tomlkit.table(is_super_table=True)
    entry = tomlkit.table()
    entry["source"] = source
    document["ontologies"][name] = entry

    try:
        # (A model's table that is wrong is left out, as when the manifest
        # is read: it does not stop an ontology from being added.)
        WorkspaceConfig.read(document.unwrap(), "the manifest")
    except ValidationError as error:
        msg = f"the ontology cannot be added as '{name}':\n{describe_problems(error)}"
        raise StateError(msg) from error

    return str(tomlkit.dumps(document))


# ---------------------------------------------------------------------------
# Taking an ontology out again
# ---------------------------------------------------------------------------

# The folder, inside the project's workspace, to which the folder of a
# removed ontology is moved.
REMOVED_DIR_NAME = "removed"


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Removed:
    """What ``remove_ontology`` did."""

    name: str
    # Where the folder that the project kept of the ontology is now. ``None``
    # if there was none: an ontology that was declared by hand and read from
    # the user's file, with no change accepted on it.
    kept: Path | None
    has_copy: bool  # whether that folder holds the tool's own copy of the file
    changes: int  # how many proposals had been accepted on the ontology
    your_file: Path  # the user's own file, which was not touched


def remove_ontology(workspace: Workspace, name: str) -> Removed:
    """Take the ontology called ``name`` out of the project.

    The ontology leaves the manifest and ``state.json``. What the project
    kept of it is moved, whole, into ``.semantic-space/removed/NAME``: the
    tool's copy of the file, the overlay and the removed list. So nothing
    is lost, and the name can be used again. The user's own file is not
    touched. Blocks, proposals and the change log that name the ontology
    stay where they are: they are records of what was done.

    Raises:
        ManifestError: if the project has no ontology of that name.
        StateError: if the folder cannot be moved, or the manifest or
            ``state.json`` cannot be written. If the folder or the manifest
            fails, the project is as it was before.
    """

    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        # Read the manifest again: another program may have changed it since
        # `workspace` was loaded.
        workspace = Workspace.load(workspace.root)
        workspace.require_ontology(name)
        log.debug("taking the ontology '%s' out of the project", name)

        # What is known of it, looked up while it is still declared.
        your_file = workspace.ontology_origin(name)
        folder = workspace.ontology_dir(name)
        has_copy = workspace.ontology_base(name).is_file()
        state = read_state(workspace)
        recorded = state.ontologies.get(name) if state is not None else None
        changes = recorded.changes if recorded is not None else 0
        document = _manifest_without(workspace, name)

        # Step 1: move the folder aside. It comes first: if it cannot be
        # moved, nothing has been changed yet.
        kept: Path | None = None
        if folder.is_dir():
            kept = _a_free_place_for(workspace.space / REMOVED_DIR_NAME, name)
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(kept)
            except OSError as error:
                msg = f"cannot move {folder} to {kept}: {error.strerror or error}"
                raise StateError(msg) from error
            log.log(DETAIL, "moved %s to %s", folder, kept)

        # Step 2: the manifest, without the ontology.
        try:
            write_safely(workspace.manifest, document.encode("utf-8"))
        except OSError as error:
            if kept is not None:
                kept.rename(folder)  # leave nothing half-done behind
            msg = f"cannot write {workspace.manifest}: {error}"
            raise StateError(msg) from error

        # Step 3: the summary. (An entry that stayed in it would do no harm:
        # only the ontologies of the manifest are compared with it.)
        if state is not None and recorded is not None:
            others = {each: entry for each, entry in state.ontologies.items() if each != name}
            write_state(workspace, ProjectState(ontologies=others))

        return Removed(
            name=name, kept=kept, has_copy=has_copy, changes=changes, your_file=your_file
        )


def _a_free_place_for(removed_dir: Path, name: str) -> Path:
    """Return where the folder of a removed ontology goes: a path that is not taken.

    That is ``removed/NAME``. If an ontology of this name was removed
    before, its folder is there already, and this one gets the day and the
    time in its name: ``removed/NAME-20261209-153012``.
    """

    place = removed_dir / name
    if not place.exists():
        return place
    return removed_dir / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"


def _manifest_without(workspace: Workspace, name: str) -> str:
    """Return the text of the manifest without the ontology called ``name``.

    Everything else in the manifest stays as it is, comments and layout
    included (see ``_manifest_with``).

    Raises:
        StateError: if the manifest cannot be read.
    """

    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    # tomlkit's own types are loose, so the document is treated as `Any`:
    # it behaves like nested dictionaries.
    document: Any
    try:
        # A file that cannot be read, or is not UTF-8, is a StateError.
        document = tomlkit.parse(read_text_file(workspace.manifest, StateError))
    except (FileNotFoundError, TOMLKitError) as error:
        msg = f"cannot read {workspace.manifest}: {error}"
        raise StateError(msg) from error

    del document["ontologies"][name]
    return str(tomlkit.dumps(document))


# ---------------------------------------------------------------------------
# The summary: state.json
# ---------------------------------------------------------------------------


def read_state(workspace: Workspace) -> ProjectState | None:
    """Read ``state.json``. Returns None if the workspace has none yet.

    Raises:
        StateError: if the file cannot be read, is not what we wrote, or was
            written by a newer version of the tool.
    """

    state_file = workspace.space / STATE_FILE
    try:
        # A file that cannot be read, or is not UTF-8, is a StateError.
        text = read_text_file(state_file, StateError)
    except FileNotFoundError:
        log.log(DETAIL, "there is no %s yet: nothing is recorded about the ontologies", state_file)
        return None

    # The layout number first, before the fields are checked. A newer
    # version of the tool may write fields that this one does not know. Such
    # a file is not damaged: it is reported as what it is, a newer one.
    try:
        layout = _LayoutNumber.model_validate_json(text).format
    except ValidationError:
        # No number can be read. The check below says what is wrong.
        layout = STATE_FORMAT
    if layout > STATE_FORMAT:
        msg = (
            f"this project was last written by a newer version of Semantic Agent "
            f"(layout {layout}; this version knows layout {STATE_FORMAT}). "
            "Update Semantic Agent to work on it"
        )
        raise StateError(msg)

    try:
        state = ProjectState.model_validate_json(text)
    except ValidationError as error:
        # What works: the tool goes on without the file, and writes it anew
        # with the next change that is accepted.
        msg = (
            f"{state_file} is not valid:\n{describe_problems(error)}\n"
            "Correct the file by hand, or delete it"
        )
        raise StateError(msg) from error

    recorded = ", ".join(sorted(state.ontologies)) or "none"
    log.log(
        DETAIL, "read %s: layout %d; ontologies recorded: %s", state_file, state.format, recorded
    )
    return state


def state_of(workspace: Workspace, name: str, changes: int) -> OntologyState:
    """Work out where the ontology called ``name`` stands right now, from its files.

    ``changes`` is how many proposals have been accepted on it; the caller
    knows, the files do not say.

    Raises:
        OntologyError: if a file of the ontology cannot be read.
    """

    source = workspace.ontology_source(name)
    return OntologyState(
        base=fingerprint_of(source),
        current=fingerprint_of(
            source, workspace.ontology_overlay(name), workspace.ontology_removed(name)
        ),
        changes=changes,
    )


def record_state(workspace: Workspace, name: str, changes: int, *, keep_base: bool = False) -> None:
    """Write into ``state.json`` where the ontology called ``name`` stands now.

    Only this ontology's entry is written. The others stay as they were
    recorded, so that a difference in one of them is not covered up.

    ``keep_base`` is for a step that does not touch the base, as accepting
    a change. The fingerprint of the tool's own copy then stays as it was
    recorded when the ontology was added, whatever the copy holds now: if
    the copy was changed since, that difference must stay there to be
    reported, and not be covered up by the next accepted change. Without
    ``keep_base`` the base is recorded as the file is now.

    Only the tool's own copy has a base that is kept. A file of yours that
    is read directly (an ontology declared in the manifest, never added) is
    recorded as it is at each accepted change: it is yours to edit, and
    ``state_problems`` reports that it "has changed since the last change
    was accepted on it".

    Raises:
        StateError: if ``state.json`` cannot be read or written.
        OntologyError: if a file of the ontology cannot be read.
    """

    state = read_state(workspace) or ProjectState()
    ontologies = dict(state.ontologies)
    now = state_of(workspace, name, changes)

    recorded = state.ontologies.get(name)
    has_own_copy = workspace.ontology_source(name) == workspace.ontology_base(name)
    if keep_base and recorded is not None and has_own_copy:
        # `model_copy(update=...)` makes a copy with some fields replaced;
        # the record itself cannot be changed.
        now = now.model_copy(update={"base": recorded.base})

    ontologies[name] = now
    log.debug("'%s' now stands at: %s", name, state_in_short(ontologies[name]))
    write_state(workspace, ProjectState(ontologies=ontologies))


def write_state(workspace: Workspace, state: ProjectState) -> None:
    """Write ``state.json``.

    Raises:
        StateError: if the file cannot be written: the folder may not be
            written to, or the disk is full.
    """

    state_file = workspace.space / STATE_FILE
    # indent=2 makes the file readable for people and for `git diff`.
    text = state.model_dump_json(indent=2) + "\n"
    try:
        write_safely(state_file, text.encode("utf-8"))
    except OSError as error:
        # Both steps that write the file can be run again: an 'add' that
        # stopped here is finished by the same command (see `add_ontology`),
        # and a change that could not be recorded is put back whole (see
        # `accept_proposal` in proposals/decide.py).
        msg = (
            f"cannot write {state_file}: {error.strerror or error}. "
            "See that the folder can be written to and that the disk has room, "
            "then run the command again"
        )
        raise StateError(msg) from error
    log.log(DETAIL, "wrote %s", state_file)


def state_problems(workspace: Workspace) -> list[str]:
    """Compare ``state.json`` with the files, and say in words what differs.

    Returns:
        One sentence per ontology that is not as it was recorded. An empty
        list means everything is as the tool left it. A workspace without
        ``state.json``, and an ontology without an entry in it, have nothing
        recorded and so nothing to differ from.

    Raises:
        StateError: if ``state.json`` cannot be read, or was written by a
            newer version of the tool.
    """

    state = read_state(workspace)
    if state is None:
        return []

    problems = []
    for name in sorted(workspace.config.ontologies):
        recorded = state.ontologies.get(name)
        if recorded is None:
            log.log(
                DETAIL, "'%s' has no entry in state.json: there is nothing to compare it with", name
            )
            continue

        started = monotonic()  # working the fingerprints out reads the ontology's files
        try:
            now = state_of(workspace, name, recorded.changes)
        except OntologyError as error:
            log.debug("'%s' cannot be compared with state.json: its files cannot be read", name)
            problems.append(f"the ontology '{name}' cannot be read: {error}")
            continue
        seconds = monotonic() - started
        if now == recorded:
            log.log(DETAIL, "'%s' is as recorded: %s (%.2f s)", name, state_in_short(now), seconds)
        else:
            log.debug(
                "'%s' is NOT as recorded (%.2f s)\nrecorded:  %s\nthe files: %s",
                name,
                seconds,
                state_in_short(recorded),
                state_in_short(now),
            )

        if now.base != recorded.base:
            source = workspace.ontology_source(name)
            if source == workspace.ontology_base(name):
                problems.append(
                    f"the tool's own copy of '{name}' ({shown_path(source, workspace)}) "
                    "is not the file that was added"
                )
            else:
                problems.append(
                    f"'{name}' is read from your file {shown_path(source, workspace)}, "
                    "which has changed since the last change was accepted on it"
                )
        elif now.current != recorded.current:
            problems.append(
                f"the accepted changes of '{name}' are not as Semantic Agent left them: "
                "a file was edited by hand, or a change was interrupted"
            )
    return problems


def state_in_short(state: OntologyState) -> str:
    """Write where an ontology stands in one line, for the debug log.

    A fingerprint is long; its first twelve characters are enough to see
    whether two of them are the same.
    Example: ``base 9f2c41ab07d3, current 41ab9f2c11e0, 3 accepted change(s)``.
    """

    return (
        f"base {state.base[:12]}, current {state.current[:12]}, {state.changes} accepted change(s)"
    )


def shown_path(path: Path, workspace: Workspace) -> str:
    """Write a path for the user: relative to the project folder if it is inside it."""

    # `os.path.relpath` would also give "../.." paths; we only shorten a
    # path that really is inside the project.
    full_path = path.resolve()
    project = workspace.root.resolve()
    if full_path.is_relative_to(project):
        return os.path.relpath(full_path, project)
    return str(full_path)
