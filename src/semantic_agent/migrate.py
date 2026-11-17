"""Bring a workspace of the earlier layout into the present one.

Before, a workspace was a visible folder: the manifest and everything the
tool recorded sat among the user's own files. Now all of it lives in the
hidden folder ``.semantic-space/`` (see ``workspace.py``). Migrating moves
each piece to its new place::

    semantic-agent.toml          ->  .semantic-space/config.toml
    blocks/                      ->  .semantic-space/blocks/
    proposals/                   ->  .semantic-space/proposals/
    history/                     ->  .semantic-space/history/
    runs/                        ->  .semantic-space/runs/
    pizza.accepted.ttl           ->  .semantic-space/ontologies/pizza/accepted.ttl
    pizza.removed.json           ->  .semantic-space/ontologies/pizza/removed.json
    .semantic-agent/             ->  .semantic-space/cache/
    NOTES.md                     ->  AGENTS.md

The user's own files, the ontologies among them, stay where they are, and
paths in the manifest stay valid: they are relative to the project folder,
which is the same folder as before.

One thing is copied, not moved: each ontology file. The earlier layout read
your file every time. Now the tool works from a copy of its own, so that the
project does not change when your file does (see ``state.py``)::

    pizza.owl   (stays)   copy ->  .semantic-space/ontologies/pizza/base.owl

It is done in two steps, so that the person can be shown everything before
anything happens:

1. ``plan_migration`` looks at the folder and returns what would be done.
   It changes nothing.
2. ``carry_out`` does it.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING

from semantic_agent.endpoints.oxigraph import OxigraphDriver
from semantic_agent.errors import SemanticAgentError
from semantic_agent.workspace import (
    CACHE_DIR_NAME,
    OLD_MANIFEST_NAME,
    SPACE_GITIGNORE,
    manifest_path,
    read_manifest,
    space_dir,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path

# In the earlier layout: the folder for what can be deleted, and the notes file.
OLD_STATE_DIR_NAME = ".semantic-agent"
OLD_NOTES_NAME = "NOTES.md"
NOTES_NAME = "AGENTS.md"

# The folders of records. They keep their names; only their place changes.
RECORD_FOLDERS = ("blocks", "proposals", "history", "runs")


class MigrationError(SemanticAgentError):
    """The folder cannot be migrated as it is."""


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Move:
    """One file or folder that goes to a new place."""

    source: Path  # where it is now
    target: Path  # where it goes

    # True if the source stays and the target is a copy of it.
    copy: bool = False

    # A few words for the person on why it is copied; empty for a plain move.
    note: str = ""


@dataclass(frozen=True)
class Migration:
    """Everything migrating a folder would do."""

    root: Path  # the project folder
    moves: tuple[Move, ...]  # in the order they are carried out
    running: tuple[OxigraphDriver, ...]  # endpoints that run now, and must be stopped first


def plan_migration(root: Path) -> Migration:
    """Look at the folder ``root`` and return what migrating it would do. Changes nothing.

    Raises:
        MigrationError: if the folder does not have the earlier layout, has
            the present one already, or something is in the way.
        ManifestError: if the earlier manifest cannot be read or is not valid.
    """

    old_manifest = root / OLD_MANIFEST_NAME
    if manifest_path(root).exists():
        msg = (
            f"{root.resolve()} is a project already: it has {manifest_path(root)}. "
            "There is nothing to migrate"
        )
        raise MigrationError(msg)
    if not old_manifest.is_file():
        msg = (
            f"{root.resolve()} has no {OLD_MANIFEST_NAME}, so there is nothing to migrate. "
            "Run 'semantic-agent init' to make a folder a project"
        )
        raise MigrationError(msg)

    # The earlier manifest holds the same tables as today's. We need it to
    # know which ontologies and endpoints there are.
    config = read_manifest(old_manifest)
    space = space_dir(root)

    moves = [Move(old_manifest, manifest_path(root))]

    # The folders of records.
    for name in RECORD_FOLDERS:
        if (root / name).exists():
            moves.append(Move(root / name, space / name))

    # The two change files of each ontology. They sat beside the ontology's
    # own file and were named after it: pizza.owl had pizza.accepted.ttl.
    sources = {name: root / ontology.source for name, ontology in config.ontologies.items()}
    moves.extend(_change_file_moves(sources, space, old_ending=".accepted.ttl", new="accepted.ttl"))
    moves.extend(_change_file_moves(sources, space, old_ending=".removed.json", new="removed.json"))

    # The tool's own copy of each ontology file. Your file stays where it is.
    for name in sorted(sources):
        source = sources[name]
        if source.is_file():
            # `suffix` is the file's ending, with its dot: ".owl" for "pizza.owl".
            base = space / "ontologies" / name / f"base{source.suffix}"
            moves.append(Move(source, base, copy=True, note="the tool's own copy; yours stays"))

    # What can be deleted: the endpoints' stores, logs, the input history.
    old_state = root / OLD_STATE_DIR_NAME
    if old_state.exists():
        moves.append(Move(old_state, space / CACHE_DIR_NAME))

    # The notes for the agents have a new name. An AGENTS.md that is there
    # already is the user's, and stays; NOTES.md is then left alone too.
    if (root / OLD_NOTES_NAME).is_file() and not (root / NOTES_NAME).exists():
        moves.append(Move(root / OLD_NOTES_NAME, root / NOTES_NAME))

    # Nothing may be in the way: we never write over a file.
    for move in moves:
        if move.target.exists():
            msg = f"cannot migrate: {move.target} exists already, where {move.source} should go"
            raise MigrationError(msg)

    # Endpoints that run right now keep files open in the folder that moves.
    running = []
    for name, endpoint in config.endpoints.items():
        driver = OxigraphDriver(
            name=name, config=endpoint, state_dir=old_state / "endpoints" / name
        )
        if driver.status().running:
            running.append(driver)

    return Migration(root=root, moves=tuple(moves), running=tuple(running))


def _change_file_moves(
    sources: dict[str, Path], space: Path, *, old_ending: str, new: str
) -> list[Move]:
    """Return the moves for one kind of change file, for all ontologies.

    ``sources`` maps each ontology's name to its own file. Usually every
    ontology has a file of its own. But a manifest may declare the same file
    under two names; the two then shared one change file, and now each needs
    its own. So the shared file is copied for all names but the last, and
    moved for the last.
    """

    # Which ontology names use each change file?
    names_using: dict[Path, list[str]] = {}
    for name in sorted(sources):
        source = sources[name]
        # `stem` is the file name without its ending: "pizza" for "pizza.owl".
        old_file = source.with_name(source.stem + old_ending)
        if old_file.is_file():
            names_using.setdefault(old_file, []).append(name)

    moves = []
    for old_file, names in names_using.items():
        for name in names:
            is_last = name == names[-1]
            note = "" if is_last else "two ontologies shared this file"
            target = space / "ontologies" / name / new
            moves.append(Move(old_file, target, copy=not is_last, note=note))
    return moves


def carry_out(migration: Migration) -> None:
    """Do what ``migration`` lists: stop the endpoints, then move every piece.

    Moving happens inside one folder, so each move is a rename: it either
    happens or does not, and no file is ever half-written.
    """

    for driver in migration.running:
        driver.stop()

    for move in migration.moves:
        # parents=True also creates missing parent folders;
        # exist_ok=True means "no error if the folder is already there".
        move.target.parent.mkdir(parents=True, exist_ok=True)
        if move.copy:
            shutil.copy2(move.source, move.target)  # copy2 keeps the file's date
        else:
            move.source.rename(move.target)

    # Like a new workspace, this one keeps its cache out of version control.
    ignore_file = space_dir(migration.root) / ".gitignore"
    if not ignore_file.exists():
        ignore_file.write_text(SPACE_GITIGNORE, encoding="utf-8")
