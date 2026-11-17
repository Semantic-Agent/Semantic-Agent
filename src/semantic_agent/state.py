"""The state of a project, and the steps that change it.

The state of a project is everything in its workspace ``.semantic-space/``:
the manifest, for each ontology the copy the tool works from and the changes
accepted since, and the records. This module holds the steps that put an
ontology into that state:

* ``add_ontology`` takes an ontology file of yours into the project. It
  copies the file into the workspace (the *base*) and declares the ontology
  in the manifest. From then on the tool reads its own copy: you can edit,
  move or delete your file, and the project stays as it was.

Your file is only ever read.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.ontology import load_graph
from semantic_agent.ontology.formats import write_safely
from semantic_agent.settings import describe_problems
from semantic_agent.workspace import Workspace, WorkspaceConfig

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from pathlib import Path


class StateError(SemanticAgentError):
    """A step that changes the state of a project could not be carried out."""


def add_ontology(
    workspace: Workspace, file: Path, name: str | None = None
) -> tuple[Workspace, str]:
    """Take the ontology file ``file`` into the project.

    ``name`` is what the ontology is called in the project. Without it, the
    name is made from the file's name: ``Pizza Menu.owl`` becomes
    ``pizza-menu``.

    Returns:
        The workspace, loaded again with the new ontology in it, and the
        ontology's name.

    Raises:
        StateError: if the name is taken or cannot be used, or the manifest
            cannot be changed.
        OntologyError: if the file cannot be read as an ontology.
    """

    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        # Step 1: the name.
        if name is None:
            name = name_from(file)
        # Read the manifest again: another program may have changed it since
        # `workspace` was loaded.
        workspace = Workspace.load(workspace.root)
        if name in workspace.config.ontologies:
            msg = (
                f"the project already has an ontology named '{name}'; "
                "choose another name with --name"
            )
            raise StateError(msg)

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

        # Step 5: copy your file into the workspace, then write the manifest.
        # The copy comes first: a copy without an entry in the manifest is
        # ignored, an entry without its copy would not be.
        base = workspace.ontology_dir(name) / f"base{file.suffix}"
        write_safely(base, file.read_bytes())
        try:
            write_safely(workspace.manifest, document.encode("utf-8"))
        except OSError as error:
            base.unlink(missing_ok=True)  # leave nothing half-done behind
            msg = f"cannot write {workspace.manifest}: {error}"
            raise StateError(msg) from error

        return Workspace.load(workspace.root), name


def name_from(file: Path) -> str:
    """Make an ontology name from a file's name: ``Pizza Menu.owl`` gives ``pizza-menu``.

    Raises:
        StateError: if nothing usable is left; the user must then give a name.
    """

    # `stem` is the file name without its ending. Lower-case letters, digits
    # and "_" are kept; everything else becomes "-".
    name = re.sub(r"[^a-z0-9_]+", "-", file.stem.lower()).strip("-")
    if not name:
        msg = f"cannot make a name from '{file.name}'; give one with --name"
        raise StateError(msg)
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
        document = tomlkit.parse(workspace.manifest.read_text(encoding="utf-8"))
    except (OSError, TOMLKitError) as error:
        msg = f"cannot read {workspace.manifest}: {error}"
        raise StateError(msg) from error

    if "ontologies" not in document:
        # A "super table" only holds other tables: it gets no line of its own.
        document["ontologies"] = tomlkit.table(is_super_table=True)
    entry = tomlkit.table()
    entry["source"] = source
    document["ontologies"][name] = entry

    try:
        WorkspaceConfig.model_validate(document.unwrap())
    except ValidationError as error:
        msg = f"the ontology cannot be added as '{name}':\n{describe_problems(error)}"
        raise StateError(msg) from error

    return str(tomlkit.dumps(document))


def shown_path(path: Path, workspace: Workspace) -> str:
    """Write a path for the user: relative to the project folder if it is inside it."""

    # `os.path.relpath` would also give "../.." paths; we only shorten a
    # path that really is inside the project.
    full_path = path.resolve()
    project = workspace.root.resolve()
    if full_path.is_relative_to(project):
        return os.path.relpath(full_path, project)
    return str(full_path)
