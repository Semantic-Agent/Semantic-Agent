"""Pieces that every group of commands needs.

The commands are spread over several files (``cli.py`` for the main ones,
``cli_block.py`` for the ``block`` commands). This file holds what they
share: the ``--project`` and ``--by`` options, finding and loading the
project's workspace, and the helpers that stop the program with a readable
error.
"""

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from semantic_agent.state import StateError, state_problems
from semantic_agent.system import SystemConfigError
from semantic_agent.workspace import (
    OLD_MANIFEST_NAME,
    SPACE_DIR_NAME,
    ManifestError,
    Workspace,
    find_project,
)

# In Typer, `Annotated[<type>, typer.Option(...)]` describes a command-line
# option: its Python type first, then how it appears on the command line.
#
# --project / -p : which project to work on. Used by every command. The
# value is None when the option is not given; the project is then found from
# the folder the command is run in (see `load_workspace`). The spellings
# --workspace and -w, used before, still work.
ProjectDir = Annotated[
    Path | None,
    typer.Option(
        "--project",
        "-p",
        "--workspace",
        "-w",
        file_okay=False,  # it must be a folder, not a file
        help="The project folder (the one holding .semantic-space/). "
        "Without it: the folder you are in, or the nearest folder above it that is a project.",
    ),
]

# --by : who is at the keyboard. Used by the commands that record a decision.
ByName = Annotated[
    str | None,
    typer.Option(
        "--by",
        help="Your name, written into what you accept, reject and verify. "
        "Without it: the name under [you] in the system settings file.",
    ),
]


def fail(message: str) -> NoReturn:
    """Print an error message and stop the program with exit code 1.

    `NoReturn` tells readers and the type checker that this function never
    returns normally: it always raises.
    """

    typer.echo(f"Error: {message}", err=True)  # err=True prints to the error stream
    raise typer.Exit(code=1)


def load_workspace(folder: Path | None) -> Workspace:
    """Load the workspace of a project, or stop with a readable error.

    ``folder`` is what ``--project`` named. Without it, the project is the
    folder the command is run in, or the nearest folder above it that is a
    project.

    Two files are read: the workspace's manifest, and the system settings file.
    Then the ontologies are compared with the summary of where the tool left
    them; a difference is printed as a warning.
    """

    if folder is None:
        here = Path.cwd()  # the folder the command is run in
        folder = find_project(here)
        if folder is None and (here / OLD_MANIFEST_NAME).is_file():
            # A folder of the earlier layout: loading it explains what to do.
            folder = here
        if folder is None:
            fail(
                f"{here} is not inside a project: there is no {SPACE_DIR_NAME}/ here "
                "or in any folder above. Run 'semantic-agent init' to make this folder "
                "a project, or name one with --project FOLDER (or -p)"
            )

    try:
        workspace = Workspace.load(folder)
        # Is every ontology as the tool left it? (See `state.py`.)
        problems = state_problems(workspace)
    except (ManifestError, SystemConfigError, StateError) as error:
        fail(str(error))

    # Say so before anything else is done. The command still runs: reading
    # is harmless, and 'check' is the command that looks closer.
    for problem in problems:
        typer.echo(f"Warning: {problem}.", err=True)  # err=True: to the error stream
    if problems:
        typer.echo("  'semantic-agent check' says what differs and how to put it right.", err=True)
    return workspace


def project_option(folder: Path | None) -> str:
    """Return the words that name the project in a command we suggest to the user.

    If the user named the project with ``--project``, a command we print
    for them to run next must name it too; otherwise it must not.
    Example: ``" --project /data/coins"``, or ``""``.
    """

    if folder is None:
        return ""
    return f" --project {folder}"


def person_name(workspace: Workspace, by: str | None, otherwise: str) -> str:
    """Return the name to record for the person at the keyboard.

    It is looked for in this order: what ``--by`` says; then ``[you] name``
    in the system settings file; then ``otherwise``, which each command
    chooses for itself.
    """

    return by or workspace.system.you.name or otherwise


def require_declared_ontology(workspace: Workspace, name: str) -> None:
    """Stop with a readable error unless ``name`` is an ontology in the manifest."""

    try:
        workspace.require_ontology(name)
    except ManifestError as error:
        fail(str(error))
