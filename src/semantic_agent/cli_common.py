"""Pieces that every group of commands needs.

The commands are spread over several files (``cli.py`` for the main ones,
``cli_block.py`` for the ``block`` commands). This file holds what they
share: the ``--workspace`` and ``--by`` options, and the helpers that stop
the program with a readable error.
"""

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from semantic_agent.system import SystemConfigError
from semantic_agent.workspace import ManifestError, Workspace

# In Typer, `Annotated[<type>, typer.Option(...)]` describes a command-line
# option: its Python type first, then how it appears on the command line.
#
# --workspace / -w : which folder to work in. Used by every command.
WorkspaceDir = Annotated[
    Path,
    typer.Option(
        "--workspace",
        "-w",
        file_okay=False,  # it must be a folder, not a file
        help="Workspace directory (the one holding semantic-agent.toml).",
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


def load_workspace(root: Path) -> Workspace:
    """Load the workspace, or stop with a readable error if a settings file is bad.

    Two files are read: the workspace's manifest, and the system settings file.
    """

    try:
        return Workspace.load(root)
    except (ManifestError, SystemConfigError) as error:
        fail(str(error))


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
