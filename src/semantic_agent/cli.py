"""The command line: what happens when you type ``semantic-agent ...``.

This file only deals with the command line itself: which commands exist,
which options they take, what they print, and which exit code they return.
The real work is done by other modules (``workspace.py``, ``endpoints/``).

Commands defined here::

    semantic-agent --version
    semantic-agent init                  create a starter manifest
    semantic-agent status                check the manifest and list its contents
    semantic-agent endpoint up [NAME]    start endpoints and load the ontologies
    semantic-agent endpoint down [NAME]  stop endpoints
    semantic-agent endpoint status [NAME]

We use the Typer library. With Typer, each command is an ordinary Python
function, and the function's parameters become the command's options.

Exit codes: 0 means success, 1 means something went wrong.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from semantic_agent import __version__
from semantic_agent.endpoints import (
    EndpointDriver,
    EndpointError,
    EndpointStatus,
    driver_for,
)
from semantic_agent.workspace import ManifestError, Workspace, create_manifest, ontology_graph

# The main application. Commands are attached to it with `@app.command()`.
app = typer.Typer(
    name="semantic-agent",
    help="Agents that work on OWL ontologies through a shared toolbox.",
    no_args_is_help=True,  # typing just "semantic-agent" shows the help text
    add_completion=False,  # do not add Typer's shell-completion options to the help
)

# A group of sub-commands: "semantic-agent endpoint up", "... endpoint down", etc.
endpoint_app = typer.Typer(
    help="Start, stop and inspect the workspace's managed SPARQL endpoints.",
    no_args_is_help=True,
)
app.add_typer(endpoint_app, name="endpoint")


# ---------------------------------------------------------------------------
# Options and arguments shared by several commands
# ---------------------------------------------------------------------------
#
# In Typer, `Annotated[<type>, typer.Option(...)]` describes a command-line
# option: its Python type first, then how it appears on the command line.
# We define the two shared ones here once and reuse them below.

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

# NAME : an optional endpoint name. `typer.Argument` means it is given
# without a "--flag", e.g. "semantic-agent endpoint up workspace".
EndpointName = Annotated[
    str | None,
    typer.Argument(help="Endpoint to act on. All declared endpoints when omitted."),
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _fail(message: str) -> NoReturn:
    """Print an error message and stop the program with exit code 1.

    `NoReturn` tells readers and the type checker that this function never
    returns normally: it always raises.
    """

    typer.echo(f"Error: {message}", err=True)  # err=True prints to the error stream
    raise typer.Exit(code=1)


def _load_workspace(root: Path) -> Workspace:
    """Load the workspace, or stop with a readable error if the manifest is bad."""

    try:
        return Workspace.load(root)
    except ManifestError as error:
        _fail(str(error))


def _drivers(workspace: Workspace, name: str | None) -> list[EndpointDriver]:
    """Return the drivers for the endpoints a command should act on.

    If the user named one endpoint, that is the only one. If not, we take
    every endpoint in the manifest.
    """

    if name is not None:
        names = [name]
    else:
        names = sorted(workspace.config.endpoints)

    if not names:
        _fail(f"{workspace.manifest} declares no endpoints")

    drivers = []
    for each in names:
        try:
            drivers.append(driver_for(workspace, each))
        except EndpointError as error:
            _fail(str(error))
    return drivers


def _print_status(status: EndpointStatus) -> None:
    """Print one line describing an endpoint."""

    if status.running:
        typer.echo(f"{status.name}: running at {status.sparql_url} (pid {status.pid})")
    else:
        typer.echo(f"{status.name}: stopped")


def _print_version(requested: bool) -> None:
    """Called by Typer for the --version option (see `main` below)."""

    if requested:
        typer.echo(f"semantic-agent {__version__}")
        raise typer.Exit  # stop here, successfully, without running a command


# ---------------------------------------------------------------------------
# Top-level options and commands
# ---------------------------------------------------------------------------


# A "callback" in Typer is a function that runs before any command. We use it
# only to add the --version option to the program itself.
@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,  # run this function when --version is given
            is_eager=True,  # handle it first, before anything else is checked
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Run and manage Semantic Agent workspaces."""

    # The value itself is not needed here: `_print_version` has done the work.
    del version


@app.command()
def init(
    workspace: WorkspaceDir = Path("."),  # "." means the current folder
    force: Annotated[bool, typer.Option("--force", help="Replace an existing manifest.")] = False,
) -> None:
    """Create a starter workspace manifest."""

    try:
        manifest = create_manifest(workspace, force=force)
    except ManifestError as error:
        _fail(str(error))
    typer.echo(f"Created {manifest}")


@app.command()
def status(workspace: WorkspaceDir = Path(".")) -> None:
    """Validate the workspace manifest and list what it declares.

    Exits with status 1 if the manifest is invalid or an ontology file is missing.
    """

    ws = _load_workspace(workspace)
    typer.echo(f"Workspace: {ws.root.resolve()}")  # resolve() gives the full path

    # List the ontologies, and count the ones whose file does not exist.
    missing_files = 0
    typer.echo(f"Ontologies ({len(ws.config.ontologies)}):")
    for name in sorted(ws.config.ontologies):
        source = ws.ontology_source(name)
        if source.is_file():
            typer.echo(f"  {name}: {source}")
        else:
            typer.echo(f"  {name}: {source}  [file not found]")
            missing_files += 1

    # List the endpoints.
    typer.echo(f"Endpoints ({len(ws.config.endpoints)}):")
    for name in sorted(ws.config.endpoints):
        endpoint = ws.config.endpoints[name]
        typer.echo(f"  {name}: {endpoint.kind} {endpoint.engine} at {endpoint.url}")

    # Report failure at the very end, so the user still sees the full listing.
    if missing_files > 0:
        _fail(f"{missing_files} ontology file(s) not found")


# ---------------------------------------------------------------------------
# "semantic-agent endpoint ..." commands
# ---------------------------------------------------------------------------


@endpoint_app.command("up")
def endpoint_up(name: EndpointName = None, workspace: WorkspaceDir = Path(".")) -> None:
    """Start managed endpoints and load every declared ontology into them.

    Each ontology goes into its own named graph, replacing what a previous run
    loaded there.
    """

    ws = _load_workspace(workspace)
    drivers = _drivers(ws, name)

    # Before starting anything, make sure every ontology file exists. It is
    # better to stop now than to start a server and fail halfway through.
    source_of = {}  # ontology name -> path of its file
    missing = []
    for ontology in sorted(ws.config.ontologies):
        source = ws.ontology_source(ontology)
        source_of[ontology] = source
        if not source.is_file():
            missing.append(str(source))
    if missing:
        _fail("ontology file(s) not found: " + ", ".join(missing))

    # Start each endpoint, then load each ontology into its own graph.
    for driver in drivers:
        try:
            _print_status(driver.start())
            for ontology, source in source_of.items():
                graph = ontology_graph(ontology)
                triples = driver.load(graph, source)
                typer.echo(f"  loaded {ontology}: {triples} triples in <{graph}>")
        except EndpointError as error:
            _fail(str(error))


@endpoint_app.command("down")
def endpoint_down(name: EndpointName = None, workspace: WorkspaceDir = Path(".")) -> None:
    """Stop managed endpoints. Their stored data is kept."""

    for driver in _drivers(_load_workspace(workspace), name):
        _print_status(driver.stop())


@endpoint_app.command("status")
def endpoint_status(name: EndpointName = None, workspace: WorkspaceDir = Path(".")) -> None:
    """Show whether managed endpoints are running."""

    for driver in _drivers(_load_workspace(workspace), name):
        _print_status(driver.status())
