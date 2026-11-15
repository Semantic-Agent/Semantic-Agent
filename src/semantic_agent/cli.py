"""Command-line interface for Semantic Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from semantic_agent import __version__
from semantic_agent.endpoints import (
    EndpointDriver,
    EndpointError,
    EndpointStatus,
    driver_for,
)
from semantic_agent.workspace import ManifestError, Workspace, create_manifest, ontology_graph

app = typer.Typer(
    name="semantic-agent",
    help="Agents that work on OWL ontologies through a shared toolbox.",
    no_args_is_help=True,
    add_completion=False,
)
endpoint_app = typer.Typer(
    help="Start, stop and inspect the workspace's managed SPARQL endpoints.",
    no_args_is_help=True,
)
app.add_typer(endpoint_app, name="endpoint")

WorkspaceDir = Annotated[
    Path,
    typer.Option(
        "--workspace",
        "-w",
        file_okay=False,
        help="Workspace directory (the one holding semantic-agent.toml).",
    ),
]


def _print_version(requested: bool) -> None:
    if requested:
        typer.echo(f"semantic-agent {__version__}")
        raise typer.Exit


def _fail(message: str) -> typer.Exit:
    """Report an error on stderr and return the exit to raise."""

    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=1)


def _load_workspace(root: Path) -> Workspace:
    try:
        return Workspace.load(root)
    except ManifestError as exc:
        raise _fail(str(exc)) from exc


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Run and manage Semantic Agent workspaces."""

    del version  # handled by the eager callback


@app.command()
def init(
    workspace: WorkspaceDir = Path("."),
    force: Annotated[bool, typer.Option("--force", help="Replace an existing manifest.")] = False,
) -> None:
    """Create a starter workspace manifest."""

    try:
        manifest = create_manifest(workspace, force=force)
    except ManifestError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Created {manifest}")


@app.command()
def status(workspace: WorkspaceDir = Path(".")) -> None:
    """Validate the workspace manifest and list what it declares.

    Exits with status 1 if the manifest is invalid or an ontology file is missing.
    """

    ws = _load_workspace(workspace)
    typer.echo(f"Workspace: {ws.root.resolve()}")

    missing = 0
    typer.echo(f"Ontologies ({len(ws.config.ontologies)}):")
    for name in sorted(ws.config.ontologies):
        source = ws.ontology_source(name)
        found = source.is_file()
        missing += not found
        typer.echo(f"  {name}: {source}{'' if found else '  [file not found]'}")

    typer.echo(f"Endpoints ({len(ws.config.endpoints)}):")
    for name, endpoint in sorted(ws.config.endpoints.items()):
        typer.echo(f"  {name}: {endpoint.kind} {endpoint.engine} at {endpoint.url}")

    if missing:
        raise _fail(f"{missing} ontology file(s) not found")


EndpointName = Annotated[
    str | None,
    typer.Argument(help="Endpoint to act on. All declared endpoints when omitted."),
]


def _drivers(workspace: Workspace, name: str | None) -> list[EndpointDriver]:
    names = [name] if name is not None else sorted(workspace.config.endpoints)
    if not names:
        raise _fail(f"{workspace.manifest} declares no endpoints")
    try:
        return [driver_for(workspace, each) for each in names]
    except EndpointError as exc:
        raise _fail(str(exc)) from exc


def _report(state: EndpointStatus) -> None:
    if state.running:
        typer.echo(f"{state.name}: running at {state.sparql_url} (pid {state.pid})")
    else:
        typer.echo(f"{state.name}: stopped")


@endpoint_app.command("up")
def endpoint_up(name: EndpointName = None, workspace: WorkspaceDir = Path(".")) -> None:
    """Start managed endpoints and load every declared ontology into them.

    Each ontology goes into its own named graph, replacing what a previous run
    loaded there.
    """

    ws = _load_workspace(workspace)
    drivers = _drivers(ws, name)
    sources = {each: ws.ontology_source(each) for each in sorted(ws.config.ontologies)}
    missing = [str(source) for source in sources.values() if not source.is_file()]
    if missing:
        raise _fail("ontology file(s) not found: " + ", ".join(missing))

    for driver in drivers:
        try:
            _report(driver.start())
            for ontology, source in sources.items():
                graph = ontology_graph(ontology)
                triples = driver.load(graph, source)
                typer.echo(f"  loaded {ontology}: {triples} triples in <{graph}>")
        except EndpointError as exc:
            raise _fail(str(exc)) from exc


@endpoint_app.command("down")
def endpoint_down(name: EndpointName = None, workspace: WorkspaceDir = Path(".")) -> None:
    """Stop managed endpoints. Their stored data is kept."""

    for driver in _drivers(_load_workspace(workspace), name):
        _report(driver.stop())


@endpoint_app.command("status")
def endpoint_status(name: EndpointName = None, workspace: WorkspaceDir = Path(".")) -> None:
    """Show whether managed endpoints are running."""

    for driver in _drivers(_load_workspace(workspace), name):
        _report(driver.status())
