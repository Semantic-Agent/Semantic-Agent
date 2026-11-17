"""The command line: what happens when you type ``semantic-agent ...``.

This file only deals with the command line itself: which commands exist,
which options they take, what they print, and which exit code they return.
The real work is done by other modules (``workspace.py``, ``ontology/``,
``endpoints/``, ``blocks/``, ``proposals/``). Helpers shared with the other
command files are in ``cli_common.py``.

Commands defined here::

    semantic-agent --version
    semantic-agent init                  make a folder a project, with a starter manifest
    semantic-agent migrate               move a workspace of the earlier layout into place
    semantic-agent add FILE              take an ontology file of yours into the project
    semantic-agent status                check the manifest and list its contents
    semantic-agent inspect NAME          list the classes and properties of an ontology
    semantic-agent schema NAME CLASS     show the JSON Schema generated for one class
    semantic-agent export NAME --to FILE write an ontology and its accepted changes as one file
    semantic-agent endpoint up [NAME]    start endpoints and load the ontologies
    semantic-agent endpoint down [NAME]  stop endpoints
    semantic-agent endpoint status [NAME]
    semantic-agent block ...             take, show and list blocks (see cli_block.py)
    semantic-agent propose ...           propose a change to an ontology (see cli_proposal.py)
    semantic-agent proposal ...          show, accept and reject proposals (see cli_proposal.py)
    semantic-agent tool ...              list the tools agents use; run one (see cli_tool.py)
    semantic-agent memory ...            sync and query long-term memory (see cli_memory.py)
    semantic-agent mcp                   offer the tools to a chat program such as Claude Code
    semantic-agent agent ...             list the agents and what they are told (see cli_agent.py)
    semantic-agent run ...               read the records of agent runs (see cli_agent.py)
    semantic-agent chat                  talk with the assistant (see cli_chat.py)
    semantic-agent config                show the settings in use (see cli_config.py)

We use the Typer library. With Typer, each command is an ordinary Python
function, and the function's parameters become the command's options.

Exit codes: 0 means success, 1 means something went wrong.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from semantic_agent import __version__
from semantic_agent.cli_agent import agent_app, run_app
from semantic_agent.cli_block import block_app
from semantic_agent.cli_chat import chat
from semantic_agent.cli_common import (
    ProjectDir,
    fail,
    load_workspace,
    require_declared_ontology,
)
from semantic_agent.cli_config import config
from semantic_agent.cli_memory import memory_app
from semantic_agent.cli_proposal import proposal_app, propose_app
from semantic_agent.cli_tool import tool_app
from semantic_agent.endpoints import (
    EndpointDriver,
    EndpointError,
    EndpointStatus,
    driver_for,
)
from semantic_agent.errors import SemanticAgentError
from semantic_agent.memory import load_ontology_graph, sync_memory
from semantic_agent.migrate import MigrationError, carry_out, plan_migration
from semantic_agent.ontology import (
    Expression,
    OntologyError,
    Snapshot,
    export_ontology,
)
from semantic_agent.ontology.records import short_name
from semantic_agent.state import StateError, add_ontology, shown_path
from semantic_agent.workspace import (
    ManifestError,
    Workspace,
    create_manifest,
    ontology_graph,
    space_dir,
)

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

# The "semantic-agent block ..." commands are defined in cli_block.py.
app.add_typer(block_app, name="block")

# "semantic-agent propose ..." and "semantic-agent proposal ..." are defined
# in cli_proposal.py.
app.add_typer(propose_app, name="propose")
app.add_typer(proposal_app, name="proposal")

# The "semantic-agent tool ..." commands are defined in cli_tool.py.
app.add_typer(tool_app, name="tool")

# The "semantic-agent memory ..." commands are defined in cli_memory.py.
app.add_typer(memory_app, name="memory")

# "semantic-agent agent ..." and "semantic-agent run ..." are defined in cli_agent.py.
app.add_typer(agent_app, name="agent")
app.add_typer(run_app, name="run")

# "semantic-agent chat" is defined in cli_chat.py.
app.command()(chat)

# "semantic-agent config" is defined in cli_config.py.
app.command()(config)


# ---------------------------------------------------------------------------
# An argument shared by the endpoint commands
# ---------------------------------------------------------------------------

# NAME : an optional endpoint name. `typer.Argument` means it is given
# without a "--flag", e.g. "semantic-agent endpoint up workspace".
EndpointName = Annotated[
    str | None,
    typer.Argument(help="Endpoint to act on. All declared endpoints when omitted."),
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _load_declared_snapshot(workspace: Workspace, name: str) -> Snapshot:
    """Load the ontology called ``name`` in the manifest into a snapshot.

    A snapshot holds the ontology's records and Python classes together (see
    ``ontology/snapshot.py``). The ontology's overlay file, with accepted
    changes, is read as well if it exists.

    Stops with a readable error if there is no such ontology or its file
    cannot be read.
    """

    try:
        return workspace.load_snapshot(name)
    except (ManifestError, OntologyError) as error:
        fail(str(error))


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
        fail(f"{workspace.manifest} declares no endpoints")

    drivers = []
    for each in names:
        try:
            drivers.append(driver_for(workspace, each))
        except EndpointError as error:
            fail(str(error))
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
    workspace: ProjectDir = None,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing manifest.")] = False,
) -> None:
    """Make a folder a project: create its hidden workspace, with a starter manifest.

    Your own files in the folder are not touched. Everything Semantic Agent
    records about the project goes into the hidden folder .semantic-space/.
    """

    try:
        # Without --project: the folder the command is run in, written ".".
        manifest = create_manifest(workspace or Path("."), force=force)
    except ManifestError as error:
        fail(str(error))
    typer.echo(f"Created {manifest}")
    typer.echo("Declare your ontologies in it; paths are relative to the project folder.")


@app.command()
def migrate(
    workspace: ProjectDir = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do it without asking first.")] = False,
) -> None:
    """Move a workspace of the earlier layout into the hidden folder .semantic-space/.

    Before, the manifest (semantic-agent.toml) and everything the tool
    recorded sat among your own files. This command lists where each piece
    goes, asks, and then moves it. Your own files stay where they are.
    """

    # Without --project: the folder the command is run in.
    root = workspace or Path(".")
    try:
        migration = plan_migration(root)
    except (MigrationError, ManifestError) as error:
        fail(str(error))

    # Show everything first. Paths are printed relative to the project
    # folder, which keeps the lines short.
    typer.echo(f"Migrating {root.resolve()} would move:")
    for move in migration.moves:
        source = move.source.relative_to(root)
        target = move.target.relative_to(root)
        if move.copy:
            typer.echo(f"  {source}  copy ->  {target}  ({move.note})")
        else:
            typer.echo(f"  {source}  ->  {target}")
    typer.echo("Your own files, the ontologies among them, stay where they are.")
    for driver in migration.running:
        typer.echo(
            f"The endpoint '{driver.name}' is running and would be stopped first; "
            "'semantic-agent endpoint up' starts it again."
        )

    # `typer.confirm` asks a yes/no question; Enter alone means no.
    if not yes and not typer.confirm("Go on?"):
        typer.echo("Nothing was changed.")
        return

    carry_out(migration)
    typer.echo(f"Done. The project's workspace is {space_dir(root).resolve()}")


@app.command()
def add(
    file: Annotated[
        Path,
        typer.Argument(dir_okay=False, help="An ontology file of yours, in any common OWL format."),
    ],
    name: Annotated[
        str | None,
        typer.Option("--name", help="What to call the ontology. Without it: from the file's name."),
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """Take an ontology file of yours into the project.

    The tool copies the file into the project's workspace and works from
    that copy. Your file is only read: it stays yours, and you can edit,
    move or delete it without changing the project.
    """

    ws = load_workspace(workspace)
    try:
        ws, name = add_ontology(ws, file, name)
        ontology = ws.load_snapshot(name).ontology
    except (StateError, OntologyError) as error:
        fail(str(error))

    typer.echo(
        f"Added ontology '{name}': {len(ontology.classes)} classes, "
        f"{len(ontology.properties)} properties, {len(ontology.individuals)} individuals."
    )
    typer.echo(f"  the tool's copy: {shown_path(ws.ontology_base(name), ws)}")
    typer.echo(
        f"  your file:       {shown_path(ws.ontology_origin(name), ws)}  (only read, never changed)"
    )


@app.command()
def status(workspace: ProjectDir = None) -> None:
    """Validate the workspace manifest and list what it declares.

    Exits with status 1 if the manifest is invalid or an ontology file is missing.
    """

    ws = load_workspace(workspace)
    # resolve() gives the full path. The workspace is the hidden folder in the project.
    typer.echo(f"Project:   {ws.root.resolve()}")
    typer.echo(f"Workspace: {ws.space.resolve()}")

    # List the ontologies, and count the ones whose file does not exist.
    missing_files = 0
    typer.echo(f"Ontologies ({len(ws.config.ontologies)}):")
    for name in sorted(ws.config.ontologies):
        # The file the ontology is read from: the tool's own copy if it
        # has one, and your file otherwise.
        source = ws.ontology_source(name)
        if not source.is_file():
            typer.echo(f"  {name}: {source}  [file not found]")
            missing_files += 1
        elif source == ws.ontology_base(name):
            typer.echo(f"  {name}: {source}  (the tool's copy of {ws.ontology_origin(name)})")
        else:
            typer.echo(f"  {name}: {source}")

    # List the endpoints.
    typer.echo(f"Endpoints ({len(ws.config.endpoints)}):")
    for name in sorted(ws.config.endpoints):
        endpoint = ws.config.endpoints[name]
        typer.echo(f"  {name}: {endpoint.kind} {endpoint.engine} at {endpoint.url}")

    # Report failure at the very end, so the user still sees the full listing.
    if missing_files > 0:
        fail(f"{missing_files} ontology file(s) not found")


@app.command()
def inspect(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    workspace: ProjectDir = None,
) -> None:
    """Read one ontology and list the classes and properties found in it.

    This reads the file directly; the endpoint does not need to be running.
    """

    ws = load_workspace(workspace)
    snapshot = _load_declared_snapshot(ws, name)
    ontology = snapshot.ontology  # the records

    # A short summary first. The fingerprint is long, so show its first 12 characters.
    typer.echo(
        f"{name}: {len(ontology.classes)} classes, {len(ontology.properties)} properties, "
        f"{len(ontology.individuals)} individuals"
    )
    typer.echo(f"Ontology IRI: {ontology.iri or '(none)'}")
    typer.echo(f"Fingerprint: {snapshot.content_hash[:12]}")
    # The two files that hold accepted changes, if there are any.
    if ws.ontology_overlay(name).exists():
        typer.echo(f"Added statements: {ws.ontology_overlay(name)}")
    if ws.ontology_removed(name).exists():
        typer.echo(f"Removed statements: {ws.ontology_removed(name)}")
    if ontology.imports:
        typer.echo("Imports (listed only, not loaded): " + ", ".join(ontology.imports))

    # Each class: one line with its name and IRI, then one indented line for
    # every further fact we know about it. `_print_detail` prints nothing
    # when there is nothing to say.
    typer.echo("Classes:")
    for record in ontology.classes.values():
        flag = "  [deprecated]" if record.deprecated else ""
        typer.echo(f"  {record.label()}  <{record.iri}>{flag}")
        _print_detail("parents", _names(record.parents))
        _print_detail("subclass of", _texts(record.superclass_expressions))
        _print_detail("equivalent to", _texts(record.equivalent_to))
        _print_detail("disjoint with", _names(record.disjoint_with))
        for key in record.keys:
            _print_detail("key", _names(key))

    # Each property: its name, its kind and characteristics, then the details.
    typer.echo("Properties:")
    for prop in ontology.properties.values():
        words = ", ".join([prop.kind, *prop.characteristics])
        flag = "  [deprecated]" if prop.deprecated else ""
        typer.echo(f"  {prop.label()} ({words})  <{prop.iri}>{flag}")
        _print_detail("parents", _names(prop.parents))
        _print_detail("domain", _names(prop.domains) + _texts(prop.domain_expressions))
        _print_detail("range", _names(prop.ranges) + _texts(prop.range_expressions))
        _print_detail("inverse of", _names(prop.inverse_of))
        _print_detail("equivalent to", _names(prop.equivalent_to))
        _print_detail("disjoint with", _names(prop.disjoint_with))
        for chain in prop.chains:
            # "o" is the usual sign for "followed by" in a property chain.
            _print_detail("chain", [" o ".join(_names(chain))])

    typer.echo("Individuals:")
    for individual in ontology.individuals.values():
        typer.echo(f"  {individual.label()}  <{individual.iri}>")
        _print_detail("types", _names(individual.types))


def _names(iris: tuple[str, ...]) -> list[str]:
    """Shorten each IRI to its last part, e.g. ".../people#Person" to "Person"."""

    return [short_name(iri) for iri in iris]


def _texts(expressions: tuple[Expression, ...]) -> list[str]:
    """Turn each formula into readable text, e.g. "reviews some Paper"."""

    return [expression.text() for expression in expressions]


def _print_detail(title: str, items: list[str]) -> None:
    """Print one indented detail line, e.g. "      parents: Person, Agent".

    Nothing is printed when ``items`` is empty.
    """

    if items:
        typer.echo(f"      {title}: " + ", ".join(items))


@app.command()
def schema(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    class_name: Annotated[
        str,
        typer.Argument(metavar="CLASS", help="A class: its IRI, short name or label."),
    ],
    workspace: ProjectDir = None,
) -> None:
    """Print the JSON Schema of the Python class generated for an ontology class.

    The schema lists the fields an object of that class may have and the type
    of each. It is what a language model is given so that it answers in the
    right shape.
    """

    snapshot = _load_declared_snapshot(load_workspace(workspace), name)

    # Find the class the user means. We need exactly one match.
    matches = snapshot.ontology.find_classes(class_name)
    if not matches:
        fail(f"no class '{class_name}' in ontology '{name}'; run 'inspect {name}' to list them")
    if len(matches) > 1:
        candidates = ", ".join(record.iri for record in matches)
        fail(f"'{class_name}' matches several classes; use one of these IRIs: {candidates}")
    record = matches[0]

    # The snapshot already holds a Python class for every ontology class.
    model = snapshot.classes.models[record.iri]

    # indent=2 makes the JSON readable; ensure_ascii=False keeps non-English
    # text (for example Chinese labels) as it is instead of \\u codes.
    typer.echo(json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False))


@app.command()
def export(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    to: Annotated[
        Path,
        typer.Option(
            "--to",
            dir_okay=False,  # it must be a file, not a folder
            help="File to write: .ttl (Turtle), .owl or .rdf (RDF/XML), .nt or .jsonld.",
        ),
    ],
    force: Annotated[bool, typer.Option("--force", help="Replace the file if it exists.")] = False,
    workspace: ProjectDir = None,
) -> None:
    """Write an ontology, together with its accepted changes, as one OWL file.

    The original ontology file is never changed; the export goes to a new file.
    """

    ws = load_workspace(workspace)
    require_declared_ontology(ws, name)

    # Your own file of the ontology is never written to, by this command either.
    origin = ws.ontology_origin(name)
    if origin.exists() and to.resolve() == origin.resolve():
        fail(f"{to} is your own file of '{name}'; export to another file")

    try:
        statements = export_ontology(
            ws.ontology_source(name),
            ws.ontology_overlay(name),
            to,
            removed=ws.ontology_removed(name),
            overwrite=force,
        )
    except OntologyError as error:
        fail(str(error))
    typer.echo(f"Exported {name}: {statements} statements to {to}")


@app.command()
def mcp(workspace: ProjectDir = None) -> None:
    """Offer the tools to a chat program, such as Claude Code, through MCP.

    This command is not meant to be typed by hand. A chat program starts it
    and talks to it over standard input and output. To register it in
    Claude Code, run once:

        claude mcp add semantic-agent -- semantic-agent mcp --project FOLDER
    """

    ws = load_workspace(workspace)
    try:
        # Imported here, not at the top of the file, because the MCP library
        # is an optional extra: the other commands must work without it.
        from semantic_agent.mcp_server import serve
    except ImportError:
        fail("the MCP library is not installed; run 'uv sync --extra mcp'")
    serve(ws)


# ---------------------------------------------------------------------------
# "semantic-agent endpoint ..." commands
# ---------------------------------------------------------------------------


@endpoint_app.command("up")
def endpoint_up(name: EndpointName = None, workspace: ProjectDir = None) -> None:
    """Start managed endpoints and load every declared ontology into them.

    Each ontology goes into its own named graph, replacing what a previous run
    loaded there.
    """

    ws = load_workspace(workspace)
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
        fail("ontology file(s) not found: " + ", ".join(missing))

    # Start each endpoint, then load each ontology into its own graph, then
    # the long-term memory.
    for driver in drivers:
        try:
            _print_status(driver.start())
            for ontology in source_of:
                triples = load_ontology_graph(ws, driver, ontology)
                typer.echo(
                    f"  loaded {ontology}: {triples} triples in <{ontology_graph(ontology)}>"
                )

            report = sync_memory(ws, driver)
            typer.echo(
                f"  long-term memory: {report.verified} verified block version(s), "
                f"{report.decided} decided proposal(s)"
            )
        except SemanticAgentError as error:
            fail(str(error))


@endpoint_app.command("down")
def endpoint_down(name: EndpointName = None, workspace: ProjectDir = None) -> None:
    """Stop managed endpoints. Their stored data is kept."""

    for driver in _drivers(load_workspace(workspace), name):
        _print_status(driver.stop())


@endpoint_app.command("status")
def endpoint_status(name: EndpointName = None, workspace: ProjectDir = None) -> None:
    """Show whether managed endpoints are running."""

    for driver in _drivers(load_workspace(workspace), name):
        _print_status(driver.status())
