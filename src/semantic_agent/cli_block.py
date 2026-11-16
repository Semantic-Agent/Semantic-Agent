"""The ``semantic-agent block ...`` commands.

A block is a recorded piece of an ontology (see the ``blocks/`` folder and
``semantic-agent-blocks-design.md``). These commands take blocks, show them,
list them, and check whether they are still up to date::

    semantic-agent block get NAME --about THING       everything about one thing
    semantic-agent block get NAME --mentions THING    what refers to it
    semantic-agent block get NAME --lines 480-512     a span of the ontology's file
    semantic-agent block get NAME --query "..."       the result of a SPARQL query
    semantic-agent block combine ID ID ...            join blocks into one
    semantic-agent block show ID                      print a block and its record
    semantic-agent block list                         list the blocks that are kept
    semantic-agent block refresh ID                   fetch it again; add a version if it changed

Every block that is taken is kept, as a file in the workspace's ``blocks/``
folder. These commands only read the ontology; none of them changes it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from semantic_agent.blocks import (
    Block,
    BlockError,
    BlockStore,
    BlockVersion,
    Selector,
    fetch_block,
    file_fingerprint,
)
from semantic_agent.cli_common import (
    WorkspaceDir,
    fail,
    load_workspace,
    require_declared_ontology,
)
from semantic_agent.ontology import Ontology, OntologyError, load_graph, read_records

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from rdflib import Graph

    from semantic_agent.workspace import Workspace

# The group of sub-commands. `cli.py` attaches it to the main application.
block_app = typer.Typer(
    help="Take, show and list blocks: recorded pieces of an ontology.",
    no_args_is_help=True,
)

# How a span of lines is written on the command line: two numbers with a
# dash between them, such as "480-512".
_LINE_SPAN = re.compile(r"^(\d+)-(\d+)$")


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------


@block_app.command("get")
def block_get(
    name: Annotated[str, typer.Argument(help="Name of an ontology declared in the manifest.")],
    about: Annotated[
        str | None,
        typer.Option("--about", help="Everything about this thing (IRI, short name or label)."),
    ] = None,
    mentions: Annotated[
        str | None,
        typer.Option("--mentions", help="The statements elsewhere that refer to this thing."),
    ] = None,
    lines: Annotated[
        str | None,
        typer.Option("--lines", help="A span of lines of the ontology's file, such as 480-512."),
    ] = None,
    query: Annotated[
        str | None,
        typer.Option("--query", help="A SPARQL query (CONSTRUCT, DESCRIBE or SELECT)."),
    ] = None,
    note: Annotated[str, typer.Option("--note", help="Why this block is taken.")] = "",
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Take a block from an ontology, print it, and keep its record.

    Give exactly one of --about, --mentions, --lines and --query.
    """

    # Exactly one of the four ways must be chosen.
    chosen = [option for option in (about, mentions, lines, query) if option is not None]
    if len(chosen) != 1:
        fail("give exactly one of --about, --mentions, --lines and --query")

    ws = load_workspace(workspace)
    graph, fingerprint, records = _load_ontology(ws, name)

    # Turn the chosen option into a recipe (a Selector).
    if about is not None:
        selector = Selector(kind="entity", iri=_find_one_thing(records, about, name))
    elif mentions is not None:
        selector = Selector(kind="mentions", iri=_find_one_thing(records, mentions, name))
    elif lines is not None:
        selector = _lines_selector(ws, name, lines)
    else:
        selector = Selector(kind="query", query=query or "")

    _fetch_and_print(ws, name, graph, fingerprint, selector, note)


@block_app.command("combine")
def block_combine(
    block_ids: Annotated[list[str], typer.Argument(help="The ids of the blocks to join.")],
    note: Annotated[str, typer.Option("--note", help="Why this block is taken.")] = "",
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Join several blocks of the same ontology into one new block."""

    ws = load_workspace(workspace)
    store = BlockStore(ws.blocks_dir)

    try:
        blocks = [store.get(block_id) for block_id in block_ids]
    except BlockError as error:
        fail(str(error))

    # All parts must come from the same ontology.
    ontologies = sorted({block.ontology for block in blocks})
    if len(ontologies) != 1:
        fail("blocks of different ontologies cannot be combined: " + ", ".join(ontologies))
    name = ontologies[0]

    # The recipe of the new block is simply the recipes of its parts.
    selector = Selector(kind="union", parts=tuple(block.selector for block in blocks))

    graph, fingerprint, _records = _load_ontology(ws, name)
    _fetch_and_print(ws, name, graph, fingerprint, selector, note)


@block_app.command("show")
def block_show(
    block_id: Annotated[str, typer.Argument(help="The id of a block, such as b-0d0162bffa.")],
    version: Annotated[
        str | None,
        typer.Option("--version", help="Show this earlier version instead of the latest."),
    ] = None,
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Print a kept block: its record, its versions and its content.

    This shows what is stored; the ontology is not read. Use "block refresh"
    to find out whether the block is still up to date.
    """

    ws = load_workspace(workspace)
    try:
        block = BlockStore(ws.blocks_dir).get(block_id)
        shown = block.latest if version is None else block.version(version)
    except BlockError as error:
        fail(str(error))

    _print_block(block, shown)

    # The history, when there is more than one version.
    if len(block.versions) > 1:
        typer.echo("")
        typer.echo("All versions, oldest first:")
        for each in block.versions:
            taken = each.captured_at.strftime("%Y-%m-%d %H:%M")
            typer.echo(f"  {each.version}  taken {taken}  ({_describe_form(each)})")


@block_app.command("list")
def block_list(
    ontology: Annotated[
        str | None, typer.Option("--ontology", help="Only blocks of this ontology.")
    ] = None,
    about: Annotated[
        str | None, typer.Option("--about", help="Only blocks about the thing with this IRI.")
    ] = None,
    workspace: WorkspaceDir = Path("."),
) -> None:
    """List the blocks that are kept in the workspace, one per line."""

    ws = load_workspace(workspace)
    try:
        blocks = BlockStore(ws.blocks_dir).all()
    except BlockError as error:
        fail(str(error))

    shown = 0
    for block in blocks:
        if ontology is not None and block.ontology != ontology:
            continue
        if about is not None and about not in block.about:
            continue
        latest = block.latest
        typer.echo(
            f"{block.id}@{latest.version}  {block.ontology}  "
            f"{_describe_form(latest)}  {block.title}"
        )
        shown += 1

    if shown == 0:
        typer.echo("No blocks.")


@block_app.command("refresh")
def block_refresh(
    block_id: Annotated[str, typer.Argument(help="The id of a block, such as b-0d0162bffa.")],
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Fetch a block again, to see whether the ontology still says the same.

    If the content has changed, the new content is kept as a new version of
    the block. The earlier versions stay.
    """

    ws = load_workspace(workspace)
    try:
        block = BlockStore(ws.blocks_dir).get(block_id)
    except BlockError as error:
        fail(str(error))

    graph, fingerprint, _records = _load_ontology(ws, block.ontology)
    _fetch_and_print(ws, block.ontology, graph, fingerprint, block.selector, note="")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_ontology(workspace: Workspace, name: str) -> tuple[Graph, str, Ontology]:
    """Read the ontology called ``name``: its statements, fingerprint and records.

    The statements (an rdflib graph) are what blocks are taken from. The
    records are only used to find a thing by its short name or label.

    Stops with a readable error if the ontology is not declared or cannot be read.
    """

    require_declared_ontology(workspace, name)
    try:
        graph, fingerprint = load_graph(
            workspace.ontology_source(name),
            workspace.ontology_overlay(name),
            workspace.ontology_removed(name),
        )
    except OntologyError as error:
        fail(str(error))
    return graph, fingerprint, read_records(graph, fingerprint)


def _find_one_thing(records: Ontology, text: str, name: str) -> str:
    """Return the IRI of the one thing that ``text`` names.

    ``text`` may be an IRI, a short name or a label. Stops with a readable
    error if nothing, or more than one thing, matches.
    """

    matches = records.find_iris(text)
    if not matches:
        fail(f"nothing called '{text}' in ontology '{name}'; try 'inspect {name}'")
    if len(matches) > 1:
        fail(f"'{text}' matches several things; use one of these IRIs: " + ", ".join(matches))
    return matches[0]


def _lines_selector(workspace: Workspace, name: str, span: str) -> Selector:
    """Build the recipe for a span of lines of the ontology's own file."""

    match = _LINE_SPAN.match(span)
    if match is None:
        fail(f"--lines must look like 480-512, not '{span}'")
    first_line = int(match.group(1))
    last_line = int(match.group(2))

    source = workspace.ontology_source(name)
    try:
        content = source.read_bytes()
    except OSError as error:
        fail(f"cannot read {source}: {error.strerror or error}")

    return Selector(
        kind="lines",
        # The recipe stores the file's path relative to the workspace folder,
        # so that it still works when the workspace is moved or shared.
        # `as_posix()` writes the path with "/" on every system.
        file=Path(os.path.relpath(source, workspace.root)).as_posix(),
        first_line=first_line,
        last_line=last_line,
        file_fingerprint=file_fingerprint(content),
    )


def _fetch_and_print(
    workspace: Workspace,
    name: str,
    graph: Graph,
    fingerprint: str,
    selector: Selector,
    note: str,
) -> None:
    """Carry out a recipe, keep the block, and print it."""

    store = BlockStore(workspace.blocks_dir)
    try:
        block, outcome = fetch_block(
            store, name, graph, fingerprint, selector, workspace.root, note=note
        )
    except BlockError as error:
        fail(str(error))

    _print_block(block, block.latest, outcome)


def _print_block(block: Block, version: BlockVersion, outcome: str = "") -> None:
    """Print a block: a few lines about it, an empty line, then its content."""

    heading = f"Block {block.id}@{version.version}"
    if outcome:
        heading += f"  ({outcome})"
    typer.echo(heading)
    typer.echo(f"  title:    {block.title}")
    typer.echo(f"  ontology: {block.ontology} (fingerprint {version.ontology_fingerprint[:12]})")
    typer.echo(f"  recipe:   {block.selector.describe()}")
    if block.about:
        typer.echo("  about:    " + ", ".join(block.about))
    typer.echo(f"  form:     {_describe_form(version)}")
    if block.note:
        typer.echo(f"  note:     {block.note}")
    typer.echo("")
    typer.echo(version.content)


def _describe_form(version: BlockVersion) -> str:
    """Say in a few words what a version holds, e.g. "25 statements, can be rewritten"."""

    if version.form == "statements":
        if version.editable:
            return f"{version.statement_count} statements, can be rewritten"
        return f"{version.statement_count} statements, read-only"
    if version.form == "table":
        return "a table, read-only"
    return "plain text, read-only"
