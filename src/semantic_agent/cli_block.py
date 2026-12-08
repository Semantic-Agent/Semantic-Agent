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
    semantic-agent block write --text "..."           write down something learned
    semantic-agent block revise ID --text "..."       give a written block a new version
    semantic-agent block verify ID                    keep a version in long-term memory
    semantic-agent block unverify ID                  take it out of long-term memory again

``block get``, ``block show`` and ``block list`` do no work of their own:
each runs its tool (``tools/block_tools.py``) and prints what it gives
(``run_tool`` in ``cli_common.py``), so a command and its tool cannot come
to differ. ``block get`` stands for four tools, one for each of its ways.
What such a command still does itself is to read what was typed: that
exactly one way is chosen, and that "480-512" is a span of lines. The
other commands are still written out here.

Every block that is taken is kept, as a file in the workspace's ``blocks/``
folder. Blocks are working material: the short-term memory of the workspace.
Verifying a block moves it into long-term memory, the endpoint (see the
``memory/`` folder). None of these commands changes an ontology.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from semantic_agent.blocks import (
    BlockError,
    BlockStore,
    Selector,
    block_as_text,
    fetch_block,
    revise_block,
    unverify_block,
    verify_block,
    write_block,
)
from semantic_agent.cli_common import (
    ByName,
    ProjectDir,
    fail,
    load_workspace,
    person_name,
    run_tool,
)
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import LockError, project_lock
from semantic_agent.memory import refresh_running_endpoints
from semantic_agent.ontology import Ontology, read_records
from semantic_agent.ontology.formats import NOT_UTF_8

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
    workspace: ProjectDir = None,
) -> None:
    """Take a block from an ontology, print it, and keep its record.

    Give exactly one of --about, --mentions, --lines and --query.
    """

    # Exactly one of the four ways must be chosen.
    chosen = [option for option in (about, mentions, lines, query) if option is not None]
    if len(chosen) != 1:
        fail("give exactly one of --about, --mentions, --lines and --query")

    # A span of lines is typed as one word, "480-512"; the tool takes two
    # numbers. What is wrong with the word is said here, in the words typed.
    first_line, last_line = 0, 0
    if lines is not None:
        first_line, last_line = _span_of_lines(lines)

    ws = load_workspace(workspace)

    # The work is the tool's: each of the four ways has a tool of its own
    # (see tools/block_tools.py). An ontology, a thing or a line that is not
    # there is printed as an error and ends the command with status 1.
    if about is not None:
        run_tool(ws, "get_block_about", ontology=name, entity=about, note=note)
    elif mentions is not None:
        run_tool(ws, "get_block_mentions", ontology=name, entity=mentions, note=note)
    elif lines is not None:
        run_tool(
            ws,
            "get_block_lines",
            ontology=name,
            first_line=first_line,
            last_line=last_line,
            note=note,
        )
    else:
        run_tool(ws, "get_block_query", ontology=name, query=query, note=note)


@block_app.command("combine")
def block_combine(
    block_ids: Annotated[list[str], typer.Argument(help="The ids of the blocks to join.")],
    note: Annotated[str, typer.Option("--note", help="Why this block is taken.")] = "",
    workspace: ProjectDir = None,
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
    block: Annotated[
        str,
        typer.Argument(
            help="The id of a block, such as b-0d0162bffa, or id@version, as 'block list' has it."
        ),
    ],
    version: Annotated[
        str | None,
        typer.Option("--version", help="Show this earlier version instead of the latest."),
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """Print a kept block: its record, its versions and its content.

    This shows what is stored; the ontology is not read. Use "block refresh"
    to find out whether the block is still up to date.

    An earlier version is named in one of two ways: after the id, as in
    b-0d0162bffa@dac37eb2, or with --version.
    """

    # The tool takes a version after the id. A version given with --version
    # is written that way for it. Given both ways, which one is meant?
    if version is not None:
        if "@" in block:
            fail("give the version once: as ID@VERSION, or with --version")
        block = f"{block}@{version}"

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/block_tools.py). A block or a
    # version that is not there is printed as an error and ends the command
    # with status 1.
    run_tool(ws, "show_block", block=block)


@block_app.command("list")
def block_list(
    ontology: Annotated[
        str | None, typer.Option("--ontology", help="Only blocks of this ontology.")
    ] = None,
    about: Annotated[
        str | None, typer.Option("--about", help="Only blocks about the thing with this IRI.")
    ] = None,
    workspace: ProjectDir = None,
) -> None:
    """List the blocks that are kept in the workspace, one per line."""

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/block_tools.py).
    run_tool(ws, "list_blocks", ontology=ontology, about=about)


@block_app.command("refresh")
def block_refresh(
    block_id: Annotated[str, typer.Argument(help="The id of a block, such as b-0d0162bffa.")],
    workspace: ProjectDir = None,
) -> None:
    """Fetch a block again, to see whether the ontology still says the same.

    If the content has changed, the new content is kept as a new version of
    the block. A new version is also kept when the content reads the same
    but the block can no longer be rewritten: lines of the file, or the
    result of a query, can go on saying the same after their statements
    were taken out of the ontology. The earlier versions stay.
    """

    ws = load_workspace(workspace)
    try:
        block = BlockStore(ws.blocks_dir).get(block_id)
    except BlockError as error:
        fail(str(error))

    graph, fingerprint, _records = _load_ontology(ws, block.ontology)
    _fetch_and_print(ws, block.ontology, graph, fingerprint, block.selector, note="")


# Options shared by "block write" and "block revise".
TextOption = Annotated[str | None, typer.Option("--text", help="What was learned, in plain words.")]
StatementsOption = Annotated[
    Path | None,
    typer.Option(
        "--statements",
        dir_okay=False,  # it must be a file, not a folder
        help="A Turtle file holding facts. Give this or --text, not both.",
    ),
]


@block_app.command("write")
def block_write(
    text: TextOption = None,
    statements: StatementsOption = None,
    ontology: Annotated[
        str | None,
        typer.Option("--ontology", help="The ontology it is about. Leave out for the workspace."),
    ] = None,
    about: Annotated[
        list[str] | None,
        typer.Option("--about", help="A thing it is about (IRI, short name or label). Repeatable."),
    ] = None,
    based_on: Annotated[
        list[str] | None,
        typer.Option("--based-on", help="A block it rests on, by id or id@version. Repeatable."),
    ] = None,
    note: Annotated[str, typer.Option("--note", help="Why this is written down.")] = "",
    workspace: ProjectDir = None,
) -> None:
    """Write a block: record something that was learned.

    A written block holds what no ontology says: a lesson, a fact, a
    preference. Give --text or --statements. It is working material until
    it is verified with "block verify".
    """

    ws = load_workspace(workspace)

    # With an ontology, each --about name is turned into the IRI it names.
    graph = None
    things = list(about or [])
    if ontology is not None:
        graph, _fingerprint, records = _load_ontology(ws, ontology)
        things = [_find_one_thing(records, name, ontology) for name in things]
    elif things:
        fail("--about needs --ontology: say which ontology those things belong to")

    try:
        block = write_block(
            BlockStore(ws.blocks_dir),
            about=things,
            text=text or "",
            statements=_read_file(statements),
            ontology=ontology or "",
            graph=graph,
            based_on=based_on or [],
            note=note,
        )
    except (BlockError, LockError) as error:
        fail(str(error))
    typer.echo(block_as_text(block, block.latest, "written"))


@block_app.command("revise")
def block_revise(
    block_id: Annotated[str, typer.Argument(help="The id of a written block.")],
    text: TextOption = None,
    statements: StatementsOption = None,
    workspace: ProjectDir = None,
) -> None:
    """Give a written block a new version. The earlier versions are kept."""

    ws = load_workspace(workspace)
    store = BlockStore(ws.blocks_dir)
    try:
        stored = store.get(block_id.partition("@")[0])
        graph = None
        if stored.ontology:
            graph, _fingerprint, _records = _load_ontology(ws, stored.ontology)
        block = revise_block(
            store, block_id, text=text or "", statements=_read_file(statements), graph=graph
        )
    except (BlockError, LockError) as error:
        fail(str(error))
    typer.echo(block_as_text(block, block.latest, "new version"))


@block_app.command("verify")
def block_verify(
    block: Annotated[
        str,
        typer.Argument(help="The id of a block, or id@version. Without a version: the latest."),
    ],
    by: ByName = None,
    workspace: ProjectDir = None,
) -> None:
    """Verify a block: keep this version of it in long-term memory.

    Blocks are working material. A verified version is stored in the
    endpoint, where it can be asked with "memory query". If an endpoint is
    running it is updated at once; otherwise at the next "endpoint up".
    """

    ws = load_workspace(workspace)
    try:
        who = person_name(ws, by, otherwise="command line")
        # One program changes a project at a time (see lock.py).
        with project_lock(ws.space):
            verified, version = verify_block(BlockStore(ws.blocks_dir), block, by=who)
    except (BlockError, LockError) as error:
        fail(str(error))

    typer.echo(f"Verified {verified.id}@{version.version}: {verified.title}")
    _sync_and_report(ws)


@block_app.command("unverify")
def block_unverify(
    block: Annotated[
        str,
        typer.Argument(help="The id of a block, or id@version. Without a version: the latest."),
    ],
    workspace: ProjectDir = None,
) -> None:
    """Take a verified version of a block out of long-term memory again.

    The block itself stays; it goes back to being working material.
    """

    ws = load_workspace(workspace)
    try:
        # One program changes a project at a time (see lock.py). The endpoint
        # is brought up to date inside the same lock: no other program gets
        # in between while the endpoint still says "verified".
        with project_lock(ws.space):
            unverified, version = unverify_block(BlockStore(ws.blocks_dir), block)
            typer.echo(f"No longer verified: {unverified.id}@{version.version}: {unverified.title}")
            _sync_and_report(ws)
    except (BlockError, LockError) as error:
        fail(str(error))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_file(path: Path | None) -> str:
    """Return the text of a file, or "" if no file was named."""

    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        fail(f"cannot read {path}: {error.strerror or error}")
    except UnicodeDecodeError:
        fail(f"cannot read {path}: {NOT_UTF_8}")


def _sync_and_report(workspace: Workspace) -> None:
    """Bring every running endpoint up to date, and say what happened."""

    try:
        reports = refresh_running_endpoints(workspace)
    except SemanticAgentError as error:
        # The mark is saved; only the copy in the endpoint is behind.
        typer.echo(f"The endpoint could not be updated ({error}); run 'memory sync' later.")
        return

    if not reports:
        typer.echo("No endpoint is running; long-term memory is updated by 'endpoint up'.")
    for name, report in reports.items():
        typer.echo(f"Endpoint '{name}' now holds {report.verified} verified block version(s).")


def _load_ontology(workspace: Workspace, name: str) -> tuple[Graph, str, Ontology]:
    """Read the ontology called ``name``: its statements, fingerprint and records.

    The statements (an rdflib graph) are what blocks are taken from. The
    records are only used to find a thing by its short name or label.

    Stops with a readable error if the ontology is not declared or cannot be read.
    """

    try:
        graph, fingerprint = workspace.load_graph(name)
    except SemanticAgentError as error:
        # The ontology is not declared, or its file cannot be read.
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


def _span_of_lines(span: str) -> tuple[int, int]:
    """Read a span such as "480-512" as its first and its last line.

    Stops with a readable error if the word is not a span, or is one that
    no file can have. Whether the file has these lines, the tool finds out.
    """

    match = _LINE_SPAN.match(span)
    if match is None:
        fail(f"--lines must look like 480-512, not '{span}'")
    first_line, last_line = int(match.group(1)), int(match.group(2))
    if first_line < 1:
        fail(f"--lines {span}: lines are counted from 1")
    if last_line < first_line:
        fail(f"--lines {span}: the last line must not be smaller than the first")
    return first_line, last_line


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
    except (BlockError, LockError) as error:
        fail(str(error))

    typer.echo(block_as_text(block, block.latest, outcome))
