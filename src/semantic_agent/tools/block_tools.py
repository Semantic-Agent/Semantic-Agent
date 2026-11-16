"""Tools for taking and reading blocks.

A block is a recorded piece of an ontology (see the ``blocks/`` folder). It
is how an agent reads an ontology in detail: as Turtle, small enough to
fit in a prompt, with an id it can refer to later.

* ``get_block_about``     everything the ontology says about one thing
* ``get_block_mentions``  the statements elsewhere that refer to it
* ``get_block_lines``     a span of lines of the ontology's file
* ``get_block_query``     the result of a SPARQL query
* ``combine_blocks``      join several blocks into one
* ``show_block``          read a block that was taken before
* ``list_blocks``         list the blocks that are kept

Taking a block keeps a record of it in the workspace, but changes no
ontology, so all of these count as reading.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field

from semantic_agent.blocks import (
    BlockStore,
    Selector,
    block_as_text,
    fetch_block,
    form_in_words,
    lines_selector,
)
from semantic_agent.ontology import read_records
from semantic_agent.tools.ontology_tools import find_one_thing
from semantic_agent.tools.registry import Arguments, Tool, ToolContext, ToolError

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from rdflib import Graph

# Descriptions that several arguments share.
_ONTOLOGY = "Name of the ontology."
_ENTITY = "A class, property or individual: its IRI, the last part of its IRI, or a label."
_NOTE = "Why you are taking this block. Kept with the block's record."


# ---------------------------------------------------------------------------
# A helper: carry out a recipe and write the block as text
# ---------------------------------------------------------------------------


def _fetch_as_text(
    context: ToolContext,
    ontology_name: str,
    graph: Graph,
    fingerprint: str,
    selector: Selector,
    note: str,
) -> str:
    """Carry out a recipe on an ontology, keep the block, and return it as text."""

    workspace = context.workspace
    block, outcome = fetch_block(
        BlockStore(workspace.blocks_dir),
        ontology_name,
        graph,
        fingerprint,
        selector,
        workspace.root,
        created_by=context.caller,
        note=note,
    )
    return block_as_text(block, block.latest, outcome)


# ---------------------------------------------------------------------------
# get_block_about and get_block_mentions
# ---------------------------------------------------------------------------


class EntityBlockArguments(Arguments):
    """The arguments of ``get_block_about`` and ``get_block_mentions``."""

    ontology: str = Field(description=_ONTOLOGY)
    entity: str = Field(description=_ENTITY)
    note: str = Field(default="", description=_NOTE)


def get_block_about(context: ToolContext, arguments: EntityBlockArguments) -> str:
    """Take the block that holds everything the ontology says about one thing."""

    return _entity_block(context, arguments, "entity")


def get_block_mentions(context: ToolContext, arguments: EntityBlockArguments) -> str:
    """Take the block of the statements elsewhere that refer to one thing."""

    return _entity_block(context, arguments, "mentions")


def _entity_block(
    context: ToolContext, arguments: EntityBlockArguments, kind: Literal["entity", "mentions"]
) -> str:
    """Take one of the two blocks that are about a named thing."""

    graph, fingerprint = context.workspace.load_graph(arguments.ontology)
    # The records are only needed to find the thing by its name or label.
    records = read_records(graph, fingerprint)
    iri = find_one_thing(records, arguments.entity, arguments.ontology)

    selector = Selector(kind=kind, iri=iri)
    return _fetch_as_text(context, arguments.ontology, graph, fingerprint, selector, arguments.note)


# ---------------------------------------------------------------------------
# get_block_lines
# ---------------------------------------------------------------------------


class GetBlockLinesArguments(Arguments):
    ontology: str = Field(description=_ONTOLOGY)
    first_line: int = Field(ge=1, description="First line of the span, counting from 1.")
    last_line: int = Field(ge=1, description="Last line of the span; it is included.")
    note: str = Field(default="", description=_NOTE)


def get_block_lines(context: ToolContext, arguments: GetBlockLinesArguments) -> str:
    """Take the block of the statements written in a span of lines of the ontology's file."""

    if arguments.last_line < arguments.first_line:
        msg = "last_line must not be smaller than first_line"
        raise ToolError(msg)

    workspace = context.workspace
    graph, fingerprint = workspace.load_graph(arguments.ontology)
    selector = lines_selector(
        workspace, arguments.ontology, arguments.first_line, arguments.last_line
    )
    return _fetch_as_text(context, arguments.ontology, graph, fingerprint, selector, arguments.note)


# ---------------------------------------------------------------------------
# get_block_query
# ---------------------------------------------------------------------------


class GetBlockQueryArguments(Arguments):
    ontology: str = Field(description=_ONTOLOGY)
    query: str = Field(
        description=(
            "A SPARQL query: CONSTRUCT or DESCRIBE for statements, SELECT for a table. "
            "Declare the prefixes you use, or write full IRIs."
        )
    )
    note: str = Field(default="", description=_NOTE)


def get_block_query(context: ToolContext, arguments: GetBlockQueryArguments) -> str:
    """Take the block that a SPARQL query gives on an ontology."""

    graph, fingerprint = context.workspace.load_graph(arguments.ontology)
    selector = Selector(kind="query", query=arguments.query)
    return _fetch_as_text(context, arguments.ontology, graph, fingerprint, selector, arguments.note)


# ---------------------------------------------------------------------------
# combine_blocks
# ---------------------------------------------------------------------------


class CombineBlocksArguments(Arguments):
    blocks: list[str] = Field(
        min_length=2, description="The ids of the blocks to join, such as b-0d0162bffa."
    )
    note: str = Field(default="", description=_NOTE)


def combine_blocks(context: ToolContext, arguments: CombineBlocksArguments) -> str:
    """Join several blocks of the same ontology into one new block."""

    store = BlockStore(context.workspace.blocks_dir)
    # A block may be named "id" or "id@version"; only the id matters here.
    parts = [store.get(reference.partition("@")[0]) for reference in arguments.blocks]

    ontologies = sorted({part.ontology for part in parts})
    if len(ontologies) != 1:
        msg = "blocks of different ontologies cannot be combined: " + ", ".join(ontologies)
        raise ToolError(msg)
    ontology_name = ontologies[0]

    # The recipe of the new block is simply the recipes of its parts.
    selector = Selector(kind="union", parts=tuple(part.selector for part in parts))
    graph, fingerprint = context.workspace.load_graph(ontology_name)
    return _fetch_as_text(context, ontology_name, graph, fingerprint, selector, arguments.note)


# ---------------------------------------------------------------------------
# show_block and list_blocks
# ---------------------------------------------------------------------------


class ShowBlockArguments(Arguments):
    block: str = Field(
        description=(
            "The id of a block, such as b-0d0162bffa. "
            "Add @version, as in b-0d0162bffa@dac37eb2, for an earlier version."
        )
    )


def show_block(context: ToolContext, arguments: ShowBlockArguments) -> str:
    """Return a block as it was stored. The ontology is not read again."""

    block_id, _, version = arguments.block.partition("@")
    block = BlockStore(context.workspace.blocks_dir).get(block_id)
    shown = block.version(version) if version else block.latest

    text = block_as_text(block, shown)
    if len(block.versions) > 1:
        versions = ", ".join(each.version for each in block.versions)
        text += f"\nAll versions, oldest first: {versions}"
    return text


class ListBlocksArguments(Arguments):
    ontology: str | None = Field(default=None, description="Only blocks of this ontology.")
    about: str | None = Field(
        default=None, description="Only blocks about the thing with this full IRI."
    )


def list_blocks(context: ToolContext, arguments: ListBlocksArguments) -> str:
    """List the blocks that are kept in the workspace, one per line."""

    lines = []
    for block in BlockStore(context.workspace.blocks_dir).all():
        if arguments.ontology is not None and block.ontology != arguments.ontology:
            continue
        if arguments.about is not None and arguments.about not in block.about:
            continue
        latest = block.latest
        line = (
            f"{block.id}@{latest.version}  {block.ontology}  {form_in_words(latest)}  {block.title}"
        )
        # Say so if any version of the block is in long-term memory.
        if any(version.verified for version in block.versions):
            line += "  [verified]"
        lines.append(line)

    if not lines:
        return "No blocks."
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

# What a model needs to know about every block it is handed.
_ABOUT_BLOCKS = (
    "The block is returned as Turtle, with a first line such as "
    "'Block b-0d0162bffa@dac37eb2': the part before @ is the block's id, "
    "the part after it the version of its content. "
)

TOOLS = [
    Tool(
        name="get_block_about",
        group="blocks",
        effect="read",
        description=(
            "Take the block of everything the ontology says about one class, "
            "property or individual, with its formulas (restrictions) whole. "
            + _ABOUT_BLOCKS
            + "Use this to read a thing in full, or before rewriting it with "
            "propose_replace."
        ),
        parameters=EntityBlockArguments,
        handler=get_block_about,
    ),
    Tool(
        name="get_block_mentions",
        group="blocks",
        effect="read",
        description=(
            "Take the block of the statements elsewhere in the ontology that refer "
            "to one thing, such as its subclasses' parent links, domains and "
            "ranges that name it, formulas that contain it, and uses of a "
            "property. " + _ABOUT_BLOCKS + "Use this to see what depends on a thing "
            "before changing or removing it."
        ),
        parameters=EntityBlockArguments,
        handler=get_block_mentions,
    ),
    Tool(
        name="get_block_lines",
        group="blocks",
        effect="read",
        description=(
            "Take the block of the statements written in a span of lines of the "
            "ontology's own file. If the span does not hold whole statements, "
            "the block is the plain text of the lines and is read-only. "
            + _ABOUT_BLOCKS
            + "Use this to see the file as its author wrote it, comments included."
        ),
        parameters=GetBlockLinesArguments,
        handler=get_block_lines,
    ),
    Tool(
        name="get_block_query",
        group="blocks",
        effect="read",
        description=(
            "Take the block that a SPARQL query gives on one ontology. "
            "CONSTRUCT and DESCRIBE give statements; SELECT gives a table, "
            "which is read-only. The query runs on the ontology alone; SERVICE "
            "is refused. " + _ABOUT_BLOCKS + "Use this for anything the other "
            "block tools cannot express, such as all subclasses of a class."
        ),
        parameters=GetBlockQueryArguments,
        handler=get_block_query,
    ),
    Tool(
        name="combine_blocks",
        group="blocks",
        effect="read",
        description=(
            "Join several blocks of the same ontology into one new block, for "
            "example a class together with its parent. " + _ABOUT_BLOCKS
        ),
        parameters=CombineBlocksArguments,
        handler=combine_blocks,
    ),
    Tool(
        name="show_block",
        group="blocks",
        effect="read",
        description=(
            "Return a block that was taken before, as it was stored, without "
            "reading the ontology again. Use the get_block tools instead when "
            "you need the content as it is now."
        ),
        parameters=ShowBlockArguments,
        handler=show_block,
    ),
    Tool(
        name="list_blocks",
        group="blocks",
        effect="read",
        description=(
            "List the blocks kept in the workspace, one per line: id and "
            "version, ontology, what the block holds, and its title."
        ),
        parameters=ListBlocksArguments,
        handler=list_blocks,
    ),
]
