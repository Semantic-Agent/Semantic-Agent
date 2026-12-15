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
* ``refresh_block``       take a block again, to see whether it has changed
* ``list_blocks``         list the blocks that are kept
* ``write_block``         record something learned: a lesson, or facts
* ``revise_block``        give a written block a new version
* ``verify_block``        keep a version in long-term memory; for a model, only as the user allows
* ``unverify_block``      take it out again; for a model, only as the user allows

Taking a block keeps a record of it in the workspace, but changes no
ontology, so it counts as reading. Writing a block adds working material of
the caller's own. Blocks are the short-term memory.

The last two decide: they put a version into long-term memory, or take it
out. That is the user's decision. A model that calls one of them is run
only after the user's yes (the level "ask", see ``levels.py`` and
``registry.py``), and where nobody can be asked it is not run at all. The
user's own commands, ``block verify`` and ``block unverify``, run the same
tools without a question: typing the command is the decision.

In a chat that its user switched to auto mode, the assistant runs the two at
its own judgement (the level "judge"). A verification is then written down
as the assistant's, with its reason, and ``block show`` says so.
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
    revise_block,
    unverify_block,
    verify_block,
    version_to_unverify,
    version_to_verify,
    write_block,
)
from semantic_agent.errors import SemanticAgentError
from semantic_agent.lock import project_lock
from semantic_agent.memory import refresh_running_endpoints
from semantic_agent.ontology import read_records
from semantic_agent.tools.ontology_tools import find_one_thing, notes_about
from semantic_agent.tools.registry import Arguments, Question, Tool, ToolContext, ToolError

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
    iri = find_one_thing(context, records, arguments.entity, arguments.ontology)

    selector = Selector(kind=kind, iri=iri)
    text = _fetch_as_text(context, arguments.ontology, graph, fingerprint, selector, arguments.note)
    if kind == "entity":
        # Tell the reader what has been written about this thing before.
        text += notes_about(context, iri)
    return text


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
    """Return a block as it was stored. The ontology is not read again.

    A block with more than one version is followed by its history: one line
    for each version, with the time it was taken and what it holds.
    """

    block_id, _, version = arguments.block.partition("@")
    block = BlockStore(context.workspace.blocks_dir).get(block_id)
    shown = block.version(version) if version else block.latest

    lines = [block_as_text(block, shown)]
    if len(block.versions) > 1:
        lines.append("")
        lines.append("All versions, oldest first:")
        for each in block.versions:
            taken = each.captured_at.strftime("%Y-%m-%d %H:%M")
            lines.append(f"  {each.version}  taken {taken}  ({form_in_words(each)})")
    return "\n".join(lines)


class RefreshBlockArguments(Arguments):
    block: str = Field(description="The id of a block, such as b-0d0162bffa.")


def refresh_block(context: ToolContext, arguments: RefreshBlockArguments) -> str:
    """Take a block again with its own recipe, and say whether its content has changed.

    A block remembers the recipe it was taken with (its selector). This
    carries that recipe out on the ontology as it is now. If the content
    differs from the latest version, it is kept as a new version; the
    earlier versions stay. It is what ``block refresh`` does in the terminal.
    """

    # A block may be named "id" or "id@version"; a refresh is always of the block.
    block_id = arguments.block.partition("@")[0]
    block = BlockStore(context.workspace.blocks_dir).get(block_id)

    graph, fingerprint = context.workspace.load_graph(block.ontology)
    # The first line of the text ends with "(unchanged)" or "(new version)".
    return _fetch_as_text(context, block.ontology, graph, fingerprint, block.selector, note="")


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
        # Say so if the version shown is verified, and so in long-term memory.
        # A verified version with other content, such as an earlier one, is
        # not what this line shows, and does not count.
        if any(version.verified for version in block.versions if version.version == latest.version):
            line += "  [verified]"
        lines.append(line)

    if not lines:
        return "No blocks."
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# write_block and revise_block
# ---------------------------------------------------------------------------


# Added to what the two tools return to a model, so that it knows where its
# writing stands. A person at the terminal is not told: it is their own
# decision that the sentence speaks of.
_HOW_IT_IS_KEPT = (
    "\n\nThis is working material. It is kept in long-term memory only if a person verifies it."
)


# The same place, while the user has auto memory switched on in a chat: the
# assistant is reminded to ask, at the moment it decides what to do next.
_ASK_NOW = "\n\nAuto memory is on: if this is worth verifying, ask the user now with verify_block."

# And in a chat that is in auto mode as well, where verify_block is run at
# the assistant's own judgement and asks nobody.
_VERIFY_NOW = "\n\nAuto memory is on: if this is worth verifying, verify it now with verify_block."


def _how_it_is_kept(context: ToolContext) -> str:
    """Return the last lines of a block that was just written, for whoever reads them."""

    for_a_model = _HOW_IT_IS_KEPT
    if context.auto_memory:
        # In auto mode verify_block is run at the assistant's judgement,
        # unless the project's settings name it: then the user is asked
        # there too (or it is not run at all), and "verify it now" would
        # be untrue.
        judged = context.mode == "auto" and "verify_block" not in context.workspace.config.levels
        for_a_model = _VERIFY_NOW if judged else _ASK_NOW
    return context.words(for_a_person="", for_a_model=for_a_model)


class WriteBlockArguments(Arguments):
    text: str = Field(
        default="",
        description="What you learned, in plain words. Give this or 'statements', not both.",
    )
    statements: str = Field(
        default="",
        description=(
            "Facts, as Turtle. The prefixes of the ontology may be used without "
            "declaring them. Give this or 'text', not both."
        ),
    )
    ontology: str = Field(
        default="",
        description="Name of the ontology it is about. Leave empty for the workspace as a whole.",
    )
    about: list[str] = Field(
        default_factory=list,
        description=(
            "The things it is about: for each, its IRI, the last part of its IRI, or a "
            "label. This is how the block is found again."
        ),
    )
    based_on: list[str] = Field(
        default_factory=list,
        description="The blocks it rests on, by id or id@version: your evidence.",
    )
    note: str = Field(default="", description="Why you are writing this down.")


def write_block_tool(context: ToolContext, arguments: WriteBlockArguments) -> str:
    """Write a block that holds something learned."""

    workspace = context.workspace
    graph = None
    about = list(arguments.about)
    if arguments.ontology:
        graph, fingerprint = workspace.load_graph(arguments.ontology)
        # Turn each name into the IRI of the one thing it names.
        records = read_records(graph, fingerprint)
        about = [
            find_one_thing(context, records, name, arguments.ontology) for name in arguments.about
        ]
    elif about:
        msg = "to say what a block is about, also name the ontology those things belong to"
        raise ToolError(msg)

    block = write_block(
        BlockStore(workspace.blocks_dir),
        about=about,
        text=arguments.text,
        statements=arguments.statements,
        ontology=arguments.ontology,
        graph=graph,
        based_on=arguments.based_on,
        created_by=context.caller,
        note=arguments.note,
    )
    return block_as_text(block, block.latest, "written") + _how_it_is_kept(context)


class ReviseBlockArguments(Arguments):
    block: str = Field(description="The id of a written block, such as b-7c1e22a0b4.")
    text: str = Field(
        default="",
        description="The new content, in plain words. Give this or 'statements', not both.",
    )
    statements: str = Field(
        default="",
        description="The new content as Turtle. Give this or 'text', not both.",
    )


def revise_block_tool(context: ToolContext, arguments: ReviseBlockArguments) -> str:
    """Give a written block a new version."""

    workspace = context.workspace
    store = BlockStore(workspace.blocks_dir)
    stored = store.get(arguments.block.partition("@")[0])
    graph = None
    if stored.ontology:
        graph, _fingerprint = workspace.load_graph(stored.ontology)

    block = revise_block(
        store, arguments.block, text=arguments.text, statements=arguments.statements, graph=graph
    )
    return block_as_text(block, block.latest, "new version") + _how_it_is_kept(context)


# ---------------------------------------------------------------------------
# verify_block and unverify_block
# ---------------------------------------------------------------------------

_BLOCK_OR_VERSION = (
    "The id of a block, such as b-0d0162bffa. Add @version, as in "
    "b-0d0162bffa@dac37eb2, for one version; without it the latest is meant."
)


class VerifyBlockArguments(Arguments):
    block: str = Field(description=_BLOCK_OR_VERSION)


class UnverifyBlockArguments(Arguments):
    block: str = Field(description=_BLOCK_OR_VERSION)


def _memory_brought_up_to_date(context: ToolContext) -> str:
    """Bring every running endpoint up to date, and say in a few lines what happened."""

    try:
        reports = refresh_running_endpoints(context.workspace)
    except SemanticAgentError as error:
        # The mark is saved; only the copy in the endpoint is behind.
        return f"The endpoint could not be updated ({error}); run 'memory sync' later."
    if not reports:
        return "No endpoint is running; long-term memory is updated by 'endpoint up'."
    return "\n".join(
        f"Endpoint '{name}' now holds {report.verified} verified block version(s)."
        for name, report in reports.items()
    )


def _to_verify(context: ToolContext, arguments: VerifyBlockArguments) -> Question:
    """Say what verifying the block would do, as a question for the user.

    The user is shown the block whole: they verify what they have read. So
    their yes holds for the version that is shown, and for no other: while
    the question is open, another program may give the block a newer one.
    """

    store = BlockStore(context.workspace.blocks_dir)
    block, version = version_to_verify(store, arguments.block)
    named = f"{block.id}@{version.version}"
    return Question(
        shown=block_as_text(block, version),
        line=f"The assistant asks to verify {named}, which keeps it in long-term memory.",
        not_done=f"{named} was not verified, and is still working material.",
        undecided=f"{named} is still working material.",
        subject=named,
        # `model_copy(update=...)` makes a copy with one argument replaced.
        said_yes_to=arguments.model_copy(update={"block": named}),
    )


def _to_unverify(context: ToolContext, arguments: UnverifyBlockArguments) -> Question:
    """Say what taking the block out of long-term memory would do, as a question for the user."""

    store = BlockStore(context.workspace.blocks_dir)
    block, version = version_to_unverify(store, arguments.block)
    named = f"{block.id}@{version.version}"
    return Question(
        shown=block_as_text(block, version),
        line=f"The assistant asks to take {named} out of long-term memory.",
        not_done=f"{named} was not taken out, and is still verified.",
        undecided=f"{named} is still verified.",
        subject=named,
        # The yes holds for the version that is shown (see ``_to_verify``).
        said_yes_to=arguments.model_copy(update={"block": named}),
    )


def verify_block_tool(context: ToolContext, arguments: VerifyBlockArguments) -> str:
    """Verify a block: keep this version of it in long-term memory."""

    workspace = context.workspace
    asked_by, mode = context.who_asked()
    # One program changes a project at a time (see lock.py).
    with project_lock(workspace.space):
        block, version = verify_block(
            BlockStore(workspace.blocks_dir),
            arguments.block,
            by=context.who_decides(),
            asked_by=asked_by,
            mode=mode,
            judgement=context.judgement,
        )
    reached = _memory_brought_up_to_date(context)

    named = f"{block.id}@{version.version}"
    return context.words(
        for_a_person=f"Verified {named}: {block.title}\n{reached}",
        for_a_model=f"Verified {named}: it is kept in long-term memory.",
    )


def unverify_block_tool(context: ToolContext, arguments: UnverifyBlockArguments) -> str:
    """Take a verified version of a block out of long-term memory again."""

    workspace = context.workspace
    # One program changes a project at a time (see lock.py). The endpoint
    # is brought up to date inside the same lock: no other program gets in
    # between while the endpoint still says "verified".
    with project_lock(workspace.space):
        block, version = unverify_block(BlockStore(workspace.blocks_dir), arguments.block)
        reached = _memory_brought_up_to_date(context)

    named = f"{block.id}@{version.version}"
    return context.words(
        for_a_person=f"No longer verified: {named}: {block.title}\n{reached}",
        for_a_model=f"No longer verified: {named} is working material again.",
    )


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
        command="block get --about",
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
        command="block get --mentions",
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
        command="block get --lines",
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
        command="block get --query",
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
        command="block combine",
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
        command="block show",
        description=(
            "Return a block that was taken before, as it was stored, without "
            "reading the ontology again. A block with more than one version is "
            "followed by a line for each version, oldest first: the version, when "
            "it was taken, and what it holds. Use the get_block tools instead "
            "when you need the content as it is now."
        ),
        parameters=ShowBlockArguments,
        handler=show_block,
    ),
    Tool(
        name="refresh_block",
        group="blocks",
        effect="read",
        command="block refresh",
        description=(
            "Take a block again, the same way it was taken the first time, to see "
            "whether the ontology still says the same. The first line of the "
            "result ends with '(unchanged)' or '(new version)'; a new version is "
            "kept beside the earlier ones. Use this before relying on a block "
            "taken earlier, for example after a proposal was accepted. A block "
            "made with write_block cannot be taken again; use revise_block."
        ),
        parameters=RefreshBlockArguments,
        handler=refresh_block,
    ),
    Tool(
        name="write_block",
        group="blocks",
        effect="write",
        command="block write",
        description=(
            "Write down something you learned, so that it is not lost when this "
            "conversation ends: a lesson about working with the ontology, a fact "
            "about the field, a preference of the user. Give plain words (text) or "
            "facts as Turtle (statements), say which things it is about, and name "
            "the blocks it rests on. The result is a block. It is working "
            "material: anyone who later looks at those things is told it exists, "
            "and a person can verify it to keep it in long-term memory. This does "
            "not change the ontology; to change it, make a proposal."
        ),
        parameters=WriteBlockArguments,
        handler=write_block_tool,
    ),
    Tool(
        name="revise_block",
        group="blocks",
        effect="write",
        command="block revise",
        description=(
            "Give a written block a new version, when what it says turned out to "
            "be incomplete or wrong. The earlier versions are kept. Only blocks "
            "made with write_block can be revised."
        ),
        parameters=ReviseBlockArguments,
        handler=revise_block_tool,
    ),
    Tool(
        name="list_blocks",
        group="blocks",
        effect="read",
        command="block list",
        description=(
            "List the blocks kept in the workspace, one per line: id and "
            "version, ontology, what the block holds, and its title."
        ),
        parameters=ListBlocksArguments,
        handler=list_blocks,
    ),
    Tool(
        name="verify_block",
        group="blocks",
        effect="decide",
        command="block verify",
        description=(
            "Ask the user to verify a block, which keeps this version of it in long-term "
            "memory. The user is shown the block whole and says yes or no; nothing is kept "
            "without their yes, and each call is asked about by itself. Whether you may ask "
            "by yourself, or only when the user has said that they want a block verified, "
            "is the user's setting 'auto memory': you are told how it stands at the start "
            "of the conversation, and when the user changes it. If the user says no, or "
            "writes something else, the block stays working material and you are told what "
            "they said."
        ),
        parameters=VerifyBlockArguments,
        handler=verify_block_tool,
        question=_to_verify,
    ),
    Tool(
        name="unverify_block",
        group="blocks",
        effect="decide",
        command="block unverify",
        description=(
            "Ask the user to take a verified version of a block out of long-term memory "
            "again. The block itself stays, as working material. The user is shown the "
            "block and says yes or no; nothing is taken out without their yes. If the user "
            "says no, or writes something else, the block stays verified and you are told "
            "what they said."
        ),
        parameters=UnverifyBlockArguments,
        handler=unverify_block_tool,
        question=_to_unverify,
    ),
]
