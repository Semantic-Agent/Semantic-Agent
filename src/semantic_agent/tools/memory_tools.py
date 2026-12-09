"""Tools for long-term memory: asking it, and bringing it up to date.

Long-term memory is what the endpoint keeps: the ontologies, the blocks a
person has verified, and the proposals a person has decided on (see the
``memory/`` folder). Two tools:

* ``query_memory``  ask the memory a question, in SPARQL
* ``sync_memory``   make the endpoint hold exactly what the project's files
                    say is verified or decided

Neither decides what is in the memory. What an agent takes or writes is a
block, which is working material; it reaches long-term memory only when it
is verified. ``sync_memory`` copies what the files say into the endpoint
and adds nothing of its own: the copy can be thrown away and rebuilt at
any time (see ``memory/sync.py``).

The terminal commands ``semantic-agent memory query`` and ``semantic-agent
memory sync`` run these tools and print what they give (``run_tool`` in
``cli_common.py``), so a command and its tool cannot come to differ.
"""

from __future__ import annotations

from pydantic import Field

from semantic_agent.endpoints import the_driver
from semantic_agent.memory import RECORDS_GRAPH, ask_memory, sync_memory
from semantic_agent.tools.registry import Arguments, Tool, ToolContext
from semantic_agent.workspace import ontology_graph


class QueryMemoryArguments(Arguments):
    query: str = Field(
        description=(
            "A SPARQL query: SELECT, ASK, CONSTRUCT or DESCRIBE. Everything is in "
            "named graphs, so write GRAPH <name> { ... } or GRAPH ?g { ... }. The "
            "prefixes sa:, rdf:, rdfs:, owl:, xsd: and skos: need not be declared."
        )
    )
    limit: int = Field(
        default=200, ge=1, description="At most this many rows of a SELECT are returned."
    )
    endpoint: str | None = Field(
        default=None,
        description=(
            "The name of the endpoint to ask, in a project that has several. "
            "Leave out in a project with one endpoint."
        ),
    )


def query_memory(context: ToolContext, arguments: QueryMemoryArguments) -> str:
    """Ask the long-term memory a question and return the answer as text."""

    workspace = context.workspace
    driver = the_driver(workspace, arguments.endpoint)
    # Bring the memory up to date first, so that the answer reflects what is
    # verified right now.
    sync_memory(workspace, driver)
    return ask_memory(driver, arguments.query, limit=arguments.limit)


class SyncMemoryArguments(Arguments):
    endpoint: str | None = Field(
        default=None,
        description=(
            "The name of the endpoint to bring up to date, in a project that has "
            "several. Leave out in a project with one endpoint."
        ),
    )


def sync_memory_tool(context: ToolContext, arguments: SyncMemoryArguments) -> str:
    """Make the endpoint hold exactly what the files say is verified or decided.

    Returns one line that says how many verified block versions the memory
    holds now, and how many graphs were added and removed to get there.
    """

    workspace = context.workspace
    report = sync_memory(workspace, the_driver(workspace, arguments.endpoint))
    return (
        f"Long-term memory: {report.verified} verified block version(s); "
        f"{report.added} added, {report.removed} removed."
    )


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="query_memory",
        group="memory",
        effect="read",
        command="memory query",
        description=(
            "Ask the long-term memory a question in SPARQL. The memory is an "
            "endpoint that holds only checked material: each ontology of the "
            f"workspace in the graph <{ontology_graph('NAME')}>, the blocks a person "
            "has verified, and the proposals a person has accepted or rejected. "
            f"Blocks and proposals are described in the graph <{RECORDS_GRAPH}>. "
            "For a block (sa:Block): sa:title, sa:about, sa:kind, sa:hasVersion; "
            "for a version: sa:verifiedBy, sa:verifiedAt, sa:text, and "
            "sa:statementsIn, which names the graph holding its statements. For a "
            "proposal (sa:Proposal): sa:ontology, sa:change, sa:status, sa:note, "
            "sa:reason, sa:decidedBy, sa:decidedAt, sa:basedOn, and sa:takesOut and "
            "sa:putsIn, which name the graphs holding what it removed and added. "
            "SELECT gives a table, ASK gives yes or no, CONSTRUCT and DESCRIBE give "
            "Turtle. Only reading queries are accepted. The endpoint has to be "
            "running. If an endpoint is stopped, ask to start it with start_endpoint; "
            "where you do not have that tool, the user starts it."
        ),
        parameters=QueryMemoryArguments,
        handler=query_memory,
    ),
    Tool(
        name="sync_memory",
        group="memory",
        # It writes, but only a copy: what it writes is what the files say,
        # and nothing in the project changes.
        effect="write",
        command="memory sync",
        description=(
            "Bring the long-term memory up to date: make the endpoint hold exactly "
            "the blocks that are verified and the proposals that are decided, as the "
            "project's files say. Nothing in the project changes, and doing it twice "
            "changes nothing. The answer is one line: how many verified block "
            "versions the memory holds, and how many were added and removed. You "
            "rarely need it: the memory is brought up to date by itself when a block "
            "is verified or a proposal decided, and before every query_memory. The "
            "endpoint has to be running. If an endpoint is stopped, ask to start it "
            "with start_endpoint; where you do not have that tool, the user starts it."
        ),
        parameters=SyncMemoryArguments,
        handler=sync_memory_tool,
    ),
]
