"""Tools for reading long-term memory.

Long-term memory is what the endpoint keeps: the ontologies, and the blocks
a person has verified (see the ``memory/`` folder). An agent can read it:

* ``query_memory``  ask the memory a question, in SPARQL

An agent cannot write to it. What an agent takes or writes is a block, which
is working material; it reaches long-term memory only when a person
verifies it.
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
    limit: int = Field(default=200, ge=1, le=2000, description="At most this many rows.")


def query_memory(context: ToolContext, arguments: QueryMemoryArguments) -> str:
    """Ask the long-term memory a question and return the answer as text."""

    workspace = context.workspace
    driver = the_driver(workspace)
    # Bring the memory up to date first, so that the answer reflects what is
    # verified right now.
    sync_memory(workspace, driver)
    return ask_memory(driver, arguments.query, limit=arguments.limit)


# ---------------------------------------------------------------------------
# The tools of this file
# ---------------------------------------------------------------------------

TOOLS = [
    Tool(
        name="query_memory",
        group="memory",
        effect="read",
        description=(
            "Ask the long-term memory a question in SPARQL. The memory is an "
            "endpoint that holds only checked material: each ontology of the "
            f"workspace in the graph <{ontology_graph('NAME')}>, and the blocks a "
            f"person has verified. Verified blocks are described in the graph "
            f"<{RECORDS_GRAPH}> with terms such as sa:Block, sa:title, sa:about, "
            "sa:hasVersion, sa:verifiedBy, sa:verifiedAt and sa:statementsIn; the "
            "last one names the graph that holds a version's statements. SELECT "
            "gives a table, ASK gives yes or no, CONSTRUCT and DESCRIBE give "
            "Turtle. Only reading queries are accepted. The endpoint has to be "
            "running; if it is not, a person starts it."
        ),
        parameters=QueryMemoryArguments,
        handler=query_memory,
    ),
]
