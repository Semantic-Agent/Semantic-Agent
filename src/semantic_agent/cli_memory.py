"""The ``semantic-agent memory ...`` commands.

Long-term memory is what the endpoint keeps: the ontologies, and the blocks
a person has verified (see the ``memory/`` folder). These commands bring it
up to date and ask it questions::

    semantic-agent memory sync               make the endpoint match the verified blocks
    semantic-agent memory query "SELECT ..." ask the memory a question, in SPARQL

A block is put into long-term memory with ``semantic-agent block verify``.

``memory query`` does no work of its own: it runs its tool, ``query_memory``
(``tools/memory_tools.py``), and prints what it gives (``run_tool`` in
``cli_common.py``), so the command and its tool cannot come to differ.
``memory sync`` has no tool yet, and is written out here.
"""

from __future__ import annotations

from typing import Annotated

import typer

from semantic_agent.cli_common import ProjectDir, fail, load_workspace, run_tool
from semantic_agent.endpoints import the_driver
from semantic_agent.errors import SemanticAgentError
from semantic_agent.memory import sync_memory

# The group of sub-commands. `cli.py` attaches it to the main application.
memory_app = typer.Typer(
    help="Long-term memory: sync the endpoint with the verified blocks, and query it.",
    no_args_is_help=True,
)

# --endpoint : which endpoint to use, for a workspace that has several.
EndpointOption = Annotated[
    str | None,
    typer.Option("--endpoint", help="The endpoint to use, if the workspace has several."),
]


@memory_app.command("sync")
def memory_sync(endpoint: EndpointOption = None, workspace: ProjectDir = None) -> None:
    """Make the endpoint hold exactly the verified blocks of the workspace.

    The endpoint must be running. Syncing twice changes nothing.
    """

    ws = load_workspace(workspace)
    try:
        report = sync_memory(ws, the_driver(ws, endpoint))
    except SemanticAgentError as error:
        fail(str(error))

    typer.echo(
        f"Long-term memory: {report.verified} verified block version(s); "
        f"{report.added} added, {report.removed} removed."
    )


@memory_app.command("query")
def memory_query(
    query: Annotated[str, typer.Argument(help="A SPARQL query: SELECT, ASK, CONSTRUCT, DESCRIBE.")],
    limit: Annotated[int, typer.Option("--limit", help="At most this many rows.")] = 200,
    endpoint: EndpointOption = None,
    workspace: ProjectDir = None,
) -> None:
    """Ask the long-term memory a question and print the answer.

    The memory is brought up to date first. Only reading queries are
    accepted. The prefixes sa:, rdf:, rdfs:, owl:, xsd: and skos: may be
    used without declaring them.
    """

    # (The tool would refuse it too, in words about its argument; here it
    # is said in the words of the command.)
    if limit < 1:
        fail("--limit must be 1 or more")

    ws = load_workspace(workspace)

    # The work is the tool's (see tools/memory_tools.py). An endpoint that
    # is not running, and a query that is refused, are printed as an error
    # and end the command with status 1.
    run_tool(ws, "query_memory", query=query, limit=limit, endpoint=endpoint)
