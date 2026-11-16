"""The ``semantic-agent memory ...`` commands.

Long-term memory is what the endpoint keeps: the ontologies, and the blocks
a person has verified (see the ``memory/`` folder). These commands bring it
up to date and ask it questions::

    semantic-agent memory sync               make the endpoint match the verified blocks
    semantic-agent memory query "SELECT ..." ask the memory a question, in SPARQL

A block is put into long-term memory with ``semantic-agent block verify``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from semantic_agent.cli_common import WorkspaceDir, fail, load_workspace
from semantic_agent.endpoints import the_driver
from semantic_agent.errors import SemanticAgentError
from semantic_agent.memory import ask_memory, sync_memory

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
def memory_sync(endpoint: EndpointOption = None, workspace: WorkspaceDir = Path(".")) -> None:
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
    workspace: WorkspaceDir = Path("."),
) -> None:
    """Ask the long-term memory a question and print the answer.

    The memory is brought up to date first. Only reading queries are
    accepted. The prefixes sa:, rdf:, rdfs:, owl:, xsd: and skos: may be
    used without declaring them.
    """

    ws = load_workspace(workspace)
    try:
        driver = the_driver(ws, endpoint)
        sync_memory(ws, driver)
        answer = ask_memory(driver, query, limit=limit)
    except SemanticAgentError as error:
        fail(str(error))
    typer.echo(answer)
