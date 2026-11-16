"""Bring the endpoint's long-term memory up to date with the workspace.

The truth about what is in long-term memory is on disk: the block files,
each saying which of its versions a person has verified. The endpoint holds
a copy that can be asked with SPARQL. ``sync_memory`` makes the copy match
the files:

1. Load the vocabulary (what the terms mean).
2. Ask the endpoint which version graphs it holds.
3. Add the graphs of versions that are verified but not there yet.
4. Remove the graphs of versions that are there but no longer verified.
5. Replace the records graph with the current descriptions.

Because the files are the truth, the copy can be thrown away and rebuilt at
any time, and syncing twice changes nothing.

Why step 2 is needed: a version graph, once written, never changes, so it
could simply be sent again each time. But a statement on a nameless node is
added anew every time it is sent, and the formulas of a block would pile
up. So only the graphs that are missing are sent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from semantic_agent.blocks import BlockStore
from semantic_agent.endpoints import driver_for
from semantic_agent.memory.records import as_n_quads, describe_block, statements_of_version
from semantic_agent.memory.vocabulary import (
    BLOCK_GRAPH_PREFIX,
    RECORDS_GRAPH,
    VOCABULARY_GRAPH,
    version_graph,
    vocabulary_text,
)
from semantic_agent.ontology.formats import write_safely

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.endpoints import EndpointDriver
    from semantic_agent.workspace import Workspace


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class SyncReport:
    """What one run of ``sync_memory`` found and did."""

    verified: int  # how many verified block versions the workspace has
    added: int  # how many version graphs were added to the endpoint
    removed: int  # how many version graphs were removed from it
    record_statements: int  # how many statements the records graph now holds


def sync_memory(workspace: Workspace, driver: EndpointDriver) -> SyncReport:
    """Make the endpoint's long-term memory match the workspace's verified blocks.

    The endpoint must be running.

    Raises:
        EndpointError: if the endpoint is not running or refuses something.
        BlockError: if a block file cannot be read.
    """

    # The files we upload are written into the workspace's state folder first.
    folder = workspace.state_dir / "graphs"

    # Step 1: the vocabulary. `load` replaces the graph, so this is safe to repeat.
    vocabulary_file = folder / "memory-vocabulary.ttl"
    write_safely(vocabulary_file, vocabulary_text().encode("utf-8"))
    driver.load(VOCABULARY_GRAPH, vocabulary_file)

    # Work out what should be in the endpoint: the description of every block
    # that has a verified version, and one graph per verified version.
    records_text = ""  # the records graph, as N-Triples
    wanted_graphs: dict[str, str] = {}  # graph name -> its statements, as N-Quads
    verified = 0
    for block in BlockStore(workspace.blocks_dir).all():
        records_text += describe_block(block).serialize(format="nt")
        for version in block.versions:
            if not version.verified:
                continue
            verified += 1
            statements = statements_of_version(version)
            if statements is not None:
                graph_name = version_graph(block.id, version.version)
                wanted_graphs[graph_name] = as_n_quads(statements, graph_name)

    # Step 2: which version graphs does the endpoint hold now?
    held_graphs = _version_graphs_in(driver)

    # Step 3: add what is missing, all in one upload.
    missing = sorted(set(wanted_graphs) - held_graphs)
    if missing:
        new_file = folder / "memory-new.nq"
        text = "".join(wanted_graphs[graph_name] for graph_name in missing)
        write_safely(new_file, text.encode("utf-8"))
        driver.load_dataset(new_file)

    # Step 4: remove what should no longer be there.
    extra = sorted(held_graphs - set(wanted_graphs))
    for graph_name in extra:
        driver.drop_graph(graph_name)

    # Step 5: replace the records graph.
    records_file = folder / "memory-records.nt"
    write_safely(records_file, records_text.encode("utf-8"))
    record_statements = driver.load(RECORDS_GRAPH, records_file)

    return SyncReport(
        verified=verified,
        added=len(missing),
        removed=len(extra),
        record_statements=record_statements,
    )


def sync_running_endpoints(workspace: Workspace) -> dict[str, SyncReport]:
    """Sync the memory of every endpoint of the workspace that is running.

    This is what a command calls after it has changed what is verified, so
    that a running endpoint never lags behind. An endpoint that is not
    running is skipped; it is brought up to date by ``endpoint up``.

    Returns:
        The report of each endpoint that was synced, by endpoint name.
    """

    reports = {}
    for name in sorted(workspace.config.endpoints):
        driver = driver_for(workspace, name)
        if driver.status().running:
            reports[name] = sync_memory(workspace, driver)
    return reports


def _version_graphs_in(driver: EndpointDriver) -> set[str]:
    """Ask the endpoint for the names of the version graphs it holds."""

    # In an f-string, {{ and }} produce a single { and } in the result.
    query = (
        "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } "
        f'FILTER(STRSTARTS(STR(?g), "{BLOCK_GRAPH_PREFIX}")) }}'
    )
    answer = driver.query(query, "application/sparql-results+json")

    # The JSON answer looks like this:
    #   {"results": {"bindings": [ {"g": {"type": "uri", "value": "urn:..."}}, ... ]}}
    rows = json.loads(answer)["results"]["bindings"]
    return {row["g"]["value"] for row in rows}
