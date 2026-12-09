"""Bring the endpoint up to date with the workspace.

The truth about a workspace is on disk: the ontology files with their
accepted changes, the block files (each saying which of its versions a
person has verified), and the proposal files (each saying whether a person
has decided on it). The endpoint holds a copy that can be asked with SPARQL.

Two functions make the copy match the files:

* ``load_ontology_graph`` loads one ontology into its graph;
* ``sync_memory`` loads the long-term memory: verified blocks and decided
  proposals.

``sync_memory`` works in five steps:

1. Load the vocabulary (what the terms mean).
2. Ask the endpoint which memory graphs it holds.
3. Add the graphs that should be there but are not.
4. Remove the graphs that are there but should not be.
5. Replace the records graph with the current descriptions.

Because the files are the truth, the copy can be thrown away and rebuilt at
any time, and syncing twice changes nothing.

Why step 2 is needed: a memory graph, once written, never changes, so it
could simply be sent again each time. But a statement on a nameless node is
added anew every time it is sent, and the formulas of a block would pile
up. So only the graphs that are missing are sent.

``sync_memory`` holds the project's lock (``lock.py``) from its look at the
files to its last upload. Two programs may sync at the same moment, for
example a chat that asks the memory while a block is verified in another
terminal. Without the lock both could find a graph missing and both send
it, and an older sync could put back what a newer one had just taken out.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent.blocks import BlockStore
from semantic_agent.debug import DETAIL, level_for
from semantic_agent.endpoints import driver_for
from semantic_agent.lock import project_lock
from semantic_agent.memory.records import (
    as_n_quads,
    describe_block,
    describe_proposal,
    statements_of_proposal,
    statements_of_version,
)
from semantic_agent.memory.vocabulary import (
    MEMORY_PREFIX,
    RECORDS_GRAPH,
    VOCABULARY_GRAPH,
    proposal_graph,
    version_graph,
    vocabulary_text,
)
from semantic_agent.ontology import save_graph
from semantic_agent.ontology.formats import write_safely
from semantic_agent.proposals import ProposalStore
from semantic_agent.workspace import ontology_graph

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.endpoints import EndpointDriver
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class SyncReport:
    """What one run of ``sync_memory`` found and did."""

    verified: int  # how many verified block versions the workspace has
    decided: int  # how many accepted or rejected proposals it has
    added: int  # how many memory graphs were added to the endpoint
    removed: int  # how many memory graphs were removed from it
    record_statements: int  # how many statements the records graph now holds


def load_ontology_graph(workspace: Workspace, driver: EndpointDriver, name: str) -> int:
    """Load the ontology called ``name``, as it is now, into its graph in the endpoint.

    "As it is now" means the original file with its accepted changes. The
    graph is replaced, so loading again after a change brings it up to date.

    Returns:
        How many statements the graph holds afterwards.

    Raises:
        ManifestError: if the manifest declares no such ontology.
        OntologyError: if the ontology cannot be read.
        EndpointError: if the endpoint is not running or refuses the upload.
    """

    # Combine the ontology's files into one graph and write it as N-Triples
    # into the workspace's state folder; that file is what gets uploaded. The
    # endpoint then holds exactly the statements that every command sees.
    started = monotonic()  # for the debug log: how long reading and loading take
    combined, _fingerprint = workspace.load_graph(name)
    upload_file = workspace.cache_dir / "graphs" / f"{name}.nt"
    save_graph(combined, upload_file)
    count = driver.load(ontology_graph(name), upload_file)
    log.debug(
        "loaded the ontology '%s' as it is now into <%s>: %d triples (%.2f s)",
        name,
        ontology_graph(name),
        count,
        monotonic() - started,
    )
    return count


def sync_memory(workspace: Workspace, driver: EndpointDriver) -> SyncReport:
    """Make the endpoint's long-term memory match the workspace.

    Long-term memory is the verified block versions and the decided
    proposals. The endpoint must be running.

    Raises:
        EndpointError: if the endpoint is not running or refuses something.
        BlockError, ProposalError: if a record file cannot be read.
        LockError: if another program is changing the project, or syncing,
            and does not finish in time.
    """

    # One program at a time (see lock.py), for the whole of the sync: what
    # is read from the files must still be true when it is uploaded.
    with project_lock(workspace.space):
        return _sync_memory_with_the_lock_held(workspace, driver)


def _sync_memory_with_the_lock_held(workspace: Workspace, driver: EndpointDriver) -> SyncReport:
    """Carry out the five steps of ``sync_memory``. The caller holds the project's lock."""

    started = monotonic()  # for the debug log: how long the whole of it takes

    # The files we upload are written into the workspace's state folder first.
    folder = workspace.cache_dir / "graphs"

    # Step 1: the vocabulary. `load` replaces the graph, so this is safe to repeat.
    vocabulary_file = folder / "memory-vocabulary.ttl"
    write_safely(vocabulary_file, vocabulary_text().encode("utf-8"))
    driver.load(VOCABULARY_GRAPH, vocabulary_file)

    # Work out what should be in the endpoint: a description of every
    # verified block and every decided proposal (for the records graph),
    # and the graphs that hold their statements.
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

    decided = 0
    for proposal in ProposalStore(workspace.proposals_dir).all():
        if proposal.status == "proposed":
            continue  # nobody has decided yet: not long-term memory
        decided += 1
        records_text += describe_proposal(proposal).serialize(format="nt")
        taken_out, put_in = statements_of_proposal(proposal)
        for part, statements in (("removed", taken_out), ("added", put_in)):
            if len(statements) > 0:
                graph_name = proposal_graph(proposal.id, part)
                wanted_graphs[graph_name] = as_n_quads(statements, graph_name)

    log.log(
        DETAIL,
        "the files say: %d verified block version(s) and %d decided proposal(s), "
        "which call for %d memory graph(s)",
        verified,
        decided,
        len(wanted_graphs),
    )

    # Step 2: which memory graphs does the endpoint hold now?
    held_graphs = _memory_graphs_in(driver)
    log.log(DETAIL, "the endpoint holds %d memory graph(s)", len(held_graphs))

    # Step 3: add what is missing, all in one upload.
    missing = sorted(set(wanted_graphs) - held_graphs)
    if missing:
        new_file = folder / "memory-new.nq"
        text = "".join(wanted_graphs[graph_name] for graph_name in missing)
        write_safely(new_file, text.encode("utf-8"))
        driver.load_dataset(new_file)
        log.debug(
            "added the %d memory graph(s) that were missing:\n%s", len(missing), "\n".join(missing)
        )

    # Step 4: remove what should no longer be there.
    extra = sorted(held_graphs - set(wanted_graphs))
    for graph_name in extra:
        driver.drop_graph(graph_name)
    if extra:
        log.debug(
            "removed the %d memory graph(s) that no file stands for:\n%s",
            len(extra),
            "\n".join(extra),
        )
    if not missing and not extra:
        log.log(DETAIL, "the memory graphs are as the files say: none added, none removed")

    # Step 5: replace the records graph.
    records_file = folder / "memory-records.nt"
    write_safely(records_file, records_text.encode("utf-8"))
    record_statements = driver.load(RECORDS_GRAPH, records_file)
    # When graphs were added or removed, the lines above have said so. This
    # closing line is a detail, unless bringing the memory up to date was slow.
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "the records graph is written anew: %d statements; the memory is up to date (%.2f s)",
        record_statements,
        seconds,
    )

    return SyncReport(
        verified=verified,
        decided=decided,
        added=len(missing),
        removed=len(extra),
        record_statements=record_statements,
    )


def refresh_running_endpoints(
    workspace: Workspace, changed_ontology: str | None = None
) -> dict[str, SyncReport]:
    """Bring every running endpoint of the workspace up to date.

    This is what a command calls after it has changed something that
    belongs in the endpoint: a block was verified, or a proposal decided.
    If an ontology itself has changed (a proposal was accepted), name it as
    ``changed_ontology`` and its graph is loaded again as well.

    An endpoint that is not running is skipped; it is brought up to date by
    ``endpoint up``.

    Returns:
        The report of each endpoint that was refreshed, by endpoint name.
    """

    reports = {}
    for name in sorted(workspace.config.endpoints):
        driver = driver_for(workspace, name)
        if not driver.status().running:
            log.debug(
                "the endpoint '%s' is not running: it is brought up to date by the next "
                "'endpoint up'",
                name,
            )
            continue
        if changed_ontology is not None:
            load_ontology_graph(workspace, driver, changed_ontology)
        reports[name] = sync_memory(workspace, driver)
    return reports


def drop_graphs_of_removed_ontologies(workspace: Workspace, driver: EndpointDriver) -> list[str]:
    """Take out of the endpoint the graph of every ontology the project no longer has.

    An ontology that was taken out of the project (``semantic-agent
    remove``) may still have its graph in the endpoint: the endpoint keeps
    what it holds, also when its server is stopped. The endpoint must be
    running.

    Returns:
        The names of the graphs that were dropped, in order.

    Raises:
        EndpointError: if the endpoint is not running or refuses something.
    """

    prefix = ontology_graph("")  # every ontology's graph begins like this
    # In an f-string, {{ and }} produce a single { and } in the result.
    query = (
        "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } "
        f'FILTER(STRSTARTS(STR(?g), "{prefix}")) }}'
    )
    rows = json.loads(driver.query(query, "application/sparql-results+json"))
    held = {row["g"]["value"] for row in rows["results"]["bindings"]}
    declared = {ontology_graph(name) for name in workspace.config.ontologies}

    left_over = sorted(held - declared)
    for graph_name in left_over:
        driver.drop_graph(graph_name)
    if left_over:
        log.debug(
            "dropped the graph of %d ontolog(y/ies) the project no longer has:\n%s",
            len(left_over),
            "\n".join(left_over),
        )
    return left_over


def _memory_graphs_in(driver: EndpointDriver) -> set[str]:
    """Ask the endpoint for the names of the memory graphs it holds, except the records graph."""

    # In an f-string, {{ and }} produce a single { and } in the result.
    query = (
        "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } "
        f'FILTER(STRSTARTS(STR(?g), "{MEMORY_PREFIX}")) }}'
    )
    answer = driver.query(query, "application/sparql-results+json")

    # The JSON answer looks like this:
    #   {"results": {"bindings": [ {"g": {"type": "uri", "value": "urn:..."}}, ... ]}}
    rows = json.loads(answer)["results"]["bindings"]
    # The records graph is replaced in step 5, not added or removed here.
    return {row["g"]["value"] for row in rows} - {RECORDS_GRAPH}
