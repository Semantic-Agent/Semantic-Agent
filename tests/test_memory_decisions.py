"""Tests for decisions in long-term memory.

A proposal that a person has accepted or rejected is kept in the endpoint:
its description, and the statements it takes out and puts in. A proposal
nobody has decided on stays out. These tests start a real Oxigraph server
and are skipped if Oxigraph is not installed.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from rdflib import RDF, Literal, URIRef
from typer.testing import CliRunner

from semantic_agent.blocks import Block, BlockStore, Selector, fetch_block
from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver, driver_for
from semantic_agent.memory import (
    RECORDS_GRAPH,
    SA,
    ask_memory,
    describe_proposal,
    proposal_graph,
    proposal_iri,
    sync_memory,
    version_iri,
)
from semantic_agent.proposals import (
    accept_proposal,
    propose_add,
    propose_remove,
    reject_proposal,
)
from semantic_agent.workspace import MANIFEST_NAME, Workspace, ontology_graph

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
:Draft a owl:Class .
"""

ESSAY = ":Essay a owl:Class ; rdfs:subClassOf :Book ."


@pytest.fixture
def workspace(tmp_path: Path, free_port: int) -> Workspace:
    """A workspace with the library ontology and one endpoint, "main", on a free port."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    (tmp_path / MANIFEST_NAME).write_text(
        '[ontologies.library]\nsource = "library.ttl"\n\n'
        f'[endpoints.main]\nkind = "managed"\nport = {free_port}\n',
        encoding="utf-8",
    )
    return Workspace.load(tmp_path)


@pytest.fixture
def running(workspace: Workspace, oxigraph_installed: None) -> Iterator[EndpointDriver]:
    """The workspace's endpoint, started. It is stopped again after the test."""

    driver = driver_for(workspace, "main")
    driver.start()
    yield driver
    driver.stop()


def take(workspace: Workspace, name: str) -> Block:
    """Take the block that holds everything about one thing."""

    graph, fingerprint = workspace.load_graph("library")
    block, _outcome = fetch_block(
        BlockStore(workspace.blocks_dir),
        "library",
        graph,
        fingerprint,
        Selector(kind="entity", iri=NS + name),
        workspace.root,
    )
    return block


def rows(driver: EndpointDriver, query: str) -> list[list[str]]:
    """Ask the memory and return the rows of the answer, without the line of column names."""

    return [line.split("\t") for line in ask_memory(driver, query).splitlines()[1:]]


# ----- describing (no server needed) --------------------------------------------------


def test_an_undecided_proposal_has_no_description(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ESSAY)

    assert len(describe_proposal(proposal)) == 0


def test_an_accepted_proposal_is_described(workspace: Workspace) -> None:
    block = take(workspace, "Draft")
    made = propose_remove(workspace, block.id, note="never used")
    accepted = accept_proposal(workspace, made.id, decided_by="ann")

    description = describe_proposal(accepted)

    this = proposal_iri(accepted.id)
    assert (this, RDF.type, SA.Proposal) in description
    assert (this, SA.ontology, Literal("library")) in description
    assert (this, SA.change, Literal("remove")) in description
    assert (this, SA.status, Literal("accepted")) in description
    assert (this, SA.note, Literal("never used")) in description
    assert (this, SA.decidedBy, Literal("ann")) in description
    assert (this, SA.fingerprintAfter, Literal(accepted.fingerprint_after)) in description
    # It names the block it was made from, and where its statements are.
    assert (this, SA.basedOn, version_iri(block.id, block.latest.version)) in description
    removed_graph = URIRef(proposal_graph(accepted.id, "removed"))
    assert (this, SA.takesOut, removed_graph) in description
    assert (this, SA.putsIn, None) not in description  # it added nothing


# ----- in the endpoint ----------------------------------------------------------------


def test_only_decided_proposals_reach_the_endpoint(
    workspace: Workspace, running: EndpointDriver
) -> None:
    accepted = accept_proposal(workspace, propose_add(workspace, "library", ESSAY).id)
    rejected = reject_proposal(
        workspace,
        propose_add(workspace, "library", ":Letter a owl:Class .").id,
        reason="not needed",
    )
    propose_add(workspace, "library", ":Poem a owl:Class .")  # nobody decided on this one

    report = sync_memory(workspace, running)

    assert report.decided == 2
    found = rows(
        running,
        f"SELECT ?id ?status WHERE {{ GRAPH <{RECORDS_GRAPH}> "
        "{ ?p a sa:Proposal ; sa:id ?id ; sa:status ?status } } ORDER BY ?status",
    )
    assert found == [[accepted.id, "accepted"], [rejected.id, "rejected"]]


def test_the_memory_says_what_changed_and_why(
    workspace: Workspace, running: EndpointDriver
) -> None:
    made = propose_add(workspace, "library", ESSAY, note="essays are books too")
    accepted = accept_proposal(workspace, made.id, decided_by="ann")
    sync_memory(workspace, running)

    # Which classes were added to the ontology "library", by whom, and why?
    answer = rows(
        running,
        f"SELECT ?class ?by ?why WHERE {{ GRAPH <{RECORDS_GRAPH}> {{ "
        "?p sa:ontology 'library' ; sa:status 'accepted' ; sa:putsIn ?g ; "
        "sa:decidedBy ?by ; sa:note ?why } "
        "GRAPH ?g { ?class a owl:Class } }",
    )

    assert answer == [[f"<{NS}Essay>", "ann", "essays are books too"]]
    added_graph = proposal_graph(accepted.id, "added")
    count = rows(
        running, f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{added_graph}> {{ ?s ?p ?o }} }}"
    )
    assert count == [["2"]]


def test_the_memory_says_why_something_was_rejected(
    workspace: Workspace, running: EndpointDriver
) -> None:
    made = propose_add(workspace, "library", ":Letter a owl:Class .")
    reject_proposal(workspace, made.id, decided_by="ann", reason="letters are not books")
    sync_memory(workspace, running)

    answer = rows(
        running,
        f"SELECT ?reason WHERE {{ GRAPH <{RECORDS_GRAPH}> "
        "{ ?p sa:status 'rejected' ; sa:reason ?reason } }",
    )

    assert answer == [["letters are not books"]]


def test_syncing_decisions_twice_changes_nothing(
    workspace: Workspace, running: EndpointDriver
) -> None:
    accept_proposal(workspace, propose_add(workspace, "library", ESSAY).id)

    first = sync_memory(workspace, running)
    second = sync_memory(workspace, running)

    assert first.added == 1  # the graph of what was added
    assert (second.added, second.removed) == (0, 0)


# ----- a running endpoint follows a decision ------------------------------------------


def run(workspace: Workspace, *arguments: str) -> tuple[int, str]:
    """Run ``semantic-agent <arguments>`` in the workspace; return exit code and output."""

    result = runner.invoke(app, [*arguments, "--workspace", str(workspace.root)])
    return result.exit_code, result.output


def test_accepting_brings_a_running_endpoint_up_to_date(
    workspace: Workspace, running: EndpointDriver
) -> None:
    run(workspace, "endpoint", "up")  # loads the ontology as it is now
    essay_in_ontology = (
        f"ASK {{ GRAPH <{ontology_graph('library')}> {{ <{NS}Essay> a owl:Class }} }}"
    )
    assert ask_memory(running, essay_in_ontology) == "no"
    made = propose_add(workspace, "library", ESSAY)

    code, output = run(workspace, "proposal", "accept", made.id)

    assert code == 0
    assert "Endpoint 'main' is up to date." in output
    # Both the ontology graph and the memory have followed, without "endpoint up".
    assert ask_memory(running, essay_in_ontology) == "yes"
    assert ask_memory(running, f"ASK {{ GRAPH <{RECORDS_GRAPH}> {{ ?p a sa:Proposal }} }}") == "yes"


def test_deciding_without_a_running_endpoint_says_what_happens_next(workspace: Workspace) -> None:
    made = propose_add(workspace, "library", ESSAY)

    code, output = run(workspace, "proposal", "reject", made.id, "--reason", "not now")

    assert code == 0
    assert "No endpoint is running; it is brought up to date by 'endpoint up'." in output


def test_endpoint_up_reports_the_decisions(workspace: Workspace, oxigraph_installed: None) -> None:
    accept_proposal(workspace, propose_add(workspace, "library", ESSAY).id)

    try:
        code, output = run(workspace, "endpoint", "up")
        assert code == 0
        assert "long-term memory: 0 verified block version(s), 1 decided proposal(s)" in output
    finally:
        run(workspace, "endpoint", "down")
