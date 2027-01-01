"""Tests for long-term memory: verified blocks, kept in the endpoint.

Blocks are working material. A block version that a person verifies is
stored in the endpoint and can be asked with SPARQL; everything else stays
out. The first tests need no server. The others start a real Oxigraph
server on a free port, and are skipped if Oxigraph is not installed.
"""

import json
import logging
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from rdflib import RDF, RDFS, Graph, Literal, URIRef
from typer.testing import CliRunner

from semantic_agent import lock
from semantic_agent.blocks import (
    Block,
    BlockError,
    BlockStore,
    Selector,
    fetch_block,
    unverify_block,
    verify_block,
    write_block,
)
from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver, EndpointError, driver_for
from semantic_agent.memory import (
    RECORDS_GRAPH,
    SA,
    MemoryQueryError,
    SyncReport,
    as_n_quads,
    ask_memory,
    block_iri,
    describe_block,
    sync_memory,
    version_graph,
    version_iri,
    vocabulary_text,
)
from semantic_agent.tools import ToolContext, ToolResult, block_tools, default_registry
from semantic_agent.workspace import Workspace, ontology_graph, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class ; rdfs:label "Person"@en .
:Author a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
:Book a owl:Class .
:writes a owl:ObjectProperty .
"""


@pytest.fixture
def workspace(tmp_path: Path, free_port: int) -> Workspace:
    """A workspace with the library ontology and one endpoint, "main", on a free port."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(
        tmp_path,
        '[ontologies.library]\nsource = "library.ttl"\n\n'
        f'[endpoints.main]\nkind = "managed"\nport = {free_port}\n',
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


def verify(workspace: Workspace, block: Block, by: str = "ann") -> Block:
    """Verify the latest version of a block."""

    verified, _version = verify_block(BlockStore(workspace.blocks_dir), block.id, by=by)
    return verified


def rows(driver: EndpointDriver, query: str) -> list[list[str]]:
    """Ask the memory and return the rows of the answer, without the line of column names."""

    return [line.split("\t") for line in ask_memory(driver, query).splitlines()[1:]]


# ----- verifying (no server needed) -------------------------------------------------


def test_a_block_is_working_material_until_it_is_verified(workspace: Workspace) -> None:
    block = take(workspace, "Author")
    assert not block.latest.verified

    verified = verify(workspace, block)

    assert verified.latest.verified
    assert verified.latest.verified_by == "ann"
    # The mark is saved with the block.
    assert BlockStore(workspace.blocks_dir).get(block.id).latest.verified


def test_verifying_names_one_version(workspace: Workspace) -> None:
    block = take(workspace, "Author")
    store = BlockStore(workspace.blocks_dir)

    with pytest.raises(BlockError, match="has no version 'nope'"):
        verify_block(store, f"{block.id}@nope")
    verify_block(store, f"{block.id}@{block.latest.version}")
    with pytest.raises(BlockError, match="already verified"):
        verify_block(store, block.id)


def test_the_mark_can_be_taken_off_again(workspace: Workspace) -> None:
    block = verify(workspace, take(workspace, "Author"))
    store = BlockStore(workspace.blocks_dir)

    unverified, _version = unverify_block(store, block.id)

    assert not unverified.latest.verified
    with pytest.raises(BlockError, match="is not verified"):
        unverify_block(store, block.id)


def test_an_unverified_block_has_no_description(workspace: Workspace) -> None:
    block = take(workspace, "Author")

    assert len(describe_block(block)) == 0


def test_a_verified_block_is_described(workspace: Workspace) -> None:
    block = verify(workspace, take(workspace, "Author"))

    description = describe_block(block)

    this_block = block_iri(block.id)
    this_version = version_iri(block.id, block.latest.version)
    assert (this_block, RDF.type, SA.Block) in description
    assert (this_block, SA.title, Literal("About Author")) in description
    assert (this_block, SA.about, URIRef(NS + "Author")) in description
    assert (this_block, SA.hasVersion, this_version) in description
    assert (this_version, SA.verifiedBy, Literal("ann")) in description
    graph_name = URIRef(version_graph(block.id, block.latest.version))
    assert (this_version, SA.statementsIn, graph_name) in description


def test_every_term_used_is_explained_in_the_vocabulary(workspace: Workspace) -> None:
    vocabulary = Graph()
    vocabulary.parse(data=vocabulary_text(), format="turtle")
    explained = set(vocabulary.subjects())

    description = describe_block(verify(workspace, take(workspace, "Author")))

    used = {term for _s, term, _o in description if str(term).startswith(str(SA))}
    used |= {value for _s, p, value in description if p == RDF.type}
    assert used  # the description does use our terms
    missing = sorted(str(term) for term in used - explained)
    assert not missing, f"not in vocabulary.ttl: {missing}"


def test_a_text_with_a_line_separator_stays_one_statement() -> None:
    # U+2028 is the character "line separator". It comes with text pasted
    # from a PDF, and it may stand inside a text: it does not end a line of
    # N-Quads.
    comment = "A person who writes.\u2028Pasted from a PDF."
    statements = Graph()
    statements.add((URIRef(NS + "Author"), RDFS.comment, Literal(comment)))

    text = as_n_quads(statements, "urn:example:graph")

    # One statement is one line, with the name of the graph at its end.
    assert text == f'<{NS}Author> <{RDFS.comment}> "{comment}" <urn:example:graph> .\n'


# ----- reading queries only (no server needed for the refusals) -----------------------


def test_a_query_that_changes_things_is_refused(workspace: Workspace) -> None:
    driver = driver_for(workspace, "main")  # not started: the query never gets that far

    with pytest.raises(MemoryQueryError, match="only reading queries"):
        ask_memory(driver, "DELETE WHERE { ?s ?p ?o }")
    with pytest.raises(MemoryQueryError, match="only reading queries"):
        ask_memory(driver, "INSERT DATA { <urn:a> <urn:b> <urn:c> }")
    with pytest.raises(MemoryQueryError, match="may not use SERVICE"):
        ask_memory(driver, "SELECT * WHERE { SERVICE <http://example.org/sparql> { ?s ?p ?o } }")
    # In small letters, and deep inside the query.
    with pytest.raises(MemoryQueryError, match="may not use SERVICE"):
        ask_memory(
            driver,
            "SELECT * WHERE { ?s ?p ?o FILTER NOT EXISTS "
            "{ service silent <http://example.org/sparql> { ?s ?p ?o } } }",
        )
    # With one letter written as its number, which SPARQL allows: \u0045 is
    # an E. The word itself is nowhere in this text.
    with pytest.raises(MemoryQueryError, match="may not use SERVICE"):
        ask_memory(
            driver, "SELECT * WHERE { S\\u0045RVICE <http://example.org/sparql> { ?s ?p ?o } }"
        )


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param("?s a <http://example.org/Service>", id="in-a-full-iri"),
        pytest.param("?s a ex:Service", id="in-a-short-name"),
        pytest.param("?s ex:service ?o", id="in-the-name-of-a-property"),
        pytest.param('?s rdfs:label "customer service"', id="in-a-text"),
        pytest.param('?s rdfs:label ?l FILTER(CONTAINS(?l, "customer service"))', id="in-a-filter"),
        pytest.param("?service rdfs:label ?l", id="in-the-name-of-a-variable"),
        pytest.param("?s ?p ?o # which service ?s offers this\n", id="in-a-comment"),
        pytest.param('?s rdfs:label "the service <b>desk</b>"', id="before-angle-brackets"),
    ],
)
def test_a_query_may_hold_the_word_service(workspace: Workspace, pattern: str) -> None:
    driver = driver_for(workspace, "main")  # not started

    # Only a SERVICE pattern asks another server. Here the word is data, so
    # the query is let through: it gets as far as the endpoint, which is not running.
    with pytest.raises(EndpointError, match="is not running"):
        ask_memory(driver, f"PREFIX ex: <http://example.org/> SELECT ?s WHERE {{ {pattern} }}")


def test_a_prefix_named_service_is_fine_unless_a_brace_follows_the_name(
    workspace: Workspace,
) -> None:
    driver = driver_for(workspace, "main")  # not started
    prefix = "PREFIX service: <http://example.org/> "

    with pytest.raises(EndpointError, match="is not running"):
        ask_memory(driver, prefix + "SELECT ?s WHERE { ?s a service:Desk }")
    # Oxigraph takes "SERVICEo:there{" for the word SERVICE and a name
    # (tried on 1 January 2027), so nothing can be asked of what follows the
    # word directly: "service:there {" has the form of a SERVICE pattern.
    with pytest.raises(MemoryQueryError) as refused:
        ask_memory(driver, prefix + "SELECT ?s WHERE { GRAPH service:there { ?s ?p ?o } }")
    assert 'This query holds "service:there {", which is how SERVICE is written' in str(
        refused.value
    )


# Three queries in which rdflib, which checks a query, sees no SERVICE
# pattern, and Oxigraph, which answers it, carries one out. (Tried on
# 1 January 2027 with a server and a stand-in for the other one.)
HIDDEN_SERVICES = [
    # rdflib turns \u0022 into a quotation mark before it reads the query, so
    # for it the SERVICE pattern is inside a text. Oxigraph leaves it as it is.
    pytest.param(
        'SELECT * { BIND("a\\u0022 AS ?x) BIND(" AS ?y) '
        'SERVICE <http://example.org/sparql> { ?s ?p ?o } # " AS ?k)\n}',
        "SERVICE <http://example.org/sparql> {",
        id="a-quotation-mark-written-as-its-number",
    ),
    pytest.param(
        "SELECT * { BIND('a\\u0027 AS ?x) BIND(' AS ?y) "
        "service silent ?there { ?s ?p ?o } # ' AS ?k)\n}",
        "service silent ?there {",
        id="an-apostrophe-written-as-its-number",
    ),
    # rdflib ends a comment at a line feed only, Oxigraph at a carriage
    # return as well: for rdflib the SERVICE pattern is part of the comment.
    pytest.param(
        "SELECT * { BIND(1 AS ?c) # a note\r SERVICE ex:there { ?s ?p ?o }\n}",
        "SERVICE ex:there {",
        id="a-comment-ended-by-a-carriage-return",
    ),
]


@pytest.mark.parametrize(("query", "piece"), HIDDEN_SERVICES)
def test_a_service_that_the_parser_does_not_see_is_refused_by_its_form(
    workspace: Workspace, caplog: pytest.LogCaptureFixture, query: str, piece: str
) -> None:
    driver = driver_for(workspace, "main")  # not started: the query never gets that far
    caplog.set_level(logging.DEBUG, logger="semantic_agent")

    with pytest.raises(MemoryQueryError) as refused:
        ask_memory(driver, "PREFIX ex: <http://example.org/> " + query)

    # The message says why, shows the piece that was found, and what to do.
    assert str(refused.value) == (
        "a query on the memory may not use SERVICE: it would send part of the query to "
        f'another server. This query holds "{piece}", which is how SERVICE is written. '
        "Take that out. If it is only part of a text or a comment, write those words "
        "differently."
    )
    # The debug log says which of the two rules refused.
    assert [record.getMessage() for record in caplog.records] == [
        "refused a query on the memory: its text has the form of a SERVICE pattern, "
        "though the parser saw none"
    ]


def test_a_service_that_the_parser_sees_is_refused_as_before(
    workspace: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    driver = driver_for(workspace, "main")  # not started
    caplog.set_level(logging.DEBUG, logger="semantic_agent")

    with pytest.raises(MemoryQueryError) as refused:
        ask_memory(driver, "SELECT * WHERE { SERVICE <http://example.org/sparql> { ?s ?p ?o } }")

    assert str(refused.value) == (
        "a query on the memory may not use SERVICE: the data stays on this endpoint"
    )
    assert [record.getMessage() for record in caplog.records] == [
        "refused a query on the memory: it uses SERVICE"
    ]


def test_a_harmless_query_with_the_form_of_service_in_a_text_is_refused_too(
    workspace: Workspace,
) -> None:
    # The price of looking at the text without a parser: nobody can say for
    # both programs whether these words are a text or a pattern.
    driver = driver_for(workspace, "main")  # not started

    with pytest.raises(MemoryQueryError) as refused:
        ask_memory(driver, 'SELECT * { BIND("SERVICE <http://example.org/> { }" AS ?text) }')
    assert 'This query holds "SERVICE <http://example.org/> {"' in str(refused.value)


def test_the_piece_that_is_shown_is_short_and_in_one_line(workspace: Workspace) -> None:
    driver = driver_for(workspace, "main")  # not started
    address = "http://example.org/" + "a" * 100

    # White space and comments between the words are shown as one space, and
    # of a very long name only the beginning. (After "# a note" all is a
    # comment for rdflib, up to the line feed; Oxigraph ends it at the first
    # carriage return.)
    with pytest.raises(MemoryQueryError) as refused:
        ask_memory(
            driver,
            "SELECT * { BIND(1 AS ?c) # a note\r "
            f"service  #to another server\r   silent\r<{address}>\r{{ ?s ?p ?o }}\n}}",
        )

    assert f'This query holds "service silent <{address[:59]}... {{", which' in str(refused.value)


def test_asking_needs_a_running_endpoint(workspace: Workspace) -> None:
    driver = driver_for(workspace, "main")

    with pytest.raises(EndpointError, match="is not running"):
        ask_memory(driver, "SELECT * WHERE { ?s ?p ?o }")


# ----- the endpoint as long-term memory ------------------------------------------------


def test_only_verified_blocks_reach_the_endpoint(
    workspace: Workspace, running: EndpointDriver
) -> None:
    author = verify(workspace, take(workspace, "Author"))
    take(workspace, "Book")  # taken, but not verified

    report = sync_memory(workspace, running)

    assert (report.verified, report.added, report.removed) == (1, 1, 0)
    titles = rows(running, f"SELECT ?t WHERE {{ GRAPH <{RECORDS_GRAPH}> {{ ?b sa:title ?t }} }}")
    assert titles == [["About Author"]]
    # The statements of the verified version are in a graph of their own.
    graph_name = version_graph(author.id, author.latest.version)
    count = rows(
        running, f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{graph_name}> {{ ?s ?p ?o }} }}"
    )
    assert count == [[str(author.latest.statement_count)]]


def test_syncing_twice_changes_nothing(workspace: Workspace, running: EndpointDriver) -> None:
    # Author has a formula on a nameless node, which would be added a second
    # time if its graph were sent again.
    author = verify(workspace, take(workspace, "Author"))

    sync_memory(workspace, running)
    second = sync_memory(workspace, running)

    assert (second.added, second.removed) == (0, 0)
    graph_name = version_graph(author.id, author.latest.version)
    count = rows(
        running, f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{graph_name}> {{ ?s ?p ?o }} }}"
    )
    assert count == [[str(author.latest.statement_count)]]


def test_an_unverified_block_leaves_the_endpoint(
    workspace: Workspace, running: EndpointDriver
) -> None:
    author = verify(workspace, take(workspace, "Author"))
    sync_memory(workspace, running)

    unverify_block(BlockStore(workspace.blocks_dir), author.id)
    report = sync_memory(workspace, running)

    assert (report.verified, report.removed) == (0, 1)
    assert ask_memory(running, f"ASK {{ GRAPH <{RECORDS_GRAPH}> {{ ?b a sa:Block }} }}") == "no"
    graph_name = version_graph(author.id, author.latest.version)
    assert ask_memory(running, f"ASK {{ GRAPH <{graph_name}> {{ ?s ?p ?o }} }}") == "no"


def test_the_memory_can_be_rebuilt_from_the_files(
    workspace: Workspace, running: EndpointDriver
) -> None:
    verify(workspace, take(workspace, "Author"))
    sync_memory(workspace, running)

    # Throw the endpoint's store away and start a fresh, empty server.
    running.stop()
    for file in (workspace.cache_dir / "endpoints" / "main" / "store").rglob("*"):
        if file.is_file():
            file.unlink()
    running.start()
    report = sync_memory(workspace, running)

    assert report.added == 1
    assert ask_memory(running, f"ASK {{ GRAPH <{RECORDS_GRAPH}> {{ ?b a sa:Block }} }}") == "yes"


def test_the_vocabulary_is_in_the_endpoint(workspace: Workspace, running: EndpointDriver) -> None:
    sync_memory(workspace, running)

    answer = ask_memory(running, "SELECT ?c WHERE { GRAPH ?g { sa:Block rdfs:comment ?c } }")

    assert "A recorded piece of information" in answer


def test_answers_come_as_text(workspace: Workspace, running: EndpointDriver) -> None:
    author = verify(workspace, take(workspace, "Author"))
    sync_memory(workspace, running)

    table = ask_memory(
        running,
        f"SELECT ?block ?about WHERE {{ GRAPH <{RECORDS_GRAPH}> {{ ?block sa:about ?about }} }}",
    )
    statements = ask_memory(
        running,
        "CONSTRUCT { ?b sa:title ?t } WHERE { GRAPH ?g { ?b sa:title ?t } }",
    )

    # A table: column names, then rows; IRIs in <...>.
    assert table.splitlines() == [
        "block\tabout",
        f"<urn:semantic-agent:block:{author.id}>\t<{NS}Author>",
    ]
    assert '"About Author"' in statements  # CONSTRUCT gives Turtle


def test_a_value_with_a_line_break_stays_on_one_row(
    workspace: Workspace, running: EndpointDriver
) -> None:
    store = BlockStore(workspace.blocks_dir)
    lesson = write_block(store, text="first line\nsecond line", ontology="library")
    verify_block(store, lesson.id, by="ann")
    sync_memory(workspace, running)

    answer = ask_memory(
        running, f"SELECT ?t WHERE {{ GRAPH <{RECORDS_GRAPH}> {{ ?v sa:text ?t }} }}"
    )

    assert answer.splitlines() == ["t", "first line\\nsecond line"]


def test_a_comment_with_a_line_separator_does_not_stop_the_sync(
    workspace: Workspace, running: EndpointDriver
) -> None:
    store = BlockStore(workspace.blocks_dir)
    comment = "A person who writes.\u2028Pasted from a PDF."
    fact = write_block(
        store, statements=f'<{NS}Author> <{RDFS.comment}> "{comment}" .', ontology="library"
    )
    verify_block(store, fact.id, by="ann")

    report = sync_memory(workspace, running)

    assert report.added == 1
    graph_name = version_graph(fact.id, fact.latest.version)
    answer = ask_memory(
        running, f"SELECT ?c WHERE {{ GRAPH <{graph_name}> {{ ?s rdfs:comment ?c }} }}"
    )
    assert answer.split("\n") == ["c", comment]


def test_an_unreadable_query_is_explained_without_a_misleading_position(
    workspace: Workspace,
) -> None:
    driver = driver_for(workspace, "main")

    with pytest.raises(MemoryQueryError) as caught:
        ask_memory(driver, "SELECT ?x WHERE { ?x a }")

    # The position rdflib reports counts our prefix lines, so it is left out.
    assert "at char" not in str(caught.value)
    assert "could not be read as one" in str(caught.value)


def test_the_server_names_the_place_of_a_mistake_in_the_query_as_written(
    workspace: Workspace, running: EndpointDriver
) -> None:
    # rdflib reads these two queries; the server refuses them, because ?s is
    # given a value twice. It names the place by line and column, and counts
    # the lines of what it was sent: the prefix lines we put in front as well.
    on_one_line = "SELECT ?s WHERE { ?s ?p ?o . BIND(1 AS ?s) }"
    on_six_lines = (
        f"PREFIX sa: <{SA}>\nSELECT ?s\nWHERE {{\n  ?s ?p sa:Block .\n  BIND(1 AS ?s)\n}}"
    )

    # The mistake is in line 1 of the first query, and it ends in line 6 of the second.
    with pytest.raises(EndpointError, match=r"could not answer the query: error at 1:\d+"):
        ask_memory(running, on_one_line)
    with pytest.raises(EndpointError, match=r"could not answer the query: error at 6:\d+"):
        ask_memory(running, on_six_lines)


def test_a_long_answer_is_cut_and_says_so(workspace: Workspace, running: EndpointDriver) -> None:
    verify(workspace, take(workspace, "Author"))
    sync_memory(workspace, running)

    answer = ask_memory(running, "SELECT ?s WHERE { GRAPH ?g { ?s ?p ?o } }", limit=2)

    assert len(answer.splitlines()) == 1 + 2 + 1  # names, two rows, the notice
    assert "more rows; narrow the query" in answer


# ----- the commands ---------------------------------------------------------------------


def run(workspace: Workspace, *arguments: str) -> tuple[int, str]:
    """Run ``semantic-agent <arguments>`` in the workspace; return exit code and output."""

    result = runner.invoke(app, [*arguments, "--project", str(workspace.root)])
    return result.exit_code, result.output


def test_verify_without_a_running_endpoint_says_what_happens_next(workspace: Workspace) -> None:
    block = take(workspace, "Author")

    code, output = run(workspace, "block", "verify", block.id)

    assert code == 0
    assert f"Verified {block.id}@{block.latest.version}: About Author" in output
    assert "No endpoint is running" in output
    # The list and the block itself show the mark.
    assert "[verified]" in run(workspace, "block", "list")[1]
    assert "verified: by User" in run(workspace, "block", "show", block.id)[1]


def test_verifying_carries_your_name(workspace: Workspace, system_home: Path) -> None:
    (system_home / "config.toml").write_text('[you]\nname = "Ann"\n', encoding="utf-8")
    block = take(workspace, "Author")

    run(workspace, "block", "verify", block.id)

    assert "verified: by Ann" in run(workspace, "block", "show", block.id)[1]


def test_verify_updates_a_running_endpoint_at_once(
    workspace: Workspace, running: EndpointDriver
) -> None:
    block = take(workspace, "Author")

    code, output = run(workspace, "block", "verify", block.id)

    assert code == 0
    assert "Endpoint 'main' now holds 1 verified block version(s)." in output
    assert ask_memory(running, f"ASK {{ GRAPH <{RECORDS_GRAPH}> {{ ?b a sa:Block }} }}") == "yes"

    code, output = run(workspace, "block", "unverify", block.id)
    assert code == 0
    assert "Endpoint 'main' now holds 0 verified block version(s)." in output


def test_endpoint_up_loads_the_memory(workspace: Workspace, oxigraph_installed: None) -> None:
    verify(workspace, take(workspace, "Author"))

    try:
        code, output = run(workspace, "endpoint", "up")
        assert code == 0
        assert "long-term memory: 1 verified block version(s)" in output

        code, output = run(
            workspace, "memory", "query", "SELECT ?t WHERE { GRAPH ?g { ?b sa:title ?t } }"
        )
        assert code == 0
        assert output.splitlines() == ["t", "About Author"]
    finally:
        run(workspace, "endpoint", "down")


# What a start of the endpoint says when it takes out the graph of the
# ontology called library, which the project no longer has.
DROPPED_LIBRARY = "  dropped library: no longer an ontology of the project"


def has_the_graph_of_library(driver: EndpointDriver) -> bool:
    """Say whether the endpoint holds the graph of the ontology called library."""

    asked = ask_memory(driver, f"ASK {{ GRAPH <{ontology_graph('library')}> {{ ?s ?p ?o }} }}")
    return asked == "yes"


def test_a_removed_ontology_leaves_a_running_endpoint_at_once(
    workspace: Workspace, oxigraph_installed: None
) -> None:
    driver = driver_for(workspace, "main")
    try:
        run(workspace, "endpoint", "up")
        assert has_the_graph_of_library(driver)

        code, _output = run(workspace, "remove", "library")

        assert code == 0
        assert not has_the_graph_of_library(driver)
    finally:
        run(workspace, "endpoint", "down")


def test_a_removed_ontology_leaves_a_stopped_endpoint_at_its_next_start(
    workspace: Workspace, oxigraph_installed: None
) -> None:
    driver = driver_for(workspace, "main")
    try:
        _code, first_start = run(workspace, "endpoint", "up")
        run(workspace, "endpoint", "down")
        # The store is kept while the server is stopped, the graph with it.
        code, _output = run(workspace, "remove", "library")
        assert code == 0

        _code, next_start = run(workspace, "endpoint", "up")

        assert not has_the_graph_of_library(driver)
        # The start says what it took away, between what it loaded and the memory.
        assert next_start.splitlines()[1:] == [
            DROPPED_LIBRARY,
            "  long-term memory: 0 verified block version(s), 0 decided proposal(s)",
        ]
        # A start that takes nothing away says nothing of it.
        assert "dropped" not in first_start
    finally:
        run(workspace, "endpoint", "down")


def test_a_tool_run_by_hand_prints_each_line_of_a_start_once(
    workspace: Workspace, oxigraph_installed: None
) -> None:
    try:
        run(workspace, "endpoint", "up")
        run(workspace, "endpoint", "down")
        run(workspace, "remove", "library")

        # `tool run` prints the lines as the tool shows them, and then what
        # a model would get. That text begins with the same lines, which
        # are not printed a second time.
        code, output = run(workspace, "tool", "run", "start_endpoint")

        assert code == 0
        lines = output.splitlines()
        assert lines[0].startswith("main: running at http://127.0.0.1:")
        assert lines[1:] == [
            DROPPED_LIBRARY,
            "  long-term memory: 0 verified block version(s), 0 decided proposal(s)",
        ]
    finally:
        run(workspace, "endpoint", "down")


def test_memory_commands_report_problems(workspace: Workspace) -> None:
    code, output = run(workspace, "memory", "sync")
    assert code == 1
    assert "is not running" in output

    code, output = run(workspace, "block", "verify", "b-0000000000")
    assert code == 1
    assert "no block 'b-0000000000'" in output


def test_the_sync_report_can_be_read_back_as_json(
    workspace: Workspace, running: EndpointDriver
) -> None:
    # The files we upload are kept in the state folder, so they can be looked at.
    verify(workspace, take(workspace, "Author"))
    sync_memory(workspace, running)

    answer = running.query(
        f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{RECORDS_GRAPH}> {{ ?s ?p ?o }} }}",
        "application/sparql-results+json",
    )
    in_endpoint = int(json.loads(answer)["results"]["bindings"][0]["n"]["value"])
    on_disk = (workspace.cache_dir / "graphs" / "memory-records.nt").read_text(encoding="utf-8")
    assert in_endpoint == len(on_disk.strip().splitlines())


# ----- two programs at once -------------------------------------------------------------

# What another program runs: bring the memory of the project in the folder
# named on its command line up to date each time it is sent a line, and say
# when it has.
SYNC_WHEN_TOLD = """
import sys
from pathlib import Path
from semantic_agent.endpoints import driver_for
from semantic_agent.memory import sync_memory
from semantic_agent.workspace import Workspace

workspace = Workspace.load(Path(sys.argv[1]))
driver = driver_for(workspace, "main")
print("ready", flush=True)
for _line in sys.stdin:
    sync_memory(workspace, driver)
    print("synced", flush=True)
"""

# What another program runs: one sync that stops once it has read the files,
# before it asks the endpoint which memory graphs it holds, and goes on when
# it is sent a line.
SYNC_THAT_STOPS_AFTER_READING_THE_FILES = """
import sys
from pathlib import Path
from semantic_agent.endpoints import driver_for
from semantic_agent.memory import sync_memory
from semantic_agent.workspace import Workspace

workspace = Workspace.load(Path(sys.argv[1]))
real_driver = driver_for(workspace, "main")


class StoppingDriver:
    # The real driver, except that the sync's own question to the endpoint waits.

    def __getattr__(self, name):
        return getattr(real_driver, name)

    def query(self, query, accept):
        print("has read the files", flush=True)
        sys.stdin.readline()
        return real_driver.query(query, accept)


sync_memory(workspace, StoppingDriver())
print("synced", flush=True)
"""

# What another program runs: try to take the lock of the project whose
# workspace folder is named on its command line, without waiting long, and
# say how that went.
TRY_THE_LOCK = """
import sys
from pathlib import Path
from semantic_agent import lock

lock.LOCK_WAIT_SECONDS = 0.2
try:
    with lock.project_lock(Path(sys.argv[1])):
        print("got the lock")
except lock.LockError:
    print("had to give up")
"""


def another_program(script: str, folder: Path) -> subprocess.Popen[str]:
    """Start a second Python that runs ``script``, with ``folder`` on its command line."""

    return subprocess.Popen(
        [sys.executable, "-c", script, str(folder)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


def said(program: subprocess.Popen[str]) -> str:
    """Return the next line the other program prints, or "" if it has stopped."""

    assert program.stdout is not None
    line: str = program.stdout.readline()
    return line.strip()


def tell(program: subprocess.Popen[str]) -> None:
    """Send the other program a line: the sign it waits for."""

    assert program.stdin is not None
    program.stdin.write("go on\n")
    program.stdin.flush()


def test_two_syncs_at_once_add_a_graph_only_once(
    workspace: Workspace, running: EndpointDriver
) -> None:
    # Author has a formula on a nameless node. If both programs found its
    # graph missing and both sent it, those statements would be there twice.
    author = verify(workspace, take(workspace, "Author"))
    graph_name = version_graph(author.id, author.latest.version)
    count_them = f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{graph_name}> {{ ?s ?p ?o }} }}"
    programs = [another_program(SYNC_WHEN_TOLD, workspace.root) for _ in range(2)]

    try:
        assert [said(program) for program in programs] == ["ready", "ready"]
        for _round in range(12):
            for program in programs:
                tell(program)  # both are released together

            assert [said(program) for program in programs] == ["synced", "synced"]
            assert rows(running, count_them) == [[str(author.latest.statement_count)]]
            # Take the graph out again, so that the next round finds it missing.
            running.drop_graph(graph_name)
    finally:
        for program in programs:
            program.communicate()  # closes its input, which ends it


def test_an_older_sync_does_not_bring_a_withdrawn_verification_back(
    workspace: Workspace, running: EndpointDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    author = verify(workspace, take(workspace, "Author"))
    sync_memory(workspace, running)
    # An older sync, in another program. It has read the files, which say
    # "verified", and has not yet written to the endpoint.
    older_sync = another_program(SYNC_THAT_STOPS_AFTER_READING_THE_FILES, workspace.root)
    told: list[bool] = []

    def let_the_older_sync_go_on() -> None:
        if not told:
            told.append(True)
            tell(older_sync)

    def wait_for_the_lock(seconds: float) -> None:
        """Stands in for the pause of a program that waits for the lock."""

        let_the_older_sync_go_on()  # this program can only wait if the other goes on
        time.sleep(seconds)

    monkeypatch.setattr(lock, "sleep", wait_for_the_lock)

    try:
        assert said(older_sync) == "has read the files"
        # A newer command withdraws the verification and updates the endpoint.
        code, _output = run(workspace, "block", "unverify", author.id)
        let_the_older_sync_go_on()  # if the command did not have to wait for it
        assert said(older_sync) == "synced"
    finally:
        older_sync.communicate()

    # The files say "not verified", and the endpoint agrees with them.
    assert code == 0
    assert not BlockStore(workspace.blocks_dir).get(author.id).latest.verified
    assert ask_memory(running, f"ASK {{ GRAPH <{RECORDS_GRAPH}> {{ ?b a sa:Block }} }}") == "no"
    graph_name = version_graph(author.id, author.latest.version)
    assert ask_memory(running, f"ASK {{ GRAPH <{graph_name}> {{ ?s ?p ?o }} }}") == "no"


def test_unverify_updates_the_endpoint_inside_the_lock_it_writes_under(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    block = verify(workspace, take(workspace, "Author"))
    met: list[str] = []

    def another_program_tries_the_lock(workspace: Workspace) -> dict[str, SyncReport]:
        """Stands in for the update of the endpoint: what does another program meet now?"""

        program = another_program(TRY_THE_LOCK, workspace.space)
        met.append(program.communicate()[0].strip())
        return {}

    # (The work of "block unverify" is done by its tool, in tools/block_tools.py.)
    monkeypatch.setattr(block_tools, "refresh_running_endpoints", another_program_tries_the_lock)

    code, _output = run(workspace, "block", "unverify", block.id)

    # No other program could get in between the write and the update.
    assert code == 0
    assert met == ["had to give up"]


# ----- the tool for agents --------------------------------------------------------------


def test_an_agent_can_read_the_memory_but_not_write_it(
    workspace: Workspace, running: EndpointDriver
) -> None:
    verify(workspace, take(workspace, "Author"))
    working_material = take(workspace, "Book")  # taken, and not verified
    registry = default_registry()
    context = ToolContext(workspace=workspace, caller="agent tester, run 1")

    # No sync beforehand: the tool brings the memory up to date itself.
    read = registry.run(
        context, "query_memory", {"query": "SELECT ?t WHERE { GRAPH ?g { ?b sa:title ?t } }"}
    )
    write = registry.run(
        context, "query_memory", {"query": "INSERT DATA { <urn:a> <urn:b> <urn:c> }"}
    )

    assert read == ToolResult(ok=True, text="t\nAbout Author")
    assert not write.ok
    assert "only reading queries" in write.text
    # Verifying is for a person. The two tools that can carry it out are
    # run for a model only after the user's yes, and this agent, which
    # works in no chat, has nobody to ask (see test_tools_changes.py).
    assert {tool.name for tool in registry.all() if "verif" in tool.name} == {
        "verify_block",
        "unverify_block",
    }
    # And using the memory tool verified nothing: the block that was only
    # taken is still working material, and the answer above does not hold it.
    kept = BlockStore(workspace.blocks_dir).get(working_material.id)
    assert not [version for version in kept.versions if version.verified]


def test_the_memory_tool_explains_a_stopped_endpoint(workspace: Workspace) -> None:
    result = default_registry().run(
        ToolContext(workspace=workspace), "query_memory", {"query": "ASK { ?s ?p ?o }"}
    )

    assert not result.ok
    assert "is not running" in result.text
