"""Tests for written blocks: blocks that hold something learned.

A block is normally taken from an ontology. A written block holds what no
ontology says: a lesson, a fact, a preference. It is working material until
a person verifies it. The tests that need the endpoint start a real Oxigraph
server, and are skipped if Oxigraph is not installed.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_agent.blocks import (
    Block,
    BlockError,
    BlockStore,
    Selector,
    fetch_block,
    revise_block,
    verify_block,
    write_block,
    written_about,
)
from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver, driver_for
from semantic_agent.memory import RECORDS_GRAPH, ask_memory, sync_memory
from semantic_agent.proposals import ProposalError, propose_remove
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.workspace import Workspace, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this
AUTHOR = NS + "Author"

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class .
:Author a owl:Class ; rdfs:subClassOf :Person .
:Book a owl:Class .
"""

LESSON = "Anonymous works are recorded under Person, not Author."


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
def store(workspace: Workspace) -> BlockStore:
    return BlockStore(workspace.blocks_dir)


@pytest.fixture
def running(workspace: Workspace, oxigraph_installed: None) -> Iterator[EndpointDriver]:
    """The workspace's endpoint, started. It is stopped again after the test."""

    driver = driver_for(workspace, "main")
    driver.start()
    yield driver
    driver.stop()


def take_author(workspace: Workspace) -> Block:
    """Take the block that holds everything about Author."""

    graph, fingerprint = workspace.load_graph("library")
    block, _outcome = fetch_block(
        BlockStore(workspace.blocks_dir),
        "library",
        graph,
        fingerprint,
        Selector(kind="entity", iri=AUTHOR),
        workspace.root,
    )
    return block


# ----- writing --------------------------------------------------------------------


def test_a_lesson_is_written_as_text(workspace: Workspace, store: BlockStore) -> None:
    evidence = take_author(workspace)

    block = write_block(
        store,
        about=[AUTHOR],
        text=LESSON,
        ontology="library",
        based_on=[evidence.id],
        created_by="agent editor, run r-1",
        note="noticed while editing",
    )

    assert block.selector.kind == "written"
    assert block.about == (AUTHOR,)
    assert block.latest.form == "text"
    assert block.latest.content == LESSON
    assert not block.latest.editable  # it is not part of an ontology
    assert not block.latest.verified  # working material
    assert block.title == LESSON  # a short text is its own title
    # A reference without a version means the latest version of that block.
    assert block.based_on == (f"{evidence.id}@{evidence.latest.version}",)
    assert store.get(block.id) == block


def test_facts_are_written_as_statements(workspace: Workspace, store: BlockStore) -> None:
    graph, _fingerprint = workspace.load_graph("library")

    # The prefixes of the ontology need not be declared.
    block = write_block(
        store,
        about=[AUTHOR],
        statements=':Author rdfs:comment "Someone who has written a book."@en .',
        ontology="library",
        graph=graph,
    )

    assert block.latest.form == "statements"
    assert block.latest.statement_count == 1
    assert "rdfs:comment" in block.latest.content
    assert "@prefix" in block.latest.content  # the kept Turtle stands on its own
    assert block.title == "Statements about Author"


def test_a_block_can_be_about_the_workspace_as_a_whole(store: BlockStore) -> None:
    block = write_block(store, text="Answer in Chinese; give IRIs in full.")

    assert block.ontology == ""
    assert block.about == ()


def test_two_written_blocks_are_two_blocks(store: BlockStore) -> None:
    first = write_block(store, text=LESSON)
    second = write_block(store, text=LESSON)

    assert first.id != second.id


def test_writing_checks_what_it_is_given(workspace: Workspace, store: BlockStore) -> None:
    with pytest.raises(BlockError, match="either text or statements"):
        write_block(store)
    with pytest.raises(BlockError, match="either text or statements"):
        write_block(store, text=LESSON, statements="<urn:a> <urn:b> <urn:c> .")
    with pytest.raises(BlockError, match="cannot be read"):
        write_block(store, statements=":Author a a a .")
    with pytest.raises(BlockError, match="holds no statements"):
        write_block(store, statements="# only a comment")
    with pytest.raises(BlockError, match="no block 'b-0000000000'"):
        write_block(store, text=LESSON, based_on=["b-0000000000"])
    assert store.all() == []  # nothing was kept


# ----- revising --------------------------------------------------------------------


def test_revising_adds_a_version_and_keeps_the_old_one(store: BlockStore) -> None:
    block = write_block(store, about=[AUTHOR], text=LESSON, ontology="library")

    revised = revise_block(store, block.id, text=LESSON + " Checked with the cataloguers.")

    assert len(revised.versions) == 2
    assert revised.versions[0].content == LESSON
    assert revised.latest.content.endswith("Checked with the cataloguers.")
    with pytest.raises(BlockError, match="says the same"):
        revise_block(store, block.id, text=revised.latest.content)


def test_only_written_blocks_can_be_revised(workspace: Workspace, store: BlockStore) -> None:
    taken = take_author(workspace)

    with pytest.raises(BlockError, match="was taken from an ontology"):
        revise_block(store, taken.id, text="something else")


def test_a_written_block_is_not_part_of_an_ontology(
    workspace: Workspace, store: BlockStore
) -> None:
    block = write_block(store, about=[AUTHOR], text=LESSON, ontology="library")

    # It cannot be fetched again, and it cannot be taken out of the ontology.
    assert (
        runner.invoke(
            app, ["block", "refresh", block.id, "--project", str(workspace.root)]
        ).exit_code
        == 1
    )
    with pytest.raises(ProposalError, match="has no recipe"):
        propose_remove(workspace, block.id)


# ----- finding written blocks again -------------------------------------------------


def test_written_blocks_are_found_by_what_they_are_about(store: BlockStore) -> None:
    about_author = write_block(store, about=[AUTHOR], text=LESSON, ontology="library")
    write_block(store, about=[NS + "Book"], text="Books need an ISBN.", ontology="library")

    assert written_about(store, AUTHOR) == [about_author]
    assert written_about(store, NS + "Person") == []


def test_looking_at_a_thing_shows_what_was_written_about_it(
    workspace: Workspace, store: BlockStore
) -> None:
    block = write_block(store, about=[AUTHOR], text=LESSON, ontology="library")
    registry = default_registry()
    context = ToolContext(workspace=workspace)

    described = registry.run(
        context, "describe_entity", {"ontology": "library", "entity": "Author"}
    )
    taken = registry.run(context, "get_block_about", {"ontology": "library", "entity": "Author"})
    other = registry.run(context, "describe_entity", {"ontology": "library", "entity": "Book"})

    for result in (described, taken):
        assert "Written about this (read one with show_block):" in result.text
        assert f"  {block.id}  not verified  {LESSON}" in result.text
    assert "Written about this" not in other.text


# ----- the tools: an agent writes freely --------------------------------------------


def test_an_agent_writes_down_what_it_learned(workspace: Workspace, store: BlockStore) -> None:
    evidence = take_author(workspace)
    context = ToolContext(workspace=workspace, caller="agent editor, run r-1")

    result = default_registry().run(
        context,
        "write_block",
        {
            "text": LESSON,
            "ontology": "library",
            "about": ["author"],  # a name is enough; the tool finds the IRI
            "based_on": [evidence.id],
        },
    )

    assert result.ok
    assert "(written)" in result.text.splitlines()[0]
    assert f"about:    {AUTHOR}" in result.text
    assert "recipe:   written, not taken from an ontology" in result.text
    assert result.text.endswith("only if a person verifies it.")
    (block,) = written_about(store, AUTHOR)
    assert block.created_by == "agent editor, run r-1"


def test_an_agent_revises_what_it_wrote(workspace: Workspace, store: BlockStore) -> None:
    block = write_block(store, about=[AUTHOR], text=LESSON, ontology="library")

    result = default_registry().run(
        ToolContext(workspace=workspace),
        "revise_block",
        {"block": block.id, "text": "Anonymous works have no Author at all."},
    )

    assert result.ok
    assert "(new version)" in result.text.splitlines()[0]
    assert len(store.get(block.id).versions) == 2


def test_writing_problems_come_back_as_explanations(workspace: Workspace) -> None:
    registry = default_registry()
    context = ToolContext(workspace=workspace)

    nothing = registry.run(context, "write_block", {})
    no_ontology = registry.run(context, "write_block", {"text": LESSON, "about": ["Author"]})
    unknown_thing = registry.run(
        context, "write_block", {"text": LESSON, "ontology": "library", "about": ["Poem"]}
    )

    assert nothing == ToolResult(
        ok=False, text="give either text or statements for a written block, and not both"
    )
    assert not no_ontology.ok
    assert "also name the ontology" in no_ontology.text
    assert not unknown_thing.ok
    assert "nothing is called 'Poem'" in unknown_thing.text


# ----- from short-term to long-term memory -------------------------------------------


def test_a_written_block_reaches_the_endpoint_only_when_verified(
    workspace: Workspace, store: BlockStore, running: EndpointDriver
) -> None:
    evidence = take_author(workspace)
    lesson = write_block(
        store, about=[AUTHOR], text=LESSON, ontology="library", based_on=[evidence.id]
    )
    query = (
        f"SELECT ?text WHERE {{ GRAPH <{RECORDS_GRAPH}> "
        f"{{ ?block sa:about <{AUTHOR}> ; sa:kind 'written' ; sa:hasVersion ?v . "
        "?v sa:text ?text } }"
    )

    sync_memory(workspace, running)
    assert ask_memory(running, query).splitlines() == ["text"]  # no rows: not verified yet

    verify_block(store, lesson.id, by="ann")
    sync_memory(workspace, running)

    assert ask_memory(running, query).splitlines() == ["text", LESSON]
    # The memory also says what the lesson rests on.
    evidence_iri = f"urn:semantic-agent:block:{evidence.id}@{evidence.latest.version}"
    assert ask_memory(running, f"ASK {{ GRAPH ?g {{ ?b sa:basedOn <{evidence_iri}> }} }}") == "yes"


def test_verified_facts_can_be_asked_as_statements(
    workspace: Workspace, store: BlockStore, running: EndpointDriver
) -> None:
    graph, _fingerprint = workspace.load_graph("library")
    facts = write_block(
        store,
        about=[AUTHOR],
        statements=':Author rdfs:comment "Someone who has written a book."@en .',
        ontology="library",
        graph=graph,
    )
    verify_block(store, facts.id, by="ann")
    sync_memory(workspace, running)

    # The statements live in a graph of their own, named in the records.
    answer = ask_memory(
        running,
        f"SELECT ?comment WHERE {{ GRAPH <{RECORDS_GRAPH}> {{ ?v sa:statementsIn ?g }} "
        f"GRAPH ?g {{ <{AUTHOR}> rdfs:comment ?comment }} }}",
    )

    assert answer.splitlines() == ["comment", "Someone who has written a book."]


# ----- the commands -------------------------------------------------------------------


def run(workspace: Workspace, *arguments: str) -> tuple[int, str]:
    """Run ``semantic-agent block <arguments>``; return exit code and output."""

    result = runner.invoke(app, ["block", *arguments, "--project", str(workspace.root)])
    return result.exit_code, result.output


def test_block_write_and_revise_commands(workspace: Workspace, store: BlockStore) -> None:
    code, output = run(
        workspace, "write", "--ontology", "library", "--about", "Author", "--text", LESSON
    )

    assert code == 0
    assert "(written)" in output.splitlines()[0]
    assert f"about:    {AUTHOR}" in output
    assert "form:     plain text, read-only" in output
    (block,) = store.all()

    code, output = run(workspace, "revise", block.id, "--text", "A better lesson.")
    assert code == 0
    assert "(new version)" in output.splitlines()[0]

    code, output = run(workspace, "show", block.id)
    assert "All versions, oldest first:" in output


def test_block_write_reads_statements_from_a_file(workspace: Workspace, store: BlockStore) -> None:
    facts = workspace.root / "facts.ttl"
    facts.write_text(":Author rdfs:comment 'Writes books.'@en .\n", encoding="utf-8")

    code, output = run(
        workspace, "write", "--ontology", "library", "--about", "Author", "--statements", str(facts)
    )

    assert code == 0
    assert "form:     1 statements, read-only" in output


def test_block_write_reports_a_statements_file_in_another_encoding(
    workspace: Workspace, store: BlockStore
) -> None:
    # An editor saved the file as Latin-1: the "é" is one byte that is not UTF-8.
    facts = workspace.root / "facts.ttl"
    facts.write_bytes(":Author rdfs:comment 'Écrit des livres.'@fr .\n".encode("latin-1"))

    code, output = run(
        workspace, "write", "--ontology", "library", "--about", "Author", "--statements", str(facts)
    )

    # A message, and not a UnicodeDecodeError.
    assert code == 1
    assert "facts.ttl: it is not text in UTF-8" in output
    assert store.all() == []


def test_block_write_reports_problems(workspace: Workspace) -> None:
    code, output = run(workspace, "write")
    assert code == 1
    assert "either text or statements" in output

    code, output = run(workspace, "write", "--about", "Author", "--text", LESSON)
    assert code == 1
    assert "--about needs --ontology" in output

    code, output = run(
        workspace, "write", "--ontology", "library", "--about", "Poem", "--text", LESSON
    )
    assert code == 1
    assert "nothing is called 'Poem'" in output
