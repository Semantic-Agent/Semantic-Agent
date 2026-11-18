"""Tests for the tools that take blocks and propose changes.

These are the tools an agent uses to read an ontology in detail and to
change it. Each test runs them the way an agent would: by name, with
arguments, getting text back. What blocks and proposals themselves do is
tested in ``test_blocks.py`` and ``test_proposals.py``.
"""

import re
from pathlib import Path

import pytest

from semantic_agent.proposals import ProposalStore, accept_proposal
from semantic_agent.tools import ToolContext, ToolResult, default_registry
from semantic_agent.workspace import Workspace, write_manifest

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
:Novel a owl:Class ; rdfs:subClassOf :Book .
:writes a owl:ObjectProperty ; rdfs:domain :Author ; rdfs:range :Book .
"""
# Line 5 is the Person class. Line 9 is the Book class.


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    """The context of an agent's tools, in a workspace holding the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return ToolContext(workspace=Workspace.load(tmp_path), caller="agent tester, run 1")


def run(context: ToolContext, name: str, **arguments: object) -> ToolResult:
    """Run one of the program's tools."""

    return default_registry().run(context, name, arguments)


def block_ref(result: ToolResult) -> str:
    """Read "id@version" out of the first line of a block ("Block b-...@...")."""

    match = re.search(r"Block (b-[0-9a-f]{10}@[0-9a-f]+)", result.text)
    assert match is not None, result.text
    return match.group(1)


def proposal_id(result: ToolResult) -> str:
    """Read the id out of the first line of a proposal ("Proposal p-...")."""

    match = re.search(r"Proposal (p-[0-9a-f]{10})", result.text)
    assert match is not None, result.text
    return match.group(1)


def content_of(result: ToolResult) -> str:
    """Return the content of a block: everything after the first empty line."""

    return result.text.split("\n\n", 1)[1]


# ----- taking blocks ---------------------------------------------------------------


def test_get_block_about_returns_the_thing_as_turtle(context: ToolContext) -> None:
    result = run(context, "get_block_about", ontology="library", entity="author", note="a look")

    assert result.ok
    assert "(new)" in result.text.splitlines()[0]
    assert f"recipe:   everything about <{NS}Author>" in result.text
    assert "form:     6 statements, can be rewritten" in result.text
    assert "note:     a look" in result.text
    assert ":Author a owl:Class" in content_of(result)

    # The record says which agent took the block.
    block_id = block_ref(result).split("@")[0]
    record = (context.workspace.blocks_dir / f"{block_id}.json").read_text(encoding="utf-8")
    assert '"created_by": "agent tester, run 1"' in record


def test_get_block_mentions_returns_what_refers_to_the_thing(context: ToolContext) -> None:
    result = run(context, "get_block_mentions", ontology="library", entity="Book")

    assert result.ok
    assert ":Novel rdfs:subClassOf :Book" in result.text
    assert ":writes rdfs:range :Book" in result.text


def test_get_block_lines_returns_the_statements_of_a_span(context: ToolContext) -> None:
    result = run(context, "get_block_lines", ontology="library", first_line=5, last_line=5)
    backwards = run(context, "get_block_lines", ontology="library", first_line=9, last_line=5)

    assert result.ok
    assert "recipe:   lines 5 to 5 of library.ttl" in result.text
    assert ":Person a owl:Class" in result.text
    assert backwards == ToolResult(ok=False, text="last_line must not be smaller than first_line")


def test_get_block_query_returns_statements_or_a_table(context: ToolContext) -> None:
    prefixes = "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
    statements = run(
        context,
        "get_block_query",
        ontology="library",
        query=prefixes + "CONSTRUCT { ?c rdfs:subClassOf ?p } WHERE { ?c rdfs:subClassOf ?p . "
        "FILTER(isIRI(?p)) }",
    )
    table = run(
        context,
        "get_block_query",
        ontology="library",
        query=prefixes
        + "SELECT ?c WHERE { ?c rdfs:subClassOf ?p . FILTER(isIRI(?p)) } ORDER BY ?c",
    )

    assert "form:     2 statements, can be rewritten" in statements.text
    assert "form:     a table, read-only" in table.text
    assert content_of(table).splitlines() == ["c", ":Author", ":Novel"]


def test_combine_show_and_list_blocks(context: ToolContext) -> None:
    author = block_ref(run(context, "get_block_about", ontology="library", entity="Author"))
    person = block_ref(run(context, "get_block_about", ontology="library", entity="Person"))

    combined = run(context, "combine_blocks", blocks=[author, person])
    shown = run(context, "show_block", block=author)
    listed = run(context, "list_blocks", ontology="library")
    about_person = run(context, "list_blocks", about=NS + "Person")

    assert combined.ok
    assert "title:    About Author + About Person" in combined.text
    assert shown.ok
    assert shown.text.startswith(f"Block {author}\n")  # as stored: no "(new)"
    assert len(listed.text.splitlines()) == 3  # Author, Person, and the two combined
    assert len(about_person.text.splitlines()) == 2  # Person, and the combination


def test_refresh_block_says_whether_the_ontology_still_says_the_same(
    context: ToolContext,
) -> None:
    author = block_ref(run(context, "get_block_about", ontology="library", entity="Author"))

    # Nothing has changed since the block was taken.
    same = run(context, "refresh_block", block=author)

    assert same.ok
    assert same.text.startswith(f"Block {author}  (unchanged)\n")

    # A person accepts a change to Author: "writes some Book" becomes "writes only Book".
    made = run(
        context,
        "propose_replace",
        block=author,
        turtle=content_of(same).replace("someValuesFrom", "allValuesFrom"),
        note="an author writes only books",
    )
    assert made.ok, made.text
    accept_proposal(context.workspace, proposal_id(made), decided_by="ann")

    changed = run(context, "refresh_block", block=author)

    # The same block has a new version, and the earlier one is kept.
    assert changed.ok
    block_id, _, first_version = author.partition("@")
    assert changed.text.startswith(f"Block {block_id}@")
    assert "  (new version)\n" in changed.text
    assert "allValuesFrom" in changed.text
    shown = run(context, "show_block", block=block_id)
    assert first_version in shown.text.splitlines()[-1]  # "All versions, oldest first: ..."


def test_refresh_block_explains_what_cannot_be_taken_again(context: ToolContext) -> None:
    written = run(
        context,
        "write_block",
        ontology="library",
        text="Authors are people.",
        about=["Author"],
    )
    assert written.ok, written.text

    unknown = run(context, "refresh_block", block="b-0000000000")
    a_written_block = run(context, "refresh_block", block=block_ref(written))

    assert not unknown.ok
    assert "no block 'b-0000000000'" in unknown.text
    assert not a_written_block.ok
    assert "a written block has no recipe" in a_written_block.text


def test_block_problems_come_back_as_explanations(context: ToolContext) -> None:
    unknown_thing = run(context, "get_block_about", ontology="library", entity="Poem")
    unknown_block = run(context, "show_block", block="b-0000000000")
    one_block = run(context, "combine_blocks", blocks=["b-0000000000"])
    nothing = run(context, "list_blocks")

    assert not unknown_thing.ok
    assert "nothing is called 'Poem'" in unknown_thing.text
    assert not unknown_block.ok
    assert "no block 'b-0000000000'" in unknown_block.text
    assert not one_block.ok  # at least two blocks are needed
    assert nothing == ToolResult(ok=True, text="No blocks.")


# ----- proposing changes -----------------------------------------------------------


def test_an_agent_rewrites_a_block(context: ToolContext) -> None:
    # 1. Read the class.
    block = run(context, "get_block_about", ontology="library", entity="Author")
    # 2. Rewrite its Turtle: "some" becomes "only".
    rewritten = content_of(block).replace("owl:someValuesFrom", "owl:allValuesFrom")
    # 3. Hand the rewrite back.
    made = run(
        context,
        "propose_replace",
        block=block_ref(block),
        turtle=rewritten,
        note="authors write only books",
    )

    assert made.ok
    assert "change:   replace a block by a rewritten version" in made.text
    assert "made by:  agent tester, run 1" in made.text
    assert "Takes out 4 statements:" in made.text
    assert "Puts in 4 statements:" in made.text
    assert made.text.endswith("A person has to accept this proposal first.")

    # Nothing has changed: the proposal is waiting for a person.
    proposal = ProposalStore(context.workspace.proposals_dir).get(proposal_id(made))
    assert proposal.status == "proposed"
    described = run(context, "describe_entity", ontology="library", entity="Author")
    assert "writes some Book" in described.text

    # Once a person accepts it, the tools see the changed ontology.
    accept_proposal(context.workspace, proposal.id, decided_by="ann")
    described = run(context, "describe_entity", ontology="library", entity="Author")
    assert "writes only Book" in described.text
    shown = run(context, "show_proposal", proposal=proposal.id)
    assert shown.text.endswith("Accepted by ann.")


def test_propose_add_and_list_proposals(context: ToolContext) -> None:
    made = run(
        context,
        "propose_add",
        ontology="library",
        turtle=":Essay a owl:Class ; rdfs:subClassOf :Book .",
        note="essays are books",
    )

    assert made.ok
    assert "Puts in 2 statements:" in made.text
    listed = run(context, "list_proposals", status="proposed")
    assert listed.text == f"{proposal_id(made)}  proposed  library  add  essays are books"
    assert run(context, "list_proposals", status="accepted").text == "No proposals."
    waiting = run(context, "show_proposal", proposal=proposal_id(made))
    assert waiting.text.endswith("Not decided yet.")


def test_propose_remove_needs_cascade_for_a_thing_that_is_used(context: ToolContext) -> None:
    block = block_ref(run(context, "get_block_about", ontology="library", entity="Book"))

    refused = run(context, "propose_remove", block=block)
    made = run(context, "propose_remove", block=block, cascade=True)

    # The refusal tells the model what to do next.
    assert not refused.ok
    assert "still refer to" in refused.text
    assert "cascade" in refused.text
    assert made.ok
    assert ":Novel rdfs:subClassOf :Book" in made.text  # a statement elsewhere goes too


def test_proposal_problems_come_back_as_explanations(context: ToolContext) -> None:
    block = block_ref(run(context, "get_block_about", ontology="library", entity="Author"))

    bad_turtle = run(context, "propose_add", ontology="library", turtle=":Essay a a a .")
    other_thing = run(
        context, "propose_replace", block=block, turtle=":Book rdfs:subClassOf :Person ."
    )
    unknown = run(context, "show_proposal", proposal="p-0000000000")
    bad_status = run(context, "list_proposals", status="pending")

    assert not bad_turtle.ok
    assert "the Turtle text cannot be read" in bad_turtle.text
    assert not other_thing.ok
    assert "does not describe" in other_thing.text
    assert not unknown.ok
    assert "no proposal 'p-0000000000'" in unknown.text
    assert not bad_status.ok
    assert "status:" in bad_status.text  # the argument that is wrong is named


def test_no_tool_accepts_a_proposal() -> None:
    # Changing an ontology is for a person to decide.
    names = [tool.name for tool in default_registry().all()]

    assert not [name for name in names if "accept" in name or "reject" in name]
    # A tool reads, writes working material, or proposes. None does more.
    assert {tool.effect for tool in default_registry().all()} == {"read", "write", "propose"}
