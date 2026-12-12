"""Tests for proposals: the three ways to change an ontology, and deciding on them.

Every test works on a temporary workspace that holds one small ontology,
``library``. A test makes a proposal, accepts or rejects it, loads the
ontology again and checks what the records now say. The original file must
never change.
"""

import errno
import json
from pathlib import Path

import pytest
from rdflib import RDF, URIRef

from semantic_agent.blocks import Block, BlockStore, Selector, fetch_block
from semantic_agent.check import check_ontology
from semantic_agent.ontology import (
    Ontology,
    OntologyError,
    Removal,
    load_ontology,
    read_removals,
)
from semantic_agent.ontology import changes as changes_module
from semantic_agent.proposals import (
    ProposalError,
    ProposalStore,
    accept_proposal,
    check_proposal,
    propose_add,
    propose_remove,
    propose_replace,
    read_change_log,
    reject_proposal,
)
from semantic_agent.proposals import decide as decide_module
from semantic_agent.state import StateError
from semantic_agent.workspace import ManifestError, Workspace, write_manifest

NS = "http://example.org/lib#"  # every name in the test ontology starts with this
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
SUBCLASS_OF = RDFS + "subClassOf"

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
:Poem a owl:Class .
:Draft a owl:Class .
:writes a owl:ObjectProperty ; rdfs:domain :Author ; rdfs:range :Book .
[] a owl:AllDisjointClasses ; owl:members ( :Person :Book :Poem ) .
:anna a owl:NamedIndividual , :Author ; :writes :emma .
:emma a owl:NamedIndividual , :Novel .
"""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A workspace that declares the library ontology."""

    (tmp_path / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    write_manifest(tmp_path, '[ontologies.library]\nsource = "library.ttl"\n')
    return Workspace.load(tmp_path)


def records(workspace: Workspace) -> Ontology:
    """Load the library ontology, with its accepted changes, as records."""

    return load_ontology(
        workspace.ontology_source("library"),
        workspace.ontology_overlay("library"),
        workspace.ontology_removed("library"),
    )


def take(workspace: Workspace, selector: Selector) -> Block:
    """Take a block from the library ontology as it is now."""

    graph, fingerprint = workspace.load_graph("library")
    block, _outcome = fetch_block(
        BlockStore(workspace.blocks_dir), "library", graph, fingerprint, selector, workspace.root
    )
    return block


def about(workspace: Workspace, name: str) -> Block:
    """Take the block that holds everything about one thing."""

    return take(workspace, Selector(kind="entity", iri=NS + name))


def library_with(workspace: Workspace, more_turtle: str) -> None:
    """Write more statements into the library's file, before anything is taken from it."""

    source = workspace.ontology_source("library")
    source.write_text(LIBRARY_TTL + more_turtle, encoding="utf-8")


def files_of(workspace: Workspace) -> dict[Path, bytes]:
    """Return every file the workspace keeps, with its contents.

    The cache is left out: it holds the lock file, which is not a record.
    """

    return {
        path: path.read_bytes()
        for path in workspace.space.rglob("*")
        if path.is_file() and "cache" not in path.parts
    }


# ----- propose add ----------------------------------------------------------------


def test_add_changes_nothing_until_it_is_accepted(workspace: Workspace) -> None:
    proposal = propose_add(
        workspace, "library", ":Essay a owl:Class ; rdfs:subClassOf :Book .", note="a new class"
    )

    assert proposal.status == "proposed"
    assert proposal.kind == "add"
    assert proposal.removals == ()
    assert ":Essay a owl:Class" in proposal.additions
    assert ProposalStore(workspace.proposals_dir).get(proposal.id) == proposal
    assert NS + "Essay" not in records(workspace).classes

    accepted = accept_proposal(workspace, proposal.id)

    assert accepted.status == "accepted"
    assert accepted.fingerprint_before != accepted.fingerprint_after
    after = records(workspace)
    assert after.content_hash == accepted.fingerprint_after
    assert after.classes[NS + "Essay"].parents == (NS + "Book",)
    # The original file is untouched; the new statements are in the overlay.
    assert workspace.ontology_source("library").read_text(encoding="utf-8") == LIBRARY_TTL
    assert workspace.ontology_overlay("library").is_file()
    assert not workspace.ontology_removed("library").exists()


def test_add_leaves_out_what_the_ontology_already_says(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Novel a owl:Class ; rdfs:label 'Novel'@en .")

    assert "rdfs:label" in proposal.additions
    assert "owl:Class" not in proposal.additions  # already stated


def test_add_refuses_when_there_is_nothing_new(workspace: Workspace) -> None:
    with pytest.raises(ProposalError, match="already says all of this"):
        propose_add(workspace, "library", ":Novel rdfs:subClassOf :Book .")
    with pytest.raises(ProposalError, match="holds no statements"):
        propose_add(workspace, "library", "# only a comment\n")


def test_add_refuses_an_unknown_ontology(workspace: Workspace) -> None:
    with pytest.raises(ManifestError, match="no ontology named 'films'"):
        propose_add(workspace, "films", ":Essay a owl:Class .")


def test_the_same_addition_is_accepted_only_once(workspace: Workspace) -> None:
    # The same five statements are proposed twice, each time while the
    # ontology does not make them. Four of them are a formula.
    essay = (
        ":Essay a owl:Class ; rdfs:subClassOf "
        "[ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] ."
    )
    first = propose_add(workspace, "library", essay)
    second = propose_add(workspace, "library", essay)
    accept_proposal(workspace, first.id)
    statements_before = len(workspace.load_graph("library")[0])

    with pytest.raises(ProposalError, match="already says 5 of the 5 statements"):
        accept_proposal(workspace, second.id)
    with pytest.raises(ProposalError, match="already says 5 of the 5 statements"):
        check_proposal(workspace, second)

    # The formula is in the ontology once, not twice.
    assert len(workspace.load_graph("library")[0]) == statements_before
    assert len(records(workspace).classes[NS + "Essay"].superclass_expressions) == 1
    assert ProposalStore(workspace.proposals_dir).get(second.id).status == "proposed"


def test_an_addition_is_refused_if_the_ontology_says_part_of_it_by_then(
    workspace: Workspace,
) -> None:
    formula = (
        ":Poem rdfs:subClassOf "
        "[ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] ."
    )
    small = propose_add(workspace, "library", formula)
    large = propose_add(workspace, "library", formula + '\n:Poem rdfs:label "Poem"@en .')
    accept_proposal(workspace, small.id)

    with pytest.raises(ProposalError, match="already says 4 of the 5 statements") as caught:
        accept_proposal(workspace, large.id)

    # The message says what to do, and nothing of the proposal was put in.
    assert "Make the proposal again" in str(caught.value)
    poem = records(workspace).classes[NS + "Poem"]
    assert len(poem.superclass_expressions) == 1
    assert poem.labels == ()
    # It names what is already there: the formula, written on one line.
    assert (
        "Already there: :Poem rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :writes ; "
        "owl:someValuesFrom :Book ]. Make the proposal again"
    ) in str(caught.value)


def test_a_refused_addition_names_the_statement_that_is_already_there(
    workspace: Workspace,
) -> None:
    # Two proposals share one plain statement; the first is accepted.
    first = propose_add(workspace, "library", ":Essay a owl:Class .")
    second = propose_add(workspace, "library", ':Essay a owl:Class ; rdfs:label "Essay"@en .')
    accept_proposal(workspace, first.id)

    with pytest.raises(ProposalError, match="already says 1 of the 2 statements") as caught:
        accept_proposal(workspace, second.id)

    # The message names the statement, so it is clear what is left to propose.
    assert "Already there: :Essay a owl:Class. Make the proposal again" in str(caught.value)
    # Looking at the proposal says the same, before an accept is tried.
    with pytest.raises(ProposalError) as looked_at:
        check_proposal(workspace, second)
    assert str(looked_at.value) == str(caught.value)


def test_a_refused_addition_names_three_statements_and_counts_the_rest(
    workspace: Workspace,
) -> None:
    five_classes = "".join(f":Kind{number} a owl:Class .\n" for number in range(1, 6))
    first = propose_add(workspace, "library", five_classes)
    second = propose_add(workspace, "library", five_classes + ":Kind6 a owl:Class .")
    accept_proposal(workspace, first.id)

    with pytest.raises(ProposalError, match="already says 5 of the 6 statements") as caught:
        accept_proposal(workspace, second.id)

    assert (
        "Already there: :Kind1 a owl:Class; :Kind2 a owl:Class; :Kind3 a owl:Class; and 2 more."
    ) in str(caught.value)


# Two groups of statements that rdflib's Turtle writer does not keep. It
# writes every RDF list in the short form "( ... )", in which the cells of
# the list have no names and belong to that one list.
RDF_PREFIX = "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"

# Five statements: a list of two, whose second cell has a name of its own.
LIST_WITH_A_NAMED_CELL = RDF_PREFIX + (
    ":shelf :holds _:first .\n"
    "_:first rdf:first :Novel ; rdf:rest :secondCell .\n"
    ":secondCell rdf:first :Poem ; rdf:rest rdf:nil .\n"
)

# Six statements: a list of two, whose second cell a second statement uses.
LIST_WITH_A_SHARED_CELL = RDF_PREFIX + (
    ":shelf :holds _:first .\n"
    "_:first rdf:first :Novel ; rdf:rest _:second .\n"
    "_:second rdf:first :Poem ; rdf:rest rdf:nil .\n"
    ":box :holds _:second .\n"
)


@pytest.mark.parametrize(
    "turtle",
    [
        pytest.param(LIST_WITH_A_NAMED_CELL, id="a-list-with-a-named-cell"),
        pytest.param(LIST_WITH_A_SHARED_CELL, id="a-list-with-a-shared-cell"),
        # A whole decimal number without a point is written as 18.0, which
        # is another value text for the same number.
        pytest.param(':Book :pages "18"^^<http://www.w3.org/2001/XMLSchema#decimal> .', id="18"),
    ],
)
def test_add_refuses_statements_that_would_not_be_stored_as_they_are(
    workspace: Workspace, turtle: str
) -> None:
    before = files_of(workspace)

    with pytest.raises(ProposalError, match="say something else") as refused:
        propose_add(workspace, "library", turtle)

    # The message names the cases known, and nothing was kept.
    assert "a cell inside an RDF list" in str(refused.value)
    assert "18.0" in str(refused.value)
    assert ProposalStore(workspace.proposals_dir).all() == []
    assert files_of(workspace) == before


def test_accept_refuses_statements_that_only_together_cannot_be_stored(
    workspace: Workspace,
) -> None:
    # Two additions that can each be stored as they are: a cell with a name
    # of its own, and a list that goes on with that cell.
    cell = propose_add(
        workspace, "library", RDF_PREFIX + ":secondCell rdf:first :Poem ; rdf:rest rdf:nil ."
    )
    the_list = propose_add(
        workspace,
        "library",
        RDF_PREFIX + ":shelf :holds [ rdf:first :Novel ; rdf:rest :secondCell ] .",
    )
    accept_proposal(workspace, cell.id)
    before = files_of(workspace)

    # In one overlay they are a list of two with a named second cell, which
    # would be written as "( :Novel :Poem )": the name would be gone.
    with pytest.raises(OntologyError, match="say something else"):
        accept_proposal(workspace, the_list.id)

    # Nothing was written, and the proposal is still open.
    assert files_of(workspace) == before
    assert ProposalStore(workspace.proposals_dir).get(the_list.id).status == "proposed"
    graph, _fingerprint = workspace.load_graph("library")
    assert (URIRef(NS + "secondCell"), RDF.first, URIRef(NS + "Poem")) in graph


# ----- propose replace ------------------------------------------------------------


def test_replace_records_only_the_difference(workspace: Workspace) -> None:
    block = about(workspace, "Author")
    rewritten = block.latest.content.replace("owl:someValuesFrom", "owl:allValuesFrom")

    proposal = propose_replace(workspace, block.id, rewritten)

    assert proposal.kind == "replace"
    assert proposal.based_on == (f"{block.id}@{block.latest.version}",)
    # Only the formula changed: one entry out, one formula in.
    assert [removal.kind for removal in proposal.removals] == ["formula"]
    assert "owl:allValuesFrom :Book" in proposal.additions
    assert ":Person" not in proposal.additions  # the parent link did not change

    accept_proposal(workspace, proposal.id)

    author = records(workspace).classes[NS + "Author"]
    assert author.parents == (NS + "Person",)
    assert [expression.kind for expression in author.superclass_expressions] == ["only"]
    assert workspace.ontology_source("library").read_text(encoding="utf-8") == LIBRARY_TTL


def test_replace_refuses_statements_about_other_things(workspace: Workspace) -> None:
    block = about(workspace, "Author")
    rewritten = block.latest.content + "\n:Book rdfs:subClassOf :Person .\n"

    with pytest.raises(ProposalError, match=r"does not describe: <http://example.org/lib#Book>"):
        propose_replace(workspace, block.id, rewritten)


def test_replace_refuses_a_rewrite_that_changes_nothing(workspace: Workspace) -> None:
    block = about(workspace, "Author")

    with pytest.raises(ProposalError, match="says the same"):
        propose_replace(workspace, block.id, block.latest.content)
    with pytest.raises(ProposalError, match="holds no statements"):
        propose_replace(workspace, block.id, "")


def test_replace_notices_a_change_in_who_shares_a_nameless_node(workspace: Workspace) -> None:
    # Two roles, played by one nameless person.
    library_with(
        workspace,
        ":lead :playedBy _:someone .\n:narrator :playedBy _:someone .\n_:someone a :Person .\n",
    )
    both_roles = Selector(
        kind="union",
        parts=(
            Selector(kind="entity", iri=NS + "lead"),
            Selector(kind="entity", iri=NS + "narrator"),
        ),
    )
    block = take(workspace, both_roles)

    # The rewrite gives each role a person of its own, of whom the same is said.
    rewritten = ":lead :playedBy [ a :Person ] .\n:narrator :playedBy [ a :Person ] .\n"
    proposal = propose_replace(workspace, block.id, rewritten)
    accept_proposal(workspace, proposal.id)

    graph, _fingerprint = workspace.load_graph("library")
    played_by = URIRef(NS + "playedBy")
    lead_player = graph.value(URIRef(NS + "lead"), played_by)
    narrator_player = graph.value(URIRef(NS + "narrator"), played_by)
    assert lead_player != narrator_player  # two persons now
    assert (lead_player, RDF.type, URIRef(NS + "Person")) in graph
    assert (narrator_player, RDF.type, URIRef(NS + "Person")) in graph
    assert len(list(graph.subject_objects(played_by))) == 2
    assert all(finding.ok for finding in check_ontology(workspace, "library"))


def test_a_proposal_goes_stale_when_its_block_changes(workspace: Workspace) -> None:
    block = about(workspace, "Author")
    first = propose_replace(
        workspace, block.id, block.latest.content.replace("owl:someValuesFrom", "owl:allValuesFrom")
    )
    second = propose_replace(
        workspace, block.id, block.latest.content + '\n:Author rdfs:label "Author"@en .\n'
    )

    accept_proposal(workspace, first.id)

    # The second proposal was worked out from what Author said before.
    with pytest.raises(ProposalError, match="not at version"):
        check_proposal(workspace, second)
    with pytest.raises(ProposalError, match="not at version"):
        accept_proposal(workspace, second.id)
    # A new rewrite that names the old version is refused in the same way.
    with pytest.raises(ProposalError, match="not at version"):
        propose_replace(workspace, f"{block.id}@{block.latest.version}", block.latest.content)
    assert records(workspace).classes[NS + "Author"].labels == ()  # the label was never added


def test_a_proposal_goes_stale_when_the_statements_of_its_lines_block_change(
    workspace: Workspace,
) -> None:
    # Lines 10 and 11 of the file are the classes Novel and Poem. The file
    # itself never changes, so what these lines say never changes either.
    block = take(workspace, Selector(kind="lines", file="library.ttl", first_line=10, last_line=11))
    first = propose_replace(
        workspace,
        block.id,
        block.latest.content.replace("rdfs:subClassOf :Book", "rdfs:subClassOf :Person"),
    )
    second = propose_replace(
        workspace, block.id, block.latest.content + '\n:Poem rdfs:label "Poem"@en .\n'
    )

    accept_proposal(workspace, first.id)

    # The second proposal was worked out from statements the ontology no
    # longer makes: Novel is a kind of Person now.
    with pytest.raises(ProposalError, match="is out of date"):
        check_proposal(workspace, second)
    with pytest.raises(ProposalError, match="is out of date"):
        accept_proposal(workspace, second.id)
    # A new rewrite of the block is refused as well: it cannot be rewritten any more.
    with pytest.raises(ProposalError, match="read-only"):
        propose_replace(
            workspace, block.id, block.latest.content + '\n:Poem rdfs:label "Poem"@en .\n'
        )
    assert records(workspace).classes[NS + "Poem"].labels == ()  # the label was never added


def test_a_read_only_block_cannot_be_replaced(workspace: Workspace) -> None:
    table = take(workspace, Selector(kind="query", query="SELECT ?c WHERE { ?c a owl:Class }"))

    with pytest.raises(ProposalError, match="read-only"):
        propose_replace(workspace, table.id, ":Essay a owl:Class .")


# ----- propose remove -------------------------------------------------------------


def test_remove_one_statement(workspace: Workspace) -> None:
    block = take(
        workspace,
        Selector(kind="statement", statement=(NS + "Novel", SUBCLASS_OF, NS + "Book")),
    )

    proposal = propose_remove(workspace, block.id)
    accept_proposal(workspace, proposal.id)

    assert records(workspace).classes[NS + "Novel"].parents == ()
    # The removed list says which proposal each entry came from.
    removed = read_removals(workspace.ontology_removed("library"))
    assert [(entry.kind, entry.proposal) for entry in removed] == [("statement", proposal.id)]
    assert not workspace.ontology_overlay("library").exists()


def test_remove_a_group_that_hangs_from_nothing(workspace: Workspace) -> None:
    # Line 14 of the file is the group "Person, Book and Poem are disjoint".
    block = take(workspace, Selector(kind="lines", file="library.ttl", first_line=14, last_line=14))

    proposal = propose_remove(workspace, block.id)

    # One entry for the whole group; it has no thing to hang from.
    assert [(entry.kind, entry.subject) for entry in proposal.removals] == [("formula", "")]

    accept_proposal(workspace, proposal.id)

    assert records(workspace).classes[NS + "Person"].disjoint_with == ()


def workspace_with_file(root: Path, file_name: str, text: str) -> Workspace:
    """A workspace whose library ontology is the file ``file_name``, holding ``text``."""

    (root / file_name).write_text(text, encoding="utf-8")
    write_manifest(root, f'[ontologies.library]\nsource = "{file_name}"\n')
    return Workspace.load(root)


def statements_of(workspace: Workspace) -> list[str]:
    """Return the statements of the library ontology, one N-Triples line each, sorted."""

    graph, _fingerprint = workspace.load_graph("library")
    return sorted(graph.serialize(format="nt").strip().splitlines())


def test_removing_a_line_removes_the_statement_of_that_line(tmp_path: Path) -> None:
    # The same prefix is given a second meaning halfway down the file, so
    # lines 2 and 4 read alike and say different things.
    workspace = workspace_with_file(
        tmp_path,
        "library.ttl",
        '@prefix ex: <urn:one:> .\nex:S <urn:p> "same" .\n'
        '@prefix ex: <urn:two:> .\nex:S <urn:p> "same" .\n',
    )
    line_2 = take(workspace, Selector(kind="lines", file="library.ttl", first_line=2, last_line=2))

    proposal = propose_remove(workspace, line_2.id)
    accept_proposal(workspace, proposal.id)

    # The statement of line 2 went, and that of line 4 is still there.
    assert statements_of(workspace) == ['<urn:two:S> <urn:p> "same" .']


def test_removing_a_line_leaves_a_statement_on_the_line_of_its_prefix(tmp_path: Path) -> None:
    # Line 1 declares the prefix and, after it, makes a statement about Person.
    workspace = workspace_with_file(
        tmp_path,
        "library.ttl",
        "@prefix : <http://example.org/lib#> . :Person a :Class .\n:Book a :Class .\n",
    )
    line_2 = take(workspace, Selector(kind="lines", file="library.ttl", first_line=2, last_line=2))

    proposal = propose_remove(workspace, line_2.id)
    accept_proposal(workspace, proposal.id)

    type_iri = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
    assert statements_of(workspace) == [f"<{NS}Person> {type_iri} <{NS}Class> ."]


def test_lines_from_inside_an_rdf_xml_element_cannot_be_removed(tmp_path: Path) -> None:
    # Book is described twice: inside Shelf, where its label inherits the
    # language of Shelf (lines 7 to 9), and on its own, with no language.
    workspace = workspace_with_file(
        tmp_path,
        "library.owl",
        '<?xml version="1.0"?>\n'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"\n'
        '         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"\n'
        '         xmlns:lib="http://example.org/lib#">\n'
        '  <rdf:Description rdf:about="http://example.org/lib#Shelf" xml:lang="en">\n'
        "    <lib:holds>\n"
        '      <rdf:Description rdf:about="http://example.org/lib#Book">\n'
        "        <rdfs:label>Book</rdfs:label>\n"
        "      </rdf:Description>\n"
        "    </lib:holds>\n"
        "  </rdf:Description>\n"
        '  <rdf:Description rdf:about="http://example.org/lib#Book">\n'
        "    <rdfs:label>Book</rdfs:label>\n"
        "  </rdf:Description>\n"
        "</rdf:RDF>\n",
    )
    before = statements_of(workspace)
    inner = take(workspace, Selector(kind="lines", file="library.owl", first_line=7, last_line=9))

    # Read on their own, the lines would give the label without a language:
    # the statement of other lines. So they are text, and nothing is removed.
    assert inner.latest.form == "text"
    with pytest.raises(ProposalError, match="is read-only"):
        propose_remove(workspace, inner.id)
    assert statements_of(workspace) == before
    assert f'<{NS}Book> <{RDFS}label> "Book" .' in before
    assert f'<{NS}Book> <{RDFS}label> "Book"@en .' in before


def test_remove_a_thing_nothing_refers_to(workspace: Workspace) -> None:
    proposal = propose_remove(workspace, about(workspace, "Draft").id)
    accept_proposal(workspace, proposal.id)

    assert NS + "Draft" not in records(workspace).classes


def test_removing_a_thing_leaves_the_formula_it_shares_with_another(workspace: Workspace) -> None:
    # Poet and Essayist are subclasses of one and the same nameless restriction.
    library_with(
        workspace,
        ":Poet a owl:Class ; rdfs:subClassOf _:writer .\n"
        ":Essayist a owl:Class ; rdfs:subClassOf _:writer .\n"
        "_:writer a owl:Restriction ; owl:onProperty :writes ; owl:allValuesFrom :Poem .\n",
    )
    essayist_before = records(workspace).classes[NS + "Essayist"]
    assert [formula.text() for formula in essayist_before.superclass_expressions] == [
        "writes only Poem"
    ]

    proposal = propose_remove(workspace, about(workspace, "Poet").id)
    accept_proposal(workspace, proposal.id)

    after = records(workspace)
    assert NS + "Poet" not in after.classes
    # Only Poet's link to the restriction went: Essayist says what it said.
    assert after.classes[NS + "Essayist"] == essayist_before
    assert all(finding.ok for finding in check_ontology(workspace, "library"))


def test_remove_is_refused_while_something_refers_to_the_thing(workspace: Workspace) -> None:
    block = about(workspace, "Book")

    with pytest.raises(ProposalError, match="still refer to") as caught:
        propose_remove(workspace, block.id)

    # The message says how to see what refers to it.
    assert f"block get library --mentions {NS}Book" in str(caught.value)


def test_remove_is_refused_at_acceptance_if_something_refers_to_the_thing_by_then(
    workspace: Workspace,
) -> None:
    # When the removal is proposed, nothing refers to Draft.
    removal = propose_remove(workspace, about(workspace, "Draft").id)
    # Then a class is accepted that does.
    added = propose_add(workspace, "library", ":Sketch a owl:Class ; rdfs:subClassOf :Draft .")
    accept_proposal(workspace, added.id)

    with pytest.raises(ProposalError, match="no longer fits the ontology") as at_acceptance:
        accept_proposal(workspace, removal.id)
    with pytest.raises(ProposalError, match="no longer fits the ontology") as at_looking:
        check_proposal(workspace, removal)

    # The message says what refers to it.
    assert ":Sketch rdfs:subClassOf :Draft" in str(at_acceptance.value)
    assert ":Sketch rdfs:subClassOf :Draft" in str(at_looking.value)
    # Nothing was removed, and the proposal is still open.
    assert NS + "Draft" in records(workspace).classes
    assert not workspace.ontology_removed("library").exists()
    assert ProposalStore(workspace.proposals_dir).get(removal.id).status == "proposed"


def test_an_addition_is_refused_if_a_thing_it_refers_to_was_deleted_meanwhile(
    workspace: Workspace,
) -> None:
    # Sketch is proposed as a subclass of Draft. Before it is accepted,
    # another proposal takes Draft out.
    sketch = propose_add(workspace, "library", ":Sketch a owl:Class ; rdfs:subClassOf :Draft .")
    removal = propose_remove(workspace, about(workspace, "Draft").id)
    accept_proposal(workspace, removal.id)

    with pytest.raises(ProposalError, match="no longer fits the ontology") as caught:
        accept_proposal(workspace, sketch.id)

    # The message names the thing, and the proposal that took it out.
    assert (
        f"it refers to <{NS}Draft>, which proposal {removal.id} took out of 'library' "
        "after this one was made"
    ) in str(caught.value)
    # Sketch does not hang under a class that is no longer there.
    assert NS + "Sketch" not in records(workspace).classes
    assert ProposalStore(workspace.proposals_dir).get(sketch.id).status == "proposed"
    # Looking at the proposal says the same, before an accept is tried.
    with pytest.raises(ProposalError) as looked_at:
        check_proposal(workspace, sketch)
    assert str(looked_at.value) == str(caught.value)


def test_a_rewrite_is_refused_if_a_thing_it_newly_refers_to_was_deleted_meanwhile(
    workspace: Workspace,
) -> None:
    # A rewrite puts statements in as well. Here it makes Novel a kind of
    # Draft too. Before it is accepted, another proposal takes Draft out. The
    # block about Novel is as it was, so it is not what shows the change.
    novel = about(workspace, "Novel")
    rewrite = propose_replace(
        workspace, novel.id, novel.latest.content + "\n:Novel rdfs:subClassOf :Draft .\n"
    )
    removal = propose_remove(workspace, about(workspace, "Draft").id)
    accept_proposal(workspace, removal.id)

    with pytest.raises(ProposalError, match="no longer fits the ontology") as caught:
        accept_proposal(workspace, rewrite.id)

    # The same words as for an addition: the thing, and the proposal that took it out.
    assert (
        f"it refers to <{NS}Draft>, which proposal {removal.id} took out of 'library' "
        "after this one was made"
    ) in str(caught.value)
    # Novel does not hang under a class that is no longer there.
    assert records(workspace).classes[NS + "Novel"].parents == (NS + "Book",)
    assert ProposalStore(workspace.proposals_dir).get(rewrite.id).status == "proposed"
    # Looking at the proposal says the same, before an accept is tried.
    with pytest.raises(ProposalError) as looked_at:
        check_proposal(workspace, rewrite)
    assert str(looked_at.value) == str(caught.value)


def test_a_rewrite_may_newly_refer_to_a_thing_from_outside_the_ontology(
    workspace: Workspace,
) -> None:
    # foaf:Document was never a class of the library: it is not "deleted".
    # A removal is accepted in between, to see that it is not blamed.
    novel = about(workspace, "Novel")
    rewrite = propose_replace(
        workspace,
        novel.id,
        novel.latest.content + "\n:Novel rdfs:subClassOf <http://xmlns.com/foaf/0.1/Document> .\n",
    )
    removal = propose_remove(workspace, about(workspace, "Draft").id)
    accept_proposal(workspace, removal.id)

    accept_proposal(workspace, rewrite.id)

    assert "http://xmlns.com/foaf/0.1/Document" in records(workspace).classes[NS + "Novel"].parents


def test_an_addition_may_refer_to_a_thing_from_outside_the_ontology(
    workspace: Workspace,
) -> None:
    # foaf:Agent was never a class of the library: it is not "deleted", and a
    # subclass of a class from another ontology is an ordinary thing to add.
    # A removal is accepted in between, to see that it is not blamed.
    agent = propose_add(
        workspace, "library", ":Person rdfs:subClassOf <http://xmlns.com/foaf/0.1/Agent> ."
    )
    removal = propose_remove(workspace, about(workspace, "Draft").id)
    accept_proposal(workspace, removal.id)

    accept_proposal(workspace, agent.id)

    assert "http://xmlns.com/foaf/0.1/Agent" in records(workspace).classes[NS + "Person"].parents


def test_an_addition_may_refer_to_a_thing_that_was_put_back(workspace: Workspace) -> None:
    sketch = propose_add(workspace, "library", ":Sketch a owl:Class ; rdfs:subClassOf :Draft .")
    removal = propose_remove(workspace, about(workspace, "Draft").id)
    accept_proposal(workspace, removal.id)
    # Draft is put back before the first proposal is decided.
    back = propose_add(workspace, "library", ":Draft a owl:Class .")
    accept_proposal(workspace, back.id)

    accept_proposal(workspace, sketch.id)

    assert records(workspace).classes[NS + "Sketch"].parents == (NS + "Draft",)


def test_cascade_removes_everything_that_refers_to_the_thing(workspace: Workspace) -> None:
    block = about(workspace, "Book")

    proposal = propose_remove(workspace, block.id, cascade=True)

    # The proposal is based on two blocks: the thing, and what refers to it.
    assert len(proposal.based_on) == 2
    # The group of disjoint classes is shortened, not removed, and that
    # entry comes last.
    assert proposal.removals[-1] == Removal(kind="member", member=NS + "Book")

    accept_proposal(workspace, proposal.id)

    after = records(workspace)
    assert NS + "Book" not in after.classes
    assert after.classes[NS + "Novel"].parents == ()
    assert after.classes[NS + "Author"].superclass_expressions == ()  # "writes some Book" is gone
    assert after.properties[NS + "writes"].ranges == ()
    # Person and Poem are still disjoint with each other.
    assert after.classes[NS + "Person"].disjoint_with == (NS + "Poem",)
    # Nothing at all mentions Book any more.
    graph, _fingerprint = workspace.load_graph("library")
    assert NS + "Book" not in graph.serialize(format="nt")
    assert workspace.ontology_source("library").read_text(encoding="utf-8") == LIBRARY_TTL


def test_cascade_removes_the_uses_of_a_property(workspace: Workspace) -> None:
    proposal = propose_remove(workspace, about(workspace, "writes").id, cascade=True)
    accept_proposal(workspace, proposal.id)

    after = records(workspace)
    assert NS + "writes" not in after.properties
    assert after.classes[NS + "Author"].superclass_expressions == ()
    graph, _fingerprint = workspace.load_graph("library")
    assert NS + "writes" not in graph.serialize(format="nt")  # "anna writes emma" went too
    assert NS + "anna" in after.individuals


def test_cascade_only_applies_to_a_block_about_one_thing(workspace: Workspace) -> None:
    block = take(workspace, Selector(kind="mentions", iri=NS + "Book"))

    with pytest.raises(ProposalError, match="--cascade only applies"):
        propose_remove(workspace, block.id, cascade=True)


def test_removing_an_added_statement_edits_the_overlay(workspace: Workspace) -> None:
    added = propose_add(workspace, "library", ":Essay a owl:Class ; rdfs:subClassOf :Book .")
    accept_proposal(workspace, added.id)

    block = take(
        workspace,
        Selector(kind="statement", statement=(NS + "Essay", SUBCLASS_OF, NS + "Book")),
    )
    accept_proposal(workspace, propose_remove(workspace, block.id).id)

    assert records(workspace).classes[NS + "Essay"].parents == ()
    # The statement never was in the original file, so there is nothing to
    # put on the removed list: it is simply deleted from the overlay.
    assert not workspace.ontology_removed("library").exists()
    assert "subClassOf" not in workspace.ontology_overlay("library").read_text(encoding="utf-8")


# ----- deciding -------------------------------------------------------------------


def test_reject_leaves_the_ontology_alone(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    before = records(workspace).content_hash

    rejected = reject_proposal(workspace, proposal.id, reason="not a kind of book")

    assert rejected.status == "rejected"
    assert rejected.reason == "not a kind of book"
    assert records(workspace).content_hash == before
    assert not workspace.ontology_overlay("library").exists()


def test_a_proposal_is_decided_only_once(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    accept_proposal(workspace, proposal.id)

    with pytest.raises(ProposalError, match="already accepted"):
        accept_proposal(workspace, proposal.id)
    with pytest.raises(ProposalError, match="already accepted"):
        reject_proposal(workspace, proposal.id)
    with pytest.raises(ProposalError, match="no proposal 'p-0000000000'"):
        accept_proposal(workspace, "p-0000000000")


def test_accept_is_refused_before_anything_is_written_if_state_json_is_damaged(
    workspace: Workspace,
) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    (workspace.space / "state.json").write_text("not json", encoding="utf-8")
    before = files_of(workspace)

    with pytest.raises(StateError, match="is not valid"):
        accept_proposal(workspace, proposal.id)

    assert files_of(workspace) == before  # no overlay, and the proposal is still open


def test_accept_reports_a_state_json_that_cannot_be_written_and_leaves_nothing_behind(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    before = files_of(workspace)

    # Writing state.json is the last step of accepting. The disk is full.
    def no_room(target: Path, content: bytes) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("semantic_agent.state.write_safely", no_room)
        with pytest.raises(StateError, match=r"cannot write .*state\.json: No space left"):
            accept_proposal(workspace, proposal.id)

    assert files_of(workspace) == before  # the proposal is still open


def test_accept_is_refused_before_anything_is_written_if_the_change_log_is_damaged(
    workspace: Workspace,
) -> None:
    first = propose_add(workspace, "library", ":Essay a owl:Class .")
    accept_proposal(workspace, first.id)
    second = propose_add(workspace, "library", ":Letter a owl:Class .")
    # The last line of the change log was cut off while it was written.
    with workspace.change_log.open("a", encoding="utf-8") as stream:
        stream.write('{"time": "2026-11-2')
    before = files_of(workspace)

    with pytest.raises(ProposalError, match="holds a line that is not a decision"):
        accept_proposal(workspace, second.id)

    assert files_of(workspace) == before  # nothing was glued onto the damaged line


def test_reject_is_refused_before_anything_is_written_if_the_change_log_is_damaged(
    workspace: Workspace,
) -> None:
    first = propose_add(workspace, "library", ":Essay a owl:Class .")
    accept_proposal(workspace, first.id)
    second = propose_add(workspace, "library", ":Letter a owl:Class .")
    # The last line of the change log was cut off while it was written.
    with workspace.change_log.open("a", encoding="utf-8") as stream:
        stream.write('{"time": "2026-11-2')
    before = files_of(workspace)

    with pytest.raises(ProposalError, match="holds a line that is not a decision"):
        reject_proposal(workspace, second.id, reason="not needed")

    # Nothing was glued onto the damaged line, and the proposal is still open.
    assert files_of(workspace) == before


def test_accept_works_from_the_manifest_as_it_is_now(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    # Another program changes the manifest: the ontology is now read from a
    # file that has the class Essay already. `workspace` was loaded before.
    (workspace.root / "other.ttl").write_text(
        LIBRARY_TTL + ":Essay a owl:Class .\n", encoding="utf-8"
    )
    write_manifest(workspace.root, '[ontologies.library]\nsource = "other.ttl"\n')
    before = files_of(workspace)

    with pytest.raises(ProposalError, match="already says 1 of the 1 statements"):
        accept_proposal(workspace, proposal.id)

    assert files_of(workspace) == before


@pytest.mark.parametrize(
    ("where", "name"),
    [
        pytest.param(changes_module, "write_removals", id="the-removed-list"),
        pytest.param(ProposalStore, "save", id="the-proposal-file"),
        pytest.param(decide_module, "append_to_change_log", id="the-change-log"),
        pytest.param(decide_module, "record_state", id="state.json"),
    ],
)
def test_a_failed_accept_leaves_nothing_behind(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch, where: object, name: str
) -> None:
    # One accepted change first, so that some of the files are there already.
    accept_proposal(workspace, propose_add(workspace, "library", ":Essay a owl:Class .").id)
    # The proposal takes a statement out and puts one in: Novel becomes a kind of Poem.
    block = about(workspace, "Novel")
    proposal = propose_replace(
        workspace,
        block.id,
        block.latest.content.replace("rdfs:subClassOf :Book", "rdfs:subClassOf :Poem"),
    )
    before = files_of(workspace)

    def fail(*_arguments: object, **_named: object) -> None:
        raise OSError("the disk is full")

    # Accepting writes four things in a row. One of them fails.
    with monkeypatch.context() as patch:
        patch.setattr(where, name, fail)
        with pytest.raises(OSError, match="the disk is full"):
            accept_proposal(workspace, proposal.id)

    # Opened again, the project is as it was: the proposal is still open,
    # and the ontology has not changed.
    reopened = Workspace.load(workspace.root)
    assert files_of(reopened) == before
    assert ProposalStore(reopened.proposals_dir).get(proposal.id).status == "proposed"
    assert records(reopened).classes[NS + "Novel"].parents == (NS + "Book",)

    # So it can be accepted again, and then everything is as recorded.
    accept_proposal(reopened, proposal.id)

    assert records(reopened).classes[NS + "Novel"].parents == (NS + "Poem",)
    assert [finding.text for finding in check_ontology(reopened, "library") if not finding.ok] == []


def test_a_failed_reject_leaves_nothing_behind(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One decision first, so that the change log is there already.
    accept_proposal(workspace, propose_add(workspace, "library", ":Essay a owl:Class .").id)
    proposal = propose_add(workspace, "library", ":Sketch a owl:Class .")
    before = files_of(workspace)

    def fail(*_arguments: object, **_named: object) -> None:
        raise OSError("the disk is full")

    # Rejecting writes two things in a row: the proposal, then a line of the
    # change log. The second fails.
    with monkeypatch.context() as patch:
        patch.setattr(decide_module, "append_to_change_log", fail)
        with pytest.raises(OSError, match="the disk is full"):
            reject_proposal(workspace, proposal.id, reason="not needed")

    # The proposal does not say "rejected" while the log has no line for it.
    assert files_of(workspace) == before
    assert ProposalStore(workspace.proposals_dir).get(proposal.id).status == "proposed"

    # So it can be rejected again, and then both say the same.
    reject_proposal(workspace, proposal.id, reason="not needed")

    assert ProposalStore(workspace.proposals_dir).get(proposal.id).status == "rejected"
    last = read_change_log(workspace.change_log)[-1]
    assert (last.proposal, last.decision, last.reason) == (proposal.id, "rejected", "not needed")


def test_store_looks_up_only_what_has_the_form_of_a_proposal_id(workspace: Workspace) -> None:
    # A file that is no proposal, outside the folder of the proposals.
    store = ProposalStore(workspace.proposals_dir)
    store.folder.mkdir(parents=True)
    secrets = workspace.root / "secrets.json"
    secrets.write_text('{"api_key": "sk-secret-123"}', encoding="utf-8")

    upwards = "../../secrets"  # from the folder of the proposals up to that file
    full_path = str(workspace.root / "secrets")
    with_a_nul = "p-x\x00y"  # a character that no file name can hold

    # Each of them is simply not a proposal: the file is not opened.
    for not_an_id in (upwards, full_path, with_a_nul):
        with pytest.raises(ProposalError, match="no proposal"):
            store.get(not_an_id)


def test_a_copy_of_a_proposal_file_is_not_a_second_proposal(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    store = ProposalStore(workspace.proposals_dir)

    # A program that keeps two machines the same leaves such a copy behind
    # when a file was changed on both of them: here, the proposal as it was
    # before it was accepted.
    original = store.path_of(proposal.id)
    copy = original.with_name(f"{proposal.id}.sync-conflict-20261119-101500-ABCDEFG.json")
    copy.write_bytes(original.read_bytes())
    accept_proposal(workspace, proposal.id)

    assert [(each.id, each.status) for each in store.all()] == [(proposal.id, "accepted")]


def test_a_proposal_file_must_hold_the_proposal_it_is_named_after(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    store = ProposalStore(workspace.proposals_dir)

    # A copy of the file, under a name that looks like the id of another proposal.
    misnamed = store.path_of("p-0000000000")
    misnamed.write_bytes(store.path_of(proposal.id).read_bytes())

    with pytest.raises(ProposalError, match=f"holds the proposal '{proposal.id}'"):
        store.get("p-0000000000")
    with pytest.raises(ProposalError, match=f"holds the proposal '{proposal.id}'"):
        store.all()


def test_proposal_file_saved_in_another_encoding_is_reported(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .", note="an essay")
    store = ProposalStore(workspace.proposals_dir)
    # The file is edited by hand, and the editor saves it as Latin-1: the
    # "é" is one byte that is not UTF-8.
    path = store.path_of(proposal.id)
    text = path.read_text(encoding="utf-8").replace("an essay", "an essay, a résumé")
    path.write_bytes(text.encode("latin-1"))

    with pytest.raises(ProposalError, match=rf"{proposal.id}\.json: it is not text in UTF-8"):
        store.get(proposal.id)
    with pytest.raises(ProposalError, match=rf"{proposal.id}\.json: it is not text in UTF-8"):
        store.all()


def test_a_proposal_whose_removal_cannot_be_read_is_reported(workspace: Workspace) -> None:
    # Removing Author takes out a formula; the proposal keeps it as N-Triples.
    proposal = propose_remove(workspace, about(workspace, "Author").id, cascade=True)
    store = ProposalStore(workspace.proposals_dir)
    path = store.path_of(proposal.id)
    stored = json.loads(path.read_text(encoding="utf-8"))
    formulas = [entry for entry in stored["removals"] if entry["kind"] == "formula"]
    formulas[0]["content"] = "damaged: this is not N-Triples"
    path.write_text(json.dumps(stored), encoding="utf-8")
    before = files_of(workspace)

    with pytest.raises(ProposalError, match=r"not a valid proposal file: removal .*not N-Triples"):
        store.get(proposal.id)
    with pytest.raises(ProposalError, match=r"not a valid proposal file: removal .*not N-Triples"):
        accept_proposal(workspace, proposal.id)

    assert files_of(workspace) == before  # nothing was changed


def test_a_wrong_field_in_a_proposal_file_is_told_in_plain_words(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    store = ProposalStore(workspace.proposals_dir)
    path = store.path_of(proposal.id)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["kind"] = "delete"  # there is no such kind of change
    path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(ProposalError) as raised:
        store.get(proposal.id)

    # One line for the field, and nothing else: no link to the pages of the
    # library that checks the file, and nothing of what the file holds.
    assert str(raised.value) == (
        f"{path} is not a valid proposal file:\n"
        "  kind: Input should be 'add', 'remove' or 'replace'"
    )


def test_a_wrong_line_in_the_change_log_is_told_in_plain_words(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    reject_proposal(workspace, proposal.id)
    text = workspace.change_log.read_text(encoding="utf-8")
    workspace.change_log.write_text(text.replace('"rejected"', '"postponed"'), encoding="utf-8")

    with pytest.raises(ProposalError) as raised:
        read_change_log(workspace.change_log)

    assert str(raised.value) == (
        f"{workspace.change_log} holds a line that is not a decision:\n"
        "  decision: Input should be 'accepted' or 'rejected'"
    )

    # A line that was cut off is no JSON at all: the problem is the whole line.
    workspace.change_log.write_text('{"time": "2026-11-2', encoding="utf-8")
    with pytest.raises(ProposalError) as raised:
        read_change_log(workspace.change_log)

    assert "holds a line that is not a decision:\n  (whole line): Invalid JSON" in str(raised.value)


def test_change_log_saved_in_another_encoding_is_reported(workspace: Workspace) -> None:
    proposal = propose_add(workspace, "library", ":Essay a owl:Class .")
    reject_proposal(workspace, proposal.id, reason="not needed")
    # The log is edited by hand, and the editor saves it as Latin-1: the
    # "é" is one byte that is not UTF-8.
    text = workspace.change_log.read_text(encoding="utf-8").replace("not needed", "déjà vu")
    workspace.change_log.write_bytes(text.encode("latin-1"))

    with pytest.raises(ProposalError, match=r"changes\.jsonl: it is not text in UTF-8"):
        read_change_log(workspace.change_log)


def test_every_decision_is_written_to_the_change_log(workspace: Workspace) -> None:
    first = propose_add(workspace, "library", ":Essay a owl:Class .")
    second = propose_add(workspace, "library", ":Letter a owl:Class .")
    accepted = accept_proposal(workspace, first.id, decided_by="ann")
    reject_proposal(workspace, second.id, decided_by="ann", reason="not needed")

    log = read_change_log(workspace.change_log)

    assert [(line.proposal, line.decision, line.by) for line in log] == [
        (first.id, "accepted", "ann"),
        (second.id, "rejected", "ann"),
    ]
    assert log[0].fingerprint_after == accepted.fingerprint_after
    assert log[1].reason == "not needed"
    # The file holds one JSON object per line.
    lines = workspace.change_log.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["proposal"] for line in lines] == [first.id, second.id]


def test_a_reason_with_a_line_separator_leaves_the_change_log_readable(
    workspace: Workspace,
) -> None:
    # U+2028 is the character "line separator". It comes with text pasted
    # from a PDF, and it may stand inside a text in JSON: it does not end a
    # line of the change log.
    first = propose_add(workspace, "library", ":Essay a owl:Class .")
    second = propose_add(workspace, "library", ":Letter a owl:Class .")
    reason = "not a kind of book\u2028see the note"
    reject_proposal(workspace, first.id, reason=reason)
    accept_proposal(workspace, second.id)

    log = read_change_log(workspace.change_log)

    assert [(line.proposal, line.decision) for line in log] == [
        (first.id, "rejected"),
        (second.id, "accepted"),
    ]
    assert log[0].reason == reason
