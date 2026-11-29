"""Tests for the removed list: taking statements out without editing the file.

One small ontology (``LIBRARY_TTL``) is written into a temporary folder. Each
test writes a removed list next to it, loads the ontology again, and checks
what the records now say. The original file must never change.
"""

import json
from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, URIRef
from typer.testing import CliRunner

from semantic_agent.cli import app
from semantic_agent.endpoints import EndpointDriver
from semantic_agent.ontology import (
    Ontology,
    OntologyError,
    Removal,
    apply_removals,
    load_graph,
    load_ontology,
    read_removals,
    removals_for,
    write_removals,
)
from semantic_agent.ontology.formulas import formula_triples, say_the_same
from semantic_agent.workspace import Workspace, manifest_path, write_manifest

runner = CliRunner()

NS = "http://example.org/lib#"  # every name in the test ontology starts with this
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
SUBCLASS_OF = RDFS + "subClassOf"

# Author has two restrictions on the same property, which differ in one word
# ("some" and "only"). Removing one must leave the other.
LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Person a owl:Class ; rdfs:label "Person"@en .
:Author a owl:Class ;
    rdfs:subClassOf :Person ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] ,
        [ a owl:Restriction ; owl:onProperty :writes ; owl:allValuesFrom :Book ] .
:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
:Poem a owl:Class .
:writes a owl:ObjectProperty .
[] a owl:AllDisjointClasses ; owl:members ( :Person :Book :Poem ) .
"""


class Library:
    """The test ontology on disk, with the two files that hold its changes."""

    def __init__(self, root: Path) -> None:
        self.source = root / "library.ttl"
        self.overlay = root / "library.accepted.ttl"
        self.removed = root / "library.removed.json"
        self.source.write_text(LIBRARY_TTL, encoding="utf-8")

    def remove(self, *removals: Removal) -> Ontology:
        """Write a removed list with these entries, then load the ontology."""

        write_removals(self.removed, list(removals))
        return self.load()

    def load(self) -> Ontology:
        """Load the ontology with its overlay and removed list."""

        return load_ontology(self.source, self.overlay, self.removed)

    def graph(self) -> Graph:
        """Read the original file alone, as a graph of statements."""

        return load_graph(self.source)[0]


@pytest.fixture
def library(tmp_path: Path) -> Library:
    return Library(tmp_path)


def statement(subject: str, predicate: str, value: str) -> Removal:
    """The removed-list entry for one plain statement."""

    return Removal(kind="statement", subject=subject, predicate=predicate, object=value)


def expressions_of(ontology: Ontology, class_name: str) -> list[str]:
    """Return the superclass formulas of a class, as text."""

    record = ontology.classes[NS + class_name]
    return [expression.text() for expression in record.superclass_expressions]


def turtle(text: str) -> Graph:
    """Read Turtle text that uses the prefixes of the test ontology."""

    prefixes = LIBRARY_TTL.split("\n\n")[0]  # the lines before the first empty one
    graph = Graph()
    graph.parse(data=prefixes + "\n" + text, format="turtle")
    return graph


def everything_about(graph: Graph, class_name: str) -> Graph:
    """Return all statements about a class, with their formulas.

    This is what an "everything about ..." block of the class holds.
    """

    thing = URIRef(NS + class_name)
    picked = Graph()
    for triple in graph.triples((thing, None, None)):
        picked.add(triple)
        for inner in formula_triples(graph, triple[2]):
            picked.add(inner)
    return picked


def restriction_of_author(graph: Graph, word: str) -> Graph:
    """Return one of Author's restrictions with the statement that carries it.

    ``word`` is "someValuesFrom" or "allValuesFrom", which tells the two apart.
    """

    author = URIRef(NS + "Author")
    marker = URIRef("http://www.w3.org/2002/07/owl#" + word)
    picked = Graph()
    for node in graph.objects(author, URIRef(SUBCLASS_OF)):
        if isinstance(node, BNode) and graph.value(node, marker) is not None:
            picked.add((author, URIRef(SUBCLASS_OF), node))
            for triple in formula_triples(graph, node):
                picked.add(triple)
    return picked


# ----- plain statements ---------------------------------------------------------


def test_removed_statement_is_gone_and_the_file_is_untouched(library: Library) -> None:
    before = library.load()
    assert before.classes[NS + "Novel"].parents == (NS + "Book",)

    after = library.remove(statement(NS + "Novel", SUBCLASS_OF, NS + "Book"))

    assert after.classes[NS + "Novel"].parents == ()
    assert NS + "Novel" in after.classes  # only the parent link went, not the class
    assert library.source.read_text(encoding="utf-8") == LIBRARY_TTL


def test_removed_statement_can_have_a_value_as_its_object(library: Library) -> None:
    # A value is written the Turtle way, with its quotes and language.
    after = library.remove(statement(NS + "Person", RDFS + "label", '"Person"@en'))

    assert after.classes[NS + "Person"].labels == ()


# ----- formulas -----------------------------------------------------------------


def test_removed_formula_is_matched_by_what_it_says(library: Library) -> None:
    # Work out the entry for Author's "some" restriction from one reading of
    # the file...
    some_restriction = restriction_of_author(library.graph(), "someValuesFrom")
    removals = removals_for(some_restriction)
    assert [removal.kind for removal in removals] == ["formula"]

    # ...and apply it to another reading, in which the nameless node has a
    # different internal name. Only the "some" restriction must go.
    after = library.remove(*removals)

    assert expressions_of(after, "Author") == ["writes only Book"]
    assert after.classes[NS + "Author"].parents == (NS + "Person",)


def test_formula_that_hangs_from_nothing_can_be_removed(library: Library) -> None:
    # The group of disjoint classes is not attached to any named thing.
    graph = library.graph()
    group = Graph()
    for node in graph.subjects(
        URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
        URIRef("http://www.w3.org/2002/07/owl#AllDisjointClasses"),
    ):
        for triple in formula_triples(graph, node):
            group.add(triple)

    removals = removals_for(group)
    assert [(removal.kind, removal.subject) for removal in removals] == [("formula", "")]
    after = library.remove(*removals)

    assert after.classes[NS + "Person"].disjoint_with == ()


def test_everything_about_a_class_can_be_removed(library: Library) -> None:
    # All statements with Author as subject, with their formulas: this is
    # what an "everything about Author" block holds.
    graph = library.graph()
    author = URIRef(NS + "Author")
    about_author = Graph()
    for triple in graph.triples((author, None, None)):
        about_author.add(triple)
        for inner in formula_triples(graph, triple[2]):
            about_author.add(inner)

    removals = removals_for(about_author, proposal="p-1")
    # Two plain statements (its type and its parent) and two formulas.
    assert sorted(removal.kind for removal in removals) == [
        "formula",
        "formula",
        "statement",
        "statement",
    ]
    assert {removal.proposal for removal in removals} == {"p-1"}

    after = library.remove(*removals)
    assert NS + "Author" not in after.classes


def test_a_formula_with_a_line_separator_in_a_value_can_be_removed() -> None:
    # U+2028 is the character "line separator". It comes with text pasted
    # from a PDF, and it may stand inside a value: it does not end a line
    # of the N-Triples text that an entry keeps of a formula.
    motto = "Read first.\u2028Write afterwards."
    graph = turtle(f"""
        :Author a owl:Class ;
            rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :motto ; owl:hasValue "{motto}" ] .
    """)

    removals = removals_for(everything_about(graph, "Author"))

    # What the entry keeps can be read back, and says what the formula says.
    (formula,) = [removal for removal in removals if removal.kind == "formula"]
    kept = Graph()
    kept.parse(data=formula.content, format="nt")
    assert len(kept) == 4  # the link, and the restriction's three statements
    assert Literal(motto) in set(kept.objects())

    # So the formula is found in the ontology, and taken out.
    assert apply_removals(graph, removals) == []
    assert len(graph) == 0


# ----- formulas that two things share ---------------------------------------------


def test_removing_a_class_leaves_a_formula_that_another_class_shares() -> None:
    # Author and Poet are subclasses of one and the same nameless restriction.
    graph = turtle("""
        :Author a owl:Class ; rdfs:subClassOf _:writer .
        :Poet a owl:Class ; rdfs:subClassOf _:writer .
        _:writer a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book .
    """)
    poet_before = everything_about(graph, "Poet")
    assert len(poet_before) == 5  # its type, the link, and the restriction's three statements

    unmatched = apply_removals(graph, removals_for(everything_about(graph, "Author")))

    assert unmatched == []
    assert (URIRef(NS + "Author"), None, None) not in graph
    # Only Author's link to the restriction went. Poet says what it said.
    assert say_the_same(everything_about(graph, "Poet"), poet_before)
    assert len(graph) == 5


def test_removing_a_class_leaves_the_inner_part_of_a_formula_that_another_shares() -> None:
    # Two different restrictions, which share their inner part: "Book or Poem".
    graph = turtle("""
        :Author a owl:Class ; rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom _:text ] .
        :Reader a owl:Class ; rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty :reads ; owl:allValuesFrom _:text ] .
        _:text a owl:Class ; owl:unionOf ( :Book :Poem ) .
    """)
    reader_before = everything_about(graph, "Reader")

    unmatched = apply_removals(graph, removals_for(everything_about(graph, "Author")))

    assert unmatched == []
    assert (URIRef(NS + "Author"), None, None) not in graph
    assert say_the_same(everything_about(graph, "Reader"), reader_before)
    # Author's own restriction is gone; nothing of it is left behind.
    assert say_the_same(graph, reader_before)


def test_a_shared_formula_goes_with_the_last_thing_that_uses_it() -> None:
    graph = turtle("""
        :Author a owl:Class ; rdfs:subClassOf _:writer .
        :Poet a owl:Class ; rdfs:subClassOf _:writer .
        _:writer a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book .
    """)
    removals = [
        *removals_for(everything_about(graph, "Author")),
        *removals_for(everything_about(graph, "Poet")),
    ]

    unmatched = apply_removals(graph, removals)

    assert unmatched == []
    assert len(graph) == 0


# ----- taking a member out of a group --------------------------------------------


def test_member_is_taken_out_of_a_group_and_the_rest_stays_disjoint(library: Library) -> None:
    before = library.load()
    assert before.classes[NS + "Person"].disjoint_with == (NS + "Book", NS + "Poem")

    after = library.remove(Removal(kind="member", member=NS + "Book"))

    assert after.classes[NS + "Person"].disjoint_with == (NS + "Poem",)
    assert after.classes[NS + "Poem"].disjoint_with == (NS + "Person",)
    assert after.classes[NS + "Book"].disjoint_with == ()


def test_group_left_with_one_member_is_removed_whole(library: Library) -> None:
    after = library.remove(
        Removal(kind="member", member=NS + "Book"),
        Removal(kind="member", member=NS + "Poem"),
    )

    assert after.classes[NS + "Person"].disjoint_with == ()
    # Nothing of the group is left behind in the graph.
    graph = load_graph(library.source, None, library.removed)[0]
    assert not any(
        isinstance(subject, BNode) and "Disjoint" in str(value)
        for subject, _predicate, value in graph
    )


def test_a_member_that_is_a_formula_stays_whole_when_another_is_taken_out() -> None:
    # The third member of the group is a formula, not a named class.
    graph = turtle("""
        [] a owl:AllDisjointClasses ; owl:members ( :Person :Book
            [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] ) .
    """)

    unmatched = apply_removals(graph, [Removal(kind="member", member=NS + "Person")])

    assert unmatched == []
    # The group is the same but for Person: the formula still says all it said.
    assert say_the_same(
        graph,
        turtle("""
            [] a owl:AllDisjointClasses ; owl:members ( :Book
                [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] ) .
        """),
    )


def test_group_left_with_one_member_that_is_a_formula_is_removed_whole() -> None:
    graph = turtle("""
        [] a owl:AllDisjointClasses ; owl:members ( :Person
            [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] ) .
    """)

    apply_removals(graph, [Removal(kind="member", member=NS + "Person")])

    assert len(graph) == 0  # the formula went with its group; nothing points at it any more


# ----- how the list behaves --------------------------------------------------------


def test_entry_that_matches_nothing_is_reported_but_does_no_harm(library: Library) -> None:
    stale = statement(NS + "Novel", SUBCLASS_OF, NS + "Person")  # not in the ontology
    real = statement(NS + "Novel", SUBCLASS_OF, NS + "Book")

    graph = library.graph()
    unmatched = apply_removals(graph, [stale, real])
    assert unmatched == [stale]

    # Loading with such a list simply ignores the stale entry.
    after = library.remove(stale, real)
    assert after.classes[NS + "Novel"].parents == ()


def test_removals_apply_to_the_original_file_only(library: Library) -> None:
    # The same statement is removed from the original and added by the
    # overlay. The overlay wins: it is what was accepted last.
    library.overlay.write_text(f"<{NS}Novel> <{SUBCLASS_OF}> <{NS}Book> .\n", encoding="utf-8")

    after = library.remove(statement(NS + "Novel", SUBCLASS_OF, NS + "Book"))

    assert after.classes[NS + "Novel"].parents == (NS + "Book",)


def test_fingerprint_covers_the_removed_list(library: Library) -> None:
    without_list = library.load()  # the removed list does not exist yet
    library.remove()  # an empty removed list
    with_entry = library.remove(statement(NS + "Novel", SUBCLASS_OF, NS + "Book"))

    assert without_list.content_hash == load_ontology(library.source).content_hash
    assert with_entry.content_hash != without_list.content_hash


def test_removed_list_is_read_back_as_it_was_written(library: Library) -> None:
    removals = [
        statement(NS + "Novel", SUBCLASS_OF, NS + "Book"),
        Removal(kind="member", member=NS + "Book", proposal="p-7"),
    ]
    write_removals(library.removed, removals)

    assert read_removals(library.removed) == removals
    assert read_removals(library.removed.with_name("nothing.json")) == []  # missing: empty
    assert read_removals(None) == []


def test_removed_list_with_a_mistake_is_reported(library: Library) -> None:
    library.removed.write_text('{"removals": [{"kind": "statment"}]}', encoding="utf-8")

    with pytest.raises(OntologyError, match="not a valid removed list") as raised:
        library.load()

    # One line for the field, and nothing else: no link to the pages of the
    # library that checks the file, and nothing of what the file holds.
    assert str(raised.value) == (
        f"{library.removed} is not a valid removed list:\n"
        "  removals.0.kind: Input should be 'statement', 'formula' or 'member'"
    )


def test_removed_list_saved_in_another_encoding_is_reported(library: Library) -> None:
    # A list edited by hand, and saved by the editor as Latin-1: the "é" is
    # one byte that is not UTF-8.
    text = '{"removals": [{"kind": "member", "member": "http://example.org/lib#Café"}]}'
    library.removed.write_bytes(text.encode("latin-1"))

    with pytest.raises(OntologyError, match=r"library\.removed\.json: it is not text in UTF-8"):
        library.load()
    with pytest.raises(OntologyError, match=r"library\.removed\.json: it is not text in UTF-8"):
        read_removals(library.removed)


def test_formula_entry_that_is_not_n_triples_is_reported(library: Library) -> None:
    library.removed.write_text(
        '{"removals": [{"kind": "formula", "content": "this is not N-Triples"}]}', encoding="utf-8"
    )

    with pytest.raises(OntologyError, match=r"not a valid removed list: entry 1: .*not N-Triples"):
        library.load()
    with pytest.raises(OntologyError, match=r"not a valid removed list: entry 1: .*not N-Triples"):
        read_removals(library.removed)


# An entry of each kind with a field missing, and the word the message must hold.
ENTRIES_WITH_A_FIELD_MISSING = [
    ('{"kind": "statement", "predicate": "p:p", "object": "o:o"}', '"subject"'),
    ('{"kind": "statement", "subject": "s:s", "predicate": "p:p"}', '"object"'),
    ('{"kind": "formula", "subject": "s:s", "predicate": "p:p"}', '"content"'),
    ('{"kind": "formula", "subject": "s:s", "content": "_:a <p:p> <o:o> ."}', '"predicate"'),
    ('{"kind": "member"}', '"member"'),
]


@pytest.mark.parametrize(("entry", "named"), ENTRIES_WITH_A_FIELD_MISSING)
def test_entry_with_a_field_missing_is_reported(library: Library, entry: str, named: str) -> None:
    # The first entry is a good one; the second lacks a field. Without the
    # check it would be read without complaint, and match nothing.
    good = f'{{"kind": "member", "member": "{NS}Book"}}'
    library.removed.write_text(f'{{"removals": [{good}, {entry}]}}', encoding="utf-8")

    with pytest.raises(OntologyError, match="not a valid removed list: entry 2: ") as raised:
        library.load()
    assert named in str(raised.value)


def test_statement_entry_with_a_value_that_cannot_be_read_is_reported(library: Library) -> None:
    # The value is written "\u12": that is cut short, four characters must
    # follow "\u".
    entry = {"kind": "statement", "subject": "s:s", "predicate": "p:p", "object": r'"\u12"'}
    library.removed.write_text(json.dumps({"removals": [entry]}), encoding="utf-8")

    with pytest.raises(OntologyError, match=r'not a valid removed list: entry 1: .*"object"'):
        library.load()


def test_every_entry_that_is_written_passes_the_check(library: Library) -> None:
    # What `removals_for` writes for the whole test ontology (plain
    # statements, formulas that hang from a class, a free-standing group)
    # is read back without complaint.
    removals = removals_for(library.graph())
    write_removals(library.removed, removals)

    assert read_removals(library.removed) == removals
    assert {removal.kind for removal in removals} == {"statement", "formula"}


# ----- the commands see the removals too ---------------------------------------------


def make_workspace(root: Path) -> None:
    """Create a workspace in ``root`` with the library ontology and one removal."""

    (root / "library.ttl").write_text(LIBRARY_TTL, encoding="utf-8")
    # "a" adds to a manifest that is there already, and makes one otherwise.
    manifest_path(root).parent.mkdir(exist_ok=True)
    with manifest_path(root).open("a", encoding="utf-8") as manifest:
        manifest.write('[ontologies.library]\nsource = "library.ttl"\n')
    write_removals(
        Workspace.load(root).ontology_removed("library"),
        [statement(NS + "Novel", SUBCLASS_OF, NS + "Book")],
    )


def test_removed_list_is_kept_in_the_workspace_under_the_ontologys_name(tmp_path: Path) -> None:
    write_manifest(tmp_path, '[ontologies.library]\nsource = "ontologies/library.owl"\n')

    assert Workspace.load(tmp_path).ontology_removed("library") == (
        tmp_path / ".semantic-space" / "ontologies" / "library" / "removed.json"
    )


def test_inspect_export_and_blocks_leave_out_what_was_removed(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    workspace = ["--project", str(tmp_path)]

    inspected = runner.invoke(app, ["inspect", "library", *workspace])
    assert inspected.exit_code == 0
    assert "Removed statements: " in inspected.output
    assert f"  Novel  <{NS}Novel>\n  Person" in inspected.output  # no "parents" line under Novel

    exported = tmp_path / "full.ttl"
    assert (
        runner.invoke(app, ["export", "library", "--to", str(exported), *workspace]).exit_code == 0
    )
    assert load_ontology(exported).classes[NS + "Novel"].parents == ()

    block = runner.invoke(app, ["block", "get", "library", "--about", "Novel", *workspace])
    assert "form:     1 statements, can be rewritten" in block.output  # only its type is left

    # Export must never write over the removed list either.
    over_list = runner.invoke(
        app,
        [
            "export",
            "library",
            "--to",
            str(tmp_path / ".semantic-space" / "ontologies" / "library" / "removed.json"),
            "--force",
            *workspace,
        ],
    )
    assert over_list.exit_code == 1


@pytest.mark.usefixtures("oxigraph_installed")
def test_endpoint_is_loaded_without_what_was_removed(
    driver: EndpointDriver, endpoint_workspace: Workspace
) -> None:
    make_workspace(endpoint_workspace.root)
    full_count = len(load_graph(endpoint_workspace.root / "library.ttl")[0])

    result = runner.invoke(app, ["endpoint", "up", "--project", str(endpoint_workspace.root)])

    assert result.exit_code == 0
    assert f"loaded library: {full_count - 1} triples" in result.output
    assert driver.status().running is True
