"""Tests for carrying a change out on the files of an ontology.

A change takes statements out and puts statements in. It is written to the
two files next to the original (the removed list and the overlay); the
original file must never change. See ``ontology/changes.py``.
"""

from pathlib import Path

import pytest
from rdflib import Graph, Literal, URIRef

from semantic_agent.ontology import (
    OntologyError,
    Removal,
    load_graph,
    load_ontology,
    read_removals,
    read_turtle,
    try_change,
    write_change,
)
from semantic_agent.ontology import changes as changes_module

NS = "http://example.org/lib#"  # every name in the test ontology starts with this
SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"

LIBRARY_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Book a owl:Class .
:Novel a owl:Class ; rdfs:subClassOf :Book .
:Poem a owl:Class .
"""

# The one statement the tests remove: "Novel is a kind of Book".
NOVEL_IS_A_BOOK = Removal(
    kind="statement", subject=NS + "Novel", predicate=SUBCLASS_OF, object=NS + "Book"
)


class Library:
    """The test ontology on disk, with the two files that hold its changes."""

    def __init__(self, root: Path) -> None:
        self.source = root / "library.ttl"
        self.overlay = root / "library.accepted.ttl"
        self.removed = root / "library.removed.json"
        self.source.write_text(LIBRARY_TTL, encoding="utf-8")

    def change(self, removals: list[Removal], additions: str) -> str:
        """Carry a change out; ``additions`` is Turtle text. Returns the new fingerprint."""

        graph, _fingerprint = load_graph(self.source, self.overlay, self.removed)
        return write_change(
            self.source, self.overlay, self.removed, removals, read_turtle(additions, graph)
        )

    def parents_of(self, name: str) -> tuple[str, ...]:
        """Load the ontology again and return the parents of one class."""

        ontology = load_ontology(self.source, self.overlay, self.removed)
        return ontology.classes[NS + name].parents


@pytest.fixture
def library(tmp_path: Path) -> Library:
    return Library(tmp_path)


# ----- reading Turtle text, and trying a change ---------------------------------


def test_read_turtle_knows_the_prefixes_of_the_ontology(library: Library) -> None:
    graph, _fingerprint = load_graph(library.source)

    statements = read_turtle(":Essay a owl:Class ; rdfs:subClassOf :Book .", graph)

    assert (URIRef(NS + "Essay"), URIRef(SUBCLASS_OF), URIRef(NS + "Book")) in statements


def test_read_turtle_reports_the_right_line_of_bad_text(library: Library) -> None:
    graph, _fingerprint = load_graph(library.source)

    with pytest.raises(OntologyError, match="line 2"):
        read_turtle(":Essay a owl:Class .\n:Essay a a a .\n", graph)


def test_read_turtle_refuses_a_relative_iri(library: Library) -> None:
    graph, _fingerprint = load_graph(library.source)

    with pytest.raises(OntologyError, match="relative IRI <#Essay>"):
        read_turtle("<#Essay> a owl:Class .", graph)


def test_read_turtle_refuses_a_relative_iri_as_the_type_of_a_value(library: Library) -> None:
    graph, _fingerprint = load_graph(library.source)

    # The type of a value is an IRI too. Not refused, it would be saved in a
    # proposal with the made-up address the text is read with.
    with pytest.raises(OntologyError) as refused:
        read_turtle(':Book :pages "12"^^<#count> .', graph)
    assert str(refused.value) == (
        "the Turtle text uses the relative IRI <#count>; "
        "write a full IRI or a prefixed name instead"
    )

    # A type written in full is taken, and kept as it is written.
    statements = read_turtle(':Book :pages "12"^^<http://example.org/lib#count> .', graph)
    (value,) = statements.objects()
    assert isinstance(value, Literal)
    assert str(value.datatype) == "http://example.org/lib#count"
    assert "relative.invalid" not in statements.serialize(format="turtle")


def test_try_change_leaves_the_ontology_as_it_is(library: Library) -> None:
    graph, _fingerprint = load_graph(library.source)
    size = len(graph)
    changed = try_change(graph, [NOVEL_IS_A_BOOK], read_turtle(":Essay a owl:Class .", graph))

    assert len(changed) == size  # one out, one in
    assert len(graph) == size
    assert (URIRef(NS + "Novel"), URIRef(SUBCLASS_OF), URIRef(NS + "Book")) in graph


def test_try_change_refuses_to_remove_what_is_not_there(library: Library) -> None:
    graph, _fingerprint = load_graph(library.source)
    removal = Removal(
        kind="statement", subject=NS + "Novel", predicate=SUBCLASS_OF, object=NS + "Poem"
    )

    with pytest.raises(OntologyError, match="not in the ontology"):
        try_change(graph, [removal], Graph())


def test_write_change_is_undone_if_it_does_not_read_back(
    library: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, _fingerprint = load_graph(library.source)
    # Pretend that the ontology read back differently from what was intended.
    monkeypatch.setattr(changes_module, "same_records", lambda _first, _second: False)

    with pytest.raises(OntologyError, match="did not read back"):
        write_change(
            library.source,
            library.overlay,
            library.removed,
            [],
            read_turtle(":Essay a owl:Class .", graph),
        )

    # The overlay did not exist before, so it must not exist now.
    assert not library.overlay.exists()
    assert not library.removed.exists()


def test_write_change_refuses_statements_that_turtle_does_not_keep(library: Library) -> None:
    # A list of two whose second cell has a name of its own. The overlay is
    # Turtle, and rdflib writes every list as "( ... )": five statements
    # still, but the cell would come back without its name.
    additions = (
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
        ":shelf :holds _:first .\n"
        "_:first rdf:first :Novel ; rdf:rest :secondCell .\n"
        ":secondCell rdf:first :Poem ; rdf:rest rdf:nil .\n"
    )

    with pytest.raises(OntologyError, match="say something else"):
        library.change([NOVEL_IS_A_BOOK], additions)

    # Neither file was written.
    assert not library.overlay.exists()
    assert not library.removed.exists()


# ----- writing a change ----------------------------------------------------------


def test_removed_statements_go_to_the_removed_list(library: Library) -> None:
    old_fingerprint = load_ontology(library.source).content_hash

    new_fingerprint = library.change([NOVEL_IS_A_BOOK], "")

    assert library.parents_of("Novel") == ()
    assert read_removals(library.removed) == [NOVEL_IS_A_BOOK]
    assert not library.overlay.exists()  # nothing was added
    assert new_fingerprint != old_fingerprint
    assert library.source.read_text(encoding="utf-8") == LIBRARY_TTL


def test_added_statements_go_to_the_overlay(library: Library) -> None:
    library.change([], ":Essay a owl:Class ; rdfs:subClassOf :Book .")

    assert library.parents_of("Essay") == (NS + "Book",)
    assert ":Essay a owl:Class" in library.overlay.read_text(encoding="utf-8")
    assert not library.removed.exists()  # nothing was removed
    assert library.source.read_text(encoding="utf-8") == LIBRARY_TTL


def test_one_change_can_remove_and_add(library: Library) -> None:
    library.change([NOVEL_IS_A_BOOK], ":Novel rdfs:subClassOf :Poem .")

    assert library.parents_of("Novel") == (NS + "Poem",)


def test_removing_an_added_statement_deletes_it_from_the_overlay(library: Library) -> None:
    library.change([], ":Essay a owl:Class ; rdfs:subClassOf :Book .")
    essay_is_a_book = Removal(
        kind="statement", subject=NS + "Essay", predicate=SUBCLASS_OF, object=NS + "Book"
    )

    library.change([essay_is_a_book], "")

    assert library.parents_of("Essay") == ()
    # The statement never was in the original file, so the removed list has
    # nothing to say about it.
    assert not library.removed.exists()
    assert "subClassOf" not in library.overlay.read_text(encoding="utf-8")


def test_a_removed_statement_can_be_added_again(library: Library) -> None:
    library.change([NOVEL_IS_A_BOOK], "")
    library.change([], ":Novel rdfs:subClassOf :Book .")
    assert library.parents_of("Novel") == (NS + "Book",)

    # Taking it out once more deletes the copy in the overlay; the entry
    # for the original file is already on the removed list.
    library.change([NOVEL_IS_A_BOOK], "")

    assert library.parents_of("Novel") == ()
    assert read_removals(library.removed) == [NOVEL_IS_A_BOOK]
