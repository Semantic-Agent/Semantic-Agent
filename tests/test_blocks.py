"""Tests for blocks: taking a piece of an ontology and keeping a record of it.

One small ontology (``LIBRARY_TTL``) is used throughout. The ``library``
fixture writes it into a temporary workspace folder and loads it; the tests
then take blocks from it in each of the possible ways.

The line numbers in ``LIBRARY_TTL`` matter for the "lines" tests, so the
text below must not be re-flowed.
"""

import json
from pathlib import Path

import pytest
from rdflib import Graph, URIRef

from semantic_agent.blocks import (
    BlockError,
    BlockStore,
    BlockVersion,
    Selector,
    block_id,
    fetch_block,
    file_fingerprint,
    form_in_words,
    unverify_block,
    verify_block,
)
from semantic_agent.blocks.select import Selection, select
from semantic_agent.ontology import load_graph

NS = "http://example.org/lib#"  # every name in the test ontology starts with this
SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
LABEL = "http://www.w3.org/2000/01/rdf-schema#label"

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
[] a owl:AllDisjointClasses ; owl:members ( :Person :Book ) .
"""
# Line 5 is the Person class. Lines 6 to 8 are the Author class.


class Library:
    """The test ontology, loaded, with a store to keep blocks in."""

    def __init__(self, root: Path) -> None:
        self.root = root  # the workspace folder
        self.source = root / "library.ttl"
        self.source.write_text(LIBRARY_TTL, encoding="utf-8")
        self.graph, self.fingerprint = load_graph(self.source)
        self.store = BlockStore(root / "blocks")

    def pick(self, selector: Selector) -> Graph:
        """Carry out a recipe and return the statements it picks."""

        selection = select(self.graph, selector, self.root)
        assert selection.statements is not None
        return selection.statements

    def lines(self, first_line: int, last_line: int) -> Selector:
        """Build the recipe for a span of lines of the ontology file."""

        return Selector(
            kind="lines",
            file="library.ttl",
            first_line=first_line,
            last_line=last_line,
            file_fingerprint=file_fingerprint(self.source.read_bytes()),
        )


@pytest.fixture
def library(tmp_path: Path) -> Library:
    return Library(tmp_path)


def entity(name: str) -> Selector:
    """The recipe "everything about <name>"."""

    return Selector(kind="entity", iri=NS + name)


def mentions(name: str) -> Selector:
    """The recipe "what refers to <name>"."""

    return Selector(kind="mentions", iri=NS + name)


# ----- "entity": everything about one thing --------------------------------------


def test_entity_block_holds_the_thing_s_statements_and_its_whole_formulas(
    library: Library,
) -> None:
    picked = library.pick(entity("Author"))

    # Author has 3 statements of its own (type, parent, restriction), and the
    # restriction is a formula of 3 more statements.
    assert len(picked) == 6
    # Nothing about any other named thing is included.
    named_subjects = {str(subject) for subject in picked.subjects() if str(subject).startswith(NS)}
    assert named_subjects == {NS + "Author"}


def test_entity_block_of_something_unknown_is_an_error(library: Library) -> None:
    with pytest.raises(BlockError, match="says nothing about"):
        select(library.graph, entity("Unicorn"), library.root)


# ----- "mentions": what refers to a thing -----------------------------------------


def test_mentions_block_holds_every_statement_that_refers_to_the_thing(
    library: Library,
) -> None:
    picked = library.pick(mentions("Book"))
    text = picked.serialize(format="nt")

    # 1. A plain statement from another class.
    assert f"<{NS}Novel> <{SUBCLASS_OF}> <{NS}Book>" in text
    # 2. A property that has Book as its range.
    assert f"<{NS}writes> <http://www.w3.org/2000/01/rdf-schema#range> <{NS}Book>" in text
    # 3. Book inside Author's restriction: the statement carrying the formula
    #    is included (1 statement) together with the whole formula (3).
    # 4. Book in the group of disjoint classes: the whole group (6 statements).
    assert len(picked) == 1 + 1 + (1 + 3) + 6

    # Book's own description is not part of it.
    assert f"<{NS}Book> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type>" not in text


def test_mentions_block_leaves_out_the_thing_s_own_formulas(tmp_path: Path) -> None:
    # Narcissus is mentioned only inside its own restriction. That belongs to
    # its "entity" block, so nothing "elsewhere" refers to it.
    path = tmp_path / "self.ttl"
    path.write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        ":Narcissus a owl:Class ; rdfs:subClassOf\n"
        "    [ a owl:Restriction ; owl:onProperty :loves ; owl:someValuesFrom :Narcissus ] .\n",
        encoding="utf-8",
    )
    graph, _fingerprint = load_graph(path)

    with pytest.raises(BlockError, match="nothing in the ontology refers to"):
        select(graph, mentions("Narcissus"), tmp_path)


def test_mentions_block_holds_the_statements_that_use_a_property(tmp_path: Path) -> None:
    # "anna writes emma" does not have the property "writes" as its object;
    # it uses the property as its relation. That refers to the property too.
    path = tmp_path / "people.ttl"
    path.write_text(
        "@prefix : <http://example.org/lib#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        ":writes a owl:ObjectProperty .\n"
        ":anna :writes :emma .\n",
        encoding="utf-8",
    )
    graph, _fingerprint = load_graph(path)

    picked = select(graph, mentions("writes"), tmp_path).statements

    assert picked is not None
    assert picked.serialize(format="nt").strip() == f"<{NS}anna> <{NS}writes> <{NS}emma> ."


# ----- "statement": one plain statement --------------------------------------------


def test_statement_block_holds_exactly_one_statement(library: Library) -> None:
    parent_link = Selector(kind="statement", statement=(NS + "Novel", SUBCLASS_OF, NS + "Book"))
    assert len(library.pick(parent_link)) == 1

    # A value is written the Turtle way, with its quotes and language.
    label = Selector(kind="statement", statement=(NS + "Person", LABEL, '"Person"@en'))
    assert len(library.pick(label)) == 1


def test_statement_that_is_not_in_the_ontology_is_an_error(library: Library) -> None:
    missing = Selector(kind="statement", statement=(NS + "Novel", SUBCLASS_OF, NS + "Person"))

    with pytest.raises(BlockError, match="does not contain"):
        select(library.graph, missing, library.root)


# ----- "lines": a span of the file ---------------------------------------------------


def test_lines_that_hold_whole_statements_become_statements(library: Library) -> None:
    author_lines = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        library.lines(6, 8),
        library.root,
    )[0]
    author_entity = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        entity("Author"),
        library.root,
    )[0]

    assert author_lines.latest.form == "statements"
    assert author_lines.latest.editable is True
    assert author_lines.about == (NS + "Author",)
    # Lines 6 to 8 are the Author class, so this block says exactly what the
    # "everything about Author" block says: the two have the same fingerprint.
    assert author_lines.latest.version == author_entity.latest.version
    assert author_lines.id != author_entity.id  # but they are two different recipes


def test_lines_that_cut_a_statement_in_half_are_kept_as_plain_text(library: Library) -> None:
    selection = select(library.graph, library.lines(6, 7), library.root)

    assert selection.form == "text"
    assert selection.editable is False
    assert selection.text == ":Author a owl:Class ;\n    rdfs:subClassOf :Person ,"


def test_lines_outside_the_file_are_an_error(library: Library) -> None:
    with pytest.raises(BlockError, match="which has 12 lines"):
        select(library.graph, library.lines(10, 40), library.root)


def test_lines_recipe_is_refused_once_the_file_has_changed(library: Library) -> None:
    recipe = library.lines(5, 5)  # remembers the file's fingerprint
    library.source.write_text("# a new first line\n" + LIBRARY_TTL, encoding="utf-8")

    with pytest.raises(BlockError, match="has changed since this block was taken"):
        select(library.graph, recipe, library.root)


# ----- "query": the result of a SPARQL query -------------------------------------------

PREFIXES = (
    "PREFIX : <http://example.org/lib#> "
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
    "PREFIX owl: <http://www.w3.org/2002/07/owl#> "
)


def query(text: str) -> Selector:
    """The recipe "the result of this query"."""

    return Selector(kind="query", query=PREFIXES + text)


def test_query_that_picks_existing_statements_gives_a_block_that_can_be_rewritten(
    library: Library,
) -> None:
    subclass_links = query(
        "CONSTRUCT { ?c rdfs:subClassOf ?p } WHERE { ?c rdfs:subClassOf ?p . FILTER(isIRI(?p)) }"
    )
    selection = select(library.graph, subclass_links, library.root)

    assert selection.statements is not None
    assert len(selection.statements) == 2  # Author under Person, Novel under Book
    assert selection.editable is True


def test_query_that_builds_new_statements_gives_a_read_only_block(library: Library) -> None:
    # "Person is a kind of Book" is not in the ontology; the query made it up.
    invented = query("CONSTRUCT { :Person rdfs:subClassOf :Book } WHERE { }")
    selection = select(library.graph, invented, library.root)

    assert selection.statements is not None
    assert selection.editable is False


def test_select_query_gives_a_table(library: Library) -> None:
    classes = query("SELECT ?c WHERE { ?c a owl:Class } ORDER BY ?c")
    selection = select(library.graph, classes, library.root)

    assert selection.form == "table"
    # A line of column names, then one line per row.
    assert selection.text == "c\n:Author\n:Book\n:Novel\n:Person"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("ASK { :Person a owl:Class }", "answers yes or no", id="ask"),
        pytest.param("SELECT ?c WHERE {", "could not be run", id="not-valid-sparql"),
        # rdflib works the rows of a SELECT out only when they are read, so
        # this one fails after the query was started. GRAPH asks for a named
        # graph, and a block's ontology is one graph without a name.
        pytest.param(
            "SELECT ?s WHERE { GRAPH ?g { ?s ?p ?o } }",
            "could not be run",
            id="fails-while-its-rows-are-read",
        ),
        pytest.param(
            "SELECT ?s WHERE { SERVICE <http://example.org/sparql> { ?s ?p ?o } }",
            "may not use SERVICE",
            id="asks-another-server",
        ),
        pytest.param(
            "CONSTRUCT { ?c a owl:Thing } WHERE { ?c a :NoSuchClass }",
            "returned no statements",
            id="empty-result",
        ),
        pytest.param(
            "SELECT ?c WHERE { ?c a :NoSuchClass }",
            "returned no rows",
            id="empty-table",
        ),
    ],
)
def test_query_that_cannot_give_a_block_is_an_error(
    library: Library, text: str, message: str
) -> None:
    with pytest.raises(BlockError, match=message):
        select(library.graph, query(text), library.root)


def test_service_is_found_by_reading_the_query_not_by_the_word(library: Library) -> None:
    # In small letters, and deep inside the query.
    deep_inside = (
        "SELECT ?s WHERE { ?s ?p ?o FILTER NOT EXISTS "
        "{ service silent <http://127.0.0.1:1/sparql> { ?s ?p ?o } } }"
    )
    # With one letter written as its number, which SPARQL allows: \u0045 is
    # an E. The word itself is nowhere in this text.
    one_letter_as_a_number = (
        "SELECT ?s WHERE { S\\u0045RVICE <http://127.0.0.1:1/sparql> { ?s ?p ?o } }"
    )

    for text in (deep_inside, one_letter_as_a_number):
        with pytest.raises(BlockError, match="may not use SERVICE"):
            select(library.graph, Selector(kind="query", query=text), library.root)


def test_service_is_refused_in_a_query_that_rdflib_cannot_parse(library: Library) -> None:
    # rdflib cannot parse a query that has a "#" before SERVICE on the same
    # line, although it is good SPARQL. Its writer is still told that
    # SERVICE is refused, not that the query could not be read.
    on_one_line = (
        "PREFIX : <http://example.org/lib#> "
        "SELECT ?s WHERE { SERVICE <http://127.0.0.1:1/sparql> { ?s ?p ?o } }"
    )

    with pytest.raises(BlockError, match="may not use SERVICE"):
        select(library.graph, Selector(kind="query", query=on_one_line), library.root)


# A small ontology in which the word "service" is a class, a property and a text.
SERVICES_TTL = """\
@prefix ex: <http://example.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:helpdesk a ex:Service ; ex:service ex:repair ; rdfs:label "customer service" .
"""


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param("?s a <http://example.org/Service>", id="in-a-full-iri"),
        pytest.param("?s a ex:Service", id="in-a-short-name"),
        pytest.param("?s ex:service ?o", id="in-the-name-of-a-property"),
        pytest.param('?s rdfs:label "customer service"', id="in-a-text"),
        pytest.param('?s rdfs:label ?l FILTER(CONTAINS(?l, "customer service"))', id="in-a-filter"),
        # The form of a SERVICE pattern inside a text. A query on the memory
        # is refused for it (memory/query.py); a block query is not, since
        # rdflib alone both checks and runs it.
        pytest.param(
            '?s a ex:Service BIND("SERVICE <http://example.org/> { }" AS ?text)',
            id="its-form-in-a-text",
        ),
    ],
)
def test_query_may_hold_the_word_service(tmp_path: Path, pattern: str) -> None:
    source = tmp_path / "services.ttl"
    source.write_text(SERVICES_TTL, encoding="utf-8")
    graph, _fingerprint = load_graph(source)
    prefixes = (
        "PREFIX ex: <http://example.org/> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "
    )

    # Only a SERVICE pattern asks another server. Here the word is data.
    asked = Selector(kind="query", query=prefixes + f"SELECT ?s WHERE {{ {pattern} }}")
    selection = select(graph, asked, tmp_path)

    assert selection.text == "s\nex:helpdesk"


# ----- "union": several recipes joined ---------------------------------------------------


def test_union_block_joins_the_statements_of_its_parts(library: Library) -> None:
    both = Selector(kind="union", parts=(entity("Author"), entity("Novel")))

    assert len(library.pick(both)) == 6 + 2


def test_union_with_a_table_is_an_error(library: Library) -> None:
    table = query("SELECT ?c WHERE { ?c a owl:Class }")
    mixed = Selector(kind="union", parts=(entity("Author"), table))

    with pytest.raises(BlockError, match="only blocks of statements can be combined"):
        select(library.graph, mixed, library.root)


# ----- fetching: ids, versions, and what is kept ---------------------------------------


def test_block_id_depends_only_on_the_ontology_and_the_recipe() -> None:
    assert block_id("library", entity("Author")) == block_id("library", entity("Author"))
    assert block_id("library", entity("Author")) != block_id("library", entity("Novel"))
    assert block_id("library", entity("Author")) != block_id("archive", entity("Author"))
    assert block_id("library", entity("Author")).startswith("b-")


def test_first_fetch_is_new_and_fills_in_the_record(library: Library) -> None:
    block, outcome = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        entity("Author"),
        library.root,
        created_by="a test",
        note="to see what Author says",
    )

    assert outcome == "new"
    assert block.ontology == "library"
    assert block.about == (NS + "Author",)
    assert block.title == "About Author"
    assert (block.created_by, block.note) == ("a test", "to see what Author says")

    latest = block.latest
    assert latest.form == "statements"
    assert latest.statement_count == 6
    assert latest.editable is True
    assert latest.ontology_fingerprint == library.fingerprint
    assert ":Author a owl:Class" in latest.content  # Turtle, with the ontology's prefixes


def test_fetching_again_is_unchanged_even_though_the_file_is_read_afresh(
    library: Library,
) -> None:
    first, _ = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        entity("Author"),
        library.root,
    )

    # Reading the file a second time gives the nameless nodes new internal
    # names. The block's fingerprint must not be fooled by that.
    graph_again, fingerprint_again = load_graph(library.source)
    second, outcome = fetch_block(
        library.store, "library", graph_again, fingerprint_again, entity("Author"), library.root
    )

    assert outcome == "unchanged"
    assert second.latest.version == first.latest.version
    assert len(second.versions) == 1


def test_select_block_shows_a_nameless_node_without_its_internal_name(
    library: Library,
) -> None:
    # The second parent of Author is a formula, which hangs off a nameless node.
    parents = query("SELECT ?c ?parent WHERE { ?c rdfs:subClassOf ?parent }")
    first, _ = fetch_block(
        library.store, "library", library.graph, library.fingerprint, parents, library.root
    )

    # Reading the file a second time gives the nameless node a new internal
    # name. The table must not show that name, or it would differ each time.
    graph_again, fingerprint_again = load_graph(library.source)
    second, outcome = fetch_block(
        library.store, "library", graph_again, fingerprint_again, parents, library.root
    )

    assert first.latest.content == "c\tparent\n:Author\t:Person\n:Author\t[]\n:Novel\t:Book"
    assert outcome == "unchanged"
    assert len(second.versions) == 1


def test_select_query_keeps_the_order_it_asks_for(library: Library) -> None:
    backwards = query("SELECT ?c WHERE { ?c a owl:Class } ORDER BY DESC(?c)")
    selection = select(library.graph, backwards, library.root)

    assert selection.text == "c\n:Person\n:Novel\n:Book\n:Author"


def test_changed_ontology_adds_a_version_and_keeps_the_old_one(library: Library) -> None:
    first, _ = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        entity("Author"),
        library.root,
    )

    # The ontology gains an accepted change: a label for Author.
    overlay = library.root / "library.accepted.ttl"
    overlay.write_text(
        '<http://example.org/lib#Author> <http://www.w3.org/2000/01/rdf-schema#label> "Author" .\n',
        encoding="utf-8",
    )
    changed_graph, changed_fingerprint = load_graph(library.source, overlay)
    second, outcome = fetch_block(
        library.store,
        "library",
        changed_graph,
        changed_fingerprint,
        entity("Author"),
        library.root,
    )

    assert outcome == "new version"
    assert second.id == first.id
    assert len(second.versions) == 2
    assert second.latest.statement_count == 7
    # The earlier version is still there, exactly as it was.
    assert second.version(first.latest.version) == first.latest
    assert second.versions[0].ontology_fingerprint == library.fingerprint
    assert second.versions[1].ontology_fingerprint == changed_fingerprint


def test_a_block_whose_statements_left_the_ontology_can_no_longer_be_rewritten(
    library: Library,
) -> None:
    # The query builds "Novel is a kind of Book" whether the ontology says so or not.
    built = query("CONSTRUCT { :Novel rdfs:subClassOf :Book } WHERE { :Novel a owl:Class }")
    first, _ = fetch_block(
        library.store, "library", library.graph, library.fingerprint, built, library.root
    )
    assert form_in_words(first.latest) == "1 statements, can be rewritten"  # the ontology says so

    # The statement is taken out of the ontology. The query still builds it.
    changed_graph, _fingerprint = load_graph(library.source)
    changed_graph.remove((URIRef(NS + "Novel"), URIRef(SUBCLASS_OF), URIRef(NS + "Book")))
    second, outcome = fetch_block(
        library.store, "library", changed_graph, "changed", built, library.root
    )

    # The content is the same, but the block is not "unchanged": it is read-only now.
    assert outcome == "new version"
    assert second.latest.version == first.latest.version
    assert form_in_words(second.latest) == "1 statements, read-only"
    assert library.store.get(first.id).latest.editable is False  # and that is what is kept

    # Fetching it once more finds nothing new.
    third, outcome = fetch_block(
        library.store, "library", changed_graph, "changed", built, library.root
    )
    assert outcome == "unchanged"
    assert len(third.versions) == 2


@pytest.mark.parametrize("named_with_its_version", [False, True])
def test_verifying_keeps_what_each_record_of_the_same_content_says_of_itself(
    library: Library, named_with_its_version: bool
) -> None:
    # The same content taken twice, as in the test above: once while the
    # ontology said it, and once after it had stopped saying it.
    built = query("CONSTRUCT { :Novel rdfs:subClassOf :Book } WHERE { :Novel a owl:Class }")
    fetch_block(library.store, "library", library.graph, library.fingerprint, built, library.root)
    changed_graph, _fingerprint = load_graph(library.source)
    changed_graph.remove((URIRef(NS + "Novel"), URIRef(SUBCLASS_OF), URIRef(NS + "Book")))
    block, _ = fetch_block(library.store, "library", changed_graph, "changed", built, library.root)
    earlier, later = block.versions
    assert earlier.version == later.version  # one fingerprint, two records
    assert (earlier.editable, later.editable) == (True, False)

    def what_it_says_of_itself(version: BlockVersion) -> tuple[object, ...]:
        return (version.captured_at, version.ontology_fingerprint, version.editable)

    # The block is named alone (its latest record), or with the fingerprint
    # (which both records have).
    ref = f"{block.id}@{later.version}" if named_with_its_version else block.id
    verify_block(library.store, ref, by="ann")

    # It is the content that is verified: both records carry the mark, and
    # each still says of itself what it said before.
    first, second = library.store.get(block.id).versions
    assert (first.verified_by, second.verified_by) == ("ann", "ann")
    assert what_it_says_of_itself(first) == what_it_says_of_itself(earlier)
    assert what_it_says_of_itself(second) == what_it_says_of_itself(later)
    # The block is still read-only: the earlier record was not written over the later.
    assert library.store.get(block.id).latest.editable is False

    # Taking the mark off takes it off both, and again nothing else changes.
    unverify_block(library.store, ref)
    assert library.store.get(block.id).versions == (earlier, later)


def test_a_record_that_is_verified_keeps_who_verified_it_when_the_content_is_verified_again(
    library: Library,
) -> None:
    # Ann verifies the content. Then it is taken once more, as a new record
    # without a mark, and Ben verifies that.
    built = query("CONSTRUCT { :Novel rdfs:subClassOf :Book } WHERE { :Novel a owl:Class }")
    fetch_block(library.store, "library", library.graph, library.fingerprint, built, library.root)
    block, _ = verify_block(library.store, block_id("library", built), by="ann")
    changed_graph, _fingerprint = load_graph(library.source)
    changed_graph.remove((URIRef(NS + "Novel"), URIRef(SUBCLASS_OF), URIRef(NS + "Book")))
    fetch_block(library.store, "library", changed_graph, "changed", built, library.root)

    verify_block(library.store, block.id, by="ben")

    first, second = library.store.get(block.id).versions
    assert (first.verified_by, second.verified_by) == ("ann", "ben")


def test_asking_for_a_version_the_block_never_had_is_an_error(library: Library) -> None:
    block, _ = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        entity("Author"),
        library.root,
    )

    with pytest.raises(BlockError, match="has no version 'deadbeef'"):
        block.version("deadbeef")


# ----- the store ----------------------------------------------------------------------------


def test_store_keeps_one_file_per_block_and_reads_it_back(library: Library) -> None:
    author, _ = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        entity("Author"),
        library.root,
    )
    novel, _ = fetch_block(
        library.store,
        "library",
        library.graph,
        library.fingerprint,
        entity("Novel"),
        library.root,
    )

    assert library.store.path_of(author.id).is_file()
    assert library.store.get(author.id) == author  # read back exactly as it was saved
    assert sorted(block.id for block in library.store.all()) == sorted([author.id, novel.id])


def test_store_without_any_block_is_empty(library: Library) -> None:
    assert library.store.all() == []
    assert library.store.find("b-0000000000") is None
    with pytest.raises(BlockError, match="no block 'b-0000000000'"):
        library.store.get("b-0000000000")


def test_damaged_block_file_is_reported(library: Library) -> None:
    library.store.folder.mkdir()
    library.store.path_of("b-0000000000").write_text("not json", encoding="utf-8")

    with pytest.raises(BlockError, match="not a valid block file"):
        library.store.get("b-0000000000")


def test_block_file_saved_in_another_encoding_is_reported(library: Library) -> None:
    author, _ = fetch_block(
        library.store, "library", library.graph, library.fingerprint, entity("Author"), library.root
    )
    # The file is edited by hand, and the editor saves it as Latin-1: the
    # "é" is one byte that is not UTF-8.
    path = library.store.path_of(author.id)
    text = path.read_text(encoding="utf-8").replace("About Author", "About Authoré")
    path.write_bytes(text.encode("latin-1"))

    with pytest.raises(BlockError, match=rf"{author.id}\.json: it is not text in UTF-8"):
        library.store.get(author.id)
    with pytest.raises(BlockError, match=rf"{author.id}\.json: it is not text in UTF-8"):
        library.store.all()


def test_block_file_without_any_version_is_reported(library: Library) -> None:
    author, _ = fetch_block(
        library.store, "library", library.graph, library.fingerprint, entity("Author"), library.root
    )
    # A block always has a version. A file that lost them all is damaged.
    path = library.store.path_of(author.id)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["versions"] = []
    path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(BlockError, match="not a valid block file: it holds no version"):
        library.store.get(author.id)
    with pytest.raises(BlockError, match="not a valid block file: it holds no version"):
        library.store.all()


def test_a_wrong_field_in_a_block_file_is_told_in_plain_words(library: Library) -> None:
    author, _ = fetch_block(
        library.store, "library", library.graph, library.fingerprint, entity("Author"), library.root
    )
    path = library.store.path_of(author.id)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["versions"][0]["form"] = "poem"  # there is no such form
    path.write_text(json.dumps(stored), encoding="utf-8")

    with pytest.raises(BlockError) as raised:
        library.store.get(author.id)

    # One line for the field, and nothing else: no link to the pages of the
    # library that checks the file, and nothing of what the file holds.
    assert str(raised.value) == (
        f"{path} is not a valid block file:\n"
        "  versions.0.form: Input should be 'statements', 'text' or 'table'"
    )


def test_store_looks_up_only_what_has_the_form_of_a_block_id(library: Library) -> None:
    # A file that is no block, outside the folder of the blocks.
    library.store.folder.mkdir()
    secrets = library.root / "secrets.json"
    secrets.write_text('{"api_key": "sk-secret-123"}', encoding="utf-8")

    upwards = "../secrets"  # from the folder of the blocks up to that file
    full_path = str(library.root / "secrets")
    with_a_nul = "b-x\x00y"  # a character that no file name can hold

    # Each of them is simply not a block: the file is not opened.
    for not_an_id in (upwards, full_path, with_a_nul):
        assert library.store.find(not_an_id) is None
        with pytest.raises(BlockError, match="no block"):
            library.store.get(not_an_id)


def test_a_copy_of_a_block_file_is_not_a_second_block(library: Library) -> None:
    author, _ = fetch_block(
        library.store, "library", library.graph, library.fingerprint, entity("Author"), library.root
    )

    # A program that keeps two machines the same leaves such a copy behind
    # when a file was changed on both of them.
    original = library.store.path_of(author.id)
    copy = original.with_name(f"{author.id}.sync-conflict-20261119-101500-ABCDEFG.json")
    copy.write_bytes(original.read_bytes())

    assert [block.id for block in library.store.all()] == [author.id]


def test_a_block_file_must_hold_the_block_it_is_named_after(library: Library) -> None:
    author, _ = fetch_block(
        library.store, "library", library.graph, library.fingerprint, entity("Author"), library.root
    )

    # A copy of the file, under a name that looks like the id of another block.
    misnamed = library.store.path_of("b-0000000000")
    misnamed.write_bytes(library.store.path_of(author.id).read_bytes())

    with pytest.raises(BlockError, match=f"holds the block '{author.id}'"):
        library.store.get("b-0000000000")
    with pytest.raises(BlockError, match=f"holds the block '{author.id}'"):
        library.store.all()


# ----- "lines" in other situations -----------------------------------------------------


def test_lines_of_an_rdf_xml_file_are_read_as_statements(tmp_path: Path) -> None:
    # In an RDF/XML file a span is a piece of XML. It is read together with
    # the file's opening <rdf:RDF ...> tag, which holds the namespaces.
    rdf_xml = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="http://example.org/lib#Person"/>
  <owl:Class rdf:about="http://example.org/lib#Author">
    <rdfs:subClassOf rdf:resource="http://example.org/lib#Person"/>
  </owl:Class>
</rdf:RDF>
"""
    source = tmp_path / "library.owl"
    source.write_text(rdf_xml, encoding="utf-8")
    graph, fingerprint = load_graph(source)
    store = BlockStore(tmp_path / "blocks")

    author_lines = Selector(
        kind="lines",
        file="library.owl",
        first_line=6,
        last_line=8,
        file_fingerprint=file_fingerprint(source.read_bytes()),
    )
    from_lines, _ = fetch_block(store, "library", graph, fingerprint, author_lines, tmp_path)
    from_entity, _ = fetch_block(store, "library", graph, fingerprint, entity("Author"), tmp_path)

    assert from_lines.latest.form == "statements"
    assert from_lines.latest.editable is True
    assert from_lines.latest.version == from_entity.latest.version  # they say the same


def lines_of(root: Path, file_name: str, text: str, first_line: int, last_line: int) -> Selection:
    """Write a file into the folder ``root`` and pick a span of its lines.

    The file is loaded as the ontology, as when a block is taken from the
    ontology's own file.
    """

    source = root / file_name
    source.write_text(text, encoding="utf-8")
    graph, _fingerprint = load_graph(source)
    recipe = Selector(kind="lines", file=file_name, first_line=first_line, last_line=last_line)
    return select(graph, recipe, root)


def as_n_triples(selection: Selection) -> list[str]:
    """Return the statements a recipe picked, one N-Triples line each, sorted."""

    assert selection.statements is not None
    return sorted(selection.statements.serialize(format="nt").strip().splitlines())


# The same prefix is given a second meaning halfway down the file.
REBOUND_TTL = """\
@prefix ex: <urn:one:> .
ex:S <urn:p> "same" .
@prefix ex: <urn:two:> .
ex:S <urn:p> "same" .
"""


def test_lines_are_read_with_the_prefixes_in_force_at_their_place(tmp_path: Path) -> None:
    line_2 = lines_of(tmp_path, "library.ttl", REBOUND_TTL, 2, 2)
    line_4 = lines_of(tmp_path, "library.ttl", REBOUND_TTL, 4, 4)

    # On line 2, "ex:" still has its first meaning.
    assert as_n_triples(line_2) == ['<urn:one:S> <urn:p> "same" .']
    assert line_2.editable is True
    assert as_n_triples(line_4) == ['<urn:two:S> <urn:p> "same" .']
    assert line_4.editable is True


def test_a_statement_on_the_line_of_a_prefix_is_not_read_into_later_lines(tmp_path: Path) -> None:
    # Line 1 declares the prefix and, after it, makes a statement about Person.
    text = "@prefix : <http://example.org/lib#> . :Person a :Class .\n:Book a :Class .\n"

    line_2 = lines_of(tmp_path, "library.ttl", text, 2, 2)

    type_iri = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
    assert as_n_triples(line_2) == [f"<{NS}Book> {type_iri} <{NS}Class> ."]
    assert line_2.editable is True


def test_a_line_inside_a_long_text_is_not_taken_for_a_prefix(tmp_path: Path) -> None:
    # Line 3 looks like a prefix declaration, but it is part of the comment
    # that starts on line 2 and ends on line 4.
    text = (
        "@prefix : <http://example.org/lib#> .\n"
        ':Book <urn:comment> """How a prefix is written:\n'
        "@prefix : <urn:elsewhere:> .\n"
        '""" .\n'
        ":Novel a :Class .\n"
    )

    line_5 = lines_of(tmp_path, "library.ttl", text, 5, 5)
    inside_the_text = lines_of(tmp_path, "library.ttl", text, 3, 3)

    type_iri = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
    assert as_n_triples(line_5) == [f"<{NS}Novel> {type_iri} <{NS}Class> ."]
    assert line_5.editable is True
    # Line 3 on its own is a piece of a statement: plain text.
    assert inside_the_text.form == "text"
    assert inside_the_text.editable is False


def test_lines_that_start_in_the_middle_of_a_statement_are_kept_as_plain_text(
    library: Library,
) -> None:
    # Lines 7 and 8 are the end of the Author class, which starts on line 6.
    selection = select(library.graph, library.lines(7, 8), library.root)

    assert selection.form == "text"
    assert selection.editable is False


# Book is described twice. Inside the description of Shelf, which gives its
# language as English, and once more on its own, with no language.
LANGUAGE_RDF_XML = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:lib="http://example.org/lib#">
  <rdf:Description rdf:about="http://example.org/lib#Shelf" xml:lang="en">
    <lib:holds>
      <rdf:Description rdf:about="http://example.org/lib#Book">
        <rdfs:label>Book</rdfs:label>
      </rdf:Description>
    </lib:holds>
  </rdf:Description>
  <rdf:Description rdf:about="http://example.org/lib#Book">
    <rdfs:label>Book</rdfs:label>
  </rdf:Description>
</rdf:RDF>
"""

# Lines 5 to 13 are the class Book; lines 8 to 11 the restriction inside it.
NESTED_RDF_XML = """\
<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="http://example.org/lib#Book">
    <rdfs:label>Book</rdfs:label>
    <rdfs:subClassOf>
      <owl:Restriction>
        <owl:onProperty rdf:resource="http://example.org/lib#writtenBy"/>
        <owl:someValuesFrom rdf:resource="http://example.org/lib#Person"/>
      </owl:Restriction>
    </rdfs:subClassOf>
  </owl:Class>
</rdf:RDF>
"""


def test_lines_inside_an_element_of_an_rdf_xml_file_are_kept_as_plain_text(
    tmp_path: Path,
) -> None:
    # One line of the class Book: it says something about Book only where it stands.
    label_line = lines_of(tmp_path, "library.owl", NESTED_RDF_XML, 6, 6)
    # The restriction: in the file it is what Book is a subclass of.
    restriction = lines_of(tmp_path, "library.owl", NESTED_RDF_XML, 8, 11)
    # The whole class, for comparison.
    whole_class = lines_of(tmp_path, "library.owl", NESTED_RDF_XML, 5, 13)

    assert (label_line.form, label_line.editable) == ("text", False)
    assert label_line.text == "    <rdfs:label>Book</rdfs:label>"
    assert (restriction.form, restriction.editable) == ("text", False)
    assert (whole_class.form, whole_class.editable) == ("statements", True)
    assert whole_class.statements is not None
    assert len(whole_class.statements) == 6


def test_lines_of_an_rdf_xml_file_do_not_lose_the_language_they_inherit(tmp_path: Path) -> None:
    # Lines 7 to 9: Book, described inside Shelf. Its label is English there.
    inner = lines_of(tmp_path, "library.owl", LANGUAGE_RDF_XML, 7, 9)
    # Lines 5 to 11: the whole of Shelf, with Book inside it.
    shelf = lines_of(tmp_path, "library.owl", LANGUAGE_RDF_XML, 5, 11)
    # Lines 12 to 14: Book on its own, where its label has no language.
    outer = lines_of(tmp_path, "library.owl", LANGUAGE_RDF_XML, 12, 14)

    # Read on their own, lines 7 to 9 would give the label without its
    # language, which is the statement of lines 12 to 14.
    assert (inner.form, inner.editable) == ("text", False)
    assert as_n_triples(shelf) == [
        f'<{NS}Book> <{LABEL}> "Book"@en .',
        f"<{NS}Shelf> <{NS}holds> <{NS}Book> .",
    ]
    assert shelf.editable is True
    assert as_n_triples(outer) == [f'<{NS}Book> <{LABEL}> "Book" .']
    assert outer.editable is True


# Lines 3 to 5: a list of two, whose second cell has a name of its own.
NAMED_CELL_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
:shelf :holds _:first .
_:first rdf:first :Novel ; rdf:rest :secondCell .
:secondCell rdf:first :Poem ; rdf:rest rdf:nil .
"""

# Lines 3 to 6: a list of two, whose second cell a second statement uses.
SHARED_CELL_TTL = """\
@prefix : <http://example.org/lib#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
:shelf :holds _:first .
_:first rdf:first :Novel ; rdf:rest _:second .
_:second rdf:first :Poem ; rdf:rest rdf:nil .
:box :holds _:second .
"""


@pytest.mark.parametrize(
    ("text", "last_line"),
    [
        pytest.param(NAMED_CELL_TTL, 5, id="a-list-with-a-named-cell"),
        pytest.param(SHARED_CELL_TTL, 6, id="a-list-with-a-shared-cell"),
    ],
)
def test_no_block_is_made_of_statements_that_its_text_would_not_keep(
    tmp_path: Path, text: str, last_line: int
) -> None:
    source = tmp_path / "library.ttl"
    source.write_text(text, encoding="utf-8")
    graph, fingerprint = load_graph(source)
    store = BlockStore(tmp_path / "blocks")
    the_list = Selector(kind="lines", file="library.ttl", first_line=3, last_line=last_line)

    # A block keeps its statements as Turtle, and rdflib writes every list
    # as "( ... )": the text would say something else than the statements
    # that the block's version is worked out from.
    with pytest.raises(BlockError, match="say something else") as refused:
        fetch_block(store, "library", graph, fingerprint, the_list, tmp_path)

    assert "a cell inside an RDF list" in str(refused.value)
    assert store.all() == []


def test_lines_holding_a_formula_that_hangs_from_nothing_can_be_rewritten(
    library: Library,
) -> None:
    # Line 12 is the group of disjoint classes. It is not attached to any
    # named thing, so it is looked up by what it says: the ontology has a
    # free-standing group that says the same.
    selection = select(library.graph, library.lines(12, 12), library.root)

    assert selection.form == "statements"
    assert selection.statements is not None
    assert len(selection.statements) == 6
    assert selection.editable is True
