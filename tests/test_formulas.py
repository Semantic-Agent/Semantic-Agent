"""Tests for units: the pieces a group of statements is made of.

A unit is the smallest piece that can be added to an ontology or taken out
of it without leaving half a formula behind (see ``ontology/formulas.py``).
Statements are compared unit by unit; units that share a nameless node are
compared together, as one piece.
"""

from rdflib import Graph

from semantic_agent.ontology.formulas import difference, has_unit, say_the_same, units_of

PREFIXES = """\
@prefix : <http://example.org/lib#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""


def turtle(text: str) -> Graph:
    """Read Turtle text that uses the prefixes above."""

    graph = Graph()
    graph.parse(data=PREFIXES + text, format="turtle")
    return graph


def test_units_keep_every_formula_whole() -> None:
    graph = turtle("""
        :Author rdfs:subClassOf :Person ,
            [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
        [] a owl:AllDisjointClasses ; owl:members ( :Person :Book ) .
    """)

    sizes = sorted(len(unit) for unit in units_of(graph))

    # One plain statement; one statement carrying a formula of 3 statements;
    # one free-standing group (type, members, and 2 list nodes of 2 statements).
    assert sizes == [1, 4, 6]


def test_has_unit_compares_formulas_by_what_they_say() -> None:
    graph = turtle("""
        :Author rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
    """)
    # The same formula, read a second time, has differently named nodes.
    same = turtle("""
        :Author rdfs:subClassOf
            [ owl:someValuesFrom :Book ; owl:onProperty :writes ; a owl:Restriction ] .
    """)
    other = turtle("""
        :Author rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty :writes ; owl:allValuesFrom :Book ] .
    """)

    assert has_unit(graph, units_of(same)[0])
    assert not has_unit(graph, units_of(other)[0])


def test_difference_reports_only_what_changed() -> None:
    old = turtle("""
        :Author a owl:Class ; rdfs:subClassOf :Person ,
            [ a owl:Restriction ; owl:onProperty :writes ; owl:someValuesFrom :Book ] .
    """)
    new = turtle("""
        :Author a owl:Class ; rdfs:subClassOf :Person ,
            [ a owl:Restriction ; owl:onProperty :writes ; owl:allValuesFrom :Book ] ;
            rdfs:label "Author"@en .
    """)

    taken_out, put_in = difference(old, new)

    assert len(taken_out) == 4  # the "some" formula and the statement carrying it
    assert len(put_in) == 5  # the "only" formula, and the label


def test_difference_notices_who_shares_a_nameless_node() -> None:
    # Two roles played by one nameless person ...
    one_person = turtle("""
        :lead :playedBy _:someone . :narrator :playedBy _:someone . _:someone a :Person .
    """)
    # ... and the two roles played by two persons, of whom the same is said.
    two_persons = turtle("""
        :lead :playedBy [ a :Person ] . :narrator :playedBy [ a :Person ] .
    """)
    assert (len(one_person), len(two_persons)) == (3, 4)

    taken_out, put_in = difference(one_person, two_persons)

    # Unit by unit the two look alike. They are not: all of the one goes,
    # and all of the other comes.
    assert say_the_same(taken_out, one_person)
    assert say_the_same(put_in, two_persons)

    # And the other way round.
    taken_out, put_in = difference(two_persons, one_person)
    assert say_the_same(taken_out, two_persons)
    assert say_the_same(put_in, one_person)


def test_difference_finds_none_between_two_readings_of_a_shared_node() -> None:
    text = """
        :lead :playedBy _:someone . :narrator :playedBy _:someone . _:someone a :Person .
        :lead rdfs:label "Lead"@en .
    """

    # Read twice, the nameless node has two different internal names.
    taken_out, put_in = difference(turtle(text), turtle(text))

    assert (len(taken_out), len(put_in)) == (0, 0)
