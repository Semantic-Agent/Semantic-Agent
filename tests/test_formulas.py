"""Tests for units: the pieces a group of statements is made of.

A unit is the smallest piece that can be added to an ontology or taken out
of it without leaving half a formula behind (see ``ontology/formulas.py``).
Statements are compared unit by unit.
"""

from rdflib import Graph

from semantic_agent.ontology.formulas import difference, has_unit, units_of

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
