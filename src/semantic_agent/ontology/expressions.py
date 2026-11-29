"""Read class expressions (formulas) out of the graph of triples.

In RDF, a formula such as "reviews some Paper" is not written as text. It is
spread over several triples that hang off a nameless node (rdflib calls it a
"blank node")::

    _:x  rdf:type            owl:Restriction
    _:x  owl:onProperty      ex:reviews
    _:x  owl:someValuesFrom  ex:Paper

This module looks at such a node, works out which kind of formula it is, and
returns an ``Expression`` record (see ``records.py``). Formulas can contain
other formulas, so the main function, ``read_expression``, calls itself for
the inner parts.

It covers the class expressions and data ranges of both OWL 1 and OWL 2.
"""

from rdflib import OWL, XSD, Graph, Literal, URIRef
from rdflib.term import Node

from semantic_agent.ontology.formulas import term_to_text
from semantic_agent.ontology.records import Expression, short_name

# A formula nested deeper than this is treated as unreadable. Real ontologies
# stay far below it; the limit only protects us from a broken file in which
# a formula contains itself, which would otherwise make us loop forever.
_MAX_DEPTH = 50

# Restrictions that say how many values a property has.
# Each entry: (the RDF predicate, the kind we record).
# OWL 1 has the plain forms; OWL 2 added the "qualified" forms, which also say
# what sort of values are counted ("at least 2 Papers").
_CARDINALITY_PREDICATES = [
    (OWL.minCardinality, "min"),
    (OWL.maxCardinality, "max"),
    (OWL.cardinality, "exactly"),
    (OWL.minQualifiedCardinality, "min"),
    (OWL.maxQualifiedCardinality, "max"),
    (OWL.qualifiedCardinality, "exactly"),
]

_UNKNOWN = Expression(kind="unknown")


def read_expression(graph: Graph, node: Node, depth: int = 0) -> Expression:
    """Return the ``Expression`` that the graph node ``node`` stands for."""

    if depth > _MAX_DEPTH:
        return _UNKNOWN

    # Case 1: the node has a name (an IRI). It is simply a named class or datatype.
    if isinstance(node, URIRef):
        return Expression(kind="named", iri=str(node))

    # Case 2: a restriction on a property. It always has owl:onProperty.
    property_node = graph.value(node, OWL.onProperty)
    if property_node is not None:
        return _read_restriction(graph, node, property_node, depth)

    # Case 3: "A and B and ..." (owl:intersectionOf with a list of parts).
    parts = graph.value(node, OWL.intersectionOf)
    if parts is not None:
        return Expression(kind="and", operands=_read_list(graph, parts, depth))

    # Case 4: "A or B or ..." (owl:unionOf).
    parts = graph.value(node, OWL.unionOf)
    if parts is not None:
        return Expression(kind="or", operands=_read_list(graph, parts, depth))

    # Case 5: "not A". Classes use owl:complementOf, datatypes use
    # owl:datatypeComplementOf; the meaning is the same.
    for predicate in (OWL.complementOf, OWL.datatypeComplementOf):
        inner = graph.value(node, predicate)
        if inner is not None:
            return Expression(kind="not", operands=(read_expression(graph, inner, depth + 1),))

    # Case 6: a fixed list of individuals or values, "{red, green, blue}".
    members = graph.value(node, OWL.oneOf)
    if members is not None:
        found = list_members(graph, members)
        return Expression(
            kind="one_of",
            values=tuple(value_text(member) for member in found),
            full_values=tuple(full_value(member) for member in found),
        )

    # Case 7 (OWL 2): a datatype with limits, e.g. "integer[minInclusive 18]".
    datatype = graph.value(node, OWL.onDatatype)
    if isinstance(datatype, URIRef):
        return _read_datatype_restriction(graph, node, datatype)

    # Anything else is something we do not understand.
    return _UNKNOWN


def _read_restriction(graph: Graph, node: Node, property_node: Node, depth: int) -> Expression:
    """Read a restriction: a formula of the form "<property> <condition>"."""

    # Which property? Usually it is named directly. OWL 2 also allows
    # "the inverse of p", written as a blank node with owl:inverseOf.
    inverse = False
    if not isinstance(property_node, URIRef):
        inverse_of = graph.value(property_node, OWL.inverseOf)
        if not isinstance(inverse_of, URIRef):
            return _UNKNOWN
        property_node = inverse_of
        inverse = True
    property_iri = str(property_node)

    # "p some X": at least one value of p is an X.
    filler = graph.value(node, OWL.someValuesFrom)
    if filler is not None:
        return Expression(
            kind="some",
            property=property_iri,
            inverse=inverse,
            filler=read_expression(graph, filler, depth + 1),
        )

    # "p only X": every value of p is an X.
    filler = graph.value(node, OWL.allValuesFrom)
    if filler is not None:
        return Expression(
            kind="only",
            property=property_iri,
            inverse=inverse,
            filler=read_expression(graph, filler, depth + 1),
        )

    # "p value v": p has this particular value.
    value = graph.value(node, OWL.hasValue)
    if value is not None:
        return Expression(
            kind="value",
            property=property_iri,
            inverse=inverse,
            values=(value_text(value),),
            full_values=(full_value(value),),
        )

    # "p Self" (OWL 2): the thing is related to itself by p.
    if graph.value(node, OWL.hasSelf) is not None:
        return Expression(kind="self", property=property_iri, inverse=inverse)

    # "p min N", "p max N", "p exactly N", optionally followed by what is counted.
    for predicate, kind in _CARDINALITY_PREDICATES:
        number = graph.value(node, predicate)
        if number is None:
            continue

        # The qualified forms say what is counted with owl:onClass (things)
        # or owl:onDataRange (values). The plain forms have neither.
        counted = graph.value(node, OWL.onClass)
        if counted is None:
            counted = graph.value(node, OWL.onDataRange)

        filler_expression = None
        if counted is not None:
            filler_expression = read_expression(graph, counted, depth + 1)

        return Expression(
            kind=kind,
            property=property_iri,
            inverse=inverse,
            number=_as_int(number),
            filler=filler_expression,
        )

    return _UNKNOWN


def _read_datatype_restriction(graph: Graph, node: Node, datatype: URIRef) -> Expression:
    """Read a datatype with limits, e.g. integers from 18 upwards.

    In RDF this is a base datatype (owl:onDatatype) plus a list of limits
    (owl:withRestrictions). Each limit is a tiny node with one triple, such as
    ``xsd:minInclusive 18``.
    """

    # Each limit twice: as it is shown, and in full.
    limits = []
    limit_list = graph.value(node, OWL.withRestrictions)
    if limit_list is not None:
        for limit_node in list_members(graph, limit_list):
            for facet, value in graph.predicate_objects(limit_node):
                # e.g. "minInclusive 18"
                shown = f"{short_name(str(facet))} {value_text(value)}"
                limits.append((shown, f"{facet} {full_value(value)}"))

    # Sorted by what is shown, as before; the full form decides between two
    # limits that are shown alike, so that the order is always the same.
    limits.sort()
    return Expression(
        kind="datatype",
        iri=str(datatype),
        values=tuple(shown for shown, _in_full in limits),
        full_values=tuple(in_full for _shown, in_full in limits),
    )


def list_members(graph: Graph, list_node: Node) -> list[Node]:
    """Return the members of an RDF list.

    RDF has its own way of writing lists: a chain of nodes, where each node
    points to one member (rdf:first) and to the rest of the chain (rdf:rest).
    ``graph.items`` walks that chain and gives us the members.

    A broken file can contain a chain that leads back into itself. rdflib
    then raises an error partway through; we keep the members found so far.
    """

    members: list[Node] = []
    try:
        for member in graph.items(list_node):
            members.append(member)
    except ValueError:
        pass  # the chain loops; stop here
    return members


def _read_list(graph: Graph, list_node: Node, depth: int) -> tuple[Expression, ...]:
    """Read every member of an RDF list as an expression."""

    expressions = []
    for member in list_members(graph, list_node):
        expressions.append(read_expression(graph, member, depth + 1))
    return tuple(expressions)


def value_text(node: Node) -> str:
    """Return a short readable form of an individual or a value.

    An IRI is shortened to its last part. Text is put in quotes. Numbers and
    true/false are shown as they are.
    """

    if isinstance(node, URIRef):
        return short_name(str(node))

    if isinstance(node, Literal):
        # A Literal is a value. Text has the datatype xsd:string or no
        # datatype at all; anything else is a number, a date, true/false, ...
        is_text = node.datatype is None or node.datatype == XSD.string
        if is_text:
            return f'"{node}"'
        return str(node)

    return "(unnamed)"


def full_value(node: Node) -> str:
    """Return an individual or a value in full, as text.

    ``value_text`` gives the same text for the ``x`` of two vocabularies, and
    for ``"chat"@fr`` and ``"chat"@en``. Here nothing is left out: an IRI is
    written whole, and a value with its language or datatype (see
    ``term_to_text``). So two formulas that differ only in a value stay two.

    A nameless node has no name that stays the same from one reading of the
    file to the next, so it is written as ``value_text`` writes it.
    """

    if isinstance(node, (URIRef, Literal)):
        return term_to_text(node)
    return "(unnamed)"


def _as_int(node: Node) -> int | None:
    """Turn a number found in the graph into a Python int, or None if it is not one."""

    try:
        return int(str(node))
    except ValueError:
        return None
