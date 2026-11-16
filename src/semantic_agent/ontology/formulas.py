"""Helpers for formulas: groups of statements that hang off a nameless node.

In RDF, something like "has some TomatoTopping" is not one statement. It is
a small group of statements about a node that has no name (rdflib calls it a
blank node, ``BNode``)::

    Margherita  subClassOf      _:x              <- the statement that carries the formula
    _:x         type            Restriction      \\
    _:x         onProperty      hasTopping        > the formula itself
    _:x         someValuesFrom  TomatoTopping    /

We call the group a *formula*. A formula may contain further nameless nodes
(a list, or a nested formula); all of them belong to it.

Two facts about nameless nodes shape everything in this file:

* A formula only makes sense whole. Taking or removing part of it leaves
  nonsense behind.
* A nameless node gets a new internal name every time a file is read. So
  the same formula never looks identical twice, and two formulas can only
  be compared by *what they say*.

These helpers are used wherever statements are picked, removed or compared
(``blocks/select.py``, ``removals.py``, ``changes.py``).

The last part of the file is about *units*: the pieces a group of statements
is made of when every formula is kept whole.
"""

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic
from rdflib.term import Node
from rdflib.util import from_n3

# One statement: (subject, predicate, object).
Triple = tuple[Node, Node, Node]


def formula_triples(graph: Graph, start: Node) -> list[Triple]:
    """Return every statement of the formula that starts at the node ``start``.

    If ``start`` is a nameless node, that is all statements about it, and
    about every nameless node those lead to, and so on. If ``start`` has a
    name (or is a value), it is not a formula and the result is empty.
    """

    found: list[Triple] = []
    seen: set[Node] = set()
    to_visit = [start]
    while to_visit:
        node = to_visit.pop()
        if not isinstance(node, BNode) or node in seen:
            continue
        seen.add(node)  # remembering visited nodes also protects against loops
        for triple in graph.triples((node, None, None)):
            found.append(triple)
            to_visit.append(triple[2])
    return found


def owner_of(graph: Graph, node: BNode) -> tuple[BNode, Triple | None]:
    """Walk up from a nameless node to the statement that carries its formula.

    A formula can be nested: "hasTopping only (Mozzarella or Tomato)" is a
    nameless node inside a nameless node. We climb until we reach the
    outermost nameless node, and return it together with the statement that
    links a *named* thing to it, for example
    ``(Margherita, subClassOf, <that node>)``.

    Some formulas hang from nothing, such as a group of disjoint classes.
    Then the second part of the result is ``None``.
    """

    current = node
    seen = {current}
    while True:
        # Find a statement that points to the current node.
        parent_link = next(iter(graph.triples((None, None, current))), None)
        if parent_link is None:
            return current, None  # nothing points here: the formula stands alone

        parent = parent_link[0]
        if not isinstance(parent, BNode):
            return current, parent_link  # a named thing: this is the carrying statement
        if parent in seen:
            return current, None  # a loop in a damaged file; stop climbing
        seen.add(parent)
        current = parent


def free_standing_nodes(graph: Graph) -> list[BNode]:
    """Return the nameless nodes that nothing points to.

    Each is the top of a formula that hangs from nothing, such as a group
    of disjoint classes.
    """

    result = []
    for subject in set(graph.subjects()):
        if isinstance(subject, BNode) and next(graph.subjects(None, subject), None) is None:
            result.append(subject)
    return result


def as_graph(triples: list[Triple]) -> Graph:
    """Put a list of statements into a graph of their own."""

    result = Graph()
    for triple in triples:
        result.add(triple)
    return result


def say_the_same(first: Graph, second: Graph) -> bool:
    """Return True if two groups of statements say exactly the same.

    "The same" ignores the internal names of nameless nodes, which differ
    every time a file is read. (rdflib calls this test ``isomorphic``.)
    """

    return isomorphic(first, second)


def term_to_text(node: Node) -> str:
    """Write one end of a statement as text, for storing it in a file.

    An IRI is written as it is. A value is written the Turtle way, with its
    quotes and language or datatype, for example ``"Margherita"@en``.
    ``text_to_term`` reads the text back.
    """

    if isinstance(node, Literal):
        return node.n3()
    return str(node)


def text_to_term(text: str) -> URIRef | Literal:
    """Read back what ``term_to_text`` wrote.

    Raises:
        ValueError: if the text starts like a value but is not a valid one.
    """

    # A value always starts with a quote; anything else is an IRI.
    if text.startswith('"'):
        parsed = from_n3(text)
        if not isinstance(parsed, Literal):
            msg = f"not a valid value: {text}"
            raise ValueError(msg)
        return parsed
    return URIRef(text)


# ---------------------------------------------------------------------------
# Units: the pieces that can be added or removed on their own
# ---------------------------------------------------------------------------


def units_of(graph: Graph) -> list[list[Triple]]:
    """Split a group of statements into its units.

    A *unit* is the smallest piece that can be added to an ontology, or taken
    out of it, without leaving half a formula behind. There are three sorts:

    * a plain statement, on its own;
    * a statement that carries a formula, together with the whole formula;
    * a formula that hangs from nothing, such as a group of disjoint classes.

    Each unit is returned as a list of statements. In the first two sorts the
    first statement of the list is the one whose subject has a name.
    """

    units = []

    # Every statement about a named thing starts a unit. If its object is a
    # nameless node, `formula_triples` adds the formula; otherwise it adds nothing.
    for subject, predicate, value in graph:
        if isinstance(subject, BNode):
            continue  # inside a formula; it belongs to the unit of that formula
        units.append([(subject, predicate, value), *formula_triples(graph, value)])

    for node in free_standing_nodes(graph):
        units.append(formula_triples(graph, node))

    return units


def has_unit(graph: Graph, unit: list[Triple]) -> bool:
    """Return True if ``graph`` contains a unit that says the same as ``unit``."""

    subject, predicate, value = unit[0]

    if isinstance(subject, BNode):
        # A formula that hangs from nothing. Compare it with every formula
        # in the graph that hangs from nothing.
        wanted = as_graph(unit)
        for top_node in free_standing_nodes(graph):
            if say_the_same(wanted, as_graph(formula_triples(graph, top_node))):
                return True
        return False

    if not isinstance(value, BNode):
        # A plain statement: it can be looked up as it is.
        return (subject, predicate, value) in graph

    # A statement that carries a formula. Look at every formula in the graph
    # that hangs from the same thing by the same relation.
    wanted = as_graph(unit)
    for candidate in graph.objects(subject, predicate):
        if not isinstance(candidate, BNode):
            continue  # a named thing, not a formula
        found = [(subject, predicate, candidate), *formula_triples(graph, candidate)]
        if say_the_same(wanted, as_graph(found)):
            return True
    return False


def difference(old: Graph, new: Graph) -> tuple[Graph, Graph]:
    """Compare two groups of statements, unit by unit.

    Returns:
        Two graphs: the units that only ``old`` has (what was taken out), and
        the units that only ``new`` has (what was put in). A unit that both
        have, even if written differently, is in neither.
    """

    only_old = Graph()
    for unit in units_of(old):
        if not has_unit(new, unit):
            for triple in unit:
                only_old.add(triple)

    only_new = Graph()
    for unit in units_of(new):
        if not has_unit(old, unit):
            for triple in unit:
                only_new.add(triple)

    return only_old, only_new
