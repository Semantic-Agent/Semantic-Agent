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
is made of when every formula is kept whole. Two units can share a nameless
node; joined together they are a *piece* (see ``pieces_of``).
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


# What rdflib's Turtle writer is known not to keep. The messages that refuse
# statements because of `kept_as_turtle` end with this sentence.
NOT_KEPT_AS_TURTLE = (
    "The cases known: a cell inside an RDF list that has a name of its own, or that a "
    "second statement uses (a list is always written in the short form '( ... )'); and "
    'a whole decimal number written without a point, such as "18"^^xsd:decimal (it is '
    "written as 18.0)"
)


def kept_as_turtle(statements: Graph, turtle: str) -> bool:
    """Return True if the Turtle text ``turtle`` says exactly what ``statements`` say.

    ``turtle`` is what rdflib wrote for ``statements``. Proposals, the
    overlay and blocks keep statements as such text, and rdflib's writer
    does not keep everything (see ``NOT_KEPT_AS_TURTLE``): the text can hold
    as many statements as it was written from and still say something else.
    So text that is about to be kept is read back and compared first.
    """

    read_back = Graph()
    try:
        read_back.parse(data=turtle, format="turtle")
    except Exception:
        # rdflib raises several different error types for Turtle it cannot
        # read. Text that cannot be read does not say the same.
        return False
    return say_the_same(statements, read_back)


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


def pieces_of(graph: Graph) -> list[list[Triple]]:
    """Split a group of statements into pieces that share no nameless node.

    A piece is nearly always one unit. But two units can lead to the same
    nameless node: two roles that are played by one nameless person, say.
    Looked at unit by unit, that is the same as two roles played by two
    persons of whom the same is said, and yet it says something else. So
    units that share a nameless node make one piece together, and a piece is
    only ever compared whole.

    Each piece is returned as a list of statements.
    """

    pieces = []
    placed: set[Triple] = set()  # the statements that are in a piece already
    for triple in graph:
        if triple not in placed:
            piece = _joined_to(graph, triple)
            placed.update(piece)
            pieces.append(piece)
    return pieces


def _joined_to(graph: Graph, start: Triple) -> list[Triple]:
    """Return ``start`` with every statement it hangs together with.

    Two statements hang together if the same nameless node is at an end of
    both; and what hangs together with one of them hangs together with the
    other. A statement between named things, or values, is on its own.
    """

    found: list[Triple] = []
    seen: set[Triple] = set()
    to_visit = [start]
    while to_visit:
        triple = to_visit.pop()
        if triple in seen:
            continue
        seen.add(triple)
        found.append(triple)
        for end in (triple[0], triple[2]):
            if isinstance(end, BNode):
                to_visit.extend(graph.triples((end, None, None)))  # what it says
                to_visit.extend(graph.triples((None, None, end)))  # what points at it
    return found


def has_piece(graph: Graph, piece: list[Triple]) -> bool:
    """Return True if ``graph`` contains a piece that says the same as ``piece``."""

    # A statement about a named thing tells where in the graph to look.
    about_named_things = [triple for triple in piece if not isinstance(triple[0], BNode)]

    if about_named_things:
        subject, predicate, value = about_named_things[0]
        if not isinstance(value, BNode):
            # A plain statement, which is a piece on its own: it can be
            # looked up as it is.
            return (subject, predicate, value) in graph

        # The piece hangs from a named thing. Look at every piece of the
        # graph that hangs from the same thing by the same relation.
        starts = [
            candidate
            for candidate in graph.triples((subject, predicate, None))
            if isinstance(candidate[2], BNode)
        ]
    else:
        # The piece hangs from nothing. Look at every piece of the graph
        # that holds the top of a formula that hangs from nothing; one
        # statement about that top is enough to find the piece.
        starts = [
            next(graph.triples((top_node, None, None))) for top_node in free_standing_nodes(graph)
        ]

    wanted = as_graph(piece)
    for start in starts:
        found = _joined_to(graph, start)
        if len(found) == len(piece) and say_the_same(wanted, as_graph(found)):
            return True
    return False


def difference(old: Graph, new: Graph) -> tuple[Graph, Graph]:
    """Compare two groups of statements, piece by piece.

    A piece is a unit, or several units that share a nameless node (see
    ``pieces_of``).

    Returns:
        Two graphs: the pieces that only ``old`` has (what was taken out),
        and the pieces that only ``new`` has (what was put in). A piece that
        both have, even if written differently, is in neither.
    """

    only_old = Graph()
    for piece in pieces_of(old):
        if not has_piece(new, piece):
            for triple in piece:
                only_old.add(triple)

    only_new = Graph()
    for piece in pieces_of(new):
        if not has_piece(old, piece):
            for triple in piece:
                only_new.add(triple)

    return only_old, only_new
