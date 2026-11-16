"""Carry out a recipe: pick the statements of a block out of an ontology.

``select`` takes the ontology (as an rdflib graph of statements) and a
``Selector`` and returns a ``Selection``: the statements that the recipe
picks, or, for some recipes, plain text or a table.

There is one function for each kind of recipe:

* ``_select_entity``     everything about one named thing
* ``_select_mentions``   the statements elsewhere that refer to it
* ``_select_statement``  one plain statement
* ``_select_lines``      the statements written in a span of lines of a file
* ``_select_query``      the result of a SPARQL query

A word used throughout: a *formula* is a group of statements that hang off a
nameless node (rdflib calls it a blank node, ``BNode``), such as the three
statements that together say "has some TomatoTopping". A block always takes
a formula whole.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic
from rdflib.term import Node
from rdflib.util import from_n3

from semantic_agent.blocks.model import BlockError, Selector
from semantic_agent.ontology.formats import detect_format

# One statement: (subject, predicate, object).
Triple = tuple[Node, Node, Node]

# The lines of a Turtle file that declare prefixes. A span of lines can only
# be read if we put these in front of it. `re.IGNORECASE` accepts "PREFIX" too.
_TURTLE_PREFIX_LINE = re.compile(r"^\s*@?(prefix|base)\b", re.IGNORECASE)

# The word SERVICE in a query makes rdflib send part of the query to another
# server on the internet. Blocks are about one local ontology, so we refuse it.
_SERVICE_KEYWORD = re.compile(r"\bSERVICE\b", re.IGNORECASE)


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Selection:
    """What a recipe picked.

    ``form`` says which of the two other fields is filled in:

    * "statements": ``statements`` holds the picked statements.
    * "text" or "table": ``text`` holds plain text.
    """

    form: str
    statements: Graph | None = None
    text: str = ""

    # True if the statements can be rewritten and put back: they all really
    # are in the ontology, and no formula is cut in half.
    editable: bool = False


def select(graph: Graph, selector: Selector, workspace_root: Path) -> Selection:
    """Carry out ``selector`` on the ontology ``graph``.

    ``workspace_root`` is needed for "lines" recipes, whose file path is
    relative to the workspace folder.

    Raises:
        BlockError: if the recipe cannot be carried out, or picks nothing.
    """

    if selector.kind == "entity":
        return _select_entity(graph, selector.iri)
    if selector.kind == "mentions":
        return _select_mentions(graph, selector.iri)
    if selector.kind == "statement":
        return _select_statement(graph, selector)
    if selector.kind == "lines":
        return _select_lines(graph, selector, workspace_root)
    if selector.kind == "query":
        return _select_query(graph, selector.query)
    return _select_union(graph, selector, workspace_root)


# ---------------------------------------------------------------------------
# One function per kind of recipe
# ---------------------------------------------------------------------------


def _select_entity(graph: Graph, iri: str) -> Selection:
    """Pick everything the ontology says about one named thing.

    That is every statement with the thing as subject, and, where such a
    statement points to a formula, the whole formula.
    """

    thing = URIRef(iri)
    picked = Graph()
    for triple in graph.triples((thing, None, None)):
        picked.add(triple)
        _add_formula(graph, triple[2], picked)

    if len(picked) == 0:
        msg = f"the ontology says nothing about <{iri}>"
        raise BlockError(msg)
    return Selection(form="statements", statements=picked, editable=True)


def _select_mentions(graph: Graph, iri: str) -> Selection:
    """Pick the statements elsewhere that refer to one named thing.

    "Elsewhere" means: statements that are not part of the thing's own
    description (those belong to its "entity" block).
    """

    thing = URIRef(iri)
    picked = Graph()

    # Look at every statement that has the thing as its object.
    for subject, predicate, _ in graph.triples((None, None, thing)):
        if subject == thing:
            continue  # the thing pointing at itself: part of its own description

        if not isinstance(subject, BNode):
            # A plain statement from another named thing, such as
            # "ChickenTopping is a kind of MeatTopping".
            picked.add((subject, predicate, thing))
            continue

        # The thing is mentioned inside a formula. Half a formula means
        # nothing, so we pick the whole statement that carries the formula.
        # `_owner_of` walks up from the nameless node to find that statement.
        top_node, link = _owner_of(graph, subject)
        if link is not None and link[0] == thing:
            continue  # the formula belongs to the thing itself
        if link is not None:
            picked.add(link)
        _add_formula(graph, top_node, picked)

    if len(picked) == 0:
        msg = f"nothing in the ontology refers to <{iri}>"
        raise BlockError(msg)
    return Selection(form="statements", statements=picked, editable=True)


def _select_statement(graph: Graph, selector: Selector) -> Selection:
    """Pick one plain statement, if the ontology contains it."""

    if selector.statement is None:
        msg = "a 'statement' recipe needs a subject, a predicate and an object"
        raise BlockError(msg)
    subject_text, predicate_text, object_text = selector.statement

    # The object is either an IRI, or a value written the Turtle way, such as
    # "Margherita"@en. A value starts with a quote; `from_n3` reads it.
    value: Node
    if object_text.startswith('"'):
        parsed = from_n3(object_text)
        if not isinstance(parsed, Literal):
            msg = f"not a valid value: {object_text}"
            raise BlockError(msg)
        value = parsed
    else:
        value = URIRef(object_text)

    triple = (URIRef(subject_text), URIRef(predicate_text), value)
    if triple not in graph:
        msg = f"the ontology does not contain {selector.describe()}"
        raise BlockError(msg)

    picked = Graph()
    picked.add(triple)
    return Selection(form="statements", statements=picked, editable=True)


def _select_lines(graph: Graph, selector: Selector, workspace_root: Path) -> Selection:
    """Pick the statements written in a span of lines of a file.

    If the span can be read as statements, the result is statements.
    Otherwise (the span cuts a statement in half, or the file is in a format
    that cannot be read in parts) the result is the plain text of the lines.
    """

    path = workspace_root / selector.file
    try:
        content = path.read_bytes()
    except OSError as error:
        msg = f"cannot read {path}: {error.strerror or error}"
        raise BlockError(msg) from error

    # Line numbers only mean something for one exact version of the file.
    if selector.file_fingerprint and file_fingerprint(content) != selector.file_fingerprint:
        msg = (
            f"{selector.file} has changed since this block was taken, "
            "so its line numbers no longer point at the same text"
        )
        raise BlockError(msg)

    lines = content.decode("utf-8", errors="replace").splitlines()
    if not 1 <= selector.first_line <= selector.last_line <= len(lines):
        msg = (
            f"lines {selector.first_line} to {selector.last_line} are not in "
            f"{selector.file}, which has {len(lines)} lines"
        )
        raise BlockError(msg)

    # Lines are counted from 1, Python lists from 0, hence the "- 1".
    span = "\n".join(lines[selector.first_line - 1 : selector.last_line])

    # Try to read the span as statements. A span on its own is not a complete
    # file, so we first wrap it in what a complete file of that format needs.
    file_format = detect_format(path, content)
    complete_file = None
    rdflib_format = ""
    if file_format == "turtle":
        # Turtle: the prefix declarations of the file, then the span.
        prefix_lines = [line for line in lines if _TURTLE_PREFIX_LINE.match(line)]
        complete_file = "\n".join(prefix_lines) + "\n" + span
        rdflib_format = "turtle"
    elif file_format == "rdfxml":
        # RDF/XML: everything up to and including the opening <rdf:RDF ...>
        # tag (it holds the namespace declarations), the span, the closing tag.
        text = "\n".join(lines)
        tag_start = text.find("<rdf:RDF")
        tag_end = text.find(">", tag_start)
        if tag_start != -1 and tag_end != -1:
            complete_file = text[: tag_end + 1] + "\n" + span + "\n</rdf:RDF>"
        rdflib_format = "xml"

    picked = Graph()
    if complete_file is not None:
        try:
            # `publicID` is the address that relative IRIs are resolved
            # against; using the file's own address matches the full load.
            picked.parse(
                data=complete_file, format=rdflib_format, publicID=path.absolute().as_uri()
            )
        except Exception:
            # The span is not a whole number of statements. That is not an
            # error: the block is then plain text.
            picked = Graph()

    if len(picked) == 0:
        return Selection(form="text", text=span)
    return Selection(form="statements", statements=picked, editable=_is_part_of(picked, graph))


def _select_query(graph: Graph, query: str) -> Selection:
    """Pick the result of a SPARQL query.

    A CONSTRUCT or DESCRIBE query gives statements. A SELECT query gives a
    table, which can be read but not rewritten.
    """

    if _SERVICE_KEYWORD.search(query):
        msg = "a block query may not use SERVICE: blocks are taken from the local ontology only"
        raise BlockError(msg)

    try:
        result = graph.query(query)
    except Exception as error:
        # rdflib raises many different error types for a bad query.
        msg = f"the query could not be run: {error}"
        raise BlockError(msg) from error

    if result.type in ("CONSTRUCT", "DESCRIBE"):
        picked = Graph()
        if result.graph is not None:
            for triple in result.graph:
                picked.add(triple)
        if len(picked) == 0:
            msg = "the query returned no statements"
            raise BlockError(msg)
        return Selection(form="statements", statements=picked, editable=_is_part_of(picked, graph))

    if result.type == "SELECT":
        # Build a table: one line of column names, then one line per row,
        # with the columns separated by tabs. IRIs are shortened with the
        # ontology's prefixes (`n3` does that), empty cells stay empty.
        names = [str(variable) for variable in (result.vars or [])]
        table_lines = ["\t".join(names)]
        for row in result:
            cells = []
            for value in row:  # type: ignore[union-attr]  # a SELECT row is a sequence
                cells.append("" if value is None else value.n3(graph.namespace_manager))
            table_lines.append("\t".join(cells))
        return Selection(form="table", text="\n".join(table_lines))

    msg = "an ASK query answers yes or no; it does not give a block"
    raise BlockError(msg)


def _select_union(graph: Graph, selector: Selector, workspace_root: Path) -> Selection:
    """Join the statements picked by several recipes."""

    if not selector.parts:
        msg = "a 'union' recipe needs at least one part"
        raise BlockError(msg)

    picked = Graph()
    editable = True
    for part in selector.parts:
        selection = select(graph, part, workspace_root)
        if selection.statements is None:
            msg = (
                "only blocks of statements can be combined, "
                f"and this part is not: {part.describe()}"
            )
            raise BlockError(msg)
        for triple in selection.statements:
            picked.add(triple)
        # The combination can be rewritten only if every part can.
        editable = editable and selection.editable
    return Selection(form="statements", statements=picked, editable=editable)


# ---------------------------------------------------------------------------
# Helpers for formulas
# ---------------------------------------------------------------------------


def _formula_triples(graph: Graph, start: Node) -> list[Triple]:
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


def _add_formula(graph: Graph, start: Node, target: Graph) -> None:
    """Copy the formula that starts at ``start`` (if it is one) into ``target``."""

    for triple in _formula_triples(graph, start):
        target.add(triple)


def _owner_of(graph: Graph, node: BNode) -> tuple[BNode, Triple | None]:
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


def _is_part_of(picked: Graph, ontology: Graph) -> bool:
    """Check that every picked statement really is in the ontology, formulas whole.

    Statements between named things can be looked up directly. Formulas
    cannot: a nameless node gets a new internal name every time a file is
    read, so the same formula never looks identical twice. We compare
    formulas by what they say instead: the picked formula must say exactly
    the same as a formula hanging from the same thing in the ontology.
    (``isomorphic`` is rdflib's test for "these say the same, apart from the
    internal names of nameless nodes".)
    """

    for subject, predicate, value in picked:
        if isinstance(subject, BNode):
            # Part of a formula; it is checked together with the statement
            # that carries the formula.
            continue

        if not isinstance(value, BNode):
            # A plain statement: it must be in the ontology as it is.
            if (subject, predicate, value) not in ontology:
                return False
            continue

        # A statement that carries a formula. Look for a formula in the
        # ontology, hanging from the same subject by the same predicate,
        # that says the same.
        wanted = _as_graph(_formula_triples(picked, value))
        found = False
        for candidate in ontology.objects(subject, predicate):
            if not isinstance(candidate, BNode):
                continue  # a named thing, not a formula
            if isomorphic(wanted, _as_graph(_formula_triples(ontology, candidate))):
                found = True
                break
        if not found:
            return False

    # A formula that hangs from nothing (for example a group of disjoint
    # classes) has no named thing to look it up by. We do not try to match
    # those, and say "not part of the ontology" to stay on the safe side.
    for subject in set(picked.subjects()):
        if isinstance(subject, BNode) and next(picked.subjects(None, subject), None) is None:
            return False

    return True


def _as_graph(triples: list[Triple]) -> Graph:
    """Put a list of statements into a graph of their own."""

    result = Graph()
    for triple in triples:
        result.add(triple)
    return result


def file_fingerprint(content: bytes) -> str:
    """Return the fingerprint (SHA-256) of a file's contents."""

    return hashlib.sha256(content).hexdigest()
