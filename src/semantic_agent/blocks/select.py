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
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rdflib import BNode, Graph, URIRef
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.parserutils import CompValue
from rdflib.term import Node

from semantic_agent.blocks.model import BlockError, Selector
from semantic_agent.ontology.formats import detect_format
from semantic_agent.ontology.formulas import (
    formula_triples,
    has_unit,
    owner_of,
    text_to_term,
    units_of,
)

# The lines of a Turtle file that declare prefixes. A span of lines can only
# be read if we put these in front of it. `re.IGNORECASE` accepts "PREFIX" too.
_TURTLE_PREFIX_LINE = re.compile(r"^\s*@?(prefix|base)\b", re.IGNORECASE)

# The word SERVICE on its own, in capitals or not. Only asked for when a
# query cannot be parsed: see `uses_service`.
_SERVICE_WORD = re.compile(r"\bSERVICE\b", re.IGNORECASE)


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
    relative to the project folder.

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
    if selector.kind == "written":
        msg = (
            "a written block has no recipe, so it cannot be fetched again; "
            "its content only changes when it is revised"
        )
        raise BlockError(msg)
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
    """Pick the statements elsewhere that refer to one named thing."""

    picked = mentions_of(graph, iri)
    if len(picked) == 0:
        msg = f"nothing in the ontology refers to <{iri}>"
        raise BlockError(msg)
    return Selection(form="statements", statements=picked, editable=True)


def mentions_of(graph: Graph, iri: str) -> Graph:
    """Return the statements elsewhere that refer to one named thing.

    "Elsewhere" means: statements that are not part of the thing's own
    description (those belong to its "entity" block). A statement refers to
    the thing if the thing is its object, as in "Novel is a kind of Book",
    or its relation, as in "anna writes emma" for the property "writes".

    The result is empty if nothing refers to the thing.
    """

    thing = URIRef(iri)
    picked = Graph()

    # Every statement that has the thing as its object or as its relation.
    referring = [*graph.triples((None, None, thing)), *graph.triples((None, thing, None))]

    for subject, predicate, value in referring:
        if subject == thing:
            continue  # the thing pointing at itself: part of its own description

        if not isinstance(subject, BNode):
            # A statement about another named thing, such as "ChickenTopping
            # is a kind of MeatTopping". If it carries a formula, that comes too.
            picked.add((subject, predicate, value))
            _add_formula(graph, value, picked)
            continue

        # The thing is mentioned inside a formula. Half a formula means
        # nothing, so we pick the whole statement that carries the formula.
        # `owner_of` walks up from the nameless node to find that statement.
        top_node, link = owner_of(graph, subject)
        if link is not None and link[0] == thing:
            continue  # the formula belongs to the thing itself
        if link is not None:
            picked.add(link)
        _add_formula(graph, top_node, picked)

    return picked


def _select_statement(graph: Graph, selector: Selector) -> Selection:
    """Pick one plain statement, if the ontology contains it."""

    if selector.statement is None:
        msg = "a 'statement' recipe needs a subject, a predicate and an object"
        raise BlockError(msg)
    subject_text, predicate_text, object_text = selector.statement

    # The object is either an IRI, or a value written the Turtle way, such as
    # "Margherita"@en. A value starts with a quote; `from_n3` reads it.
    try:
        value = text_to_term(object_text)
    except ValueError as error:
        raise BlockError(str(error)) from error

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
            # against, here the file's own. (A file that says its base does
            # not use it. An ontology file that does not is refused when
            # it is loaded, see `load_graph`.)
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

    # A SERVICE pattern in a query makes rdflib send part of the query to
    # another server on the internet. Blocks are about one local ontology,
    # so we refuse it.
    if uses_service(query):
        msg = "a block query may not use SERVICE: blocks are taken from the local ontology only"
        raise BlockError(msg)

    try:
        result = graph.query(query)
        # rdflib works the rows of a SELECT out only when they are read, so
        # a query can still fail at that moment. Reading them here keeps
        # that failure inside the `try`.
        rows = list(result) if result.type == "SELECT" else []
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
        if not rows:
            msg = "the query returned no rows"
            raise BlockError(msg)

        # Build a table: one line of column names, then one line per row,
        # with the columns separated by tabs. IRIs are shortened with the
        # ontology's prefixes (`n3` does that), empty cells stay empty.
        names = [str(variable) for variable in (result.vars or [])]
        row_lines = []
        for row in rows:
            cells = []
            for value in row:  # type: ignore[union-attr]  # a SELECT row is a sequence
                if value is None:
                    cells.append("")
                elif isinstance(value, BNode):
                    # A nameless node gets a new internal name every time a
                    # file is read. Showing that name would make the same
                    # content look different each time, so we show "[]",
                    # which is how Turtle writes a node without a name.
                    cells.append("[]")
                else:
                    cells.append(value.n3(graph.namespace_manager))
            row_lines.append("\t".join(cells))

        # A query that does not say in which order it wants its rows gets
        # them from rdflib in an order that can change from one run of the
        # program to the next. The version of a block is the fingerprint of
        # its text, so the same rows must always give the same text: we put
        # them in an order of our own, sorted as text. A query with an
        # ORDER BY of its own keeps the order it asked for.
        if not _has_order_by(query):
            row_lines.sort()
        return Selection(form="table", text="\n".join(["\t".join(names), *row_lines]))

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
# Helpers
# ---------------------------------------------------------------------------


def _add_formula(graph: Graph, start: Node, target: Graph) -> None:
    """Copy the formula that starts at ``start`` (if it is one) into ``target``."""

    for triple in formula_triples(graph, start):
        target.add(triple)


def _is_part_of(picked: Graph, ontology: Graph) -> bool:
    """Check that every picked statement really is in the ontology, formulas whole.

    Statements between named things can be looked up directly. Formulas
    cannot: a nameless node gets a new internal name every time a file is
    read, so the same formula never looks identical twice. We therefore
    split the picked statements into units (a plain statement, or a formula
    with the statement that carries it) and ask for each unit whether the
    ontology has one that says the same. ``units_of`` and ``has_unit`` in
    ``ontology/formulas.py`` do the work.
    """

    units = units_of(picked)

    # Every picked statement must belong to a unit. Statements that do not
    # are a ring of nameless nodes that only point at each other, or part
    # of a formula whose top is missing; neither can be looked up.
    covered = {triple for unit in units for triple in unit}
    if len(covered) != len(picked):
        return False

    return all(has_unit(ontology, unit) for unit in units)


def uses_service(query: str) -> bool:
    """Say whether a SPARQL query holds a SERVICE pattern.

    A SERVICE pattern sends part of a query, and so part of the data, to
    another server. Blocks and the memory (``memory/query.py``) both refuse
    it, and both ask here.

    The query is parsed first, so that only a real SERVICE pattern counts,
    however deep inside the query it is. The word itself is free to use: a
    class ``ex:Service``, a property ``ex:service`` and the text "customer
    service" are data.

    A text that rdflib cannot parse cannot be looked at in this way. Such a
    query is never run, so what is left to settle is only what its writer
    is told, and there the word decides, as it did for every query before:
    with the word in it, the answer is True. The reason is that rdflib
    fails on some queries that are good SPARQL and do use SERVICE, namely
    those with a "#" before it on the same line, as in
    ``PREFIX owl: <http://www.w3.org/2002/07/owl#> SELECT ... SERVICE ...``.
    Their writer should hear that SERVICE is refused, not that the query
    could not be read.
    """

    try:
        parsed = parseQuery(query)
    except Exception:
        # rdflib raises many different error types for a bad query.
        return _SERVICE_WORD.search(query) is not None
    return _holds_service(parsed)


def _has_order_by(query: str) -> bool:
    """Say whether a SELECT query puts its rows in an order itself, with ORDER BY.

    ``query`` is a query that rdflib has run, so it can be parsed.
    """

    # A parsed query has two parts: the prefix declarations, and the query
    # itself, where rdflib keeps an ORDER BY clause under "orderby". An
    # ORDER BY further inside, in a sub-query, is not looked for: it does
    # not order the rows of the whole result.
    _declarations, the_query = parseQuery(query)
    return "orderby" in the_query


def _holds_service(piece: object) -> bool:
    """Look for a SERVICE pattern in one piece of a parsed query, and in all it holds."""

    # rdflib's parser names every construct it recognises, and keeps the
    # parts of the construct under it. A SERVICE pattern is called
    # "ServiceGraphPattern".
    if isinstance(piece, CompValue):
        if piece.name == "ServiceGraphPattern":
            return True
        return any(_holds_service(part) for part in piece.values())

    # A name, a variable, a value or a keyword: text, with nothing inside.
    if isinstance(piece, str):
        return False

    # Several pieces in a row.
    if isinstance(piece, Iterable):
        return any(_holds_service(part) for part in piece)

    return False  # anything else, such as a number, holds nothing


def file_fingerprint(content: bytes) -> str:
    """Return the fingerprint (SHA-256) of a file's contents."""

    return hashlib.sha256(content).hexdigest()
