"""Removed statements: taking things out of an ontology without editing its file.

The original ontology file is never modified. To delete something, we write
down *what* is deleted in a second file, the removed list, which the
workspace keeps for the ontology::

    pizza.owl                                      the original; never modified
    .semantic-space/ontologies/pizza/removed.json  what has been taken out of it

Every time the ontology is loaded, the removed list is applied to the
statements read from the original file (see ``load_graph`` in ``graph.py``).
The result is the same as if the statements had been deleted from the file,
but the file is untouched, and deleting the removed list undoes everything.

What an entry looks like
------------------------
An entry must mean the same thing every time the ontology is loaded. So it
does not say "the third restriction of Margherita" or "lines 480 to 512".
It says exactly which statements go, in one of three ways (``Removal.kind``):

"statement"
    One plain statement between named things or values::

        {"kind": "statement",
         "subject": "http://example.org/lib#Novel",
         "predicate": "http://www.w3.org/2000/01/rdf-schema#subClassOf",
         "object": "http://example.org/lib#Book"}

"formula"
    One formula (see ``formulas.py``) together with the statement that
    carries it. A formula sits on a nameless node, which has no stable
    name, so the entry stores what the formula *says* (``content``, written
    as N-Triples) and the named thing it hangs from. When the list is
    applied, the formula in the ontology that says the same is removed.
    ``subject`` and ``predicate`` are empty for a formula that hangs from
    nothing, such as a group of disjoint classes.

    Two things can share a formula, or a part of one: two classes that are
    subclasses of one and the same nameless restriction. Then only the
    statement that carries the formula is removed, and the shared part
    stays for the other thing (see ``_remove_what_nothing_else_uses``).

"member"
    Take one named thing out of every free-standing group it is a member
    of, such as "A, B and C are all disjoint". The rest of the group stays,
    and a member that is itself a formula stays whole. If fewer than two
    members are left, the group says nothing any more and is removed whole.

The removed list only ever applies to the original file. Statements that
were added through the overlay are deleted from the overlay directly.
"""

import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from rdflib import OWL, RDF, BNode, Graph, URIRef
from rdflib.collection import Collection
from rdflib.term import Node

from semantic_agent.debug import DETAIL
from semantic_agent.ontology.formats import OntologyError, read_text_file, write_safely
from semantic_agent.ontology.formulas import (
    Triple,
    as_graph,
    formula_triples,
    free_standing_nodes,
    say_the_same,
    term_to_text,
    text_to_term,
    units_of,
)
from semantic_agent.settings import describe_problems

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The predicates that hold the member list of a free-standing group.
# OWL 2 uses owl:members; OWL 1 used owl:distinctMembers for "all different".
_MEMBER_LIST_PREDICATES = (OWL.members, OWL.distinctMembers)


class Removal(BaseModel):
    """One entry of the removed list. See the top of this file for the three kinds."""

    # Read-only, and an unknown field is an error (so a typing mistake in a
    # hand-edited file is noticed).
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["statement", "formula", "member"]

    # statement: all three. formula: the thing the formula hangs from and the
    # relation; both empty for a formula that hangs from nothing.
    subject: str = ""
    predicate: str = ""
    # statement: an IRI, or a value written the Turtle way, e.g. "Person"@en.
    object: str = ""

    # formula: what the formula says, as N-Triples, including the statement
    # that carries it (if there is one).
    content: str = ""

    # member: the IRI of the thing to take out of free-standing groups.
    member: str = ""

    # Why this entry exists: the id of the proposal that caused it. Empty for
    # entries written by hand.
    proposal: str = ""


class _RemovedList(BaseModel):
    """The contents of a removed-list file: ``{"removals": [ ... ]}``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    removals: tuple[Removal, ...] = ()


# ---------------------------------------------------------------------------
# Reading and writing the file
# ---------------------------------------------------------------------------


def read_removals(path: Path | None) -> list[Removal]:
    """Read a removed list. A missing file (or ``None``) means "nothing removed".

    Raises:
        OntologyError: if the file exists but is not a valid removed list.
    """

    if path is None:
        return []
    try:
        # A file that cannot be read, or is not UTF-8, is an OntologyError.
        text = read_text_file(path, OntologyError)
    except FileNotFoundError:
        return []
    return removals_in(text, path)


def removals_in(text: str, path: Path) -> list[Removal]:
    """Return the entries of a removed list whose file has been read already.

    ``text`` is what the file ``path`` holds. The file is not opened here:
    ``path`` is only named in an error message.

    Raises:
        OntologyError: if ``text`` is not a valid removed list.
    """

    try:
        # pydantic reads the JSON and checks every field.
        removals = list(_RemovedList.model_validate_json(text).removals)
    except ValidationError as error:
        msg = f"{path} is not a valid removed list:\n{describe_problems(error)}"
        raise OntologyError(msg) from error

    # pydantic has checked the name and the type of every field. What an
    # entry of each kind needs is checked here, entry by entry. The entries
    # are counted from 1, as a person counts them in the file.
    for number, removal in enumerate(removals, start=1):
        problem = problem_with_removal(removal)
        if problem is not None:
            msg = f"{path} is not a valid removed list: entry {number}: {problem}"
            raise OntologyError(msg)
    log.log(DETAIL, "read the removed list %s: %d entries", path, len(removals))
    return removals


def problem_with_removal(removal: Removal) -> str | None:
    """Check one entry that was read from a file. Return what is wrong with it, or None.

    A removed list may be edited by hand, and a file can be damaged. An
    entry of each kind needs its own fields (see the top of this file). An
    entry that lacks one would be read without complaint and match nothing;
    one whose text cannot be read would stop the program with an error of
    the rdflib library when the list is applied. Both are found here, when
    the entry is read, so that the message can name the file.

    The proposals keep the same entries, and check them with this function
    when a proposal file is read (see ``proposals/store.py``).
    """

    if removal.kind == "statement":
        if not removal.subject or not removal.predicate or not removal.object:
            return 'a "statement" entry needs a "subject", a "predicate" and an "object"'
        try:
            text_to_term(removal.object)
        except ValueError:
            # (An escape such as "\u12" that is cut short is reported as a
            # UnicodeDecodeError, which is a kind of ValueError.)
            return f'the "object" of this "statement" entry is not a value: {removal.object}'
        return None

    if removal.kind == "formula":
        # A formula hangs from a named thing by a relation, or from nothing.
        if bool(removal.subject) != bool(removal.predicate):
            return 'a "formula" entry needs a "subject" and a "predicate", or neither'
        stored = Graph()
        try:
            stored.parse(data=removal.content, format="nt")
        except Exception as error:
            # rdflib raises several different error types for text it cannot read.
            return f'the "content" of this "formula" entry is not N-Triples: {error}'
        if len(stored) == 0:
            return 'a "formula" entry needs a "content": the formula, as N-Triples'
        return None

    # member
    if not removal.member:
        return 'a "member" entry needs a "member": the IRI of the thing to take out'
    return None


def write_removals(path: Path, removals: list[Removal]) -> None:
    """Write a removed list to ``path``, replacing the file if it exists."""

    # indent=2 makes the file readable for people and for `git diff`.
    text = _RemovedList(removals=tuple(removals)).model_dump_json(indent=2) + "\n"
    write_safely(path, text.encode("utf-8"))
    log.debug("wrote the removed list %s: %d entries", path, len(removals))


# ---------------------------------------------------------------------------
# Applying the list to an ontology
# ---------------------------------------------------------------------------


def apply_removals(graph: Graph, removals: list[Removal]) -> list[Removal]:
    """Take the listed statements out of ``graph``.

    ``graph`` is changed in place.

    Returns:
        The entries that matched nothing. That is not an error: it happens
        when the original file was replaced by a newer one that no longer
        contains the statement. The caller may want to tell the user.
    """

    unmatched = []
    for removal in removals:
        if removal.kind == "statement":
            matched = _remove_statement(graph, removal)
        elif removal.kind == "formula":
            matched = _remove_formula(graph, removal)
        else:
            matched = _remove_member(graph, URIRef(removal.member))
        if not matched:
            unmatched.append(removal)
    return unmatched


def _remove_statement(graph: Graph, removal: Removal) -> bool:
    """Remove one plain statement. Returns False if the graph does not have it."""

    triple = (URIRef(removal.subject), URIRef(removal.predicate), text_to_term(removal.object))
    if triple not in graph:
        return False
    graph.remove(triple)
    return True


def _remove_formula(graph: Graph, removal: Removal) -> bool:
    """Remove the formula in the graph that says the same as the stored one."""

    # Read what the entry stored. `wanted` holds the formula, and, if the
    # formula hangs from a named thing, also the statement that carries it.
    wanted = Graph()
    wanted.parse(data=removal.content, format="nt")

    if removal.subject:
        # The formula hangs from a named thing. Look at every formula hanging
        # from the same thing by the same relation, and find the one that
        # says the same as the stored one.
        subject = URIRef(removal.subject)
        predicate = URIRef(removal.predicate)
        for candidate in list(graph.objects(subject, predicate)):
            if not isinstance(candidate, BNode):
                continue  # a named thing, not a formula
            found = [(subject, predicate, candidate), *formula_triples(graph, candidate)]
            if say_the_same(as_graph(found), wanted):
                _remove_what_nothing_else_uses(graph, found)
                return True
        return False

    # The formula hangs from nothing. Compare with every free-standing formula.
    for candidate in free_standing_nodes(graph):
        found = formula_triples(graph, candidate)
        if say_the_same(as_graph(found), wanted):
            _remove_what_nothing_else_uses(graph, found)
            return True
    return False


def _remove_what_nothing_else_uses(graph: Graph, found: list[Triple]) -> None:
    """Remove a formula from the graph, apart from the parts something else still uses.

    ``found`` is the formula's statements, with the statement that carries
    it if there is one. Usually all of them go.

    But a nameless node can be pointed at from two places: two classes can
    be subclasses of one and the same restriction, or two restrictions can
    share their inner part. If a statement that stays still points at a
    node of the formula, the statements about that node stay too, with
    everything they lead to. Without this the other class would be left
    pointing at a node that says nothing any more.
    """

    going = set(found)

    # The nameless nodes the formula makes statements about.
    nodes = {subject for subject, _predicate, _value in found if isinstance(subject, BNode)}

    staying: set[Triple] = set()
    for node in nodes:
        for pointing_at_it in graph.triples((None, None, node)):
            if pointing_at_it not in going:
                # Something outside the formula uses this node.
                staying.update(formula_triples(graph, node))

    for triple in found:
        if triple not in staying:
            graph.remove(triple)


def _remove_member(graph: Graph, member: URIRef) -> bool:
    """Take ``member`` out of every free-standing group that lists it.

    Returns False if no group lists it.
    """

    matched = False
    for group in free_standing_nodes(graph):
        for list_predicate in _MEMBER_LIST_PREDICATES:
            old_list = graph.value(group, list_predicate)
            if old_list is None:
                continue  # not a group, or it uses the other predicate

            # RDF writes a list as a chain of nodes. `Collection` lets us
            # read that chain like a Python list.
            members = list(Collection(graph, old_list))
            if member not in members:
                continue
            matched = True
            remaining = [each for each in members if each != member]

            if len(remaining) < 2:
                # "A is disjoint" on its own says nothing: drop the whole
                # group, with its list, and with a member that is a formula.
                _remove_what_nothing_else_uses(graph, formula_triples(graph, group))
                continue

            # Throw away the old chain of list nodes: the chain only. A
            # member that is itself a formula keeps all its statements, and
            # goes into the new chain like the others.
            _remove_chain(graph, old_list)
            graph.remove((group, list_predicate, old_list))

            # Build a new chain with the members that are left.
            new_list = BNode()
            Collection(graph, new_list, remaining)
            graph.add((group, list_predicate, new_list))
    return matched


def _remove_chain(graph: Graph, first_node: Node) -> None:
    """Remove the chain of nodes that an RDF list is written as, and not its members.

    Each node of the chain says two things: which its member is (rdf:first)
    and which node comes next (rdf:rest). Only these statements are removed.
    What a member says about itself, if it is a formula, is left alone.
    """

    list_node: Node | None = first_node
    while list_node is not None:
        next_node = graph.value(list_node, RDF.rest)
        graph.remove((list_node, RDF.first, None))
        graph.remove((list_node, RDF.rest, None))
        list_node = next_node


# ---------------------------------------------------------------------------
# Working out the entries for a set of statements
# ---------------------------------------------------------------------------


def removals_for(statements: Graph, *, proposal: str = "") -> list[Removal]:
    """Work out the removed-list entries that take ``statements`` out.

    ``statements`` is what is to be removed, for example the statements of a
    block. Formulas in it must be whole. The result has one "statement"
    entry for every plain statement and one "formula" entry for every
    formula. ``proposal`` is recorded in each entry.
    """

    removals = []

    # A unit is a plain statement, or a formula together with the statement
    # that carries it (see `units_of`). Each unit becomes one entry.
    for unit in units_of(statements):
        subject, predicate, value = unit[0]

        if isinstance(subject, BNode):
            # A formula that hangs from nothing, such as a group of disjoint classes.
            removals.append(
                Removal(kind="formula", content=_as_n_triples(as_graph(unit)), proposal=proposal)
            )
        elif isinstance(value, BNode):
            # A statement that carries a formula: one entry for both together.
            removals.append(
                Removal(
                    kind="formula",
                    subject=str(subject),
                    predicate=str(predicate),
                    content=_as_n_triples(as_graph(unit)),
                    proposal=proposal,
                )
            )
        else:
            removals.append(
                Removal(
                    kind="statement",
                    subject=str(subject),
                    predicate=str(predicate),
                    object=term_to_text(value),
                    proposal=proposal,
                )
            )

    # Sort, so that the entries come in a fixed order. For plain statements
    # the same statements then always give the same list. Not so for a
    # formula: its entry holds the made-up names of its nameless nodes,
    # which differ from one reading of a file to the next.
    removals.sort(
        key=lambda removal: (
            removal.kind,
            removal.subject,
            removal.predicate,
            removal.object,
            removal.content,
        )
    )
    return removals


def _as_n_triples(graph: Graph) -> str:
    """Write a small graph as N-Triples text, with its lines sorted.

    The text is the same each time for statements between named things. A
    nameless node is written with a made-up name, which differs from one
    reading of a file to the next; formulas are therefore compared by what
    they say, never by this text.
    """

    # rdflib writes one statement per line. Cut at the line end "\n" only.
    # `splitlines()` would also cut at other characters, such as U+2028,
    # which may stand inside a value: the two halves of such a line are not
    # N-Triples, and the entry could not be read back.
    lines = graph.serialize(format="nt").strip().split("\n")
    return "\n".join(sorted(lines)) + "\n"


def statements_of(removals: list[Removal]) -> Graph:
    """Return the statements that "statement" and "formula" entries name.

    This is the opposite of ``removals_for``, and is used to show a person
    what a list of entries takes out. "member" entries name no statements of
    their own (they shorten a group) and are skipped.
    """

    statements = Graph()
    for removal in removals:
        if removal.kind == "statement":
            statements.add(
                (URIRef(removal.subject), URIRef(removal.predicate), text_to_term(removal.object))
            )
        elif removal.kind == "formula":
            # Each call of `parse` gives the nameless nodes it reads new
            # internal names, so two formulas never get mixed up.
            statements.parse(data=removal.content, format="nt")
    return statements
