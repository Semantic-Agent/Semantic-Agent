"""Subclass statements an ontology may lack: candidates by words, and what judgments make of them.

An ontology often names a narrower class by adding a word to the name of a
broader one: ``Early Bronze age`` and ``Bronze age``, ``Co_author`` and
``Author``. Where it does so and states no subclass relation between the
two, a statement may be missing. Two parts:

1. **The candidates** (``candidate_pairs``), found with no model. The class
   A may be a subclass of the class B where

   * every word of a name or label of B is among the words of a name or
     label of A, and that name of A has more words; and
   * the ontology does not settle the pair already: neither is above the
     other, and the two are not declared equivalent or disjoint
     (``stated`` in ``subsumption.py``).

   The words are those of the word index (``index.py``). A pair is listed
   once, also if each of the two has a name that holds the other's.

2. **The statements** (``statements_from``), made of what a model answered
   about the candidates (``judge_subsumption`` in ``subsumption.py``):

   * "subclass" and "superclass", where the model is sure, are a subclass
     statement each, the second in the other direction;
   * a statement that follows from the others is left out: of ``Early
     Bronze age I`` below ``Early Bronze age`` and below ``Bronze age``,
     the second follows once ``Early Bronze age`` is below ``Bronze age``.
     Only the statement to the nearest superclass stays;
   * "equivalent", and every answer the model is not sure of, become no
     statement. They are handed back apart, to be named.

A statement is written in the ontology's own vocabulary (``as_turtle``):
``skos:broader`` between two SKOS concepts, ``rdfs:subClassOf`` between
every other two classes.

**Nothing is proposed here, and no model is asked.** The tool
``propose_subsumptions`` (``tools/subsumption_tools.py``) puts the parts
together: candidates, a judgment for each, statements, one proposal for each.

This file is not read when the package ``ontology`` is: it needs
``subsumption.py``, which needs ``agents/judge.py``, which reads that
package in turn. Whoever uses it imports it by its full name.

Example::

    hierarchy = hierarchy_of(ontology)
    pairs = candidate_pairs(ontology, "periods", hierarchy)
    # [(early_bronze_age, bronze_age), ...]

    judged = judge_subsumption(pairs, ontology, hierarchy, provider, ...)
    found = statements_from(judged, hierarchy)
    for statement in found.statements:
        print(as_turtle(graph, statement))
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from rdflib import OWL, RDF, RDFS, SKOS, URIRef

from semantic_agent.debug import level_for
from semantic_agent.ontology.index import word_index_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import short_name
from semantic_agent.ontology.subsumption import stated

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from rdflib import Graph

    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.hierarchy import Hierarchy
    from semantic_agent.ontology.subsumption import Subsumed

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The types by which a file declares a class. (A SKOS concept is read as a
# class too, see loader.py, and is told apart here: its hierarchy is
# written with skos:broader.)
_DECLARES_A_CLASS = (OWL.Class, RDFS.Class, OWL.DeprecatedClass)


# ---------------------------------------------------------------------------
# 1. The candidates, by words
# ---------------------------------------------------------------------------


def candidate_pairs(
    ontology: Ontology,
    name: str,
    hierarchy: Hierarchy,
    within: frozenset[str] | None = None,
) -> list[tuple[str, str]]:
    """Find the pairs of classes in which the first may be a subclass of the second.

    ``name`` is what the project calls the ontology. With ``within``, the
    IRIs of a part of the ontology, only pairs with both classes in that
    part are found. Each pair is two IRIs. In order of the first class's
    name, then of the second's.
    """

    started = monotonic()
    index = word_index_of(ontology, name)

    def is_looked_at(iri: str) -> bool:
        return iri in ontology.classes and (within is None or iri in within)

    found: set[tuple[str, str]] = set()
    for first in sorted(ontology.classes, key=_by_name):
        indexed = index.things.get(first)
        if indexed is None or not is_looked_at(first):
            continue  # (a name of signs only has no words, and is not in the index)
        for words in indexed.texts:
            # Every name or label that shares a word with this one; of
            # those, the ones whose words are all among these, with fewer.
            # (`<` between two sets: a part of it, and not the whole.)
            sharing = {text for word in words for text in index.texts_with[word]}
            for second, fewer_words in sharing:
                if second == first or not fewer_words < words or not is_looked_at(second):
                    continue
                # A pair is listed once: not again the other way round.
                if (second, first) in found:
                    continue
                # What the ontology settles is no candidate.
                if stated(ontology, hierarchy, first, second) is None:
                    found.add((first, second))

    pairs = sorted(found, key=lambda pair: (_by_name(pair[0]), _by_name(pair[1])))

    # A step that only reads: a detail, unless it was slow.
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "subsumption candidates in '%s': %d pair(s) by their words, among %s (%.2f s)",
        name,
        len(pairs),
        "all its classes" if within is None else "the classes of the part",
        seconds,
    )
    return pairs


def _by_name(iri: str) -> tuple[str, str]:
    """The order of two things in a list: by name, and by IRI where two names are the same."""

    return short_name(iri), iri


def candidates_as_text(
    pairs: Sequence[tuple[str, str]], ontology: Ontology, name: str, part: str = ""
) -> str:
    """Write the candidate pairs: a line of counts, then one line for each first class.

    ``name`` is what the project calls the ontology, and ``part`` names the
    part that was looked at, in words; "" for the whole.

    Example::

        periods: 3 pairs in which the first class may be a subclass of the second, by their words
        class Early Bronze age: Bronze age
        class Early Bronze age I: Bronze age, Early Bronze age
    """

    where = f"{name} ({part})" if part else name
    if not pairs:
        return (
            f"{where}: no pair of classes in which the first may be a subclass of the "
            "second, by their words"
        )

    count = "1 pair" if len(pairs) == 1 else f"{len(pairs)} pairs"
    lines = [
        f"{where}: {count} in which the first class may be a subclass of the second, by their words"
    ]
    # The second classes of each first class, on one line.
    seconds_of: dict[str, list[str]] = {}
    for first, second in pairs:
        seconds_of.setdefault(first, []).append(second)
    for first, seconds in seconds_of.items():
        names = ", ".join(name_in(ontology, second) for second in seconds)
        lines.append(f"class {name_in(ontology, first)}: {names}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. The statements, from what a model answered
# ---------------------------------------------------------------------------


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class Statement:
    """One subclass statement that a judgment gives."""

    subclass: str  # the IRI of the class below
    superclass: str  # the IRI of the class above
    answer: Subsumed  # the answer it rests on


@dataclass(frozen=True)
class Statements:
    """What the answers about some pairs come to."""

    # The statements to propose, in the order of the answers, each once.
    statements: tuple[Statement, ...]

    # Statements the model is sure of that follow from the others, and are left out.
    following: tuple[Statement, ...]

    # The answers that give no statement and are named to whoever asked:
    # "equivalent" where the model is sure, and every answer it is not sure of.
    equivalent: tuple[Subsumed, ...]
    not_sure: tuple[Subsumed, ...]

    # How many pairs the model is sure are neither.
    neither: int


def statements_from(answered: Sequence[Subsumed], hierarchy: Hierarchy) -> Statements:
    """Turn the answers about some pairs into the subclass statements to propose.

    ``hierarchy`` is that of the ontology as it is: a statement also follows
    from the others through what the ontology states already.
    """

    sure: list[Statement] = []
    equivalent: list[Subsumed] = []
    not_sure: list[Subsumed] = []
    neither = 0
    seen: set[tuple[str, str]] = set()
    for answer in answered:
        if not answer.sure:
            not_sure.append(answer)
        elif answer.relation == "equivalent":
            equivalent.append(answer)
        elif answer.relation == "neither":
            neither += 1
        else:
            # "superclass" is a subclass statement in the other direction.
            below, above = answer.first, answer.second
            if answer.relation == "superclass":
                below, above = above, below
            # Two answers can give the same statement: it is made once.
            if (below, above) not in seen:
                seen.add((below, above))
                sure.append(Statement(subclass=below, superclass=above, answer=answer))

    # Take out what follows from the others, one statement at a time: a
    # statement that was taken out no longer carries another. (So of a ring
    # of statements, which a model that contradicts itself can give, not
    # every one is taken out.)
    kept = list(sure)
    following: list[Statement] = []
    for statement in sure:
        others = [one for one in kept if one is not statement]
        if _follows(statement, others, hierarchy):
            kept.remove(statement)
            following.append(statement)

    return Statements(
        statements=tuple(kept),
        following=tuple(following),
        equivalent=tuple(equivalent),
        not_sure=tuple(not_sure),
        neither=neither,
    )


def _follows(statement: Statement, others: Sequence[Statement], hierarchy: Hierarchy) -> bool:
    """Say whether ``statement`` follows from ``others`` and from what the ontology states.

    It does if its superclass is reached from its subclass step by step,
    each step a statement of ``others`` or a subclass statement of the
    ontology.
    """

    above_by_statement: dict[str, list[str]] = {}
    for one in others:
        above_by_statement.setdefault(one.subclass, []).append(one.superclass)

    # Level by level upwards from the subclass, each class once.
    seen = {statement.subclass}
    level = [statement.subclass]
    while level:
        further: list[str] = []
        for iri in level:
            for above in (*hierarchy.parents_of(iri), *above_by_statement.get(iri, ())):
                if above == statement.superclass:
                    return True
                if above not in seen:
                    seen.add(above)
                    further.append(above)
        level = further
    return False


def as_triple(graph: Graph, statement: Statement) -> tuple[URIRef, URIRef, URIRef]:
    """Return the statement as it is written into this ontology: its three parts.

    ``graph`` holds the ontology's statements. Between two SKOS concepts the
    hierarchy is written with ``skos:broader``; between every other two
    classes with ``rdfs:subClassOf``, also where one of the two is a
    concept, or a thing is declared a concept and a class.
    """

    below = URIRef(statement.subclass)
    above = URIRef(statement.superclass)
    if _is_a_concept_only(graph, below) and _is_a_concept_only(graph, above):
        return below, SKOS.broader, above
    return below, RDFS.subClassOf, above


def _is_a_concept_only(graph: Graph, thing: URIRef) -> bool:
    """Say whether the file declares ``thing`` a SKOS concept, and not a class as well."""

    if (thing, RDF.type, SKOS.Concept) not in graph:
        return False
    return not any((thing, RDF.type, sort) in graph for sort in _DECLARES_A_CLASS)


def as_turtle(graph: Graph, statement: Statement) -> str:
    """Write the statement as one line of Turtle, with full IRIs: ``<A> <...#broader> <B> .``."""

    # (`n3()` writes an IRI between angle brackets, with its signs escaped.)
    below, relation, above = as_triple(graph, statement)
    return f"{below.n3()} {relation.n3()} {above.n3()} ."
