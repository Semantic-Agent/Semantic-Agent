"""Which class is a kind of which: the hierarchy an ontology states, with no reasoner.

Four questions about a class, each answered from the records:

* its **parents**: the classes it is directly a kind of;
* its **ancestors**: every class above it, the nearest first;
* its **children**: the classes that are directly a kind of it;
* its **descendants**: every class below it.

**What counts as "is a kind of".** No reasoner is used; two things the file
itself says are followed:

1. What it states between two named classes: ``A rdfs:subClassOf B``, and
   for a SKOS concept ``A skos:broader B``. These are the ``parents`` of a
   class record.
2. A class that is defined as "exactly B and something more"::

       CheesyPizza  equivalentTo  Pizza and (hasTopping some CheeseTopping)

   is a kind of Pizza: whatever is a CheesyPizza is a Pizza. This always
   holds, and large ontologies write most of their classes this way, with
   no ``subClassOf`` beside it. So every named class that stands in such an
   "and" is a parent too.
3. The same where the "and" is what the class is a subclass of::

       SpicyPizza  subClassOf  Pizza and (hasTopping some SpicyTopping)

   Whatever is a SpicyPizza is both, so it is a Pizza.

Not followed: a class that is merely *the same as* another named class
(``A equivalentTo B``). Each would be the other's parent, which is a ring
and says nothing about what lies above. And nothing that only a reasoner
finds.

A parent may be a class from outside the ontology, such as ``owl:Thing`` or
``foaf:Person``. It is named among the parents and ancestors; nothing is
known of what lies above it.

A damaged file can hold a ring (A is a kind of B, B is a kind of A). Every
walk here ends all the same: a class is visited once.

The command ``tree`` (``tree.py``) and ``describe`` both ask here, so that
the two cannot come to differ. Later steps do too: the entity card, and
the candidates of matching and placing.

Example::

    hierarchy = hierarchy_of(ontology)
    hierarchy.parents_of(iri)       # ("http://...#NamedPizza",)
    hierarchy.ancestors_of(iri)     # ["...#NamedPizza", "...#Pizza", "...#Food"]
    hierarchy.children_of(iri)      # ()
    hierarchy.descendants_of(iri)   # []
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent.debug import level_for
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from semantic_agent.ontology.records import ClassRecord, Expression, Ontology

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


def stated_parents(record: ClassRecord) -> tuple[str, ...]:
    """Return the IRIs of the classes that ``record`` is directly a kind of.

    They are the parents the file states, and every named class in an "and"
    that the class is defined as, or is a subclass of (see the top of this
    file). In order of IRI, each once, and never the class itself.
    """

    found = set(record.parents)
    for formula in (*record.equivalent_to, *record.superclass_expressions):
        found.update(_named_in_an_and(formula))
    found.discard(record.iri)
    return tuple(sorted(found))


def _named_in_an_and(expression: Expression) -> Iterable[str]:
    """Yield the named classes that stand in an "and", also in an "and" inside it.

    ``Pizza and (hasTopping some X)`` gives Pizza. A formula that is not an
    "and" gives nothing: a class that is the same as one named class, or as
    "A or B", is not a kind of any of them.
    """

    if expression.kind != "and":
        return
    for operand in expression.operands:
        if operand.kind == "named" and operand.iri:
            yield operand.iri
        elif operand.kind == "and":
            # "(A and B) and C" says the same as "A and B and C".
            yield from _named_in_an_and(operand)


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Hierarchy:
    """The hierarchy of the classes of one ontology, to be asked about a class."""

    # For each class of the ontology: the classes it is directly a kind of
    # (in order of IRI), and the classes that are directly a kind of it (in
    # order of name). A class that has none is not in the dictionary.
    parents: Mapping[str, tuple[str, ...]]
    children: Mapping[str, tuple[str, ...]]

    def parents_of(self, iri: str) -> tuple[str, ...]:
        """Return the classes that ``iri`` is directly a kind of."""

        return self.parents.get(iri, ())

    def children_of(self, iri: str) -> tuple[str, ...]:
        """Return the classes of the ontology that are directly a kind of ``iri``."""

        return self.children.get(iri, ())

    def ancestors_of(self, iri: str) -> list[str]:
        """Return every class above ``iri``: the nearest first, each once.

        Level by level: first its parents, then theirs, and so on. Within
        a level, in order of name.
        """

        return _walk(iri, self.parents)

    def descendants_of(self, iri: str) -> list[str]:
        """Return every class below ``iri``: the nearest first, each once."""

        return _walk(iri, self.children)


def _walk(start: str, next_of: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Go from ``start`` along ``next_of`` level by level, and return what is met, each once.

    ``start`` itself is not returned, not even when a ring leads back to it.
    """

    met: list[str] = []
    seen = {start}
    level = [start]
    while level:
        # Everything one step further, in order of name.
        further = sorted(
            {step for iri in level for step in next_of.get(iri, ()) if step not in seen},
            key=short_name,
        )
        met.extend(further)
        seen.update(further)
        level = further
    return met


def hierarchy_of(ontology: Ontology) -> Hierarchy:
    """Put together the hierarchy of the classes of ``ontology``."""

    started = monotonic()
    parents: dict[str, tuple[str, ...]] = {}
    children: dict[str, list[str]] = {}
    links = 0
    for record in ontology.classes.values():
        above = stated_parents(record)
        if not above:
            continue
        parents[record.iri] = above
        links += len(above)
        for parent in above:
            children.setdefault(parent, []).append(record.iri)
    in_order = {parent: tuple(sorted(below, key=short_name)) for parent, below in children.items()}

    # A step that only reads: a detail, unless it was slow.
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "hierarchy: %d classes, %d links (%.2f s)",
        len(ontology.classes),
        links,
        seconds,
    )
    return Hierarchy(parents=parents, children=in_order)
