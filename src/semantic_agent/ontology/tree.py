"""The class hierarchy of an ontology, written as an indented tree.

Example, for a small part of CIDOC-CRM::

    E1_CRM_Entity
      E2_Temporal_Entity
        E4_Period
          E5_Event  (12 below it, not shown)
      E52_Time-Span
      E77_Persistent_Item  (37 below it, not shown)

Each line is one class; a class is indented two spaces more than its parent.
The tree is what a person or a language model reads to get its bearings in
an ontology: which classes exist, and what is a kind of what.

A tree can be too large to show whole, so ``class_tree`` takes a limit on
the number of lines. If the whole tree does not fit, it is cut at the
deepest level that does: every class at that level says how many classes
below it are not shown.

A class with several parents appears under each of them. What is below it
is written out under the first one only; later it says "(shown above)".

A class with no parent and nothing below it has no place in the tree: there
is no line to draw from it or to it. ``classes_standing_alone`` finds these
classes, so that whoever shows the tree can list them below it.

Which class is a kind of which is not decided here: ``hierarchy.py`` says
it, for the tree and for ``describe`` alike. A class that is defined as
"exactly Pizza and something more", or stated as a subclass of that, stands
under Pizza.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.ontology.records import Ontology


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class ClassTree:
    """A class hierarchy, written out."""

    lines: tuple[str, ...]  # the tree, one class per line
    shown: int  # how many different classes the lines name
    total: int  # how many different classes the whole tree has
    levels: int  # how many levels are shown
    all_levels: int  # how many levels the whole tree has

    @property
    def complete(self) -> bool:
        """True if nothing was left out."""

        return self.shown == self.total


def class_tree(
    ontology: Ontology,
    *,
    roots: list[str] | None = None,
    max_lines: int = 150,
    max_levels: int | None = None,
) -> ClassTree:
    """Write the class hierarchy of ``ontology`` as an indented tree.

    ``roots`` are the IRIs of the classes to start from; by default, every
    class of the hierarchy that has no parent among the classes of the
    ontology. ``max_lines`` limits the size of the tree and ``max_levels`` its
    depth; the tree is cut at the deepest level that respects both.
    """

    # Who is a kind of what, and so who the children of each class are, in
    # order of name (see hierarchy.py).
    hierarchy = hierarchy_of(ontology)
    children_of = {parent: list(children) for parent, children in hierarchy.children.items()}

    # The classes of the hierarchy: every class that has a parent or a child.
    # (A class with no parent and nothing below it is not part of it.)
    in_hierarchy = [
        record
        for record in ontology.classes.values()
        if hierarchy.parents_of(record.iri) or record.iri in children_of
    ]

    whole_hierarchy = roots is None
    if roots is None:
        # A root has no parent among the classes of the ontology. It may have
        # a parent from outside, such as owl:Thing or foaf:Person: that one
        # has no line of its own, so the class is the top of its branch.
        roots = [
            record.iri
            for record in in_hierarchy
            if not any(parent in ontology.classes for parent in hierarchy.parents_of(record.iri))
        ]
        roots.sort(key=short_name)

    # Write the whole tree first, to learn how large and how deep it is.
    whole = _Writer(children_of, ontology)
    whole.write(roots, level_limit=None)
    if whole_hierarchy:
        # Count every class of the hierarchy, also one that no root leads to
        # (classes that are each other's parent, in a damaged file). The tree
        # is then not called complete while a class is missing from it.
        total = len(in_hierarchy)
    else:
        total = len(whole.named)

    fits = len(whole.lines) <= max_lines
    if fits and (max_levels is None or max_levels >= whole.deepest):
        return ClassTree(tuple(whole.lines), len(whole.named), total, whole.deepest, whole.deepest)

    # It does not fit. Try one level, two levels, ... and keep the deepest
    # tree that does.
    best: _Writer | None = None
    for levels in range(1, whole.deepest + 1):
        if max_levels is not None and levels > max_levels:
            break
        attempt = _Writer(children_of, ontology)
        attempt.write(roots, level_limit=levels)
        if len(attempt.lines) > max_lines:
            break
        best = attempt

    if best is None:
        # Even the first level alone is too long: show as much of it as fits.
        first = _Writer(children_of, ontology)
        first.write(roots, level_limit=1)
        left_out = len(first.lines) - max_lines
        lines = [*first.lines[:max_lines], f"... and {left_out} more at this level"]
        return ClassTree(tuple(lines), max_lines, total, 1, whole.deepest)

    return ClassTree(tuple(best.lines), len(best.named), total, best.deepest, whole.deepest)


def classes_standing_alone(ontology: Ontology) -> list[str]:
    """Return the IRIs of the classes with no parent and nothing below them.

    These are the classes that ``class_tree`` leaves out. (A class that is
    only defined by a formula with no named class in it, such as "whatever
    has a meat topping", has no parent.) The list is in order of name.
    """

    hierarchy = hierarchy_of(ontology)
    alone = [
        record.iri
        for record in ontology.classes.values()
        if not hierarchy.parents_of(record.iri) and not hierarchy.children_of(record.iri)
    ]
    alone.sort(key=short_name)
    return alone


def count_below(iri: str, children_of: dict[str, list[str]]) -> int:
    """Count the classes below a class, at any depth."""

    seen: set[str] = set()
    to_visit = list(children_of.get(iri, []))
    while to_visit:
        child = to_visit.pop()
        if child in seen:
            continue  # reached by two paths, or a loop in a damaged file
        seen.add(child)
        to_visit.extend(children_of.get(child, []))
    return len(seen)


class _Writer:
    """Writes a tree, line by line, and keeps count of what it wrote."""

    def __init__(self, children_of: dict[str, list[str]], ontology: Ontology) -> None:
        self.children_of = children_of
        self.ontology = ontology  # to name a class by: see names.py
        self.lines: list[str] = []
        self.named: set[str] = set()  # every class that got a line
        self.written_out: set[str] = set()  # classes whose children were written
        self.deepest = 0  # the deepest level that got a line

    def write(self, roots: list[str], level_limit: int | None) -> None:
        """Write the trees under ``roots``, at most ``level_limit`` levels deep."""

        for root in roots:
            self._write_class(root, 1, level_limit)

    def _write_class(self, iri: str, level: int, level_limit: int | None) -> None:
        """Write one class and, if there is room, what is below it."""

        indent = "  " * (level - 1)
        # Its name, and its label beside it where the name is an id.
        name = name_in(self.ontology, iri)
        children = self.children_of.get(iri, [])
        self.named.add(iri)
        self.deepest = max(self.deepest, level)

        if children and iri in self.written_out:
            # A class with several parents: its children were written under
            # the first one. (This also stops a loop in a damaged file.)
            self.lines.append(f"{indent}{name}  (shown above)")
            return

        if children and level_limit is not None and level >= level_limit:
            below = count_below(iri, self.children_of)
            self.lines.append(f"{indent}{name}  ({below} below it, not shown)")
            return

        self.lines.append(f"{indent}{name}")
        self.written_out.add(iri)
        for child in children:
            self._write_class(child, level + 1, level_limit)
