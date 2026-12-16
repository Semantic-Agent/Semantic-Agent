"""Cut an ontology into parts, so that a large one is matched a part at a time.

``parts_of`` cuts one ontology along its hierarchy and numbers the parts.
``list_of_parts`` cuts the smaller of two ontologies and counts, for each
part, how much work it is: how many pairs are easy, how many things are
open, and in which parts of the other ontology their candidates lie. No
model is asked and nothing is kept.

**What a part is.** Every class is in exactly one part, and no part has
more than ``LARGEST_PART`` things:

* a class with everything below it, if that is large enough to be a part of
  its own (``OWN_PART`` classes) and not too large;
* or several small branches that stand below the same class, gathered. Most
  classes have nothing below them: if each were a part, an ontology of
  2,700 classes would have more than a thousand.

A class with too much below it is cut further: it goes with the first small
branches below it, and its large branches are cut in their turn. A class
with several superclasses goes with the first branch that holds it. The
properties come after the classes, in parts of their own.

**The number of a part** is its place in the list. It depends on the
ontology alone, and not on what it is matched with: as long as the ontology
stays as it is, part 7 is the same part. So a part can be named by its
number afterwards (``--source-part 7``, the argument ``source_part``).

**How the work is counted:** with candidates by letters
(``by_letters.py``), which finds more than shared words do.

Example::

    for part in parts_of(ontology):
        print(part.number, part.name, len(part.things))
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from semantic_agent.alignments.by_letters import candidates_of_the_whole
from semantic_agent.alignments.candidates import Part
from semantic_agent.alignments.model import AlignmentError
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from semantic_agent.alignments.model import Alignment
    from semantic_agent.ontology import Ontology

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# No part has more things than this. One reply of a model holds some 160 to
# 330 pairs, so the pairs of one part can be handed in with one call.
LARGEST_PART = 200

# A class with at least this many classes in its branch, itself among them,
# is a part of its own. A smaller branch is gathered with its neighbours.
OWN_PART = 50

# How many parts of the other ontology are named for a part: those that
# hold most of its candidates.
_PARTS_NAMED = 3


# ---------------------------------------------------------------------------
# Cutting one ontology
# ---------------------------------------------------------------------------


def parts_of(ontology: Ontology) -> tuple[Part, ...]:
    """Cut an ontology into parts, numbered from 1: the classes first, then the properties."""

    named = [*_parts_of_the_classes(ontology), *_parts_of_the_properties(ontology)]
    return tuple(
        Part(things=frozenset(things), number=number, name=name)
        for number, (name, things) in enumerate(named, start=1)
    )


def _in_order(iris: Iterable[str]) -> list[str]:
    """Return things in order of name; two of the same name in order of IRI.

    The order must not depend on how the file was read: the numbers of the
    parts rest on it.
    """

    return sorted(iris, key=lambda iri: (short_name(iri), iri))


def _parts_of_the_classes(ontology: Ontology) -> list[tuple[str, set[str]]]:
    """Cut the classes into parts, each with its name and its classes."""

    hierarchy = hierarchy_of(ontology)
    parts: list[tuple[str, set[str]]] = []
    placed: set[str] = set()  # the classes that are in a part already

    # The branches that stand at the top: the classes with no superclass in
    # this ontology.
    tops = [
        iri
        for iri in ontology.classes
        if not any(parent in ontology.classes for parent in hierarchy.parents_of(iri))
    ]

    # What is still to be cut: a class that is too large for one part, with
    # the branches directly below it. (None: the top, below no class.) The
    # last one in the list is taken first. So every class of the ontology
    # comes once more at the very end, when nearly all are in a part and are
    # passed over: in a damaged file a ring of classes, each a subclass of
    # the next, has no top, and must not be lost.
    waiting: list[tuple[str | None, list[str]]] = [
        (None, _in_order(ontology.classes)),
        (None, _in_order(tops)),
    ]
    while waiting:
        above, branches = waiting.pop()
        if above is not None:
            if above in placed:
                continue  # it stands below another class too, and went with that
            placed.add(above)

        # The small branches that are gathered into one part: their classes,
        # and which classes stand at their tops.
        gathered: set[str] = set() if above is None else {above}
        gathered_tops: list[str] = []
        too_large: list[str] = []
        for top in branches:
            if top in placed:
                continue
            branch = {top, *hierarchy.descendants_of(top)} - placed
            if len(branch) > LARGEST_PART:
                too_large.append(top)
                continue
            placed |= branch
            if len(branch) >= OWN_PART:
                parts.append((f"{name_in(ontology, top)} and its descendants", branch))
                continue
            if len(gathered) + len(branch) > LARGEST_PART:
                parts.append(
                    (_name_of_gathered(ontology, above, gathered, gathered_tops), gathered)
                )
                gathered, gathered_tops = set(), []
            gathered |= branch
            gathered_tops.append(top)
        if gathered:
            parts.append((_name_of_gathered(ontology, above, gathered, gathered_tops), gathered))

        # The last one put in is taken out first, so they are put in from
        # the back: the parts then follow the order of the names.
        for top in reversed(too_large):
            waiting.append((top, _in_order(hierarchy.children_of(top))))
    return parts


def _name_of_gathered(
    ontology: Ontology, above: str | None, gathered: set[str], tops: Sequence[str]
) -> str:
    """Name a part of several small branches: where they stand, and the first and the last.

    Examples: ``Period and 12 branches below it, Antiquity to Iron_Age``;
    ``8 branches below Period, La_Tene to Roman``; ``Period alone``.
    """

    if above is not None and not tops:
        return f"{name_in(ontology, above)} alone"
    count = "1 branch" if len(tops) == 1 else f"{len(tops)} branches"
    if above is None:
        where = f"{count} at the top"
    elif above in gathered:
        where = f"{name_in(ontology, above)} and {count} below it"
    else:
        where = f"{count} below {name_in(ontology, above)}"
    return f"{where}, {_first_to_last(ontology, tops)}"


def _first_to_last(ontology: Ontology, iris: Sequence[str]) -> str:
    first = name_in(ontology, iris[0])
    return first if len(iris) == 1 else f"{first} to {name_in(ontology, iris[-1])}"


def _parts_of_the_properties(ontology: Ontology) -> list[tuple[str, set[str]]]:
    """Cut the properties into parts, in order of name."""

    properties = _in_order(ontology.properties)
    parts = []
    for start in range(0, len(properties), LARGEST_PART):
        some = properties[start : start + LARGEST_PART]
        count = "1 property" if len(some) == 1 else f"{len(some)} properties"
        parts.append((f"{count}, {_first_to_last(ontology, some)}", set(some)))
    return parts


# ---------------------------------------------------------------------------
# The parts of one ontology, with the work in each
# ---------------------------------------------------------------------------


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class PartOfTheWork:
    """One part of the ontology that was cut, and how much there is to do in it."""

    part: Part
    easy: int  # things with an easy partner
    open: int  # things with candidates, none of them easy: someone has to judge
    without: int  # things with no candidate at all
    in_both: int  # things that the other ontology has too, with the same IRI

    # The parts of the other ontology that hold most of the candidates of
    # the open things, the fullest first, each with its share of them (0 to 1).
    lies_in: tuple[tuple[Part, float], ...]

    # How many pairs an alignment has from this part, if one was named.
    pairs: int | None = None


@dataclass(frozen=True)
class ListOfParts:
    """The smaller of two ontologies, cut into parts."""

    cut: str  # the name of the ontology that was cut
    other: str  # the name of the other
    cut_size: int  # how many classes and properties each has
    other_size: int
    parts: tuple[PartOfTheWork, ...]
    alignment: str = ""  # the id of the alignment whose pairs are counted, if any


def list_of_parts(
    first: Ontology,
    second: Ontology,
    source: str,
    target: str,
    alignment: Alignment | None = None,
) -> ListOfParts:
    """Cut the smaller of two ontologies into parts, and count the work in each.

    ``source`` and ``target`` are the names the project gives the two. Of
    two that are equally large, the first is cut. With ``alignment``, the
    pairs it has from each part are counted too.

    Raises:
        AlignmentError: if the alignment is one between other ontologies.
    """

    # Looked at first, so that a wrong id costs nothing.
    if alignment is not None and {alignment.source, alignment.target} != {source, target}:
        log.debug(
            "no list of parts: the alignment %s is not between '%s' and '%s'",
            alignment.id,
            source,
            target,
        )
        msg = (
            f"alignment {alignment.id} is between '{alignment.source}' and "
            f"'{alignment.target}', not between '{source}' and '{target}'"
        )
        raise AlignmentError(msg)

    sizes = {
        source: len(first.classes) + len(first.properties),
        target: len(second.classes) + len(second.properties),
    }
    cut, other, cut_ontology, other_ontology = source, target, first, second
    if sizes[target] < sizes[source]:
        cut, other, cut_ontology, other_ontology = target, source, second, first

    parts = parts_of(cut_ontology)
    found = candidates_of_the_whole(cut_ontology, other_ontology, cut, other)
    things = {thing.iri: thing for thing in found.things}

    # The parts of the other ontology, and which of them each of its things is in.
    parts_of_the_other = {part.number: part for part in parts_of(other_ontology)}
    number_of = {iri: part.number for part in parts_of_the_other.values() for iri in part.things}

    # The things of the cut ontology that the alignment has a pair for, one
    # entry for each pair. An alignment may have been made in either direction.
    in_pairs: list[str] = []
    if alignment is not None:
        in_pairs = [
            pair.source if alignment.source == cut else pair.target for pair in alignment.pairs
        ]

    work = []
    for part in parts:
        of_the_part = [things[iri] for iri in part.things]
        still_open = [thing for thing in of_the_part if thing.candidates and not thing.easy]
        # `Counter` counts how often each part of the other ontology is met.
        met = Counter(
            number_of[candidate.iri] for thing in still_open for candidate in thing.candidates
        )
        in_all = sum(met.values())
        # The fullest first; of two equally full, the one with the lower number.
        fullest = sorted(met.items(), key=lambda entry: (-entry[1], entry[0]))[:_PARTS_NAMED]
        work.append(
            PartOfTheWork(
                part=part,
                easy=sum(1 for thing in of_the_part if thing.easy),
                open=len(still_open),
                without=sum(
                    1 for thing in of_the_part if not thing.candidates and not thing.in_both
                ),
                in_both=sum(1 for thing in of_the_part if thing.in_both),
                lies_in=tuple(
                    (parts_of_the_other[number], count / in_all) for number, count in fullest
                ),
                pairs=(
                    None if alignment is None else sum(1 for iri in in_pairs if iri in part.things)
                ),
            )
        )

    # Something was decided, which of the two is cut: at the less detailed level.
    part_sizes = [len(part.things) for part in parts] or [0]
    log.debug(
        "cut '%s' into %d part(s), since it is not the larger of the two (%d things, '%s' has "
        "%d): the smallest has %d, the largest %d",
        cut,
        len(parts),
        sizes[cut],
        other,
        sizes[other],
        min(part_sizes),
        max(part_sizes),
    )
    return ListOfParts(
        cut=cut,
        other=other,
        cut_size=sizes[cut],
        other_size=sizes[other],
        parts=tuple(work),
        alignment=alignment.id if alignment is not None else "",
    )


# ---------------------------------------------------------------------------
# As text
# ---------------------------------------------------------------------------


def list_of_parts_as_text(found: ListOfParts) -> str:
    """Write a list of parts: what was cut, a line for each part, then the other's parts.

    Both ontologies have parts with numbers of their own, so every number
    stands under a heading that says whose it is.

    Example::

        'periods' is the smaller of the two, with 412 classes and properties; 'ages' has 980.
        It is cut into 3 parts. Each row is one part of 'periods':
          easy   has a partner with the same letters in a label, and no rival
          open   has candidates, and someone has to judge them

          periods part  things  easy  open  mostly in these ages parts  what the periods part is
                     1     118    20    98  2 (61%), 5 (12%), 1 (9%)    Iron_Age and its descendants
                     2     198    31   167  1 (40%), 2 (22%), 3 (8%)    Period and 64 branches ...
                   all     412    63   349

        Where the candidates of the open ones lie: 'ages' is cut into parts too, with numbers
        of their own. Those named above are:
          ages part 1  Bronze_Age and its descendants
          ...

    A column that would hold nothing but noughts is left out: the things
    with no candidate, and those that are in both ontologies.
    """

    if not found.parts:
        return f"'{found.cut}' has no class and no property: there is nothing to cut into parts."

    cut, other = found.cut, found.other
    # The columns of numbers, each with its heading, what the heading means,
    # and its number for every part.
    part = f"{cut} part"
    columns = [
        (part, "", [one.part.number for one in found.parts]),
        ("things", "", [len(one.part.things) for one in found.parts]),
        (
            "easy",
            "has a partner with the same letters in a label, and no rival",
            [one.easy for one in found.parts],
        ),
        (
            "open",
            "has candidates, and someone has to judge them",
            [one.open for one in found.parts],
        ),
    ]
    for heading, meaning, numbers in (
        ("none", "has no candidate at all", [one.without for one in found.parts]),
        (
            "in both",
            f"'{other}' has the very same thing, with the same IRI",
            [one.in_both for one in found.parts],
        ),
    ):
        if any(numbers):
            columns.append((heading, meaning, numbers))
    if found.alignment:
        pairs = [one.pairs or 0 for one in found.parts]
        columns.append(("pairs", f"pairs that alignment {found.alignment} has from it", pairs))

    count = len(found.parts)
    # (Of two that are equally large, the first is cut.)
    equal = found.cut_size == found.other_size
    size = "as large as the other" if equal else "the smaller of the two"
    lines = [
        f"'{cut}' is {size}, with {found.cut_size} classes and properties; '{other}' has "
        f"{found.other_size}.",
        f"It is cut into {'1 part' if count == 1 else f'{count} parts'}. Each row is one part of "
        f"'{cut}':",
    ]
    explained = [(heading, meaning) for heading, meaning, _ in columns if meaning]
    wide = max(len(heading) for heading, _ in explained)
    lines += [f"  {heading:<{wide}}  {meaning}" for heading, meaning in explained]
    lines.append("")

    # One row for each part, and one with the sums.
    mostly = f"mostly in these {other} parts"
    lies_in = [
        ", ".join(f"{part.number} ({share:.0%})" for part, share in one.lies_in)
        for one in found.parts
    ]
    width = max(len(text) for text in [mostly, *lies_in])
    widths = [max(len(heading), 4, len(str(sum(numbers)))) for heading, _, numbers in columns]
    headings = [heading for heading, _, _ in columns]

    def row_of(texts: Sequence[str]) -> str:
        return "  " + "  ".join(text.rjust(w) for text, w in zip(texts, widths, strict=True))

    lines.append(f"{row_of(headings)}  {mostly:<{width}}  what the {part} is")
    for place, one in enumerate(found.parts):
        numbers_of_row = row_of([str(numbers[place]) for _, _, numbers in columns])
        lines.append(f"{numbers_of_row}  {lies_in[place]:<{width}}  {one.part.name}")
    lines.append(row_of(["all", *(str(sum(numbers)) for _, _, numbers in columns[1:])]))

    # The parts of the other ontology that a row names, each once.
    named = {part.number: part for one in found.parts for part, _ in one.lies_in}
    if named:
        lines += [
            "",
            f"Where the candidates of the open ones lie: '{other}' is cut into parts too, with "
            "numbers of their own. Those named above are:",
        ]
        digits = len(str(max(named)))
        lines += [
            f"  {other} part {number:>{digits}}  {named[number].name}" for number in sorted(named)
        ]
    return "\n".join(lines)
