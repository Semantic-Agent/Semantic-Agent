"""Candidates by letters: the things of another ontology whose names are written alike.

This is another way to look for candidates, beside candidates by words
(``candidates.py``), and shares no work with it. Whoever asks chooses: a
person with ``alignment candidates A B --method letters``, an agent with the
argument ``method`` of the tool ``find_candidates``.

It finds more than the words do, for two reasons:

* **Names are compared by their letters** (``ontology/letters.py``), so
  ``Submycenean`` finds ``Submycenaean``, which share no word.
* **Every name of a thing counts:** its labels, and its other names, that is
  alternative labels, hidden labels and synonyms. A thing without a label
  is known by the last part of its IRI.

What is the same as for candidates by words: classes are compared with
classes and properties with properties; a thing that is in both ontologies,
with the same IRI, is one thing and no pair; a part of either ontology can
be named (``Part``); the best few are given, whatever their score; and
nothing is kept on disk.

**An easy pair** is one that needs no model to be seen:

* a label of the one and a label of the other have the same letters. Only
  labels count here, and not other names: a synonym is often a little wider
  or narrower than the thing;
* no other thing on either side has those letters in a label.

Example::

    found = candidates_by_letters(first, second, "periods", "ages")
    for thing in found.things:
        print(short_name(thing.iri), [short_name(c.iri) for c in thing.candidates], thing.easy)
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent.debug import level_for
from semantic_agent.ontology.index import score_as_text, words_of
from semantic_agent.ontology.letters import LetterIndex, threes_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Iterable

    from semantic_agent.alignments.candidates import Part
    from semantic_agent.ontology import ClassRecord, Ontology, PropertyRecord

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# How many candidates a thing has, unless the caller says otherwise. More
# than by words: names that are alike by chance share letters too, and the
# right one is not always among the first five.
USUAL_LIMIT_BY_LETTERS = 10


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class CandidateByLetters:
    """One thing of the second ontology whose name is like that of a thing of the first."""

    iri: str
    score: float  # from 0 to 1; 1 when the two names have the same letters
    # The other name that made the two alike, if it was not two labels: an
    # alternative label or a synonym, of either thing. Empty otherwise.
    other_name: str = ""


@dataclass(frozen=True)
class ThingByLetters:
    """One class or property of the first ontology, with its candidates in the second."""

    iri: str
    sort: str  # "class" or "property"
    candidates: tuple[CandidateByLetters, ...]  # the best first
    easy: str | None = None  # the IRI of its partner, if the pair is easy
    in_both: bool = False  # the second ontology has this very IRI: no pair


@dataclass(frozen=True)
class FoundByLetters:
    """The candidates of every class and property of one ontology, or of a part, in another."""

    source: str  # the name of the first ontology
    target: str  # the name of the second
    things: tuple[ThingByLetters, ...]  # the classes in order of name, then the properties
    source_part: Part | None = None
    target_part: Part | None = None

    def of(self, iri: str) -> ThingByLetters | None:
        """Return the candidates of the thing ``iri``, or None for a thing that has no entry."""

        return next((thing for thing in self.things if thing.iri == iri), None)

    @property
    def with_candidates(self) -> int:
        """How many things have at least one candidate."""

        return sum(1 for thing in self.things if thing.candidates)

    @property
    def easy(self) -> int:
        """How many things have an easy partner."""

        return sum(1 for thing in self.things if thing.easy)

    @property
    def in_both(self) -> int:
        """How many things are in both ontologies, with the same IRI."""

        return sum(1 for thing in self.things if thing.in_both)


def labels_of(record: ClassRecord | PropertyRecord) -> list[str]:
    """Return the labels of a thing; without one, the last part of its IRI, as words.

    ``ConferenceMember`` gives ``conference member``, so that it is cut as
    the label ``Conference member`` is.
    """

    if record.labels:
        return [label.text for label in record.labels]
    return [" ".join(words_of(short_name(record.iri)))]


def candidates_by_letters(
    first: Ontology,
    second: Ontology,
    source: str,
    target: str,
    limit: int = USUAL_LIMIT_BY_LETTERS,
    *,
    source_part: Part | None = None,
    target_part: Part | None = None,
) -> FoundByLetters:
    """Find, for each class and property of ``first``, its candidates in ``second``, by letters.

    ``source`` and ``target`` are the names the project gives the two
    ontologies. Each thing gets at most ``limit`` candidates, the best
    first. With ``source_part``, only the things of that part are asked
    about; with ``target_part``, candidates are looked for in that part of
    the second only, and rivals are counted within the parts.
    """

    started = monotonic()
    things: list[ThingByLetters] = []
    # Classes with classes, then properties with properties: two searches
    # that have nothing to do with each other.
    for sort, mine, theirs in (
        ("class", first.classes, second.classes),
        ("property", first.properties, second.properties),
    ):
        # A thing of both ontologies is no pair: it is neither asked about
        # nor a rival. (It can be a candidate of another thing.)
        in_both = {iri for iri in mine if iri in second.classes or iri in second.properties}
        asked = [
            iri
            for iri in sorted(mine, key=short_name)
            if source_part is None or iri in source_part.things
        ]
        looked_in = [iri for iri in theirs if target_part is None or iri in target_part.things]

        labels = {iri: labels_of(mine[iri]) for iri in asked}
        their_labels = {iri: labels_of(theirs[iri]) for iri in looked_in}
        easy = _easy_pairs(
            {iri: names for iri, names in labels.items() if iri not in in_both}, their_labels
        )
        index = LetterIndex(
            {
                iri: [*names, *(name.text for name in theirs[iri].other_names)]
                for iri, names in their_labels.items()
            }
        )

        for iri in asked:
            if iri in in_both:
                things.append(ThingByLetters(iri=iri, sort=sort, candidates=(), in_both=True))
                continue
            names = [*labels[iri], *(name.text for name in mine[iri].other_names)]
            candidates = [
                CandidateByLetters(
                    iri=found.id,
                    score=found.score,
                    other_name=_other_name(
                        found.name, their_labels[found.id], found.asked, labels[iri]
                    ),
                )
                for found in index.search(names, limit)
            ]
            things.append(
                ThingByLetters(iri=iri, sort=sort, candidates=tuple(candidates), easy=easy.get(iri))
            )

    found_by_letters = FoundByLetters(
        source=source,
        target=target,
        things=tuple(things),
        source_part=source_part,
        target_part=target_part,
    )
    # A step that only reads: a detail, unless it was slow.
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "candidates by letters for '%s' in '%s'%s: %d things, %d with candidates, %d easy, "
        "%d in both ontologies (%.2f s)",
        source,
        target,
        " (a part)" if source_part or target_part else "",
        len(things),
        found_by_letters.with_candidates,
        found_by_letters.easy,
        found_by_letters.in_both,
        seconds,
    )
    return found_by_letters


# The last answer of ``candidates_of_the_whole``, under what it was found for.
_Asked = tuple[str, str, str, str]
_last_found: dict[_Asked, FoundByLetters] = {}


def candidates_of_the_whole(
    first: Ontology, second: Ontology, source: str, target: str
) -> FoundByLetters:
    """Find the usual number of candidates for everything in ``first``, and keep them in memory.

    The list of parts needs them, and so does every look at what an
    alignment is missing. For large ontologies finding them takes a while,
    and a run asks again and again, so the last answer is given once more.
    The fingerprints of the two ontologies are part of what it was found
    for: after a change to one of them the candidates are found anew.
    """

    asked = (first.content_hash, second.content_hash, source, target)
    if asked not in _last_found:
        _last_found.clear()
        _last_found[asked] = candidates_by_letters(first, second, source, target)
    return _last_found[asked]


def forget_candidates() -> None:
    """Let go of the candidates in memory, as if the program had just started."""

    _last_found.clear()


def easy_pairs_of(first: Ontology, second: Ontology) -> dict[str, str]:
    """Return the easy pairs of two whole ontologies: each thing of the first, with its partner.

    A pair that is easy within two parts can have a rival outside them. This
    says which pairs have none anywhere.
    """

    found: dict[str, str] = {}
    for mine, theirs in (
        (first.classes, second.classes),
        (first.properties, second.properties),
    ):
        found |= _easy_pairs(
            {
                iri: labels_of(record)
                for iri, record in mine.items()
                if iri not in second.classes and iri not in second.properties
            },
            {iri: labels_of(record) for iri, record in theirs.items()},
        )
    return found


def _easy_pairs(mine: dict[str, list[str]], theirs: dict[str, list[str]]) -> dict[str, str]:
    """Return the easy pairs: the same letters in a label of each, and no rival on either side.

    ``mine`` and ``theirs`` give the labels of the things of each side.
    """

    def by_threes(labels: dict[str, list[str]]) -> dict[frozenset[str], set[str]]:
        """For each way of being written, the things with a label written so."""

        written: dict[frozenset[str], set[str]] = defaultdict(set)
        for iri, names in labels.items():
            for name in names:
                threes = threes_of(name)
                if threes:
                    written[threes].add(iri)
        return written

    my_way, their_way = by_threes(mine), by_threes(theirs)

    # For each thing, every thing of the other side that shares a label with it.
    partners: dict[str, set[str]] = defaultdict(set)
    their_partners: dict[str, set[str]] = defaultdict(set)
    for threes, iris in my_way.items():
        for partner in their_way.get(threes, ()):
            for iri in iris:
                partners[iri].add(partner)
                their_partners[partner].add(iri)

    return {
        iri: next(iter(found))
        for iri, found in partners.items()
        if len(found) == 1 and len(their_partners[next(iter(found))]) == 1
    }


def _other_name(name: str, its_labels: list[str], asked: str, my_labels: list[str]) -> str:
    """Return the other name by which two things were found alike; "" if it was by two labels.

    ``name`` is the name of the candidate that was like ``asked``, a name
    of the thing. An other name with the letters of a label says nothing
    new ("Hand Digit" beside the label "Hand_Digit"), and counts as it.
    """

    if threes_of(name) not in {threes_of(label) for label in its_labels}:
        return name
    if threes_of(asked) not in {threes_of(label) for label in my_labels}:
        return asked
    return ""


# ---------------------------------------------------------------------------
# As text
# ---------------------------------------------------------------------------


def found_by_letters_as_text(found: FoundByLetters, first: Ontology, second: Ontology) -> str:
    """Write the candidates of every thing: a line of counts, then one line for each thing.

    The lines are those of the candidates by words. A candidate that was
    found by an alternative label or a synonym says by which.

    Example::

        periods -> ages, by letters: 5 classes and properties; 5 with candidates, 1 of them easy
        class p2 "Copper Age": 1.00 Chalcolithic (other name "Copper Age"), 0.35 Bronze_Age
        class p5 "Bronze Age": 1.00 Bronze_Age (easy)
    """

    count = len(found.things)
    things = "1 class or property" if count == 1 else f"{count} classes and properties"
    head = (
        f"{_named(found.source, found.source_part)} -> {_named(found.target, found.target_part)}, "
        f"by letters: {things}; {found.with_candidates} with candidates, {found.easy} of them easy"
    )
    without = count - found.with_candidates - found.in_both
    if without:
        head += f"; {without} without"
    if found.in_both:
        head += f"; {found.in_both} in both ontologies"

    lines = [head]
    for thing in found.things:
        # A property is named with its kind, as everywhere: "object property".
        sort = thing.sort
        if sort == "property":
            sort = f"{first.properties[thing.iri].kind} property"
        lines.append(f"{sort} {name_in(first, thing.iri)}: {_in_a_line(thing, second)}")
    return "\n".join(lines)


def how_it_was_found(thing: ThingByLetters, candidate: CandidateByLetters) -> str:
    """Return what is said after a candidate: that the pair is easy, or the other name it was by."""

    if candidate.iri == thing.easy:
        return " (easy)"
    if candidate.other_name:
        return f' (other name "{candidate.other_name}")'
    return ""


def _in_a_line(thing: ThingByLetters, second: Ontology) -> str:
    """Write the candidates of one thing on one line."""

    if thing.in_both:
        return "the same thing in both ontologies"
    if not thing.candidates:
        return "no candidate"
    return ", ".join(_each(thing, second))


def _each(thing: ThingByLetters, second: Ontology) -> Iterable[str]:
    """Give each candidate of a thing as text: ``0.93 Submycenaean``."""

    for candidate in thing.candidates:
        yield (
            f"{score_as_text(candidate.score)} {name_in(second, candidate.iri)}"
            f"{how_it_was_found(thing, candidate)}"
        )


def _named(name: str, part: Part | None) -> str:
    """Name an ontology, with the part of it that was asked for."""

    return f"{name} ({part.in_words})" if part is not None else name
