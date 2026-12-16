"""Candidates by words: for a thing of one ontology, the things of another that could be the same.

Matching two ontologies begins here. For each class and each property of
the first ontology, the word index (``ontology/index.py``) finds the things
of the second that share words with it. What is not among the candidates
can never be matched later, so nothing is left out for a low score: the
best few are kept, whatever their score.

**Which things are compared.** A class with classes; a property with
properties, of any kind (two ontologies often disagree on whether a
property is an object property or a data property). Individuals get no
candidates.

**The score** of a candidate is the score of the word index: the words of
a name or label of the thing, held against each name and label of the
candidate, the best counting. The weights of the words are those of the
second ontology, in which the candidates are looked for. 1 means the same
words.

**An easy pair** is one with equal names and no rival:

* the two have the same words (the score is 1);
* no other candidate of the thing has the same words; and
* no other thing of the first ontology has the same words as that partner.

Two things of the first ontology that both equal one thing of the second
cannot both be the same as it, so neither pair is easy.

**A thing that is in both ontologies is no pair.** Two ontologies can
have a thing in common, with the same IRI: a term of a vocabulary both
use, such as ``skos:Concept``, which each file declares for itself. It is
one thing, not two things to align: it gets no candidates and is never
kept as a pair. (It can still be a candidate of another thing.)

**A part of an ontology.** Two large ontologies are matched a part at a
time. A part is named in one of two ways, on either side:

* by a class, its **root**: the part is that class and all its descendants,
  with the properties that have one of those classes as their domain or
  their range;
* by a **block**: the part is the classes and properties the block is about.

The things of a part of the first ontology are then looked for in a part
of the second. With no part named it is the whole ontology, which is right
for small ones. Rivals are counted within the parts that were named: two
classes of the same name in two branches are rivals in the whole, and not
when one branch is looked at.

**Nothing is kept on disk.** The candidates are worked out again whenever
they are needed, always by ``candidates_between``, so every step that
asks gets the same lists. The debug log says how long it took.

**Matching by words alone** (``match_by_words``) keeps the easy pairs, and
nothing else, as an alignment. It asks no model. It is the line that
matching with a model has to beat.

Example::

    found = candidates_between(first, second, "cmt", "conference")
    for thing in found.things:
        print(short_name(thing.iri), [short_name(c.iri) for c in thing.candidates], thing.easy)

    # The things below Person, looked for below Person:
    found = candidates_between(
        first, second, "cmt", "conference",
        source_part=part_below(first, CMT + "Person"),
        target_part=part_below(second, CONFERENCE + "Person"),
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent.alignments.make import NewPair, keep_alignment
from semantic_agent.alignments.model import BY_EQUAL_NAMES, BY_WORDS, AlignmentError
from semantic_agent.debug import level_for
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.index import score_as_text, word_index_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.alignments.model import Alignment
    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.index import WordIndex
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# How many candidates a thing has, unless the caller says otherwise.
USUAL_LIMIT = 5


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Part:
    """A part of an ontology: some of its classes and properties, and how the part was named."""

    things: frozenset[str]  # the IRIs of the classes and properties of the part

    # One of the three is set: the IRI of the class the part hangs from; the
    # id of the block that names its things; or the number of the part in the
    # list of parts (``parts.py``), with what that list calls it.
    root: str = ""
    block: str = ""
    number: int = 0
    name: str = ""

    # How the root is named in a list: its name, and its label beside it
    # where the name is an id (see ``ontology/names.py``).
    root_name: str = ""

    @property
    def in_words(self) -> str:
        """Say which part it is.

        Examples: ``Person and its descendants``; ``block b-0d0162bffa``;
        ``part 7, Person and its descendants``.
        """

        if self.root:
            return f"{self.root_name or short_name(self.root)} and its descendants"
        if self.number:
            return f"part {self.number}, {self.name}"
        return f"block {self.block}"


def part_below(ontology: Ontology, root: str) -> Part:
    """Return the part of ``ontology`` under the class ``root``.

    The class itself, all its descendants, and every property that has one
    of those classes as its domain or its range.
    """

    classes = {root, *hierarchy_of(ontology).descendants_of(root)}
    properties = {
        prop.iri
        for prop in ontology.properties.values()
        if classes.intersection(prop.domains) or classes.intersection(prop.ranges)
    }
    return Part(
        things=frozenset(classes | properties), root=root, root_name=name_in(ontology, root)
    )


def part_of_a_block(ontology: Ontology, block_id: str, about: Sequence[str]) -> Part:
    """Return the part of ``ontology`` that a block names.

    ``about`` are the IRIs the block is about. Of those, the classes and
    properties the ontology has now are the part; an individual, or a thing
    that is no longer there, is left out.
    """

    things = {iri for iri in about if iri in ontology.classes or iri in ontology.properties}
    return Part(things=frozenset(things), block=block_id)


@dataclass(frozen=True)
class Candidate:
    """One thing of the second ontology that could be the same as a thing of the first."""

    iri: str
    score: float  # from 0 to 1; 1 exactly when the two have the same words


@dataclass(frozen=True)
class CandidatesOf:
    """One class or property of the first ontology, with its candidates in the second."""

    iri: str
    sort: str  # "class" or "property"
    candidates: tuple[Candidate, ...]  # the best first

    # The IRI of its partner if the pair is easy (equal names, no rival),
    # and the words the two share, in order of the alphabet.
    easy: str | None = None
    same_words: tuple[str, ...] = ()

    # True if the second ontology has a thing with this very IRI: it is the
    # same thing in both, so no candidates were looked for.
    in_both: bool = False


@dataclass(frozen=True)
class Candidates:
    """The candidates of every class and property of one ontology in another."""

    source: str  # the name of the first ontology
    target: str  # the name of the second

    # Every class of the first ontology, in order of name, then every
    # property; of a part of it, if one was named.
    things: tuple[CandidatesOf, ...]

    # The parts that were named, if any: of the first ontology, the things
    # that candidates were found for; of the second, where they were looked for.
    source_part: Part | None = None
    target_part: Part | None = None

    def of(self, iri: str) -> CandidatesOf | None:
        """Return the candidates of the thing ``iri``, or None for a thing that has no entry."""

        for thing in self.things:
            if thing.iri == iri:
                return thing
        return None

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


def the_two_ontologies(workspace: Workspace, source: str, target: str) -> tuple[Ontology, Ontology]:
    """Load the two ontologies that candidates are asked for, as they are now.

    Raises:
        ManifestError: if the project has no ontology of one of the names.
        AlignmentError: if the two names are the same.
    """

    workspace.require_ontology(source)
    workspace.require_ontology(target)
    if source == target:
        msg = f"candidates are found between two ontologies; '{source}' was named twice"
        raise AlignmentError(msg)
    return workspace.load_snapshot(source).ontology, workspace.load_snapshot(target).ontology


def candidates_between(
    first: Ontology,
    second: Ontology,
    source: str,
    target: str,
    limit: int = USUAL_LIMIT,
    *,
    source_part: Part | None = None,
    target_part: Part | None = None,
) -> Candidates:
    """Find, for each class and property of ``first``, its candidates in ``second``.

    ``source`` and ``target`` are the names the project gives the two
    ontologies. Each thing gets at most ``limit`` candidates, the best
    first; a thing with no word in common with anything gets none.

    With ``source_part``, only the things of that part of the first
    ontology are asked about; with ``target_part``, candidates are looked
    for in that part of the second only. Rivals are then counted within
    the parts.
    """

    started = monotonic()
    words_of_first = word_index_of(first, source)
    index_of_second = word_index_of(second, target)

    # 1. For each thing of the first ontology: every thing of the second, of
    #    the same sort, that shares a word with it, the best first.
    every_thing = [
        *[(iri, "class") for iri in sorted(first.classes, key=short_name)],
        *[(iri, "property") for iri in sorted(first.properties, key=short_name)],
    ]
    if source_part is not None:
        every_thing = [(iri, sort) for iri, sort in every_thing if iri in source_part.things]
    looked_in = target_part.things if target_part is not None else None
    found_for: dict[str, list[Candidate]] = {}
    in_both: set[str] = set()
    for iri, sort in every_thing:
        # A thing the second ontology has too, with the same IRI, is one
        # thing and no pair: no candidates are looked for.
        if iri in second.classes or iri in second.properties:
            in_both.add(iri)
            found_for[iri] = []
            continue
        found_for[iri] = _all_candidates_of(iri, sort, words_of_first, index_of_second, looked_in)

    # 2. Which pairs have equal names: the score is 1. For each thing of the
    #    second ontology, count the things of the first that equal it.
    equal_to: dict[str, list[str]] = {}
    for iri, found in found_for.items():
        equal_to[iri] = [candidate.iri for candidate in found if candidate.score == 1.0]
    times_equalled: dict[str, int] = {}
    for partners in equal_to.values():
        for partner in partners:
            times_equalled[partner] = times_equalled.get(partner, 0) + 1

    # 3. A pair is easy if neither side has a rival. Only then are the
    #    lists cut to the best few: a rival is a rival wherever it stands.
    things = []
    for iri, sort in every_thing:
        partners = equal_to[iri]
        easy = None
        same_words: tuple[str, ...] = ()
        if len(partners) == 1 and times_equalled[partners[0]] == 1:
            easy = partners[0]
            # The words the two share: a text of the one that is also a
            # text of the other. (Of several, the first by the alphabet.)
            shared = set(words_of_first.things[iri].texts) & set(index_of_second.things[easy].texts)
            same_words = min(tuple(sorted(text)) for text in shared)
        things.append(
            CandidatesOf(
                iri=iri,
                sort=sort,
                candidates=tuple(found_for[iri][:limit]),
                easy=easy,
                same_words=same_words,
                in_both=iri in in_both,
            )
        )
    candidates = Candidates(
        source=source,
        target=target,
        things=tuple(things),
        source_part=source_part,
        target_part=target_part,
    )

    # A step that only reads: a detail, unless it was slow.
    seconds = monotonic() - started
    of_both = f", {candidates.in_both} in both ontologies" if candidates.in_both else ""
    log.log(
        level_for(seconds),
        "candidates for %s in %s: %d things, %d with candidates, %d easy%s (%.2f s)",
        _named(source, source_part, quoted=True),
        _named(target, target_part, quoted=True),
        len(candidates.things),
        candidates.with_candidates,
        candidates.easy,
        of_both,
        seconds,
    )
    return candidates


def _named(name: str, part: Part | None, *, quoted: bool = False) -> str:
    """Name an ontology, with the part of it that was asked for: ``cmt (Person and ...)``."""

    written = f"'{name}'" if quoted else name
    if part is None:
        return written
    return f"{written} ({part.in_words})"


def _all_candidates_of(
    iri: str,
    sort: str,
    words_of_first: WordIndex,
    index_of_second: WordIndex,
    looked_in: frozenset[str] | None,
) -> list[Candidate]:
    """Return every thing of the second ontology that shares a word with ``iri``, the best first.

    Only things of the same sort, and only things of ``looked_in`` if that
    is given. The thing has several texts (its name and its labels); each
    is looked for, and a candidate has the best score that any of them
    gave it.
    """

    # A thing whose name has no word at all is not in the index: it has no texts.
    thing = words_of_first.things.get(iri)
    texts = thing.texts if thing else ()

    best: dict[str, float] = {}
    for words in texts:
        for other, score in index_of_second.best_scores(words).items():
            if looked_in is not None and other not in looked_in:
                continue
            if index_of_second.things[other].sort == sort and score > best.get(other, 0.0):
                best[other] = score

    # The highest score first; then by name, small and capital letters
    # alike; then by IRI, so that the order is always the same.
    in_order = sorted(best, key=lambda other: (-best[other], short_name(other).lower(), other))
    return [Candidate(iri=other, score=best[other]) for other in in_order]


# ---------------------------------------------------------------------------
# Candidates as text
# ---------------------------------------------------------------------------


def candidates_as_text(candidates: Candidates, first: Ontology, second: Ontology) -> str:
    """Write the candidates of every thing: a line of counts, then one line for each thing.

    A thing is named by the last part of its IRI, and with its label beside
    it where that name is an id: ``class _8bca4bf1 "Bronze age": 1.00 7219
    "Bronze age" (easy)``.

    Example::

        cmt -> conference: 89 classes and properties; 61 have candidates, 24 of them easy; 28 ...
        class Author: 1.00 Author (easy)
        class ConferenceMember: 0.54 Conference_participant, 0.41 Committee_member
        object property writePaper: 0.50 contributes
        class Bid: no candidate
    """

    count = len(candidates.things)
    with_some = candidates.with_candidates
    in_both = candidates.in_both
    without = count - with_some - in_both
    # ("1 class or property; 1 has candidates", but "5 classes and properties; 4 have ...".)
    things = "1 class or property" if count == 1 else f"{count} classes and properties"
    lines = [
        f"{_named(candidates.source, candidates.source_part)} -> "
        f"{_named(candidates.target, candidates.target_part)}: {things}; "
        f"{with_some} {_has(with_some)} candidates, {candidates.easy} of them easy; "
        f"{without} {_has(without)} none"
    ]
    if in_both:
        # A thing both ontologies have is counted apart: it is no pair.
        lines[0] += f"; {in_both} {'is' if in_both == 1 else 'are'} in both ontologies"
    for thing in candidates.things:
        # A property is named with its kind, as everywhere: "object property".
        sort = thing.sort
        if sort == "property":
            sort = f"{first.properties[thing.iri].kind} property"
        named = name_in(first, thing.iri)
        lines.append(f"{sort} {named}: {_candidates_in_a_line(thing, second)}")
    return "\n".join(lines)


def _has(count: int) -> str:
    """Return "has" for one thing and "have" for any other number."""

    return "has" if count == 1 else "have"


def _candidates_in_a_line(thing: CandidatesOf, second: Ontology) -> str:
    """Write the candidates of one thing on one line: ``0.54 Participant, 0.41 Member``."""

    if thing.in_both:
        return "the same thing in both ontologies"
    if not thing.candidates:
        return "no candidate"
    written = []
    for candidate in thing.candidates:
        text = f"{score_as_text(candidate.score)} {name_in(second, candidate.iri)}"
        if candidate.iri == thing.easy:
            text += " (easy)"
        written.append(text)
    return ", ".join(written)


# ---------------------------------------------------------------------------
# Matching by words alone
# ---------------------------------------------------------------------------


def match_by_words(
    workspace: Workspace,
    source: str,
    target: str,
    *,
    created_by: str,
    source_part: Part | None = None,
    target_part: Part | None = None,
) -> Alignment | None:
    """Match two ontologies of the project by words alone, and keep the easy pairs.

    Every easy pair (equal names, no rival) is kept with the relation
    "same", as proposed. No model is asked. Returns the alignment, or None
    if there is no easy pair: then nothing is kept. With a part of either
    ontology, only that part is matched, and the alignment records it.

    Raises:
        ManifestError: if the project has no ontology of one of the names.
        AlignmentError: if the two names are the same.
    """

    first, second = the_two_ontologies(workspace, source, target)
    candidates = candidates_between(
        first, second, source, target, source_part=source_part, target_part=target_part
    )

    # The reason of a pair names the words the two share.
    pairs = [
        NewPair(
            source=thing.iri,
            target=thing.easy,
            relation="same",
            found_by=BY_EQUAL_NAMES,
            reason="the same words: " + ", ".join(thing.same_words),
        )
        for thing in candidates.things
        if thing.easy is not None
    ]

    if not pairs:
        log.debug(
            "matched '%s' with '%s' by words: no pair with equal names and no rival; "
            "nothing was kept",
            source,
            target,
        )
        return None

    alignment = keep_alignment(
        workspace,
        source,
        target,
        pairs,
        method=BY_WORDS,
        created_by=created_by,
        source_root=source_part.root if source_part else "",
        source_block=source_part.block if source_part else "",
        source_part=source_part.in_words if source_part and source_part.number else "",
        target_root=target_part.root if target_part else "",
        target_block=target_part.block if target_part else "",
        target_part=target_part.in_words if target_part and target_part.number else "",
    )
    log.debug(
        "matched '%s' with '%s' by words: %d pair(s), kept as %s",
        source,
        target,
        len(alignment.pairs),
        alignment.id,
    )
    return alignment
