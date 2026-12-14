"""Candidate superclasses for a new concept: where in an ontology it may belong, by its words.

A new concept is one the ontology does not have yet: somebody wants to add
"Early Copper Age", and asks below which class it belongs. This file finds
the classes that may be its superclasses, from its labels alone. No model
is asked, and nothing is kept.

**The rule.** The words of each label are looked for in the word index
(``index.py``), which gives every class that shares a word a score from 0
to 1. A new concept seldom shares words with its superclass, and often
with the classes that will be its siblings: "Early Copper Age" shares
words with "Late Copper Age", and both belong below "Copper Age". So the
siblings speak for their superclass:

    the number of a class  =  its own score
                              + half the score of each of its direct
                                subclasses that shares words with a label

A class is a candidate if that number is above 0: it shares words itself,
or one of its direct subclasses does. The candidates come with the highest
number first. The number orders the list and is no share of anything: it
is a sum, so it can be above 1.

**Why this rule.** Tried on nine vocabularies with 5,488 classes, each
hidden in turn and looked for by its labels: this rule put a real
superclass first for 26% of them, and among the first five for 44%. The
classes that share words alone put it first for 7%, and among the first
five for 14%. For about half of the classes no rule by words finds the
superclass at all: there the hierarchy has to be walked down.

**A part of an ontology.** With ``within``, the IRIs of a part, only the
classes of that part are looked at: as candidates, and as the subclasses
that speak for them.

Example::

    hierarchy = hierarchy_of(ontology)
    found = candidate_superclasses(ontology, "periods", hierarchy, ["Early Copper Age"])
    for candidate in found.candidates:
        print(candidate.number, short_name(candidate.iri), candidate.subclasses)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from semantic_agent.debug import level_for
from semantic_agent.ontology.index import word_index_of, words_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.hierarchy import Hierarchy

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# How many candidates are given, unless the caller says otherwise.
USUAL_LIMIT = 10

# How much of a subclass's score counts for its superclass.
SHARE_OF_A_SUBCLASS = 0.5

# How many subclasses a line names; of more, the rest are counted.
MOST_SUBCLASSES_NAMED = 5


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class CandidateSuperclass:
    """One class that may be a superclass of the new concept, and why."""

    iri: str
    number: float  # what orders the list: see the top of this file

    # The score of the class's own names and labels against the new
    # concept's; 0 if it shares no word itself.
    own_score: float

    # The direct subclasses that share words with the new concept, the
    # best first. They are what speaks for the class, and what to look at
    # next: as siblings of the new concept, or as classes that belong below it.
    subclasses: tuple[str, ...]


@dataclass(frozen=True)
class CandidateSuperclasses:
    """The candidate superclasses of one new concept, the best first."""

    candidates: tuple[CandidateSuperclass, ...]  # at most as many as were asked for
    found: int  # how many there are in all


def candidate_superclasses(
    ontology: Ontology,
    name: str,
    hierarchy: Hierarchy,
    labels: Sequence[str],
    limit: int = USUAL_LIMIT,
    within: frozenset[str] | None = None,
) -> CandidateSuperclasses:
    """Find the classes of ``ontology`` that may be superclasses of a new concept.

    ``name`` is what the project calls the ontology, and ``labels`` are the
    labels of the new concept: its preferred label, and any other. At most
    ``limit`` candidates are returned, the best first. With ``within``,
    the IRIs of a part of the ontology, only classes of that part are
    looked at.
    """

    started = monotonic()
    index = word_index_of(ontology, name)

    # 1. The classes that share words with a label, each with its best score.
    scores: dict[str, float] = {}
    for label in labels:
        words = frozenset(words_of(label))
        for iri, score in index.best_scores(words).items():
            if iri not in ontology.classes or (within is not None and iri not in within):
                continue
            if score > scores.get(iri, 0.0):
                scores[iri] = score

    # 2. Each of them speaks for its direct superclasses.
    speaking_for: dict[str, list[str]] = {}
    for iri in scores:
        for above in hierarchy.parents_of(iri):
            # (A superclass may be a class the ontology only refers to and
            # does not declare: it is no candidate.)
            if above in ontology.classes and (within is None or above in within):
                speaking_for.setdefault(above, []).append(iri)

    # 3. The number of every class that shares words, or has a subclass that does.
    candidates = []
    for iri in {*scores, *speaking_for}:
        # The best subclass first; of two with the same score, by name.
        subclasses = sorted(
            speaking_for.get(iri, []),
            key=lambda below: (-scores[below], short_name(below), below),
        )
        own_score = scores.get(iri, 0.0)
        number = own_score + SHARE_OF_A_SUBCLASS * sum(scores[below] for below in subclasses)
        candidates.append(
            CandidateSuperclass(
                iri=iri, number=number, own_score=own_score, subclasses=tuple(subclasses)
            )
        )
    # The highest number first; then by name, then by IRI, so that the
    # order is always the same.
    candidates.sort(key=lambda one: (-one.number, short_name(one.iri), one.iri))

    # A step that only reads: a detail, unless it was slow.
    seconds = monotonic() - started
    log.log(
        level_for(seconds),
        "candidate superclasses in '%s' for a concept with %d label(s): %d class(es) share "
        "words, %d candidate(s), %d given (%.2f s)",
        name,
        len(labels),
        len(scores),
        len(candidates),
        min(limit, len(candidates)),
        seconds,
    )
    return CandidateSuperclasses(candidates=tuple(candidates[:limit]), found=len(candidates))


def candidate_superclasses_as_text(
    found: CandidateSuperclasses,
    ontology: Ontology,
    name: str,
    labels: Sequence[str],
    part: str = "",
) -> str:
    """Write the candidates: a line that says how many, then one line for each.

    ``name`` is what the project calls the ontology, ``labels`` are those
    of the new concept, and ``part`` names the part that was looked at, in
    words; "" for the whole.

    Example::

        periods: 3 candidate superclasses for "Early Copper Age", by its words
        1.33  class Copper_age  shares words itself; 2 subclasses share words: Late_Copper_age, ...
        0.75  class Period  3 subclasses share words: Copper_age, Early_Bronze_age, Early_Iron_age
        0.50  class Early_Bronze_age  shares words itself
    """

    where = f"{name} ({part})" if part else name
    concept = ", ".join(f'"{label}"' for label in labels)
    if not found.candidates:
        return (
            f"{where}: no candidate superclass for {concept}: no class shares a word with it, "
            "and no class has a subclass that does"
        )

    given = len(found.candidates)
    if given < found.found:
        count = f"the first {given} of {found.found} candidate superclasses"
    elif given == 1:
        count = "1 candidate superclass"
    else:
        count = f"{given} candidate superclasses"
    lines = [f"{where}: {count} for {concept}, by its words"]
    for candidate in found.candidates:
        why = _why(candidate, ontology)
        lines.append(f"{candidate.number:.2f}  class {name_in(ontology, candidate.iri)}  {why}")
    return "\n".join(lines)


def _why(candidate: CandidateSuperclass, ontology: Ontology) -> str:
    """Say why a class is a candidate: its own words, its subclasses that share words, or both."""

    reasons = []
    if candidate.own_score > 0:
        reasons.append("shares words itself")
    count = len(candidate.subclasses)
    if count:
        named = [name_in(ontology, below) for below in candidate.subclasses[:MOST_SUBCLASSES_NAMED]]
        names = ", ".join(named)
        if count > MOST_SUBCLASSES_NAMED:
            names += f" and {count - MOST_SUBCLASSES_NAMED} more"
        share = "1 subclass shares" if count == 1 else f"{count} subclasses share"
        reasons.append(f"{share} words: {names}")
    return "; ".join(reasons)
