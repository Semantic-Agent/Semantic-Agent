"""What an alignment is missing: things nobody looked at, and partners beside what is matched.

A large ontology is matched a part at a time, over hours. At the end
somebody has to be able to say what was not looked at. The program knows
it, and nobody has to write it down: every thing is in a pair, or was
looked at and found to have no partner (``Alignment.looked_at``), or was
judged one by one (the judgments that are kept), or was never looked at.

``what_became_of`` says it for every class and property of both ontologies.

``second_look`` then names what may have been missed. It does not go by
names, which were gone through already, but by the hierarchy: where *hand*
and *Hand* are a pair, the subclasses of the one that have no partner are
held against the subclasses of the other that have none, and the same for
their superclasses. That is how a *hand digit* can meet a *Finger*. On a
test set of two anatomies this put forward half of the pairs that were
still missing, where looking once more by shared words found a sixth of
them among four times as many candidates.

The command ``alignment missing`` and the tool ``find_missing`` print both
(``missing_as_text``). Nothing is asked of a model, and nothing is kept.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from semantic_agent.alignments.by_letters import candidates_of_the_whole
from semantic_agent.alignments.model import BY_A_JUDGMENT_NOT_SURE, BY_EQUAL_NAMES, SIGN_OF
from semantic_agent.alignments.parts import parts_of
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.records import short_name

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from semantic_agent.agents.judge import Judgment
    from semantic_agent.alignments.by_letters import FoundByLetters
    from semantic_agent.alignments.candidates import Part
    from semantic_agent.alignments.model import Alignment, Pair, Relation, RemovedPair
    from semantic_agent.ontology import Ontology

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# What can have become of a thing, in the order in which it is listed.
CLEAR = "clear"  # in a pair that was kept without a question
MATCHED = "matched"
NOT_SURE = "not sure"  # in a pair that the model was not sure of
IN_BOTH = "in both"  # the other ontology has the same thing, with the same IRI
NO_PARTNER = "no partner"
LOST = "lost its partner"
NOTHING_LIKE_IT = "nothing like it"
REMOVED = "removed"  # its pair was taken out, or rejected, and it has no other
NOT_LOOKED_AT = "not looked at yet"
WHAT_CAN_BECOME = (
    CLEAR,
    MATCHED,
    NOT_SURE,
    IN_BOTH,
    NO_PARTNER,
    LOST,
    NOTHING_LIKE_IT,
    REMOVED,
    NOT_LOOKED_AT,
)

# Two classes with more subclasses than this between them (the number of the
# one times that of the other) are not held against each other: the list
# would be long and say little.
_MOST_TOGETHER = 400

# How many names of one part, or beside one thing, a line gives at most.
_NAMES_SHOWN = 20


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class Became:
    """What became of one thing."""

    what: str  # one of WHAT_CAN_BECOME
    pair: Pair | None = None  # its pair, if it is in one


@dataclass(frozen=True)
class WhatBecame:
    """What became of every class and property of two ontologies."""

    # The smaller ontology is the one whose things are gone through: of
    # these it is known which were not looked at.
    small: Ontology
    large: Ontology
    small_name: str
    large_name: str
    turned: bool  # True if the smaller one is the second of the alignment
    of_small: dict[str, Became]
    of_large: dict[str, Became]

    @property
    def not_looked_at(self) -> list[str]:
        """The IRIs of the things of the smaller ontology that nobody looked at."""

        return [iri for iri, one in self.of_small.items() if one.what == NOT_LOOKED_AT]


def what_became_of(
    first: Ontology,
    second: Ontology,
    source: str,
    target: str,
    alignments: Sequence[Alignment],
    judgments: Sequence[Judgment] = (),
) -> WhatBecame:
    """Say what became of every class and property of two ontologies.

    ``alignments`` are those between the two that count: one, or all that a
    run has made. ``judgments`` are those the project keeps: a thing that
    was judged by itself ("which of these is the same?") was looked at.
    """

    size = [len(one.classes) + len(one.properties) for one in (first, second)]
    turned = size[1] < size[0]
    small, large = (second, first) if turned else (first, second)

    # What is known of a thing, the weakest first: what comes later takes its place.
    known: dict[str, Became] = {}
    things_of_small = {*small.classes, *small.properties}
    things_of_large = {*large.classes, *large.properties}
    for judgment in judgments:
        # (Only a judgment of one thing answers with the number of a candidate.)
        if len(judgment.about) < 2 or "candidate" not in judgment.answer:
            continue
        thing, *candidates = judgment.about
        if thing in things_of_small and candidates[0] in things_of_large:
            known[thing] = Became(NO_PARTNER)
        elif thing in things_of_large and candidates[0] in things_of_small:
            known.update({one: Became(NO_PARTNER) for one in candidates})
    for alignment in alignments:
        for looked in alignment.looked_at:
            known[looked.thing] = Became(looked.became)
        for removed in alignment.removed:
            known[removed.source] = known[removed.target] = Became(REMOVED)
    # (A rejected pair first, so that another pair of the same thing counts.)
    pairs = [pair for alignment in alignments for pair in alignment.pairs]
    for pair in sorted(pairs, key=lambda pair: pair.status != "rejected"):
        if pair.status == "rejected":
            what = REMOVED
        elif pair.found_by == BY_EQUAL_NAMES:
            what = CLEAR
        elif pair.found_by == BY_A_JUDGMENT_NOT_SURE:
            what = NOT_SURE
        else:
            what = MATCHED
        known[pair.source] = known[pair.target] = Became(what, pair)

    def became(iri: str, other: set[str], otherwise: str) -> Became:
        if iri in known:
            return known[iri]
        return Became(IN_BOTH) if iri in other else Became(otherwise)

    result = WhatBecame(
        small=small,
        large=large,
        small_name=target if turned else source,
        large_name=source if turned else target,
        turned=turned,
        of_small={
            iri: became(iri, things_of_large, NOT_LOOKED_AT)
            for iri in (*_in_order(small.classes), *_in_order(small.properties))
        },
        # The larger one is not gone through: what has no partner there is
        # only that.
        of_large={
            iri: became(iri, things_of_small, NO_PARTNER)
            for iri in (*_in_order(large.classes), *_in_order(large.properties))
        },
    )
    log.debug(
        "what became of '%s' and '%s': of %d thing(s) of '%s', the smaller one, %d were not "
        "looked at",
        source,
        target,
        len(result.of_small),
        result.small_name,
        len(result.not_looked_at),
    )
    return result


def turned_round(alignment: Alignment) -> Alignment:
    """Return an alignment as if it had been made in the other direction.

    For reading several alignments of the same two ontologies together. The
    result is not kept: it has the id of the one it was made from.
    """

    other_way: dict[Relation, Relation] = {
        "same": "same",
        "narrower": "broader",
        "broader": "narrower",
    }

    def turn[T: (Pair, RemovedPair)](pair: T) -> T:
        return pair.model_copy(
            update={
                "source": pair.target,
                "target": pair.source,
                "relation": other_way[pair.relation],
            }
        )

    return alignment.model_copy(
        update={
            "source": alignment.target,
            "target": alignment.source,
            "source_fingerprint": alignment.target_fingerprint,
            "target_fingerprint": alignment.source_fingerprint,
            "pairs": tuple(turn(pair) for pair in alignment.pairs),
            "removed": tuple(turn(pair) for pair in alignment.removed),
        }
    )


def _in_order(iris: Iterable[str]) -> list[str]:
    return sorted(iris, key=lambda iri: (short_name(iri), iri))


# ---------------------------------------------------------------------------
# The second look
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Beside:
    """A thing without a partner, and what stands beside the partners of its neighbours."""

    thing: str  # of the smaller ontology
    candidates: tuple[str, ...]  # things of the larger one that have no partner either
    # The pair whose subclasses (or superclasses) the thing and its candidates are.
    neighbours: tuple[str, str]
    below: bool  # True: they are subclasses of the pair; False: superclasses


def second_look(became: WhatBecame, found: FoundByLetters) -> list[Beside]:
    """Name what may have been missed: things without a partner, beside pairs that are matched.

    ``found`` are the candidates by letters of the smaller ontology in the
    larger one. A candidate that a thing had among them is left out: it was
    gone through already.
    """

    up_small, up_large = hierarchy_of(became.small), hierarchy_of(became.large)
    had = {thing.iri: {one.iri for one in thing.candidates} for thing in found.things}
    # (What was removed or rejected does not come back here either.)
    has_none = {NO_PARTNER, LOST, NOTHING_LIKE_IT, NOT_LOOKED_AT}

    def open_ones(iris: Iterable[str], side: dict[str, Became]) -> list[str]:
        return [iri for iri in iris if iri in side and side[iri].what in has_none]

    results: dict[str, Beside] = {}
    for iri, one in became.of_small.items():
        if one.pair is None or one.pair.relation != "same" or one.pair.status == "rejected":
            continue
        if iri not in became.small.classes:
            continue
        partner = one.pair.source if became.turned else one.pair.target
        for below, next_small, next_large in (
            (True, up_small.children_of(iri), up_large.children_of(partner)),
            (False, up_small.parents_of(iri), up_large.parents_of(partner)),
        ):
            if not next_small or not next_large:
                continue
            if len(next_small) * len(next_large) > _MOST_TOGETHER:
                continue
            candidates = open_ones(next_large, became.of_large)
            for thing in open_ones(next_small, became.of_small):
                new = tuple(c for c in candidates if c not in had.get(thing, ()))
                # (A thing beside several pairs is named once, where it has
                # the fewest candidates: that says the most.)
                held = results.get(thing)
                if new and (held is None or len(new) < len(held.candidates)):
                    results[thing] = Beside(thing, new, (iri, partner), below)
    in_order = [results[iri] for iri in became.of_small if iri in results]
    log.debug(
        "second look: %d thing(s) of '%s' without a partner stand beside a matched pair, with %d "
        "candidate(s)",
        len(in_order),
        became.small_name,
        sum(len(one.candidates) for one in in_order),
    )
    return in_order


def candidates_for(became: WhatBecame) -> FoundByLetters:
    """Find the candidates by letters of the smaller ontology in the larger one."""

    return candidates_of_the_whole(became.small, became.large, became.small_name, became.large_name)


# ---------------------------------------------------------------------------
# As text
# ---------------------------------------------------------------------------


def missing_as_text(
    became: WhatBecame, beside: Sequence[Beside], *, offset: int, limit: int, go_on: str
) -> str:
    """Write what was not looked at, part by part, and the second look.

    ``offset`` and ``limit`` say which things of the second look are shown:
    from which one, counted from 1, and how many. ``go_on`` says how to see
    the next ones.
    """

    small, large = became.small_name, became.large_name
    counts = Counter(one.what for one in became.of_small.values())
    in_words = ", ".join(f"{counts[what]} {what}" for what in WHAT_CAN_BECOME if counts[what])
    lines = [
        f"Of the {len(became.of_small)} classes and properties of '{small}', the smaller of the "
        f"two: {in_words}.",
        "",
    ]

    open_ones = set(became.not_looked_at)
    if not open_ones:
        lines.append("Not looked at yet: nothing. Every one of them was considered.")
    else:
        by_part = _by_part(became.small, open_ones)
        still_open = {part.number for part, _ in by_part}
        done = [part.number for part in parts_of(became.small) if part.number not in still_open]
        if done:
            lines.append(f"Done, nothing left to look at: {small} {_numbers_in_words(done)}.")
        lines.append(f"Not looked at yet: {len(open_ones)}.")
        for part, things in by_part:
            names = ", ".join(name_in(became.small, iri) for iri in things[:_NAMES_SHOWN])
            if len(things) > _NAMES_SHOWN:
                names += f" and {len(things) - _NAMES_SHOWN} more"
            lines.append(
                f"  {small} part {part.number}, {len(things)} of its {len(part.things)}: {names}"
            )
    lines.append("")

    if not beside:
        lines.append("Second look, beside the pairs that are matched: nothing more to look at.")
        return "\n".join(lines)
    shown = beside[offset - 1 : offset - 1 + limit]
    lines.append(
        f"Second look: {len(beside)} of '{small}' have no partner, but their superclass or a "
        f"subclass has one. Beside that partner stand things of '{large}' that have none either:"
    )
    for one in shown:
        candidates = ", ".join(name_in(became.large, iri) for iri in one.candidates[:_NAMES_SHOWN])
        if len(one.candidates) > _NAMES_SHOWN:
            candidates += f" and {len(one.candidates) - _NAMES_SHOWN} more"
        where = "below" if one.below else "above"
        pair = (
            f"{name_in(became.small, one.neighbours[0])} {SIGN_OF['same']} "
            f"{name_in(became.large, one.neighbours[1])}"
        )
        lines.append(f"  {name_in(became.small, one.thing)}: {candidates}  ({where} {pair})")
    last = offset - 1 + len(shown)
    if last < len(beside):
        lines.append(f"Shown: {offset} to {last} of {len(beside)}. {go_on}")
    return "\n".join(lines)


def _numbers_in_words(numbers: Sequence[int]) -> str:
    """Write the numbers of parts: ``part 2``, ``parts 2 and 5``, ``parts 1, 3 and 6 to 20``."""

    # Numbers that follow each other, three or more, are written as "6 to 20".
    groups: list[list[int]] = []
    for number in sorted(numbers):
        if groups and number == groups[-1][-1] + 1:
            groups[-1].append(number)
        else:
            groups.append([number])
    written = []
    for group in groups:
        if len(group) > 2:
            written.append(f"{group[0]} to {group[-1]}")
        else:
            written += [str(number) for number in group]
    *most, last = written
    word = "part" if len(numbers) == 1 else "parts"
    return f"{word} {', '.join(most)} and {last}" if most else f"{word} {last}"


def not_looked_at_in_words(became: WhatBecame) -> str:
    """Say in one line what was not looked at yet, by the parts; "" if there is nothing.

    Example: ``2590 of the 2754 classes and properties of 'mouse': parts 3, 4 and 6 to 20;
    of part 1, 1 of 7``.
    """

    open_ones = set(became.not_looked_at)
    if not open_ones:
        return ""
    whole, in_part = [], []
    for part, things in _by_part(became.small, open_ones):
        # What is in both ontologies needs no look, so it does not count.
        looked = [
            iri
            for iri in part.things
            if iri not in open_ones and became.of_small[iri].what != IN_BOTH
        ]
        if looked or len(things) < len(part.things):
            in_part.append(f"of part {part.number}, {len(things)} of {len(part.things)}")
        else:
            whole.append(part.number)
    places = [*([_numbers_in_words(whole)] if whole else []), *in_part]
    return (
        f"{len(open_ones)} of the {len(became.of_small)} classes and properties of "
        f"'{became.small_name}': {'; '.join(places)}"
    )


def _by_part(ontology: Ontology, things: set[str]) -> list[tuple[Part, list[str]]]:
    """Sort things into the parts of their ontology; parts that hold none of them are left out."""

    of_part: dict[int, list[str]] = defaultdict(list)
    parts = {part.number: part for part in parts_of(ontology)}
    for part in parts.values():
        of_part[part.number] = _in_order(things & part.things)
    return [(parts[number], found) for number, found in sorted(of_part.items()) if found]
