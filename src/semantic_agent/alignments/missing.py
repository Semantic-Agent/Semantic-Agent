"""What an alignment is missing: things nobody looked at, and partners beside what is matched.

A large ontology is matched a part at a time, over hours. At the end
somebody has to be able to say what was not looked at. The program knows
it, and nobody has to write it down: every thing is in a pair, or was
looked at and found to have no partner (``Alignment.looked_at``), or was
judged one by one (the judgments that are kept), or was never looked at. It
counts as looked at only if its partner was looked for in the whole of the
other ontology: one that was held against a part may have it elsewhere.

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
CHOSEN = "chosen, not kept"  # a judgment chose a partner for it, and no pair was kept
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
    CHOSEN,
    NOT_LOOKED_AT,
)

# What a thing is without a partner can still be given one by a second look.
_WITHOUT_A_PARTNER = frozenset({NO_PARTNER, LOST, NOTHING_LIKE_IT, CHOSEN, NOT_LOOKED_AT})

# Below two classes with more subclasses without a partner than this between
# them (the number of the one times that of the other), the subclasses are
# not listed with each other: the list would be long and say little. Which
# classes these are is said.
_MOST_TOGETHER = 400

# How many names of one part, or beside one thing, a line gives at most.
_NAMES_SHOWN = 20


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class Became:
    """What became of one thing."""

    what: str  # one of WHAT_CAN_BECOME
    # Its pair, if it is in one. Of several, one that says "same" comes
    # first, then the one that was made last.
    pair: Pair | None = None
    # If it was judged by itself: the candidates that were shown for it, and
    # the one that was chosen, if one was.
    shown: tuple[str, ...] = ()
    chosen: str = ""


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

    # Imported here, not at the top: that file reads the agents, which read
    # this package in turn.
    from semantic_agent.alignments.judging import what_it_chose

    size = [len(one.classes) + len(one.properties) for one in (first, second)]
    turned = size[1] < size[0]
    small, large = (second, first) if turned else (first, second)

    # What is known of the things of each ontology, the weakest first: what
    # comes later takes its place. The two are kept apart, since a thing can
    # be in both, with the same IRI.
    of_first: dict[str, Became] = {}
    of_second: dict[str, Became] = {}
    in_first = {*first.classes, *first.properties}
    in_second = {*second.classes, *second.properties}

    # 1. What was judged by itself ("which of these is the same?"). Only the
    #    thing that was asked about was looked at, and not its candidates.
    for judgment in judgments:
        if len(judgment.about) < 2 or "candidate" not in judgment.answer:
            continue  # a question of another kind, or about many things
        thing, *shown = judgment.about
        partner, _relation = what_it_chose(judgment)
        became = Became(CHOSEN if partner else NO_PARTNER, shown=tuple(shown), chosen=partner or "")
        if thing in in_first and in_second.issuperset(shown):
            of_first[thing] = became
        elif thing in in_second and in_first.issuperset(shown):
            of_second[thing] = became

    # 2. What was looked at in groups and has no partner, and what was taken out.
    for alignment in alignments:
        for looked in alignment.looked_at:
            if looked.thing not in in_second:
                of_first[looked.thing] = Became(looked.became)
            elif looked.thing not in in_first:
                of_second[looked.thing] = Became(looked.became)
        for removed in alignment.removed:
            of_first[removed.source] = of_second[removed.target] = Became(REMOVED)

    # 3. The pairs. A rejected one says the least, and "same" the most.
    def says(pair: Pair) -> int:
        return 0 if pair.status == "rejected" else 2 if pair.relation == "same" else 1

    for pair in sorted((pair for one in alignments for pair in one.pairs), key=says):
        if pair.status == "rejected":
            what = REMOVED
        elif pair.found_by == BY_EQUAL_NAMES:
            what = CLEAR
        elif pair.found_by == BY_A_JUDGMENT_NOT_SURE:
            what = NOT_SURE
        else:
            what = MATCHED
        of_first[pair.source] = of_second[pair.target] = Became(what, pair)

    def of_all(
        ontology: Ontology, known: dict[str, Became], other: set[str], otherwise: str
    ) -> dict[str, Became]:
        """Say it for every thing of one ontology; ``otherwise``: of which nothing is known."""

        return {
            iri: known.get(iri) or Became(IN_BOTH if iri in other else otherwise)
            for iri in (*_in_order(ontology.classes), *_in_order(ontology.properties))
        }

    of_small, of_large = (of_second, of_first) if turned else (of_first, of_second)
    not_in_small, not_in_large = (in_first, in_second) if turned else (in_second, in_first)
    result = WhatBecame(
        small=small,
        large=large,
        small_name=target if turned else source,
        large_name=source if turned else target,
        turned=turned,
        of_small=of_all(small, of_small, not_in_small, NOT_LOOKED_AT),
        # The larger one is not gone through: what has no partner there is
        # only that.
        of_large=of_all(large, of_large, not_in_large, NO_PARTNER),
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


@dataclass(frozen=True)
class SecondLook:
    """What may have been missed, and where there was too much to list."""

    things: tuple[Beside, ...]
    # The matched pairs (a thing of the smaller ontology and its partner) that
    # have too many neighbours without a partner, with how many on each side,
    # and whether these are subclasses (True) or superclasses.
    too_many: tuple[tuple[str, str, int, int, bool], ...]


def second_look(became: WhatBecame, found: FoundByLetters) -> SecondLook:
    """Name what may have been missed: things without a partner, beside pairs that are matched.

    ``found`` are the candidates by letters of the smaller ontology in the
    larger one. A candidate that a thing was held against already is left
    out: those by letters for a thing that was asked about in a group, and
    those that were shown for one that was judged by itself. A thing that
    nobody was asked about has been held against nothing.
    """

    up_small, up_large = hierarchy_of(became.small), hierarchy_of(became.large)
    by_letters = {thing.iri: {one.iri for one in thing.candidates} for thing in found.things}

    def held_against(thing: str) -> set[str]:
        one = became.of_small[thing]
        if one.shown:
            return set(one.shown)
        return by_letters.get(thing, set()) if one.what in (NO_PARTNER, LOST) else set()

    # (What was removed or rejected does not come back here either.)
    def open_ones(iris: Iterable[str], side: dict[str, Became]) -> list[str]:
        return [iri for iri in iris if iri in side and side[iri].what in _WITHOUT_A_PARTNER]

    results: dict[str, Beside] = {}
    too_many = []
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
            things = open_ones(next_small, became.of_small)
            candidates = open_ones(next_large, became.of_large)
            if len(things) * len(candidates) > _MOST_TOGETHER:
                too_many.append((iri, partner, len(things), len(candidates), below))
                continue
            for thing in things:
                before = held_against(thing)
                new = tuple(candidate for candidate in candidates if candidate not in before)
                # (A thing beside several pairs is named once, where it has
                # the fewest candidates: that says the most.)
                held = results.get(thing)
                if new and (held is None or len(new) < len(held.candidates)):
                    results[thing] = Beside(thing, new, (iri, partner), below)
    in_order = tuple(results[iri] for iri in became.of_small if iri in results)
    log.debug(
        "second look: %d thing(s) of '%s' without a partner stand beside a matched pair, with %d "
        "candidate(s); beside %d pair(s) there are too many to list",
        len(in_order),
        became.small_name,
        sum(len(one.candidates) for one in in_order),
        len(too_many),
    )
    return SecondLook(things=in_order, too_many=tuple(too_many))


def candidates_for(became: WhatBecame) -> FoundByLetters:
    """Find the candidates by letters of the smaller ontology in the larger one."""

    return candidates_of_the_whole(became.small, became.large, became.small_name, became.large_name)


# ---------------------------------------------------------------------------
# As text
# ---------------------------------------------------------------------------


def missing_as_text(
    became: WhatBecame, look: SecondLook, *, offset: int, limit: int, go_on: str
) -> str:
    """Write what was not looked at, part by part, and the second look.

    ``offset`` and ``limit`` say which things of the second look are shown:
    from which one, counted from 1, and how many. ``go_on`` says how to see
    the next ones.
    """

    small, large = became.small_name, became.large_name
    if not became.of_small:
        return f"'{small}' has no class and no property: there is nothing to match."

    counts = Counter(one.what for one in became.of_small.values())
    in_words = ", ".join(f"{counts[what]} {what}" for what in WHAT_CAN_BECOME if counts[what])
    lines = [
        f"Of the {len(became.of_small)} classes and properties of '{small}', the smaller of the "
        f"two: {in_words}.",
        "",
        *_not_looked_at_as_lines(became),
    ]

    # A partner that a model chose and that nobody kept is the first thing
    # somebody may have missed.
    chosen = [(iri, one.chosen) for iri, one in became.of_small.items() if one.chosen]
    chosen = [(iri, partner) for iri, partner in chosen if became.of_small[iri].what == CHOSEN]
    if chosen:
        lines += ["", f"Chosen by a model in a judgment, and not kept as a pair: {len(chosen)}."]
        lines += [
            f"  {name_in(became.small, iri)} and {name_in(became.large, partner)}"
            for iri, partner in chosen[:_NAMES_SHOWN]
        ]
        if len(chosen) > _NAMES_SHOWN:
            lines.append(f"  and {len(chosen) - _NAMES_SHOWN} more")

    def pair_in_words(one: str, partner: str) -> str:
        return f"{name_in(became.small, one)} {SIGN_OF['same']} {name_in(became.large, partner)}"

    lines.append("")
    if not look.things and not look.too_many:
        lines.append("Second look, beside the pairs that are matched: nothing more to look at.")
        return "\n".join(lines)
    if look.things:
        shown = look.things[offset - 1 : offset - 1 + limit]
        lines.append(
            f"Second look: {len(look.things)} of '{small}' have no partner, but their superclass "
            f"or a subclass has one. Beside that partner stand things of '{large}' that have none "
            "either:"
        )
        for one in shown:
            candidates = _names(became.large, one.candidates)
            where = "below" if one.below else "above"
            lines.append(
                f"  {name_in(became.small, one.thing)}: {candidates}  "
                f"({where} {pair_in_words(*one.neighbours)})"
            )
        last = offset - 1 + len(shown)
        if last < len(look.things):
            lines.append(f"Shown: {offset} to {last} of {len(look.things)}. {go_on}")
    if look.too_many:
        lines.append(
            "Not listed, since too many without a partner stand side by side (things of "
            f"'{small}' and of '{large}'):"
        )
        for iri, partner, of_small, of_large, below in look.too_many[:_NAMES_SHOWN]:
            where = "below" if below else "above"
            lines.append(f"  {where} {pair_in_words(iri, partner)}: {of_small} and {of_large}")
        if len(look.too_many) > _NAMES_SHOWN:
            lines.append(f"  and beside {len(look.too_many) - _NAMES_SHOWN} more pairs")
    return "\n".join(lines)


def _names(ontology: Ontology, iris: Sequence[str]) -> str:
    """Name some things in a row, the first twenty of them."""

    names = ", ".join(name_in(ontology, iri) for iri in iris[:_NAMES_SHOWN])
    more = len(iris) - _NAMES_SHOWN
    return f"{names} and {more} more" if more > 0 else names


def _not_looked_at_as_lines(became: WhatBecame) -> list[str]:
    """Write which parts are done, and what was not looked at in the others.

    A part of which nothing was looked at is only named by its number: what
    is in it, the list of parts says. Where some of it was, the rest is named.
    """

    open_ones = set(became.not_looked_at)
    if not open_ones:
        return ["Not looked at yet: nothing. Every one of them was considered."]
    whole, in_part = _open_parts(became)
    still_open = {*whole, *(part.number for part, _ in in_part)}
    done = [part.number for part in parts_of(became.small) if part.number not in still_open]
    lines = []
    if done:
        lines.append(
            f"Done, nothing left to look at: {became.small_name} {_numbers_in_words(done)}."
        )
    lines.append(f"Not looked at yet: {len(open_ones)}.")
    if whole:
        lines.append(f"  nothing of {became.small_name} {_numbers_in_words(whole)}")
    for part, things in in_part:
        lines.append(
            f"  {became.small_name} part {part.number}, {len(things)} of its {len(part.things)}: "
            f"{_names(became.small, things)}"
        )
    return lines


def _open_parts(became: WhatBecame) -> tuple[list[int], list[tuple[Part, list[str]]]]:
    """Return the numbers of the parts of which nothing was looked at, and the others that are open.

    Each of the others comes with the things in it that were not looked at.
    """

    open_ones = set(became.not_looked_at)
    whole, in_part = [], []
    for part, things in _by_part(became.small, open_ones):
        # (What is in both ontologies needs no look.)
        looked_at = [
            iri
            for iri in part.things
            if iri not in open_ones and became.of_small[iri].what != IN_BOTH
        ]
        if looked_at:
            in_part.append((part, things))
        else:
            whole.append(part.number)
    return whole, in_part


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

    open_ones = became.not_looked_at
    if not open_ones:
        return ""
    whole, in_part = _open_parts(became)
    places = [_numbers_in_words(whole)] if whole else []
    places += [
        f"of part {part.number}, {len(things)} of {len(part.things)}" for part, things in in_part
    ]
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
