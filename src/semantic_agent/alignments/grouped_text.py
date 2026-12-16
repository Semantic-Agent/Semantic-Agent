"""Write what matching in groups comes to, as text for a person or a model to read.

``plan_as_text`` is for a dry run: what would be asked. ``grouped_as_text``
is for a run: a few lines of counts, and then only the things to look at.
A part can give a hundred pairs, and an agent that works through twenty
parts would fill its conversation with them; they are in the alignment.
What is named is what someone should decide: the pairs the model was not
sure of, each with its number in the alignment, those that lost their
partner, and the things that were not asked about.

The work itself is in ``grouped.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from semantic_agent.alignments.model import BY_A_JUDGMENT_NOT_SURE, SIGN_OF
from semantic_agent.ontology.names import name_in

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.alignments.candidates import Part
    from semantic_agent.alignments.grouped import Grouped, Plan
    from semantic_agent.alignments.make import NewPair
    from semantic_agent.alignments.model import Pair


def _count(number: int, one: str, several: str) -> str:
    """Write a number with its word: ``1 pair``, ``3 pairs``."""

    return f"1 {one}" if number == 1 else f"{number} {several}"


def _head(plan: Plan) -> str:
    """Name the two ontologies, and say which of them asks and what was clear about it."""

    def named(name: str, part: Part | None) -> str:
        return f"{name} ({part.in_words})" if part is not None else name

    asks = plan.target if plan.turned else plan.source
    line = (
        f"{named(plan.source, plan.source_part)} -> {named(plan.target, plan.target_part)}, "
        f"grouped: {_count(plan.things, 'class or property', 'classes and properties')} of "
        f"'{asks}', the smaller side: {len(plan.easy)} clear, {plan.to_ask} to ask about, "
        f"{len(plan.unlike)} that nothing resembles"
    )
    if plan.in_both:
        line += f", {plan.in_both} in both ontologies"
    return line


def _not_asked(plan: Plan) -> list[str]:
    """Name the things that were not asked about, on one line; no line if there are none."""

    if not plan.unlike:
        return []
    names = ", ".join(name_in(plan.asking, iri) for iri in plan.unlike)
    return [f"Not asked about, since nothing is written like them: {names}"]


def plan_as_text(plan: Plan, limit: int) -> str:
    """Say what a run would ask, without asking it.

    Example::

        periods -> ages, grouped: 271 classes and properties of 'periods', the smaller
        side: 69 clear, 160 to ask about, 42 that nothing resembles
        Requests: 16 in the first round and at most 16 in the second, in groups of 10; one
        call makes at most 50.
        Nothing was asked and nothing was kept.
    """

    rounds = len(plan.groups)
    if rounds:
        requests = (
            f"Requests: {rounds} in the first round and at most {rounds} in the second, in "
            f"groups of {plan.group_size}; one call makes at most {limit}."
        )
    else:
        requests = "Requests: none."
    return "\n".join(
        [_head(plan), requests, "Nothing was asked and nothing was kept.", *_not_asked(plan)]
    )


def grouped_as_text(found: Grouped, *, go_on: str | None) -> str:
    """Say what a run came to: the counts, then the things to look at.

    ``go_on`` says how to go on with a run that reached its limit, in words
    for whoever reads it; None if everything was decided.

    Example::

        periods -> ages, grouped: 271 classes and properties of 'periods', ...
        28 answers, 3 of them kept already; 119 pairs (110 same, 6 narrower, 3 broader), 1 of
        them not sure; 41 with none
        Not sure, look at these:
          87  Wrack = wreck  "Both name a sunken ship."
        Lost their partner to a stronger pair:
          Schiffswrack = wreck; kept is Wrack = wreck
    """

    plan = found.plan

    def in_short(pair: NewPair | Pair) -> str:
        """Write a pair by its names: ``Wrack = wreck``."""

        return (
            f"{name_in(plan.first, pair.source)} {SIGN_OF[pair.relation]} "
            f"{name_in(plan.second, pair.target)}"
        )

    answers = found.first_round + found.second_round
    relations = ", ".join(
        f"{sum(1 for pair in found.pairs if pair.relation == relation)} {relation}"
        for relation in ("same", "narrower", "broader")
    )
    not_sure = [pair for pair in found.pairs if pair.found_by == BY_A_JUDGMENT_NOT_SURE]
    # Said only where it is more than one for each new answer.
    new = answers - found.kept_already
    again = f" in {found.requests} requests" if found.requests > new else ""
    counts = (
        f"{_count(answers, 'answer', 'answers')}{again}, {found.kept_already} of them kept "
        f"already; "
        f"{_count(len(found.pairs), 'pair', 'pairs')} ({relations}), {len(not_sure)} of them not "
        f"sure; {found.with_none} with none"
    )
    if found.left_out:
        counts += f"; {found.left_out} chosen as narrower or broader and left out"
    lines = [_head(plan), counts]

    if found.not_reached:
        lines.append(
            f"Not decided yet: {_count(found.not_reached, 'thing', 'things')}, since the limit of "
            f"{found.limit} new judgments in one call was reached. What is decided is kept: "
            f"{go_on} to go on."
        )
    if not_sure and found.alignment is not None:
        # With its number in the alignment, by which a pair can be removed.
        number_of = {
            (pair.source, pair.target): number
            for number, pair in enumerate(found.alignment.pairs, start=1)
        }
        lines.append("Not sure, look at these:")
        for pair in not_sure:
            number = number_of.get((pair.source, pair.target), "-")
            lines.append(f'  {number:>4}  {in_short(pair)}  "{pair.reason}"')
    if found.lost:
        lines.append("Lost their partner to a stronger pair:")
        lines += [f"  {in_short(pair)}; kept is {in_short(held)}" for pair, held in found.lost]
    if found.taken:
        lines.append("Not kept, since the alignment has another partner already:")
        lines += [f"  {in_short(pair)}; there is {in_short(held)}" for pair, held in found.taken]
    if found.removed_before:
        lines.append("Not kept, since they were removed from the alignment before:")
        lines += [f"  {in_short(pair)}" for pair in found.removed_before]
    lines += _not_asked(plan)
    if found.alignment is None:
        lines.append(
            "There is no pair: no alignment was kept, so nothing records that these were looked "
            "at. Once there is an alignment, match them into it: what was answered costs nothing."
        )
    return "\n".join(lines)
