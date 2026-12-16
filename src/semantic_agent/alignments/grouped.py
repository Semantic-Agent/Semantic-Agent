"""Matching in groups: a model is asked about ten things at a time, and only about unclear ones.

This is ``alignment match A B --method grouped``, made for large
ontologies. It stands beside the two other methods and changes neither:
``words`` asks no model (``candidates.py``), ``judgments`` asks about one
thing in each request (``judging.py``).

**The steps,** in an order that is written here in code:

1. *Who asks.* The smaller of the two sides asks for its partners in the
   larger one, a part counting as large as it is. The pairs are kept in the
   direction the caller named all the same.
2. *Find.* Ten candidates for each thing, by letters and over all its names
   (``by_letters.py``).
3. *Keep what is clear.* An easy pair (the same letters in a label of each,
   no rival anywhere in the two ontologies) is kept without a question. A
   thing whose best candidate scores below ``LEAST_LIKE`` is not asked
   about, and is named in the result.
4. *First round, "which could it be?"* Ten things in one request, each
   thing and each candidate on one line. At most two candidates are left for
   a thing, or none.
5. *Second round, "decide".* Ten things in one request, each with only the
   candidates that are left, all of them as paragraphs: the same, narrower,
   broader or none; sure or not; and why.
6. *One partner each.* Where two things chose the same partner as the same,
   the stronger pair keeps it; the other is named in the result.

A pair that was removed from the alignment before (``remove.py``) is left
out, and named. It is taken out before step 6, so that it takes no partner
from another thing.

**Why two rounds.** With everything in full, a question about ten things
holds some forty descriptions. The first round is short and easy, and the
decision is made on few candidates with their full text.

**Which things stand in one request.** Those that share candidates, since a
candidate is then described once for several things. The groups whose
candidates are close to each other come first: if the limit is reached,
what was asked about are the closest calls.

**Nothing is lost.** The pairs are kept after every request of the second
round, in a new alignment or in one that is named. Every answer is kept as
a judgment (``agents/judge.py``), so a call that reached the limit on new
judgments is gone on with by the same call: the questions come in the same
order, and what was answered costs nothing.

Example::

    plan = plan_groups(first, second, "cmt", "conference")
    print(len(plan.groups), "requests in the first round, and at most as many in the second")
    found = match_in_groups(workspace, plan, provider, store=store, model="claude", ...)
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.agents.judge import judge, judgment_id
from semantic_agent.alignments.by_letters import (
    USUAL_LIMIT_BY_LETTERS,
    candidates_by_letters,
    easy_pairs_of,
)
from semantic_agent.alignments.make import NewPair, keep_alignment, put_pairs_of_a_run
from semantic_agent.alignments.model import (
    BY_A_JUDGMENT,
    BY_A_JUDGMENT_AND_EQUAL_NAMES,
    BY_A_JUDGMENT_NOT_SURE,
    BY_EQUAL_NAMES,
    BY_GROUPS,
    USUAL_GROUP_SIZE,
    LookedAt,
    confidence_of,
)
from semantic_agent.alignments.store import AlignmentStore
from semantic_agent.ontology.card import card_of
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.records import short_name
from semantic_agent.prompts import read_prompt

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from semantic_agent.agents.judge import Judgment, JudgmentStore
    from semantic_agent.agents.provider import Provider
    from semantic_agent.alignments.by_letters import ThingByLetters
    from semantic_agent.alignments.candidates import Part
    from semantic_agent.alignments.model import Alignment, Pair, Relation
    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.card import Size
    from semantic_agent.ontology.hierarchy import Hierarchy
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# A thing is asked about if its best candidate scores at least this much.
# Measured on two test sets: a lower line brought no right pair more within
# reach, and a higher one lost some.
LEAST_LIKE = 0.2

# How many candidates of a thing the first round may leave for the second.
LEFT_FOR_A_THING = 2

# How many other names of a thing a question gives. Some thesauri have dozens.
_OTHER_NAMES_SHOWN = 5


# ---------------------------------------------------------------------------
# The answers of the two rounds
# ---------------------------------------------------------------------------


class CouldBe(BaseModel):
    """For one thing of a group: the candidates that are worth a closer look."""

    # An unknown field in an answer is an error.
    model_config = ConfigDict(extra="forbid")

    thing: int = Field(description="The number of the thing.")
    candidates: list[int] = Field(
        max_length=LEFT_FOR_A_THING,
        description=(
            "The numbers of the candidates that could mean the same, the likelier one first: "
            "at most two; an empty list if none could."
        ),
    )


class WhichCouldItBe(BaseModel):
    """The answer of the first round: one entry for each thing of the group."""

    model_config = ConfigDict(extra="forbid")

    things: list[CouldBe] = Field(description="One entry for each thing, every thing once.")


class Decided(BaseModel):
    """For one thing of a group: what was decided about it."""

    model_config = ConfigDict(extra="forbid")

    thing: int = Field(description="The number of the thing.")
    candidate: int = Field(
        description=(
            "The number of its candidate that means the same, or is the nearest to it; 0 if "
            "no candidate fits."
        ),
    )
    relation: Literal["same", "narrower", "broader"] = Field(
        default="same",
        description=(
            "What the thing is to that candidate: same; narrower (the thing is a kind of "
            "the candidate); or broader (the candidate is a kind of the thing). Leave it "
            "out when candidate is 0."
        ),
    )
    sure: bool = Field(description="Whether you are sure, by the rule you were given.")
    reason: str = Field(description="One sentence that says why.")


class WhichAreTheSame(BaseModel):
    """The answer of the second round: one entry for each thing of the group."""

    model_config = ConfigDict(extra="forbid")

    things: list[Decided] = Field(description="One entry for each thing, every thing once.")


# ---------------------------------------------------------------------------
# What there is to do, before any model is asked
# ---------------------------------------------------------------------------


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class Plan:
    """What matching two ontologies in groups comes to, before a model is asked."""

    # The two ontologies as the caller named them, and the part of each.
    source: str
    target: str
    first: Ontology
    second: Ontology
    source_part: Part | None
    target_part: Part | None

    # True if the second ontology asks for partners in the first: it is the
    # smaller one. The pairs are turned round again before they are kept.
    turned: bool

    things: int  # how many classes and properties of the asking side were looked at
    easy: tuple[ThingByLetters, ...]  # kept without a question, each with its partner
    unlike: tuple[str, ...]  # the IRIs of those that nothing resembles: not asked about
    in_both: int  # things that both ontologies have, with the same IRI

    # The requests of the first round: the things of each, all of one sort.
    groups: tuple[tuple[ThingByLetters, ...], ...]
    group_size: int

    @property
    def asking(self) -> Ontology:
        """The ontology whose things are asked about."""

        return self.second if self.turned else self.first

    @property
    def asked_in(self) -> Ontology:
        """The ontology in which their partners are looked for."""

        return self.first if self.turned else self.second

    @property
    def to_ask(self) -> int:
        """How many things a model is asked about."""

        return sum(len(group) for group in self.groups)

    @property
    def most_requests(self) -> int:
        """How many requests it takes at most: the second round is never longer than the first."""

        return 2 * len(self.groups)


def plan_groups(
    first: Ontology,
    second: Ontology,
    source: str,
    target: str,
    *,
    limit: int = USUAL_LIMIT_BY_LETTERS,
    group_size: int = USUAL_GROUP_SIZE,
    source_part: Part | None = None,
    target_part: Part | None = None,
) -> Plan:
    """Find what is clear, and put the rest into groups. No model is asked.

    ``source`` and ``target`` are the names the project gives the two
    ontologies. ``limit`` is how many candidates each thing gets at most.
    """

    def size_of(ontology: Ontology, part: Part | None) -> int:
        if part is not None:
            return len(part.things)
        return len(ontology.classes) + len(ontology.properties)

    # Of two sides that are equally large, the first asks.
    turned = size_of(second, target_part) < size_of(first, source_part)
    asking, asked_in = (second, first) if turned else (first, second)
    found = candidates_by_letters(
        asking,
        asked_in,
        target if turned else source,
        source if turned else target,
        limit,
        source_part=target_part if turned else source_part,
        target_part=source_part if turned else target_part,
    )

    # A pair that is easy within the parts can have a rival outside them. It
    # is clear only if it is easy in the two whole ontologies.
    in_the_whole = None
    if source_part is not None or target_part is not None:
        in_the_whole = easy_pairs_of(asking, asked_in)

    easy, unlike = [], []
    to_ask: dict[str, list[ThingByLetters]] = {"class": [], "property": []}
    for thing in found.things:
        if thing.in_both:
            continue
        if thing.easy and (in_the_whole is None or in_the_whole.get(thing.iri) == thing.easy):
            easy.append(thing)
        elif not thing.candidates or thing.candidates[0].score < LEAST_LIKE:
            unlike.append(thing.iri)
        else:
            to_ask[thing.sort].append(thing)

    # Classes with classes, then properties with properties.
    hierarchy = hierarchy_of(asking)
    groups = [
        *_in_groups(to_ask["class"], group_size, hierarchy),
        *_in_groups(to_ask["property"], group_size, hierarchy),
    ]
    plan = Plan(
        source=source,
        target=target,
        first=first,
        second=second,
        source_part=source_part,
        target_part=target_part,
        turned=turned,
        things=len(found.things),
        easy=tuple(easy),
        unlike=tuple(unlike),
        in_both=found.in_both,
        groups=tuple(groups),
        group_size=group_size,
    )
    # Which side asks and what is not asked about were decided here: at the
    # less detailed level.
    log.debug(
        "grouped: '%s' asks, the smaller side, with %d thing(s): %d easy, %d not asked about "
        "(nothing scores %.1f or more), %d in both, %d to ask about in %d group(s) of at most %d",
        target if turned else source,
        plan.things,
        len(easy),
        len(unlike),
        LEAST_LIKE,
        plan.in_both,
        plan.to_ask,
        len(groups),
        group_size,
    )
    return plan


def _in_groups(
    things: Sequence[ThingByLetters], size: int, hierarchy: Hierarchy
) -> list[tuple[ThingByLetters, ...]]:
    """Put things into groups of at most ``size``: those that share candidates together.

    A group begins with the next thing that is left, and takes whichever
    thing brings the fewest new candidates with it. The same things always
    give the same groups in the same order: the kept answers rest on it.
    """

    # The order in which things are taken where the candidates do not say:
    # siblings beside each other.
    in_order = sorted(
        things, key=lambda thing: (hierarchy.parents_of(thing.iri)[:1], short_name(thing.iri))
    )
    place = {thing.iri: number for number, thing in enumerate(in_order)}
    left = {thing.iri: thing for thing in in_order}
    # For each candidate, the things that have it.
    has: dict[str, list[str]] = defaultdict(list)
    for thing in in_order:
        for candidate in thing.candidates:
            has[candidate.iri].append(thing.iri)

    groups = []
    while left:
        group: list[ThingByLetters] = []
        described: set[str] = set()  # the candidates of the group so far
        # How many of its candidates a thing shares with the group.
        shared: dict[str, int] = defaultdict(int)
        while left and len(group) < size:
            near = [iri for iri in shared if iri in left]
            if near:
                taken = min(
                    near, key=lambda iri: (len(left[iri].candidates) - shared[iri], place[iri])
                )
            else:
                taken = next(iter(left))
            thing = left.pop(taken)
            group.append(thing)
            for candidate in thing.candidates:
                if candidate.iri not in described:
                    described.add(candidate.iri)
                    for other in has[candidate.iri]:
                        shared[other] += 1
        groups.append(tuple(group))

    # The closest calls first. (`sorted` leaves equal ones in their order.)
    return sorted(groups, key=_how_close, reverse=True)


def _how_close(group: Sequence[ThingByLetters]) -> float:
    """Say how close the two best candidates of the things of a group are, from 0 to 1."""

    together = 0.0
    for thing in group:
        if len(thing.candidates) > 1:
            together += thing.candidates[1].score / thing.candidates[0].score
    return together / len(group)


# ---------------------------------------------------------------------------
# The questions
# ---------------------------------------------------------------------------


def _described(ontology: Ontology, iri: str, size: Size, hierarchy: Hierarchy) -> str:
    """Describe a thing for a question: its card, and its other names, if it has any."""

    card = card_of(ontology, iri, size, hierarchy)
    record = ontology.classes.get(iri) or ontology.properties.get(iri)
    assert record is not None  # (only classes and properties are matched)
    labels = {label.text for label in record.labels}
    others = list(
        dict.fromkeys(name.text for name in record.other_names if name.text not in labels)
    )
    if not others:
        return card
    names = ", ".join(f'"{name}"' for name in others[:_OTHER_NAMES_SHOWN])
    if len(others) > _OTHER_NAMES_SHOWN:
        names += f" and {len(others) - _OTHER_NAMES_SHOWN} more"
    return f"{card}; also called {names}" if size == "line" else f"{card}\n  also called: {names}"


def _first_question(
    plan: Plan, group: Sequence[ThingByLetters], hierarchies: tuple[Hierarchy, Hierarchy]
) -> tuple[str, list[str]]:
    """Write a question of the first round, and return it with its candidates in their order."""

    # Each candidate once, in the order in which the things have them.
    candidates = list(
        dict.fromkeys(candidate.iri for thing in group for candidate in thing.candidates)
    )
    number_of = {iri: number for number, iri in enumerate(candidates, start=1)}
    lines = ["THINGS"]
    for number, thing in enumerate(group, start=1):
        lines.append(f"{number}. {_described(plan.asking, thing.iri, 'line', hierarchies[0])}")
        alike = ", ".join(str(number_of[candidate.iri]) for candidate in thing.candidates)
        lines.append(f"   written most alike: {alike}")
    lines += ["", "CANDIDATES"]
    for number, iri in enumerate(candidates, start=1):
        lines.append(f"{number}. {_described(plan.asked_in, iri, 'line', hierarchies[1])}")
    return "\n".join(lines), candidates


# A thing the first round left candidates for: the thing, and their IRIs.
_Left = tuple["ThingByLetters", tuple[str, ...]]


def _second_question(
    plan: Plan, group: Sequence[_Left], hierarchies: tuple[Hierarchy, Hierarchy]
) -> str:
    """Write a question of the second round: each thing, with its own candidates below it."""

    blocks = []
    for number, (thing, candidates) in enumerate(group, start=1):
        lines = [
            f"THING {number}",
            _described(plan.asking, thing.iri, "paragraph", hierarchies[0]),
            f"CANDIDATES FOR THING {number}",
        ]
        for place, iri in enumerate(candidates, start=1):
            lines.append(f"{place}. {_described(plan.asked_in, iri, 'paragraph', hierarchies[1])}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _every_thing_once(numbers: Iterable[int], count: int) -> str | None:
    """Say what is wrong if ``numbers`` are not 1 to ``count``, each once; None if they are."""

    given = list(numbers)
    missing = [str(number) for number in range(1, count + 1) if number not in given]
    twice = sorted({number for number in given if given.count(number) > 1})
    unknown = sorted({number for number in given if not 1 <= number <= count})
    if missing:
        return f"Things {', '.join(missing)} have no entry; every thing needs one."
    if unknown:
        return f"There are {count} things; {unknown[0]} is none of them."
    if twice:
        return f"Thing {twice[0]} has more than one entry."
    return None


# ---------------------------------------------------------------------------
# Asking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chosen:
    """One thing for which a partner was chosen, by the program or by the model."""

    thing: str
    partner: str
    relation: Relation  # what the thing is to the partner
    found_by: str
    score: float  # how alike the two are written, from 0 to 1
    reason: str
    judgment: str = ""  # the id of the judgment; "" for an easy pair


@dataclass(frozen=True)
class Grouped:
    """What matching in groups came to."""

    plan: Plan
    alignment: Alignment | None  # None if there was no pair to keep

    first_round: int  # how many questions of each round were answered
    second_round: int
    kept_already: int  # how many of those answers were kept from before
    # How many requests the others took: more than there are answers where
    # one had to be sent back for its form.
    requests: int
    limit: int  # how many new requests the call was allowed

    with_none: int  # things that were asked about and have no partner
    not_reached: int  # things that the limit left undecided
    left_out: int  # chosen as narrower or broader, where only "same" was asked for

    pairs: tuple[NewPair, ...]  # the pairs of this call, in the caller's direction
    # Pairs that were not kept, since another pair of this call is stronger:
    # each with the pair that has the partner.
    lost: tuple[tuple[NewPair, NewPair], ...]
    # Pairs that were not kept, since the alignment had another partner for
    # one of the two before: each with that pair.
    taken: tuple[tuple[NewPair, Pair], ...]
    # Pairs that were found and not kept, since they were removed from the
    # alignment before.
    removed_before: tuple[NewPair, ...]


class _Asker:
    """Asks the questions of one call, counts them, and stops at the limit."""

    def __init__(
        self,
        provider: Provider,
        *,
        store: JudgmentStore,
        model: str,
        effort: str | None,
        asked_by: str,
        max_new: int,
        anew: bool,
    ) -> None:
        self.provider = provider
        self.store = store
        self.model = model
        self.effort = effort
        self.asked_by = asked_by
        self.max_new = max_new
        self.anew = anew
        self.new = 0  # how many answers are new
        self.requests = 0  # how many requests they took: an answer can be sent back
        self.kept_already = 0  # how many answers were there before

    def ask[T: BaseModel](
        self,
        prompt: str,
        question: str,
        form: type[T],
        about: Sequence[str],
        check: Callable[[T], str | None],
    ) -> tuple[T, Judgment] | None:
        """Ask one question; None if the requests that are allowed are used up.

        (The last question that is asked can take two requests more, if its
        answer has to be sent back.)
        """

        instructions = read_prompt(prompt)
        if self.requests >= self.max_new:
            known = judgment_id(
                self.provider.model,
                self.effort or "",
                instructions,
                question,
                form.model_json_schema(),
            )
            if self.anew or self.store.find(known) is None:
                return None
        answer, record, kept_already = judge(
            self.provider,
            instructions,
            question,
            form,
            store=self.store,
            model=self.model,
            effort=self.effort,
            asked_by=self.asked_by,
            about=about,
            anew=self.anew,
            check=check,
        )
        if kept_already:
            self.kept_already += 1
        else:
            self.new += 1
            self.requests += record.tries
        return answer, record


def match_in_groups(
    workspace: Workspace,
    plan: Plan,
    provider: Provider,
    *,
    store: JudgmentStore,
    model: str,
    effort: str | None,
    asked_by: str,
    max_new: int,
    anew: bool = False,
    same_only: bool = False,
    alignment_id: str | None = None,
    report: Callable[[str], None] | None = None,
    when_kept: Callable[[Alignment], None] | None = None,
) -> Grouped:
    """Ask a model about the groups of ``plan``, and keep the pairs as they come.

    The pairs go into the alignment ``alignment_id``, which the caller has
    checked (``may_be_added_to`` in ``make.py``), or into a new one. At most
    ``max_new`` new judgments are made.

    ``report`` is given a line after each answer, for whoever waits;
    ``when_kept`` is given the alignment each time pairs were kept.

    Raises:
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached. What was decided
            before that is kept, as judgments and as pairs.
        AlignmentError: if the alignment cannot be read or written.
    """

    asker = _Asker(
        provider,
        store=store,
        model=model,
        effort=effort,
        asked_by=asked_by,
        max_new=max_new,
        anew=anew,
    )
    # The hierarchies are made once: every card asks them.
    hierarchies = (hierarchy_of(plan.asking), hierarchy_of(plan.asked_in))

    # Pairs that somebody took out of the alignment do not come back.
    removed: set[tuple[str, str]] = set()
    if alignment_id is not None:
        there = AlignmentStore(workspace.alignments_dir).get(alignment_id)
        removed = {(pair.source, pair.target) for pair in there.removed}
    left_out_again: list[Chosen] = []

    def without_the_removed(found: Sequence[Chosen]) -> list[Chosen]:
        stay: list[Chosen] = []
        for one in found:
            pair = _as_pair(plan, one)
            (left_out_again if (pair.source, pair.target) in removed else stay).append(one)
        return stay

    # What is clear is kept before anything is asked.
    chosen = without_the_removed([_an_easy_one(plan, thing) for thing in plan.easy])
    # And what was looked at and has no partner: first what is not asked about.
    without = [LookedAt(thing=iri, became="nothing like it") for iri in plan.unlike]
    alignment, taken = _keep(workspace, plan, chosen, same_only, alignment_id, asked_by, without)
    if alignment is not None and when_kept is not None:
        when_kept(alignment)

    first_round = second_round = with_none = decided = 0
    waiting: list[_Left] = []  # what the first round left, and the second has not decided
    stopped = False
    for place, group in enumerate(plan.groups, start=1):
        answered = _ask_which_it_could_be(plan, group, hierarchies, asker)
        if answered is None:
            stopped = True
            break
        left, judgment = answered
        first_round += 1
        left_over = {thing.iri for thing, _ in left}
        without += [
            LookedAt(thing=thing.iri, became="no partner")
            for thing in group
            if thing.iri not in left_over
        ]
        with_none += len(group) - len(left)
        decided += len(group) - len(left)
        waiting += left
        if report is not None:
            report(
                f"  first round, {place} of {len(plan.groups)}: {len(group)} things, "
                f"{len(left)} with a candidate left  ({judgment})"
            )

        # The second round follows as soon as a group is full, and when the
        # classes, or the properties, are through: the two are never mixed.
        last = place == len(plan.groups)
        sort_ends = last or plan.groups[place][0].sort != group[0].sort
        while len(waiting) >= plan.group_size or (waiting and sort_ends):
            now, rest = waiting[: plan.group_size], waiting[plan.group_size :]
            decisions = _ask_to_decide(plan, now, hierarchies, asker)
            if decisions is None:
                stopped = True
                break
            waiting = rest
            second_round += 1
            decided += len(now)
            with_none += len(now) - len(decisions)
            with_one = {one.thing for one in decisions}
            without += [
                LookedAt(thing=thing.iri, became="no partner")
                for thing, _ in now
                if thing.iri not in with_one
            ]
            chosen += without_the_removed(decisions)
            alignment, taken = _keep(
                workspace,
                plan,
                chosen,
                same_only,
                alignment.id if alignment is not None else alignment_id,
                asked_by,
                without,
            )
            if alignment is not None and when_kept is not None:
                when_kept(alignment)
            if report is not None:
                report(
                    f"  second round, {second_round}: {len(now)} things decided, "
                    f"{len(decisions)} with a partner"
                )
        if stopped:
            break

    # (The last group can have left nothing for the second round: what came
    # of it is kept here.)
    if alignment is not None:
        alignment, taken = _keep(
            workspace, plan, chosen, same_only, alignment.id, asked_by, without
        )
    pairs, lost = _one_partner_each(plan, chosen, same_only)
    not_there = {(pair.source, pair.target) for pair, _ in taken}
    found = Grouped(
        plan=plan,
        alignment=alignment,
        first_round=first_round,
        second_round=second_round,
        kept_already=asker.kept_already,
        requests=asker.requests,
        limit=max_new,
        with_none=with_none,
        not_reached=plan.to_ask - decided,
        left_out=sum(1 for one in chosen if same_only and one.relation != "same"),
        pairs=tuple(pair for pair in pairs if (pair.source, pair.target) not in not_there),
        lost=tuple(lost),
        taken=tuple(taken),
        removed_before=tuple(_as_pair(plan, one) for one in left_out_again),
    )
    # Requests were made and records written: at the less detailed level.
    log.debug(
        "grouped '%s' with '%s' with the model '%s': %d question(s) in the first round and %d in "
        "the second, %d of them new in %d request(s), %d answer(s) kept already; %d pair(s), %d "
        "with none, %d "
        "lost to a stronger pair, %d whose partner was taken before, %d removed before; %s",
        plan.source,
        plan.target,
        model,
        first_round,
        second_round,
        asker.new,
        asker.requests,
        asker.kept_already,
        len(found.pairs),
        with_none,
        len(lost),
        len(taken),
        len(left_out_again),
        f"kept in {alignment.id}" if alignment is not None else "nothing was kept",
    )
    if found.not_reached:
        # Something was held back, and the rule that held it is named.
        log.debug(
            "%d thing(s) were not decided: the limit of %d new judgments in one call was reached",
            found.not_reached,
            max_new,
        )
    return found


def _ask_which_it_could_be(
    plan: Plan,
    group: Sequence[ThingByLetters],
    hierarchies: tuple[Hierarchy, Hierarchy],
    asker: _Asker,
) -> tuple[list[_Left], str] | None:
    """Ask a question of the first round. Return what is left, and the judgment's id.

    None if the limit does not allow the question.
    """

    question, candidates = _first_question(plan, group, hierarchies)

    def check(answer: WhichCouldItBe) -> str | None:
        wrong = _every_thing_once((one.thing for one in answer.things), len(group))
        if wrong is not None:
            return wrong
        for one in answer.things:
            for number in one.candidates:
                if not 1 <= number <= len(candidates):
                    return f"There are {len(candidates)} candidates; {number} is none of them."
        return None

    about = [*(thing.iri for thing in group), *candidates]
    asked = asker.ask("group-could-be", question, WhichCouldItBe, about, check)
    if asked is None:
        return None
    answer, record = asked
    left_for = {
        one.thing: tuple(dict.fromkeys(candidates[number - 1] for number in one.candidates))
        for one in answer.things
    }
    left = [
        (thing, left_for[number]) for number, thing in enumerate(group, start=1) if left_for[number]
    ]
    log.debug(
        "first round %s: %d thing(s), %d candidate(s); %d thing(s) have one left",
        record.id,
        len(group),
        len(candidates),
        len(left),
    )
    return left, record.id


def _ask_to_decide(
    plan: Plan,
    group: Sequence[_Left],
    hierarchies: tuple[Hierarchy, Hierarchy],
    asker: _Asker,
) -> list[Chosen] | None:
    """Ask a question of the second round. Return the things that have a partner.

    None if the limit does not allow the question.
    """

    question = _second_question(plan, group, hierarchies)

    def check(answer: WhichAreTheSame) -> str | None:
        wrong = _every_thing_once((one.thing for one in answer.things), len(group))
        if wrong is not None:
            return wrong
        for one in answer.things:
            count = len(group[one.thing - 1][1])
            if not 0 <= one.candidate <= count:
                return (
                    f"Thing {one.thing} has {count} candidate(s); {one.candidate} is none of them."
                )
        return None

    about = [iri for thing, candidates in group for iri in (thing.iri, *candidates)]
    asked = asker.ask("group-decide", question, WhichAreTheSame, about, check)
    if asked is None:
        return None
    answer, record = asked

    chosen = []
    for one in sorted(answer.things, key=lambda one: one.thing):
        if not one.candidate:
            continue
        thing, candidates = group[one.thing - 1]
        partner = candidates[one.candidate - 1]
        # (The first round may name a candidate that was shown for another
        # thing. Such a one has no score here.)
        alike = next((one for one in thing.candidates if one.iri == partner), None)
        score = alike.score if alike is not None else 0.0
        if not one.sure:
            found_by = BY_A_JUDGMENT_NOT_SURE
        elif (
            one.relation == "same"
            and alike is not None
            and alike.score == 1.0
            and not alike.other_name
        ):
            found_by = BY_A_JUDGMENT_AND_EQUAL_NAMES
        else:
            found_by = BY_A_JUDGMENT
        chosen.append(
            Chosen(
                thing=thing.iri,
                partner=partner,
                relation=one.relation,
                found_by=found_by,
                score=score,
                reason=one.reason,
                judgment=record.id,
            )
        )
    log.debug(
        "second round %s: %d thing(s) decided, %d with a partner, %d of them not sure",
        record.id,
        len(group),
        len(chosen),
        sum(1 for one in chosen if one.found_by == BY_A_JUDGMENT_NOT_SURE),
    )
    return chosen


# ---------------------------------------------------------------------------
# From what was chosen to pairs that are kept
# ---------------------------------------------------------------------------


def _an_easy_one(plan: Plan, thing: ThingByLetters) -> Chosen:
    assert thing.easy is not None  # (only easy things are handed in)
    return Chosen(
        thing=thing.iri,
        partner=thing.easy,
        relation="same",
        found_by=BY_EQUAL_NAMES,
        score=1.0,
        reason="the same letters in a label of each, and no rival",
    )


# What a thing is to its partner, seen from the partner.
_SEEN_FROM_THE_OTHER: dict[Relation, Relation] = {
    "same": "same",
    "narrower": "broader",
    "broader": "narrower",
}


def _as_pair(plan: Plan, one: Chosen) -> NewPair:
    """Make a pair of what was chosen, in the direction the caller named."""

    return NewPair(
        source=one.partner if plan.turned else one.thing,
        target=one.thing if plan.turned else one.partner,
        relation=_SEEN_FROM_THE_OTHER[one.relation] if plan.turned else one.relation,
        found_by=one.found_by,
        based_on=one.judgment,
        reason=one.reason,
    )


def _one_partner_each(
    plan: Plan, chosen: Sequence[Chosen], same_only: bool
) -> tuple[list[NewPair], list[tuple[NewPair, NewPair]]]:
    """Make pairs of what was chosen: those to keep, and those that lost their partner.

    Among the "same" pairs each partner goes to one thing: the one whose
    pair has the higher confidence, and of two with the same the one that is
    written more alike. Narrower and broader pairs do not compete.
    """

    wanted = [one for one in chosen if one.relation == "same" or not same_only]
    strongest: dict[str, Chosen] = {}
    for one in wanted:
        if one.relation != "same":
            continue
        held = strongest.get(one.partner)
        if held is None or (confidence_of(one.found_by), one.score) > (
            confidence_of(held.found_by),
            held.score,
        ):
            strongest[one.partner] = one

    pairs, lost = [], []
    for one in wanted:
        if one.relation == "same" and strongest[one.partner] is not one:
            lost.append((_as_pair(plan, one), _as_pair(plan, strongest[one.partner])))
        else:
            pairs.append(_as_pair(plan, one))
    return pairs, lost


def _keep(
    workspace: Workspace,
    plan: Plan,
    chosen: Sequence[Chosen],
    same_only: bool,
    alignment_id: str | None,
    created_by: str,
    without: Sequence[LookedAt],
) -> tuple[Alignment | None, list[tuple[NewPair, Pair]]]:
    """Keep the pairs of this call as they are now, in a new alignment or in the one named.

    All pairs of the call are handed in each time, since a later answer can
    take a partner from an earlier one. Returns the alignment, or None if
    there is neither one nor a pair to make one of; and the pairs whose
    partner the alignment had for another thing before. ``without`` are the
    things that were looked at and have no partner; they are recorded.
    """

    pairs, lost = _one_partner_each(plan, chosen, same_only)

    def asks(pair: NewPair) -> str:
        """Return the thing of a pair that asked for a partner."""

        return pair.target if plan.turned else pair.source

    # A thing that was held against a part of the other ontology only was not
    # looked at: its partner can stand elsewhere. Nothing is said of it then.
    asked_in_a_part = (plan.source_part if plan.turned else plan.target_part) is not None
    looked_at = [
        *without,
        *(LookedAt(thing=asks(pair), became="lost its partner") for pair, _ in lost),
        # Where only "same" was asked for, a thing that is narrower or
        # broader than another has no partner.
        *(
            LookedAt(thing=one.thing, became="no partner")
            for one in chosen
            if same_only and one.relation != "same"
        ),
    ]
    if alignment_id is not None:
        return put_pairs_of_a_run(
            workspace,
            alignment_id,
            plan.first,
            plan.second,
            pairs,
            judgments={one.judgment for one in chosen if one.judgment},
            source_part=plan.source_part,
            target_part=plan.target_part,
            looked_at=None if asked_in_a_part else looked_at,
        )
    if not pairs:
        return None, []
    source_part, target_part = plan.source_part, plan.target_part
    alignment = keep_alignment(
        workspace,
        plan.source,
        plan.target,
        pairs,
        method=BY_GROUPS,
        created_by=created_by,
        source_root=source_part.root if source_part else "",
        source_block=source_part.block if source_part else "",
        source_part=source_part.in_words if source_part and source_part.number else "",
        target_root=target_part.root if target_part else "",
        target_block=target_part.block if target_part else "",
        target_part=target_part.in_words if target_part and target_part.number else "",
        looked_at=() if asked_in_a_part else looked_at,
    )
    return alignment, []
