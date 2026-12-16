"""Judging candidates: a model is asked, thing by thing, which candidate means the same.

One judgment (``agents/judge.py``) is about one thing of the first
ontology and a few candidates of the second: the model is shown the thing
and the candidates, each as an entity card, and answers which candidate,
if any, means the same. There are two ways to ask, and both make the same
kind of judgment (``_judge_one``):

* ``judge_candidates``: every thing against the candidates that the word
  index finds for it. This is the second step of matching (the first is
  ``candidates.py``). The cards are paragraphs.
* ``judge_named``: a second opinion on the things a caller names, each
  with the candidates the caller names. One candidate makes it a pair: "is
  this the same as that?"; several make it a choice among rivals. It is
  for an agent that has read both things and cannot decide, so the cards
  are full: the judge is shown more than the agent usually reads.

**From judgments to an alignment.** ``match_by_judgments`` is the last
step of the fixed run (``alignment match A B --method judgments``): the
candidates by words, a judgment for every thing that has candidates, and
then this. It keeps a pair where the model chose a candidate: as the
same, as narrower or as broader. Of the "same" pairs it gives each thing
of the second ontology to one thing of the first only, the one whose pair
is the stronger; narrower and broader pairs stand beside them, however
many point at one thing. Asked for "same only", it leaves those two
relations out. Then it keeps the pairs as an alignment.
The order of these steps is written in code: no model decides what is
done next.

**What an agent's pairs rest on.** A judgment records which things it was
about and who was given its answer. So when an agent keeps a pair, the
program can find the judgment the pair rests on (``judgment_for``) and say
whether the pair is what the judgment said (``agrees``); the agent is not
asked to name it. ``second_opinions_asked_by`` counts the questions an
agent asked itself, for the allowance of a run.

**The loop over the things is written here, in code.** Each thing is a
request of its own with a small, fresh text. Whoever calls this, a person
or an agent, gets back one line for each thing, and not the hundreds of
cards the model was shown.

**The answer of one judgment** (``WhichIsTheSame``):

* ``candidate``: the number of the candidate chosen, or 0 for none. The
  program checks that the number names a candidate that was shown, so a
  thing that does not exist cannot be answered;
* ``relation``: same, narrower or broader;
* ``sure``: whether the model is sure. The text of the judgment says when:
  the labels and the place in the hierarchy agree, and nothing shown
  speaks against it. A missing definition alone is no reason to be unsure,
  since a thesaurus often has none;
* ``confidence``: the model's own number from 0 to 1. It is kept, and not
  used: numbers from two models are not on one scale;
* ``reason``: one sentence.

**What is asked, and what is not.** A thing with no candidate is not
asked about: there is nothing to choose from. A thing that both ontologies
have is no pair, and is not asked about either.

**The limit.** A judgment costs a request to a model. One call makes at
most ``max_new`` new judgments; an answer that is kept already does not
count, and is given whatever the limit. What was not reached is counted,
and a second call goes on where the first stopped.

**Nothing is kept as an alignment here.** The judgments are kept, each as
a record. Keeping pairs is another step: ``save_alignment``, or a run that
does all the steps.

Example::

    found = candidates_between(first, second, "cmt", "conference")
    judging = judge_candidates(
        found, first, second, provider,
        store=JudgmentStore(workspace.judgments_dir),
        model="claude", effort="medium", asked_by="command line", max_new=50,
    )
    print(judging_as_text(judging, first, second, to_go_on="..."))
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.agents.judge import judge, judgment_id
from semantic_agent.alignments.make import NewPair, keep_alignment
from semantic_agent.alignments.model import (
    BY_A_JUDGMENT,
    BY_A_JUDGMENT_AND_EQUAL_NAMES,
    BY_A_JUDGMENT_NOT_SURE,
    BY_JUDGMENTS,
    SIGN_OF,
    Relation,
    confidence_of,
)
from semantic_agent.ontology.card import card_of
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.names import name_in
from semantic_agent.prompts import read_prompt

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import datetime

    from semantic_agent.agents.judge import Judgment, JudgmentStore
    from semantic_agent.agents.provider import Provider
    from semantic_agent.alignments.candidates import Candidates, Part
    from semantic_agent.alignments.model import Alignment
    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.card import Size
    from semantic_agent.ontology.hierarchy import Hierarchy
    from semantic_agent.workspace import Workspace

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


class WhichIsTheSame(BaseModel):
    """The answer of one judgment: which candidate, if any, means the same as the thing."""

    # An unknown field in an answer is an error.
    model_config = ConfigDict(extra="forbid")

    candidate: int = Field(
        ge=0,
        description=(
            "The number of the candidate that means the same as the thing, or is the "
            "nearest to it; 0 if no candidate fits."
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
    # When to say so is a rule of the judgment's text (prompts/judge-same.md):
    # it is said in one place, so that the two cannot come to differ.
    sure: bool = Field(description="Whether you are sure, by the rule you were given.")
    confidence: float = Field(
        ge=0, le=1, description="Your own number for this answer, from 0 to 1."
    )
    reason: str = Field(description="One sentence that says why.")


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class JudgedThing:
    """One thing of the first ontology, and what the model answered about it."""

    iri: str
    sort: str  # "class" or "property"

    # The IRI of the candidate the model chose; None if it chose none.
    partner: str | None
    relation: Relation  # "same", "narrower" or "broader"
    sure: bool
    confidence: float  # the model's own number; kept, and not used
    reason: str

    judgment: str  # the id of the judgment, such as j-3f9a1c0b72
    kept_already: bool  # True if the answer was kept and nothing was sent


@dataclass(frozen=True)
class Judging:
    """What a model answered about the candidates of the things of one ontology, or a part."""

    source: str  # the name of the first ontology
    target: str  # the name of the second
    source_part: Part | None
    target_part: Part | None

    judged: tuple[JudgedThing, ...]  # in the order of the candidates

    no_candidate: int  # things that had no candidate, and were not asked about
    in_both: int  # things that both ontologies have, and were not asked about
    not_reached: int  # things with candidates that the limit left unjudged
    limit: int  # how many new judgments the call was allowed

    @property
    def with_a_partner(self) -> int:
        """How many of the judged things the model found a partner for."""

        return sum(1 for thing in self.judged if thing.partner is not None)

    @property
    def kept_already(self) -> int:
        """How many answers were kept from before, so that nothing was sent."""

        return sum(1 for thing in self.judged if thing.kept_already)


@dataclass(frozen=True)
class NamedThing:
    """One thing a caller asks a second opinion about, with the candidates the caller names."""

    iri: str  # the thing, of the first ontology
    sort: str  # "class" or "property"
    candidates: tuple[str, ...]  # the IRIs of things of the second ontology; at least one
    doubt: str  # what keeps the caller from deciding, in a sentence; "" from a person


def question_about(
    thing: str,
    candidates: Sequence[str],
    first: Ontology,
    second: Ontology,
    first_hierarchy: Hierarchy,
    second_hierarchy: Hierarchy,
    size: Size = "paragraph",
) -> str:
    """Write the question of one judgment: the thing, then its candidates, each as a card.

    ``thing`` and ``candidates`` are IRIs, of the first ontology and of the
    second. The same thing with the same candidates in the same size always
    gives the same text, so that an answer which is kept is found again.
    """

    lines = ["THE THING", card_of(first, thing, size, first_hierarchy), "", "CANDIDATES"]
    for number, candidate in enumerate(candidates, start=1):
        card = card_of(second, candidate, size, second_hierarchy)
        lines.append(f"{number}. {card}")
    return "\n".join(lines)


def _judge_one(
    question: str,
    thing: str,
    sort: str,
    candidates: Sequence[str],
    provider: Provider,
    *,
    store: JudgmentStore,
    model: str,
    effort: str | None,
    asked_by: str,
    doubt: str = "",
    anew: bool = False,
) -> JudgedThing:
    """Make one judgment about a thing and its candidates, and return what the model answered.

    ``question`` is the text of ``question_about`` for this thing and
    these candidates.
    """

    shown = len(candidates)

    def one_that_was_shown(answer: WhichIsTheSame) -> str | None:
        """Refuse a number that names no candidate of this question."""

        if answer.candidate > shown:
            return f"There are {shown} candidates; {answer.candidate} is none of them."
        return None

    answer, record, kept_already = judge(
        provider,
        read_prompt("judge-same"),
        question,
        WhichIsTheSame,
        store=store,
        model=model,
        effort=effort,
        asked_by=asked_by,
        doubt=doubt,
        about=[thing, *candidates],
        anew=anew,
        check=one_that_was_shown,
    )
    return JudgedThing(
        iri=thing,
        sort=sort,
        partner=candidates[answer.candidate - 1] if answer.candidate else None,
        relation=answer.relation,
        sure=answer.sure,
        confidence=answer.confidence,
        reason=answer.reason,
        judgment=record.id,
        kept_already=kept_already,
    )


def judge_candidates(
    candidates: Candidates,
    first: Ontology,
    second: Ontology,
    provider: Provider,
    *,
    store: JudgmentStore,
    model: str,
    effort: str | None,
    asked_by: str,
    max_new: int,
    anew: bool = False,
    report: Callable[[int, int, JudgedThing], None] | None = None,
) -> Judging:
    """Ask a model about every thing that has candidates, and return what it answered.

    ``candidates`` are those of ``first`` in ``second`` (``candidates.py``),
    for the whole of each or for a part. At most ``max_new`` new judgments
    are made; with ``anew`` every thing is asked again, a kept answer too.

    ``report`` is called with each answer as it comes: the place of its
    thing among the things that have candidates, counted from 1, how many
    those are, and the answer. That is how whoever waits is shown how far
    the work is (``progress_line``).

    Raises:
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached. What was judged
            before that is kept, and a second call goes on from there.
    """

    # The hierarchies are made once: every card asks them.
    first_hierarchy = hierarchy_of(first)
    second_hierarchy = hierarchy_of(second)

    # How many things there are to judge, for the count of a line of progress.
    to_judge = sum(1 for thing in candidates.things if thing.candidates and not thing.in_both)

    judged: list[JudgedThing] = []
    no_candidate = in_both = not_reached = made = place = 0
    for thing in candidates.things:
        if thing.in_both:
            in_both += 1
            continue
        if not thing.candidates:
            no_candidate += 1
            continue
        place += 1

        shown = [candidate.iri for candidate in thing.candidates]
        question = question_about(
            thing.iri, shown, first, second, first_hierarchy, second_hierarchy
        )
        # Would this judgment be a new one? Then it counts towards the limit.
        is_new = anew or store.find(_id_of(question, provider, effort)) is None
        if is_new and made >= max_new:
            not_reached += 1
            continue

        one = _judge_one(
            question,
            thing.iri,
            thing.sort,
            shown,
            provider,
            store=store,
            model=model,
            effort=effort,
            asked_by=asked_by,
            anew=anew,
        )
        if not one.kept_already:
            made += 1
        judged.append(one)
        if report is not None:
            report(place, to_judge, one)

    judging = Judging(
        source=candidates.source,
        target=candidates.target,
        source_part=candidates.source_part,
        target_part=candidates.target_part,
        judged=tuple(judged),
        no_candidate=no_candidate,
        in_both=in_both,
        not_reached=not_reached,
        limit=max_new,
    )
    # Requests were made and records written: at the less detailed level.
    log.debug(
        "judged the candidates of '%s' in '%s' with the model '%s': %d thing(s), %d new "
        "judgment(s), %d kept already, %d with a partner",
        judging.source,
        judging.target,
        model,
        len(judging.judged),
        made,
        judging.kept_already,
        judging.with_a_partner,
    )
    if not_reached:
        # Something was held back, and the rule that held it is named.
        log.debug(
            "%d thing(s) were not judged: the limit of %d new judgments in one call was reached",
            not_reached,
            max_new,
        )
    return judging


def questions_of(things: Sequence[NamedThing], first: Ontology, second: Ontology) -> list[str]:
    """Write the question of each thing a caller names: the thing and its candidates in full.

    Whoever calls this has checked that every IRI is a class or property of
    its ontology.
    """

    first_hierarchy = hierarchy_of(first)
    second_hierarchy = hierarchy_of(second)
    return [
        question_about(
            thing.iri, thing.candidates, first, second, first_hierarchy, second_hierarchy, "full"
        )
        for thing in things
    ]


def how_many_are_new(
    questions: Sequence[str], provider: Provider, effort: str | None, store: JudgmentStore
) -> int:
    """Count the questions that no kept judgment answers: each would be a request to the model."""

    # (A question that is asked twice in one call is one judgment: a set
    # holds each id once.)
    ids = {_id_of(question, provider, effort) for question in questions}
    return sum(1 for one in ids if store.find(one) is None)


def _id_of(question: str, provider: Provider, effort: str | None) -> str:
    """Return the id the judgment of this question has, whether it is kept yet or not.

    It is the id ``judge`` gives the judgment it makes from the same
    question, with the instructions and the form of an answer that every
    judgment of this file has (``_judge_one``). So it says, before
    anything is sent, whether an answer is kept already.
    """

    return judgment_id(
        provider.model,
        effort or "",
        read_prompt("judge-same"),
        question,
        WhichIsTheSame.model_json_schema(),
    )


def judge_named(
    things: Sequence[NamedThing],
    questions: Sequence[str],
    provider: Provider,
    *,
    store: JudgmentStore,
    model: str,
    effort: str | None,
    asked_by: str,
    anew: bool = False,
) -> tuple[JudgedThing, ...]:
    """Ask a model about the things a caller names, each with the candidates the caller names.

    ``questions`` are those of ``questions_of`` for these things. One
    judgment is made for each thing, in the order given.

    Raises:
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached. What was judged
            before that is kept.
    """

    judged = []
    for thing, question in zip(things, questions, strict=True):
        judged.append(
            _judge_one(
                question,
                thing.iri,
                thing.sort,
                thing.candidates,
                provider,
                store=store,
                model=model,
                effort=effort,
                asked_by=asked_by,
                doubt=thing.doubt,
                anew=anew,
            )
        )

    # Requests were made and records written: at the less detailed level.
    # (The ids are written, and not what was asked or answered.)
    log.debug(
        "a second opinion for %s, with the model '%s': %d question(s), %d new judgment(s), "
        "%d kept already (%s)",
        asked_by,
        model,
        len(judged),
        sum(1 for one in judged if not one.kept_already),
        sum(1 for one in judged if one.kept_already),
        ", ".join(one.judgment for one in judged),
    )
    return tuple(judged)


# ---------------------------------------------------------------------------
# From judgments to an alignment: the last step of the fixed run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Matched:
    """What matching by judgments came to: the alignment, and what was left out of it."""

    # The alignment that was kept; None if there was no pair to keep: the
    # model chose no candidate for any thing, or none as the same where
    # only "same" pairs were asked for.
    alignment: Alignment | None

    not_sure: int  # pairs that were kept though the model was not sure
    # Things for which the model chose a candidate as narrower or broader,
    # and which were left out because only "same" pairs were asked for.
    # The judgments hold them. 0 where all three relations are kept.
    left_out: int
    # Things that chose a candidate another thing has a stronger pair with:
    # each as the thing, the candidate, and the thing that kept it.
    lost: tuple[tuple[str, str, str], ...]


def match_by_judgments(
    workspace: Workspace,
    candidates: Candidates,
    judging: Judging,
    *,
    created_by: str,
    same_only: bool = False,
) -> Matched:
    """Keep as an alignment the pairs that a model chose.

    ``judging`` is what the model answered about ``candidates``, with
    every thing judged (nothing left by the limit).

    * A pair is kept where the model chose a candidate, with the relation
      it chose: same, narrower or broader. With ``same_only`` a candidate
      chosen as narrower or broader is counted and not kept.
    * How the pair was found says what speaks for it, and that sets its
      confidence (``confidence_of``): the model is sure and the pair is
      also an easy one by words; the model is sure; the model is not sure.
      Equal names speak for "same" only: a narrower or broader pair is
      never found "by a judgment and equal names".
    * One partner each, among the "same" pairs: where two things chose the
      same candidate as the same, the stronger pair keeps it: the higher
      confidence, and of two with the same confidence the one whose
      candidate has the higher score by words. Narrower and broader pairs
      do not compete: several things can be narrower than one thing.

    Raises:
        AlignmentError: if a pair is not good. Then nothing is kept.
    """

    # (a pair to keep, how strong it is) for each thing with a partner,
    # in the order the things were judged
    chosen: list[tuple[NewPair, tuple[float, float]]] = []
    left_out = 0
    for thing in judging.judged:
        if thing.partner is None:
            continue
        if thing.relation != "same" and same_only:
            left_out += 1
            continue
        its_candidates = candidates.of(thing.iri)
        assert its_candidates is not None  # (it was judged, so it has candidates)
        if not thing.sure:
            found_by = BY_A_JUDGMENT_NOT_SURE
        elif thing.relation == "same" and its_candidates.easy == thing.partner:
            found_by = BY_A_JUDGMENT_AND_EQUAL_NAMES
        else:
            found_by = BY_A_JUDGMENT
        score = next(one.score for one in its_candidates.candidates if one.iri == thing.partner)
        pair = NewPair(
            source=thing.iri,
            target=thing.partner,
            relation=thing.relation,
            found_by=found_by,
            based_on=thing.judgment,
            reason=thing.reason,
            model_confidence=thing.confidence,
        )
        chosen.append((pair, (confidence_of(found_by), score)))

    # One partner each, among the "same" pairs: of those with the same
    # target, the strongest stays.
    strongest: dict[str, tuple[NewPair, tuple[float, float]]] = {}
    for pair, strength in chosen:
        if pair.relation != "same":
            continue
        held = strongest.get(pair.target)
        if held is None or strength > held[1]:
            strongest[pair.target] = (pair, strength)

    def is_kept(pair: NewPair) -> bool:
        return pair.relation != "same" or strongest[pair.target][0] is pair

    pairs = [pair for pair, _strength in chosen if is_kept(pair)]
    lost = tuple(
        (pair.source, pair.target, strongest[pair.target][0].source)
        for pair, _strength in chosen
        if not is_kept(pair)
    )

    alignment = None
    if pairs:
        source_part, target_part = candidates.source_part, candidates.target_part
        alignment = keep_alignment(
            workspace,
            candidates.source,
            candidates.target,
            pairs,
            method=BY_JUDGMENTS,
            created_by=created_by,
            source_root=source_part.root if source_part else "",
            source_block=source_part.block if source_part else "",
            source_part=source_part.in_words if source_part and source_part.number else "",
            target_root=target_part.root if target_part else "",
            target_block=target_part.block if target_part else "",
            target_part=target_part.in_words if target_part and target_part.number else "",
        )

    matched = Matched(
        alignment=alignment,
        not_sure=sum(1 for pair in pairs if pair.found_by == BY_A_JUDGMENT_NOT_SURE),
        left_out=left_out,
        lost=lost,
    )
    # An alignment was kept, or it was decided that there is none to keep:
    # at the less detailed level.
    by_way = {
        way: sum(1 for pair in pairs if pair.found_by == way)
        for way in (BY_A_JUDGMENT_AND_EQUAL_NAMES, BY_A_JUDGMENT, BY_A_JUDGMENT_NOT_SURE)
    }
    by_relation = {
        relation: sum(1 for pair in pairs if pair.relation == relation)
        for relation in ("same", "narrower", "broader")
    }
    log.debug(
        "matched '%s' with '%s' by judgments: %d pair(s) (%s; %s); %d chosen as narrower or "
        "broader and left out%s; %d lost their partner to a stronger pair; %s",
        candidates.source,
        candidates.target,
        len(pairs),
        ", ".join(f"{count} {relation}" for relation, count in by_relation.items()),
        ", ".join(f"{count} {way}" for way, count in by_way.items()),
        left_out,
        ", since only 'same' pairs were asked for" if same_only else "",
        len(lost),
        f"kept as {alignment.id}" if alignment is not None else "nothing was kept",
    )
    return matched


# ---------------------------------------------------------------------------
# What an agent asked, and what its pairs rest on
# ---------------------------------------------------------------------------


def second_opinions_asked_by(
    asker: str, store: JudgmentStore, since: datetime | None = None
) -> list[Judgment]:
    """Return the second opinions that ``asker`` asked for: each was a request to a model.

    A second opinion is a judgment with a doubt: an agent gives one with
    every question of ``judge_named``. An answer that the asker was given
    from the store is not among them: it cost nothing. With ``since``, only
    those asked from that moment on.
    """

    return [
        one
        for one in store.all()
        if one.doubt and one.asked_by == asker and (since is None or one.asked_at >= since)
    ]


def judgment_for(
    source: str, target: str, relation: str, judgments: Sequence[Judgment]
) -> Judgment | None:
    """Return the judgment a pair rests on, among those its maker was given.

    Only a judgment of the kind "which of these is the same?" counts, that
    was about ``source`` and was shown ``target`` as a candidate. If
    several are, the one that answered what the pair says is taken; if
    none did, the latest. ``judgments`` are the oldest first. None if none
    of them was about these two things.

    (A project also keeps judgments of other kinds, such as "what is this
    class to that one?" within one ontology. They answer another question
    and say nothing about a pair between two ontologies.)
    """

    about_the_two = [
        one
        for one in judgments
        if _asks_which_is_the_same(one) and one.about[0] == source and target in one.about[1:]
    ]
    if not about_the_two:
        return None
    for one in reversed(about_the_two):
        if agrees(one, target, relation):
            return one
    return about_the_two[-1]


def _asks_which_is_the_same(judgment: Judgment) -> bool:
    """Say whether a judgment is of the kind "which of these is the same?", with its things.

    Such a judgment answers with the number of a candidate. One that was
    kept before 13 December 2026 does not record its things, and cannot be
    held against a pair.
    """

    return bool(judgment.about) and "candidate" in judgment.answer


def what_it_chose(judgment: Judgment) -> tuple[str | None, str]:
    """Return what a judgment answered: the candidate it chose, or None, and the relation.

    The candidate is given by its IRI.
    """

    number = judgment.answer.get("candidate", 0)
    if not 1 <= number < len(judgment.about):
        return None, "same"
    return judgment.about[number], judgment.answer.get("relation", "same")


def agrees(judgment: Judgment, target: str, relation: str) -> bool:
    """Say whether a pair with this target and relation is what the judgment answered.

    A judgment that cannot be held against a pair is taken to agree, so
    that no pair is marked as kept against its judgment on no evidence:
    one that does not record which things it was about (it was kept before
    13 December 2026, when that was first written down), and one of
    another kind than "which of these is the same?".
    """

    if not _asks_which_is_the_same(judgment):
        return True
    return what_it_chose(judgment) == (target, relation)


# ---------------------------------------------------------------------------
# A judging as text
# ---------------------------------------------------------------------------


def judging_as_text(
    judging: Judging,
    first: Ontology,
    second: Ontology,
    *,
    to_go_on: str,
    each_thing: bool = True,
) -> str:
    """Write what the model answered: a line of counts, then one line for each thing.

    ``to_go_on`` says how the things that the limit left out are judged:
    an option of the command for a person, an argument of the tool for a
    model. Without ``each_thing`` the lines of the things are left out:
    for a reader who was shown each answer as it came (``progress_line``).

    Example::

        cmt -> conference: 4 things judged, 2 with a partner, 2 with none; 1 had no candidate; ...
        class Author: = Regular_author  sure  "Both write a paper."  (j-3f9a1c0b72)
        class ConferenceMember: < Conference_participant  not sure  "..."  (j-81c2a0d4e6)
        class Reviewer: none  sure  "No candidate reviews papers."  (j-5e2f9c7a10)
    """

    count = len(judging.judged)
    with_one = judging.with_a_partner
    things = "1 thing judged" if count == 1 else f"{count} things judged"
    head = (
        f"{_named(judging.source, judging.source_part)} -> "
        f"{_named(judging.target, judging.target_part)}: {things}, "
        f"{with_one} with a partner, {count - with_one} with none; "
        f"{judging.no_candidate} had no candidate; "
        f"{_answers_kept(judging.kept_already)} kept already"
    )
    if judging.in_both:
        head += f"; {judging.in_both} {'is' if judging.in_both == 1 else 'are'} in both ontologies"
    lines = [head]

    if each_thing:
        lines.extend(_line_of(thing, first, second) for thing in judging.judged)

    if judging.not_reached:
        left = "1 thing was" if judging.not_reached == 1 else f"{judging.not_reached} things were"
        lines.append(
            f"{left} not judged: the limit of {judging.limit} new judgments in one call was "
            f"reached. {to_go_on}"
        )
    return "\n".join(lines)


def answers_as_text(
    judged: Sequence[JudgedThing], first: Ontology, second: Ontology, source: str, target: str
) -> str:
    """Write the answers of ``judge_named``: a line of counts, then one line for each thing.

    Example::

        cmt -> conference: 2 questions answered; 1 answer was kept already
        class Reviewer: = Referee  sure  "Both review papers."  (j-3f9a1c0b72)
        class Paper: none  not sure  "An award is not a paper."  (j-81c2a0d4e6)
    """

    count = len(judged)
    questions = "1 question answered" if count == 1 else f"{count} questions answered"
    kept = sum(1 for thing in judged if thing.kept_already)
    lines = [f"{source} -> {target}: {questions}; {_answers_kept(kept)} kept already"]
    lines.extend(_line_of(thing, first, second) for thing in judged)
    return "\n".join(lines)


def _line_of(thing: JudgedThing, first: Ontology, second: Ontology) -> str:
    """Write what the model answered about one thing, on one line."""

    # A property is named with its kind, as everywhere: "object property".
    sort = thing.sort
    if sort == "property":
        sort = f"{first.properties[thing.iri].kind} property"
    if thing.partner is None:
        chosen = "none"
    else:
        chosen = f"{SIGN_OF[thing.relation]} {name_in(second, thing.partner)}"
    sure = "sure" if thing.sure else "not sure"
    return (
        f"{sort} {name_in(first, thing.iri)}: {chosen}  {sure}  "
        f'"{thing.reason}"  ({thing.judgment})'
    )


def progress_line(
    place: int, of: int, thing: JudgedThing, first: Ontology, second: Ontology
) -> str:
    """Write one answer as a line of progress, for whoever waits while a model judges.

    ``place`` is the place of the thing among the ``of`` things that have
    candidates. The answer is written in full, as ``judging_as_text``
    writes it.

    Example::

          3 of 61  class Author: = Regular_author  sure  "Both write a paper."  (j-3f9a1c0b72)
          4 of 61  class Reviewer: none  not sure  "..."  (j-5e2f9c7a10)  (kept already)
    """

    line = f"  {place} of {of}  {_line_of(thing, first, second)}"
    if thing.kept_already:
        line += "  (kept already)"
    return line


def _answers_kept(count: int) -> str:
    """Write how many answers were kept: ``1 answer was``, ``3 answers were``."""

    return "1 answer was" if count == 1 else f"{count} answers were"


def _named(name: str, part: Part | None) -> str:
    """Name an ontology, with the part of it that was asked for: ``cmt (Person and ...)``."""

    if part is None:
        return name
    return f"{name} ({part.in_words})"
