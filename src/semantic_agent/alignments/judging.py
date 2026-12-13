"""Judging candidates: a model is asked, thing by thing, which candidate means the same.

This is the second step of matching (the first is ``candidates.py``). For
each class and property that has candidates, one judgment is made
(``agents/judge.py``): the model is shown the thing and its candidates,
each as an entity card in a paragraph, and answers which candidate, if any,
means the same.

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
from semantic_agent.alignments.model import SIGN_OF
from semantic_agent.ontology.card import card_of
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.names import name_in
from semantic_agent.prompts import read_prompt

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.agents.provider import Provider
    from semantic_agent.alignments.candidates import Candidates, CandidatesOf, Part
    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.hierarchy import Hierarchy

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
    relation: str  # "same", "narrower" or "broader"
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


def question_about(
    thing: CandidatesOf,
    first: Ontology,
    second: Ontology,
    first_hierarchy: Hierarchy,
    second_hierarchy: Hierarchy,
) -> str:
    """Write the question of one judgment: the thing, then its candidates, each as a card.

    The same thing with the same candidates always gives the same text, so
    that an answer which is kept is found again.
    """

    lines = ["THE THING", card_of(first, thing.iri, "paragraph", first_hierarchy), "", "CANDIDATES"]
    for number, candidate in enumerate(thing.candidates, start=1):
        card = card_of(second, candidate.iri, "paragraph", second_hierarchy)
        lines.append(f"{number}. {card}")
    return "\n".join(lines)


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
) -> Judging:
    """Ask a model about every thing that has candidates, and return what it answered.

    ``candidates`` are those of ``first`` in ``second`` (``candidates.py``),
    for the whole of each or for a part. At most ``max_new`` new judgments
    are made; with ``anew`` every thing is asked again, a kept answer too.

    Raises:
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached. What was judged
            before that is kept, and a second call goes on from there.
    """

    instructions = read_prompt("judge-same")
    form = WhichIsTheSame.model_json_schema()
    # The hierarchies are made once: every card asks them.
    first_hierarchy = hierarchy_of(first)
    second_hierarchy = hierarchy_of(second)

    judged: list[JudgedThing] = []
    no_candidate = in_both = not_reached = made = 0
    for thing in candidates.things:
        if thing.in_both:
            in_both += 1
            continue
        if not thing.candidates:
            no_candidate += 1
            continue

        question = question_about(thing, first, second, first_hierarchy, second_hierarchy)
        # Would this judgment be a new one? Then it counts towards the limit.
        its_id = judgment_id(provider.model, effort or "", instructions, question, form)
        is_new = anew or store.find(its_id) is None
        if is_new and made >= max_new:
            not_reached += 1
            continue

        shown = len(thing.candidates)

        def one_that_was_shown(answer: WhichIsTheSame, shown: int = shown) -> str | None:
            """Refuse a number that names no candidate of this question."""

            if answer.candidate > shown:
                return f"There are {shown} candidates; {answer.candidate} is none of them."
            return None

        answer, record, kept_already = judge(
            provider,
            instructions,
            question,
            WhichIsTheSame,
            store=store,
            model=model,
            effort=effort,
            asked_by=asked_by,
            anew=anew,
            check=one_that_was_shown,
        )
        if not kept_already:
            made += 1
        partner = thing.candidates[answer.candidate - 1].iri if answer.candidate else None
        judged.append(
            JudgedThing(
                iri=thing.iri,
                sort=thing.sort,
                partner=partner,
                relation=answer.relation,
                sure=answer.sure,
                confidence=answer.confidence,
                reason=answer.reason,
                judgment=record.id,
                kept_already=kept_already,
            )
        )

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


# ---------------------------------------------------------------------------
# A judging as text
# ---------------------------------------------------------------------------


def judging_as_text(judging: Judging, first: Ontology, second: Ontology, *, to_go_on: str) -> str:
    """Write what the model answered: a line of counts, then one line for each thing.

    ``to_go_on`` says how the things that the limit left out are judged:
    an option of the command for a person, an argument of the tool for a
    model.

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

    for thing in judging.judged:
        # A property is named with its kind, as everywhere: "object property".
        sort = thing.sort
        if sort == "property":
            sort = f"{first.properties[thing.iri].kind} property"
        if thing.partner is None:
            chosen = "none"
        else:
            chosen = f"{SIGN_OF[thing.relation]} {name_in(second, thing.partner)}"
        sure = "sure" if thing.sure else "not sure"
        lines.append(
            f"{sort} {name_in(first, thing.iri)}: {chosen}  {sure}  "
            f'"{thing.reason}"  ({thing.judgment})'
        )

    if judging.not_reached:
        left = "1 thing was" if judging.not_reached == 1 else f"{judging.not_reached} things were"
        lines.append(
            f"{left} not judged: the limit of {judging.limit} new judgments in one call was "
            f"reached. {to_go_on}"
        )
    return "\n".join(lines)


def _answers_kept(count: int) -> str:
    """Write how many answers were kept: ``1 answer was``, ``3 answers were``."""

    return "1 answer was" if count == 1 else f"{count} answers were"


def _named(name: str, part: Part | None) -> str:
    """Name an ontology, with the part of it that was asked for: ``cmt (Person and ...)``."""

    if part is None:
        return name
    return f"{name} ({part.in_words})"
