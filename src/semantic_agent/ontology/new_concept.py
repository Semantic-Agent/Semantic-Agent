"""A new concept, and what it is to a class of an ontology: by a model's judgment.

A new concept is one the ontology does not have yet: a label, and a
definition if there is one. Whoever places it has to decide below which
class it belongs. Where that cannot be decided by reading, a model is
asked: is the new concept a subclass of this class, a superclass of it,
equivalent to it, or neither? (``judge_new_concept``.)

It is the judgment of ``subsumption.py`` with one difference: the first of
the two is no class of the ontology, so it has no card. The question shows
its label and its definition instead, and says that the ontology does not
have it. What the model is told is the same text
(``prompts/judge-subclass.md``), and its answer has the same form.

The four answers, read for a new concept:

* ``subclass``    the class is a superclass of the new concept: the
                  concept may be put below it;
* ``superclass``  the class belongs below the new concept;
* ``equivalent``  the ontology has the concept already: this class;
* ``neither``     the class is neither.

Each class is one question and one request to the model. The answer is
checked and kept (``agents/judge.py``), so asking again costs nothing.
Nothing is proposed here.

This file is not read when the package ``ontology`` is: it needs
``agents/judge.py``, which reads that package in turn. Whoever uses it
imports it by its full name.

Example::

    concept = NewConcept(label="Early Copper Age", definition="The first part of the Copper Age.")
    judged = judge_new_concept(
        concept, [copper_age, bronze_age], ontology, hierarchy_of(ontology), provider,
        store=JudgmentStore(workspace.judgments_dir),
        model="claude", effort=None, asked_by="command line", doubt="",
    )
    print(new_concept_as_text(concept, judged, ontology, "periods"))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from semantic_agent.agents.judge import judge, judgment_id
from semantic_agent.ontology.card import card_of
from semantic_agent.ontology.names import name_in
from semantic_agent.ontology.subsumption import IN_WORDS, Subsumption, WhatItIsTo
from semantic_agent.prompts import read_prompt

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Sequence

    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.agents.provider import Provider
    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.hierarchy import Hierarchy


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class NewConcept:
    """A concept that an ontology does not have yet."""

    label: str
    definition: str = ""  # "" if none is given


@dataclass(frozen=True)
class JudgedAgainst:
    """What a model answered: what the new concept is to one class."""

    candidate: str  # the IRI of the class it was held against
    relation: Subsumption  # what the new concept is to that class
    sure: bool
    confidence: float  # the model's own number; kept, and not used
    reason: str

    judgment: str  # the id of the judgment, such as j-3f9a1c0b72
    kept_already: bool  # True if the answer was kept and nothing was sent


def question_about(
    concept: NewConcept, ontology: Ontology, hierarchy: Hierarchy, candidate: str
) -> str:
    """Write the question of one judgment: the new concept, and the class as a full card.

    The same concept and the same class always give the same text, so that
    an answer which is kept is found again.
    """

    return "\n".join(
        [
            "THE FIRST CLASS",
            "A new concept, which the ontology does not have yet.",
            f"label: {concept.label}",
            f"definition: {concept.definition or 'none is given'}",
            "",
            "THE SECOND CLASS",
            card_of(ontology, candidate, "full", hierarchy),
        ]
    )


def how_many_are_new(
    questions: Sequence[str], provider: Provider, effort: str | None, store: JudgmentStore
) -> int:
    """Count the questions that no kept judgment answers: each would be a request to the model."""

    # The id is the one `judge` gives a judgment of this file: the same
    # model, effort, instructions, question and form of an answer. (A
    # question that stands twice is one judgment: a set holds each id once.)
    instructions = read_prompt("judge-subclass")
    form = WhatItIsTo.model_json_schema()
    ids = {
        judgment_id(provider.model, effort or "", instructions, question, form)
        for question in questions
    }
    return sum(1 for one in ids if store.find(one) is None)


def judge_new_concept(
    concept: NewConcept,
    candidates: Sequence[str],
    ontology: Ontology,
    hierarchy: Hierarchy,
    provider: Provider,
    *,
    store: JudgmentStore,
    model: str,
    effort: str | None,
    asked_by: str,
    doubt: str,
    anew: bool = False,
) -> list[JudgedAgainst]:
    """Ask a model what a new concept is to each class of ``candidates``, in the order given.

    Each candidate is the IRI of a class of ``ontology``, and one request
    to the model. ``doubt`` is what kept the asker from deciding: it goes
    into each record and is not sent. It is also what marks the judgment as
    a second opinion, which counts against an agent's allowance.

    Raises:
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached. What was judged
            before that is kept.
    """

    instructions = read_prompt("judge-subclass")

    judged = []
    for candidate in candidates:
        answer, record, kept_already = judge(
            provider,
            instructions,
            question_about(concept, ontology, hierarchy, candidate),
            WhatItIsTo,
            store=store,
            model=model,
            effort=effort,
            asked_by=asked_by,
            doubt=doubt,
            about=[candidate],
            anew=anew,
        )
        judged.append(
            JudgedAgainst(
                candidate=candidate,
                relation=answer.relation,
                sure=answer.sure,
                confidence=answer.confidence,
                reason=answer.reason,
                judgment=record.id,
                kept_already=kept_already,
            )
        )
    return judged


def new_concept_as_text(
    concept: NewConcept, judged: Sequence[JudgedAgainst], ontology: Ontology, name: str
) -> str:
    """Write what the new concept is to each class: a line of counts, then one line for each.

    ``name`` is what the project calls the ontology.

    Example::

        periods: 2 questions answered; 0 answers were kept already
        new concept "Early Copper Age": subclass of Copper_age  sure  "..."  (j-3f9a1c0b72)
        new concept "Early Copper Age": neither subclass nor superclass of Bronze_age  sure
            "..."  (j-81c2a0d4e6)                                     (all on one line)
    """

    count = len(judged)
    questions = "1 question answered" if count == 1 else f"{count} questions answered"
    kept = sum(1 for one in judged if one.kept_already)
    answers = "1 answer was" if kept == 1 else f"{kept} answers were"
    lines = [f"{name}: {questions}; {answers} kept already"]
    for one in judged:
        sure = "sure" if one.sure else "not sure"
        lines.append(
            f'new concept "{concept.label}": {IN_WORDS[one.relation]} '
            f'{name_in(ontology, one.candidate)}  {sure}  "{one.reason}"  ({one.judgment})'
        )
    return "\n".join(lines)
