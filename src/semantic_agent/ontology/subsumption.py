"""Subsumption: what one class of an ontology is to another, by statement or by judgment.

The question is "is X a subclass of Y?", asked about two classes of one
ontology. The answer is the relation of the first class to the second, one
of four:

* ``subclass``    every instance of the first is an instance of the second;
* ``superclass``  the reverse;
* ``equivalent``  the two have the same instances;
* ``neither``     some instance of each is not an instance of the other.

It is answered in two ways, in this order:

1. **From the ontology, where it states the answer** (``stated``). The
   first is a subclass of the second if the second is among its
   superclasses, directly or through classes in between. Two classes the
   ontology declares equivalent are equivalent. Two that it declares
   disjoint, themselves or through their superclasses, are neither. No
   model is asked for what is written down already.
2. **By a judgment, for everything else** (``judge_subsumption``): a model
   is shown both classes as full cards and answers with one of the four
   words, whether it is sure, and a sentence of reason. The answer is
   checked and kept (``agents/judge.py``), so asking again costs nothing.

Whoever asks does the two in that order: ``stated`` for each pair, and
``judge_subsumption`` for the pairs it left open (see ``judge_subsumption``
in ``tools/subsumption_tools.py``).

**Nothing is proposed here.** A judgment is kept as a record; turning
judgments into proposals to add statements is another step
(``missing_subsumptions.py``).

This file is not read when the package ``ontology`` is: it needs
``agents/judge.py``, which reads that package in turn. Whoever uses it
imports it by its full name.

Example::

    hierarchy = hierarchy_of(ontology)
    already = stated(ontology, hierarchy, author, person)
    # Stated(relation="subclass", how="stated in the ontology")

    judged = judge_subsumption(
        [(co_author, author)], ontology, hierarchy, provider,
        store=JudgmentStore(workspace.judgments_dir),
        model="claude", effort=None, asked_by="command line",
    )
    print(subsumption_as_text(judged, ontology))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.agents.judge import judge, judgment_id
from semantic_agent.ontology.card import card_of
from semantic_agent.ontology.names import name_in
from semantic_agent.prompts import read_prompt

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.agents.provider import Provider
    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.hierarchy import Hierarchy

# What the first class is to the second.
Subsumption = Literal["subclass", "superclass", "equivalent", "neither"]

# Each relation in the words of ontology engineering, as it stands in front
# of the second class's name: "Author: subclass of Person".
IN_WORDS: dict[str, str] = {
    "subclass": "subclass of",
    "superclass": "superclass of",
    "equivalent": "equivalent to",
    "neither": "neither subclass nor superclass of",
}


class WhatItIsTo(BaseModel):
    """The answer of one judgment: what the first class is to the second."""

    # An unknown field in an answer is an error.
    model_config = ConfigDict(extra="forbid")

    relation: Subsumption = Field(
        description=(
            "What the first class is to the second: subclass, superclass, equivalent, or neither."
        )
    )
    # When to say so is a rule of the judgment's text (prompts/judge-subclass.md).
    sure: bool = Field(description="Whether you are sure, by the rule you were given.")
    confidence: float = Field(
        ge=0, le=1, description="Your own number for this answer, from 0 to 1."
    )
    reason: str = Field(description="One sentence that says why.")


# `frozen=True` makes the objects read-only after they are created.
@dataclass(frozen=True)
class Stated:
    """What an ontology itself says one class is to another."""

    relation: Subsumption
    how: str  # in words, for whoever asked: "stated in the ontology, through Person"


@dataclass(frozen=True)
class Subsumed:
    """What one class is to another, and where the answer comes from."""

    first: str  # the IRI of the first class
    second: str  # the IRI of the second
    relation: Subsumption

    # From the ontology: how it states the answer, in words. "" if a model answered.
    how_stated: str = ""

    # From a model: whether it is sure, its own number (kept, and not
    # used), its reason, the id of the judgment, and whether the answer was
    # kept already. All empty where the ontology states the answer.
    sure: bool = True
    confidence: float | None = None
    reason: str = ""
    judgment: str = ""
    kept_already: bool = False


def stated(ontology: Ontology, hierarchy: Hierarchy, first: str, second: str) -> Stated | None:
    """Return what the ontology states the first class is to the second; None if it is silent.

    Looked at in this order: equivalent (each is among the other's
    superclasses, or the ontology declares the two equivalent by name);
    subclass and superclass (through any number of classes in between);
    neither (declared disjoint, themselves or through their superclasses).
    """

    above_first = hierarchy.ancestors_of(first)
    above_second = hierarchy.ancestors_of(second)

    # Equivalent: a ring of subclass statements, or a statement that names
    # the other class. (An equivalence to a formula, such as "Author and
    # (writes some Paper)", says nothing about another named class.)
    if second in above_first and first in above_second:
        return Stated("equivalent", "stated in the ontology: each is a subclass of the other")
    for one, other in ((first, second), (second, first)):
        for expression in ontology.classes[one].equivalent_to:
            if expression.kind == "named" and expression.iri == other:
                return Stated("equivalent", "stated in the ontology")

    if second in above_first:
        return Stated("subclass", _how_it_is_reached(ontology, hierarchy, first, second))
    if first in above_second:
        return Stated("superclass", _how_it_is_reached(ontology, hierarchy, second, first))

    # Declared disjoint: no instance of the one is an instance of the
    # other, so neither is a subclass of the other. Disjointness is
    # inherited: what holds for a superclass holds for its subclasses.
    for one in (first, *above_first):
        for other in (second, *above_second):
            if _declared_disjoint(ontology, one, other):
                if (one, other) == (first, second):
                    return Stated("neither", "stated in the ontology: declared disjoint")
                names = f"{name_in(ontology, one)} and {name_in(ontology, other)}"
                return Stated("neither", f"stated in the ontology: {names} are declared disjoint")
    return None


def _declared_disjoint(ontology: Ontology, one: str, other: str) -> bool:
    """Say whether the ontology declares two classes disjoint, on either of the two.

    (A superclass may be a class the ontology only refers to and does not
    declare: it then has no record, and nothing is declared on it.)
    """

    record_of_one = ontology.classes.get(one)
    record_of_other = ontology.classes.get(other)
    on_one = record_of_one is not None and other in record_of_one.disjoint_with
    on_other = record_of_other is not None and one in record_of_other.disjoint_with
    return on_one or on_other


def _how_it_is_reached(ontology: Ontology, hierarchy: Hierarchy, below: str, above: str) -> str:
    """Say how ``below`` is a subclass of ``above``: directly, or through which class."""

    parents = hierarchy.parents_of(below)
    if above in parents:
        return "stated in the ontology"
    # One of its direct superclasses leads there: name the first that does.
    for parent in parents:
        if above in hierarchy.ancestors_of(parent):
            return f"stated in the ontology, through {name_in(ontology, parent)}"
    return "stated in the ontology"


def question_about(ontology: Ontology, hierarchy: Hierarchy, first: str, second: str) -> str:
    """Write the question of one judgment: the two classes, each as a full card.

    The same two classes always give the same text, so that an answer which
    is kept is found again.
    """

    return "\n".join(
        [
            "THE FIRST CLASS",
            card_of(ontology, first, "full", hierarchy),
            "",
            "THE SECOND CLASS",
            card_of(ontology, second, "full", hierarchy),
        ]
    )


def judge_subsumption(
    pairs: Sequence[tuple[str, str]],
    ontology: Ontology,
    hierarchy: Hierarchy,
    provider: Provider,
    *,
    store: JudgmentStore,
    model: str,
    effort: str | None,
    asked_by: str,
    anew: bool = False,
    max_new: int | None = None,
    report: Callable[[int, Subsumed], None] | None = None,
) -> list[Subsumed]:
    """Ask a model what the first class of each pair is to the second, in the order given.

    Each pair is two IRIs of classes of ``ontology``, and one request to
    the model. Whoever calls this has taken out the pairs the ontology
    states (``stated``): those need no model.

    With ``max_new``, at most that many new judgments are made: an answer
    that is kept already does not count. A pair beyond the limit is not
    judged and not among what is returned, so that fewer answers than
    pairs says the limit was reached.

    ``report`` is called with each answer as it comes, and with the place
    of its pair among ``pairs``, counted from 1: that is how whoever waits
    is shown how far the work is (``progress_line``).

    Raises:
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached. What was judged
            before that is kept.
    """

    instructions = read_prompt("judge-subclass")
    form = WhatItIsTo.model_json_schema()

    judged = []
    made = 0
    for place, (first, second) in enumerate(pairs, start=1):
        question = question_about(ontology, hierarchy, first, second)
        if max_new is not None:
            # Would this judgment be a new one? Then it counts towards the
            # limit. (The id is the one `judge` gives it: the same model,
            # effort, instructions, question and form of an answer.)
            its_id = judgment_id(provider.model, effort or "", instructions, question, form)
            is_new = anew or store.find(its_id) is None
            if is_new and made >= max_new:
                continue
        answer, record, kept_already = judge(
            provider,
            instructions,
            question,
            WhatItIsTo,
            store=store,
            model=model,
            effort=effort,
            asked_by=asked_by,
            about=[first, second],
            anew=anew,
        )
        one = Subsumed(
            first=first,
            second=second,
            relation=answer.relation,
            sure=answer.sure,
            confidence=answer.confidence,
            reason=answer.reason,
            judgment=record.id,
            kept_already=kept_already,
        )
        judged.append(one)
        if not kept_already:
            made += 1
        if report is not None:
            report(place, one)
    return judged


def progress_line(place: int, of: int, answer: Subsumed, ontology: Ontology) -> str:
    """Write one answer as a line of progress, for whoever waits while a model judges.

    ``place`` is the place of the pair among the ``of`` pairs of the call.
    The answer is written in full, as ``subsumption_as_text`` writes it.

    Example::

          3 of 108  class Co_author: subclass of Author  sure  "..."  (j-3f9a1c0b72)
          4 of 108  class Paper: neither subclass nor superclass of Person  not sure  "..."
              (j-81c2a0d4e6)  (kept already)                        (all on one line)
    """

    line = f"  {place} of {of}  {_line_of(answer, ontology)}"
    if answer.kept_already:
        line += "  (kept already)"
    return line


def subsumption_as_text(answered: Sequence[Subsumed], ontology: Ontology) -> str:
    """Write what each first class is to its second, one line for each pair.

    Example::

        class Co_author: subclass of Author  sure  "A co-author is an author."  (j-3f9a1c0b72)
        class Author: subclass of Person  stated in the ontology
    """

    return "\n".join(_line_of(one, ontology) for one in answered)


def _line_of(answer: Subsumed, ontology: Ontology) -> str:
    """Write what the first class of one pair is to the second, and where the answer is from."""

    said = (
        f"class {name_in(ontology, answer.first)}: {IN_WORDS[answer.relation]} "
        f"{name_in(ontology, answer.second)}"
    )
    if answer.how_stated:
        return f"{said}  {answer.how_stated}"
    sure = "sure" if answer.sure else "not sure"
    return f'{said}  {sure}  "{answer.reason}"  ({answer.judgment})'
