"""The tool about subsumption: what one class of an ontology is to another.

One tool:

* ``judge_subsumption``  for pairs of classes of one ontology: is the first
                         a subclass of the second, a superclass, equivalent
                         to it, or neither? (``ontology/subsumption.py``)

What the ontology states is answered from it. Everything else is asked of a
model, which costs money or the user's plan. As the two tools that judge
pairs of an alignment (``alignment_tools.py``), it is free all the same, in
every mode: a specialist's run has nobody to ask, and whoever started the
run said yes to its cost. What guards the cost is a limit: one call takes at
most ten pairs. It keeps the answers (``agents/judge.py``) and proposes
nothing, so its effect is "write": working material. Another chat program is
not offered it (``mcp_server.py``).

Which model judges, how hard it thinks and whether a kept answer is asked
again are a person's to say (``for_a_person_only`` in ``registry.py``): for
an agent the settings decide (``judge_model``, ``judge_effort``).

The terminal command ``semantic-agent subsumption NAME X Y`` runs this tool
for one pair and prints what it gives.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.tools.alignment_tools import the_judge, who_makes_it
from semantic_agent.tools.ontology_tools import find_one_thing
from semantic_agent.tools.registry import (
    Arguments,
    Tool,
    ToolContext,
    ToolError,
    for_a_person_only,
)

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from semantic_agent.ontology import Ontology

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# The most pairs in one call. Each pair that the ontology does not settle
# is a request to a model.
MOST_PAIRS = 10


class PairOfClasses(Arguments):
    """One pair of ``judge_subsumption``: a class, and the class it is held against."""

    entity: str = Field(
        description="The first class: its IRI, the last part of its IRI, or a label."
    )
    other: str = Field(description="The second class, named in the same way.")


class JudgeSubsumptionArguments(Arguments):
    ontology: str = Field(description="The name of the ontology both classes are in.")
    pairs: list[PairOfClasses] = Field(
        description=(
            "One to ten pairs. For each you are told what the first class is to the second."
        )
    )
    # Which model judges, how hard it thinks, and whether a kept answer is
    # asked again cost the user's money: a person says so, at the command.
    model: str | None = for_a_person_only(
        default=None,
        description=(
            "The name of one of the project's models, or NAME:MODEL-ID for another model "
            "that is reached the same way, to make the judgments. Leave out for the model "
            "the settings name for judgments."
        ),
    )
    effort: str | None = for_a_person_only(
        default=None,
        description=(
            "How hard that model thinks: one of the levels it takes, such as low, medium "
            "or high. Leave out for the level of the settings, or of the model's table."
        ),
    )
    anew: bool = for_a_person_only(
        default=False,
        description="True: ask the model again, also where an answer is kept already.",
    )


def judge_subsumption(context: ToolContext, arguments: JudgeSubsumptionArguments) -> str:
    """Say what the first class of each pair is to the second: by statement, or by a judgment.

    Everything is checked before anything is sent, so that a wrong name
    costs nothing.

    Raises:
        ManifestError: if the project has no ontology or no model of a name
            that is given.
        AgentError: if the model does not take the effort that is asked for.
        ToolError: if there are too many pairs, a thing is not named well or
            is no class, or a class is asked about itself.
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached.
    """

    # Imported here, not at the top: this module needs agents/judge.py,
    # which reads the tools in turn.
    from semantic_agent.ontology import subsumption
    from semantic_agent.ontology.hierarchy import hierarchy_of
    from semantic_agent.ontology.subsumption import Subsumed

    workspace = context.workspace
    workspace.require_ontology(arguments.ontology)
    ontology = workspace.load_snapshot(arguments.ontology).ontology

    count = len(arguments.pairs)
    if not 1 <= count <= MOST_PAIRS:
        msg = f"one call takes 1 to {MOST_PAIRS} pairs, and this one has {count}"
        raise ToolError(msg)

    # Every name is looked up before anything is sent. A pair is then the
    # two IRIs: the first class, and the class it is held against.
    pairs: list[tuple[str, str]] = []
    for given in arguments.pairs:
        first = _a_class(context, ontology, given.entity, arguments.ontology)
        second = _a_class(context, ontology, given.other, arguments.ontology)
        if first == second:
            msg = f"'{given.entity}' and '{given.other}' are the same class: name two classes"
            raise ToolError(msg)
        pairs.append((first, second))

    # 1. What the ontology states, pair by pair. The others are to be asked
    # about: each once, also if the call names it twice.
    hierarchy = hierarchy_of(ontology)
    answers: dict[tuple[str, str], Subsumed] = {}
    to_ask: list[tuple[str, str]] = []
    for pair in pairs:
        first, second = pair
        already = subsumption.stated(ontology, hierarchy, first, second)
        if already is not None:
            answers[pair] = Subsumed(
                first=first, second=second, relation=already.relation, how_stated=already.how
            )
        elif pair not in to_ask:
            to_ask.append(pair)

    # 2. A judgment for each of the others. The model is looked for only
    # if there is something to ask: what the ontology states needs none.
    asker = who_makes_it(context)
    by_the_model = ""
    if to_ask:
        judge = the_judge(context, arguments.model, arguments.effort)
        # Say where the classes and their labels are about to be sent,
        # before anything is sent.
        questions = "1 question" if len(to_ask) == 1 else f"{len(to_ask)} questions"
        context.show_line(f"Judging with model {judge.in_words}: {questions}.")
        judged = subsumption.judge_subsumption(
            to_ask,
            ontology,
            hierarchy,
            judge.provider,
            store=judge.store,
            model=judge.name,
            effort=judge.effort,
            asked_by=asker,
            anew=arguments.anew,
        )
        # The answers come back in the order the pairs were asked.
        for pair, answer in zip(to_ask, judged, strict=True):
            answers[pair] = answer
        ids = ", ".join(one.judgment for one in judged)
        by_the_model = f", with the model '{judge.name}' ({ids})"

    # Requests may have been made and records written: at the less detailed
    # level. (The ids are written, and not what was asked or answered.)
    asked = [answers[pair] for pair in to_ask]
    log.debug(
        "subsumption for %s: %d pair(s), %d stated in the ontology, %d new judgment(s), "
        "%d kept already%s",
        asker,
        len(pairs),
        len(pairs) - sum(1 for pair in pairs if pair in to_ask),
        sum(1 for one in asked if not one.kept_already),
        sum(1 for one in asked if one.kept_already),
        by_the_model,
    )
    return subsumption.subsumption_as_text([answers[pair] for pair in pairs], ontology)


def _a_class(context: ToolContext, ontology: Ontology, named: str, name: str) -> str:
    """Return the IRI of the class of an ontology that ``named`` names.

    ``name`` is what the project calls the ontology.

    Raises:
        ToolError: if there is no such thing, the words name several, or it
            is a property or an individual.
    """

    iri = find_one_thing(context, ontology, named, name)
    if iri not in ontology.classes:
        msg = f"'{named}' is not a class of '{name}': subsumption is asked about two classes"
        raise ToolError(msg)
    return iri


TOOLS = [
    Tool(
        name="judge_subsumption",
        group="ontology",
        # It keeps the answers of a model, as working material. Nothing is
        # proposed, and nothing leaves the project but what is sent to the model.
        effect="write",
        command="subsumption",
        description=(
            "Say what one class of an ontology is to another: subclass of it, superclass "
            "of it, equivalent to it, or neither. You give pairs of classes of one "
            "ontology, at most ten in a call. What the ontology states already is answered "
            "from it, also through classes in between and for classes declared disjoint. "
            "Every other pair is put to a model, which is shown both classes in full and "
            "answers with one of the four, whether it is sure, and why. You get one line "
            "for each pair. The answers are kept, so asking again costs nothing. Nothing "
            "is proposed and nothing is changed: to add a statement, propose it."
        ),
        parameters=JudgeSubsumptionArguments,
        handler=judge_subsumption,
    ),
]
