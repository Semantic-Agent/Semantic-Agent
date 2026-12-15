"""The tools about subsumption: what one class of an ontology is to another, and what is missing.

Five tools:

* ``find_subsumption_candidates``  the pairs of classes of one ontology in
                         which the first may be a subclass of the second, by
                         their words. No model is asked.
                         (``ontology/missing_subsumptions.py``)
* ``find_candidate_superclasses``  for a new concept, given by its labels:
                         the classes of one ontology that may be its
                         superclasses, by its words. No model is asked.
                         (``ontology/candidate_superclasses.py``)
* ``judge_subsumption``  for pairs of classes of one ontology: is the first
                         a subclass of the second, a superclass, equivalent
                         to it, or neither? (``ontology/subsumption.py``)
* ``judge_new_concept``  a second opinion for whoever places a new concept:
                         what the concept is to one or more classes of the
                         ontology. (``ontology/new_concept.py``)
* ``propose_subsumptions``  the work of ``find_subsumption_candidates`` and
                         of ``judge_subsumption`` in a row, for every
                         candidate, and then a proposal for each subclass
                         statement that comes of it: what the ontology
                         lacks, put to the user. The steps are always the
                         same, whatever the model answers.

``find_subsumption_candidates`` and ``find_candidate_superclasses`` only
read. They and ``propose_subsumptions`` work on a whole ontology or on a
part of it: a class with all its descendants (``root``), or the classes a
block is about (``block``). A pair belongs to a part where both its classes
do.

``judge_subsumption`` answers from the ontology what the ontology states.
Everything else is asked of a model, which costs money or the user's plan.
As the two tools that judge pairs of an alignment (``alignment_tools.py``),
it is free all the same, in every mode: a specialist's run has nobody to
ask, and whoever started the run said yes to its cost. What guards the cost
is a limit: one call takes at most ten pairs. It keeps the answers
(``agents/judge.py``) and proposes nothing, so its effect is "write":
working material.

``propose_subsumptions`` asks a model too, about every candidate, and is
free as well. Its limit is that of matching by judgments: one call makes at
most so many new judgments (``max_judgments`` in the settings). A call that
reaches the limit keeps its judgments and proposes nothing: only when every
candidate is judged can a statement that follows from the others be left
out. The next call goes on. What it makes are proposals, one for each
statement, each waiting for a person's yes: its effect is "propose".

``judge_new_concept`` is for an agent that has read a class and cannot
decide whether a new concept belongs below it: it asks about exactly the
classes it names, says what its doubt is, and gets advice. It has the
allowance of ``judge_pairs`` (``alignment_tools.py``): so many second
opinions in a run, or in a chat for one message (``max_questions``).

Another chat program is offered none of the three that ask a model
(``mcp_server.py``). Which model judges, how hard it thinks, whether a kept
answer is asked again, and the limit of one call are a person's to say
(``for_a_person_only`` in ``registry.py``): for an agent the settings decide
(``judge_model``, ``judge_effort``, ``max_judgments``).

The terminal commands ``semantic-agent subsumption candidates NAME``,
``subsumption superclasses NAME LABEL``, ``subsumption judge NAME X Y`` and
``subsumption propose NAME`` run these tools and print what they give
(``cli_subsumption.py``). ``subsumption judge`` stands for two: with
``--new LABEL`` it runs ``judge_new_concept``, and without it
``judge_subsumption``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import Field

from semantic_agent.debug import DETAIL
from semantic_agent.errors import SemanticAgentError
from semantic_agent.ontology import OntologyError, read_turtle
from semantic_agent.ontology.candidate_superclasses import (
    USUAL_LIMIT,
    candidate_superclasses,
    candidate_superclasses_as_text,
)
from semantic_agent.ontology.hierarchy import hierarchy_of
from semantic_agent.ontology.index import words_of
from semantic_agent.ontology.names import name_in
from semantic_agent.proposals import ProposalStore, propose_add
from semantic_agent.tools.alignment_tools import (
    has_an_allowance,
    questions_left,
    the_judge,
    the_part,
    who_makes_it,
)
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
    from rdflib import Graph

    from semantic_agent.alignments import Part
    from semantic_agent.ontology import Ontology
    from semantic_agent.ontology.formulas import Triple
    from semantic_agent.ontology.hierarchy import Hierarchy
    from semantic_agent.ontology.missing_subsumptions import Statement, Statements
    from semantic_agent.ontology.subsumption import Subsumed
    from semantic_agent.proposals import Proposal

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# find_subsumption_candidates
# ---------------------------------------------------------------------------


class PartOfOneOntology(Arguments):
    """An ontology, and the two arguments that name a part of it."""

    ontology: str = Field(description="The name of the ontology.")
    root: str | None = Field(
        default=None,
        description=(
            "A class of the ontology. Only pairs of that class and its descendants are "
            "looked at. Leave out for the whole ontology."
        ),
    )
    block: str | None = Field(
        default=None,
        description=(
            "The id of a block of the ontology, such as b-0d0162bffa. Only pairs of the "
            "classes the block is about are looked at."
        ),
    )


class FindSubsumptionCandidatesArguments(PartOfOneOntology):
    pass


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class _LookedAt:
    """The ontology a call names, as it is now, and the part of it that is looked at."""

    ontology: Ontology
    hierarchy: Hierarchy
    part: Part | None  # None for the whole ontology

    @property
    def within(self) -> frozenset[str] | None:
        """The IRIs of the part; None for the whole ontology."""

        return self.part.things if self.part is not None else None

    @property
    def part_in_words(self) -> str:
        """Which part it is, such as ``Person and its descendants``; "" for the whole."""

        return self.part.in_words if self.part is not None else ""


def _what_is_looked_at(
    context: ToolContext, name: str, root: str | None, block: str | None
) -> _LookedAt:
    """Load the ontology called ``name``, and find the part of it that a root or a block names.

    Raises:
        ManifestError: if the project has no ontology of that name.
        ToolError: if the part is not named well (see ``the_part`` in
            ``alignment_tools.py``).
    """

    workspace = context.workspace
    workspace.require_ontology(name)
    ontology = workspace.load_snapshot(name).ontology
    part = the_part(context, ontology, name, root, block, "the ontology")
    return _LookedAt(ontology=ontology, hierarchy=hierarchy_of(ontology), part=part)


def _with_why_there_is_no_pair(text: str, looked_at: _LookedAt) -> str:
    """Add to ``text``, which says that no candidate pair was found, why not: if it can be said.

    A root that has no subclasses names a part of one class, which can
    hold no pair. A second line says so, and what to name instead. In
    every other case the text comes back as it is.
    """

    part = looked_at.part
    if part is None or not part.root or looked_at.hierarchy.descendants_of(part.root):
        return text
    return (
        f"{text}\n{part.root_name} has no subclasses: the part is that one class. "
        "Name a class that has subclasses, or a block."
    )


def find_subsumption_candidates(
    context: ToolContext, arguments: FindSubsumptionCandidatesArguments
) -> str:
    """List the pairs of classes in which the first may be a subclass of the second, by words.

    Raises:
        ManifestError: if the project has no ontology of that name.
        ToolError: if the part is not named well.
    """

    # Imported here, not at the top: this module needs agents/judge.py,
    # which reads the tools in turn.
    from semantic_agent.ontology import missing_subsumptions as missing

    looked_at = _what_is_looked_at(context, arguments.ontology, arguments.root, arguments.block)
    pairs = missing.candidate_pairs(
        looked_at.ontology, arguments.ontology, looked_at.hierarchy, looked_at.within
    )
    text = missing.candidates_as_text(
        pairs, looked_at.ontology, arguments.ontology, looked_at.part_in_words
    )
    if not pairs:
        return _with_why_there_is_no_pair(text, looked_at)
    return text


# ---------------------------------------------------------------------------
# find_candidate_superclasses
# ---------------------------------------------------------------------------

# The most labels a new concept is given in one call.
MOST_LABELS = 5


class FindCandidateSuperclassesArguments(Arguments):
    ontology: str = Field(description="The name of the ontology in which to look.")
    labels: list[str] = Field(
        description=(
            "The labels of the new concept, one to five: its preferred label, and any "
            'other, such as a translation or a synonym. For example ["Early Copper Age"].'
        )
    )
    limit: int = Field(
        default=USUAL_LIMIT, ge=1, le=50, description="At most this many candidates."
    )
    root: str | None = Field(
        default=None,
        description=(
            "A class of the ontology. Only that class and its descendants are looked at. "
            "Leave out for the whole ontology."
        ),
    )
    block: str | None = Field(
        default=None,
        description=(
            "The id of a block of the ontology, such as b-0d0162bffa. Only the classes the "
            "block is about are looked at."
        ),
    )


def find_candidate_superclasses(
    context: ToolContext, arguments: FindCandidateSuperclassesArguments
) -> str:
    """List the classes that may be superclasses of a new concept, by the words of its labels.

    Raises:
        ManifestError: if the project has no ontology of that name.
        ToolError: if there are too many labels or none, a label has no
            word, or the part is not named well.
    """

    count = len(arguments.labels)
    if not 1 <= count <= MOST_LABELS:
        msg = f"a new concept is given 1 to {MOST_LABELS} labels, and this one has {count}"
        raise ToolError(msg)
    for label in arguments.labels:
        if not words_of(label):
            msg = f"'{label}' has no word: a label is one or more words, by which classes are found"
            raise ToolError(msg)

    looked_at = _what_is_looked_at(context, arguments.ontology, arguments.root, arguments.block)
    found = candidate_superclasses(
        looked_at.ontology,
        arguments.ontology,
        looked_at.hierarchy,
        arguments.labels,
        arguments.limit,
        looked_at.within,
    )
    return candidate_superclasses_as_text(
        found, looked_at.ontology, arguments.ontology, arguments.labels, looked_at.part_in_words
    )


# ---------------------------------------------------------------------------
# judge_subsumption
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# judge_new_concept
# ---------------------------------------------------------------------------

# The most classes a new concept is held against in one call. A second
# opinion is for the few classes a caller cannot decide.
MOST_CANDIDATES = 5


class JudgeNewConceptArguments(Arguments):
    ontology: str = Field(description="The name of the ontology the classes are in.")
    label: str = Field(description="The label of the new concept.")
    definition: str = Field(
        default="",
        description="The definition of the new concept, as you were given it. Leave out if none.",
    )
    candidates: list[str] = Field(
        description=(
            "One to five classes of the ontology, each by its IRI, the last part of its "
            "IRI, or a label. For each you are told what the new concept is to it."
        )
    )
    doubt: str = Field(
        default="",
        description=(
            "One sentence: what you read about these classes, and what keeps you from "
            "deciding by yourself. A question without it is not asked."
        ),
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


def judge_new_concept(context: ToolContext, arguments: JudgeNewConceptArguments) -> str:
    """Ask a model what a new concept is to the classes the caller names: a second opinion.

    Everything is checked before anything is sent, so that a wrong name
    costs nothing.

    Raises:
        ManifestError: if the project has no ontology or no model of a name
            that is given.
        AgentError: if the model does not take the effort that is asked for.
        ToolError: if the label has no word, there are too many classes or
            none, a doubt is missing, a thing is not named well or is no
            class, or an agent has no question left.
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached.
    """

    # Imported here, not at the top: this module needs agents/judge.py,
    # which reads the tools in turn.
    from semantic_agent.ontology import new_concept

    workspace = context.workspace
    workspace.require_ontology(arguments.ontology)
    ontology = workspace.load_snapshot(arguments.ontology).ontology

    # 1. What is asked about: every name is looked up before anything is sent.
    label = arguments.label.strip()
    if not words_of(label):
        msg = f"'{arguments.label}' has no word: give the label of the new concept"
        raise ToolError(msg)
    count = len(arguments.candidates)
    if not 1 <= count <= MOST_CANDIDATES:
        msg = (
            f"one call names 1 to {MOST_CANDIDATES} classes, and this one has {count}: a "
            "second opinion is for the few classes you cannot decide by yourself"
        )
        raise ToolError(msg)
    # An agent says what keeps it from deciding. A person at the terminal
    # need not: the command is theirs.
    doubt = arguments.doubt.strip()
    if not doubt and not context.read_by_a_person:
        msg = (
            "the question has no doubt: say in one sentence what you read about these "
            "classes and what keeps you from deciding. If nothing does, decide by yourself"
        )
        raise ToolError(msg)
    candidates: list[str] = []
    for named in arguments.candidates:
        candidate = _a_class(context, ontology, named, arguments.ontology)
        # A class that is named twice is asked about once.
        if candidate not in candidates:
            candidates.append(candidate)

    concept = new_concept.NewConcept(label=label, definition=arguments.definition.strip())
    hierarchy = hierarchy_of(ontology)
    judge = the_judge(context, arguments.model, arguments.effort)

    # 2. An agent's allowance, for its run or, in a chat, for one message.
    asker = who_makes_it(context)
    left = None
    if has_an_allowance(context):
        questions = [
            new_concept.question_about(concept, ontology, hierarchy, candidate)
            for candidate in candidates
        ]
        # (Asked anew, every question is sent, whatever is kept. Only a
        # person asks anew, and a person has no allowance.)
        new = new_concept.how_many_are_new(questions, judge.provider, judge.effort, judge.store)
        decide = (
            "choose the superclass you are surest of, and say in your summary what you "
            "were not sure of"
        )
        left = questions_left(
            context, judge, new, asker, if_none_is_left=decide, if_some_are_left=decide
        )

    # 3. The judgments. (Say where the label, the definition and the
    # classes are about to be sent, before anything is sent.)
    asked = "1 question" if len(candidates) == 1 else f"{len(candidates)} questions"
    context.show_line(f"Judging with model {judge.in_words}: {asked}.")
    judged = new_concept.judge_new_concept(
        concept,
        candidates,
        ontology,
        hierarchy,
        judge.provider,
        store=judge.store,
        model=judge.name,
        effort=judge.effort,
        asked_by=asker,
        doubt=doubt,
        anew=arguments.anew,
    )

    # Requests may have been made and records written: at the less detailed
    # level. (The ids are written, and not what was asked or answered.)
    made = sum(1 for one in judged if not one.kept_already)
    log.debug(
        "a new concept judged for %s against %d class(es) of '%s': %d new judgment(s), "
        "%d kept already, with the model '%s' (%s)",
        asker,
        len(judged),
        arguments.ontology,
        made,
        len(judged) - made,
        judge.name,
        ", ".join(one.judgment for one in judged),
    )
    text = new_concept.new_concept_as_text(concept, judged, ontology, arguments.ontology)
    if left is not None:
        allowance = workspace.settings.agents.max_questions
        where = "for this message" if context.since is not None else "in this run"
        text += f"\n{left - made} of {allowance} questions are left {where}."
    return text


# ---------------------------------------------------------------------------
# propose_subsumptions
# ---------------------------------------------------------------------------


class ProposeSubsumptionsArguments(PartOfOneOntology):
    # Which model judges, how hard it thinks, whether a kept answer is asked
    # again, and how many judgments one call may make cost the user's
    # money: a person says so, at the command.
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
    max_judgments: int | None = for_a_person_only(
        default=None,
        ge=1,
        description=(
            "At most this many new judgments in this call. Leave out for the limit of the "
            "settings. An answer that is kept already does not count."
        ),
    )
    anew: bool = for_a_person_only(
        default=False,
        description="True: ask the model again, also where an answer is kept already.",
    )


@dataclass
class _Proposing:
    """What became of the statements of one call, each with what it needs to be named."""

    # A proposal was made: the statement and its proposal.
    made: list[tuple[Statement, Proposal]] = field(default_factory=list)
    # An earlier proposal holds the statement: it still waits, or was rejected.
    waiting: list[tuple[Statement, Proposal]] = field(default_factory=list)
    rejected: list[tuple[Statement, Proposal]] = field(default_factory=list)
    # No proposal could be made: the statement, and what went wrong.
    failed: list[tuple[Statement, str]] = field(default_factory=list)


def propose_subsumptions(context: ToolContext, arguments: ProposeSubsumptionsArguments) -> str:
    """Find the subclass statements an ontology may lack, judge them, and propose each.

    Three steps, always in this order: the candidate pairs by words; a
    judgment for each; a proposal for each subclass statement that the
    model is sure of and that does not follow from the others. A call that
    reaches the limit on new judgments keeps its judgments and proposes
    nothing; the next call goes on where this one stopped.

    Raises:
        ManifestError: if the project has no ontology or no model of a name
            that is given.
        AgentError: if the model does not take the effort that is asked for.
        ToolError: if the part is not named well; or if it is asked anew
            about more pairs than one call may judge.
        JudgmentError: if the model gives no answer of the right form.
        ProviderError: if the model cannot be reached.
    """

    # Imported here, not at the top: these modules need agents/judge.py,
    # which reads the tools in turn.
    from semantic_agent.ontology import missing_subsumptions as missing
    from semantic_agent.ontology import subsumption

    workspace = context.workspace
    name = arguments.ontology
    looked_at = _what_is_looked_at(context, arguments.ontology, arguments.root, arguments.block)
    ontology = looked_at.ontology
    where = f"{name} ({looked_at.part_in_words})" if looked_at.part else name

    # 1. The candidates by words. With none there is nothing to ask, and no
    # model is looked for.
    pairs = missing.candidate_pairs(ontology, name, looked_at.hierarchy, looked_at.within)
    if not pairs:
        log.debug("subsumption proposals for '%s': no candidate pair; nothing was proposed", name)
        nothing = missing.candidates_as_text(pairs, ontology, name, looked_at.part_in_words)
        return _with_why_there_is_no_pair(
            f"{nothing}. Nothing was judged, and nothing was proposed.", looked_at
        )

    # Which model judges is found before anything is sent.
    judge = the_judge(context, arguments.model, arguments.effort)
    max_new = arguments.max_judgments or workspace.settings.agents.max_judgments
    if arguments.anew:
        _refuse_anew_beyond_the_limit(len(pairs), max_new)

    # 2. A judgment for each candidate. (Say where the classes and their
    # labels are about to be sent, before anything is sent.)
    context.show_line(f"Judging with model {judge.in_words}: at most {max_new} new judgments.")

    def show_progress(place: int, answer: Subsumed) -> None:
        # A call can make many requests, and takes as long: whoever watches
        # sees each answer when it is back, with its place among the pairs.
        # (With one pair there is nothing to wait through, and no line.)
        if len(pairs) > 1:
            context.show_line(subsumption.progress_line(place, len(pairs), answer, ontology))

    judged = subsumption.judge_subsumption(
        pairs,
        ontology,
        looked_at.hierarchy,
        judge.provider,
        store=judge.store,
        model=judge.name,
        effort=judge.effort,
        asked_by=who_makes_it(context),
        anew=arguments.anew,
        max_new=max_new,
        report=show_progress,
    )
    kept_already = sum(1 for one in judged if one.kept_already)
    head = (
        f"{where}: {_so_many(len(judged), 'pair')} judged, "
        f"{'1 answer was' if kept_already == 1 else f'{kept_already} answers were'} kept already"
    )

    not_reached = len(pairs) - len(judged)
    if not_reached:
        # Something is held back, and the rule that holds it is named.
        log.debug(
            "subsumption proposals for '%s': nothing was proposed: %d of %d candidate pair(s) "
            "are not judged yet, since the limit of %d new judgments in one call was reached",
            name,
            not_reached,
            len(pairs),
            max_new,
        )
        left = "1 is left" if not_reached == 1 else f"{not_reached} are left"
        # (Asked anew, a call never stops here: see _refuse_anew_beyond_the_limit.)
        again = context.words(for_a_person="Run it again", for_a_model="Call it again")
        return (
            f"{head}; {left}: the limit of {max_new} new judgments in one call was "
            f"reached.\nNothing is proposed yet. {again} to go on: what is judged is kept."
        )

    # 3. The statements the answers give, and 4. a proposal for each.
    found = missing.statements_from(judged, looked_at.hierarchy)
    proposing = _propose_each(context, arguments, found, judge.name, ontology)

    # Proposals were made: at the less detailed level. (Counts and ids, and
    # not what was asked or answered.)
    log.debug(
        "subsumption proposals for '%s', asked by %s with the model '%s': %d candidate pair(s), "
        "%d new judgment(s), %d kept already; %d proposal(s) made (%s); not proposed: %d "
        "following from others, %d waiting in a proposal already, %d rejected before, %d that "
        "could not be made, %d equivalent, %d not sure; %d neither",
        name,
        who_makes_it(context),
        judge.name,
        len(pairs),
        len(judged) - kept_already,
        kept_already,
        len(proposing.made),
        ", ".join(proposal.id for _statement, proposal in proposing.made) or "none",
        len(found.following),
        len(proposing.waiting),
        len(proposing.rejected),
        len(proposing.failed),
        len(found.equivalent),
        len(found.not_sure),
        found.neither,
    )
    # A person who watched has seen every proposal as it was made: the
    # result does not list them a second time. (A model is shown no line
    # while the tool works, and gets them all here. With one statement to
    # propose no line was shown: see _propose_each.)
    to_propose = len(proposing.made) + len(proposing.failed)
    watched = context.read_by_a_person and context.show is not None and to_propose > 1
    return _the_run_in_words(context, head, found, proposing, ontology, each_proposal=not watched)


def _refuse_anew_beyond_the_limit(candidates: int, limit: int) -> None:
    """Refuse to ask anew about more pairs than one call may judge.

    Asked anew, every pair is asked again, whatever is kept. A call that
    stopped at the limit could not be gone on with: the next call, asked
    anew too, would ask the same first pairs again. So everything has to
    fit into the one call, and what does not is refused before anything is
    sent. (Only a person asks anew, so the message names the options.)

    Raises:
        ToolError: if there are more candidate pairs than ``limit``.
    """

    if candidates <= limit:
        return
    msg = (
        f"asked anew, every pair is asked again in one call: {candidates} pairs are "
        f"candidates, and one call makes at most {limit} new judgments. Name a part of the "
        f"ontology with --root or --block, or raise the limit with --max-judgments {candidates}"
    )
    raise ToolError(msg)


def _propose_each(
    context: ToolContext,
    arguments: ProposeSubsumptionsArguments,
    found: Statements,
    judging_model: str,
    looked_at_ontology: Ontology,
) -> _Proposing:
    """Make one proposal for each statement, and say what became of every statement.

    A statement that an earlier proposal of the ontology holds, one that
    still waits or one that was rejected, is not proposed again. A
    statement that cannot be proposed is handed back with what went wrong,
    and the others are proposed all the same.

    The ontology is read once for all of them: every proposal is tried on
    a copy of it, which takes a moment for a large ontology. So whoever
    watches is shown each proposal as it is made, with its place among
    those to make (``_made_in_words``).
    """

    from semantic_agent.ontology import missing_subsumptions as missing

    workspace = context.workspace
    graph, _fingerprint = workspace.load_graph(arguments.ontology)
    earlier = _in_earlier_proposals(context, arguments.ontology, graph)

    # 1. What is held back: a statement that an earlier proposal holds.
    proposing = _Proposing()
    to_propose: list[Statement] = []
    for statement in found.statements:
        before = earlier.get(missing.as_triple(graph, statement))
        if before is None:
            to_propose.append(statement)
            continue
        # The rule that holds it back is said: at the less detailed level.
        log.debug(
            "not proposed again: the proposal %s, which %s, holds the statement already",
            before.id,
            "still waits" if before.status == "proposed" else "was rejected",
        )
        held = proposing.waiting if before.status == "proposed" else proposing.rejected
        held.append((statement, before))

    # 2. A proposal for each of the others.
    for place, statement in enumerate(to_propose, start=1):
        try:
            proposal = propose_add(
                workspace,
                arguments.ontology,
                missing.as_turtle(graph, statement),
                created_by=context.caller,
                note=_the_note(arguments, statement, judging_model),
                graph=graph,
            )
        except SemanticAgentError as error:
            # One statement that cannot be proposed does not hold up the rest.
            log.debug("a statement could not be proposed: %s", error)
            proposing.failed.append((statement, str(error)))
            continue
        proposing.made.append((statement, proposal))
        # (With one proposal there is nothing to wait through, and no line.)
        if len(to_propose) > 1:
            made = _made_in_words(statement, proposal, looked_at_ontology)
            context.show_line(f"  {place} of {len(to_propose)}  {made}")
    return proposing


def _made_in_words(statement: Statement, proposal: Proposal, ontology: Ontology) -> str:
    """Write one proposal that was made: its id, its statement, and the judgment it rests on.

    ``p-3f9a1c0b72  class Early Bronze age: subclass of Bronze age  (j-0a1b2c3d4e)``
    """

    below = name_in(ontology, statement.subclass)
    above = name_in(ontology, statement.superclass)
    return f"{proposal.id}  class {below}: subclass of {above}  ({statement.answer.judgment})"


def _in_earlier_proposals(context: ToolContext, name: str, graph: Graph) -> dict[Triple, Proposal]:
    """Return the statements that earlier proposals of an ontology would put in, each with its.

    Only proposals that still wait or were rejected: what an accepted one
    put in is in the ontology, and no candidate. Of a waiting and a
    rejected proposal with the same statement, the waiting one is returned.
    ``graph`` holds the ontology's statements; its prefixes are those the
    proposals are written with.
    """

    held: dict[Triple, Proposal] = {}
    for proposal in ProposalStore(context.workspace.proposals_dir).all():
        if proposal.ontology != name or proposal.status == "accepted" or not proposal.additions:
            continue
        try:
            additions = read_turtle(proposal.additions, graph)
        except OntologyError:
            # Something looked up on the way that could not be: a detail.
            log.log(
                DETAIL, "the additions of the proposal %s cannot be read: left out", proposal.id
            )
            continue
        for triple in additions:
            before = held.get(triple)
            if before is None or (before.status == "rejected" and proposal.status == "proposed"):
                held[triple] = proposal
    return held


def _the_note(
    arguments: ProposeSubsumptionsArguments, statement: Statement, judging_model: str
) -> str:
    """Write the note of one proposal: the command that made it, and the judgment it rests on.

    Example::

        Made by 'subsumption propose periods'. Judged by the model 'claude' (j-3f9a1c0b72):
        "An early Bronze age is a Bronze age." The pair was found by its words.
    """

    command = f"subsumption propose {arguments.ontology}"
    for option, value in (("--root", arguments.root), ("--block", arguments.block)):
        if value is not None:
            # (A name of several words is typed between quotation marks.)
            command += f' {option} "{value}"' if " " in value else f" {option} {value}"
    answer = statement.answer
    return (
        f"Made by '{command}'. Judged by the model '{judging_model}' ({answer.judgment}): "
        f'"{answer.reason}" The pair was found by its words.'
    )


def _so_many(count: int, thing: str) -> str:
    """Write a count with its thing: ``1 pair``, ``3 pairs``."""

    return f"1 {thing}" if count == 1 else f"{count} {thing}s"


def _the_run_in_words(
    context: ToolContext,
    head: str,
    found: Statements,
    proposing: _Proposing,
    ontology: Ontology,
    *,
    each_proposal: bool = True,
) -> str:
    """Write what a finished call came to: a line of counts, the proposals, what was not proposed.

    ``head`` is the beginning of the first line, which names the ontology
    and how many pairs were judged. Without ``each_proposal`` the lines of
    the proposals are left out: for a reader who was shown each as it was
    made.

    Example::

        periods: 4 pairs judged, 0 answers were kept already; 2 subclass statements, 1 of
            them left out as following from others; 0 equivalent and 1 not sure, not
            proposed; 1 neither                                     (all on one line)
        1 proposal was made, of one statement:
          p-3f9a1c0b72  class Early Bronze age: subclass of Bronze age  (j-0a1b2c3d4e)
        Not proposed:
          class Bronze age: subclass of Age  not sure  "..."  (j-5f6a7b8c9d)
        Nothing has been changed yet. See them with ...
    """

    from semantic_agent.ontology.subsumption import subsumption_as_text

    def in_words(statement: Statement) -> str:
        below = name_in(ontology, statement.subclass)
        return f"class {below}: subclass of {name_in(ontology, statement.superclass)}"

    statements = len(found.statements) + len(found.following)
    lines = [
        f"{head}; {_so_many(statements, 'subclass statement')}, {len(found.following)} of them "
        f"left out as following from others; {len(found.equivalent)} equivalent and "
        f"{len(found.not_sure)} not sure, not proposed; {found.neither} neither"
    ]

    if not proposing.made:
        lines.append("No proposal was made.")
    else:
        if len(proposing.made) == 1:
            how_many = "1 proposal was made, of one statement"
        else:
            how_many = f"{len(proposing.made)} proposals were made, each of one statement"
        if each_proposal:
            lines.append(f"{how_many}:")
            for statement, proposal in proposing.made:
                lines.append(f"  {_made_in_words(statement, proposal, ontology)}")
        else:
            # (They were shown one by one, as each was made.)
            lines.append(f"{how_many}.")

    # What was not proposed is named, each with why: a person or an agent
    # may want to look at it.
    not_proposed = [
        *[
            f"{in_words(statement)}  waits already, as the proposal {before.id}"
            for statement, before in proposing.waiting
        ],
        *[
            f"{in_words(statement)}  rejected before, as the proposal {before.id}"
            for statement, before in proposing.rejected
        ],
        *[
            f"{in_words(statement)}  could not be proposed: {why}"
            for statement, why in proposing.failed
        ],
    ]
    unsettled: list[Subsumed] = [*found.equivalent, *found.not_sure]
    if unsettled:
        not_proposed.extend(subsumption_as_text(unsettled, ontology).splitlines())
    if not_proposed:
        lines.append("Not proposed:")
        lines.extend(f"  {line}" for line in not_proposed)

    if proposing.made:
        lines.append(
            context.words(
                for_a_person=(
                    "Nothing has been changed yet. See them with 'semantic-agent proposal "
                    "list'; accept or reject each with 'semantic-agent proposal accept ID' "
                    "or 'semantic-agent proposal reject ID'."
                ),
                for_a_model=(
                    "Nothing has been changed. A person has to accept each proposal first."
                ),
            )
        )
    return "\n".join(lines)


_PART = (
    "For the whole ontology, or for a part of it: a class with all its descendants "
    "(root), or the classes a block is about (block). A pair belongs to a part where "
    "both its classes do."
)

TOOLS = [
    Tool(
        name="find_subsumption_candidates",
        group="ontology",
        effect="read",
        command="subsumption candidates",
        description=(
            "List the pairs of classes of one ontology in which the first may be a "
            "subclass of the second, by their words: every word of a name or label of the "
            "second is among the words of a name or label of the first, which has more, as "
            "in 'Early Bronze age' and 'Bronze age'. A pair the ontology settles already is "
            "left out: one class above the other, or the two declared equivalent or "
            f"disjoint. No model is asked, and nothing is kept. {_PART} To learn what the "
            "first class of a pair is to the second, use judge_subsumption."
        ),
        parameters=FindSubsumptionCandidatesArguments,
        handler=find_subsumption_candidates,
    ),
    Tool(
        name="find_candidate_superclasses",
        group="ontology",
        effect="read",
        command="subsumption superclasses",
        description=(
            "For a new concept that the ontology does not have yet: list the classes that "
            "may be its superclasses, by the words of its labels. A class is a candidate "
            "if it shares words with a label, or if one of its direct subclasses does: a "
            "new concept often shares words with the classes that will be its siblings. "
            "Each line has a number that orders the list, the class, and why it is a "
            "candidate, with the subclasses that share words. No model is asked, and "
            "nothing is kept. Words find about half of all superclasses: if no candidate "
            "fits, walk down the hierarchy with class_tree and describe_entity. For a part "
            "of the ontology, name a class (root) or a block (block)."
        ),
        parameters=FindCandidateSuperclassesArguments,
        handler=find_candidate_superclasses,
    ),
    Tool(
        name="judge_subsumption",
        group="ontology",
        # It keeps the answers of a model, as working material. Nothing is
        # proposed, and nothing leaves the project but what is sent to the model.
        effect="write",
        command="subsumption judge",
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
    Tool(
        name="judge_new_concept",
        group="ontology",
        # It keeps the answers of a model, as working material. Nothing is
        # proposed, and nothing leaves the project but what is sent to the model.
        effect="write",
        command="subsumption judge --new",
        description=(
            "A second opinion for placing a new concept, which the ontology does not have "
            "yet. Use it only for a class you have read and still cannot decide, and say "
            "what your doubt is. You give the label of the concept, its definition if it "
            "has one, and one to five classes of the ontology. A model is shown the "
            "concept and each class in full, and says what the concept is to that class: "
            "subclass of it (the class is a superclass of the concept), superclass of it "
            "(the class belongs below the concept), equivalent to it (the ontology has "
            "the concept already), or neither; whether it is sure; and why. The answer is "
            "advice: you decide. You have a limited number of questions in a run, and the "
            "answer says how many are left. Answers are kept, so asking the same again "
            "costs nothing. Nothing is proposed and nothing is changed."
        ),
        parameters=JudgeNewConceptArguments,
        handler=judge_new_concept,
    ),
    Tool(
        name="propose_subsumptions",
        group="ontology",
        # What it makes are proposals: each waits for a person's yes, and
        # nothing in the ontology changes.
        effect="propose",
        command="subsumption propose",
        description=(
            "Find the subclass statements an ontology may lack, and propose each. Three "
            "steps, always the same: the candidate pairs by words (those of "
            "find_subsumption_candidates); a model's judgment for each, what the first "
            "class is to the second; then one proposal for each subclass statement the "
            "model is sure of. A statement that follows from the others is left out, and "
            "so is one that an earlier proposal holds already. Pairs judged equivalent, or "
            "not surely, are named and not proposed. One call makes a limited number of "
            "new judgments; if it stops there, nothing is proposed yet: call it again to "
            f"go on, since what is judged is kept. {_PART} Nothing in the ontology "
            "changes: a person accepts or rejects each proposal."
        ),
        parameters=ProposeSubsumptionsArguments,
        handler=propose_subsumptions,
    ),
]
