"""The agents that exist.

An agent is not a program of its own. It is a small description that the
shared loop (``loop.py``) carries out:

* which tools it may use;
* what its result looks like (a pydantic model, so a program can check it);
* a check that decides whether a result is acceptable.

Its instructions are a Markdown file with its name in ``prompts/``.

Some agents are listed here before their tools exist. They name the tools
they will need, and ``missing_tools`` says which of those are not built
yet. That way the plan for an agent is visible in the code. An agent whose
tools are all there may still not be built: what it hands in, and the
check of that, are still to be written (``is_built``). Such an agent
cannot be run either.

Which of its tools an agent is given in a project is decided here too
(``tools_given_to``): those that are built, and that the project's
switches leave on (see ``switches.py``). ``switches_in_words`` says the
same in a sentence, for the first lines of a run and for its record.

An agent may have **notes** (``Agent.notes``): lines that the program
counts about a run when it has ended, which the model did not write. The
matcher's say how often it asked the judge, and how many of its pairs
rest on an answer (``second_opinions``); the placer's say how often it
asked (``second_opinions_on_a_concept``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.alignments import Alignment, AlignmentError, AlignmentStore
from semantic_agent.ontology import OntologyError, read_turtle
from semantic_agent.proposals import Proposal, ProposalError, ProposalStore

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from semantic_agent.agents.judge import Judgment
    from semantic_agent.agents.record import Run
    from semantic_agent.switches import Switches
    from semantic_agent.tools import ToolContext, ToolRegistry

# What this file writes down in debug mode (see debug.py).
log = logging.getLogger(__name__)


class Result(BaseModel):
    """Base class for what an agent hands in. An unknown field is an error."""

    model_config = ConfigDict(extra="forbid")


class NotBuilt(Result):
    """The result of an agent that cannot run yet (see ``is_built``)."""


# `frozen=True` makes the object read-only after it is created.
@dataclass(frozen=True)
class Agent:
    """The description of one agent."""

    name: str  # also the name of its prompt file, prompts/<name>.md
    description: str  # one sentence, for people
    tools: tuple[str, ...]  # the names of the tools it may use

    # What it hands in when it finishes: the arguments of its `finish` tool.
    result: type[Result]

    # Decides whether a result is acceptable. Returns None if it is, or a
    # sentence saying what is wrong, which is sent back to the model.
    check: Callable[[ToolContext, Run, Result], str | None]

    # What the program itself writes into a result that was accepted, beside
    # what the agent handed in: what the program knows better than the agent.
    # None for an agent whose result is kept as it is.
    adds_to_result: Callable[[ToolContext, Result], dict[str, str]] | None = None

    # True for an agent that only talks with a person (in `chat`) and never
    # hands in a result, so it cannot be given a goal with `agent run`.
    chat_only: bool = False

    # What the program says about a run of this agent when it has ended, a
    # line each: counted from the records, not written by the model. The
    # lines are kept in the run's record and shown after its result. None
    # for an agent about whose runs nothing is counted.
    notes: Callable[[ToolContext, Run], list[str]] | None = None

    # The steps and seconds a run of this agent may take unless the run
    # itself says otherwise. None: those of the settings (``[agents]``
    # max_steps and max_seconds), as for most agents.
    usual_limits: tuple[int, float] | None = None

    # True for an agent that keeps notes while it works, in two files of its
    # own (``notetaker.py``). ``tools_for_notes`` are the tools it has for
    # that; a run without notes is not given them.
    takes_notes: bool = False
    tools_for_notes: tuple[str, ...] = ()

    # The name of the agent that this one can pass its job on to, if it sees
    # that the job is made for the other (``handing_over.py``). Empty for an
    # agent that does what it was given.
    hands_over_to: str = ""

    # True for an agent that can go on with an alignment that an earlier run
    # of the same agent made, if its task names it.
    goes_on: bool = False

    # Arguments of its tools that are not the agent's to set, by tool: which
    # model answers its questions, say, where the settings decide that.
    not_its_own: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def missing_tools(agent: Agent, registry: ToolRegistry) -> list[str]:
    """Return the tools an agent names that are not built yet."""

    return [name for name in agent.tools if registry.find(name) is None]


def is_built(agent: Agent) -> bool:
    """Say whether an agent is written: it has a result of its own, and a check of it.

    An agent that is planned hands in ``NotBuilt``. It may name tools that
    exist already, and still cannot be run: nothing says yet what it is to
    hand in, or when that is good enough.
    """

    return agent.result is not NotBuilt


def tools_given_to(
    agent: Agent, registry: ToolRegistry, switches: Switches, *, notes: bool = True
) -> ToolRegistry:
    """Return the tools ``agent`` is given in a project, as a registry of its own.

    They are the tools it names that are built, and that the project's
    switches leave on. Any other tool does not exist for the agent: it is
    not described to the model, and a call to it finds no tool. With
    ``notes`` false, an agent that takes notes is given none of the tools
    it has for them.
    """

    # Imported here, not at the top: the tools read this package for the
    # word "Agent".
    from semantic_agent.tools import ToolRegistry

    built = [tool for name in agent.tools if (tool := registry.find(name)) is not None]
    on = [tool for tool in built if switches.tool_is_on(tool.name)]
    # Each tool as it is beside the others: an argument that takes its value
    # from a tool the agent does not have is left out (``Tool.beside``).
    if not notes:
        on = [tool for tool in on if tool.name not in agent.tools_for_notes]
    names = [tool.name for tool in on]
    given = ToolRegistry(
        tool.beside(names).without(agent.not_its_own.get(tool.name, ())) for tool in on
    )

    # In debug mode: which tools were held back, and by which file.
    for file in switches.files:
        held_back = [tool.name for tool in built if file.contents.says("tools", tool.name) == "off"]
        if held_back:
            log.debug(
                "not given to the agent %s: %s (switched off in %s)",
                agent.name,
                ", ".join(held_back),
                file.path,
            )
    return given


def switches_in_words(agent: Agent, registry: ToolRegistry, switches: Switches) -> str:
    """Say which switches hold for an agent in a project, in one sentence; "" if none do.

    It is what a run and a chat say at their start, after the word
    "Switches:", so that nobody has to guess whether a profile was used::

        profile '2026-12-13' (named by --profile); 11 of the matcher's 12 tools are on;
        off: judge_pairs.

    Something is said where a profile is in use, also if it leaves every
    tool of the agent on, and where a file of switches turns a tool of the
    agent off. Where neither holds the text is empty: nothing is switched.
    """

    built = [name for name in agent.tools if registry.find(name) is not None]
    off = [name for name in built if not switches.tool_is_on(name)]
    if switches.profile is None and not off:
        return ""

    # Where the switches come from: the profile, and each file that turns
    # a tool of this agent off.
    sources = []
    for file in switches.files:
        if file.where == "profile":
            named_by = switches.profile_named_by
            if named_by != "--profile":
                named_by = "the project's manifest"
            sources.append(f"profile '{switches.profile}' (named by {named_by})")
        elif any(file.contents.says("tools", name) == "off" for name in built):
            sources.append(f"the {file.where}'s switches.toml")

    if off:
        tools = (
            f"{len(built) - len(off)} of the {agent.name}'s {len(built)} tools are on; "
            f"off: {', '.join(off)}"
        )
    else:
        tools = f"all {len(built)} tools of the {agent.name} are on"
    return f"{' and '.join(sources)}; {tools}."


# ---------------------------------------------------------------------------
# explorer: answers questions
# ---------------------------------------------------------------------------


class Answer(Result):
    answer: str = Field(description="The answer, in plain words.")
    terms: list[str] = Field(
        description="The full IRIs of the classes, properties and individuals the answer rests on."
    )


def check_answer(context: ToolContext, _run: Run, result: Result) -> str | None:
    """Every term the answer cites must exist in an ontology of the workspace."""

    if not isinstance(result, Answer):  # the loop only hands us this agent's own result
        return "the result is not an answer"
    if not result.answer.strip():
        return "the answer is empty"

    workspace = context.workspace
    known: set[str] = set()
    for name in workspace.config.ontologies:
        ontology = workspace.load_snapshot(name).ontology
        known.update(ontology.classes, ontology.properties, ontology.individuals)

    unknown = [term for term in result.terms if term not in known]
    if unknown:
        return (
            "these terms are not in any ontology of the workspace: "
            + ", ".join(unknown)
            + ". Cite full IRIs exactly as the tools show them."
        )
    return None


EXPLORER = Agent(
    name="explorer",
    description="Answers questions about the ontologies of the workspace.",
    tools=(
        "list_ontologies",
        "search_entities",
        "describe_entity",
        "class_tree",
        "get_block_about",
        "get_block_mentions",
        "get_block_query",
        "show_block",
        "query_memory",
    ),
    result=Answer,
    check=check_answer,
)


# ---------------------------------------------------------------------------
# editor: carries out a requested change, as proposals
# ---------------------------------------------------------------------------


class Changes(Result):
    summary: str = Field(description="What you proposed, in plain words.")
    proposals: list[str] = Field(
        description="The ids of the proposals you made, such as p-3f9a1c0b72."
    )


def check_changes(context: ToolContext, run: Run, result: Result) -> str | None:
    """Every proposal named must exist and must have been made in this run."""

    if not isinstance(result, Changes):  # the loop only hands us this agent's own result
        return "the result is not a list of changes"
    if not result.proposals:
        return "you named no proposal; make at least one, or call give_up"

    store = ProposalStore(context.workspace.proposals_dir)
    for proposal_id in result.proposals:
        try:
            proposal = store.get(proposal_id)
        except ProposalError:
            return f"there is no proposal '{proposal_id}'"
        if proposal.created_by != run.caller:
            return f"proposal {proposal_id} was not made in this run"
    return None


EDITOR = Agent(
    name="editor",
    description="Carries out a requested change to an ontology, as proposals for a person.",
    tools=(
        "list_ontologies",
        "search_entities",
        "describe_entity",
        "class_tree",
        "get_block_about",
        "get_block_mentions",
        "get_block_query",
        "show_block",
        "propose_add",
        "propose_remove",
        "propose_replace",
        "show_proposal",
        "write_block",
        "query_memory",
    ),
    result=Changes,
    check=check_changes,
)


# ---------------------------------------------------------------------------
# matcher: matches two ontologies, and keeps the pairs as an alignment
# ---------------------------------------------------------------------------


class Matching(Result):
    summary: str = Field(
        description=(
            "What you matched, what you left out and why, and which parts you did not look at."
        )
    )
    alignment: str = Field(description="The id of the alignment you kept, such as a-3f9a1c0b72.")


def check_matching(context: ToolContext, run: Run, result: Result) -> str | None:
    """The alignment named must exist and must have been kept in this run."""

    if not isinstance(result, Matching):  # the loop only hands us this agent's own result
        return "the result is not a matching"
    if not result.summary.strip():
        return "the summary is empty"

    store = AlignmentStore(context.workspace.alignments_dir)
    try:
        alignment = store.get(result.alignment)
    except AlignmentError:
        return (
            f"there is no alignment '{result.alignment}'; keep your pairs with save_alignment "
            "and name the id it gives you, or call give_up"
        )
    if alignment.created_by != run.caller:
        return f"alignment {alignment.id} was not made in this run"
    return None


def second_opinions(context: ToolContext, run: Run) -> list[str]:
    """Say how much a run leaned on the judge: its questions, and the pairs that rest on answers.

    One line, such as::

        Second opinions: 7 of 20 questions asked; 55 pairs kept, 5 rest on a judgment, 1 of
        them against it.

    A question that was answered from the store cost nothing and is counted
    apart. The pairs are those of the alignment the run handed in; for a
    run that handed in none, those of the last alignment it kept. No line
    for a run that did not have the tool ``judge_pairs``: where the
    project's switches turn it off, a run is as it was before the tool was
    built.

    Raises:
        SemanticAgentError: if a record of the project cannot be read. The
            run is saved all the same, without notes (see ``run_agent``).
    """

    # Imported here, not at the top: these read this package in turn.
    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.alignments.judging import agrees

    if "judge_pairs" not in run.tools:
        return []

    # Every judgment is read once.
    judgments = JudgmentStore(context.workspace.judgments_dir).all()
    line = _questions_asked_in_words(context, run, judgments)

    alignment = _the_alignment_of(context, run)
    if alignment is None:
        line += "; no pair was kept."
    else:
        by_id = {one.id: one for one in judgments}
        resting = [pair for pair in alignment.pairs if pair.based_on in by_id]
        against = 0
        for pair in resting:
            if not agrees(by_id[pair.based_on], pair.target, pair.relation):
                against += 1
        count = len(alignment.pairs)
        kept = "1 pair kept" if count == 1 else f"{count} pairs kept"
        line += f"; {kept}, {len(resting)} rest on a judgment, {against} of them against it."

    # The count of a run: at the less detailed level.
    log.debug("run %s: %s", run.id, line)
    return [line]


def _questions_asked_in_words(context: ToolContext, run: Run, judgments: list[Judgment]) -> str:
    """Begin the line about a run's second opinions: how many questions it asked.

    ``Second opinions: 7 of 20 questions asked``, and where some were
    answered from what was kept, ``, and 2 more answered from what was
    kept``. ``judgments`` are all the project keeps. A second opinion is a
    judgment with a doubt; one answered from the store cost nothing, and is
    counted apart.
    """

    asked = sum(1 for one in judgments if one.doubt and one.asked_by == run.caller)
    from_the_store = sum(1 for one in judgments if run.caller in one.also_given_to)
    allowance = context.workspace.settings.agents.max_questions
    line = f"Second opinions: {asked} of {allowance} questions asked"
    if from_the_store:
        line += f", and {from_the_store} more answered from what was kept"
    return line


def _the_alignment_of(context: ToolContext, run: Run) -> Alignment | None:
    """Return the alignment a matching run came to; None if it kept none.

    That is the one the run handed in as its result. A run may keep a first
    try and then a corrected one: only the one it handed in counts. A run
    that ended before it handed one in has the last alignment it kept.
    """

    store = AlignmentStore(context.workspace.alignments_dir)
    handed_in = (run.result or {}).get("alignment")
    if handed_in:
        try:
            return store.get(handed_in)
        except AlignmentError:
            # (The result was accepted, so the alignment was there then.)
            return None
    every_one = store.all(skip_unreadable=True)
    kept_by_the_run = [one for one in every_one if one.created_by == run.caller]
    if not kept_by_the_run:
        return None
    return max(kept_by_the_run, key=lambda one: one.created_at)


# The matcher judges pairs itself: it reads the two ontologies, asks for
# candidates by words, and keeps what it finds as one alignment. For the
# pairs it cannot decide it may ask for a second opinion, judge_pairs, a
# limited number of times; the answer is advice. One more tool joins this
# list when it is built: check_alignment, which looks for pairs that
# contradict each other.
MATCHER = Agent(
    name="matcher",
    description="Matches two ontologies: finds the things that mean the same in both.",
    tools=(
        # Looking at the two ontologies.
        "list_ontologies",
        "class_tree",
        "search_entities",
        "describe_entity",
        "get_block_about",
        "show_block",
        "query_memory",
        # For a thing of the one, the things of the other that share words with it.
        "find_candidates",
        # A second opinion on a pair it has read and cannot decide. It is
        # the twelfth tool, added after the first benchmark: the profile of
        # the snapshot of 13 December 2026 leaves it off.
        "judge_pairs",
        # Keeping the pairs: each is proposed, and waits for a person's yes.
        "save_alignment",
        "show_alignment",
        # A note about what it learned, for whoever looks at these things later.
        "write_block",
    ),
    result=Matching,
    check=check_matching,
    notes=second_opinions,
    # Ontologies that are too large for it are the other matcher's.
    hands_over_to="large-matcher",
)


# ---------------------------------------------------------------------------
# large-matcher: matches two large ontologies, a part at a time
# ---------------------------------------------------------------------------


class LargeMatching(Matching):
    summary: str = Field(
        description=(
            "What you matched, what you left out and why, and what the user should look at "
            "first. Of the doubtful pairs, say which you read with describe_entity and which "
            "you judged by their names and the given reason only."
        )
    )
    why_not_looked_at: str = Field(
        default="",
        description=(
            "Why some parts or things were not looked at. Only the reason: the program adds to "
            "your result which they are. Empty if everything was looked at."
        ),
    )


def check_large_matching(context: ToolContext, run: Run, result: Result) -> str | None:
    """The alignment must be the run's, and there must be a reason for what was not looked at.

    The second half holds for a run that takes notes. The agent must have
    called ``find_missing`` after it matched for the last time. And if the
    program finds things that nobody looked at, the agent must say why. Which
    they are is not left to the agent: the program writes that into the
    result (``what_was_not_looked_at``).
    """

    if not isinstance(result, LargeMatching):  # the loop only hands us this agent's own result
        return "the result is not a matching"
    # An alignment of an earlier run counts as the run's own if its task named it.
    if result.alignment in context.goes_on_with:
        if not result.summary.strip():
            return "the summary is empty"
        try:
            AlignmentStore(context.workspace.alignments_dir).get(result.alignment)
        except AlignmentError as error:
            return f"{error}; was it deleted while you worked? Then call give_up and say so"
    else:
        problem = check_matching(context, run, result)
        if problem is not None:
            return problem
    if context.notes is None:
        return None

    # A look before the last part was matched says nothing about that part.
    looked = False
    for call in (call for step in run.steps for call in step.calls if call.ok):
        if call.name == "match_ontologies" and not call.arguments.get("dry_run"):
            looked = False
        elif call.name == "find_missing" and call.arguments.get("alignment") == result.alignment:
            looked = True
    if not looked:
        return (
            f"call find_missing with alignment {result.alignment} after your last matching, and "
            "go through what it names"
        )
    left = what_was_not_looked_at(context, result)
    if left and not result.why_not_looked_at.strip():
        return (
            f"these were not looked at: {left['not_looked_at']}. Match them, or say why not in "
            "why_not_looked_at"
        )
    return None


def what_was_not_looked_at(context: ToolContext, result: Result) -> dict[str, str]:
    """Return what the program adds to the result: which things nobody looked at.

    Nothing is added where everything was looked at, and for a run that
    takes no notes, which has no check at its end.
    """

    if not isinstance(result, LargeMatching) or context.notes is None:
        return {}
    # Imported here, not at the top: these read this package in turn.
    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.alignments.missing import not_looked_at_in_words, what_became_of

    workspace = context.workspace
    alignment = AlignmentStore(workspace.alignments_dir).get(result.alignment)
    became = what_became_of(
        workspace.load_snapshot(alignment.source).ontology,
        workspace.load_snapshot(alignment.target).ontology,
        alignment.source,
        alignment.target,
        [alignment],
        JudgmentStore(workspace.judgments_dir).all(skip_unreadable=True),
    )
    left = not_looked_at_in_words(became)
    return {"not_looked_at": left} if left else {}


def what_the_matching_took(context: ToolContext, run: Run) -> list[str]:
    """Say how often a run asked the model that judges, and what it kept; then its second opinions.

    One line, such as::

        Asked the judging model 212 times; 18 answers were there already. 812 pairs in
        a-3f9a1c0b72, 41 of them not sure.

    Raises:
        SemanticAgentError: if a record of the project cannot be read.
    """

    from semantic_agent.agents.judge import JudgmentStore
    from semantic_agent.alignments.model import BY_A_JUDGMENT_NOT_SURE

    judgments = JudgmentStore(context.workspace.judgments_dir).all(skip_unreadable=True)
    asked = [one for one in judgments if one.asked_by == run.caller]
    there = sum(1 for one in judgments if run.caller in one.also_given_to)
    # (An answer of the wrong form is sent back, which is a request more.)
    requests = sum(one.tries for one in asked)
    times = "once" if requests == 1 else f"{requests} times"
    if requests != len(asked):
        times += " for 1 answer" if len(asked) == 1 else f" for {len(asked)} answers"
    were = "1 answer was" if there == 1 else f"{there} answers were"
    line = f"Asked the judging model {times}; {were} there already."

    alignment = _the_alignment_of(context, run)
    if alignment is None:
        # A run that only went on with earlier ones made none itself: the
        # one that it worked on last.
        used = [
            str(call.arguments.get("alignment"))
            for step in run.steps
            for call in step.calls
            if call.ok and call.arguments.get("alignment") in context.goes_on_with
        ]
        if used:
            alignment = AlignmentStore(context.workspace.alignments_dir).get(used[-1])
    if alignment is None:
        line += " No pair was kept."
    else:
        not_sure = sum(1 for pair in alignment.pairs if pair.found_by == BY_A_JUDGMENT_NOT_SURE)
        count = len(alignment.pairs)
        pairs = "1 pair" if count == 1 else f"{count} pairs"
        line += f" {pairs} in {alignment.id}, {not_sure} of them not sure."
    log.debug("run %s: %s", run.id, line)
    return [line, *second_opinions(context, run)]


# What the settings decide, and not the agent: which model makes the
# judgments, how hard it thinks, how many one call may ask for, and whether
# a kept answer is asked for anew.
_THE_SETTINGS_DECIDE = ("model", "effort", "max_judgments", "anew")

# It has the tools of the matcher, and beside them those that work on a whole
# part: the list of parts, the methods that ask a model in the program's own
# order, and adding to and removing from one alignment that grows.
LARGE_MATCHER = Agent(
    name="large-matcher",
    description="Matches two large ontologies, a part at a time, into one alignment.",
    tools=(
        # (Not write_block: what it learns goes into its notes, in one place.)
        *(name for name in MATCHER.tools if name != "write_block"),
        "find_parts",
        "match_ontologies",
        "judge_candidates",
        "add_pairs",
        "remove_pairs",
        # For its notes, and for the check at the end (see ``takes_notes``).
        "add_note",
        "find_missing",
    ),
    result=LargeMatching,
    check=check_large_matching,
    adds_to_result=what_was_not_looked_at,
    notes=what_the_matching_took,
    usual_limits=(300, 6 * 60 * 60),
    takes_notes=True,
    tools_for_notes=("add_note", "find_missing"),
    goes_on=True,
    not_its_own={
        "match_ontologies": _THE_SETTINGS_DECIDE,
        "judge_candidates": _THE_SETTINGS_DECIDE,
    },
)


# ---------------------------------------------------------------------------
# placer: finds where a new concept belongs, and proposes to add it there
# ---------------------------------------------------------------------------


class Placement(Result):
    summary: str = Field(
        description=(
            "Where you put the concept and why, in plain words, and what you were not sure of."
        )
    )
    proposal: str = Field(
        default="",
        description=(
            "The id of the proposal you made, such as p-3f9a1c0b72. Leave out only if the "
            "ontology has the concept already."
        ),
    )
    superclasses: list[str] = Field(
        default_factory=list,
        description="The full IRIs of the classes you put the concept under.",
    )
    subclasses: list[str] = Field(
        default_factory=list,
        description=(
            "The full IRIs of classes of the ontology that may belong below the new "
            "concept. Often none. You do not move them."
        ),
    )
    already_there: str = Field(
        default="",
        description=(
            "The full IRI of a class that means the same as the new concept, if the "
            "ontology has one. Then you make no proposal."
        ),
    )


# The two relations by which a file puts one class below another (see
# ontology/loader.py). Written out in full, so that they are found whatever
# prefixes a proposal uses.
_SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
_BROADER = "http://www.w3.org/2004/02/skos/core#broader"


def check_placement(context: ToolContext, run: Run, result: Result) -> str | None:
    """A placement names its proposal, and the proposal puts a new class where the result says.

    Either the ontology has the concept already (``already_there``), and
    there is no proposal; or there is one proposal, made in this run, that
    adds a class which the ontology does not have below each superclass
    named, and states nothing about a thing the ontology has. Every class
    named must be a class of that ontology.
    """

    if not isinstance(result, Placement):  # the loop only hands us this agent's own result
        return "the result is not a placement"
    if not result.summary.strip():
        return "the summary is empty"

    if result.already_there:
        return _check_that_it_is_there_already(context, result)

    if not result.proposal:
        return (
            "you named no proposal; make one with propose_add and name its id, name the "
            "class that means the same as `already_there`, or call give_up"
        )
    try:
        proposal = ProposalStore(context.workspace.proposals_dir).get(result.proposal)
    except ProposalError:
        return f"there is no proposal '{result.proposal}'"
    if proposal.created_by != run.caller:
        return f"proposal {proposal.id} was not made in this run"
    if proposal.kind != "add":
        return f"proposal {proposal.id} does not add: place a new concept with propose_add"
    if not result.superclasses:
        return "you named no superclass; name the classes you put the concept under"

    ontology = context.workspace.load_snapshot(proposal.ontology).ontology
    for named in (*result.superclasses, *result.subclasses):
        if named not in ontology.classes:
            return (
                f"'{named}' is not a class of '{proposal.ontology}'. Name full IRIs exactly "
                "as the tools show them"
            )
    # Everything the ontology has: its classes, properties and individuals.
    things = {*ontology.classes, *ontology.properties, *ontology.individuals}
    return _check_what_the_proposal_states(context, proposal, result.superclasses, things)


def _check_that_it_is_there_already(context: ToolContext, result: Placement) -> str | None:
    """A result that says the ontology has the concept names that class, and no proposal."""

    if result.proposal:
        return (
            "you named a proposal and a class that is there already; if the ontology has "
            "the concept, leave `proposal` out, and if it has not, leave `already_there` out"
        )
    workspace = context.workspace
    for name in workspace.config.ontologies:
        if result.already_there in workspace.load_snapshot(name).ontology.classes:
            return None
    return (
        f"'{result.already_there}' is not a class of any ontology of the workspace. Name "
        "its full IRI exactly as the tools show it"
    )


def _check_what_the_proposal_states(
    context: ToolContext, proposal: Proposal, superclasses: list[str], things: set[str]
) -> str | None:
    """The statements of a proposal put one new class below each superclass named.

    ``things`` are the IRIs of everything the ontology has. A statement
    about one of them would change something that exists, which a
    placement does not do: a class that may belong below the new one is
    named in the result, and not moved.
    """

    graph, _fingerprint = context.workspace.load_graph(proposal.ontology)
    try:
        additions = read_turtle(proposal.additions, graph)
    except OntologyError as error:
        return f"proposal {proposal.id} cannot be read: {error}"

    about_what_exists = sorted({str(subject) for subject, _, _ in additions} & things)
    if about_what_exists:
        return (
            f"proposal {proposal.id} also states something about "
            + ", ".join(about_what_exists)
            + ", which the ontology has. A placement adds the new class and changes nothing "
            "that exists: name a class that may belong below the new one as `subclasses`, "
            "and make the proposal again"
        )

    # Which thing each statement of the proposal puts below which class.
    below: dict[str, set[str]] = {}
    for subject, relation, above in additions:
        if str(relation) in (_SUBCLASS_OF, _BROADER):
            below.setdefault(str(subject), set()).add(str(above))

    # The new class is the one thing that is put below another. (Every
    # subject is new: what the ontology has was refused above.)
    new = list(below)
    if not new:
        return (
            f"proposal {proposal.id} puts no new class below another: state it with "
            "rdfs:subClassOf, or with skos:broader in a SKOS vocabulary, and make the "
            "proposal again"
        )
    if len(new) > 1:
        return (
            f"proposal {proposal.id} adds {len(new)} new classes below others; place one "
            "concept in one proposal"
        )
    stated = below[new[0]]
    missing = [named for named in superclasses if named not in stated]
    if missing:
        return (
            f"proposal {proposal.id} does not put the new class below "
            + ", ".join(missing)
            + ": name as `superclasses` the classes the proposal states, or make the "
            "proposal again"
        )
    return None


def second_opinions_on_a_concept(context: ToolContext, run: Run) -> list[str]:
    """Say how often a run that places a concept asked the judge.

    One line, such as ``Second opinions: 2 of 20 questions asked.`` No line
    for a run that did not have the tool ``judge_new_concept``: where the
    project's switches turn it off, nothing can have been asked.

    Raises:
        SemanticAgentError: if a record of the project cannot be read. The
            run is saved all the same, without notes (see ``run_agent``).
    """

    # Imported here, not at the top: it reads this package in turn.
    from semantic_agent.agents.judge import JudgmentStore

    if "judge_new_concept" not in run.tools:
        return []
    judgments = JudgmentStore(context.workspace.judgments_dir).all()
    line = _questions_asked_in_words(context, run, judgments) + "."
    # The count of a run: at the less detailed level.
    log.debug("run %s: %s", run.id, line)
    return [line]


# The placer decides itself where a concept belongs: it looks for the
# concept, asks for candidate superclasses by words, reads the classes and
# walks down the hierarchy. For a class it cannot decide it may ask for a
# second opinion, judge_new_concept, a limited number of times; the answer
# is advice. It proposes the new class under its superclasses, and changes
# no class that exists.
PLACER = Agent(
    name="placer",
    description="Finds where a new concept belongs in an ontology, and proposes to add it.",
    tools=(
        # Looking at the ontology.
        "list_ontologies",
        "class_tree",
        "search_entities",
        "describe_entity",
        "get_block_about",
        "show_block",
        # The classes that may be superclasses of the new concept, by its words.
        "find_candidate_superclasses",
        # A second opinion on a class it has read and cannot decide.
        "judge_new_concept",
        # What one class of the ontology is to another.
        "judge_subsumption",
        # The new class, as a proposal that waits for a person's yes.
        "propose_add",
        "show_proposal",
    ),
    result=Placement,
    check=check_placement,
    notes=second_opinions_on_a_concept,
)


# ---------------------------------------------------------------------------
# Agents that are still to be built
# ---------------------------------------------------------------------------


def _never(_context: ToolContext, _run: Run, _result: Result) -> str | None:
    return "this agent is not built yet"


_COMMON = ("list_ontologies", "search_entities", "describe_entity", "get_block_about")

BUILDER = Agent(
    name="builder",
    description="Turns tables or text into instances of the ontology's classes.",
    tools=(*_COMMON, "class_schema", "inspect_source", "instantiate"),
    result=NotBuilt,
    check=_never,
)

QUERENT = Agent(
    name="querent",
    description="Answers questions about the data in a database, using the ontology.",
    tools=(
        *_COMMON,
        "list_sources",
        "describe_source",
        "find_in_source",
        "find_paths",
        "query_source",
    ),
    result=NotBuilt,
    check=_never,
)

# ---------------------------------------------------------------------------
# assistant: talks with a person, in `chat`
# ---------------------------------------------------------------------------


class NoResult(Result):
    """The assistant hands in no result: the conversation is what it gives."""


def _talks(_context: ToolContext, _run: Run, _result: Result) -> str | None:
    return "the assistant talks with a person and hands in no result"


ASSISTANT = Agent(
    name="assistant",
    description="Talks with you: answers questions, proposes changes, writes notes.",
    tools=(
        "list_ontologies",
        "search_entities",
        "describe_entity",
        "class_tree",
        "class_schema",
        "get_block_about",
        "get_block_mentions",
        "get_block_lines",
        "get_block_query",
        "combine_blocks",
        "show_block",
        "refresh_block",
        "list_blocks",
        "write_block",
        "revise_block",
        "propose_add",
        "propose_remove",
        "propose_replace",
        "show_proposal",
        "list_proposals",
        "query_memory",
        "sync_memory",
        "check_project",
        "show_status",
        "show_config",
        "show_history",
        "endpoint_status",
        "inspect_ontology",
        "list_runs",
        "show_run",
        "show_cost",
        # The two that decide. In a chat each is run only after the
        # person's yes; where nobody can be asked, it is not run.
        "accept_proposal",
        "reject_proposal",
        "verify_block",
        "unverify_block",
        # The two that start and stop a server on this machine: asked for
        # in the same way.
        "start_endpoint",
        "stop_endpoint",
        # The one that writes a file where it is told to, and the one that
        # reads a file from anywhere into the project: asked for too.
        "export_ontology",
        "add_ontology",
        # The agents: which there are, what one is told, and running a
        # specialist, which costs something and is asked for too.
        "list_agents",
        "show_agent",
        "run_agent",
        # Alignments: pairs between two ontologies. Keeping one makes
        # something that waits for the person's yes, as a proposal does.
        "save_alignment",
        "add_pairs",
        "remove_pairs",
        "list_alignments",
        "show_alignment",
        # Finding pairs: the candidates of a thing in another ontology, by
        # words; and matching two ontologies, which keeps an alignment of
        # proposed pairs as save_alignment does.
        "find_candidates",
        "match_ontologies",
        # The smaller of two large ontologies in numbered parts, with the
        # work in each, to match them a part at a time.
        "find_parts",
        # Asking a model about the candidates, thing by thing, and a second
        # opinion on the pairs that are named: the answers are kept, and no
        # alignment is.
        "judge_candidates",
        "judge_pairs",
        # What one class of an ontology is to another: subclass, superclass,
        # equivalent or neither, by statement or by a model's judgment.
        "judge_subsumption",
        # The subclass statements an ontology may lack: the candidate pairs
        # by words, and a proposal for each statement a model is sure of.
        "find_subsumption_candidates",
        "propose_subsumptions",
        # For a new concept, the classes that may be its superclasses, by
        # the words of its labels; and a second opinion on what the concept
        # is to a class.
        "find_candidate_superclasses",
        "judge_new_concept",
        # Writing an alignment as a file for others: a file is written where
        # the call says, so it is asked for, as the export of an ontology is.
        "export_alignment",
        # Reading a file of the user's: one in the project folder freely,
        # one anywhere else only after their yes. Some files are never
        # read (see files.py).
        "read_file",
        "read_outside_file",
        # Writing a new file into the project folder, and changing pieces
        # of one that is there: the second only after the user's yes, or at
        # the assistant's judgement in auto mode (see assistant_files.py).
        "write_file",
        "edit_file",
    ),
    result=NoResult,
    check=_talks,
    chat_only=True,
)

# Every agent, by name.
AGENTS: dict[str, Agent] = {
    agent.name: agent
    for agent in (
        ASSISTANT,
        EXPLORER,
        EDITOR,
        MATCHER,
        LARGE_MATCHER,
        PLACER,
        BUILDER,
        QUERENT,
    )
}
