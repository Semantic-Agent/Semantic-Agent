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
rest on an answer (``second_opinions``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.alignments import Alignment, AlignmentError, AlignmentStore
from semantic_agent.proposals import ProposalError, ProposalStore

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable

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

    # True for an agent that only talks with a person (in `chat`) and never
    # hands in a result, so it cannot be given a goal with `agent run`.
    chat_only: bool = False

    # What the program says about a run of this agent when it has ended, a
    # line each: counted from the records, not written by the model. The
    # lines are kept in the run's record and shown after its result. None
    # for an agent about whose runs nothing is counted.
    notes: Callable[[ToolContext, Run], list[str]] | None = None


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


def tools_given_to(agent: Agent, registry: ToolRegistry, switches: Switches) -> ToolRegistry:
    """Return the tools ``agent`` is given in a project, as a registry of its own.

    They are the tools it names that are built, and that the project's
    switches leave on. Any other tool does not exist for the agent: it is
    not described to the model, and a call to it finds no tool.
    """

    # Imported here, not at the top: the tools read this package for the
    # word "Agent".
    from semantic_agent.tools import ToolRegistry

    built = [tool for name in agent.tools if (tool := registry.find(name)) is not None]
    given = ToolRegistry(tool for tool in built if switches.tool_is_on(tool.name))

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

    # Every judgment is read once. A second opinion is one with a doubt.
    judgments = JudgmentStore(context.workspace.judgments_dir).all()
    asked = sum(1 for one in judgments if one.doubt and one.asked_by == run.caller)
    from_the_store = sum(1 for one in judgments if run.caller in one.also_given_to)
    allowance = context.workspace.settings.agents.max_questions
    line = f"Second opinions: {asked} of {allowance} questions asked"
    if from_the_store:
        line += f", and {from_the_store} more answered from what was kept"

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
    kept_by_the_run = [one for one in store.all() if one.created_by == run.caller]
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
)


# ---------------------------------------------------------------------------
# Agents that are still to be built
# ---------------------------------------------------------------------------


def _never(_context: ToolContext, _run: Run, _result: Result) -> str | None:
    return "this agent is not built yet"


_COMMON = ("list_ontologies", "search_entities", "describe_entity", "get_block_about")

PLACER = Agent(
    name="placer",
    description="Finds where a new concept belongs in an ontology, and proposes to add it.",
    # Its tools are all built. What it is told, what it hands in and how
    # that is checked are the next step: until then it cannot be run.
    tools=(*_COMMON, "find_candidate_superclasses", "judge_subsumption", "propose_add"),
    result=NotBuilt,
    check=_never,
)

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
        "list_alignments",
        "show_alignment",
        # Finding pairs: the candidates of a thing in another ontology, by
        # words; and matching two ontologies, which keeps an alignment of
        # proposed pairs as save_alignment does.
        "find_candidates",
        "match_ontologies",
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
        # the words of its labels.
        "find_candidate_superclasses",
        # Writing an alignment as a file for others: a file is written where
        # the call says, so it is asked for, as the export of an ontology is.
        "export_alignment",
        # Reading a file of the user's: one in the project folder freely,
        # one anywhere else only after their yes. Some files are never
        # read (see files.py).
        "read_file",
        "read_outside_file",
    ),
    result=NoResult,
    check=_talks,
    chat_only=True,
)

# Every agent, by name.
AGENTS: dict[str, Agent] = {
    agent.name: agent for agent in (ASSISTANT, EXPLORER, EDITOR, MATCHER, PLACER, BUILDER, QUERENT)
}
