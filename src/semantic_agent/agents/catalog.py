"""The agents that exist.

An agent is not a program of its own. It is a small description that the
shared loop (``loop.py``) carries out:

* which tools it may use;
* what its result looks like (a pydantic model, so a program can check it);
* a check that decides whether a result is acceptable.

Its instructions are a Markdown file with its name in ``prompts/``.

Some agents are listed here before their tools exist. They name the tools
they will need, and ``missing_tools`` says which of those are not built
yet. That way the plan for an agent is visible in the code.

Which of its tools an agent is given in a project is decided here too
(``tools_given_to``): those that are built, and that the project's
switches leave on (see ``switches.py``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from semantic_agent.proposals import ProposalError, ProposalStore

# Imports under TYPE_CHECKING are only used by the type checker (mypy), not
# when the program runs.
if TYPE_CHECKING:
    from collections.abc import Callable

    from semantic_agent.agents.record import Run
    from semantic_agent.switches import Switches
    from semantic_agent.tools import ToolContext, ToolRegistry

log = logging.getLogger(__name__)


class Result(BaseModel):
    """Base class for what an agent hands in. An unknown field is an error."""

    model_config = ConfigDict(extra="forbid")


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


def missing_tools(agent: Agent, registry: ToolRegistry) -> list[str]:
    """Return the tools an agent names that are not built yet."""

    return [name for name in agent.tools if registry.find(name) is None]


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
# Agents whose tools are still to be built
# ---------------------------------------------------------------------------


class NotBuilt(Result):
    """The result of an agent that cannot run yet."""


def _never(_context: ToolContext, _run: Run, _result: Result) -> str | None:
    return "this agent is not built yet"


_COMMON = ("list_ontologies", "search_entities", "describe_entity", "get_block_about")

MATCHER = Agent(
    name="matcher",
    description="Matches two ontologies: finds the things that mean the same in both.",
    tools=(*_COMMON, "find_candidates", "judge_pairs", "check_alignment", "save_alignment"),
    result=NotBuilt,
    check=_never,
)

PLACER = Agent(
    name="placer",
    description="Finds where a new concept belongs in an ontology, and proposes to add it.",
    tools=(*_COMMON, "candidate_parents", "judge_subsumption", "propose_add"),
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
